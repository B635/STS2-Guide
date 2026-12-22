"""Direction checks against the release DB, independent of player labels."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from advisor.campfire import CampfirePolicy
from advisor.choice_effects import AssessmentDraft
from advisor.decision_core import DecisionCandidate, DecisionRequest
from advisor.deck_edit import DeckEditPolicy
from advisor.deck_fitness import PARAMETERS_KEY
from advisor.deck_mechanics import Situation, card_profile, deck_capabilities
from advisor.merchant import MERCHANT_CHOICE, MerchantPolicy
from advisor.resource_budget import build_resource_budget, score_price
from storage.relational import RelationalRepository
from storage.release_database import build_release_database
from test_campfire_decision import _candidate, _heal, _request, _route, _world
from test_merchant_decision import ROOT, _candidate as offer, _targets, card


class DecisionEvaluationTests(unittest.TestCase):
    def test_paired_bootstrap_gives_equal_weight_to_long_and_short_runs(self):
        from scripts.evaluate_decisions import Result, run_delta

        long = Result("a", 2, "X", "pick", "skip", "pick")
        short = Result("b", 2, "X", "skip", "skip", "skip")
        player = lambda r: r.reference == "skip"
        engine = lambda r: r.v3 == "skip"
        self.assertIsNone(run_delta([long] * 8, player, engine))
        ci = run_delta([long] * 8 + [short], player, engine)
        self.assertEqual((ci.n, ci.delta, ci.ci_low, ci.ci_high), (2, 0.5, 0.0, 1.0))

    def test_skip_attribution_requires_strict_lead_after_removing_factor(self):
        from scripts.evaluate_decisions import diagnose

        self.assertEqual(diagnose(None, 2, 0, ("missing",)), "未评分")
        self.assertEqual(diagnose(0.9, 2, 0, ()), "近似平局")
        self.assertEqual(diagnose(1, 2, 0, ()), "门槛翻转")
        self.assertEqual(diagnose(2, 2, -2.1, ()), "前瞻翻转")
        self.assertEqual(diagnose(2, 2, -2, ("gap",)), "候选缺口")
        self.assertEqual(diagnose(2, 2, 2, ()), "其余分差")


class DirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        path = Path(temp.name) / "release.db"
        build_release_database(path, ROOT / "data/knowledge.json", ROOT / "data/community_scores.json")
        cls.repo = RelationalRepository(str(path))
        cls.fire = CampfirePolicy(cls.repo)
        cls.shop = MerchantPolicy(cls.repo)
        cls.edit = DeckEditPolicy(cls.repo)

    def rest(self, hp, kind="MONSTER", mode="balanced"):
        world = _world(hp=hp, route=_route(kind, "CAMPFIRE"), route_mode=mode)
        result = self.fire.recommend(_request([_candidate("rest", "rest", _heal(24))], world=world))
        return result.candidates[0].score

    def test_lower_hp(self):
        scores = [self.rest(hp) for hp in range(80, 0, -2)]
        self.assertEqual(scores, sorted(scores))
        self.assertGreater(scores[-1], scores[0])

    def test_threat(self):
        for hp in (20, 45, 70):
            for kind in ("ELITE", "BOSS"):
                self.assertGreaterEqual(self.rest(hp, kind), self.rest(hp))

    def test_full_hp(self):
        self.assertEqual(self.rest(80), 50)

    def test_mode(self):
        for hp in (20, 45, 70):
            values = [self.rest(hp, mode=m) for m in ("growth", "balanced", "survival")]
            self.assertEqual(values, sorted(values))

    def test_affordability(self):
        previous = set()
        for gold in (0, 49, 50, 75, 125, 300):
            budget = build_resource_budget(replace(_world(), gold=gold))
            available = set()
            for price in (50, 75, 125):
                draft = AssessmentDraft(offer("buy", "card", entity_id="BASH", price=price))
                score_price(draft, budget, price)
                if draft.score is not None:
                    available.add(price)
            self.assertLessEqual(previous, available)
            self.assertEqual(available, {p for p in (50, 75, 125) if p <= gold})
            previous = available

    def merchant(self, world, candidate):
        return self.shop.recommend(DecisionRequest.create(
            decision_id="visit", decision_type=MERCHANT_CHOICE, world=world, candidates=[candidate],
        )).candidates[0]

    def test_marginal_gold(self):
        values = []
        for gold in (50, 100, 200, 400, 800, 1600):
            row = self.merchant(replace(_world(route=_route("ELITE")), gold=gold),
                                offer("buy", "card", entity_id="BASH", price=1))
            values.append(next(f["delta"] for f in row.factors if f["code"] == "merchant:price"))
        self.assertEqual(values, sorted(values))
        self.assertGreater(values[-1], values[0])

    def removal(self, character, deck):
        world = replace(_world(deck=deck, route=_route("ELITE")), character=character)
        targets = _targets(deck)
        row = self.merchant(world, offer("remove", "card_removal", price=75, deck_edit_targets=targets))
        factor = next(f for f in row.factors if f["code"] == "merchant:deck")
        return world, targets["targets"], factor

    def test_same_removal_target_and_value(self):
        for character, signature in (("IRONCLAD", "BASH"), ("SILENT", "BACKFLIP"), ("DEFECT", "ZAP"),
                                     ("REGENT", "SEEKING_EDGE"), ("NECROBINDER", "POKE"), ("FOOL", "FOOLISH_SHOT")):
            for cursed in (False, True):
                with self.subTest(character=character, cursed=cursed):
                    deck = [card("STRIKE_" + character, 5), card("DEFEND_" + character, 4), card(signature)]
                    if cursed:
                        deck.append(card("DOUBT"))
                    world, targets, factor = self.removal(character, deck)
                    result = self.edit.recommend(DecisionRequest.create(
                        decision_id="child", decision_type="deck_edit", world=world,
                        candidates=[DecisionCandidate.create(t["target_id"], {
                            "candidate_kind": "deck_edit", "operation": "remove",
                            "entity_id": t["card"], "upgrades": t["upgrades"],
                        }, label=t["card"]) for t in reversed(targets)],
                    ))
                    best = next(c for c in result.candidates if c.candidate_id == result.recommended_candidate_id)
                    name = self.shop.fitness_policy._card_name(best.label)
                    self.assertTrue(factor["message"].startswith(f"移除 {name}（"))
                    self.assertEqual(factor["delta"], best.factors[0]["delta"])
                    self.assertEqual(50 + factor["delta"], best.score)

    def test_curse_removal(self):
        deck = [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4), card("BASH")]
        gains = [self.removal("IRONCLAD", d)[2]["delta"] for d in (deck, deck + [card("DOUBT")])]
        self.assertGreaterEqual(gains[1], gains[0])

    def capability(self, name, axis="frontload", slots=0, incoming=10):
        profile, gaps = card_profile(self.repo, name, 0)
        self.assertIsNotNone(profile, gaps)
        situation = Situation(6, 0, incoming, {"MONSTER": 1.0}, 1, 0, arrow_slots=slots)
        return deck_capabilities([profile], [], situation, self.repo.mechanic_constant(PARAMETERS_KEY))[0][axis]

    def test_no_arrow(self):
        self.assertEqual(self.capability("FOOLISH_SHOT"), 0)

    def test_no_osty(self):
        self.assertEqual(self.capability("POKE"), 0)

    def test_no_generated_cards(self):
        self.assertEqual(self.capability("SMOKESTACK"), 0)

    def test_no_incoming(self):
        self.assertEqual(self.capability("GO_FOR_THE_EYES", "defense", incoming=0), 0)

    def test_arrow_slots(self):
        damage = [self.capability("FOOLISH_SHOT", slots=n) for n in range(3)]
        self.assertEqual(damage, sorted(damage))
        self.assertGreater(damage[-1], damage[0])

    def test_unreachable_star_card_contributes_zero_and_steals_no_energy(self):
        from advisor.deck_mechanics import relic_profile

        seven = card_profile(self.repo, "SEVEN_STARS", 0)[0]
        defend = card_profile(self.repo, "DEFEND_REGENT", 0)[0]
        dr = relic_profile(self.repo, "DIVINE_RIGHT")[0]
        sit = Situation(6, 0, 10, {"MONSTER": 1.0}, 1, 0)
        params = self.repo.mechanic_constant(PARAMETERS_KEY)
        caps_base = deck_capabilities([defend] * 3, [dr], sit, params)[0]
        caps_with = deck_capabilities([defend] * 3 + [seven], [dr], sit, params)[0]
        self.assertEqual(caps_with["frontload"], 0.0)
        self.assertAlmostEqual(caps_with["defense"], caps_base["defense"], places=6)

    def test_extra_dualcast_without_orb_generation_does_not_inflate_damage(self):
        from advisor.deck_mechanics import ORB_TYPES, relic_profile

        core = relic_profile(self.repo, "CRACKED_CORE")[0]
        dc = card_profile(self.repo, "DUALCAST", 0)[0]
        orbs = {orb: self.repo.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        sit = Situation(6, 0, 10, {"MONSTER": 1.0}, 1, 0, orb_slots=3.0, orbs=orbs)
        params = self.repo.mechanic_constant(PARAMETERS_KEY)
        d1 = deck_capabilities([dc], [core], sit, params)[0]["frontload"]
        d3 = deck_capabilities([dc] * 3, [core], sit, params)[0]["frontload"]
        self.assertLessEqual(d3, d1 + 1e-9)
        self.assertLessEqual(d1, 16.0 / 6.0 + 1e-9)

