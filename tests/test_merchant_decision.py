import copy
import math
import tempfile
import unittest
from pathlib import Path

from advisor.decision_core import DecisionCandidate, DecisionRequest, PolicyRegistry
from advisor.golden_set import load_golden_set, world_request
from advisor.merchant import MERCHANT_CHOICE, MerchantPolicy
from storage.relational import RelationalRepository
from storage.release_database import build_release_database


ROOT = Path(__file__).resolve().parents[1]


def card(card_id, count=1, upgrades=0):
    return {
        "card": card_id, "count": count, "upgrades": upgrades,
        "enchantment": None, "enchantment_amount": None,
        "affliction": None, "affliction_amount": None,
    }


STARTER = [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4), card("BASH")]


def _candidate(candidate_id, kind, *, entity_id=None, price=None, **extra):
    if kind == "leave":
        payload = {"candidate_kind": "leave", "costs": [], **extra}
    else:
        payload = {
            "candidate_kind": "merchant_offer",
            "offer_kind": kind,
            "is_stocked": True,
            **({"upgrades": 0} if kind == "card" else {}),
            "costs": [{"kind": "gold", "amount": price, "resource_id": None}] if price is not None else [],
            **extra,
        }
    if entity_id is not None:
        payload["entity_id"] = entity_id
    return DecisionCandidate.create(candidate_id, payload, label=candidate_id)


def _targets(deck):
    """Every card instance removable, as the Mod reports it (verified targets)."""

    targets = []
    for entry in deck:
        for _ in range(entry["count"]):
            targets.append({"target_id": f"fixture:{len(targets)}", "card": entry["card"], "upgrades": entry["upgrades"]})
    return {"operation": "remove", "source_code": "fixture:merchant", "targets": targets}


class MerchantPolicyTests(unittest.TestCase):
    """Shop v2 on a real release database and a real mapped situation."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        release = Path(cls.temporary.name) / "release.db"
        build_release_database(release, ROOT / "data" / "knowledge.json", ROOT / "data" / "community_scores.json")
        cls.repository = RelationalRepository(str(release))
        cls.policy = MerchantPolicy(cls.repository)
        cls.view = next(s for s in load_golden_set() if s["id"] == "ironclad-f15-pommel-havoc-unrelenting")["scoring_view"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def world(self, *, deck=None, gold=300, hp=60):
        view = copy.deepcopy(self.view)
        view["state"].update(deck=deck or STARTER, gold=gold, hp=hp, max_hp=80, relics=[], relic_states=[], potions=[])
        return world_request(view).world

    def recommend(self, candidates, **world):
        return self.policy.recommend(DecisionRequest.create(
            decision_id="merchant:visit:1", decision_type=MERCHANT_CHOICE,
            world=self.world(**world), candidates=candidates,
        ))

    @staticmethod
    def row(result, candidate_id):
        return next(c for c in result.candidates if c.candidate_id == candidate_id)

    def test_registry_dispatch_and_the_same_card_cheaper_is_better(self):
        request = DecisionRequest.create(
            decision_id="merchant:visit:1", decision_type=MERCHANT_CHOICE, world=self.world(),
            candidates=[
                _candidate("cheap", "card", entity_id="SHRUG_IT_OFF", price=40),
                _candidate("dear", "card", entity_id="SHRUG_IT_OFF", price=90),
                _candidate("leave", "leave"),
            ],
        )
        result = PolicyRegistry([self.policy]).recommend(request)
        self.assertGreater(self.row(result, "cheap").score, self.row(result, "dear").score)
        codes = [f["code"] for f in self.row(result, "cheap").factors]
        self.assertIn("merchant:deck", codes)
        self.assertIn("merchant:price", codes)
        self.assertEqual(self.row(result, "leave").score, 50.0)

    def test_unknown_eligible_offers_block_and_ineligible_ones_do_not(self):
        blocked = self.recommend([
            _candidate("known", "card", entity_id="SHRUG_IT_OFF", price=50),
            _candidate("mystery", "card", entity_id="NOT_A_CARD", price=50),
        ])
        self.assertEqual(blocked.status, "uncertain")
        self.assertIn("unknown_card:NOT_A_CARD", blocked.data_gaps)
        unavailable = DecisionCandidate.create(
            "mystery", {**_candidate("x", "card", entity_id="NOT_A_CARD", price=50).payload},
            label="mystery", eligible=False,
        )
        fine = self.recommend([_candidate("known", "card", entity_id="SHRUG_IT_OFF", price=50), unavailable])
        self.assertIsNotNone(fine.recommended_candidate_id)

    def test_malformed_offers_fail_closed_with_their_own_gap(self):
        for candidate, gap in (
            (_candidate("a", "card", entity_id="SHRUG_IT_OFF"), "merchant:costs_invalid"),
            (_candidate("b", "card", entity_id="SHRUG_IT_OFF", price=50, upgrades=None), "merchant:card_upgrades_unknown"),
            (_candidate("c", "mystery_kind", entity_id="SHRUG_IT_OFF", price=50), "merchant:unknown_offer_kind"),
            (_candidate("d", "card", price=50), "merchant:entity_id_missing"),
        ):
            with self.subTest(gap=gap):
                result = self.recommend([candidate, _candidate("leave", "leave")])
                self.assertEqual(result.status, "uncertain")
                self.assertTrue(any(g.startswith(gap) for g in result.data_gaps), result.data_gaps)

    def test_non_gold_costs_are_not_silently_ignored(self):
        for cost in ({"kind": "hp", "amount": 10, "resource_id": None}, {"kind": "max_hp", "amount": 5, "resource_id": None}):
            with self.subTest(cost=cost["kind"]):
                offer = _candidate("a", "card", entity_id="SHRUG_IT_OFF", price=50)
                payload = {**offer.payload, "costs": [*offer.payload["costs"], cost]}
                result = self.recommend([DecisionCandidate.create("a", payload, label="a")])
                self.assertIsNone(self.row(result, "a").score)

    def test_a_modeled_potion_is_scored_and_ranked_with_other_offers(self):
        result = self.recommend([
            _candidate("cheap_potion", "potion", entity_id="FIRE_POTION", price=50),
            _candidate("dear_potion", "potion", entity_id="FIRE_POTION", price=100),
            _candidate("card", "card", entity_id="SHRUG_IT_OFF", price=50),
            _candidate("leave", "leave"),
        ])
        cheap = self.row(result, "cheap_potion")
        dear = self.row(result, "dear_potion")
        self.assertIsNotNone(cheap.score)
        self.assertIsNotNone(cheap.rank)
        self.assertGreater(cheap.score, dear.score)
        codes = [f["code"] for f in cheap.factors]
        self.assertIn("merchant:potion", codes)
        self.assertIn("merchant:price", codes)
        self.assertNotIn("merchant:potion_unmodeled:FIRE_POTION", result.data_gaps)

    def test_an_unmodeled_potion_is_shown_unscored_and_does_not_block_the_shop(self):
        result = self.recommend([
            _candidate("potion", "potion", entity_id="UNKNOWN_MYSTERY_POTION", price=50),
            _candidate("card", "card", entity_id="SHRUG_IT_OFF", price=50),
            _candidate("leave", "leave"),
        ])
        self.assertIsNone(self.row(result, "potion").score)
        self.assertIsNone(self.row(result, "potion").rank)
        self.assertIn("merchant:potion_unmodeled:UNKNOWN_MYSTERY_POTION", result.data_gaps)
        self.assertNotEqual(result.recommended_candidate_id, "potion")
        self.assertIsNotNone(result.recommended_candidate_id)

    def test_removal_matches_reordered_edit_screen(self):
        from advisor.deck_edit import DeckEditPolicy
        from advisor.event_policy import EVENT_OPTION, EventPolicy

        for extra in (None, "BARRICADE", "ANGER"):
            with self.subTest(extra=extra):
                deck = STARTER + ([card(extra)] if extra else [])
                facts = _targets(deck)
                shop = self.recommend([
                    _candidate("remove", "card_removal", price=75, deck_edit_targets=facts),
                ], deck=deck)
                edit = DeckEditPolicy(self.repository).recommend(DecisionRequest.create(
                    decision_id="another-screen", decision_type="deck_edit", world=self.world(deck=deck),
                    candidates=[DecisionCandidate.create(t["target_id"], {
                        "candidate_kind": "deck_edit", "operation": "remove",
                        "entity_id": t["card"], "upgrades": t["upgrades"],
                    }, label=t["card"]) for t in reversed(facts["targets"])],
                ))
                best = self.row(edit, edit.recommended_candidate_id)
                self.assertEqual(best.label, "STRIKE_IRONCLAD")
                shop_factor = shop.candidates[0].factors[0]
                self.assertIn("打击", shop_factor["message"])
                self.assertEqual(shop_factor["delta"], best.factors[0]["delta"])
                event = EventPolicy(self.repository).recommend(DecisionRequest.create(
                    decision_id="event:remove", decision_type=EVENT_OPTION, world=self.world(deck=deck),
                    candidates=[DecisionCandidate.create("remove", {
                        "candidate_kind": "event_option", "event_id": "ZEN_WEAVER",
                        "page_id": "PAGE_ABCDEF0123456789",
                        "option_id": "ZEN_WEAVER.pages.INITIAL.options.EMOTIONAL_AWARENESS",
                        "costs": [], "deck_edit_targets": facts,
                        "effects": [{"kind": "remove_card", "amount": 1, "entity_type": "cards",
                                     "target_mode": "choose", "source_code": "catalog:event_effect_fixture"}],
                    }, label="移除")],
                ))
                event_factor = next(f for f in event.candidates[0].factors if f["code"] == "deck_remove_opportunity")
                self.assertIn("打击", event_factor["message"])
                self.assertAlmostEqual(
                    event_factor["delta"],
                    max(-25.0, min(25.0, shop_factor["delta"] * 6.0)),
                    delta=0.001,
                )
                if extra == "BARRICADE":
                    self.assertTrue(any("keep_block" in g for g in shop.data_gaps))

    def test_removal_lookahead_is_independent_of_screen_id(self):
        from advisor.deck_edit import DeckEditPolicy

        self.view = next(s for s in load_golden_set()
                         if s["id"] == "ironclad-f12-stone-armor-boomerang-taunt")["scoring_view"]
        facts = _targets(STARTER)
        shop = self.recommend([_candidate("remove", "card_removal", price=75, deck_edit_targets=facts)])
        edit = DeckEditPolicy(self.repository).recommend(DecisionRequest.create(
            decision_id="different-seed", decision_type="deck_edit", world=self.world(),
            candidates=[DecisionCandidate.create(t["target_id"], {
                "candidate_kind": "deck_edit", "operation": "remove",
                "entity_id": t["card"], "upgrades": t["upgrades"],
            }, label=t["card"]) for t in facts["targets"]],
        ))
        best = self.row(edit, edit.recommended_candidate_id)
        self.assertIn(self.repository.find_card(best.label)["name"], shop.candidates[0].factors[0]["message"])
        self.assertEqual(best.factors[0]["delta"], shop.candidates[0].factors[0]["delta"])

    def test_ambiguous_instance_does_not_block_other_targets(self):
        deck = [card("STRIKE_IRONCLAD", 4),
                dict(card("STRIKE_IRONCLAD"), enchantment="SHARP", enchantment_amount=1),
                *STARTER[1:]]
        result = self.recommend([
            _candidate("remove", "card_removal", price=75, deck_edit_targets=_targets(deck)),
        ], deck=deck)
        self.assertEqual(result.recommended_candidate_id, "remove")
        self.assertIn("deck_edit:remove_target_instance_ambiguous", result.data_gaps)
        self.assertNotIn("打击", result.candidates[0].factors[0]["message"])

    def test_partial_deck_gaps_are_shared_by_scored_offers(self):
        for extra in ("ANGER", "CASCADE", "AGGRESSION"):
            with self.subTest(extra=extra):
                deck = [*STARTER, card(extra)]
                result = self.recommend([
                    _candidate("remove", "card_removal", price=75, deck_edit_targets=_targets(deck)),
                    _candidate("buy", "card", entity_id="SHRUG_IT_OFF", price=40),
                    _candidate("leave", "leave"),
                ], deck=deck)
                self.assertEqual(result.confidence, "low")
                self.assertTrue(any(extra in g for g in result.data_gaps))
                for cid in ("remove", "buy"):
                    row = self.row(result, cid)
                    self.assertIsNotNone(row.score)
                    self.assertTrue(any(extra in g for g in row.data_gaps))
                    self.assertTrue(any(f["code"] == "unmodeled_mechanic" for f in row.factors))
                self.assertFalse(self.row(result, "leave").data_gaps)

    def test_shop_blocks_removal_when_only_static_estimates_are_available(self):
        from unittest.mock import patch
        from advisor.deck_edit_value import DeckRemovalValuer

        request = DecisionRequest.create(
            decision_id="fallback", decision_type=MERCHANT_CHOICE, world=self.world(),
            candidates=[_candidate("remove", "card_removal", price=75, deck_edit_targets=_targets(STARTER))],
        )
        with patch.object(self.policy.fitness_policy, "deck_context", return_value=(None, ("map_missing",))):
            valuer = DeckRemovalValuer(request, self.policy.fitness_policy)
            value = valuer.value("STRIKE_IRONCLAD", 0)
            self.assertIs(value, valuer.value("STRIKE_IRONCLAD", 0))
            self.assertEqual(value.value, 10.5)
            self.assertIn("deck_edit:removal_static_fallback", value.data_gaps)
            result = self.policy.recommend(request)
        self.assertEqual(result.confidence, "low")
        self.assertIn("map_missing", result.data_gaps)
        self.assertNotIn("deck_edit:removal_static_fallback", result.data_gaps)
        self.assertIsNone(result.candidates[0].score)
        self.assertFalse(result.candidates[0].factors)

    def test_only_partial_target_is_scored_with_disclosure(self):
        deck = [*STARTER, card("ANGER")]
        targets = _targets(deck)
        targets["targets"] = targets["targets"][-1:]
        result = self.recommend([_candidate("remove", "card_removal", price=75, deck_edit_targets=targets)], deck=deck)
        self.assertIsNotNone(result.candidates[0].score)
        self.assertIn("deck_edit:partial_removal:ANGER", result.data_gaps)
        self.assertEqual(result.confidence, "low")

    def test_engine_gaps_do_not_leak_between_offers(self):
        from unittest.mock import patch
        from advisor.deck_fitness import DeckContext

        original = DeckContext.score

        def score(context, cards, relics=None):
            fitness, gaps = original(context, cards, relics)
            if any(c and c.card_id == "SHRUG_IT_OFF" for c in cards):
                gaps = (*gaps, "engine:added")
            return fitness, (*gaps, "engine:shared")

        with patch.object(DeckContext, "score", score):
            result = self.recommend([
                _candidate("buy", "card", entity_id="SHRUG_IT_OFF", price=40),
                _candidate("remove", "card_removal", price=75, deck_edit_targets=_targets(STARTER)),
            ])
        self.assertIn("engine:added", self.row(result, "buy").data_gaps)
        self.assertNotIn("engine:added", self.row(result, "remove").data_gaps)
        self.assertTrue(all("engine:shared" in row.data_gaps for row in result.candidates))
        self.assertEqual(result.confidence, "low")

    def test_removing_a_curse_beats_leaving(self):
        deck = [*STARTER, card("DOUBT")]
        result = self.recommend(
            [_candidate("remove", "card_removal", price=75, deck_edit_targets=_targets(deck)), _candidate("leave", "leave")],
            deck=deck,
        )
        self.assertEqual(result.recommended_candidate_id, "remove")
        deck_factor = next(f for f in self.row(result, "remove").factors if f["code"] == "merchant:deck")
        self.assertGreater(deck_factor["delta"], 0)

    def test_removal_only_takes_a_verified_target_and_needs_targets(self):
        deck = [*STARTER, card("DOUBT")]
        only_strike = {"operation": "remove", "source_code": "fixture:merchant",
                       "targets": [{"target_id": "fixture:0", "card": "STRIKE_IRONCLAD", "upgrades": 0}]}
        result = self.recommend([_candidate("remove", "card_removal", price=75, deck_edit_targets=only_strike)], deck=deck)
        deck_factor = next(f for f in self.row(result, "remove").factors if f["code"] == "merchant:deck")
        self.assertNotIn("DOUBT", deck_factor["message"])
        missing = self.recommend([_candidate("remove", "card_removal", price=75)], deck=deck)
        self.assertIn("deck_edit:targets_unknown", missing.data_gaps)

    def test_a_relic_with_unreviewed_out_of_combat_hooks_is_only_a_lower_bound(self):
        from unittest.mock import patch

        # WAR_PAINT was reviewed in TASK-029 and must not emit a false unreviewed gap.
        reviewed = self.recommend([_candidate("relic", "relic", entity_id="WAR_PAINT", price=150), _candidate("leave", "leave")])
        self.assertNotIn("relic_choice:out_of_combat_unreviewed:WAR_PAINT", reviewed.data_gaps)
        self.assertIsNotNone(self.row(reviewed, "relic").score)

        # An older TASK-025 relic fact with out-of-combat hooks lacking obtain/between_fights
        # still discloses relic_choice:out_of_combat_unreviewed as a lower bound.
        orig_find = self.repository.find_assembly_fact

        def fake_find(kind, entity_id):
            fact = orig_find(kind, entity_id)
            if kind == "relics" and entity_id == "WAR_PAINT" and fact is not None:
                patched = copy.deepcopy(fact)
                patched["reviewed_by"] = "TASK-025"
                patched.pop("obtain", None)
                patched.pop("between_fights", None)
                patched.setdefault("triage", {})["hook_groups"] = {"run": ["AfterObtained"]}
                return patched
            return fact

        with patch.object(self.repository, "find_assembly_fact", side_effect=fake_find):
            result = self.recommend([_candidate("relic", "relic", entity_id="WAR_PAINT", price=150), _candidate("leave", "leave")])
        self.assertIn("relic_choice:out_of_combat_unreviewed:WAR_PAINT", result.data_gaps)
        self.assertIsNotNone(self.row(result, "relic").score)

    def test_scores_are_finite_and_bounded(self):
        result = self.recommend([
            _candidate("card", "card", entity_id="INFLAME", price=75),
            _candidate("relic", "relic", entity_id="ANCHOR", price=175),
            _candidate("leave", "leave"),
        ])
        for row in result.candidates:
            if row.score is not None:
                self.assertTrue(math.isfinite(row.score) and 0 <= row.score <= 100)

    def test_act2_cards_rejected_by_free_card_reward_are_never_recommended_to_buy_in_shop(self):
        import json

        view = copy.deepcopy(self.view)
        view["state"].update(
            act=2,
            floor=22,
            gold=400,
            hp=60,
            max_hp=80,
            deck=[
                card("STRIKE_IRONCLAD", 4),
                card("DEFEND_IRONCLAD", 4),
                card("BASH", 1, upgrades=1),
                card("SHRUG_IT_OFF", 2),
                card("POMMEL_STRIKE", 2),
            ],
            relics=[],
            relic_states=[],
            potions=[],
        )
        world = world_request(view).world
        knowledge = json.loads((ROOT / "data" / "knowledge.json").read_text(encoding="utf-8"))
        ironclad_cards = [
            c["id"] for c in knowledge["cards"]
            if c.get("color") == "ironclad" and c.get("type_key") in ("Attack", "Skill", "Power")
        ]
        rejected_count = 0
        positive_delta_rejected = 0
        shop_buys = []
        for cid in ironclad_cards:
            reward = self.policy.fitness_policy.recommend(DecisionRequest.create(
                decision_id=f"act2:card_reward:{cid}",
                decision_type="card_reward",
                world=world,
                candidates=[
                    DecisionCandidate.create(f"0:{cid}", {"candidate_kind": "card_reward", "card": cid, "upgrades": 0}, label=cid),
                    DecisionCandidate.create("skip", {"candidate_kind": "skip"}, label="skip"),
                ],
            ))
            if reward.recommended_candidate_id != "skip":
                continue
            rejected_count += 1
            for price in (0, 50, 75):
                shop = self.policy.recommend(DecisionRequest.create(
                    decision_id=f"act2:card_reward:{cid}",
                    decision_type=MERCHANT_CHOICE,
                    world=world,
                    candidates=[
                        _candidate("buy", "card", entity_id=cid, price=price),
                        _candidate("leave", "leave"),
                    ],
                ))
                buy = self.row(shop, "buy")
                leave = self.row(shop, "leave")
                codes = [f["code"] for f in buy.factors]
                self.assertIn("merchant:deck", codes)
                self.assertIn("merchant:below_pick_margin", codes)
                if price == 0:
                    deck_delta = next(f["delta"] for f in buy.factors if f["code"] == "merchant:deck")
                    if deck_delta > 0.0:
                        positive_delta_rejected += 1
                        self.assertEqual(buy.score, leave.score)
                        self.assertEqual(shop.recommended_candidate_id, "leave")
                        self.assertEqual(leave.rank, 1)
                if shop.recommended_candidate_id == "buy":
                    shop_buys.append((cid, price, buy.score, leave.score))
        self.assertGreaterEqual(rejected_count, 54)
        self.assertGreater(positive_delta_rejected, 0)
        self.assertEqual(shop_buys, [])

    def test_pick_margin_gate_does_not_affect_relics_potions_removal_or_event_add_card(self):
        from advisor.event_policy import EVENT_OPTION, EventPolicy

        deck = [*STARTER, card("DOUBT")]
        shop = self.recommend([
            _candidate("relic", "relic", entity_id="ANCHOR", price=150),
            _candidate("potion", "potion", entity_id="FIRE_POTION", price=50),
            _candidate("remove", "card_removal", price=75, deck_edit_targets=_targets(deck)),
            _candidate("leave", "leave"),
        ], deck=deck)
        for cid in ("relic", "potion", "remove", "leave"):
            codes = [f["code"] for f in self.row(shop, cid).factors]
            self.assertNotIn("merchant:below_pick_margin", codes)

        event = EventPolicy(self.repository).recommend(DecisionRequest.create(
            decision_id="event:add_card",
            decision_type=EVENT_OPTION,
            world=self.world(),
            candidates=[
                DecisionCandidate.create("take", {
                    "candidate_kind": "event_option",
                    "event_id": "TEST_EVENT",
                    "page_id": "PAGE_0123456789ABCDEF",
                    "option_id": "TEST_EVENT.pages.INITIAL.options.TAKE",
                    "costs": [],
                    "effects": [{
                        "kind": "add_card", "amount": 1, "entity_type": "cards",
                        "entity_id": "ANGER", "target_mode": "specific",
                        "source_code": "catalog:event_effect_fixture",
                    }],
                }, label="拿牌"),
                DecisionCandidate.create("leave", {"candidate_kind": "leave", "costs": []}, label="离开"),
            ],
        ))
        for row in event.candidates:
            self.assertNotIn("merchant:below_pick_margin", [f["code"] for f in row.factors])

    def test_legacy_card_offer_matches_explicit_null_modifiers(self):
        def score(**modifiers):
            return self.recommend([
                _candidate("buy", "card", entity_id="SHRUG_IT_OFF", price=0, **modifiers),
                _candidate("leave", "leave"),
            ])

        legacy = score()
        self.assertIsNotNone(self.row(legacy, "buy").score)
        self.assertEqual(legacy, score(
            enchantment=None, enchantment_amount=None, affliction=None, affliction_amount=None,
        ))

    def test_shop_card_offer_applies_enchantment_and_history_requests_preserves_modifiers(self):
        import json
        from advisor.history_requests import rarities, shop_request

        view = copy.deepcopy(self.view)
        view["state"].update(
            character="DEFECT",
            act=1,
            floor=10,
            gold=300,
            hp=60,
            max_hp=80,
            deck=[
                card("STRIKE_DEFECT", 4),
                card("DEFEND_DEFECT", 4),
                card("ZAP"),
                card("DUALCAST"),
                card("COOLHEADED", 2),
                card("LEAP"),
            ],
            relics=["CRACKED_CORE"],
            relic_states=[{"relic": "CRACKED_CORE", "display_amount": None, "stack_count": 1, "status": "NORMAL"}],
            potions=[],
        )
        world = world_request(view).world
        result = self.policy.recommend(DecisionRequest.create(
            decision_id="merchant:enchant:1",
            decision_type=MERCHANT_CHOICE,
            world=world,
            candidates=[
                _candidate("plain", "card", entity_id="GO_FOR_THE_EYES", price=50),
                _candidate("sharp", "card", entity_id="GO_FOR_THE_EYES", price=50, enchantment="SHARP", enchantment_amount=8),
                _candidate("afflicted", "card", entity_id="BALL_LIGHTNING", price=50, affliction="ENTANGLED"),
                _candidate("leave", "leave"),
            ],
        ))
        self.assertGreater(self.row(result, "sharp").score, self.row(result, "plain").score)
        self.assertIn("card_instance_modifier_unmodeled:BALL_LIGHTNING", self.row(result, "afflicted").data_gaps)

        knowledge = json.loads((ROOT / "data" / "knowledge.json").read_text(encoding="utf-8"))
        row = {
            "run": "hist-ench",
            "floor": 10,
            "gold_before": 300,
            "removals_before": 0,
            "scoring_view": view,
            "offers": {
                "cards": [
                    {"card": "GO_FOR_THE_EYES", "upgrades": 0, "enchantment": "SHARP", "enchantment_amount": 8},
                    {"card": "BALL_LIGHTNING", "upgrades": 0, "enchantment": None, "enchantment_amount": None,
                     "affliction": "ENTANGLED", "affliction_amount": 0},
                    {"card": "LEAP", "upgrades": 0},
                ],
                "relics": [],
                "potions": [],
            },
        }
        req = shop_request(row, rarities(knowledge))
        by_id = {c.candidate_id: c for c in req.candidates}
        self.assertEqual(by_id["card:0:GO_FOR_THE_EYES"].payload.get("enchantment"), "SHARP")
        self.assertEqual(by_id["card:0:GO_FOR_THE_EYES"].payload.get("enchantment_amount"), 8)
        self.assertEqual(by_id["card:1:BALL_LIGHTNING"].payload.get("affliction"), "ENTANGLED")
        self.assertEqual(by_id["card:1:BALL_LIGHTNING"].payload["affliction_amount"], 0)
        self.assertNotIn("enchantment", by_id["card:2:LEAP"].payload)
        self.assertNotIn("affliction", by_id["card:2:LEAP"].payload)
        self.assertNotIn("affliction_amount", by_id["card:2:LEAP"].payload)


if __name__ == "__main__":
    unittest.main()
