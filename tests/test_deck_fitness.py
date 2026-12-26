import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from advisor.decision_core import DecisionCandidate, DecisionRequest, PolicyRegistry, WorldState
from advisor.deck_edit import DeckEditPolicy
from advisor.deck_fitness import DECK_FITNESS_POLICY_VERSION, DeckFitnessPolicy
from advisor.golden_set import card_reward_request, load_golden_set, scoring_view
from advisor.scoring_preferences import ScoringPreferences
from storage.relational import RelationalRepository
from storage.release_database import build_release_database


ROOT = Path(__file__).resolve().parents[1]


def card(card_id, count=1, upgrades=0):
    return {
        "card": card_id, "count": count, "upgrades": upgrades,
        "enchantment": None, "enchantment_amount": None,
        "affliction": None, "affliction_amount": None,
    }


class DeckFitnessPolicyTests(unittest.TestCase):
    """v2 behaviour through the public policy entry and a real release DB."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        release = Path(cls.temporary.name) / "release.db"
        build_release_database(
            release, ROOT / "data" / "knowledge.json", ROOT / "data" / "community_scores.json"
        )
        cls.repository = RelationalRepository(str(release))
        example = json.loads(
            (ROOT / "protocol" / "state-event.example.json").read_text(encoding="utf-8")
        )
        cls.view = scoring_view(example)
        mapped = {s["id"]: s for s in load_golden_set()}
        cls.mapped_view = mapped["ironclad-f15-pommel-havoc-unrelenting"]["scoring_view"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def recommend(self, deck, offered, *, hp=80, relics=(), view=None, preferences=None):
        view = copy.deepcopy(view or self.mapped_view)
        view["state"].update({"deck": deck, "hp": hp, "max_hp": 80})
        view["state"]["relics"] = list(relics)
        view["state"]["relic_states"] = []
        template = view["candidates"][0]
        skip = next(c for c in view["candidates"] if c["candidate_id"] == "skip")
        candidates = []
        for index, card_id in enumerate(offered):
            candidate = copy.deepcopy(template)
            candidate.update(candidate_id=f"{index}:{card_id}", entity_id=card_id, label=card_id)
            candidate["payload"]["card"] = card_id
            candidates.append(candidate)
        view["candidates"] = [*candidates, copy.deepcopy(skip)]
        policy = DeckFitnessPolicy(self.repository, preferences or ScoringPreferences())
        return PolicyRegistry([policy]).recommend(card_reward_request(view))

    @staticmethod
    def scores(recommendation):
        return {row.candidate_id: row.score for row in recommendation.candidates}

    def test_reward_after_the_act_boss_uses_the_next_act_pools(self):
        # On the boss node no fight is left on this act's map; the next act's
        # pools and possible bosses are catalog facts, so the choice is scored.
        self.assertEqual(
            self.repository.next_act_boss_ids(["VANTOM_BOSS"]),
            ["THE_INSATIABLE_BOSS", "KNOWLEDGE_DEMON_BOSS", "KAISER_CRAB_BOSS"],
        )
        after_boss = {s["id"]: s for s in load_golden_set()}["silent-f17-adrenaline"]["scoring_view"]
        result = self.recommend(
            [card("STRIKE_SILENT", 5), card("DEFEND_SILENT", 5)], ["ADRENALINE"], view=after_boss,
        )
        self.assertNotEqual(result.status, "uncertain")
        self.assertIn("next_act_needs_from_pools", result.data_gaps)
        self.assertNotIn("situation_needs_unavailable", result.data_gaps)

    def test_missing_defense_makes_a_block_card_the_best_choice(self):
        result = self.recommend(
            [card("STRIKE_IRONCLAD", 9), card("BASH")], ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"]
        )
        scores = self.scores(result)
        self.assertGreater(scores["1:DEFEND_IRONCLAD"], scores["0:STRIKE_IRONCLAD"])
        top = next(r for r in result.candidates if r.candidate_id == "1:DEFEND_IRONCLAD").factors[0]
        self.assertIn("防御", top["message"])          # the card's name, not its id
        self.assertNotIn("DEFEND_IRONCLAD", top["message"])
        self.assertEqual(top["code"], "deck_fitness:defense")
        self.assertGreater(top["delta"], 0)

    def test_card_reward_label_falls_back_only_for_raw_ids(self):
        original = card_reward_request(self.mapped_view)
        cards = tuple(DecisionCandidate.create(
            f"{index}:{card_id}", {"card": card_id}, label=label, display_index=index,
        ) for index, (card_id, label) in enumerate((
            ("DEFEND_IRONCLAD", "defend_ironclad"),
            ("STRIKE_IRONCLAD", "Game title"),
            ("BASH", " "),
        )))
        policy = DeckFitnessPolicy(self.repository)
        expected = [self.repository.find_card(card_id)["name"] if index != 1 else "Game title"
                    for index, card_id in enumerate(("DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "BASH"))]
        for world in (original.world, replace(original.world, map=None)):
            with self.subTest(has_map=world.map is not None):
                result = policy.recommend(replace(original, world=world, candidates=cards))
                self.assertEqual([row.label for row in result.candidates], expected)

    def test_fool_upgrades_use_assembly_fitness_and_keep_every_target(self):
        original = card_reward_request(self.mapped_view)
        state = original.world.scoring_state()
        card_ids = ("STRIKE_FOOL", "DEFEND_FOOL", "FOOLISH_SHOT", "KI_HOP",
                    "CHO_FIRM", "CHO_BARBS", "WAH_SWEEP", "HEAVY_SHOT")
        counts = (5, 4, 1, 1, 1, 1, 1, 1)
        state.update(character="FOOL", deck=[card(cid, count) for cid, count in zip(card_ids, counts)],
                     relics=["SONG_BOW", "DOWSING_ROD"], relic_states=[])
        world = WorldState.create(run_id=original.world.run_id, sequence=original.world.sequence,
                                  state=state, map_context=state["map_context"])
        targets = [cid for cid, count in zip(card_ids, counts) for _ in range(count)]
        request = DecisionRequest.create(
            decision_id="fool-upgrade", decision_type="deck_edit", world=world,
            candidates=[DecisionCandidate.create(f"deck:{index}", {
                "candidate_kind": "deck_edit", "entity_id": cid, "operation": "upgrade",
                "upgrades": 0, "costs": [],
            }, label=cid) for index, cid in enumerate(targets)],
        )
        result = DeckEditPolicy(self.repository).recommend(request)
        self.assertEqual([row.candidate_id for row in result.candidates],
                         [candidate.candidate_id for candidate in request.candidates])
        for index, (cid, row) in enumerate(zip(targets, result.candidates)):
            with self.subTest(card=cid):
                self.assertIsNotNone(row.score, row.data_gaps)
                self.assertIn(self.repository.find_card(cid)["name"], row.factors[0]["message"])
                self.assertNotIn(cid, row.factors[0]["message"])
                self.assertEqual(row.score, result.candidates[targets.index(cid)].score)

    def test_upgrade_valuer_deduplicates_and_remove_uses_chinese_card_names(self):
        from advisor.deck_edit_value import DeckUpgradeValuer

        original = card_reward_request(self.mapped_view)
        state = original.world.scoring_state()
        card_ids = ("STRIKE_FOOL", "DEFEND_FOOL", "FOOLISH_SHOT", "KI_HOP",
                    "CHO_FIRM", "CHO_BARBS", "WAH_SWEEP", "HEAVY_SHOT")
        counts = (5, 4, 1, 1, 1, 1, 1, 1)
        state.update(character="FOOL", deck=[card(cid, count) for cid, count in zip(card_ids, counts)],
                     relics=["SONG_BOW", "DOWSING_ROD"], relic_states=[])
        world = WorldState.create(run_id=original.world.run_id, sequence=original.world.sequence,
                                  state=state, map_context=state["map_context"])
        targets = [cid for cid, count in zip(card_ids, counts) for _ in range(count)]
        request = DecisionRequest.create(
            decision_id="fool-dedup", decision_type="deck_edit", world=world,
            candidates=[DecisionCandidate.create(f"deck:{index}", {
                "candidate_kind": "deck_edit", "entity_id": cid, "operation": "upgrade",
                "upgrades": 0, "costs": [],
            }, label=cid) for index, cid in enumerate(targets)],
        )
        valuer = DeckUpgradeValuer(request, DeckFitnessPolicy(self.repository))
        calls = 0
        real_evaluate = valuer._evaluate

        def counted_evaluate(card_id, upgrades):
            nonlocal calls
            calls += 1
            return real_evaluate(card_id, upgrades)

        valuer._evaluate = counted_evaluate
        for cid in targets:
            valuer.value(cid, 0)
        self.assertEqual(calls, len(card_ids))

        remove_request = DecisionRequest.create(
            decision_id="fool-remove", decision_type="deck_edit", world=world,
            candidates=[DecisionCandidate.create(f"deck:{index}", {
                "candidate_kind": "deck_edit", "entity_id": cid, "operation": "remove",
                "upgrades": 0, "costs": [],
            }, label=cid) for index, cid in enumerate(card_ids[:2])],
        )
        removed = DeckEditPolicy(self.repository).recommend(remove_request)
        for cid, row in zip(card_ids[:2], removed.candidates):
            self.assertIsNotNone(row.score)
            self.assertIn(self.repository.find_card(cid)["name"], row.factors[0]["message"])
            self.assertNotIn(cid, row.factors[0]["message"])

    def test_a_card_must_beat_skipping_by_the_acts_margin(self):
        from advisor.deck_fitness import PARAMETERS_KEY, _pick_margin

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        self.assertEqual([_pick_margin(params, act) for act in (1, 2, 3, 4)], [1.0, 2.0, 3.0, 3.0])
        self.assertEqual(_pick_margin({}, 2), 0.0)
        deck = [card("STRIKE_IRONCLAD", 9), card("BASH")]
        result = self.recommend(deck, ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"])
        rows = {row.candidate_id: row for row in result.candidates}
        margin = next(f for f in rows["skip"].factors if f["code"] == "deck_fitness:pick_margin")
        self.assertEqual(margin["delta"], 1.0)
        self.assertIn("1 分", margin["message"])
        # Defend helps, but by less than the margin: skipping is recommended,
        # and the cards keep their own order below it.
        self.assertEqual((result.status, result.recommended_candidate_id), ("skip", "skip"))
        self.assertEqual([rows[c].rank for c in ("skip", "1:DEFEND_IRONCLAD", "0:STRIKE_IRONCLAD")], [1, 2, 3])
        # A card far better than the deck clears the margin.
        strong = self.recommend(
            [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4), card("BASH")], ["OFFERING"]
        )
        self.assertEqual(strong.recommended_candidate_id, "0:OFFERING")

    def test_low_hp_makes_defense_matter_more_without_inventing_a_bigger_need(self):
        deck = [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4), card("BASH")]
        full = self.recommend(deck, ["DEFEND_IRONCLAD"], hp=80)
        low = self.recommend(deck, ["DEFEND_IRONCLAD"], hp=20)

        def gain(result):
            return self.scores(result)["0:DEFEND_IRONCLAD"] - self.scores(result)["skip"]

        self.assertGreater(gain(low), gain(full))
        self.assertEqual(low.payload["needs"]["defense"], full.payload["needs"]["defense"])
        self.assertGreater(low.payload["weights"]["defense"], full.payload["weights"]["defense"])

    def test_skip_is_computed_and_a_marginal_card_can_fall_below_it(self):
        small = self.recommend(
            [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4), card("BASH")],
            ["STRIKE_IRONCLAD"],
        )
        bloated = self.recommend(
            [card("STRIKE_IRONCLAD", 12), card("DEFEND_IRONCLAD", 12), card("BASH", 2)],
            ["STRIKE_IRONCLAD"],
        )
        self.assertNotEqual(self.scores(small)["skip"], self.scores(bloated)["skip"])
        for result in (small, bloated):
            self.assertLess(self.scores(result)["0:STRIKE_IRONCLAD"], self.scores(result)["skip"])
            self.assertEqual(result.recommended_candidate_id, "skip")
            self.assertEqual(result.status, "skip")

    def test_scores_have_one_decimal_and_no_community_prior(self):
        result = self.recommend([card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4)], ["BASH"])
        self.assertEqual(result.policy_version, DECK_FITNESS_POLICY_VERSION)
        for row in result.candidates:
            self.assertEqual(row.score, round(row.score, 1))
            self.assertTrue(0 <= row.score <= 100)
            self.assertFalse(any("community" in f["code"] or "tier" in f["code"] for f in row.factors))

    def test_unknown_candidate_gets_no_score_and_is_not_ranked(self):
        result = self.recommend(
            [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4)], ["UNREVIEWED_CARD", "DEFEND_IRONCLAD"]
        )
        taunt = next(r for r in result.candidates if r.candidate_id == "0:UNREVIEWED_CARD")
        self.assertIsNone(taunt.score)
        self.assertIsNone(taunt.rank)
        self.assertEqual(taunt.factors[0]["code"], "insufficient_data")
        self.assertIn("card_fact_missing:UNREVIEWED_CARD", result.data_gaps)
        defend = next(r for r in result.candidates if r.candidate_id == "1:DEFEND_IRONCLAD")
        self.assertIsNotNone(defend.rank)
        self.assertNotEqual(result.recommended_candidate_id, "0:UNREVIEWED_CARD")

    def test_all_unknown_candidates_leave_the_decision_uncertain(self):
        result = self.recommend([card("STRIKE_IRONCLAD", 5)], ["UNREVIEWED_CARD", "UNREVIEWED_CARD_B"])
        self.assertEqual(result.status, "uncertain")
        self.assertIsNone(result.recommended_candidate_id)
        self.assertIsNotNone(self.scores(result)["skip"])

    def test_unknown_deck_cards_only_dilute_and_are_disclosed(self):
        known = self.recommend([card("STRIKE_IRONCLAD", 5)], ["DEFEND_IRONCLAD"])
        diluted = self.recommend([card("STRIKE_IRONCLAD", 5), card("UNREVIEWED_CARD", 5)], ["DEFEND_IRONCLAD"])
        self.assertLess(self.scores(diluted)["skip"], self.scores(known)["skip"])
        defend = next(r for r in diluted.candidates if r.candidate_id == "0:DEFEND_IRONCLAD")
        # One line for the drawer, then the detailed note naming the cards.
        self.assertEqual(defend.factors[0]["code"], "estimate_scope")
        self.assertIn("未完整计入评分", defend.factors[0]["message"])
        detail = next(f for f in defend.factors if f["code"] == "unmodeled_deck_cards")
        self.assertIn("UNREVIEWED_CARD", detail["message"])
        self.assertEqual(defend.dimensions["data_completeness"], 0.0)

    def test_survival_preference_raises_the_value_of_defense_once(self):
        deck = [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 2)]
        neutral = self.recommend(deck, ["DEFEND_IRONCLAD"])
        survival = self.recommend(
            deck, ["DEFEND_IRONCLAD"],
            preferences=ScoringPreferences(survival=1.25),
        )
        # Exactly one multiplication of the defense need weight, nothing else.
        self.assertAlmostEqual(
            survival.payload["weights"]["defense"], neutral.payload["weights"]["defense"] * 1.25
        )
        self.assertEqual(
            {k: v for k, v in survival.payload["weights"].items() if k != "defense"},
            {k: v for k, v in neutral.payload["weights"].items() if k != "defense"},
        )

        def gain(result):
            return self.scores(result)["0:DEFEND_IRONCLAD"] - self.scores(result)["skip"]

        self.assertGreater(gain(survival), gain(neutral))

    def test_needs_follow_the_recommended_route_when_the_map_is_known(self):
        deck = [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4)]
        mapped = self.recommend(deck, ["DEFEND_IRONCLAD"])
        self.assertNotIn("route_context_missing", mapped.data_gaps)
        self.assertIn("BOSS", mapped.payload["fight_mix"])

    def test_without_a_map_needs_are_unknown_and_nothing_is_scored(self):
        result = self.recommend(
            [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4)], ["DEFEND_IRONCLAD"],
            view=self.view,
        )
        self.assertEqual(result.status, "uncertain")
        self.assertIn("situation_needs_unavailable", result.data_gaps)
        self.assertTrue(all(row.score is None for row in result.candidates))


if __name__ == "__main__":
    unittest.main()


class DeckFitnessRuleTests(unittest.TestCase):
    """Two spec rules checked directly, as no single deck isolates them."""

    def test_a_shortfall_always_costs_more_than_the_same_surplus_earns(self):
        from advisor.deck_fitness import DIMENSIONS, Needs, fitness

        params = {"satisfaction_cap": 3.0, "surplus_slope": 0.25}
        needs = Needs(
            values={d: 10.0 for d in DIMENSIONS},
            weights={d: (1.0 if d == "defense" else 0.0) for d in DIMENSIONS},
            fight_turns=4.0, extra_enemies=0.0, incoming_attack=0.0, fight_mix={},
        )

        def value(defense):
            return fitness({d: (defense if d == "defense" else 0.0) for d in DIMENSIONS},
                           needs, params).raw

        for below in (0.0, 5.0, 8.0, 9.0, 9.5):
            step = 0.5
            self.assertGreater(value(below + step) - value(below),
                               value(10.0 + step) - value(10.0))

    def test_killing_faster_shrinks_the_unblocked_damage(self):
        from advisor.deck_fitness import DIMENSIONS, Needs, fight_tempo, fitness

        params = {"satisfaction_cap": 3.0, "surplus_slope": 0.25, "fight_tempo": {"min": 0.5, "max": 2.0}}
        needs = Needs(
            values={d: 10.0 for d in DIMENSIONS},
            weights={d: (1.0 if d == "defense" else 0.0) for d in DIMENSIONS},
            fight_turns=4.0, extra_enemies=0.0, incoming_attack=0.0, fight_mix={},
        )

        def deck(damage, block):
            return {d: {"frontload": damage, "defense": block}.get(d, 0.0) for d in DIMENSIONS}

        # Half the block need is missing. Damage equal to the need: nominal length.
        nominal = fitness(deck(10.0, 5.0), needs, params)
        self.assertEqual(nominal.tempo, 1.0)
        # Twice the damage halves the fight and the damage taken; half doubles it.
        self.assertGreater(fitness(deck(20.0, 5.0), needs, params).terms["defense"], nominal.terms["defense"])
        self.assertLess(fitness(deck(5.0, 5.0), needs, params).terms["defense"], nominal.terms["defense"])
        # Bounded, and growth damage counts as damage.
        self.assertEqual(fight_tempo(deck(1000.0, 0.0), needs, params), 0.5)
        self.assertEqual(fight_tempo(deck(0.0, 0.0), needs, params), 2.0)
        self.assertEqual(fight_tempo({**deck(5.0, 0.0), "scaling": 5.0}, needs, params), 1.0)
        # A fully met block need takes no damage whatever the length.
        self.assertEqual(fitness(deck(5.0, 10.0), needs, params).terms["defense"],
                         fitness(deck(20.0, 10.0), needs, params).terms["defense"])
        # Without the parameter the length has no effect.
        plain = {"satisfaction_cap": 3.0, "surplus_slope": 0.25}
        self.assertEqual(fitness(deck(20.0, 5.0), needs, plain).terms["defense"],
                         fitness(deck(5.0, 5.0), needs, plain).terms["defense"])

    def test_fallback_counts_only_fights_on_paths_to_the_boss(self):
        from advisor.deck_fitness import _reachable_fight_share
        from advisor.decision_core import WorldMap

        world_map = WorldMap.create({
            "nodes": [
                {"node_id": "1:0", "kind": "MONSTER", "row": 1, "col": 0, "edges": ["2:0"]},
                {"node_id": "1:1", "kind": "ELITE", "row": 1, "col": 1, "edges": ["2:0"]},
                {"node_id": "1:2", "kind": "ELITE", "row": 1, "col": 2, "edges": []},
                {"node_id": "2:0", "kind": "BOSS", "row": 2, "col": 0, "edges": []},
            ],
            "player_row": 0,
            "available_next_node_ids": ["1:0", "1:1"],
            "boss_node_ids": ["2:0"],
        })
        share = _reachable_fight_share(world_map)
        # Two equally likely paths: half a monster, half an elite, one boss.
        # The dead-end elite 1:2 is unreachable from the next nodes' paths.
        self.assertEqual(share, {"MONSTER": 0.5, "ELITE": 0.5, "BOSS": 1.0})


class RelicMechanicTests(unittest.TestCase):
    """Relic facts change capabilities only through their reviewed mechanics.

    Facts here are patched copies of real catalog entries (same fingerprints),
    so each rule is exercised without depending on later review batches.
    """

    PATCHES = {
        # Combat-start block, like Anchor.
        "relics:ANCHOR": {"category": "baseline", "mechanics": [
            {"when": "combat_start", "effect": {"kind": "block", "amount": 30}},
        ]},
        # Block every third attack in a turn, like Ornamental Fan.
        "relics:ORNAMENTAL_FAN": {"category": "trigger", "mechanics": [
            {"when": "card_played", "filter": {"card_type": "Attack"}, "every": 3,
             "counter": "turn", "effect": {"kind": "block", "amount": 4}},
        ]},
        # Skills are upgraded as they are added to the deck, like Toxic Egg.
        "relics:TOXIC_EGG": {"category": "trigger", "mechanics": [
            {"modifier": "card_added_to_deck", "filter": {"card_type": "Skill"}, "upgrade": True},
        ]},
        # Never reviewed: disclosed as missing, contributes nothing.
        "relics:SNECKO_SKULL": {"status": "unreviewed"},
        # A mechanic the engine cannot convert must be disclosed, not guessed.
        "relics:CRACKED_CORE": {"category": "baseline", "mechanics": [
            {"when": "combat_start", "effect": {"kind": "test_only_unmodeled", "amount": 1}},
        ]},
    }

    @classmethod
    def setUpClass(cls):
        from storage.assembly_facts import load_facts

        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        facts = load_facts()
        for entry in facts["entities"]:
            patch = cls.PATCHES.get(entry["entity_key"])
            if patch:
                entry.update({"status": "converted", "evidence": ["test patch"], **patch})
        facts_path = root / "facts.json"
        facts_path.write_text(json.dumps(facts), encoding="utf-8")
        release = root / "release.db"
        build_release_database(
            release, ROOT / "data" / "knowledge.json", ROOT / "data" / "community_scores.json",
            assembly_facts_path=facts_path,
        )
        cls.helper = DeckFitnessPolicyTests()
        cls.helper.repository = RelationalRepository(str(release))
        cls.helper.mapped_view = {
            s["id"]: s for s in load_golden_set()
        }["ironclad-f15-pommel-havoc-unrelenting"]["scoring_view"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def gain(self, offered, relics, deck=None):
        deck = deck or [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4), card("BASH")]
        result = self.helper.recommend(deck, [offered], relics=relics)
        scores = self.helper.scores(result)
        return scores[f"0:{offered}"] - scores["skip"], result

    def test_irrelevant_relics_leave_scores_unchanged(self):
        without, _ = self.gain("DEFEND_IRONCLAD", ())
        with_paint, result = self.gain("DEFEND_IRONCLAD", ("WAR_PAINT",))
        self.assertAlmostEqual(without, with_paint)
        self.assertFalse(any("WAR_PAINT" in gap for gap in result.data_gaps))

    def test_baseline_block_makes_more_block_less_valuable(self):
        without, _ = self.gain("DEFEND_IRONCLAD", ())
        with_anchor, _ = self.gain("DEFEND_IRONCLAD", ("ANCHOR",))
        self.assertLess(with_anchor, without)

    def test_attack_trigger_relic_raises_the_value_of_attacks(self):
        deck = [card("STRIKE_IRONCLAD", 4), card("DEFEND_IRONCLAD", 1)]
        without, _ = self.gain("STRIKE_IRONCLAD", (), deck)
        with_fan, _ = self.gain("STRIKE_IRONCLAD", ("ORNAMENTAL_FAN",), deck)
        self.assertGreater(with_fan, without)

    def test_card_added_modifier_scores_the_upgraded_card(self):
        without, _ = self.gain("DEFEND_IRONCLAD", ())
        with_egg, _ = self.gain("DEFEND_IRONCLAD", ("TOXIC_EGG",))
        self.assertGreater(with_egg, without)

    def test_unsupported_relic_mechanics_are_disclosed(self):
        _, result = self.gain("DEFEND_IRONCLAD", ("CRACKED_CORE",))
        self.assertIn("relic_mechanic_unsupported:CRACKED_CORE:effect:test_only_unmodeled", result.data_gaps)
        defend = next(r for r in result.candidates if r.candidate_id == "0:DEFEND_IRONCLAD")
        self.assertEqual(defend.factors[0]["code"], "estimate_scope")
        self.assertIn("1 件遗物", defend.factors[0]["message"])
        self.assertTrue(any(f["code"] == "unmodeled_relics" for f in defend.factors))

    def test_unreviewed_relics_are_disclosed_and_never_scored(self):
        without, _ = self.gain("DEFEND_IRONCLAD", ())
        with_skull, result = self.gain("DEFEND_IRONCLAD", ("SNECKO_SKULL",))
        self.assertAlmostEqual(without, with_skull)
        self.assertIn("relic_fact_missing:SNECKO_SKULL", result.data_gaps)

    def test_relics_that_change_the_take_or_skip_choice_are_disclosed(self):
        # Pael's Wing rewards skipping; its value is a random future relic.
        _, result = self.gain("DEFEND_IRONCLAD", ("PAELS_WING",))
        self.assertIn("relic_mechanic_unsupported:PAELS_WING:card_reward_choice", result.data_gaps)
        skip = next(r for r in result.candidates if r.candidate_id == "skip")
        self.assertEqual(skip.factors[0]["code"], "estimate_scope")
        detail = next(f for f in skip.factors if f["code"] == "unmodeled_relics")
        self.assertIn("佩尔之翼", detail["message"])


class CardMechanicTests(unittest.TestCase):
    """Reviewed IRONCLAD facts: powers and state-dependent amounts."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.helper = DeckFitnessPolicyTests()

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def gain(self, offered, deck):
        result = self.helper.recommend(deck, [offered])
        scores = self.helper.scores(result)
        return scores[f"0:{offered}"] - scores["skip"], result

    def test_perfected_strike_deals_more_with_more_strikes(self):
        # Compared on the damage it adds: the score gain also depends on how
        # much damage the deck still lacks.
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        repository = self.helper.repository
        params = repository.mechanic_constant(PARAMETERS_KEY)
        situation = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0)

        def added_damage(strikes):
            deck = [card_profile(repository, cid, 0)[0]
                    for cid in ["STRIKE_IRONCLAD"] * strikes + ["DEFEND_IRONCLAD"] * (7 - strikes)]
            perfected = card_profile(repository, "PERFECTED_STRIKE", 0)[0]
            base = deck_capabilities(deck, (), situation, params)[0]["frontload"]
            return deck_capabilities([*deck, perfected], (), situation, params)[0]["frontload"] - base

        self.assertGreater(added_damage(5), added_damage(1))

    def test_body_slam_is_worth_more_in_a_block_heavy_deck(self):
        block, _ = self.gain("BODY_SLAM", [card("DEFEND_IRONCLAD", 7), card("STRIKE_IRONCLAD", 1)])
        attack, _ = self.gain("BODY_SLAM", [card("DEFEND_IRONCLAD", 1), card("STRIKE_IRONCLAD", 7)])
        self.assertGreater(block, attack)

    def test_demon_form_counts_as_growth_through_its_power(self):
        _, result = self.gain("DEMON_FORM", [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4)])
        demon = next(r for r in result.candidates if r.candidate_id == "0:DEMON_FORM")
        scaling = [f for f in demon.factors if f["code"] == "deck_fitness:scaling"]
        self.assertTrue(scaling and scaling[0]["delta"] > 0)
        self.assertFalse(demon.data_gaps)

    def test_partially_modeled_cards_are_scored_and_disclosed(self):
        _, result = self.gain("HAVOC", [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4)])
        havoc = next(r for r in result.candidates if r.candidate_id == "0:HAVOC")
        self.assertIsNotNone(havoc.score)
        self.assertEqual(havoc.factors[0]["code"], "unmodeled_mechanic")
        self.assertIn("card_effect_unsupported:HAVOC:effect:auto_play_card", havoc.data_gaps)
        self.assertEqual(havoc.dimensions["data_completeness"], 0.0)
        # Class-pool add_card (e.g. Infernal Blade) is now fully modeled via pool mean.
        _, blade_result = self.gain("INFERNAL_BLADE", [card("STRIKE_IRONCLAD", 5), card("DEFEND_IRONCLAD", 4)])
        blade = next(r for r in blade_result.candidates if r.candidate_id == "0:INFERNAL_BLADE")
        self.assertEqual(blade.data_gaps, ())
        self.assertEqual(blade.dimensions["data_completeness"], 1.0)

    def test_a_repeated_unsupported_effect_is_one_gap(self):
        # A card may repeat one unsupported effect: the gap is listed once.
        _, result = self.gain("MALAISE", [card("STRIKE_SILENT", 4), card("DEFEND_SILENT", 4)])
        malaise = next(r for r in result.candidates if r.candidate_id == "0:MALAISE")
        self.assertTrue(malaise.data_gaps)
        self.assertEqual(len(malaise.data_gaps), len(set(malaise.data_gaps)))


class GeneratedCardTests(unittest.TestCase):
    """add_card: named generated cards are played or dilute the deck."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.helper = DeckFitnessPolicyTests()

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def candidate(self, offered, deck):
        result = self.helper.recommend(deck, [offered])
        return next(r for r in result.candidates if r.candidate_id == f"0:{offered}")

    def test_shivs_sent_to_hand_count_as_attacks(self):
        dance = self.candidate("BLADE_DANCE", [card("STRIKE_SILENT", 5), card("DEFEND_SILENT", 5)])
        self.assertFalse([g for g in dance.data_gaps if "add_card" in g])
        frontload = [f for f in dance.factors if f["code"] == "deck_fitness:frontload"]
        self.assertTrue(frontload and frontload[0]["delta"] > 0)

    def test_status_cards_sent_to_a_pile_dilute_the_deck(self):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        # Enough energy for every draw: an energy-bound deck plays the same
        # number of Strikes however diluted its draws are.
        params = {**self.helper.repository.mechanic_constant(PARAMETERS_KEY), "base_energy": 10}
        boost, _ = card_profile(self.helper.repository, "BOOST_AWAY", 0)
        self.assertEqual([g.profile.card_id for g in boost.generates], ["DAZED"])
        self.assertEqual(boost.generates[0].destination, "discard")
        situation = Situation(6.0, 0.5, 10.0, {"MONSTER": 1.0}, 1.0, 0)
        strike, _ = card_profile(self.helper.repository, "STRIKE_SILENT", 0)
        deck = [strike] * 8
        base, _ = deck_capabilities([*deck, boost], (), situation, params)
        without, _ = deck_capabilities([*deck, replace_generates(boost)], (), situation, params)
        # Dazed copies in the discard pile lower every other card's draw rate.
        self.assertLess(base["frontload"], without["frontload"])


def replace_generates(profile):
    import dataclasses
    return dataclasses.replace(profile, generates=())


class NextTurnPowerTests(unittest.TestCase):
    """Until-triggered powers that fire once at the next turn start."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.helper = DeckFitnessPolicyTests()

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def test_next_turn_energy_draw_and_block_resolve_like_this_turn(self):
        from advisor.deck_mechanics import power_use

        repository = self.helper.repository
        energy, gaps = power_use(repository, "EnergyNextTurn", 2)
        self.assertEqual((energy.duration, gaps), ("this_turn", ()))
        self.assertEqual(energy.mechanics[0]["effect"], {"kind": "energy", "amount": 2.0})
        draw, _ = power_use(repository, "DrawCardsNextTurn", 2)
        self.assertEqual(draw.mechanics, ({"modifier": "hand_draw", "add": 2.0},))
        # Consumed by a later play, not by the next turn: still a gap.
        free, gaps = power_use(repository, "FreeAttack", 1)
        self.assertIsNone(free)
        self.assertEqual(gaps, ("power_duration_unsupported:FREE_ATTACK:until_triggered",))


class MoveCardTests(unittest.TestCase):
    def test_choosing_cards_into_the_hand_counts_as_drawing_them(self):
        from advisor.deck_mechanics import _move_to_hand

        dredge = {"kind": "move_card", "choice": "choose", "count": 3, "destination": "hand", "from": "discard"}
        self.assertEqual(_move_to_hand(dredge, False), {"kind": "draw", "amount": 3.0})
        neow = {**dredge, "count": 2, "count_upgrade": 1}
        self.assertEqual(_move_to_hand(neow, True)["amount"], 3.0)
        # Top-decking, moving itself, or filtered sets are not converted.
        headbutt = {"kind": "move_card", "choice": "choose", "count": 1, "destination": "draw",
                    "position": "top", "source": "discard"}
        self.assertIsNone(_move_to_hand(headbutt, False))
        all_for_one = {"kind": "move_card", "choice": "all", "count": None, "destination": "hand",
                       "filter": {"cost": 0}, "from": "discard"}
        self.assertIsNone(_move_to_hand(all_for_one, False))


class StarTests(unittest.TestCase):
    """Stars carry over between turns; star cards share the fight's stars."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def frontload(self, extra):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0] for cid in ["STRIKE_REGENT"] * 5 + extra]
        capabilities, _ = deck_capabilities(deck, (), Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0), params)
        return capabilities["frontload"]

    def test_a_star_card_needs_star_income(self):
        base = self.frontload([])
        self.assertAlmostEqual(self.frontload(["GAMMA_BLAST"]), base, places=6)
        self.assertGreater(
            self.frontload(["GLOW", "GAMMA_BLAST"]), self.frontload(["GLOW"])
        )


class OrbTests(unittest.TestCase):
    """Channeled orbs from reviewed orb facts (OrbCmd.Channel semantics)."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def capabilities(self, extra, slots=3.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import ORB_TYPES, Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        orbs = {orb: self.repository.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        deck = [card_profile(self.repository, cid, 0)[0] for cid in ["STRIKE_DEFECT"] * 4 + extra]
        situation = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, orb_slots=slots, orbs=orbs)
        capabilities, gaps = deck_capabilities(deck, (), situation, params)
        self.assertFalse([g for g in gaps if "orb" in g])
        return capabilities

    def test_lightning_adds_damage_and_frost_adds_block(self):
        base = self.capabilities([])
        self.assertGreater(self.capabilities(["ZAP"])["frontload"], base["frontload"])
        self.assertGreater(self.capabilities(["GLACIER"])["defense"], base["defense"] + 0.1)

    def test_focus_raises_orb_values(self):
        # Same size and energy: Defragment versus a 1-cost card with no damage.
        zaps = self.capabilities(["ZAP", "ZAP", "DEFEND_DEFECT"])
        focused = self.capabilities(["ZAP", "ZAP", "DEFRAGMENT"])
        self.assertGreater(focused["frontload"], zaps["frontload"])

    def test_a_character_without_slots_holds_one_orb(self):
        self.assertGreater(
            self.capabilities(["ZAP", "ZAP", "ZAP"], slots=3.0)["frontload"],
            self.capabilities(["ZAP", "ZAP", "ZAP"], slots=0.0)["frontload"],
        )


class CostRuleTests(unittest.TestCase):
    """Cost changes driven by the card's own plays, draws or same-turn plays."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def test_rules_parse_from_reviewed_facts(self):
        from advisor.deck_mechanics import card_profile

        expected = {
            "MOMENTUM_STRIKE": ("after_first", 0.0),
            "MODDED": ("per_own_play", 1.0),
            "KINGLY_KICK": ("per_own_draw", -1.0),
            "PINPOINT": ("per_type_this_turn", -1.0, "Skill"),
        }
        for card_id, rule in expected.items():
            profile, gaps = card_profile(self.repository, card_id, 0)
            self.assertEqual(profile.cost_rule, rule, card_id)
            self.assertNotIn(f"card_effect_unsupported:{card_id}:cost_modifier", gaps)
        # The recorded IL call settles the sign: AddThisCombat(-1).
        sleeve, _ = card_profile(self.repository, "UP_MY_SLEEVE", 0)
        self.assertEqual(sleeve.cost_rule, ("per_own_play", -1.0))
        self.assertEqual(card_profile(self.repository, "FLATTEN", 0)[0].cost_rule, ("free_if_osty_attacked",))
        self.assertEqual(card_profile(self.repository, "ROCKET_PUNCH", 0)[0].cost_rule, ("per_status_generated", -1.0))
        # A rule the engine has no source for stays a disclosed gap.
        _, gaps = card_profile(self.repository, "BANSHEES_CRY", 0)
        self.assertIn("card_effect_unsupported:BANSHEES_CRY:cost_modifier", gaps)

    def test_a_card_that_becomes_free_frees_energy_for_the_rest(self):
        import dataclasses

        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        momentum, _ = card_profile(self.repository, "MOMENTUM_STRIKE", 0)
        strike, _ = card_profile(self.repository, "STRIKE_DEFECT", 0)
        situation = Situation(7.0, 0.0, 10.0, {"BOSS": 1.0}, 1.0, 0)
        with_rule, _ = deck_capabilities([momentum, momentum, strike, strike, strike], (), situation, params)
        plain = dataclasses.replace(momentum, cost_rule=None)
        without, _ = deck_capabilities([plain, plain, strike, strike, strike], (), situation, params)
        self.assertGreater(with_rule["frontload"], without["frontload"])

    def test_upgrade_adds_to_a_card_count(self):
        from advisor.deck_mechanics import card_profile

        prepared, _ = card_profile(self.repository, "PREPARED", 1)
        discard = next(e for e in prepared.effects if e["kind"] == "discard")
        self.assertEqual(discard["count"], 2.0)


class OstyAndDoomTests(unittest.TestCase):
    """Summoned Osty soaks unblocked attacks and attacks only while alive."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def capabilities(self, extra, relics=()):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities, relic_profile

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0]
                for cid in ["STRIKE_NECROBINDER"] * 4 + ["DEFEND_NECROBINDER"] * 4 + extra]
        relic_profiles = [relic_profile(self.repository, r)[0] for r in relics]
        situation = Situation(6.0, 0.0, 14.0, {"MONSTER": 1.0}, 1.0, 0)
        return deck_capabilities(deck, relic_profiles, situation, params)[0]

    def test_summoned_osty_takes_unblocked_attack_damage(self):
        # Summoning 5 HP soaks about as much as 5 block for the same energy.
        self.assertGreater(self.capabilities(["BODYGUARD"])["defense"], self.capabilities(["STRIKE_NECROBINDER"])["defense"])
        self.assertAlmostEqual(
            self.capabilities(["BODYGUARD"])["defense"], self.capabilities(["DEFEND_NECROBINDER"])["defense"], places=6
        )

    def test_osty_attacks_need_a_summoned_osty(self):
        without = self.capabilities(["POKE", "POKE"])
        with_osty = self.capabilities(["POKE", "POKE"], relics=("BOUND_PHYLACTERY",))
        self.assertGreater(with_osty["frontload"], without["frontload"])

    def test_doom_stands_in_for_damage(self):
        self.assertGreater(self.capabilities(["SCOURGE"])["frontload"], self.capabilities(["DEFEND_NECROBINDER"])["frontload"])


class SlyTests(unittest.TestCase):
    """A Sly card discarded by an effect is played for free."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def frontload(self, extra):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0]
                for cid in ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5 + extra]
        return deck_capabilities(deck, (), Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0), params)[0]["frontload"]

    def test_discard_effects_raise_the_value_of_sly_cards(self):
        sly_gain_without = self.frontload(["RICOCHET"]) - self.frontload([])
        sly_gain_with = self.frontload(["PREPARED", "RICOCHET"]) - self.frontload(["PREPARED"])
        self.assertGreater(sly_gain_with, sly_gain_without)


class EnemyStrengthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def test_temporary_strength_loss_reduces_incoming_damage(self):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        wail, gaps = card_profile(self.repository, "PIERCING_WAIL", 0)
        self.assertEqual(gaps, ())
        self.assertEqual(wail.effects[0]["kind"], "enemy_strength_down")
        self.assertEqual(wail.effects[0]["lasting"], "turn")
        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        strike, _ = card_profile(self.repository, "STRIKE_SILENT", 0)
        situation = Situation(6.0, 1.0, 12.0, {"MONSTER": 1.0}, 1.0, 0)
        with_wail, _ = deck_capabilities([strike] * 6 + [wail], (), situation, params)
        without, _ = deck_capabilities([strike] * 7, (), situation, params)
        self.assertGreater(with_wail["defense"], without["defense"])


class ConfidenceAndNearTieTests(unittest.TestCase):
    """Confidence is low only when gaps could change the pick; near ties are disclosed."""

    PARAMS = {"confidence_gap_allowance": 1.0, "near_tie_points": 0.5}

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.helper = DeckFitnessPolicyTests()
        cls.golden = {s["id"]: s for s in load_golden_set()}

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def confidence(self, shown, partly=(), unscored=False, warnings=False):
        from advisor.deck_fitness import _recommendation_confidence

        ranked = sorted(shown, key=lambda cid: -shown[cid])
        return _recommendation_confidence(shown, ranked, list(partly), unscored, warnings, self.PARAMS)

    def recommend(self, situation_id):
        view = self.golden[situation_id]["scoring_view"]
        return PolicyRegistry([DeckFitnessPolicy(self.helper.repository)]).recommend(card_reward_request(view))

    def test_without_skip_a_card_is_recommended(self):
        # A reward that cannot be skipped: the Mod sends no skip row. Every
        # golden situation whose answer is skip then gets a card.
        situations = [s for s in self.golden.values() if s["best"] == ["skip"]]
        self.assertTrue(situations)
        policy = PolicyRegistry([DeckFitnessPolicy(self.helper.repository)])
        for situation in situations:
            view = copy.deepcopy(situation["scoring_view"])
            view["decision"]["can_skip"] = False
            view["candidates"] = [c for c in view["candidates"] if c["candidate_id"] != "skip"]
            with self.subTest(situation=situation["id"]):
                result = policy.recommend(card_reward_request(view))
                self.assertEqual(result.status, "recommend")
                self.assertNotIn("skip", [row.candidate_id for row in result.candidates])
                self.assertIn(result.recommended_candidate_id, [c["candidate_id"] for c in view["candidates"]])

    def test_a_clear_lead_is_medium_even_with_gaps_on_the_pick_itself(self):
        self.assertEqual(self.confidence({"a": 60.0, "skip": 58.0, "b": 57.0}), "medium")
        # Missing effects only add value: a gap on the pick cannot overturn it.
        self.assertEqual(self.confidence({"a": 60.0, "skip": 58.0}, partly=["a"]), "medium")
        # A partly scored rival out of reach of the allowance does not lower it.
        self.assertEqual(self.confidence({"a": 60.0, "skip": 58.0, "b": 58.9}, partly=["b"]), "medium")

    def test_gaps_that_could_change_the_pick_make_it_low(self):
        self.assertEqual(self.confidence({"a": 60.0, "skip": 59.6}), "low")          # near tie
        self.assertEqual(self.confidence({"a": 60.0, "skip": 58.0, "b": 59.0}, partly=["b"]), "low")
        self.assertEqual(self.confidence({"a": 60.0, "skip": 58.0}, unscored=True), "low")
        self.assertEqual(self.confidence({"a": 60.0, "skip": 58.0}, warnings=True), "low")
        self.assertEqual(self.confidence({}), "low")

    def test_near_tie_note_on_both_top_rows(self):
        # Skip 0.1 ahead of CHILL (with the act's pick margin).
        result = self.recommend("defect-8080-f13-gunk-up")
        rows = {row.candidate_id: row for row in result.candidates}
        best = result.recommended_candidate_id
        runner = next(r.candidate_id for r in result.candidates if r.rank == 2)
        gap = round(rows[best].score - rows[runner].score, 1)
        self.assertLess(gap, 0.5)
        self.assertEqual(result.confidence, "low")
        for cid in (best, runner):
            note = rows[cid].factors[0]
            self.assertEqual((note["code"], note["delta"]), ("deck_fitness:near_tie", 0.0))
            if gap == 0.0:
                self.assertIn("同分", note["message"])
            else:
                self.assertIn(f"{gap:.1f} 分", note["message"])
            self.assertNotIn("CHILL", note["message"])                # card names, not ids
        card_row = runner if best == "skip" else best             # the note on the card names skip
        self.assertIn("跳过", rows[card_row].factors[0]["message"])
        for row in result.candidates:
            if row.candidate_id not in (best, runner):
                self.assertFalse(any(f["code"] == "deck_fitness:near_tie" for f in row.factors))

    def test_a_clear_lead_has_no_near_tie_note_and_medium_confidence(self):
        result = self.recommend("defect-8080-f17-skip")
        self.assertTrue(result.data_gaps)           # gaps exist, yet none can change the pick
        self.assertEqual(result.confidence, "medium")
        self.assertFalse(any(
            f["code"] == "deck_fitness:near_tie" for row in result.candidates for f in row.factors
        ))

    def test_confidence_parameters_are_required_and_non_negative(self):
        from advisor.deck_fitness import PARAMETERS_KEY, _parameter_gaps

        params = dict(self.helper.repository.mechanic_constant(PARAMETERS_KEY))
        self.assertEqual(_parameter_gaps(params), ())
        for key in ("confidence_gap_allowance", "near_tie_points"):
            missing = {k: v for k, v in params.items() if k != key}
            self.assertEqual(_parameter_gaps(missing), (f"deck_fitness_parameter_missing:{key}",))
            for bad in (-0.1, "1"):
                self.assertEqual(
                    _parameter_gaps({**params, key: bad}), (f"deck_fitness_parameter_invalid:{key}",)
                )


class LookaheadAndSynergyTests(unittest.TestCase):
    """Spec 2.8 addendum (2026-10-09): lookahead and synergy notes."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.helper = DeckFitnessPolicyTests()

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def test_lookahead_is_reproducible_and_disclosed(self):
        view = {s["id"]: s for s in load_golden_set()}["silent-f3-ricochet"]["scoring_view"]
        first = PolicyRegistry([DeckFitnessPolicy(self.helper.repository)]).recommend(card_reward_request(view))
        again = PolicyRegistry([DeckFitnessPolicy(self.helper.repository)]).recommend(card_reward_request(view))
        self.assertEqual(
            [(c.candidate_id, c.score) for c in first.candidates],
            [(c.candidate_id, c.score) for c in again.candidates],
        )
        skip = next(c for c in first.candidates if c.candidate_id == "skip")
        self.assertTrue(any(f["code"] == "deck_fitness:lookahead" for f in skip.factors))

    def test_synergy_is_explained_but_never_scored(self):
        view = {s["id"]: s for s in load_golden_set()}["silent-f3-ricochet"]["scoring_view"]
        result = PolicyRegistry([DeckFitnessPolicy(self.helper.repository)]).recommend(card_reward_request(view))
        ricochet = next(c for c in result.candidates if c.candidate_id == "2:RICOCHET")
        notes = [f for f in ricochet.factors if f["code"] == "deck_fitness:synergy"]
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["delta"], 0.0)
        self.assertNotIn("STRIKE_SILENT", notes[0]["message"])


class GapRoundOneTests(unittest.TestCase):
    """X-hit attacks, applies_to notes and card_drawn triggers."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def run_deck(self, ids):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0] for cid in ids]
        return deck_capabilities(deck, (), Situation(6.0, 1.0, 10.0, {"MONSTER": 1.0}, 1.0, 0), params)

    def test_whirlwind_hits_once_per_energy_and_each_hit_takes_strength(self):
        from advisor.deck_mechanics import card_profile

        whirlwind, gaps = card_profile(self.repository, "WHIRLWIND", 0)
        self.assertEqual(gaps, ())
        base, _ = self.run_deck(["WHIRLWIND", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"])
        self.assertGreater(base["aoe"], 0.0)

    def test_self_applied_temporary_focus_is_supported(self):
        from advisor.deck_mechanics import power_use

        hotfix, gaps = power_use(self.repository, "Hotfix", 2)
        self.assertEqual(gaps, ())
        self.assertEqual(hotfix.mechanics[0]["modifier"], "focus")

    def test_card_drawn_triggers_follow_the_drawn_share(self):
        from advisor.deck_mechanics import unsupported_reason

        self.assertIsNone(unsupported_reason({
            "when": "card_drawn", "filter": {"card_type": "Status"},
            "effect": {"kind": "draw", "amount": 1}, "limit": "once_per_turn",
        }))


class ForgeTests(unittest.TestCase):
    """ForgeCmd: the first forge creates a Retain Sovereign Blade in hand."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def frontload(self, extra, blade=True):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0]
                for cid in ["STRIKE_REGENT"] * 4 + ["DEFEND_REGENT"] * 4 + extra]
        situation = Situation(
            6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0,
            sovereign_blade=card_profile(self.repository, "SOVEREIGN_BLADE", 0)[0] if blade else None,
        )
        return deck_capabilities(deck, (), situation, params)[0]["frontload"]

    def test_forging_creates_and_powers_a_blade(self):
        with_forge = self.frontload(["REFINE_BLADE"])
        self.assertGreater(with_forge, self.frontload(["DEFEND_REGENT"]))
        # Without the blade's facts the forge has nothing to power.
        self.assertGreater(with_forge, self.frontload(["REFINE_BLADE"], blade=False))


class MechanicGeneratedCardTests(unittest.TestCase):
    """Relics/powers that create named cards."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def capabilities(self, relics):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities, relic_profile

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0] for cid in ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5]
        profiles = [relic_profile(self.repository, r)[0] for r in relics]
        return deck_capabilities(deck, profiles, Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0), params)[0]

    def test_shivs_from_a_relic_add_damage(self):
        self.assertGreater(self.capabilities(["NINJA_SCROLL"])["frontload"], self.capabilities([])["frontload"])

    def test_status_cards_from_a_relic_dilute_the_deck(self):
        # Blessed Antler shuffles Dazed into the draw pile every turn.
        from advisor.deck_mechanics import relic_profile

        antler, gaps = relic_profile(self.repository, "BLESSED_ANTLER")
        self.assertEqual(gaps, ())
        energy_only = {"relic_id": "X", "category": "baseline", "mechanics": tuple(
            m for m in antler.mechanics if "modifier" in m
        )}
        import dataclasses
        without_dazed = dataclasses.replace(antler, mechanics=energy_only["mechanics"])
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0] for cid in ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5]
        situation = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0)
        with_dazed = deck_capabilities(deck, [antler], situation, params)[0]
        without = deck_capabilities(deck, [without_dazed], situation, params)[0]
        self.assertLess(with_dazed["frontload"], without["frontload"])


class ScaleSourceTests(unittest.TestCase):
    """Amounts that scale with turn or fight state estimated by the engine."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def frontload(self, ids, slots=0.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import ORB_TYPES, Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        profiles = []
        for cid in ids:
            profile, gaps = card_profile(self.repository, cid, 0)
            self.assertEqual(gaps, (), cid)
            profiles.append(profile)
        orbs = {orb: self.repository.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        situation = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, orb_slots=slots, orbs=orbs)
        return deck_capabilities(profiles, (), situation, params)[0]["frontload"]

    def test_a_hit_repeating_on_kills_is_worth_more_against_groups(self):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        slash, gaps = card_profile(self.repository, "ECHOING_SLASH", 0)
        self.assertEqual(gaps, ())
        base = [card_profile(self.repository, cid, 0)[0] for cid in ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5]

        def added(extra_enemies, turns=4.0):
            situation = Situation(turns, extra_enemies, 10.0, {"MONSTER": 1.0}, 1.0, 0)
            with_slash = deck_capabilities([*base, slash], (), situation, params)[0]["aoe"]
            return with_slash / max(extra_enemies, 1e-9) if extra_enemies else with_slash

        # Damage to all per extra enemy: more enemies give more kills, so more repeats.
        self.assertGreater(added(3.0), added(1.0))

    def test_replays_work_with_several_copies_of_the_replayed_card(self):
        # Found on the run history: copies of one card share a profile, and
        # the replay step used to put profiles in a set (they are unhashable).
        with_echo = self.frontload(["ECHO_FORM"] + ["STRIKE_DEFECT"] * 5 + ["DEFEND_DEFECT"] * 4)
        without = self.frontload(["DEFEND_DEFECT"] + ["STRIKE_DEFECT"] * 5 + ["DEFEND_DEFECT"] * 4)
        self.assertGreater(with_echo, without)

    def test_finisher_hits_once_per_other_attack_played(self):
        many = self.frontload(["FINISHER"] + ["STRIKE_SILENT"] * 4 + ["DEFEND_SILENT"] * 2)
        few = self.frontload(["FINISHER"] + ["STRIKE_SILENT"] * 1 + ["DEFEND_SILENT"] * 5)
        self.assertGreater(
            many - self.frontload(["DEFEND_SILENT"] + ["STRIKE_SILENT"] * 4 + ["DEFEND_SILENT"] * 2),
            few - self.frontload(["DEFEND_SILENT"] + ["STRIKE_SILENT"] * 1 + ["DEFEND_SILENT"] * 5),
        )

    def test_barrage_hits_once_per_orb_held(self):
        with_orbs = self.frontload(["BARRAGE", "ZAP", "ZAP", "STRIKE_DEFECT"], slots=3.0)
        without = self.frontload(["BARRAGE", "DEFEND_DEFECT", "DEFEND_DEFECT", "STRIKE_DEFECT"], slots=3.0)
        zaps = self.frontload(["DEFEND_DEFECT", "ZAP", "ZAP", "STRIKE_DEFECT"], slots=3.0)
        plain = self.frontload(["DEFEND_DEFECT", "DEFEND_DEFECT", "DEFEND_DEFECT", "STRIKE_DEFECT"], slots=3.0)
        self.assertGreater(with_orbs - zaps, without - plain)


class GapRoundTwoTests(unittest.TestCase):
    """Retaliation, hit triggers, replays, Buffer, relic-held powers."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def capabilities(self, ids, relics=()):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, card_profile, deck_capabilities, relic_profile

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        deck = [card_profile(self.repository, cid, 0)[0] for cid in ids]
        profiles = []
        for relic in relics:
            profile, gaps = relic_profile(self.repository, relic)
            # Every mechanic converts; a registered "cannot be known" note of
            # an applied power is a disclosure, not a conversion failure.
            self.assertEqual([g for g in gaps if not g.startswith("fact_unknowable:")], [], relic)
            profiles.append(profile)
        return deck_capabilities(deck, profiles, Situation(6.0, 1.0, 12.0, {"MONSTER": 1.0}, 1.0, 0), params)[0]

    def test_thorns_from_a_relic_hits_every_attacker(self):
        deck = ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 5
        self.assertGreater(
            self.capabilities(deck, ["BRONZE_SCALES"])["frontload"], self.capabilities(deck)["frontload"]
        )

    def test_replays_cost_no_energy(self):
        from advisor.deck_mechanics import power_use

        burst, gaps = power_use(self.repository, "Burst", 1)
        self.assertEqual(gaps, ())
        self.assertEqual(burst.mechanics[0]["uses"], 1.0)
        echo, gaps = power_use(self.repository, "EchoForm", 1)
        self.assertEqual((echo.duration, gaps), ("combat", ()))

    def test_buffer_is_held_until_spent(self):
        from advisor.deck_mechanics import power_use

        buffer, gaps = power_use(self.repository, "Buffer", 2)
        self.assertEqual((buffer.duration, gaps), ("combat", ()))
        self.assertEqual(
            buffer.mechanics,
            ({"modifier": "hp_loss_negate", "uses": 2.0, "filter": {"source_card_not": "BRIGHTEST_FLAME"}},),
        )


class FactBasedNeedsTests(unittest.TestCase):
    """Situation needs come from encounter and monster facts."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def test_pools_use_real_line_ups_and_split_weak_fights(self):
        from advisor.deck_fitness import PARAMETERS_KEY, _fact_pools

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        pools = _fact_pools(self.repository, ["VANTOM_BOSS"], params, 0)
        self.assertEqual(set(pools), {"MONSTER", "MONSTER_WEAK", "ELITE", "BOSS"})
        # The act's opening fights are easier than its regular ones.
        self.assertLess(pools["MONSTER_WEAK"]["attack"], pools["MONSTER"]["attack"])
        self.assertLess(pools["MONSTER_WEAK"]["hp"], pools["MONSTER"]["hp"])
        # Per-turn attack walked from the move machines is far below the
        # "strongest move every turn" of the catalog statistic.
        old = self.repository.encounter_pool_expectations(["VANTOM_BOSS"])
        self.assertLess(pools["MONSTER"]["attack"], old["MONSTER"]["average_attack"])
        self.assertEqual(self.repository.act_index(["VANTOM_BOSS"]), 0)

    def test_needs_carry_enemy_hits_and_player_debuffs(self):
        from advisor.deck_fitness import PARAMETERS_KEY, compute_needs
        from advisor.route import RoutePolicy

        view = {s["id"]: s for s in load_golden_set()}["silent-f3-ricochet"]["scoring_view"]
        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        needs = compute_needs(
            self.repository, RoutePolicy(self.repository), card_reward_request(view), params, ScoringPreferences()
        )
        self.assertGreater(needs.enemy_hits, 0.0)
        self.assertGreaterEqual(needs.player_frail, 0.0)
        self.assertFalse([g for g in needs.gaps if g.startswith("encounter_facts_missing")])


class GapRoundThreeTests(unittest.TestCase):
    """Run-only card mechanics, enchantments on a card, orb evoke triggers."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def test_card_counters_that_run_between_fights_are_not_gaps(self):
        from advisor.deck_mechanics import card_profile

        for card_id in ("GUILTY", "DOWSING"):
            _, gaps = card_profile(self.repository, card_id, 0)
            self.assertNotIn(f"card_effect_unsupported:{card_id}:mechanics", gaps)
        # Returning to the hand during a fight is still unmodeled.
        _, gaps = card_profile(self.repository, "RIGHT_HAND_HAND", 0)
        self.assertIn("card_effect_unsupported:RIGHT_HAND_HAND:mechanics", gaps)

    def test_sharp_adds_its_amount_to_the_cards_damage(self):
        from advisor.deck_mechanics import card_profile, enchant

        star, _ = card_profile(self.repository, "FALLING_STAR", 0)
        sharp = self.repository.find_assembly_fact("enchantments", "SHARP")
        enchanted, gaps = enchant(star, sharp, 2.0)
        self.assertEqual(gaps, ())
        base = next(e for e in star.effects if e["kind"] == "damage")["amount"]
        self.assertEqual(next(e for e in enchanted.effects if e["kind"] == "damage")["amount"], base + 2.0)
        # A once-per-combat rider is disclosed, not spread over every play.
        _, gaps = enchant(star, self.repository.find_assembly_fact("enchantments", "SWIFT"), 1.0)
        self.assertEqual(gaps, ("enchantment_unsupported:FALLING_STAR:card_played",))

    def test_thunder_triggers_on_lightning_evokes(self):
        from advisor.deck_mechanics import power_use

        thunder, gaps = power_use(self.repository, "Thunder", 1)
        self.assertEqual(gaps, ())
        self.assertEqual(thunder.mechanics[0]["when"], "orb_evoked")

class IndependentReviewFixTests(unittest.TestCase):
    """Defects found by the independent review of 2026-10-13."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def profile(self, card_id, upgrades=0):
        from advisor.deck_mechanics import card_profile

        return card_profile(self.repository, card_id, upgrades)

    def capabilities(self, cards, turns=6.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import ORB_TYPES, Situation, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        orbs = {orb: self.repository.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        situation = Situation(turns, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, orb_slots=3.0, orbs=orbs)
        return deck_capabilities(cards, (), situation, params)[0]

    def starter(self, character="SILENT"):
        return [self.profile(f"STRIKE_{character}")[0] for _ in range(5)] + [
            self.profile(f"DEFEND_{character}")[0] for _ in range(5)
        ]

    def test_copies_sharing_one_profile_score_like_separate_copies(self):
        # The policy builds a deck as [profile] * count.
        for card_id, character in (("GAMMA_BLAST", "REGENT"), ("FLICK_FLACK", "SILENT"), ("REFLEX", "SILENT")):
            base = self.starter(character) + [self.profile("ACROBATICS")[0], self.profile("VENERATE")[0]]
            shared = self.capabilities(base + [self.profile(card_id)[0]] * 3)
            separate = self.capabilities(base + [self.profile(card_id)[0] for _ in range(3)])
            for dimension in shared:
                self.assertAlmostEqual(shared[dimension], separate[dimension], places=6, msg=card_id)

    def test_upgrade_keywords_change_the_card(self):
        self.assertTrue(self.profile("HOLOGRAM", 0)[0].exhausts_self)
        self.assertFalse(self.profile("HOLOGRAM", 1)[0].exhausts_self)
        self.assertTrue(self.profile("ECHO_FORM", 0)[0].ethereal)
        self.assertFalse(self.profile("ECHO_FORM", 1)[0].ethereal)
        plain, upgraded = self.profile("BIG_BANG", 0)[0], self.profile("BIG_BANG", 1)[0]
        self.assertEqual((plain.innate, upgraded.innate), (False, True))

    def test_an_innate_one_off_card_is_always_seen(self):
        from dataclasses import replace

        big_bang = self.profile("BIG_BANG", 0)[0]
        deck = self.starter("REGENT") * 5   # too big to count on drawing one card
        late = self.capabilities(deck + [big_bang])["cycle"]
        opening = self.capabilities(deck + [replace(big_bang, innate=True)])["cycle"]
        self.assertGreater(opening, late)

    def test_a_value_given_only_as_text_is_a_gap_and_keeps_its_base(self):
        # Genetic Algorithm's growth lasts the whole run (DeckVersion): not a fight quantity.
        algorithm, gaps = self.profile("GENETIC_ALGORITHM")
        self.assertEqual([e["amount"] for e in algorithm.effects if e["kind"] == "block"], [1.0])
        self.assertIn("card_effect_unsupported:GENETIC_ALGORITHM:effect_text_only:amount_text", gaps)
        # Values the reviewed text states and a fight source can estimate are scored.
        for card_id in ("MURDER", "REND", "MIND_BLAST", "CHILL", "DOUBLE_ENERGY"):
            self.assertFalse(any("effect_text_only" in gap for gap in self.profile(card_id)[1]), card_id)
        # A plain remark is not a gap.
        self.assertFalse(any("effect_text_only" in gap for gap in self.profile("DODGE_AND_ROLL")[1]))

    def test_a_scaled_or_foreign_target_effect_is_not_dropped_silently(self):
        self.assertTrue(any("power_effect_key" in gap for gap in self.profile("PROLONG")[1]))
        self.assertTrue(any("power_effect_key" in gap for gap in self.profile("SYNCHRONIZE")[1]))
        self.assertIn("card_effect_unsupported:SPUR:effect_target:heal:osty", self.profile("SPUR")[1])

    def test_a_one_turn_power_is_worth_less_than_the_permanent_one(self):
        # Blur keeps block for one turn per play; Barricade for the whole fight.
        from dataclasses import replace

        defends = [self.profile("DEFEND_SILENT")[0] for _ in range(9)]
        blur = replace(self.profile("BLUR")[0], effects=(), cost=0.0)
        barricade = replace(self.profile("BARRICADE")[0], cost=0.0)
        self.assertGreater(
            self.capabilities(defends + [barricade])["defense"],
            self.capabilities(defends + [blur])["defense"],
        )

    def test_what_the_review_could_not_know_is_disclosed_with_the_card(self):
        self.assertIn("fact_unknowable:powers:THORNS", self.profile("CALTROPS")[1])
        self.assertIn("fact_unknowable:powers:FLAME_BARRIER", self.profile("FLAME_BARRIER")[1])
        # Doom is modeled generically and no longer carries a false unknowable gap.
        self.assertNotIn("fact_unknowable:powers:DOOM", self.profile("SCOURGE")[1])
        self.assertFalse(any("fact_unknowable" in gap for gap in self.profile("STRIKE_SILENT")[1]))

    def test_every_parameter_is_required_and_checked(self):
        import copy

        from advisor.deck_fitness import PARAMETERS_KEY, REQUIRED_PARAMETERS, _parameter_gaps

        params = dict(self.repository.mechanic_constant(PARAMETERS_KEY))
        self.assertEqual(_parameter_gaps(params), ())
        for key in REQUIRED_PARAMETERS:
            without = {k: v for k, v in params.items() if k != key}
            self.assertEqual(_parameter_gaps(without), (f"deck_fitness_parameter_missing:{key}",))

        def broken(path, value):
            changed = copy.deepcopy(params)
            target = changed
            for step in path[:-1]:
                target = target[step]
            if value is None:
                del target[path[-1]]
            else:
                target[path[-1]] = value
            return _parameter_gaps(changed)

        for path, value in (
            (("fight_tempo", "max"), None),
            (("dimension_weights", "cycle"), None),
            (("fight_importance",), {"MONSTER": 0, "ELITE": 0, "BOSS": 0}),
            (("pick_margin_by_act",), {"1": "x"}),
            (("pick_margin_by_act",), {"1": -1}),
            (("pick_margin_by_act",), {}),
            (("card_reward_odds", "base"), None),
            (("lookahead", "scenarios"), "many"),
            (("frail_block_reduction",), "a quarter"),
            (("hand_size",), True),
        ):
            gaps = broken(path, value)
            self.assertEqual(len(gaps), 1, path)
            self.assertTrue(gaps[0].startswith("deck_fitness_parameter_invalid:" + path[0]), (path, gaps))

    def test_tempest_channels_one_orb_per_energy_and_one_more_upgraded(self):
        self.assertEqual(self.profile("TEMPEST")[1], ())
        deck = [self.profile("DEFEND_DEFECT")[0] for _ in range(2)]
        nothing = self.capabilities(deck)["frontload"]
        plain = self.capabilities(deck + [self.profile("TEMPEST", 0)[0]])["frontload"]
        upgraded = self.capabilities(deck + [self.profile("TEMPEST", 1)[0]])["frontload"]
        self.assertGreater(plain, nothing)
        self.assertGreater(upgraded, plain)

    def test_a_free_card_is_played_whenever_it_is_drawn(self):
        shiv = self.profile("SHIV")[0]
        self.assertEqual(shiv.cost, 0.0)
        heavy = [self.profile("BLUDGEON")[0] for _ in range(9)]
        with_shiv = self.capabilities(heavy + [shiv])["frontload"]
        without = self.capabilities(heavy)["frontload"]
        # Nine three-cost cards use all the energy either way; the free card
        # (4 damage, exhausts: once in a six-turn fight) adds all of it.
        self.assertAlmostEqual(with_shiv - without, 4.0 / 6.0, places=3)

    def test_a_finisher_with_no_other_attack_hits_nothing(self):
        deck = [self.profile("DEFEND_SILENT")[0] for _ in range(6)]
        self.assertEqual(self.capabilities(deck + [self.profile("FINISHER")[0]])["frontload"], 0.0)

class SecondReviewFixTests(IndependentReviewFixTests):
    """Defects the re-review of 2026-10-13 found in the first round of fixes."""

    def test_unknown_hp_is_disclosed_and_still_scored(self):
        import copy

        from advisor.deck_fitness import DeckFitnessPolicy
        from advisor.golden_set import card_reward_request, load_golden_set

        view = copy.deepcopy(load_golden_set()[0]["scoring_view"])
        view["state"]["hp"] = None
        result = DeckFitnessPolicy(self.repository).recommend(card_reward_request(view))
        self.assertIn("hp_unknown", result.data_gaps)
        self.assertNotEqual(result.status, "uncertain")

    def test_retained_cards_do_not_spend_energy_the_deck_lacks(self):
        from dataclasses import replace

        strike = self.profile("STRIKE_SILENT")[0]
        plain = [replace(strike, cost=2.0) for _ in range(10)]
        kept = [replace(strike, cost=2.0, retain=True) for _ in range(10)]
        # Three energy pays for 1.5 two-cost cards a turn, retained or not.
        self.assertAlmostEqual(self.capabilities(plain)["frontload"], 9.0, places=3)
        self.assertAlmostEqual(self.capabilities(kept)["frontload"], 9.0, places=3)
        # One retained card among them is played every time it is drawn; the
        # others get what is left.
        mixed = self.capabilities([replace(strike, cost=2.0, retain=True)] + plain[:9])
        self.assertAlmostEqual(mixed["frontload"], 9.0, places=3)

    def test_an_innate_power_works_from_the_first_turn(self):
        from dataclasses import replace

        deck = self.starter("SILENT")
        power = self.profile("AFTERIMAGE", 0)[0]
        late = self.capabilities(deck + [power])["defense"]
        opening = self.capabilities(deck + [replace(power, innate=True)])["defense"]
        self.assertGreater(opening, late)

    def test_a_move_counted_only_in_words_keeps_its_gap(self):
        self.assertTrue(any("move_card" in gap for gap in self.profile("DREDGE")[1]))

    def test_out_of_range_parameters_stop_scoring(self):
        import copy

        from advisor.deck_fitness import PARAMETERS_KEY, _parameter_gaps

        params = dict(self.repository.mechanic_constant(PARAMETERS_KEY))
        for path, value in (
            (("lookahead", "scenarios"), 0),
            (("card_reward_odds", "base"), [0.6, 0.37, 0.03]),
            (("preference_dimensions",), {"luck": ["defense"]}),
            (("surplus_slope",), float("nan")),
            (("hand_size",), 0),
        ):
            changed = copy.deepcopy(params)
            target = changed
            for step in path[:-1]:
                target = target[step]
            target[path[-1]] = value
            gaps = _parameter_gaps(changed)
            self.assertEqual(len(gaps), 1, path)
            self.assertIn("deck_fitness_parameter_invalid", gaps[0])


class MissingMechanicTests(IndependentReviewFixTests):
    """Mechanics added because the player kept taking cards that need them."""

    def regent(self):
        names = ["STRIKE_REGENT"] * 4 + ["DEFEND_REGENT"] * 4 + ["FALLING_STAR", "VENERATE", "GLOW"]
        return [self.profile(name)[0] for name in names]

    def test_a_card_put_back_on_top_is_there_again_later(self):
        from dataclasses import replace

        card, gaps = self.profile("SHINING_STRIKE")
        self.assertEqual((card.returns, gaps), ("top", ()))
        once = self.capabilities(self.regent() + [replace(card, returns=None)])
        again = self.capabilities(self.regent() + [card])
        self.assertGreater(again["frontload"], once["frontload"])
        # Copies share one profile: the boost is not applied once per copy.
        shared = self.capabilities(self.regent() + [card] * 3)
        separate = self.capabilities(self.regent() + [self.profile("SHINING_STRIKE")[0] for _ in range(3)])
        for dimension in shared:
            self.assertAlmostEqual(shared[dimension], separate[dimension], places=6, msg=dimension)

    def test_a_card_back_in_hand_is_a_gap(self):
        # Particle Wall returns to the hand but is still discarded at the end
        # of the turn; its gain (replays the same turn) is not modeled.
        card, gaps = self.profile("PARTICLE_WALL")
        self.assertIsNone(card.returns)
        self.assertEqual(gaps, ("card_effect_unsupported:PARTICLE_WALL:returns_to_hand_replays",))

    def test_a_power_moving_only_some_cards_is_not_a_plain_draw(self):
        from advisor.deck_mechanics import power_use
        from advisor.mechanics.schema import unsupported_reason

        use, gaps = power_use(self.repository, "Aggression", 1)
        # Aggression translates into a filtered tutor (never plain draw) and still
        # discloses its unmodeled upgrade_moved rider.
        self.assertTrue(use.mechanics)
        self.assertEqual(use.mechanics[0]["effect"]["kind"], "tutor")
        self.assertEqual(use.mechanics[0]["effect"]["filter"], {"card_type": "Attack"})
        self.assertFalse(any(m.get("effect", {}).get("kind") == "draw" for m in use.mechanics))
        self.assertTrue(any("AGGRESSION" in gap and "upgrade_moved" in gap for gap in gaps))
        # Unrecognized move_card shapes/destinations remain unsupported.
        self.assertIsNotNone(unsupported_reason({
            "when": "turn_start",
            "effect": {"kind": "move_card", "from": "exhaust", "to": "hand", "count": 1},
        }))

    def test_counts_of_played_cards_and_lightning_follow_the_game(self):
        base = self.starter("IRONCLAD")
        axe = self.profile("GOLD_AXE")[0]
        shared = self.capabilities(base + [axe] * 3)
        separate = self.capabilities(base + [self.profile("GOLD_AXE")[0] for _ in range(3)])
        self.assertAlmostEqual(shared["frontload"], separate["frontload"], places=6)
        defect = [self.profile(c)[0] for c in ["STRIKE_DEFECT"] * 4 + ["DEFEND_DEFECT"] * 4]
        frost = [self.profile("COOLHEADED")[0] for _ in range(4)]
        voltaic = self.profile("VOLTAIC")[0]
        # Frost channels do not feed Voltaic (it counts Lightning only).
        self.assertAlmostEqual(
            self.capabilities(defect + frost + [voltaic])["frontload"]
            - self.capabilities(defect + frost)["frontload"],
            self.capabilities(defect + [self.profile("DEFEND_DEFECT")[0]] * 4 + [voltaic])["frontload"]
            - self.capabilities(defect + [self.profile("DEFEND_DEFECT")[0]] * 4)["frontload"],
            delta=1.0,
        )

class TransformTests(IndependentReviewFixTests):
    """transform_cards: chosen cards become a named card for the rest of the fight."""

    # card -> (result card, where the results go, capability the result adds to)
    MODELED = {
        "BEGONE": ("MINION_STRIKE", "hand", "frontload"),
        "CHARGE": ("MINION_DIVE_BOMB", "draw", "frontload"),
        "GUARDS": ("MINION_SACRIFICE", "hand", "defense"),
        "COMPACT": ("FUEL", "hand", "energy"),
        "SEANCE": ("SOUL", "draw", "cycle"),
    }

    def without_transform(self, card):
        from dataclasses import replace

        return replace(card, generates=())

    def with_enemy_status(self, cards, status_cards):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        situation = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, status_cards=status_cards)
        return deck_capabilities(cards, (), situation, params)[0]

    def test_modeled_transforms_convert_without_a_gap(self):
        for card_id, (result, destination, _) in self.MODELED.items():
            for upgrades in (0, 1):
                card, gaps = self.profile(card_id, upgrades)
                self.assertEqual(gaps, (), (card_id, upgrades))
                self.assertEqual(
                    [(g.profile.card_id, g.destination) for g in card.generates], [(result, destination)],
                )
                self.assertEqual(self.profile(result, upgrades)[1], (), result)

    def test_each_transform_adds_capability(self):
        wounds = [self.profile("WOUND")[0] for _ in range(3)]
        for card_id, (_, _, dimension) in self.MODELED.items():
            # Compact needs Status cards in hand to transform.
            deck = self.starter("REGENT") + (wounds if card_id == "COMPACT" else [])
            card = self.profile(card_id)[0]
            with_results = self.capabilities(deck + [card])[dimension]
            without = self.capabilities(deck + [self.without_transform(card)])[dimension]
            self.assertGreater(with_results, without, card_id)

    def test_the_upgraded_result_is_used_when_the_transform_says_so(self):
        for card_id, kind, plain, upgraded in (
            ("BEGONE", "damage", 6.0, 9.0),
            ("CHARGE", "damage", 11.0, 13.0),   # v0.113.1 Minion Dive Bomb: 11 (13)
            ("GUARDS", "block", 7.0, 10.0),     # written upgraded_result_if_upgraded
            ("COMPACT", "energy", 1.0, 2.0),
        ):
            for upgrades, amount in ((0, plain), (1, upgraded)):
                result = self.profile(card_id, upgrades)[0].generates[0].profile
                self.assertEqual(result.upgraded, upgrades == 1, card_id)
                self.assertEqual([e["amount"] for e in result.effects if e["kind"] == kind], [amount], card_id)
        # Seance's upgrade only lowers its cost: the Soul stays plain.
        self.assertFalse(self.profile("SEANCE", 1)[0].generates[0].profile.upgraded)
        deck = self.starter("REGENT")
        for card_id, dimension in (("BEGONE", "frontload"), ("CHARGE", "frontload"), ("GUARDS", "defense")):
            plain = self.capabilities(deck + [self.profile(card_id, 0)[0]])[dimension]
            better = self.capabilities(deck + [self.profile(card_id, 1)[0]])[dimension]
            self.assertGreater(better, plain, card_id)

    def test_compact_transforms_the_status_cards_drawn(self):
        deck = self.starter("DEFECT")
        compact = self.profile("COMPACT")[0]
        # No Status card anywhere: nothing to transform.
        self.assertEqual(
            self.with_enemy_status(deck + [compact], 0.0),
            self.with_enemy_status(deck + [self.without_transform(compact)], 0.0),
        )
        # Status cards enemies push into the piles are drawn and become Fuel.
        self.assertGreater(
            self.with_enemy_status(deck + [compact], 1.0)["energy"],
            self.with_enemy_status(deck + [self.without_transform(compact)], 1.0)["energy"],
        )

    def test_guards_takes_only_the_cards_the_turn_leaves_unplayed(self):
        from dataclasses import replace

        guards = self.profile("GUARDS")[0]
        # Free cards are all played: nothing is left in hand to give up.
        free = [replace(self.profile("DEFEND_REGENT")[0], cost=0.0) for _ in range(10)]
        self.assertAlmostEqual(
            self.capabilities(free + [guards])["defense"],
            self.capabilities(free + [self.without_transform(guards)])["defense"],
            places=9,
        )
        # The starter cannot pay for its whole hand: those cards become Minion Sacrifices.
        deck = self.starter("REGENT")
        self.assertGreater(
            self.capabilities(deck + [guards])["defense"],
            self.capabilities(deck + [self.without_transform(guards)])["defense"],
        )

    def test_a_transform_does_not_dilute_the_deck(self):
        # The Dive Bombs take the place of cards in the draw pile: the Defends
        # are drawn as often as before (Boost Away's added Dazed lower it).
        defends = [self.profile("DEFEND_REGENT")[0] for _ in range(9)]
        charge = self.profile("CHARGE")[0]
        self.assertAlmostEqual(
            self.capabilities(defends + [charge])["defense"],
            self.capabilities(defends + [self.without_transform(charge)])["defense"],
            places=9,
        )

    def test_other_transforms_stay_gaps(self):
        from advisor.deck_mechanics import _transformed, power_use

        # Every Attack in hand, which the turn would have played.
        self.assertEqual(
            self.profile("PRIMAL_FORCE")[1],
            ("card_effect_unsupported:PRIMAL_FORCE:transform_cards:hand:filter:Attack",),
        )
        # A random result.
        self.assertEqual(
            power_use(self.repository, "Entropy", 1)[1],
            ("power_mechanic_unsupported:ENTROPY:effect:transform_cards",),
        )
        base = {"kind": "transform_cards", "choice": "choose", "count": 1, "into": "MINION_STRIKE", "scope": "hand"}
        for change, reason in (
            ({"into": "random"}, "into:random"),
            ({"count": "any", "scope": "draw"}, "draw:choose"),
            ({"scope": "discard"}, "discard:choose"),
            ({"filter": {"card_type": "Skill"}}, "hand:filter:Skill"),
            ({"position": "top"}, "key:position"),
        ):
            generated, gaps = _transformed(self.repository, {**base, **change}, False, "TEST", 0)
            self.assertIsNone(generated)
            self.assertEqual(gaps, (f"card_effect_unsupported:TEST:transform_cards:{reason}",))


class FilteredExhaustAndUpgradeTests(IndependentReviewFixTests):
    """Exhausts restricted to one card type (Flak Cannon, Thrash) and cards
    upgraded during a fight (Drain Power, Armaments, Apotheosis, relics)."""

    def fight(self, cards, relics=(), status_cards=0.0, turns=6.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        situation = Situation(turns, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, status_cards=status_cards)
        return deck_capabilities(list(cards), list(relics), situation, params)[0]

    def relic(self, relic_id):
        from advisor.deck_mechanics import relic_profile

        return relic_profile(self.repository, relic_id)

    @staticmethod
    def without(card, kind):
        from dataclasses import replace

        return replace(card, effects=tuple(e for e in card.effects if e["kind"] != kind))

    def assertSameFight(self, first, second):
        for dimension, value in first.items():
            self.assertAlmostEqual(value, second[dimension], places=9, msg=dimension)

    def test_flak_cannon_hits_once_per_status_card_and_shares_them_between_plays(self):
        for upgrades in (0, 1):
            self.assertEqual(self.profile("FLAK_CANNON", upgrades)[1], ())
        flak, upgraded = self.profile("FLAK_CANNON", 0)[0], self.profile("FLAK_CANNON", 1)[0]
        wounds = [self.profile("WOUND")[0] for _ in range(3)]
        # Drawn and played every turn: the first play exhausts the three
        # Wounds, one hit each; later plays find none. 3 hits over 6 turns.
        self.assertAlmostEqual(self.fight([flak] + wounds)["frontload"], 8.0 * 3 / 6.0, places=6)
        self.assertAlmostEqual(self.fight([upgraded] + wounds)["frontload"], 11.0 * 3 / 6.0, places=6)
        self.assertEqual(self.fight([flak])["frontload"], 0.0)
        # Status cards the enemies add count too: more of them, more hits.
        deck = self.starter("DEFECT")
        gains = [
            self.fight(deck + [flak], status_cards=s)["frontload"] - self.fight(deck, status_cards=s)["frontload"]
            for s in (0.0, 1.0, 2.0)
        ]
        self.assertLess(gains[0], gains[1])
        self.assertLess(gains[1], gains[2])

    def test_status_cards_flak_cannon_exhausts_trigger_exhausts_and_stop_diluting_draws(self):
        flak = self.profile("FLAK_CANNON")[0]
        kept = self.without(flak, "exhaust_other")
        # Energy to spare: every Defend drawn is played.
        deck = [self.profile("DEFEND_IRONCLAD")[0] for _ in range(3)] + [
            self.profile("WOUND")[0] for _ in range(6)
        ]
        # Gone from the piles, the Wounds no longer take draws from Defends.
        self.assertGreater(self.fight(deck + [flak])["defense"], self.fight(deck + [kept])["defense"])
        # Each exhausted Status card is an exhaust event (Feel No Pain).
        pain = self.profile("FEEL_NO_PAIN")[0]
        plain_gain = self.fight(deck + [flak])["defense"] - self.fight(deck + [kept])["defense"]
        pain_gain = self.fight(deck + [flak, pain])["defense"] - self.fight(deck + [kept, pain])["defense"]
        self.assertGreater(pain_gain, plain_gain)

    def test_thrash_exhausts_an_attack_and_keeps_its_damage(self):
        from dataclasses import replace

        for upgrades in (0, 1):
            self.assertEqual(self.profile("THRASH", upgrades)[1], ())
        thrash = self.profile("THRASH")[0]
        pain = self.profile("FEEL_NO_PAIN")[0]
        deck = self.starter("IRONCLAD")
        # The random Attack it exhausts from hand is an exhaust event.
        self.assertGreater(
            self.fight(deck + [thrash, pain])["defense"],
            self.fight(deck + [self.without(thrash, "exhaust_other"), pain])["defense"],
        )
        # Later plays keep the exhausted card's damage.
        flat = replace(thrash, effects=tuple(
            {k: v for k, v in e.items() if k != "scale"} for e in thrash.effects
        ))
        self.assertGreater(self.fight(deck + [thrash])["frontload"], self.fight(deck + [flat])["frontload"])
        # With no other Attack there is nothing to exhaust or keep.
        defends = [self.profile("DEFEND_IRONCLAD")[0] for _ in range(8)]
        self.assertSameFight(
            self.fight(defends + [thrash, pain]),
            self.fight(defends + [self.without(thrash, "exhaust_other"), pain]),
        )

    def test_drain_power_upgrades_cards_only_when_the_deck_has_upgradable_ones(self):
        for upgrades in (0, 1):
            self.assertEqual(self.profile("DRAIN_POWER", upgrades)[1], ())
        drain = self.profile("DRAIN_POWER")[0]
        plain = self.without(drain, "upgrade_cards")
        deck = self.starter("NECROBINDER")
        upgrading, flat = self.fight(deck + [drain]), self.fight(deck + [plain])
        self.assertGreater(upgrading["frontload"], flat["frontload"])
        self.assertGreater(upgrading["defense"], flat["defense"])
        # Upgrading three cards a play is worth more than two.
        upgraded_drain = self.profile("DRAIN_POWER", 1)[0]
        self.assertGreater(
            self.fight(deck + [upgraded_drain])["defense"],
            self.fight(deck + [self.without(upgraded_drain, "upgrade_cards")])["defense"]
            + upgrading["defense"] - flat["defense"],
        )
        # Every other card already upgraded (and Drain Power is not its own
        # target): nothing to gain.
        done = [self.profile("STRIKE_NECROBINDER", 1)[0] for _ in range(5)] + [
            self.profile("DEFEND_NECROBINDER", 1)[0] for _ in range(5)
        ]
        self.assertSameFight(self.fight(done + [drain]), self.fight(done + [plain]))

    def test_upgrades_build_up_over_the_fight_and_stop_at_every_card(self):
        from advisor.deck_mechanics import _held_share

        # Half built up on average, as Strength gained during a fight.
        self.assertAlmostEqual(_held_share(0.1, 6.0), 0.1 * 5 / 2)
        # Never more than every card, and later when they must come back first.
        self.assertLessEqual(_held_share(10.0, 6.0), 1.0)
        self.assertLess(_held_share(0.1, 6.0, delay=2.0), _held_share(0.1, 6.0))
        self.assertEqual(_held_share(0.5, 1.0), 0.0)
        # Many Drain Powers in a small deck cannot upgrade beyond it.
        drains = [self.profile("DRAIN_POWER")[0] for _ in range(6)]
        strikes = [self.profile("STRIKE_NECROBINDER")[0] for _ in range(3)]
        everything = [self.profile("STRIKE_NECROBINDER", 1)[0] for _ in range(3)] + [
            self.profile("DRAIN_POWER", 1)[0] for _ in range(6)
        ]
        self.assertLessEqual(self.fight(strikes + drains)["frontload"], self.fight(everything)["frontload"])

    def test_other_in_fight_upgrades_that_fit_are_valued(self):
        deck = self.starter("IRONCLAD")
        for card_id in ("ARMAMENTS", "APOTHEOSIS"):
            for upgrades in (0, 1):
                card, gaps = self.profile(card_id, upgrades)
                self.assertEqual(gaps, (), card_id)
                self.assertGreater(
                    self.fight(deck + [card])["frontload"],
                    self.fight(deck + [self.without(card, "upgrade_cards")])["frontload"], card_id,
                )
        # Upgraded Armaments upgrades every card in hand instead of one.
        self.assertEqual(
            [e["count"] for e in self.profile("ARMAMENTS", 1)[0].effects if e["kind"] == "upgrade_cards"], ["all"],
        )
        for relic_id in ("STONE_CRACKER", "BELLOWS"):
            relic, gaps = self.relic(relic_id)
            self.assertEqual(gaps, (), relic_id)
            self.assertGreater(self.fight(deck, [relic])["frontload"], self.fight(deck)["frontload"], relic_id)

    def test_variants_the_engine_cannot_value_stay_gaps(self):
        from advisor.deck_mechanics import effect_unsupported, unsupported_reason

        # A relic or power picking a filtered card from hand: not resolved
        # per event, so it would always find one.
        self.assertEqual(unsupported_reason({"when": "turn_start", "effect": {
            "kind": "exhaust_other", "choice": "random", "count": 1, "filter": {"card_type": "Status"},
        }}), "effect_filter:mechanic")
        # A type filter the count does not already apply.
        self.assertEqual(effect_unsupported({
            "kind": "exhaust_other", "choice": "all", "count_scale": {"per": "hand_size"},
            "filter": {"card_type": "Attack"},
        }), "effect_filter:count_scale")
        # "all" with no count source, any other ``then``, other filters.
        self.assertEqual(effect_unsupported({"kind": "exhaust_other", "choice": "all", "count": None}),
                         "effect_choice:all")
        self.assertEqual(effect_unsupported({
            "kind": "exhaust_other", "choice": "random", "count": 1, "then": "something else",
        }), "effect_key:then")
        self.assertIn("card_effect_unsupported:SCRAPE:effect_filter:unsupported", self.profile("SCRAPE")[1])
        self.assertIn("relic_mechanic_unsupported:POWER_CELL:effect_key:filter", self.relic("POWER_CELL")[1])
        # Upgrades of the played card or of a generated card.
        self.assertEqual(effect_unsupported({"kind": "upgrade_cards", "scope": "played_card", "count": 1}),
                         "upgrade_cards:scope:played_card")
        self.assertTrue(self.relic("RAZOR_TOOTH")[1])


class HighCostAffordabilityTests(unittest.TestCase):
    """Cards costing more than permanent turn energy need extra energy to play."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def profile(self, card_id, upgrades=0):
        from advisor.deck_mechanics import card_profile

        return card_profile(self.repository, card_id, upgrades)

    def relic(self, relic_id):
        from advisor.deck_mechanics import relic_profile

        return relic_profile(self.repository, relic_id)

    def starter(self, character):
        from advisor.history_requests import starting_decks
        from review.engine import KNOWLEDGE_PATH

        decks = starting_decks(KNOWLEDGE_PATH)
        return [self.profile(cid)[0] for cid in decks[character]]

    def fight(self, cards, relics=(), turns=6.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        situation = Situation(turns, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0)
        return deck_capabilities(list(cards), list(relics), situation, params)[0]

    def test_four_cost_card_cannot_be_played_on_three_energy_without_extra_energy(self):
        deck = self.starter("NECROBINDER")
        bury, gaps = self.profile("BURY")
        wound = self.profile("WOUND")[0]
        self.assertEqual(gaps, ())
        base = self.fight(deck)
        with_bury = self.fight(deck + [bury])
        with_wound = self.fight(deck + [wound])
        # Unplayable brick: adds 0 damage (same frontload as an unplayable Wound)
        # and strictly increases raw energy demand.
        self.assertAlmostEqual(with_bury["frontload"], with_wound["frontload"], places=9)
        self.assertLessEqual(with_bury["frontload"], base["frontload"])
        self.assertLess(with_bury["energy"], base["energy"])
        # When energy is not saturated (0-cost cards in deck), draw dilution lowers frontload.
        light_deck = [self.profile("STRIKE_NECROBINDER")[0] for _ in range(2)] + [
            self.profile("SOUL")[0] for _ in range(5)
        ]
        self.assertLess(self.fight(light_deck + [bury])["frontload"], self.fight(light_deck)["frontload"])

    def test_four_cost_card_becomes_playable_with_energy_relic_or_partial_energy_gain(self):
        deck = self.starter("NECROBINDER")
        bury = self.profile("BURY")[0]
        wisp = self.profile("WISP")[0]
        sozu = self.relic("SOZU")[0]

        gain_none = self.fight(deck + [bury])["frontload"] - self.fight(deck)["frontload"]
        gain_partial = self.fight(deck + [wisp, bury])["frontload"] - self.fight(deck + [wisp])["frontload"]
        gain_four_energy = (
            self.fight(deck + [bury], [sozu])["frontload"] - self.fight(deck, [sozu])["frontload"]
        )
        self.assertAlmostEqual(gain_none, 0.0, places=9)
        self.assertGreater(gain_partial, gain_none)
        self.assertGreater(gain_four_energy, gain_partial)

    def test_meteor_strike_cannot_self_bootstrap_on_three_energy_without_kickstart(self):
        deck = self.starter("DEFECT")
        meteor, gaps = self.profile("METEOR_STRIKE")
        wound = self.profile("WOUND")[0]
        self.assertEqual(gaps, ())
        turbo = self.profile("TURBO")[0]
        alone = self.fight(deck + [meteor])
        with_wound = self.fight(deck + [wound])
        # 5-cost card on 3 base energy with no other energy source stays unplayable
        # and does not self-bootstrap its own Plasma energy.
        self.assertAlmostEqual(alone["frontload"], with_wound["frontload"], places=9)
        self.assertLess(alone["energy"], self.fight(deck)["energy"])
        # With an external energy source (Turbo), it can be played and generates Plasma feedback.
        with_turbo_base = self.fight(deck + [turbo])
        with_turbo_meteor = self.fight(deck + [turbo, meteor])
        self.assertGreater(with_turbo_meteor["frontload"], with_turbo_base["frontload"])

    def test_single_plus_one_energy_source_cannot_unlock_five_cost_meteor_strike(self):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import ORB_TYPES, CardProfile, Situation, _Engine, deck_capabilities

        deck = self.starter("DEFECT")
        meteor = self.profile("METEOR_STRIKE")[0]
        meteor_plus = self.profile("METEOR_STRIKE", 1)[0]
        wound = self.profile("WOUND")[0]
        wisp = self.profile("WISP")[0]
        armaments = self.profile("ARMAMENTS")[0]
        double_energy = self.profile("DOUBLE_ENERGY", 0)[0]
        double_energy_plus = self.profile("DOUBLE_ENERGY", 1)[0]
        happy_flower = self.relic("HAPPY_FLOWER")[0]
        lantern = self.relic("LANTERN")[0]
        candelabra = self.relic("CANDELABRA")[0]

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        orbs = {orb: self.repository.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        orb_sit = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, orb_slots=3.0, orbs=orbs)

        def orb_fight(cards, relics=()):
            return deck_capabilities(list(cards), list(relics), orb_sit, params)[0]

        # Single +1 sources reach at most 4 energy on a 3-energy base: cannot unlock 5-cost Meteor Strike
        # or self-bootstrap its Plasma orbs (even with active orb_slots and Plasma orb facts).
        for label, extra_cards, relics, cand in (
            ("1x WISP", [wisp], (), meteor),
            ("1x WISP + ARMAMENTS", [wisp, armaments], (), meteor_plus),
            ("HAPPY_FLOWER", [], (happy_flower,), meteor),
            ("LANTERN", [], (lantern,), meteor),
            ("DOUBLE_ENERGY base (net +1 on 3E)", [double_energy], (), meteor),
        ):
            with self.subTest(label=label):
                with_meteor = orb_fight(deck + extra_cards + [cand], relics)
                with_wound = orb_fight(deck + extra_cards + [wound], relics)
                self.assertAlmostEqual(with_meteor["frontload"], with_wound["frontload"], places=9)

        # Also check base Meteor Strike with 1x WISP + ARMAMENTS directly: 0 plays (no upgraded WISP double-count).
        eng = _Engine(deck + [wisp, armaments, meteor], [], orb_sit, params)
        eng.run()
        self.assertAlmostEqual(eng.last_plays[id(meteor)], 0.0, places=9)

        # Sources reaching >= +2 in a single turn DO unlock 5-cost Meteor Strike and Plasma feedback.
        for label, extra_cards, relics in (
            ("2x WISP (+2)", [wisp, wisp], ()),
            ("DOUBLE_ENERGY+ (+3 on 3E)", [double_energy_plus], ()),
            ("LANTERN (t1 +1) + CANDELABRA (t2 +2)", [], (lantern, candelabra)),
        ):
            with self.subTest(label=label):
                with_meteor = orb_fight(deck + extra_cards + [meteor], relics)
                with_wound = orb_fight(deck + extra_cards + [wound], relics)
                self.assertGreater(with_meteor["frontload"], with_wound["frontload"])

        # Fixed-turn relics on distinct turns do not add together: Lantern (t1 +1) + Candelabra (t2 +2)
        # gives peak +2 (5E max), not +3 (6E), so a synthetic 6-cost attack stays unplayable.
        six_cost = CardProfile(
            card_id="SYNTH_SIX_COST", cost=6.0, x_cost=False, card_type="Attack",
            tags=frozenset(), upgraded=False, exhausts_self=False, ethereal=False,
            sly=False, retain=False, innate=False, returns=None,
            effects=({"kind": "damage", "amount": 40.0, "hits": 1.0, "target": "single"},),
            powers=(), generates=(),
        )
        self.assertAlmostEqual(
            orb_fight(deck + [six_cost], (lantern, candelabra))["frontload"],
            orb_fight(deck + [wound], (lantern, candelabra))["frontload"],
            places=9,
        )

    def test_negative_energy_deficit_reduces_playability_near_base_energy(self):
        from advisor.deck_mechanics import RelicProfile

        minus_one_t1 = RelicProfile(
            relic_id="SYNTH_MINUS_ONE",
            category="COMMON",
            mechanics=({"when": "turn_start", "turns": [1], "effect": {"kind": "energy", "amount": -1}},),
        )
        soul = self.profile("SOUL")[0]
        strike = self.profile("STRIKE_IRONCLAD")[0]
        bludgeon = self.profile("BLUDGEON")[0]
        bash = self.profile("BASH")[0]
        bread = self.relic("BREAD")[0]

        # On 3 base energy with a -1 turn-1 deficit, a 3-cost card loses playability while
        # a 1-cost card in an unsaturated deck remains fully playable.
        heavy_deck = [soul] * 4 + [bludgeon]
        light_deck = [soul] * 4 + [strike]
        self.assertLess(
            self.fight(heavy_deck, (minus_one_t1,))["frontload"],
            self.fight(heavy_deck)["frontload"],
        )
        self.assertAlmostEqual(
            self.fight(light_deck, (minus_one_t1,))["frontload"],
            self.fight(light_deck)["frontload"],
            places=9,
        )
        # Real Bread relic (-2 energy on turn 1): on turn 1 (1E available), 2-cost Bash
        # drops in frontload while 1-cost Strike stays fully affordable.
        bash_deck = [soul] * 4 + [bash]
        self.assertLess(
            self.fight(bash_deck, (bread,), turns=1.0)["frontload"],
            self.fight(bash_deck, (), turns=1.0)["frontload"],
        )
        self.assertAlmostEqual(
            self.fight(light_deck, (bread,), turns=1.0)["frontload"],
            self.fight(light_deck, (), turns=1.0)["frontload"],
            places=9,
        )

    def test_cost_rule_discrete_states_avoid_jensen_step_cliff(self):
        from advisor.deck_mechanics import CardProfile

        wound = self.profile("WOUND")[0]
        # Kingly Kick (cost 4, per_own_draw -1): AfterCardDrawn fires before play so draw #1 costs 3.
        kingly = self.profile("KINGLY_KICK")[0]
        large_deck = self.starter("IRONCLAD") + [self.profile("SOUL")[0]] * 6
        self.assertGreater(
            self.fight(large_deck + [kingly])["frontload"],
            self.fight(large_deck + [wound])["frontload"],
        )

        # Coda (cost 6, per_melodies_this_turn -2): unplayable without melodies, playable in a
        # melody deck even when scalar E[cost] > 3 because P(melodies >= 2) > 0.
        coda = self.profile("CODA")[0]
        fool_base = self.starter("FOOL")
        self.assertAlmostEqual(
            self.fight(fool_base + [coda])["frontload"],
            self.fight(fool_base + [wound])["frontload"],
            places=9,
        )
        wah = self.profile("WAH_BLAST")[0]
        cho = self.profile("CHO_READY")[0]
        melody_deck = [self.profile("SOUL")[0]] * 4 + [wah, cho]
        self.assertGreater(
            self.fight(melody_deck + [coda])["frontload"],
            self.fight(melody_deck + [wound])["frontload"],
        )

        # Modded (cost 0, per_own_play +1) & Frantic Escape (cost 1, per_own_play +1): in a small 6-card deck
        # over 9 turns (scalar mean > 3), early plays at cost <= 3 remain playable instead of collapsing to 0.
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, _Engine

        modded = self.profile("MODDED")[0]
        frantic = self.profile("FRANTIC_ESCAPE")[0]
        small_deck = [self.profile("ANGER")[0]] * 5
        self.assertGreater(
            self.fight(small_deck + [modded], turns=9.0)["cycle"],
            self.fight(small_deck + [wound], turns=9.0)["cycle"],
        )
        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        eng_frantic = _Engine(small_deck + [frantic], [], Situation(9.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0), params)
        eng_frantic.run()
        self.assertGreater(eng_frantic.last_plays[id(frantic)], 0.0)

        # Synthetic 4-cost per_type_this_turn (-1 per Skill): scalar mean > 3, but P(K >= 1) > 0.
        synth_skill_reducer = CardProfile(
            card_id="SYNTH_SKILL_4COST", cost=4.0, x_cost=False, card_type="Attack",
            tags=frozenset(), upgraded=False, exhausts_self=False, ethereal=False,
            sly=False, retain=False, innate=False, returns=None,
            effects=({"kind": "damage", "amount": 20.0, "hits": 1.0, "target": "single"},),
            powers=(), generates=(), cost_rule=("per_type_this_turn", -1.0, "Skill"),
        )
        skill_deck = [self.profile("DEFEND_IRONCLAD")[0]] * 2 + [self.profile("STRIKE_IRONCLAD")[0]] * 6
        self.assertGreater(
            self.fight(skill_deck + [synth_skill_reducer])["frontload"],
            self.fight(skill_deck + [wound])["frontload"],
        )

    def test_dead_high_cost_card_does_not_inflate_energy_when_adding_zero_cost_cards(self):
        soul = self.profile("SOUL")[0]
        anger = self.profile("ANGER")[0]
        bury = self.profile("BURY")[0]
        armaments = self.profile("ARMAMENTS")[0]

        zero_deck = [soul] * 5
        with_bury = self.fight(zero_deck + [bury])
        self.assertLess(with_bury["energy"], self.fight(zero_deck)["energy"])
        # Adding an unrelated 0-cost card to a deck holding an unplayable Bury must not inflate energy.
        with_bury_and_zero = self.fight(zero_deck + [bury, anger])
        self.assertLessEqual(with_bury_and_zero["energy"], with_bury["energy"] + 1e-12)
        # In-fight upgrade support (Armaments) must not double-count Bury's upgraded profile brick cost.
        with_armaments_base = self.fight(zero_deck + [armaments, bury])
        self.assertGreater(with_armaments_base["energy"], 0.0)
        self.assertAlmostEqual(
            self.fight(zero_deck + [bury, soul])["energy"],
            with_bury["energy"],
            places=9,
        )

    def test_x_cost_zero_energy_grants_no_free_triggers_and_positive_x_updates_energy_spent(self):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, _Engine

        # Energy-saturated deck (demand 5 > supply 3 -> x_value == 0).
        saturated = [self.profile("STRIKE_IRONCLAD")[0]] * 5 + [self.profile("DEFEND_IRONCLAD")[0]] * 5
        whirlwind = self.profile("WHIRLWIND", 0)[0]
        tempest_plus = self.profile("TEMPEST", 1)[0]
        wound = self.profile("WOUND")[0]
        shuriken = self.relic("SHURIKEN")[0]
        ornamental_fan = self.relic("ORNAMENTAL_FAN")[0]

        # At X=0, Whirlwind (no base non-X effect) gets 0 plays and grants zero free Shuriken/Fan procs.
        ww_caps = self.fight(saturated + [whirlwind], (shuriken, ornamental_fan))
        wound_caps = self.fight(saturated + [wound], (shuriken, ornamental_fan))
        self.assertAlmostEqual(ww_caps["frontload"], wound_caps["frontload"], places=9)
        self.assertAlmostEqual(ww_caps["defense"], wound_caps["defense"], places=9)
        self.assertAlmostEqual(ww_caps["scaling"], wound_caps["scaling"], places=9)

        # Tempest+ and Malaise+ have non-zero X=0 effects (X+1), so they still play at X=0.
        from advisor.deck_mechanics import ORB_TYPES, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        orbs = {orb: self.repository.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        orb_sit = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, orb_slots=3.0, orbs=orbs)
        tempest_caps, _ = deck_capabilities(saturated + [tempest_plus], [], orb_sit, params)
        wound_orb_caps, _ = deck_capabilities(saturated + [wound], [], orb_sit, params)
        self.assertGreater(tempest_caps["frontload"], wound_orb_caps["frontload"])

        malaise_plus = self.profile("MALAISE", 1)[0]
        self.assertGreater(
            self.fight(saturated + [malaise_plus])["defense"],
            self.fight(saturated + [wound])["defense"],
        )

        # With surplus energy, an X-cost card spends energy and raises energy_spent for Helix Drill.
        soul = self.profile("SOUL")[0]
        brace = self.profile("BRACE", 0)[0]
        helix_drill = self.profile("HELIX_DRILL", 0)[0]
        situation = Situation(6.0, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0)

        engine_wound = _Engine([soul] * 4 + [helix_drill, wound], [], situation, params)
        caps_wound, _ = engine_wound.run()
        engine_brace = _Engine([soul] * 4 + [helix_drill, brace], [], situation, params)
        caps_brace, _ = engine_brace.run()
        self.assertAlmostEqual(engine_wound.energy_spent, 0.0, places=9)
        self.assertGreater(engine_brace.energy_spent, 0.0)
        self.assertGreater(caps_brace["frontload"], caps_wound["frontload"])


class FoolMechanicsTests(unittest.TestCase):
    """Fool (v0.114.0) shared-kernel mechanics: arrows, Impaled, Aim, Stretch, melodies."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def profile(self, card_id, upgrades=0):
        from advisor.deck_mechanics import card_profile

        return card_profile(self.repository, card_id, upgrades)

    def relic(self, relic_id):
        from advisor.deck_mechanics import relic_profile

        return relic_profile(self.repository, relic_id)

    def fight(self, cards, relics=(), turns=6.0, arrow_slots=1.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        situation = Situation(turns, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, arrow_slots=arrow_slots)
        return deck_capabilities(list(cards), list(relics), situation, params)[0]

    def test_damage_triggers_follow_actual_shots(self):
        shot = self.profile("FOOLISH_SHOT")[0]
        venom = self.profile("ENVENOM")[0]
        gains = [
            self.fight([shot, venom], arrow_slots=n)["frontload"]
            - self.fight([shot], arrow_slots=n)["frontload"]
            for n in range(3)
        ]
        self.assertEqual(gains[0], 0.0)
        self.assertGreater(gains[1], 0.0)
        self.assertAlmostEqual(gains[2], 2 * gains[1])

    def test_pet_hit_trigger_needs_a_live_pet(self):
        from dataclasses import replace

        poke = self.profile("POKE")[0]
        venom = self.profile("ENVENOM")[0]
        power, = venom.powers
        trigger, = power.mechanics
        pet_filter = {**trigger["filter"], "dealer": "owner_or_owner_pet"}
        pet_power = replace(power, mechanics=({**trigger, "filter": pet_filter},))
        pet_venom = replace(venom, powers=(pet_power,))
        self.assertEqual(self.fight([poke, pet_venom])["frontload"], 0.0)
        relics = [self.relic("BOUND_PHYLACTERY")[0]]
        self.assertGreater(self.fight([poke, pet_venom], relics)["frontload"],
                           self.fight([poke, venom], relics)["frontload"])

    def test_no_kill_rewards_from_an_unfired_shot(self):
        shot = self.profile("FOOLISH_SHOT")[0]
        horn = self.relic("GREMLIN_HORN")[0]
        for slots in (0, 1):
            base = self.fight([shot], arrow_slots=slots)
            with_horn = self.fight([shot], [horn], arrow_slots=slots)
            if slots:
                self.assertGreater(with_horn["energy"], base["energy"])
            else:
                self.assertEqual(with_horn, base)

    def test_arrow_shots_require_arrow_slots_and_benefit_from_quiver_and_dislodge(self):
        shot, gaps = self.profile("FOOLISH_SHOT")
        self.assertEqual(gaps, ())
        strike = self.profile("STRIKE_FOOL")[0]
        defend = self.profile("DEFEND_FOOL")[0]
        # Without any arrow slot, an arrow shot deals 0 damage.
        self.assertEqual(self.fight([shot], arrow_slots=0.0)["frontload"], 0.0)
        self.assertGreater(self.fight([shot], arrow_slots=1.0)["frontload"], 0.0)
        # In an arrow-starved deck (many shots, few non-arrow attacks), Quiver and Uproot increase frontload.
        starved = [shot] * 4 + [defend] * 4
        quiver, q_gaps = self.profile("QUIVER")
        uproot, u_gaps = self.profile("UPROOT")
        self.assertEqual(q_gaps, ())
        self.assertEqual(u_gaps, ())
        self.assertGreater(self.fight(starved + [quiver])["frontload"], self.fight(starved)["frontload"])
        self.assertGreater(self.fight(starved + [uproot])["frontload"], self.fight(starved)["frontload"])
        # Adding strikes helps recycle arrows via Impaled hit-counter (every 3 powered hits).
        self.assertGreater(self.fight([shot, strike] * 4)["frontload"], self.fight([shot] * 4 + [defend] * 4)["frontload"])

    def test_aim_scales_with_shots_and_multi_hit_or_heavy_shot_and_zero_without_shots(self):
        nock, gaps = self.profile("NOCK")
        self.assertEqual(gaps, ())
        song_bow, sb_gaps = self.relic("SONG_BOW")
        self.assertEqual(sb_gaps, ())
        strike = self.profile("STRIKE_FOOL")[0]
        defend = self.profile("DEFEND_FOOL")[0]
        shot = self.profile("FOOLISH_SHOT")[0]
        heavy = self.profile("HEAVY_SHOT")[0]
        heavy_plus, heavy_plus_gaps = self.profile("HEAVY_SHOT", 1)
        self.assertEqual(heavy_plus_gaps, ())
        twin, twin_gaps = self.profile("TWIN_SHOT")
        self.assertEqual(twin_gaps, ())
        # Aim has 0 value without arrow shots.
        no_shot_deck = [strike] * 4 + [defend] * 4
        self.assertAlmostEqual(
            self.fight(no_shot_deck, [song_bow])["frontload"],
            self.fight(no_shot_deck)["frontload"],
            places=9,
        )
        # With arrow shots, SongBow and Nock add frontload; HeavyShot (3x, 4x+) > TwinShot (2 hits) > FoolishShot (1x).
        one_shot = [strike] * 4 + [defend] * 3 + [shot]
        twin_deck = [strike] * 4 + [defend] * 3 + [twin]
        heavy_deck = [strike] * 4 + [defend] * 3 + [heavy]
        heavy_plus_deck = [strike] * 4 + [defend] * 3 + [heavy_plus]
        gain_one = self.fight(one_shot, [song_bow])["frontload"] - self.fight(one_shot)["frontload"]
        gain_twin = self.fight(twin_deck, [song_bow])["frontload"] - self.fight(twin_deck)["frontload"]
        gain_heavy = self.fight(heavy_deck, [song_bow])["frontload"] - self.fight(heavy_deck)["frontload"]
        gain_heavy_plus = self.fight(heavy_plus_deck, [song_bow])["frontload"] - self.fight(heavy_plus_deck)["frontload"]
        self.assertGreater(gain_one, 0.0)
        self.assertGreater(gain_twin, gain_one)
        self.assertGreater(gain_heavy, gain_twin)
        self.assertGreater(gain_heavy_plus, gain_heavy)
        self.assertGreater(self.fight(one_shot + [nock])["frontload"], self.fight(one_shot)["frontload"])

    def test_impaled_payoffs_require_arrow_shots_and_stretch_scales_with_block(self):
        nail, nail_gaps = self.profile("NAIL")
        deep_stretch, ds_gaps = self.profile("DEEP_STRETCH")
        bounce, bounce_gaps = self.profile("BOUNCE")
        exercise_mat, em_gaps = self.relic("EXERCISE_MAT")
        self.assertEqual((nail_gaps, ds_gaps, em_gaps), ((), (), ()))
        self.assertTrue(bounce_gaps)  # delayed next-turn hand return stays disclosed as gap
        strike = self.profile("STRIKE_FOOL")[0]
        defend = self.profile("DEFEND_FOOL")[0]
        shot = self.profile("FOOLISH_SHOT")[0]
        # Nail deals 0 damage without an impaled target, positive damage when shots are present.
        self.assertEqual(self.fight([nail], arrow_slots=1.0)["frontload"], 0.0)
        self.assertGreater(
            self.fight([shot] * 2 + [strike] * 3 + [nail])["frontload"],
            self.fight([shot] * 2 + [strike] * 3)["frontload"],
        )
        # Stretch adds 0 defense without block cards, positive defense with block cards.
        self.assertEqual(self.fight([strike] * 5, [exercise_mat])["defense"], 0.0)
        self.assertGreater(
            self.fight([strike] * 3 + [defend] * 3, [exercise_mat])["defense"],
            self.fight([strike] * 3 + [defend] * 3)["defense"],
        )
        self.assertGreater(
            self.fight([strike] * 3 + [defend] * 3 + [deep_stretch])["defense"],
            self.fight([strike] * 3 + [defend] * 3)["defense"],
        )
        self.assertGreater(
            self.fight([strike] * 3 + [defend] * 3 + [bounce])["defense"],
            self.fight([strike] * 3 + [defend] * 3)["defense"],
        )

    def test_melody_cards_scale_with_wah_cho_ki_and_unmodeled_effects_stay_gaps(self):
        harmonic, h_gaps = self.profile("HARMONIC_SHIELD")
        motif, m_gaps = self.profile("MOTIF")
        cho_ready = self.profile("CHO_READY")[0]
        wah_blast = self.profile("WAH_BLAST")[0]
        strike = self.profile("STRIKE_FOOL")[0]
        self.assertEqual((h_gaps, m_gaps), ((), ()))
        # Harmonic Shield (v0.114.0: base 4 + 4/melody) gains base block with no melody tags, and more with Wah/Cho.
        base_harmonic = self.fight([strike] * 4 + [harmonic])["defense"]
        self.assertGreater(base_harmonic, 0.0)
        self.assertGreater(
            self.fight([cho_ready, wah_blast, strike, strike, harmonic])["defense"],
            base_harmonic + self.fight([cho_ready, wah_blast, strike, strike, strike])["defense"],
        )
        # Isolate the melody tags so the control has the same attacks and energy demand.
        symphony, ws_gaps = self.profile("WAH_SYMPHONY")
        self.assertEqual(ws_gaps, ())
        symphony_deck = [strike] * 3 + [symphony]
        no_melody = replace(cho_ready, tags=frozenset())
        wah_only = replace(cho_ready, tags=frozenset({"Wah"}))
        base_damage = self.fight(symphony_deck + [no_melody])["frontload"]
        cho_damage = self.fight(symphony_deck + [cho_ready])["frontload"]
        self.assertGreater(cho_damage, base_damage)
        self.assertAlmostEqual(self.fight(symphony_deck + [wah_only])["frontload"], base_damage)
        for tags in ({"Ki"}, {"Cho", "Ki"}):
            with self.subTest(tags=tags):
                tagged = replace(cho_ready, tags=frozenset(tags))
                self.assertAlmostEqual(self.fight(symphony_deck + [tagged])["frontload"], cho_damage)
        # Motif draws extra cards beyond hand_size=5 in a >5-card deck only when Wah/Cho/Ki cards are played.
        self.assertEqual(self.fight([strike] * 9 + [motif])["cycle"], 0.0)
        self.assertGreater(self.fight([cho_ready, wah_blast] + [strike] * 7 + [motif])["cycle"], 0.0)
        # Reworked Trick Shot and Florescence now resolve cleanly; unmodeled Fool effects stay explicit gaps.
        self.assertEqual(self.profile("TRICK_SHOT")[1], ())
        self.assertEqual(self.profile("FLORESCENCE")[1], ())
        self.assertTrue(self.profile("OPTIMISM")[1])
        self.assertTrue(self.profile("SHOW_OFF")[1])

    def test_fool_end_to_end_card_reward_policy_scores_and_allows_skip(self):
        view = copy.deepcopy(load_golden_set()[0]["scoring_view"])
        card_tpl = copy.deepcopy(next(c for c in view["candidates"] if c["kind"] == "card"))
        skip_tpl = copy.deepcopy(next(c for c in view["candidates"] if c["kind"] == "skip"))
        deck_tpl = copy.deepcopy(view["state"]["deck"][0])

        def make_deck_entry(cid, count):
            return {**deck_tpl, "card": cid, "upgrades": 0, "count": count}

        def make_card(idx, cid):
            row = copy.deepcopy(card_tpl)
            row.update(
                candidate_id=f"{idx}:{cid}",
                entity_id=cid,
                label=cid,
                eligible=True,
                payload={**row["payload"], "card": cid, "upgrades": 0},
            )
            return row

        view["state"]["character"] = "FOOL"
        view["state"]["hp"] = 77
        view["state"]["max_hp"] = 77
        view["state"]["deck"] = [
            make_deck_entry("STRIKE_FOOL", 5),
            make_deck_entry("DEFEND_FOOL", 4),
            make_deck_entry("FOOLISH_SHOT", 1),
        ]
        view["state"]["relics"] = ["SONG_BOW"]
        view["candidates"] = [
            make_card(0, "HEAVY_SHOT"),
            make_card(1, "DEEP_STRETCH"),
            make_card(2, "NOCK"),
            copy.deepcopy(skip_tpl),
        ]
        result = PolicyRegistry([DeckFitnessPolicy(self.repository)]).recommend(card_reward_request(view))
        self.assertIn(result.status, ("recommend", "skip"))
        scored = {row.candidate_id: row for row in result.candidates}
        for cid in ("0:HEAVY_SHOT", "1:DEEP_STRETCH", "2:NOCK", "skip"):
            self.assertIsNotNone(scored[cid].score, cid)
            self.assertFalse(scored[cid].data_gaps, cid)
        # Skip stays a formal scored candidate and beats a zero-synergy card (Nail without shots).
        view_no_shots = copy.deepcopy(view)
        view_no_shots["state"]["deck"] = [
            make_deck_entry("STRIKE_FOOL", 5),
            make_deck_entry("DEFEND_FOOL", 5),
        ]
        view_no_shots["candidates"] = [make_card(0, "NAIL"), copy.deepcopy(skip_tpl)]
        skip_result = PolicyRegistry([DeckFitnessPolicy(self.repository)]).recommend(card_reward_request(view_no_shots))
        self.assertEqual(skip_result.recommended_candidate_id, "skip")

    def test_v0113_boundary_fixes_isolate_non_fool_and_resolve_dynamic_hits_and_blocks(self):
        # first_of_tag_this_turn must stay unsupported on damage modifiers (no Silent Phantom Blades overcount).
        _, pb_gaps = self.profile("PHANTOM_BLADES")
        self.assertTrue(
            any("filter:first_of_tag_this_turn" in gap for gap in pb_gaps),
            pb_gaps,
        )
        # Mechanic effects with scale (Obsidian Vice) disclose a gap instead of silently scoring flat damage.
        _, ov_gaps = self.relic("OBSIDIAN_VICE")
        self.assertTrue(any("effect_scale:mechanic" in gap for gap in ov_gaps), ov_gaps)
        # Tormentous Collar uses documented filter.fight_kind=ELITE and scores with no gaps.
        collar, collar_gaps = self.relic("TORMENTOUS_COLLAR")
        self.assertEqual(collar_gaps, ())
        self.assertTrue(collar.mechanics)
        # Cho Firm conditional second block must not double-count Stretch when arrow_slots=0.
        cho_firm = self.profile("CHO_FIRM")[0]
        strike = self.profile("STRIKE_FOOL")[0]
        exercise_mat = self.relic("EXERCISE_MAT")[0]
        gain_no_arrow = (
            self.fight([cho_firm] + [strike] * 4, [exercise_mat], turns=6.0, arrow_slots=0.0)["defense"]
            - self.fight([cho_firm] + [strike] * 4, [], turns=6.0, arrow_slots=0.0)["defense"]
        )
        gain_with_arrow = (
            self.fight([cho_firm] + [strike] * 4, [exercise_mat], turns=6.0, arrow_slots=1.0)["defense"]
            - self.fight([cho_firm] + [strike] * 4, [], turns=6.0, arrow_slots=1.0)["defense"]
        )
        self.assertAlmostEqual(gain_no_arrow, 1.0, places=5)
        self.assertAlmostEqual(gain_with_arrow, 2.0, places=5)
        # Melodic Shot + Song Bow must scale Aim with resolved hits_scale (> 1x when melodies are played).
        melodic = self.profile("MELODIC_SHOT")[0]
        wah = self.profile("WAH_SWEEP")[0]
        cho = self.profile("CHO_READY")[0]
        defend = self.profile("DEFEND_FOOL")[0]
        song_bow = self.relic("SONG_BOW")[0]
        melodic_gain = (
            self.fight([melodic, wah, cho, strike, defend], [song_bow], turns=6.0, arrow_slots=1.0)["frontload"]
            - self.fight([melodic, wah, cho, strike, defend], [], turns=6.0, arrow_slots=1.0)["frontload"]
        )
        self.assertGreater(melodic_gain, 1.2)
        # Explosive Arrows fires on every owner arrow impale (not multiplied again by impaled_prob).
        explosive, ea_gaps = self.profile("EXPLOSIVE_ARROWS")
        shot = self.profile("FOOLISH_SHOT")[0]
        self.assertEqual(ea_gaps, ())
        ea_gain = (
            self.fight([shot] * 2 + [strike] * 4 + [defend] * 4 + [explosive])["frontload"]
            - self.fight([shot] * 2 + [strike] * 4 + [defend] * 4)["frontload"]
        )
        # Net gain after 1-card deck dilution is ~1.43/turn (was ~0.73/turn with double impaled_prob penalty).
        self.assertGreater(ea_gain, 1.2)


class Wave2GenericPrimitivesTests(unittest.TestCase):
    """Regression coverage for Wave 2 P1-C generic mechanic primitives."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def profile(self, card_id, upgrades=0):
        from advisor.deck_mechanics import card_profile

        return card_profile(self.repository, card_id, upgrades)

    def relic(self, relic_id):
        from advisor.deck_mechanics import relic_profile

        return relic_profile(self.repository, relic_id)

    def fight(self, cards, relics=(), *, incoming_attack=10.0, extra_enemies=0.0, turns=6.0, player_frail=0.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, deck_capabilities

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        situation = Situation(
            turns, extra_enemies, incoming_attack, {"MONSTER": 1.0}, 1.0, 0,
            player_frail=player_frail,
        )
        return deck_capabilities(list(cards), list(relics), situation, params)[0]

    @staticmethod
    def without(card_obj, kind):
        return replace(card_obj, effects=tuple(e for e in card_obj.effects if e["kind"] != kind))

    def test_generated_status_penalties_follow_exposure_without_playing(self):
        strikes = [self.profile("STRIKE_DEFECT")[0]] * 4
        for source_id, dimension in (("OVERCLOCK", "defense"), ("TURBO", "energy")):
            source, gaps = self.profile(source_id)
            self.assertEqual(gaps, ())
            generated, = source.generates
            self.assertIsNone(generated.profile.cost)
            for destination in ("discard", "draw", "hand"):
                with self.subTest(source=source_id, destination=destination):
                    made = replace(generated, destination=destination)
                    inert = replace(made, profile=self.profile("WOUND")[0])

                    def value(g):
                        return self.fight(strikes + [replace(source, generates=(g,))])[dimension]

                    # Direct placement in hand is not a draw event.
                    if dimension == "energy" and destination == "hand":
                        self.assertEqual(value(made), value(inert))
                    else:
                        self.assertLess(value(made), value(inert))
            self.assertLess(self.fight(strikes + [source])[dimension],
                            self.fight(strikes + [replace(source, generates=())])[dimension])

    def test_unplayable_penalties_scale_with_draws_and_keep_dynamic_gaps(self):
        burn, void = (self.profile(cid)[0] for cid in ("BURN", "VOID"))
        strike = self.profile("STRIKE_DEFECT")[0]
        self.assertEqual(self.fight([burn])["defense"], -2.0)
        self.assertEqual(self.fight([burn] + [strike] * 9)["defense"], -1.0)
        self.assertAlmostEqual(self.fight([void, strike])["energy"], 3.0 - 1.0 / 6.0)
        self.assertTrue(self.profile("REGRET")[1])  # hand-size scaling
        self.assertTrue(self.profile("TOXIC")[1])   # playable, may leave hand

    def test_drawn_type_uses_deck_share_and_block_upgrade(self):
        attack = self.profile("STRIKE_SILENT")[0]
        skill = replace(attack, card_type="Skill")
        for upgrade, block in ((0, 3.0), (1, 5.0)):
            plan, gaps = self.profile("ESCAPE_PLAN", upgrade)
            self.assertEqual(gaps, ())
            self.assertAlmostEqual(self.fight([plan] + [attack] * 3)["defense"], block / 4)
            self.assertAlmostEqual(self.fight([plan] + [skill] * 3)["defense"], block)
            self.assertEqual(self.fight([plan, skill], [self.relic("FIDDLE")[0]])["defense"], 0.0)

    def test_early_play_draw_uses_actual_plays_and_upgraded_threshold(self):
        blank = self.profile("WOUND")[0]
        free = replace(self.profile("STRIKE_DEFECT")[0], cost=0.0)
        draws = []
        for upgrade in (0, 1):
            early, gaps = self.profile("FTL", upgrade)
            self.assertEqual(gaps, ())
            slow = self.fight([early] + [blank] * 9)["cycle"]
            fast = self.fight([early] + [free] * 9)["cycle"]
            pure = replace(early, effects=({"kind": "draw", "amount": 1},))
            self.assertAlmostEqual(slow, self.fight([pure] + [blank] * 9)["cycle"])
            self.assertGreater(slow, fast)
            draws.append(fast)
        self.assertGreater(draws[1], draws[0])

    def test_hand_replacement_has_less_cycle_than_pure_draw(self):
        filler = [self.profile("STRIKE_DEFECT")[0]] * 10
        cycles = []
        for upgrade, amount in ((0, 4), (1, 6)):
            recycle, gaps = self.profile("REBOOT", upgrade)
            self.assertEqual(gaps, ())
            pure = replace(recycle, effects=({"kind": "draw", "amount": amount},))
            cycle = self.fight(filler + [recycle])["cycle"]
            self.assertGreater(cycle, 0.0)
            self.assertLess(cycle, self.fight(filler + [pure])["cycle"])
            # The explicit shuffle fires once per fight in addition to normal cycling.
            abacus = self.relic("THE_ABACUS")[0]
            defense = self.fight(filler + [recycle], [abacus])["defense"]
            self.assertAlmostEqual(defense, 6 * ((5 + cycle) / 11 + 1 / 6))
            cycles.append(cycle)
        self.assertGreater(cycles[1], cycles[0])

    def test_star_triggers_count_gain_events_and_paid_series_independently(self):
        power, gaps = self.profile("BLACK_HOLE")
        self.assertEqual(gaps, ())
        seven = self.profile("SEVEN_STARS")[0]
        gain = self.profile("GLOW", 1)[0]  # two stars in one gain
        spend = self.profile("FALLING_STAR")[0]  # costs two stars, single target

        def damage(*cards):
            return self.fight([power, *cards], extra_enemies=1.0)["aoe"]

        self.assertEqual(damage(), 0.0)
        self.assertEqual(damage(seven), 0.0)
        self.assertEqual(damage(gain), 3.0)
        self.assertEqual(damage(gain, spend), 6.0)
        self.assertEqual(damage(self.profile("GLOW")[0], spend), 4.5)
        self.assertEqual(damage(gain, replace(spend, cost=9)), 3.0)

    def test_star_power_order_free_plays_and_replays(self):
        trigger = self.profile("BLACK_HOLE")[0]
        generator = self.profile("GENESIS")[0]
        spend = self.profile("FALLING_STAR")[0]
        for pair in ([trigger, generator], [generator, trigger]):
            self.assertAlmostEqual(self.fight(pair, extra_enemies=1.0)["aoe"], 3.0)
        free = self.profile("VOID_FORM")[0]
        replay = self.profile("ONE_TWO_PUNCH")[0]
        waived = self.fight([trigger, free, spend], extra_enemies=1.0)
        self.assertGreater(waived["frontload"], 0.0)
        self.assertEqual(waived["aoe"], 0.0)
        repeated = self.fight([trigger, generator, spend, replay], extra_enemies=1.0)
        self.assertGreater(repeated["frontload"], self.fight([trigger, generator, spend])["frontload"])
        self.assertEqual(repeated["aoe"], 6.0)

    def _relic_capabilities(self, cards, relic_id, fights=10, *, period=None):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import Situation, deck_capabilities

        relic, gaps = self.relic(relic_id)
        self.assertEqual(gaps, ())
        if period is not None:
            relic = replace(relic, mechanics=({**relic.mechanics[0], "every": period},))
        situation = Situation(6.0, 0.0, 10.0, {"MONSTER": fights}, 1.0, 0)
        caps, gaps = deck_capabilities(
            cards, [relic], situation, self.repository.mechanic_constant(PARAMETERS_KEY),
        )
        self.assertEqual(gaps, (f"relic_runtime_counter_unknown:{relic_id}",))
        return caps

    def test_run_damage_and_energy_only_count_matching_plays(self):
        attack = self.profile("STRIKE_IRONCLAD")[0]
        skill = self.profile("DEFEND_IRONCLAD")[0]
        for n in (0, 5, 10):
            cards = [attack] * n + [skill] * (10 - n)
            base = self.fight(cards)
            damage = self._relic_capabilities(cards, "PEN_NIB")["frontload"]
            self.assertAlmostEqual(damage, base["frontload"] * 1.1)
            if n:
                self.assertGreater(damage, base["frontload"])
            else:
                self.assertEqual(damage, 0)
            # Two feedback updates before the final pass, at 1 energy/10 attacks.
            rate = n / 100.0
            energy = self._relic_capabilities(cards, "NUNCHAKU")["energy"]
            self.assertAlmostEqual(energy, base["energy"] * (1 + rate + rate ** 2))

    def test_run_turn_and_play_periods_are_applied_once(self):
        cards = [self.profile("STRIKE_IRONCLAD")[0]] * 10
        for relic, turns in (("HAPPY_FLOWER", 3), ("FAKE_HAPPY_FLOWER", 5)):
            self.assertAlmostEqual(self._relic_capabilities(cards, relic)["energy"], (3 + 1 / turns) / 5)
        for relic, delta in (("PENDULUM", 1 / 3), ("POLLINOUS_CORE", 2 / 4)):
            self.assertAlmostEqual(self._relic_capabilities(cards, relic)["cycle"], delta)
        # This assembly has no Ink Bottle. Exercise the same event shape
        # using a reviewed draw trigger and a synthetic ten-play period.
        self.assertEqual(self.relic("INK_BOTTLE"), (None, ("relic_fact_missing:INK_BOTTLE",)))
        self.assertAlmostEqual(self._relic_capabilities(cards, "IRON_CLUB")["cycle"], 3 / 4)
        self.assertAlmostEqual(self._relic_capabilities(cards, "IRON_CLUB", period=10)["cycle"], 3 / 10)

    def test_limited_effects_use_remaining_fights_and_keep_their_sign(self):
        cards = [self.profile("STRIKE_IRONCLAD")[0]] * 5 + [self.profile("DEFEND_IRONCLAD")[0]] * 5
        base = self.fight(cards)
        for relic, window in (("BONE_TEA", 1), ("EMBER_TEA", 5), ("TEA_OF_DISCOURTESY", 1)):
            with self.subTest(relic=relic):
                full = self._relic_capabilities(cards, relic, 1)
                delta = full["frontload"] - base["frontload"]
                if relic == "TEA_OF_DISCOURTESY":
                    self.assertLess(delta, 0)
                    self.assertLessEqual(full["energy"], base["energy"])
                else:
                    self.assertGreater(delta, 0)
                for fights in (2, 5, 10):
                    caps = self._relic_capabilities(cards, relic, fights)
                    self.assertAlmostEqual(caps["frontload"] - base["frontload"], delta * min(1, window / fights))

    def test_star_quantity_triggers_and_run_counter_use_paid_units(self):
        child, gaps = self.profile("CHILD_OF_THE_STARS")
        self.assertEqual(gaps, ())
        dust, gaps = self.relic("GALACTIC_DUST")
        self.assertEqual(gaps, ())
        gain = self.profile("GLOW", 1)[0]
        spend = replace(self.profile("FALLING_STAR")[0], effects=())
        self.assertEqual(self.fight([child, spend], [dust])["defense"], 0.0)
        self.assertEqual(self.fight([child, gain, spend])["defense"], 4.0)
        self.assertEqual(self.fight([child, gain, spend], [dust])["defense"], 6.0)
        mini, gaps = self.relic("MINI_REGENT")
        self.assertEqual(gaps, ())
        attack = self.profile("FALLING_STAR")[0]
        self.assertEqual(self.fight([attack], [mini])["scaling"], 0.0)
        self.assertGreater(self.fight([gain, attack], [mini])["scaling"], 0.0)

    def test_retain_hand_needs_unused_cards_and_real_block(self):
        plans, gaps = self.profile("WELL_LAID_PLANS")
        self.assertFalse(gaps)
        blank = replace(plans, powers=())
        self.assertEqual(self.fight([plans])["defense"], 0)
        cards = [self.profile("DEFEND_SILENT")[0]] * 6
        before, after = (self.fight(cards + [p]) for p in (blank, plans))
        for axis in ("cycle", "defense", "energy"):
            self.assertGreater(after[axis], before[axis])

    def test_all_targets_only_convert_matching_single_damage(self):
        for power, target in (("SEEKING_EDGE", "SOVEREIGN_BLADE"), ("FAN_OF_KNIVES", "SHIV")):
            source, gaps = self.profile(power)
            self.assertFalse(gaps)
            # Isolate targeting from generated cards and forge on the source.
            source = replace(source, generates=(), effects=())
            strike = self.profile("STRIKE_REGENT")[0]
            attack = self.profile(target)[0]
            self.assertEqual(self.fight([source, strike], extra_enemies=1)["aoe"], 0)
            before, after = (self.fight([p, attack], extra_enemies=1)
                             for p in (replace(source, powers=()), source))
            self.assertGreater(after["aoe"], before["aoe"])
            self.assertAlmostEqual(after["frontload"], before["frontload"])

    def test_first_free_plays_only_save_payable_cost_next_turn(self):
        from advisor.deck_mechanics import power_use

        power, gaps = power_use(self.repository, "VoidForm", 2)
        self.assertFalse(gaps)
        blank = replace(self.profile("ANGER")[0], powers=())
        active = replace(blank, powers=(power,))
        self.assertEqual(self.fight([active]), self.fight([blank]))
        attacks = [self.profile("BASH")[0]] * 5
        def compare(turns):
            return [self.fight([p] + attacks, turns=turns)["energy"] for p in (blank, active)]
        before, after = compare(1)
        self.assertEqual(before, after)
        before, after = compare(6)
        self.assertGreater(after, before)
        self.assertLessEqual(3 / before - 3 / after, 2 * 2)
        stars = replace(attacks[0], star_cost=2, cost=0)
        self.assertGreater(self.fight([active, stars])["frontload"], self.fight([blank, stars])["frontload"])

    def test_empty_draw_pile_is_rare_and_benefits_from_draw_control(self):
        finale, gaps = self.profile("GRAND_FINALE")
        self.assertFalse(gaps)
        defend = self.profile("DEFEND_SILENT")[0]
        draw = self.profile("BACKFLIP")[0]
        def damage(cards):
            return self.fight([finale] + cards, extra_enemies=1)["aoe"]
        self.assertTrue(0 < damage([defend] * 30) < 0.2)
        self.assertLess(damage([defend] * 30), damage([defend] * 9))
        self.assertLess(damage([defend] * 9), damage([draw] * 9))

    def test_choice_upgraded_resolves_true_grit_without_gaps(self):
        base, base_gaps = self.profile("TRUE_GRIT", 0)
        upgraded, up_gaps = self.profile("TRUE_GRIT", 1)
        self.assertEqual(base_gaps, ())
        self.assertEqual(up_gaps, ())
        self.assertEqual(
            next(e["choice"] for e in base.effects if e["kind"] == "exhaust_other"),
            "random",
        )
        self.assertEqual(
            next(e["choice"] for e in upgraded.effects if e["kind"] == "exhaust_other"),
            "choose",
        )
        deck = [self.profile("STRIKE_IRONCLAD")[0]] * 4
        self.assertGreater(
            self.fight(deck + [upgraded])["defense"],
            self.fight(deck + [base])["defense"],
        )

    def test_unpowered_damage_ignores_strength_and_vulnerable(self):
        cap, gaps = self.profile("CAPTURE_SPIRIT", 0)
        _, up_gaps = self.profile("CAPTURE_SPIRIT", 1)
        self.assertEqual((gaps, up_gaps), ((), ()))
        self.assertFalse(any("effect_key:powered" in g for g in gaps))

        defends = [self.profile("DEFEND_NECROBINDER")[0]] * 4
        strike = self.profile("STRIKE_NECROBINDER")[0]
        vajra = self.relic("VAJRA")[0]
        marbles = self.relic("BAG_OF_MARBLES")[0]

        cap_base = self.fight([cap] + defends)["frontload"]
        self.assertGreater(cap_base, 0.0)
        self.assertAlmostEqual(self.fight([cap] + defends, [vajra])["frontload"], cap_base, places=9)
        self.assertAlmostEqual(self.fight([cap] + defends, [marbles])["frontload"], cap_base, places=9)

        strike_base = self.fight([strike] + defends)["frontload"]
        self.assertGreater(self.fight([strike] + defends, [vajra])["frontload"], strike_base)
        self.assertGreater(self.fight([strike] + defends, [marbles])["frontload"], strike_base)

    def test_amount_from_damage_dealt_applies_matching_doom_for_blight_strike(self):
        blight, gaps = self.profile("BLIGHT_STRIKE", 0)
        self.assertFalse(any("amount_from" in g or "amount_text" in g for g in gaps), gaps)

        defends = [self.profile("DEFEND_NECROBINDER")[0]] * 4
        vajra = self.relic("VAJRA")[0]
        no_doom = self.without(blight, "apply_power")

        with_doom_caps = self.fight([blight] + defends)
        plain_hit = self.fight([no_doom] + defends)["frontload"]
        self.assertGreater(with_doom_caps["scaling"], 0.0)
        self.assertAlmostEqual(
            with_doom_caps["frontload"] + with_doom_caps["scaling"],
            2.0 * plain_hit,
            places=6,
        )

        boosted_caps = self.fight([blight] + defends, [vajra])
        boosted_hit = self.fight([no_doom] + defends, [vajra])["frontload"]
        self.assertGreater(boosted_caps["scaling"], with_doom_caps["scaling"])
        self.assertAlmostEqual(
            boosted_caps["frontload"] + boosted_caps["scaling"],
            2.0 * boosted_hit,
            places=6,
        )

    def test_target_intends_attack_gates_go_for_the_eyes_weak(self):
        gfte, gaps = self.profile("GO_FOR_THE_EYES", 0)
        self.assertFalse(any("target_intends_attack" in g for g in gaps), gaps)

        strikes = [self.profile("STRIKE_DEFECT")[0]] * 4
        no_weak = self.without(gfte, "apply_power")

        self.assertAlmostEqual(
            self.fight([gfte] + strikes, incoming_attack=0.0)["defense"],
            0.0,
            places=9,
        )
        self.assertAlmostEqual(
            self.fight([no_weak] + strikes, incoming_attack=10.0)["defense"],
            0.0,
            places=9,
        )
        self.assertGreater(
            self.fight([gfte] + strikes, incoming_attack=10.0)["defense"],
            0.0,
        )

    def test_plating_relic_gorget_grants_unpowered_defense_without_gaps(self):
        gorget, gaps = self.relic("GORGET")
        self.assertEqual(gaps, ())
        self.assertEqual([u.power_id for u in gorget.powers], ["PLATING"])

        strikes = [self.profile("STRIKE_IRONCLAD")[0]] * 5
        base_def = self.fight(strikes)["defense"]
        gorget_def = self.fight(strikes, [gorget])["defense"]
        frail_def = self.fight(strikes, [gorget], player_frail=1.0)["defense"]
        self.assertEqual(base_def, 0.0)
        self.assertGreater(gorget_def, 0.0)
        self.assertAlmostEqual(frail_def, gorget_def, places=9)

    def test_card_generated_and_power_applied_triggers_require_matching_sources(self):
        smokestack, smoke_gaps = self.profile("SMOKESTACK", 0)
        shroud, shroud_gaps = self.profile("SHROUD", 0)
        self.assertEqual((smoke_gaps, shroud_gaps), ((), ()))

        blank_smoke = replace(smokestack, powers=())
        defends = [self.profile("DEFEND_DEFECT")[0]] * 3
        blade_dance = self.profile("BLADE_DANCE")[0]
        turbo = self.profile("TURBO")[0]

        # Smokestack triggers only on owner-created Status cards (not plain decks or Shivs).
        self.assertAlmostEqual(
            self.fight(defends + [smokestack], extra_enemies=1.0)["frontload"],
            self.fight(defends + [blank_smoke], extra_enemies=1.0)["frontload"],
            places=9,
        )
        self.assertAlmostEqual(
            self.fight(defends + [blade_dance, smokestack], extra_enemies=1.0)["frontload"],
            self.fight(defends + [blade_dance, blank_smoke], extra_enemies=1.0)["frontload"],
            places=9,
        )
        smoke_with_turbo = self.fight(defends + [turbo, smokestack], extra_enemies=1.0)
        blank_with_turbo = self.fight(defends + [turbo, blank_smoke], extra_enemies=1.0)
        self.assertGreater(smoke_with_turbo["frontload"], blank_with_turbo["frontload"])
        self.assertGreater(smoke_with_turbo["aoe"], blank_with_turbo["aoe"])

        # Shroud triggers only when the owner applies Doom (not plain decks or Vulnerable).
        blank_shroud = replace(shroud, powers=())
        strikes = [self.profile("STRIKE_NECROBINDER")[0]] * 3
        bash = self.profile("BASH")[0]
        blight = self.profile("BLIGHT_STRIKE")[0]
        self.assertAlmostEqual(
            self.fight(strikes + [shroud])["defense"],
            self.fight(strikes + [blank_shroud])["defense"],
            places=9,
        )
        self.assertAlmostEqual(
            self.fight(strikes + [bash, shroud])["defense"],
            self.fight(strikes + [bash, blank_shroud])["defense"],
            places=9,
        )
        self.assertGreater(
            self.fight(strikes + [blight, shroud])["defense"],
            self.fight(strikes + [blight, blank_shroud])["defense"],
        )

    def test_structured_move_card_primitives_have_no_gaps_and_improve_cycle(self):
        for cid in ("COSMIC_INDIFFERENCE", "PHOTON_CUT", "LOCKED_IN"):
            for upgrades in (0, 1):
                _, gaps = self.profile(cid, upgrades)
                self.assertEqual(gaps, (), (cid, upgrades))

        cosmic = self.profile("COSMIC_INDIFFERENCE", 0)[0]
        photon = self.profile("PHOTON_CUT", 0)[0]
        locked = self.profile("LOCKED_IN", 0)[0]
        regent_deck = [self.profile("STRIKE_REGENT")[0]] * 5 + [self.profile("DEFEND_REGENT")[0]] * 4

        # Discard-to-top-of-draw adds positive cycle value over plain block.
        self.assertGreater(
            self.fight(regent_deck + [cosmic])["cycle"],
            self.fight(regent_deck + [self.without(cosmic, "top_deck")])["cycle"],
        )
        # Draw + hand-to-top-of-draw yields net positive cycle, below an unrestricted draw.
        photon_cycle = self.fight(regent_deck + [photon])["cycle"]
        no_top_cycle = self.fight(regent_deck + [self.without(photon, "top_deck")])["cycle"]
        plain_attack_cycle = self.fight(
            regent_deck + [self.without(self.without(photon, "top_deck"), "draw")]
        )["cycle"]
        self.assertGreater(photon_cycle, plain_attack_cycle)
        self.assertLess(photon_cycle, no_top_cycle)

        # Filtered draw-pile tutor (Locked In) adds cycle only when matching Shoot cards exist.
        strikes = [self.profile("STRIKE_FOOL")[0]] * 7
        shots = [self.profile("FOOLISH_SHOT")[0]] * 2
        self.assertAlmostEqual(self.fight(strikes + [locked])["cycle"], 0.0, places=9)
        self.assertGreater(self.fight(strikes[:5] + shots + [locked])["cycle"], 0.0)


class Wave1ASettlementConservationTests(unittest.TestCase):
    """Conservation and reachability invariants for Sly, play limits, orbs, stars and Star-X."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def profile(self, card_id, upgrades=0):
        from advisor.deck_mechanics import card_profile

        return card_profile(self.repository, card_id, upgrades)

    def relic(self, relic_id):
        from advisor.deck_mechanics import relic_profile

        return relic_profile(self.repository, relic_id)

    def run_engine(self, cards, relics=(), *, turns=6.0, slots=3.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import ORB_TYPES, Situation, _Engine

        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        orbs = {orb: self.repository.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        sit = Situation(turns, 0.0, 10.0, {"MONSTER": 1.0}, 1.0, 0, orb_slots=slots, orbs=orbs)
        engine = _Engine(cards, relics, sit, params)
        caps, gaps = engine.run()
        return engine, caps, gaps

    def test_sly_conserves_draw_rate_once_per_fight_and_frees_energy(self):
        ff = self.profile("FLICK_FLACK")[0]
        surv = self.profile("SURVIVOR")[0]
        abr = self.profile("ABRASIVE")[0]
        defend = self.profile("DEFEND_SILENT")[0]

        # Flick Flack + Survivor: never doubles above 1.0 play/turn (7.0 frontload).
        eng_ff, caps_ff, _ = self.run_engine([ff, surv])
        self.assertAlmostEqual(caps_ff["frontload"], 7.0, places=6)
        self.assertLessEqual(eng_ff.last_plays[id(ff)], eng_ff.rates[id(ff)] + 1e-9)

        # Abrasive (once_per_fight=True) + Survivor: at most 1 play in 6 turns.
        self.assertTrue(abr.once_per_fight)
        eng_abr, caps_abr, _ = self.run_engine([abr, surv], turns=6.0)
        self.assertLessEqual(eng_abr.last_plays[id(abr)] * 6.0, 1.0 + 1e-9)
        self.assertAlmostEqual(eng_abr.last_plays[id(abr)], 1.0 / 6.0, places=6)
        self.assertAlmostEqual(caps_abr["defense"], 9.0, places=6)

        # Sly free plays release ordinary energy for other paid cards.
        abr_no_sly = replace(abr, sly=False)
        _, caps_sly_free, _ = self.run_engine([abr, surv, defend, defend, defend])
        _, caps_paid_only, _ = self.run_engine([abr_no_sly, surv, defend, defend, defend])
        self.assertGreater(caps_sly_free["defense"], caps_paid_only["defense"])

    def test_sly_chosen_vs_random_duplicates_and_replay_modifiers(self):
        ff = self.profile("FLICK_FLACK")[0]
        surv = self.profile("SURVIVOR")[0]
        untouch = self.profile("UNTOUCHABLE")[0]
        echo = self.profile("ECHO_FORM")[0]
        burst = self.profile("BURST")[0]
        prepared = self.profile("PREPARED")[0]
        ricochet = self.profile("RICOCHET")[0]
        strikes = [self.profile("STRIKE_SILENT")[0]] * 4
        defends = [self.profile("DEFEND_SILENT")[0]] * 4

        # Chosen discard triggers Sly strictly more than random discard, which beats no discard.
        rand_prep = replace(
            prepared,
            effects=tuple(
                {**eff, "choice": "random"} if eff.get("kind") == "discard" else eff
                for eff in prepared.effects
            ),
        )
        no_disc_prep = replace(
            prepared,
            effects=tuple(eff for eff in prepared.effects if eff.get("kind") != "discard"),
        )
        eng_none, caps_none, _ = self.run_engine(strikes + defends + [ricochet, no_disc_prep])
        eng_rand, caps_rand, _ = self.run_engine(strikes + defends + [ricochet, rand_prep])
        eng_chosen, caps_chosen, _ = self.run_engine(strikes + defends + [ricochet, prepared])
        self.assertLess(caps_none["frontload"], caps_rand["frontload"])
        self.assertLess(caps_rand["frontload"], caps_chosen["frontload"])
        for eng in (eng_none, eng_rand, eng_chosen):
            self.assertLessEqual(eng.last_plays[id(ricochet)], eng.rates[id(ricochet)] + 1e-9)

        # Duplicate Sly copies: shared vs separate profiles match identically and respect draw cap.
        eng_shared, caps_shared, _ = self.run_engine([ff, ff, surv])
        ff_a, ff_b = self.profile("FLICK_FLACK")[0], self.profile("FLICK_FLACK")[0]
        _, caps_sep, _ = self.run_engine([ff_a, ff_b, surv])
        for axis in caps_shared:
            self.assertAlmostEqual(caps_shared[axis], caps_sep[axis], places=6, msg=axis)
        self.assertAlmostEqual(caps_shared["frontload"], 14.0, places=6)
        self.assertLessEqual(eng_shared.last_plays[id(ff)], eng_shared.rates[id(ff)] + 1e-9)

        # Replay modifiers (Echo Form / Burst) still stack cleanly on top of Sly base plays.
        _, base_ff, _ = self.run_engine([ff, surv])
        _, echo_ff, _ = self.run_engine([ff, surv, echo])
        self.assertGreater(echo_ff["frontload"], base_ff["frontload"])
        _, base_unt, _ = self.run_engine([untouch, surv])
        _, burst_unt, _ = self.run_engine([untouch, surv, burst])
        self.assertGreater(burst_unt["defense"], base_unt["defense"])

    def test_velvet_choker_counts_duplicate_copies_equally_whether_shared_or_separate(self):
        choker = self.relic("VELVET_CHOKER")[0]
        fos = self.profile("FLASH_OF_STEEL")[0]
        _, shared_caps, _ = self.run_engine([fos] * 8, [choker])
        _, separate_caps, _ = self.run_engine([self.profile("FLASH_OF_STEEL")[0] for _ in range(8)], [choker])
        self.assertAlmostEqual(shared_caps["frontload"], 30.0, places=6)
        self.assertAlmostEqual(separate_caps["frontload"], 30.0, places=6)

        # Played-count event conditions (cards_played_this_turn_at_most / hand_empty) also match.
        from advisor.deck_mechanics import RelicProfile

        cond_relic = RelicProfile(
            relic_id="SYNTH_PLAY_COND",
            category="trigger",
            mechanics=({
                "when": "turn_end",
                "condition": {"cards_played_this_turn_at_most": 3},
                "effect": {"kind": "block", "amount": 10},
            },),
        )
        _, cond_shared, _ = self.run_engine([fos] * 6, [cond_relic])
        _, cond_sep, _ = self.run_engine([self.profile("FLASH_OF_STEEL")[0] for _ in range(6)], [cond_relic])
        self.assertAlmostEqual(cond_shared["defense"], cond_sep["defense"], places=6)

    def test_orb_evoke_conservation_separates_consumption_from_trigger_multiplier(self):
        core = self.relic("CRACKED_CORE")[0]
        dualcast = self.profile("DUALCAST")[0]
        multicast = self.profile("MULTI_CAST", 0)[0]
        multicast_plus = self.profile("MULTI_CAST", 1)[0]
        coolheaded = self.profile("COOLHEADED")[0]
        zap = self.profile("ZAP")[0]

        # 3 orb slots + Cracked Core only: 1/2/3 Dualcasts all evoke <= 2 total times in 6 turns.
        frontloads = []
        for copies in (1, 2, 3):
            eng, caps, _ = self.run_engine([dualcast] * copies, [core], turns=6.0, slots=3.0)
            total_evokes = sum(eng.orb_evokes.values()) * 6.0
            self.assertLessEqual(total_evokes, 2.0 + 1e-9)
            self.assertAlmostEqual(total_evokes, 2.0, places=6)
            # Consumed orb stops ticking passive damage: exact 2 * 8 / 6 = 8/3 dmg/turn.
            self.assertAlmostEqual(caps["frontload"], 16.0 / 6.0, places=6)
            frontloads.append(caps["frontload"])
        self.assertAlmostEqual(frontloads[0], frontloads[1], places=6)
        self.assertAlmostEqual(frontloads[1], frontloads[2], places=6)

        # Multi-Cast consumes 1 orb and triggers X (or X+1 upgraded) times on that orb.
        eng_mc, caps_mc, _ = self.run_engine([multicast], [core], turns=6.0, slots=3.0)
        self.assertAlmostEqual(sum(eng_mc.orb_evokes.values()) * 6.0, 3.0, places=6)
        self.assertAlmostEqual(caps_mc["frontload"], 24.0 / 6.0, places=6)
        eng_mcp, caps_mcp, _ = self.run_engine([multicast_plus], [core], turns=6.0, slots=3.0)
        self.assertAlmostEqual(sum(eng_mcp.orb_evokes.values()) * 6.0, 4.0, places=6)
        self.assertAlmostEqual(caps_mcp["frontload"], 32.0 / 6.0, places=6)

        # Frost + Dualcast: 2nd Dualcast cannot invent extra Frost orbs beyond Coolheaded's supply.
        eng_f1, caps_f1, _ = self.run_engine([coolheaded, dualcast], (), turns=6.0, slots=3.0)
        eng_f2, caps_f2, _ = self.run_engine([coolheaded, dualcast, dualcast], (), turns=6.0, slots=3.0)
        self.assertAlmostEqual(sum(eng_f1.orb_evokes.values()) * 6.0, 12.0, places=6)
        self.assertAlmostEqual(sum(eng_f2.orb_evokes.values()) * 6.0, 12.0, places=6)
        self.assertAlmostEqual(caps_f1["defense"], caps_f2["defense"], places=6)

        # Overflow evokes still work accurately when channeling fills all 3 slots without Dualcast.
        eng_ov, caps_ov, _ = self.run_engine([zap] * 3, (), turns=6.0, slots=3.0)
        self.assertAlmostEqual(sum(eng_ov.orb_evokes.values()) * 6.0, 15.0, places=6)
        self.assertGreater(caps_ov["frontload"], 25.0)

    def test_star_reachability_blocks_unplayable_star_cards_before_energy_allocation(self):
        dr = self.relic("DIVINE_RIGHT")[0]
        seven = self.profile("SEVEN_STARS")[0]
        defend = self.profile("DEFEND_REGENT")[0]
        dying = self.profile("DYING_STAR")[0]
        falling = self.profile("FALLING_STAR")[0]
        gamble = self.profile("ROYAL_GAMBLE")[0]

        # Seven Stars (7 stars) + Divine Right (3 stars only): unreachable -> 0 damage, 0 plays.
        eng_ss, caps_ss, _ = self.run_engine([seven], [dr], turns=6.0)
        self.assertEqual(caps_ss["frontload"], 0.0)
        self.assertEqual(eng_ss.last_plays[id(seven)], 0.0)

        # 3x Defend + unreachable Seven Stars: keeps full 15.0 defense (no energy stolen).
        _, caps_def, _ = self.run_engine([defend] * 3, [dr], turns=6.0)
        _, caps_def_ss, _ = self.run_engine([defend] * 3 + [seven], [dr], turns=6.0)
        _, caps_def_ss_norelic, _ = self.run_engine([defend] * 3 + [seven], (), turns=6.0)
        self.assertAlmostEqual(caps_def["defense"], 15.0, places=6)
        self.assertAlmostEqual(caps_def_ss["defense"], 15.0, places=6)
        self.assertAlmostEqual(caps_def_ss_norelic["defense"], 15.0, places=6)
        self.assertEqual(caps_def_ss["frontload"], 0.0)

        # Unreachable Seven Stars also steals zero stars from reachable Falling Star.
        _, caps_fs, _ = self.run_engine([falling, defend], [dr], turns=6.0)
        _, caps_fs_ss, _ = self.run_engine([falling, seven], [dr], turns=6.0)
        self.assertAlmostEqual(caps_fs["frontload"], caps_fs_ss["frontload"], places=6)

        # Reachable star-constrained Dying Star (1E, 3S) only reserves 1/6 energy/turn, not 1.0.
        eng_dy, caps_dy, _ = self.run_engine([defend] * 3 + [dying], [dr], turns=6.0)
        self.assertAlmostEqual(eng_dy.last_plays[id(dying)] * 6.0, 1.0, places=6)
        self.assertGreater(caps_dy["defense"], 14.0)

        # Royal Gamble (5S -> +9S) cannot self-bootstrap from Divine Right (3S).
        eng_rg, _, _ = self.run_engine([gamble], [dr], turns=6.0)
        self.assertEqual(eng_rg.last_plays[id(gamble)], 0.0)

    def test_star_x_card_profile_marks_star_usage_and_keeps_honest_gaps(self):
        stardust, gaps = self.profile("STARDUST", 0)
        self.assertIsNotNone(stardust)
        self.assertIsNone(stardust.star_cost)
        self.assertTrue(stardust.star_x)
        self.assertTrue(stardust.uses_stars)
        self.assertIn("card_effect_unsupported:STARDUST:star_cost:X", gaps)

        # Crescent Spear counts Star-X cards as star-cost cards (matching IL HasStarCostX).
        spear = self.profile("CRESCENT_SPEAR")[0]
        dr = self.relic("DIVINE_RIGHT")[0]
        defend = self.profile("DEFEND_REGENT")[0]
        _, with_stardust, _ = self.run_engine([spear, stardust], [dr])
        _, with_defend, _ = self.run_engine([spear, defend], [dr])
        self.assertGreater(with_stardust["frontload"], with_defend["frontload"])


class Wave1BCandidateModifierAndSharedGapTests(unittest.TestCase):
    """Unified candidate enchantment/affliction resolution and shared_gaps partitioning (TASK-032 Wave 1B)."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository
        cls.policy = DeckFitnessPolicy(cls.repository)

    @classmethod
    def tearDownClass(cls):
        DeckFitnessPolicyTests.tearDownClass()

    def _defect_world(self, *, relics=None, capture_warnings=None):
        import copy
        from advisor.golden_set import load_golden_set, world_request

        view = copy.deepcopy(load_golden_set()[0]["scoring_view"])
        rs = list(relics) if relics is not None else ["CRACKED_CORE"]
        view["state"].update(
            character="DEFECT",
            act=1,
            floor=10,
            hp=60,
            max_hp=80,
            deck=[
                {"card": "STRIKE_DEFECT", "count": 4, "upgrades": 0, "enchantment": None, "enchantment_amount": None, "affliction": None, "affliction_amount": None},
                {"card": "DEFEND_DEFECT", "count": 4, "upgrades": 0, "enchantment": None, "enchantment_amount": None, "affliction": None, "affliction_amount": None},
                {"card": "ZAP", "count": 1, "upgrades": 0, "enchantment": None, "enchantment_amount": None, "affliction": None, "affliction_amount": None},
                {"card": "DUALCAST", "count": 1, "upgrades": 0, "enchantment": None, "enchantment_amount": None, "affliction": None, "affliction_amount": None},
                {"card": "COOLHEADED", "count": 2, "upgrades": 0, "enchantment": None, "enchantment_amount": None, "affliction": None, "affliction_amount": None},
                {"card": "LEAP", "count": 1, "upgrades": 0, "enchantment": None, "enchantment_amount": None, "affliction": None, "affliction_amount": None},
            ],
            relics=rs,
            relic_states=[{"relic": r, "display_amount": None, "stack_count": 1, "status": "NORMAL"} for r in rs],
            potions=[],
            capture_warnings=list(capture_warnings or ()),
        )
        return world_request(view).world

    @staticmethod
    def _row(result, cid):
        return next(c for c in result.candidates if c.candidate_id == cid)

    def test_candidate_sharp_enchantment_lifts_go_for_the_eyes_above_plain_and_boost_away(self):
        world = self._defect_world()
        result = self.policy.recommend(DecisionRequest.create(
            decision_id="wave1b:sharp",
            decision_type="card_reward",
            world=world,
            candidates=[
                DecisionCandidate.create("plain", {"candidate_kind": "card_reward", "card": "GO_FOR_THE_EYES", "upgrades": 0}, label="GO_FOR_THE_EYES"),
                DecisionCandidate.create("sharp", {"candidate_kind": "card_reward", "card": "GO_FOR_THE_EYES", "upgrades": 0, "enchantment": "SHARP", "enchantment_amount": 8}, label="GO_FOR_THE_EYES"),
                DecisionCandidate.create("boost", {"candidate_kind": "card_reward", "card": "BOOST_AWAY", "upgrades": 0}, label="BOOST_AWAY"),
                DecisionCandidate.create("skip", {"candidate_kind": "skip"}, label="skip"),
            ],
        ))
        plain = self._row(result, "plain")
        sharp = self._row(result, "sharp")
        boost = self._row(result, "boost")
        self.assertGreater(sharp.score, plain.score + 1.5)
        self.assertGreater(sharp.score, boost.score)
        self.assertEqual(result.recommended_candidate_id, "sharp")

    def test_candidate_swift_enchantment_differs_from_plain_and_enters_partly_scored(self):
        world = self._defect_world()
        result = self.policy.recommend(DecisionRequest.create(
            decision_id="wave1b:swift",
            decision_type="card_reward",
            world=world,
            candidates=[
                DecisionCandidate.create("plain", {"candidate_kind": "card_reward", "card": "BALL_LIGHTNING", "upgrades": 0}, label="BALL_LIGHTNING"),
                DecisionCandidate.create("swift", {"candidate_kind": "card_reward", "card": "BALL_LIGHTNING", "upgrades": 0, "enchantment": "SWIFT", "enchantment_amount": 1}, label="BALL_LIGHTNING"),
                DecisionCandidate.create("skip", {"candidate_kind": "skip"}, label="skip"),
            ],
        ))
        plain = self._row(result, "plain")
        swift = self._row(result, "swift")
        self.assertEqual(plain.data_gaps, ())
        self.assertEqual(plain.dimensions["data_completeness"], 1.0)
        self.assertIn("enchantment_unsupported:BALL_LIGHTNING:card_played", swift.data_gaps)
        self.assertEqual(swift.dimensions["data_completeness"], 0.0)
        self.assertTrue(any(f["code"] == "unmodeled_mechanic" for f in swift.factors))
        self.assertEqual(result.confidence, "low")

    def test_candidate_unknown_enchantment_affliction_and_molten_egg_order(self):
        base_world = self._defect_world()
        egg_world = self._defect_world(relics=["CRACKED_CORE", "MOLTEN_EGG"])
        c_plain = DecisionCandidate.create("plain", {"candidate_kind": "card_reward", "card": "GO_FOR_THE_EYES", "upgrades": 0}, label="GO_FOR_THE_EYES")
        c_sharp = DecisionCandidate.create("sharp", {"candidate_kind": "card_reward", "card": "GO_FOR_THE_EYES", "upgrades": 0, "enchantment": "SHARP", "enchantment_amount": 8}, label="GO_FOR_THE_EYES")
        c_unknown = DecisionCandidate.create("unknown_ench", {"candidate_kind": "card_reward", "card": "BALL_LIGHTNING", "upgrades": 0, "enchantment": "UNKNOWN_ENCH", "enchantment_amount": 1}, label="BALL_LIGHTNING")
        c_afflicted = DecisionCandidate.create("afflicted", {"candidate_kind": "card_reward", "card": "BALL_LIGHTNING", "upgrades": 0, "affliction": "ENTANGLED"}, label="BALL_LIGHTNING")
        c_skip = DecisionCandidate.create("skip", {"candidate_kind": "skip"}, label="skip")

        no_egg = self.policy.recommend(DecisionRequest.create(
            decision_id="wave1b:egg", decision_type="card_reward", world=base_world,
            candidates=[c_plain, c_sharp, c_unknown, c_afflicted, c_skip],
        ))
        with_egg = self.policy.recommend(DecisionRequest.create(
            decision_id="wave1b:egg", decision_type="card_reward", world=egg_world,
            candidates=[c_plain, c_sharp, c_skip],
        ))
        self.assertIn("enchantment_fact_missing:BALL_LIGHTNING", self._row(no_egg, "unknown_ench").data_gaps)
        self.assertIn("card_instance_modifier_unmodeled:BALL_LIGHTNING", self._row(no_egg, "afflicted").data_gaps)
        self.assertEqual(self._row(no_egg, "unknown_ench").dimensions["data_completeness"], 0.0)
        self.assertEqual(self._row(no_egg, "afflicted").dimensions["data_completeness"], 0.0)

        egg_plain = self._row(with_egg, "plain").score
        egg_sharp = self._row(with_egg, "sharp").score
        base_sharp = self._row(no_egg, "sharp").score
        # MOLTEN_EGG upgrades GO_FOR_THE_EYES AND keeps SHARP +8 on top of the upgrade.
        self.assertGreater(egg_sharp, egg_plain)
        self.assertGreater(egg_sharp, base_sharp)

    def test_shared_gaps_partitioned_from_unrelated_third_candidate_local_gaps(self):
        world = self._defect_world(capture_warnings=["relic_counter_missing"])
        result = self.policy.recommend(DecisionRequest.create(
            decision_id="wave1b:shared-gaps",
            decision_type="card_reward",
            world=world,
            candidates=[
                DecisionCandidate.create("clean", {"candidate_kind": "card_reward", "card": "BALL_LIGHTNING", "upgrades": 0}, label="BALL_LIGHTNING"),
                DecisionCandidate.create("local_gap", {"candidate_kind": "card_reward", "card": "LEAP", "upgrades": 0, "affliction": "ENTANGLED"}, label="LEAP"),
                DecisionCandidate.create("skip", {"candidate_kind": "skip"}, label="skip"),
            ],
        ))
        shared = result.payload["shared_gaps"]
        self.assertEqual(len(shared), len(set(shared)))
        self.assertIn("capture_warning:relic_counter_missing", shared)
        self.assertNotIn("card_instance_modifier_unmodeled:LEAP", shared)
        self.assertIn("card_instance_modifier_unmodeled:LEAP", result.data_gaps)
        self.assertIn("card_instance_modifier_unmodeled:LEAP", self._row(result, "local_gap").data_gaps)
        self.assertEqual(self._row(result, "clean").data_gaps, ())


class Wave1BEngineHardeningTests(unittest.TestCase):
    """0.7.0 Wave 1B engine integrity: scaling, energy smoothing, curses, primitives."""

    @classmethod
    def setUpClass(cls):
        DeckFitnessPolicyTests.setUpClass()
        cls.repository = DeckFitnessPolicyTests.repository
        cls.policy = DeckFitnessPolicy(cls.repository)

    def _fight(self, card_ids, relic_ids=(), *, turns=8.0, slots=3.0, incoming_attack=12.0):
        from advisor.deck_fitness import PARAMETERS_KEY
        from advisor.deck_mechanics import ORB_TYPES, Situation, card_profile, deck_capabilities, relic_profile

        cards = [card_profile(self.repository, cid, 0)[0] for cid in card_ids]
        relics = [relic_profile(self.repository, rid)[0] for rid in relic_ids]
        params = self.repository.mechanic_constant(PARAMETERS_KEY)
        orbs = {orb: self.repository.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()}
        sit = Situation(turns, 0.0, incoming_attack, {"MONSTER": 1.0}, 1.0, 0, orb_slots=slots, orbs=orbs)
        caps, gaps = deck_capabilities(cards, relics, sit, params)
        return caps, gaps

    def test_multi_archetype_scaling_attribution_is_positive(self):
        # Strength, Poison, Orb Focus, and Doom all credit positive scaling.
        ic_caps, _ = self._fight(["STRIKE_IRONCLAD"] * 4 + ["DEFEND_IRONCLAD"] * 4 + ["DEMON_FORM"])
        self.assertGreater(ic_caps["scaling"], 0.0)

        si_caps, _ = self._fight(["STRIKE_SILENT"] * 4 + ["DEFEND_SILENT"] * 4 + ["NOXIOUS_FUMES"])
        self.assertGreater(si_caps["scaling"], 0.0)

        df_base, _ = self._fight(["STRIKE_DEFECT"] * 4 + ["DEFEND_DEFECT"] * 4, ["CRACKED_CORE"])
        df_def, _ = self._fight(["STRIKE_DEFECT"] * 4 + ["DEFEND_DEFECT"] * 4 + ["DEFRAGMENT"], ["CRACKED_CORE"])
        self.assertGreater(df_def["scaling"], df_base["scaling"])

        nb_caps, _ = self._fight(["STRIKE_NECROBINDER"] * 4 + ["DEFEND_NECROBINDER"] * 4 + ["SCOURGE"])
        self.assertGreater(nb_caps["scaling"], 0.0)

    def test_double_energy_provides_positive_net_energy(self):
        base_cards = ["STRIKE_DEFECT"] * 4 + ["DEFEND_DEFECT"] * 4 + ["BALL_LIGHTNING", "COOLHEADED"]
        base_caps, _ = self._fight(base_cards)
        with_de_caps, gaps = self._fight(base_cards + ["DOUBLE_ENERGY"])
        self.assertEqual(gaps, ())
        self.assertGreater(with_de_caps["energy"], base_caps["energy"])

    def test_held_curses_doubt_and_shame_penalize_beyond_blank_curse(self):
        base = ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4
        clumsy_caps, _ = self._fight(base + ["CLUMSY"])
        doubt_caps, _ = self._fight(base + ["DOUBT"])
        shame_caps, _ = self._fight(base + ["SHAME"])
        # DOUBT applies held Weak (reduces attack output); SHAME applies held Frail (reduces block).
        self.assertLess(doubt_caps["frontload"], clumsy_caps["frontload"])
        self.assertLess(shame_caps["defense"], clumsy_caps["defense"])

    def test_enchantment_amount_zero_is_preserved(self):
        from advisor.deck_mechanics import card_profile, enchant

        strike, _ = card_profile(self.repository, "STRIKE_IRONCLAD", 0)
        sharp_fact = self.repository.find_assembly_fact("enchantments", "SHARP")
        zero_ench, gaps0 = enchant(strike, sharp_fact, 0.0)
        one_ench, gaps1 = enchant(strike, sharp_fact, 1.0)
        self.assertEqual(gaps0, ())
        self.assertEqual(gaps1, ())
        self.assertEqual(zero_ench.effects[0]["amount"], strike.effects[0]["amount"])
        self.assertGreater(one_ench.effects[0]["amount"], zero_ench.effects[0]["amount"])

    def test_generic_primitives_orbit_infernal_blade_master_planner(self):
        from advisor.deck_mechanics import card_profile

        orbit, orbit_gaps = card_profile(self.repository, "ORBIT", 0)
        self.assertIsNotNone(orbit)
        self.assertEqual(orbit_gaps, ())

        blade, blade_gaps = card_profile(self.repository, "INFERNAL_BLADE", 0)
        self.assertIsNotNone(blade)
        self.assertEqual(blade_gaps, ())
        self.assertTrue(blade.generates)

        planner, planner_gaps = card_profile(self.repository, "MASTER_PLANNER", 0)
        self.assertIsNotNone(planner)
        self.assertFalse(any("add_keyword" in g for g in planner_gaps), planner_gaps)
