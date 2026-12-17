import copy
import tempfile
import unittest
from pathlib import Path

from advisor.run_history import load_run
from review import html_report, tools
from review.engine import Engine, restore_icons
from review.run_review import (
    STRICT_GAP,
    ReviewError,
    RunReview,
    _evidence,
    _grade,
    _tier,
    is_grade_a_allowed_shared_gap,
    review_file,
)


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "coach" / "eval" / "runs" / "test" / "1791474137.run"
DEV_RUN = ROOT / "coach" / "eval" / "runs" / "dev" / "1773034032.run"
DEV_GRADE_C_SHOP_RUN = ROOT / "coach" / "eval" / "runs" / "dev" / "1774030566.run"
UNSCORED_SHOP_RUN = ROOT / "coach" / "eval" / "runs" / "test" / "1791820890.run"


def option(option_id, deck_score, fully_scored=True):
    return {"id": option_id, "deck_score": deck_score, "fully_scored": fully_scored}


class TierTests(unittest.TestCase):
    def test_agreement_is_tier_zero(self):
        self.assertEqual(_tier([option("a", 5)], "a", "a", "medium", 1.0), (0, 0.0, []))

    def test_strict_disagreement_is_tier_one(self):
        tier, gap, reasons = _tier([option("a", 10), option("b", 10 - STRICT_GAP)], "a", "b", "medium", 3.0)
        self.assertEqual((tier, gap, reasons), (1, STRICT_GAP, []))

    def test_a_gap_above_the_act_margin_is_enough(self):
        self.assertEqual(_tier([option("a", 10), option("b", 8.5)], "a", "b", "medium", 1.0)[0], 1)
        self.assertEqual(_tier([option("a", 10), option("b", 8.5)], "a", "b", "medium", 2.0)[2], ["small_gap"])

    def test_partial_scores_and_low_confidence_stay_out_of_tier_one(self):
        tier, _, reasons = _tier([option("a", 20), option("b", 5, fully_scored=False)], "a", "b", "low", 1.0)
        self.assertEqual((tier, reasons), (2, ["partly_scored", "low_confidence"]))

    def test_no_engine_pick_is_not_judged(self):
        self.assertEqual(_tier([option("a", 5)], None, "a", "low", 1.0)[0], None)


class EvidenceGradeTests(unittest.TestCase):
    def _record(self, **overrides):
        base = {
            "id": "F06-card",
            "kind": "card_reward",
            "floor": 6,
            "act": 1,
            "engine_top": "a",
            "chosen": "b",
            "confidence": "medium",
            "policy_status": "recommend",
            "tier": 1,
            "gap": 3.5,
            "not_strict_because": [],
            "options": [
                {"id": "a", "deck_score": 40.0, "fully_scored": True, "gaps": []},
                {"id": "b", "deck_score": 36.5, "fully_scored": True, "gaps": []},
            ],
        }
        base.update(overrides)
        return base

    def test_clean_card_reward_is_grade_a_and_keeps_tier_one(self):
        rec = self._record()
        _grade(rec)
        self.assertEqual(rec["evidence_grade"], "A")
        self.assertIn("可准确还原", rec["evidence_reason"])
        self.assertEqual(rec["tier"], 1)
        self.assertEqual(rec["not_strict_because"], [])

    def test_shop_is_forced_grade_b_and_downgraded_from_tier_one_to_tier_two(self):
        rec = self._record(
            id="F05-shop",
            kind="shop",
            engine_top="card:0:OFFERING",
            chosen="leave",
            options=[
                {"id": "card:0:OFFERING", "deck_score": 50.0, "fully_scored": True, "gaps": []},
                {"id": "leave", "deck_score": 42.0, "fully_scored": True, "gaps": []},
            ],
        )
        _grade(rec)
        self.assertEqual(rec["evidence_grade"], "B")
        self.assertIn("基础稀有度估算", rec["evidence_reason"])
        self.assertEqual(rec["tier"], 2)
        self.assertIn("shop_price_estimated", rec["not_strict_because"])

    def test_mechanism_gap_static_fallback_and_low_confidence_downgrade_to_grade_b(self):
        gap_rec = self._record(
            tier=2,
            not_strict_because=["partly_scored"],
            options=[
                {"id": "a", "deck_score": 40.0, "fully_scored": False, "gaps": ["card_effect_unsupported:X:mechanics"]},
                {"id": "b", "deck_score": 36.5, "fully_scored": True, "gaps": []},
            ],
        )
        _grade(gap_rec)
        self.assertEqual(gap_rec["evidence_grade"], "B")
        self.assertIn("未建模机制缺口", gap_rec["evidence_reason"])
        self.assertEqual(gap_rec["tier"], 2)

        fallback_rec = self._record(
            tier=1,
            options=[
                {"id": "a", "deck_score": 40.0, "fully_scored": False, "gaps": ["deck_edit:removal_static_fallback"]},
                {"id": "b", "deck_score": 36.5, "fully_scored": True, "gaps": []},
            ],
        )
        _grade(fallback_rec)
        self.assertEqual(fallback_rec["evidence_grade"], "B")
        self.assertIn("静态回退", fallback_rec["evidence_reason"])
        self.assertEqual(fallback_rec["tier"], 2)

        low_conf_rec = self._record(confidence="low", tier=2, not_strict_because=["low_confidence"])
        _grade(low_conf_rec)
        self.assertEqual(low_conf_rec["evidence_grade"], "B")
        self.assertIn("置信度低", low_conf_rec["evidence_reason"])
        self.assertEqual(low_conf_rec["tier"], 2)

    def test_unscored_missing_engine_top_or_choice_not_scored_is_grade_c(self):
        for case in (
            self._record(engine_top=None, tier=None, gap=None, not_strict_because=["engine_no_pick"]),
            self._record(chosen=None, tier=None, gap=None, not_strict_because=["choice_unknown"]),
            self._record(tier=2, gap=3.1, buy_or_leave_agree=False, not_strict_because=["choice_not_scored"]),
            self._record(policy_status="uncertain", tier=1, gap=4.0),
        ):
            _grade(case)
            self.assertEqual(case["evidence_grade"], "C")
            self.assertIn("不作失误评价", case["evidence_reason"])
            self.assertIsNone(case["tier"])
            self.assertIsNone(case["gap"])
            if "buy_or_leave_agree" in case:
                self.assertIsNone(case["buy_or_leave_agree"])
            self.assertEqual(_evidence(case)[0], "C")

    def test_shared_gap_whitelist_and_substantive_shared_gaps_partition_grade_a_and_b(self):
        whitelisted = [
            "encounter_pool_partial:MONSTER:monster_power_unmodeled",
            "next_act_needs_from_pools",
            "next_act_fight_mix_from_finished_map",
            "fact_unknowable:powers:DOOM",
        ]
        for gap in whitelisted:
            self.assertTrue(is_grade_a_allowed_shared_gap(gap), gap)
        clean = self._record(
            shared_gaps=whitelisted,
            options=[
                {"id": "a", "deck_score": 40.0, "fully_scored": True, "gaps": []},
                {"id": "b", "deck_score": 36.5, "fully_scored": True, "gaps": []},
                {"id": "c", "deck_score": 35.0, "fully_scored": False, "gaps": ["card_effect_unsupported:UNPICKED:x"]},
            ],
        )
        _grade(clean)
        self.assertEqual(clean["evidence_grade"], "A")
        self.assertEqual(clean["tier"], 1)

        substantive_cases = (
            "card_effect_unsupported:X:mechanics",
            "power_mechanic_unsupported:Y:hook",
            "relic_mechanic_unsupported:PEN_NIB:key:counter",
            "enchantment_unsupported:Z:card_played",
            "fact_unknowable:powers:THORNS",
            "card_instance_modifier_unmodeled:Z",
            "generated:ANGER:card_effect_unsupported:ANGER:add_card:generated_chain_truncated",
            "encounter_pool_missing:ACT2",
            "encounter_facts_missing:FOO",
            "boss_hp_missing:BAR",
            "hp_unknown",
            "deck_edit:upgrade_static_fallback",
            "capture_warning:missing_relic_counter",
            "unrecognized_custom_gap",
        )
        for gap in substantive_cases:
            with self.subTest(gap=gap):
                self.assertFalse(is_grade_a_allowed_shared_gap(gap))
                rec = self._record(shared_gaps=[*whitelisted, gap], tier=1)
                _grade(rec)
                self.assertEqual(rec["evidence_grade"], "B")
                self.assertEqual(rec["tier"], 2)
                self.assertNotEqual(rec["tier"], 1)


class RunReviewTests(unittest.TestCase):
    """One real v0.111.0 run (the developer's own, committed as an evaluation run)."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.engine = Engine(Path(cls.temp.name) / "release.db")
        cls.review = review_file(cls.engine, RUN)

    @classmethod
    def tearDownClass(cls):
        del cls.review, cls.engine
        cls.temp.cleanup()

    def test_summary(self):
        summary = self.review.summary()
        self.assertEqual(summary["character"], "NECROBINDER")
        self.assertEqual(summary["build_id"], "v0.111.0")
        self.assertEqual(dict(summary["decisions_scored"]), {"card_reward": 8, "rest": 3, "shop": 1})
        # Act 2 of a lost run: the walked map never reached its boss, so there is nothing to score against.
        self.assertEqual(dict(summary["decisions_skipped"]), {"no_boss": 5})
        self.assertEqual(summary["tier1"], ["F15-card", "F09-card", "F02-card"])

    def test_tier_one_flags_meet_every_condition(self):
        for decision_id in self.review.summary()["tier1"]:
            record = self.review.decision(decision_id).record
            by_id = {o["id"]: o for o in record["options"]}
            top, chosen = by_id[record["engine_top"]], by_id[record["chosen"]]
            self.assertNotEqual(top["id"], chosen["id"])
            self.assertTrue(top["fully_scored"] and chosen["fully_scored"])
            self.assertNotEqual(record["confidence"], "low")
            self.assertEqual(record["evidence_grade"], "A")
            self.assertAlmostEqual(record["gap"], top["deck_score"] - chosen["deck_score"], places=2)
            self.assertTrue(record["gap"] >= STRICT_GAP or record["gap"] > record["pick_margin"])

    def test_evidence_grades_and_counts_on_real_runs(self):
        summary = self.review.summary()
        ec = summary["evidence_counts"]
        self.assertEqual(set(ec), {"A", "B", "C"})
        self.assertEqual(
            ec["A"] + ec["B"] + ec["C"],
            len(self.review.decisions) + len(self.review.skipped),
        )
        for skipped in self.review.skipped:
            self.assertEqual(skipped["evidence_grade"], "C")
            self.assertTrue(skipped["evidence_reason"])
        for decision in self.review.decisions.values():
            rec = decision.record
            self.assertIn(rec["evidence_grade"], ("A", "B", "C"))
            self.assertTrue(rec["evidence_reason"])
            if rec["kind"] == "shop":
                self.assertIn(rec["evidence_grade"], ("B", "C"))
                self.assertNotIn(rec["id"], summary["tier1"])
            if rec["tier"] == 1:
                self.assertEqual(rec["evidence_grade"], "A")

        # 1791820890 F03-shop: unjudged purchase -> Grade C.
        other = review_file(self.engine, UNSCORED_SHOP_RUN)
        f03 = other.decision("F03-shop").record
        self.assertEqual(f03["evidence_grade"], "C")
        self.assertIn("不作失误评价", f03["evidence_reason"])

    def test_gaps_leave_out_the_pick_margin(self):
        record = self.review.decision("F15-card").record
        skip = next(o for o in record["options"] if o["id"] == "skip")
        self.assertEqual(round(skip["score"] - skip["deck_score"], 2), record["pick_margin"])
        self.assertEqual(record["chosen"], "skip")

    def test_compare_lists_the_largest_difference_first_without_policy_leanings(self):
        result = tools.compare_options(self.review, "F15-card", "0:DELAY", "skip")
        self.assertEqual(result["factors"][0]["factor"], "deck_fitness:defense")
        self.assertNotIn("deck_fitness:pick_margin", [f["factor"] for f in result["factors"]])
        self.assertEqual(result["deck_score_difference"], self.review.decision("F15-card").record["gap"])

    def test_deck_at_a_decision(self):
        deck = tools.deck_at(self.review, "F15-card")
        self.assertEqual(deck["floor"], 15)
        self.assertEqual(deck["deck_size"], sum(c["count"] for c in deck["deck"]))
        self.assertTrue(all(c["name"] for c in deck["deck"]))

    def test_what_if_rescores_with_real_alternatives_only(self):
        result = tools.what_if(self.review, "F15-card", [{"operation": "remove", "card": "STRIKE_NECROBINDER"}])
        self.assertEqual(result["engine_top_before"], "0:DELAY")
        self.assertIn("pick_changed", result)
        with self.assertRaisesRegex(ReviewError, "not offered before floor 15"):
            tools.what_if(self.review, "F15-card", [{"operation": "add", "card": "NO_ESCAPE"}])
        with self.assertRaisesRegex(ReviewError, "has no upgrade"):
            tools.what_if(self.review, "F15-card", [{"operation": "upgrade", "card": "GUILTY"}])
        with self.assertRaisesRegex(ReviewError, "no SHROUD in the deck"):
            tools.what_if(self.review, "F15-card", [{"operation": "remove", "card": "SHROUD"}])
        with self.assertRaisesRegex(ReviewError, "card rewards only"):
            tools.what_if(self.review, "F07-rest", [{"operation": "remove", "card": "STRIKE_NECROBINDER"}])
        with self.assertRaisesRegex(ReviewError, "1 to 3"):
            tools.what_if(self.review, "F15-card", [])

    def test_what_if_leaves_the_decision_unchanged(self):
        before = copy.deepcopy(self.review.decision("F15-card").view["state"]["deck"])
        tools.what_if(self.review, "F15-card", [{"operation": "add", "card": "SHROUD"}])
        self.assertEqual(self.review.decision("F15-card").view["state"]["deck"], before)

    def test_unknown_decision_names_the_scored_ones(self):
        with self.assertRaisesRegex(ReviewError, "F15-card"):
            self.review.decision("F99-card")

    def test_only_finished_single_player_runs(self):
        run = load_run(RUN)
        abandoned = dict(run, was_abandoned=True)
        with self.assertRaisesRegex(ReviewError, "abandoned"):
            RunReview(self.engine, abandoned, "x")
        multiplayer = dict(run, players=run["players"] * 2)
        with self.assertRaisesRegex(ReviewError, "single-player"):
            RunReview(self.engine, multiplayer, "x")

    def test_shop_chosen_preserves_actual_purchase_when_buy_or_leave_agrees(self):
        # In-memory clone of 1791474137 F03-shop with an offer the engine recommends
        # buying (GRAVE_WARDEN replaces SOW, whose v0.115.0 cost change moved the
        # unmodified fixture's top pick to leave), while the player only bought an
        # unscored item: buy-or-leave agrees, chosen stays faithful to the purchase.
        buy_run = copy.deepcopy(load_run(RUN))
        buy_run["map_point_history"][0][2]["player_stats"][0]["card_choices"][1]["card"]["id"] = "CARD.GRAVE_WARDEN"
        buy_review = RunReview(self.engine, buy_run, "1791474137-buy")
        unscored_shop = buy_review.decision("F03-shop").record
        self.assertEqual(unscored_shop["engine_top"], "card:1:GRAVE_WARDEN")
        self.assertEqual(unscored_shop["bought"], [])
        self.assertGreater(unscored_shop["bought_unscored"], 0)
        self.assertEqual(unscored_shop["chosen"], "bought_unscored")
        self.assertNotEqual(unscored_shop["chosen"], unscored_shop["engine_top"])
        self.assertIs(unscored_shop["buy_or_leave_agree"], True)
        self.assertEqual(unscored_shop["tier"], 0)
        self.assertIsNone(unscored_shop["gap"])

        # Unmodified 1791474137 & 1791820890 F03-shop: engine recommends leave,
        # player bought an unscored item -> unjudged, faithful chosen.
        for review_obj in (self.review, review_file(self.engine, UNSCORED_SHOP_RUN)):
            f03 = review_obj.decision("F03-shop").record
            self.assertEqual(f03["engine_top"], "leave")
            self.assertEqual(f03["bought"], [])
            self.assertGreater(f03["bought_unscored"], 0)
            self.assertEqual(f03["chosen"], "bought_unscored")
            self.assertIsNone(f03["buy_or_leave_agree"])
            self.assertIsNone(f03["tier"])
            self.assertEqual(f03["not_strict_because"], ["choice_not_scored"])

    def test_catalog_card_restores_stars_and_energy_icons_for_base_and_upgrade(self):
        big_bang = self.engine.catalog.card("BIG_BANG")
        self.assertIsNotNone(big_bang)
        self.assertIn("1 颗星", big_bang["description"])
        self.assertIn("1 点能量", big_bang["description"])

        convergence = self.engine.catalog.card("CONVERGENCE")
        self.assertIsNotNone(convergence)
        self.assertIn("1 点能量与 1 颗星", convergence["description"])
        self.assertIn("1 点能量与 2 颗星", convergence["upgrade_description"])

        bloodletting = self.engine.catalog.card("BLOODLETTING")
        self.assertIsNotNone(bloodletting)
        self.assertIn("2 点能量", bloodletting["description"])
        self.assertIn("3 点能量", bloodletting["upgrade_description"])

        solar_strike = self.engine.catalog.card("SOLAR_STRIKE")
        self.assertIsNotNone(solar_strike)
        self.assertIn("1 颗星", solar_strike["description"])
        self.assertIn("2 颗星", solar_strike["upgrade_description"])

        the_star = self.engine.catalog.card("THE_STAR")
        self.assertIsNotNone(the_star)
        self.assertIn("3 点能量并", the_star["description"])
        self.assertIn("4 点能量并", the_star["upgrade_description"])

        royal = self.engine.catalog.card("ROYAL_GAMBLE")
        self.assertIsNotNone(royal)
        self.assertEqual(royal["star_cost"], 5)
        self.assertIn("9 颗星", royal["description"])

        self.assertEqual(
            restore_icons("获得。\n获得。", {"Stars": 2, "Energy": 3}),
            "获得 2 颗星。 获得 3 点能量。",
        )


class DeckTrendTests(unittest.TestCase):
    """deck_trend on a development-set run (IRONCLAD, v0.98.2)."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.engine = Engine(Path(cls.temp.name) / "release.db")
        cls.review = review_file(cls.engine, DEV_RUN)

    @classmethod
    def tearDownClass(cls):
        del cls.review, cls.engine
        cls.temp.cleanup()

    def test_one_row_per_card_reward_with_the_numbers_the_factor_messages_show(self):
        trend = tools.deck_trend(self.review, "defense")
        cards = [d.id for d in self.review.decisions.values() if d.kind == "card_reward"]
        self.assertEqual([r["decision_id"] for r in trend["decisions"]], cards)
        row = next(r for r in trend["decisions"] if r["decision_id"] == "F14-card")
        defense = row["values"]["defense"]
        messages = [f["message"] for o in self.review.decision("F14-card").record["options"] for f in o["factors"]]
        self.assertTrue(any(f"每回合 {defense['have']} →" in m and f"需求 {defense['need']}" in m for m in messages))
        self.assertEqual(defense["below_need"], defense["have"] < defense["need"])
        self.assertEqual(trend["labels"], {"defense": "防御"})

    def test_all_dimensions_by_default_and_unknown_ones_rejected(self):
        trend = tools.deck_trend(self.review)
        self.assertEqual(set(trend["decisions"][0]["values"]),
                         {"frontload", "aoe", "defense", "scaling", "cycle", "energy"})
        with self.assertRaisesRegex(ReviewError, "dimension must be one of"):
            tools.deck_trend(self.review, "luck")

    def test_dev_shop_removal_only_is_not_overwritten_with_engine_top_card(self):
        # 1773034032 F15-shop: player only bought removal while engine_top is OFFERING.
        f15 = self.review.decision("F15-shop").record
        self.assertEqual(f15["bought"], ["removal"])
        self.assertEqual(f15["chosen"], "removal")
        self.assertNotEqual(f15["chosen"], f15["engine_top"])
        self.assertIs(f15["buy_or_leave_agree"], True)
        self.assertEqual(f15["tier"], 0)
        by_id = {o["id"]: o for o in f15["options"]}
        expected_gap = round(by_id[f15["engine_top"]]["deck_score"] - by_id["removal"]["deck_score"], 2)
        self.assertEqual(f15["gap"], expected_gap)

        # F05-shop: player bought both SHRUG_IT_OFF (engine_top) and removal -> chosen picks highest deck_score (matches top).
        f05 = self.review.decision("F05-shop").record
        self.assertEqual(f05["chosen"], f05["engine_top"])
        self.assertIs(f05["buy_or_leave_agree"], True)
        self.assertEqual(f05["tier"], 0)
        self.assertEqual(f05["gap"], 0.0)
        self.assertEqual(f05["evidence_grade"], "B")
        self.assertIn("基础稀有度估算", f05["evidence_reason"])
        self.assertEqual(f15["evidence_grade"], "B")
        self.assertIn("基础稀有度估算", f15["evidence_reason"])
        summary = self.review.summary()
        ec = summary["evidence_counts"]
        self.assertEqual(ec["A"] + ec["B"] + ec["C"], len(self.review.decisions) + len(self.review.skipped))
        self.assertTrue(all(self.review.decision(did).record["evidence_grade"] == "A" for did in summary["tier1"]))

    def test_grade_c_shop_1774030566_f21_is_unjudged_and_excluded_from_denominators(self):
        reviewed = review_file(self.engine, DEV_GRADE_C_SHOP_RUN)
        f21 = reviewed.decision("F21-shop").record
        self.assertEqual(f21["evidence_grade"], "C")
        self.assertIsNone(f21["tier"])
        self.assertIsNone(f21["gap"])
        self.assertIsNone(f21["buy_or_leave_agree"])
        self.assertIn("choice_not_scored", f21["not_strict_because"])

        summary = reviewed.summary()
        non_c_judged = sum(
            1 for d in reviewed.decisions.values()
            if d.record.get("evidence_grade") != "C" and d.record.get("tier") is not None
        )
        self.assertEqual(summary["agreement"]["judged"], non_c_judged)
        breakdown = html_report._agreement_breakdown(reviewed)
        self.assertEqual(breakdown["overall"]["judged"], non_c_judged)
        self.assertLess(
            breakdown["by_kind"]["shop"]["buy_or_leave_judged"],
            breakdown["by_kind"]["shop"]["total"],
        )
        self.assertNotIn(f21["id"], summary["tier1"])
        self.assertNotIn(f21["id"], summary["tier2"])


if __name__ == "__main__":
    unittest.main()
