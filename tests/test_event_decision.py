import copy
import os
from pathlib import Path
import tempfile
import unittest

from advisor.decision_core import (
    DecisionCandidate,
    DecisionRequest,
    WorldState,
)
from advisor.event_policy import EVENT_OPTION, EventPolicy
from advisor.golden_set import load_golden_set, world_request
from storage.assembly_facts import DEFAULT_EXTRACT_PATH, DEFAULT_FACTS_PATH
from storage.release_database import (
    DEFAULT_GUIDE_PARAMETERS_PATH,
    GUIDE_PARAMETER_KEYS,
)
from storage.relational import RelationalRepository


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVENT_ID = "ABYSSAL_BATHS"


def _world(*, hp=60, deck=None):
    return WorldState.create(
        run_id="event-run",
        sequence=8,
        state={
            "character": "IRONCLAD",
            "act": 1,
            "floor": 8,
            "hp": hp,
            "max_hp": 80,
            "gold": 100,
            "energy": 3,
            "deck": deck or [
                {"card": "STRIKE_IRONCLAD", "count": 5},
                {"card": "DEFEND_IRONCLAD", "count": 4},
            ],
            "relics": [],
            "potions": [],
            "max_potion_slots": 3,
        },
    )


def _effect(kind, **values):
    return {
        "kind": kind,
        "source_code": "catalog:event_effect_fixture",
        **values,
    }


def _candidate(
    candidate_id,
    effects=None,
    *,
    page_id="INITIAL",
    option_id=None,
    **extra,
):
    payload = {
        "candidate_kind": "event_option",
        "event_id": EVENT_ID,
        "page_id": page_id,
        "option_id": option_id or candidate_id,
        "costs": [],
        **extra,
    }
    if effects is not None:
        payload["effects"] = effects
    return DecisionCandidate.create(
        candidate_id,
        payload,
        label=candidate_id,
    )


def _request(candidates, *, world=None):
    return DecisionRequest.create(
        decision_id="event:visit:page",
        decision_type=EVENT_OPTION,
        world=world or _world(),
        candidates=candidates,
    )


class EventPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.repository = RelationalRepository(
            os.path.join(cls.tempdir.name, "event.db")
        )
        cls.repository.sync_catalog(
            os.path.join(ROOT, "data", "knowledge.json")
        )
        # Guide-owned parameters reach the release database the same way.
        cls.repository.sync_guide_parameters(
            str(DEFAULT_GUIDE_PARAMETERS_PATH),
            GUIDE_PARAMETER_KEYS,
            "test",
        )
        cls.policy = EventPolicy(cls.repository)

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_low_hp_prefers_structured_heal(self):
        result = self.policy.recommend(_request(
            [
                _candidate(
                    "IMMERSE",
                    [_effect("hp_delta", amount=20)],
                ),
                _candidate("ABSTAIN", [_effect("no_op")]),
            ],
            world=_world(hp=25),
        ))
        self.assertEqual(result.recommended_candidate_id, "IMMERSE")

    def test_description_only_is_not_parsed(self):
        result = self.policy.recommend(_request([
            _candidate(
                "IMMERSE",
                None,
                description="获得999金币并回复全部生命。",
            ),
            _candidate("ABSTAIN", [_effect("no_op")]),
        ]))
        self.assertEqual(result.status, "uncertain")
        self.assertTrue(any(
            gap.startswith("event:effects_invalid")
            for gap in result.data_gaps
        ))

    def test_description_cannot_change_structured_score(self):
        first = self.policy.recommend(_request([
            _candidate(
                "IMMERSE",
                [_effect("gold_delta", amount=100)],
                description="失去全部金币。",
            ),
            _candidate("ABSTAIN", [_effect("no_op")]),
        ]))
        second = self.policy.recommend(_request([
            _candidate(
                "IMMERSE",
                [_effect("gold_delta", amount=100)],
                description="获得大量金币。",
            ),
            _candidate("ABSTAIN", [_effect("no_op")]),
        ]))
        self.assertEqual(
            [row.score for row in first.candidates],
            [row.score for row in second.candidates],
        )

    def test_page_scope_mismatch_fails_closed(self):
        result = self.policy.recommend(_request([
            _candidate("IMMERSE", [_effect("no_op")]),
            _candidate(
                "LINGER",
                [_effect("no_op")],
                page_id="ALL",
            ),
        ]))
        self.assertEqual(result.status, "uncertain")
        self.assertIn("event:candidate_scope_mismatch", result.data_gaps)

    def test_unknown_catalog_option_fails_closed(self):
        result = self.policy.recommend(_request([
            _candidate("NOT_AN_OPTION", [_effect("no_op")]),
            _candidate("ABSTAIN", [_effect("no_op")]),
        ]))
        self.assertEqual(result.status, "uncertain")
        self.assertTrue(any(
            gap.startswith("event:unknown_option")
            for gap in result.data_gaps
        ))

    def test_hp_safety_floor_prefers_safe_option(self):
        result = self.policy.recommend(_request(
            [
                _candidate(
                    "IMMERSE",
                    [_effect("hp_delta", amount=-30)],
                ),
                _candidate("ABSTAIN", [_effect("no_op")]),
            ],
            world=_world(hp=35),
        ))
        self.assertEqual(result.recommended_candidate_id, "ABSTAIN")

    def test_forced_combat_penalty_grows_at_low_hp(self):
        high = self.policy.recommend(_request(
            [
                _candidate("IMMERSE", [_effect("start_combat")]),
                _candidate("ABSTAIN", [_effect("no_op")]),
            ],
            world=_world(hp=70),
        ))
        low = self.policy.recommend(_request(
            [
                _candidate("IMMERSE", [_effect("start_combat")]),
                _candidate("ABSTAIN", [_effect("no_op")]),
            ],
            world=_world(hp=20),
        ))
        high_combat = next(
            row for row in high.candidates if row.candidate_id == "IMMERSE"
        )
        low_combat = next(
            row for row in low.candidates if row.candidate_id == "IMMERSE"
        )
        self.assertGreater(high_combat.score, low_combat.score)

    def test_random_or_followup_effects_do_not_get_fake_scores(self):
        for effect in (
            _effect(
                "gold_delta",
                certainty="bounded",
                min_amount=10,
                max_amount=100,
            ),
            _effect("followup_choice"),
        ):
            with self.subTest(effect=effect["kind"]):
                result = self.policy.recommend(_request([
                    _candidate("IMMERSE", [effect]),
                    _candidate("ABSTAIN", [_effect("no_op")]),
                ]))
                self.assertEqual(result.status, "uncertain")

    def test_upgrade_option_with_unvalued_cards_is_a_disclosed_lower_bound(self):
        # The smith lower bound reaches events too (score_effect_bundle).
        result = self.policy.recommend(_request(
            [
                _candidate("IMMERSE", [{
                    "kind": "upgrade_card",
                    "entity_type": "cards",
                    "target_mode": "choose",
                    "source_code": "catalog:event_effect_fixture",
                }], deck_edit_targets={
                    "operation": "upgrade", "source_code": "fixture:event_upgrade", "targets": [
                        {"target_id": "fixture:0", "card": "STRIKE_IRONCLAD", "upgrades": 0},
                        {"target_id": "fixture:1", "card": "BASH", "upgrades": 0},
                    ],
                }),
                _candidate("ABSTAIN", [_effect("no_op")]),
            ],
            world=_world(deck=[{"card": "STRIKE_IRONCLAD", "count": 1}, {"card": "BASH", "count": 1}]),
        ))
        row = next(c for c in result.candidates if c.candidate_id == "IMMERSE")
        self.assertIsNotNone(row.score, row.data_gaps)
        self.assertIn("deck_edit:upgrade_delta_partial:1", row.data_gaps)
        upgrade = [f for f in row.factors if f["code"] == "deck_upgrade_opportunity"]
        self.assertTrue(upgrade and "未估值" in upgrade[0]["message"])

    def test_known_gold_effect_is_deterministic(self):
        request = _request([
            _candidate(
                "IMMERSE",
                [_effect("gold_delta", amount=120)],
            ),
            _candidate("ABSTAIN", [_effect("no_op")]),
        ])
        first = self.policy.recommend(request).as_dict()
        second = self.policy.recommend(request).as_dict()
        self.assertEqual(first, second)
        self.assertEqual(first["recommended_candidate_id"], "IMMERSE")

    def test_multipage_and_all_page_catalog_matching(self):
        # Shared ALL options match on real pages and fingerprint pages,
        # while unknown pages and mismatched non-ALL pages still fail closed.
        for eid, pid, oid in (
            ("ABYSSAL_BATHS", "IMMERSE", "ABYSSAL_BATHS.pages.ALL.options.EXIT_BATHS"),
            ("ABYSSAL_BATHS", "PAGE_0123456789ABCDEF", "ABYSSAL_BATHS.pages.ALL.options.EXIT_BATHS"),
            ("ENDLESS_CONVEYOR", "INITIAL", "ENDLESS_CONVEYOR.pages.ALL.options.CAVIAR"),
            ("COLOSSAL_FLOWER", "REACH_DEEPER_2", "COLOSSAL_FLOWER.pages.REACH_DEEPER_2.options.EXTRACT_INSTEAD"),
            ("TRIAL", "NOBLE", "TRIAL.pages.NOBLE.options.INNOCENT"),
            ("TABLET_OF_TRUTH", "DECIPHER", "TABLET_OF_TRUTH.pages.DECIPHER.options.GIVE_UP"),
            ("WATERFALL_OF_OBVIOUS_SECRETS", "ENTER", "WATERFALL_OF_OBVIOUS_SECRETS.pages.ENTER.options.BE_NICE"),
            ("MUSEUM_OF_TORTURE", "DISPLAY", "MUSEUM_OF_TORTURE.pages.DISPLAY.options.BREAK_OUT"),
        ):
            with self.subTest(valid=(eid, pid, oid)):
                self.assertTrue(self.policy._known_option(eid, pid, oid))

        for eid, pid, oid in (
            ("ABYSSAL_BATHS", "NOT_A_PAGE", "ABYSSAL_BATHS.pages.ALL.options.EXIT_BATHS"),
            ("COLOSSAL_FLOWER", "INITIAL", "COLOSSAL_FLOWER.pages.REACH_DEEPER_2.options.EXTRACT_INSTEAD"),
            ("TRIAL", "INITIAL", "TRIAL.pages.NOBLE.options.GUILTY"),
        ):
            with self.subTest(invalid=(eid, pid, oid)):
                self.assertFalse(self.policy._known_option(eid, pid, oid))

    def test_composite_hp_cost_and_remove_triggers_safety_floor_veto(self):
        # SpiritGrafter REJECTION (-10 HP + upgrade) vs LET_IT_IN (+25 HP + Metamorphosis):
        # at low HP (18/80), losing 10 HP drops below the safety floor and is strongly vetoed.
        req = DecisionRequest.create(
            decision_id="event:grafter:low_hp",
            decision_type=EVENT_OPTION,
            world=_world(
                hp=18,
                deck=[
                    {"card": "STRIKE_IRONCLAD", "count": 5},
                    {"card": "DEFEND_IRONCLAD", "count": 4},
                ],
            ),
            candidates=[
                DecisionCandidate.create(
                    "LET_IT_IN",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "SPIRIT_GRAFTER",
                        "page_id": "PAGE_1111222233334444",
                        "option_id": "SPIRIT_GRAFTER.pages.INITIAL.options.LET_IT_IN",
                        "costs": [],
                        "effects": [
                            _effect("hp_delta", amount=25),
                            _effect(
                                "add_card",
                                entity_type="cards",
                                entity_id="METAMORPHOSIS",
                                target_mode="specific",
                            ),
                        ],
                    },
                    label="接纳",
                ),
                DecisionCandidate.create(
                    "REJECTION",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "SPIRIT_GRAFTER",
                        "page_id": "PAGE_1111222233334444",
                        "option_id": "SPIRIT_GRAFTER.pages.INITIAL.options.REJECTION",
                        "costs": [{"kind": "hp", "amount": 10, "resource_id": None}],
                        "effects": [
                            _effect(
                                "upgrade_card",
                                amount=1,
                                entity_type="cards",
                                target_mode="choose",
                            ),
                        ],
                        "deck_edit_targets": {
                            "operation": "upgrade",
                            "source_code": "game_api:smith_upgrade_targets",
                            "targets": [
                                {"target_id": "upgrade:0:STRIKE_IRONCLAD:0", "card": "STRIKE_IRONCLAD", "upgrades": 0},
                            ],
                        },
                    },
                    label="拒绝",
                ),
            ],
        )
        result = self.policy.recommend(req)
        self.assertEqual(result.status, "recommend")
        self.assertEqual(result.recommended_candidate_id, "LET_IT_IN")
        rejected = next(c for c in result.candidates if c.candidate_id == "REJECTION")
        self.assertIsNone(rejected.score)
        self.assertTrue(
            any(f["code"] == "hp_safety_floor_violation" for f in rejected.factors)
        )

    def test_composite_gold_plus_curse_scores_tradeoff(self):
        # SunkenTreasury: FIRST_CHEST (+60 gold) vs SECOND_CHEST (+333 gold + GREED curse)
        req = DecisionRequest.create(
            decision_id="event:treasury:1",
            decision_type=EVENT_OPTION,
            world=_world(hp=60),
            candidates=[
                DecisionCandidate.create(
                    "FIRST_CHEST",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "SUNKEN_TREASURY",
                        "page_id": "PAGE_AAAABBBBCCCCDDDD",
                        "option_id": "SUNKEN_TREASURY.pages.INITIAL.options.FIRST_CHEST",
                        "costs": [],
                        "effects": [_effect("gold_delta", amount=60)],
                    },
                    label="第一个宝箱",
                ),
                DecisionCandidate.create(
                    "SECOND_CHEST",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "SUNKEN_TREASURY",
                        "page_id": "PAGE_AAAABBBBCCCCDDDD",
                        "option_id": "SUNKEN_TREASURY.pages.INITIAL.options.SECOND_CHEST",
                        "costs": [],
                        "effects": [
                            _effect("gold_delta", amount=333),
                            _effect(
                                "add_card",
                                entity_type="cards",
                                entity_id="GREED",
                                target_mode="specific",
                            ),
                        ],
                    },
                    label="第二个宝箱",
                ),
            ],
        )
        result = self.policy.recommend(req)
        self.assertEqual(result.status, "recommend")
        second = next(c for c in result.candidates if c.candidate_id == "SECOND_CHEST")
        self.assertIsNotNone(second.score)
        self.assertTrue(
            any(f["code"] == "deck_add_card" and f["delta"] < 0 for f in second.factors)
        )
        self.assertTrue(
            any(f["code"] == "gold_change" and f["delta"] > 0 for f in second.factors)
        )

    def test_composite_gold_cost_and_choose_remove_scores_cleanly(self):
        # ZenWeaver: BREATHING_TECHNIQUES (-25g + ENLIGHTENMENT) vs EMOTIONAL_AWARENESS (-125g + remove 1)
        req = DecisionRequest.create(
            decision_id="event:zen:1",
            decision_type=EVENT_OPTION,
            world=WorldState.create(
                run_id="event-run",
                sequence=8,
                state={
                    "character": "IRONCLAD",
                    "act": 1,
                    "floor": 8,
                    "hp": 60,
                    "max_hp": 80,
                    "gold": 200,
                    "energy": 3,
                    "deck": [
                        {"card": "STRIKE_IRONCLAD", "count": 5},
                        {"card": "DEFEND_IRONCLAD", "count": 4},
                    ],
                    "relics": [],
                    "potions": [],
                    "max_potion_slots": 3,
                },
            ),
            candidates=[
                DecisionCandidate.create(
                    "BREATHING",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "ZEN_WEAVER",
                        "page_id": "PAGE_1234123412341234",
                        "option_id": "ZEN_WEAVER.pages.INITIAL.options.BREATHING_TECHNIQUES",
                        "costs": [{"kind": "gold", "amount": 25, "resource_id": None}],
                        "effects": [
                            _effect(
                                "add_card",
                                entity_type="cards",
                                entity_id="ENLIGHTENMENT",
                                target_mode="specific",
                            ),
                        ],
                    },
                    label="呼吸法",
                ),
                DecisionCandidate.create(
                    "EMOTIONAL",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "ZEN_WEAVER",
                        "page_id": "PAGE_1234123412341234",
                        "option_id": "ZEN_WEAVER.pages.INITIAL.options.EMOTIONAL_AWARENESS",
                        "costs": [{"kind": "gold", "amount": 125, "resource_id": None}],
                        "effects": [
                            _effect(
                                "remove_card",
                                amount=1,
                                entity_type="cards",
                                target_mode="choose",
                            ),
                        ],
                        "deck_edit_targets": {
                            "operation": "remove",
                            "source_code": "game_api:merchant_removal_targets",
                            "targets": [
                                {"target_id": "remove:0:STRIKE_IRONCLAD:0", "card": "STRIKE_IRONCLAD", "upgrades": 0},
                            ],
                        },
                    },
                    label="情绪觉察",
                ),
            ],
        )
        result = self.policy.recommend(req)
        self.assertEqual(result.status, "recommend")
        emotional = next(c for c in result.candidates if c.candidate_id == "EMOTIONAL")
        self.assertIsNotNone(emotional.score)
        self.assertTrue(any(f["code"] == "deck_remove_opportunity" for f in emotional.factors))
        self.assertTrue(any(f["code"] == "gold_change" and f["delta"] < 0 for f in emotional.factors))


class EventPolicyReleaseDbTests(unittest.TestCase):
    """Real release-database tests verifying RelicChoiceValuer & safety vetoes."""

    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        release = Path(cls.tempdir.name) / "release.db"
        root = Path(ROOT)
        cls.repository = RelationalRepository(str(release))
        cls.repository.sync_catalog(str(root / "data" / "knowledge.json"))
        cls.repository.sync_assembly_facts(
            str(DEFAULT_EXTRACT_PATH),
            str(DEFAULT_FACTS_PATH),
        )
        cls.repository.sync_guide_parameters(
            str(DEFAULT_GUIDE_PARAMETERS_PATH),
            GUIDE_PARAMETER_KEYS,
            "test",
        )
        cls.policy = EventPolicy(cls.repository)
        cls.view = next(
            s for s in load_golden_set()
            if s["id"] == "ironclad-f15-pommel-havoc-unrelenting"
        )["scoring_view"]

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def _world(self, *, hp=60, max_hp=80, gold=150):
        view = copy.deepcopy(self.view)
        view["state"].update(hp=hp, max_hp=max_hp, gold=gold)
        return world_request(view).world

    def test_hungry_for_mushrooms_uses_relic_valuer_and_safety_floor(self):
        def build_req(hp):
            return DecisionRequest.create(
                decision_id=f"event:mushrooms:{hp}",
                decision_type=EVENT_OPTION,
                world=self._world(hp=hp),
                candidates=[
                    DecisionCandidate.create(
                        "BIG",
                        {
                            "candidate_kind": "event_option",
                            "event_id": "HUNGRY_FOR_MUSHROOMS",
                            "page_id": "PAGE_ABCDEF0123456789",
                            "option_id": "HUNGRY_FOR_MUSHROOMS.pages.INITIAL.options.BIG_MUSHROOM",
                            "costs": [],
                            "effects": [
                                _effect(
                                    "add_relic",
                                    entity_type="relics",
                                    entity_id="BIG_MUSHROOM",
                                    target_mode="specific",
                                ),
                            ],
                        },
                        label="大蘑菇",
                    ),
                    DecisionCandidate.create(
                        "FRAGRANT",
                        {
                            "candidate_kind": "event_option",
                            "event_id": "HUNGRY_FOR_MUSHROOMS",
                            "page_id": "PAGE_ABCDEF0123456789",
                            "option_id": "HUNGRY_FOR_MUSHROOMS.pages.INITIAL.options.FRAGRANT_MUSHROOM",
                            "costs": [],
                            "effects": [
                                _effect(
                                    "add_relic",
                                    entity_type="relics",
                                    entity_id="FRAGRANT_MUSHROOM",
                                    target_mode="specific",
                                ),
                            ],
                        },
                        label="芳香蘑菇",
                    ),
                ],
            )

        healthy = self.policy.recommend(build_req(hp=70))
        self.assertEqual(healthy.status, "recommend")
        self.assertEqual(healthy.recommended_candidate_id, "FRAGRANT")

        # At 20/80 HP, FragrantMushroom's -15 pickup damage drops HP to 5 (< safety floor)
        # and must trigger hp_safety_floor_violation so BigMushroom (+20 max HP) is chosen.
        low = self.policy.recommend(build_req(hp=20))
        self.assertEqual(low.status, "recommend")
        self.assertEqual(low.recommended_candidate_id, "BIG")
        fragrant = next(c for c in low.candidates if c.candidate_id == "FRAGRANT")
        self.assertIsNone(fragrant.score)
        self.assertTrue(
            any(f["code"] == "hp_safety_floor_violation" for f in fragrant.factors)
        )

    def test_lost_wisp_and_round_tea_party_score_with_relic_valuer(self):
        wisp_req = DecisionRequest.create(
            decision_id="event:wisp:1",
            decision_type=EVENT_OPTION,
            world=self._world(hp=60),
            candidates=[
                DecisionCandidate.create(
                    "CLAIM",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "LOST_WISP",
                        "page_id": "PAGE_0011223344556677",
                        "option_id": "LOST_WISP.pages.INITIAL.options.CLAIM",
                        "costs": [],
                        "effects": [
                            _effect("add_card", entity_type="cards", entity_id="DECAY", target_mode="specific"),
                            _effect("add_relic", entity_type="relics", entity_id="LOST_WISP", target_mode="specific"),
                        ],
                    },
                    label="拿取",
                ),
                DecisionCandidate.create(
                    "SEARCH",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "LOST_WISP",
                        "page_id": "PAGE_0011223344556677",
                        "option_id": "LOST_WISP.pages.INITIAL.options.SEARCH",
                        "costs": [],
                        "effects": [_effect("gold_delta", amount=60)],
                    },
                    label="搜寻",
                ),
            ],
        )
        wisp = self.policy.recommend(wisp_req)
        self.assertEqual(wisp.status, "recommend")
        self.assertEqual(wisp.recommended_candidate_id, "SEARCH")

        # RoundTeaParty: ROYAL_POISON is negative via RelicChoiceValuer, so full heal helps at low HP
        # and is net negative when already near full HP.
        def tea_req(hp):
            return DecisionRequest.create(
                decision_id=f"event:tea:{hp}",
                decision_type=EVENT_OPTION,
                world=self._world(hp=hp, max_hp=80),
                candidates=[
                    DecisionCandidate.create(
                        "ENJOY_TEA",
                        {
                            "candidate_kind": "event_option",
                            "event_id": "ROUND_TEA_PARTY",
                            "page_id": "PAGE_9988776655443322",
                            "option_id": "ROUND_TEA_PARTY.pages.INITIAL.options.ENJOY_TEA",
                            "costs": [],
                            "effects": [
                                _effect("add_relic", entity_type="relics", entity_id="ROYAL_POISON", target_mode="specific"),
                                _effect("hp_delta", amount=80 - hp),
                            ],
                        },
                        label="享用茶点",
                    ),
                ],
            )

        low_tea = self.policy.recommend(tea_req(30))
        high_tea = self.policy.recommend(tea_req(79))
        # After fixing duplicate-copy play counting for Cloak Clasp, low-HP (30/80)
        # RoundTeaParty stays clearly net positive (~54.64 > 50.0).
        self.assertGreater(low_tea.candidates[0].score, 54.0)
        self.assertLess(high_tea.candidates[0].score, 50.0)

    def test_unmodeled_event_relics_degrade_honestly_instead_of_flat_bonus(self):
        # TeaMaster: BONE_TEA / EMBER_TEA / TEA_OF_DISCOURTESY all have unmodeled limited-use
        # mechanics; scoring must honestly degrade to uncertain rather than recommending penalty tea.
        req = DecisionRequest.create(
            decision_id="event:teamaster:1",
            decision_type=EVENT_OPTION,
            world=self._world(hp=60, gold=200),
            candidates=[
                DecisionCandidate.create(
                    "BONE",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "TEA_MASTER",
                        "page_id": "PAGE_5566778899AABBCC",
                        "option_id": "TEA_MASTER.pages.INITIAL.options.BONE_TEA",
                        "costs": [{"kind": "gold", "amount": 50, "resource_id": None}],
                        "effects": [_effect("add_relic", entity_type="relics", entity_id="BONE_TEA", target_mode="specific")],
                    },
                    label="骨茶",
                ),
                DecisionCandidate.create(
                    "DISCOURTESY",
                    {
                        "candidate_kind": "event_option",
                        "event_id": "TEA_MASTER",
                        "page_id": "PAGE_5566778899AABBCC",
                        "option_id": "TEA_MASTER.pages.INITIAL.options.TEA_OF_DISCOURTESY",
                        "costs": [],
                        "effects": [_effect("add_relic", entity_type="relics", entity_id="TEA_OF_DISCOURTESY", target_mode="specific")],
                    },
                    label="失礼之茶",
                ),
            ],
        )
        result = self.policy.recommend(req)
        self.assertEqual(result.status, "uncertain")
        self.assertIsNone(result.recommended_candidate_id)
        self.assertTrue(
            any("relic_mechanic_unsupported:TEA_OF_DISCOURTESY" in g for g in result.data_gaps)
        )


if __name__ == "__main__":
    unittest.main()
