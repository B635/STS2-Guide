import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from advisor.campfire import (
    CAMPFIRE_ACTION,
    REST_RULE_KEY,
    CampfirePolicy,
    rest_rule_parameter_gaps,
)
from advisor.decision_core import (
    DecisionCandidate,
    DecisionRequest,
    WorldState,
)
from advisor.scoring_preferences import ScoringPreferences
from storage.release_database import (
    DEFAULT_GUIDE_PARAMETERS_PATH,
    GUIDE_PARAMETER_KEYS,
    build_release_database,
)
from storage.relational import RelationalRepository


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _route(*kinds, explicit_next=True):
    path = ("CAMPFIRE", *kinds, "BOSS")
    return {
        "nodes": [
            {
                "node_id": str(row), "kind": kind, "row": row, "col": 0,
                "edges": [str(row + 1)] if row + 1 < len(path) else [],
            }
            for row, kind in enumerate(path)
        ],
        "current_node_id": "0",
        "available_next_node_ids": ["1"] if explicit_next else [],
        "boss_node_ids": [str(len(path) - 1)],
        "boss_encounter_ids": ["VANTOM_BOSS"],
    }


def _world(*, hp=60, deck=None, route_mode="balanced", route=None, act=1):
    return WorldState.create(
        run_id="campfire-run",
        sequence=4,
        route_mode=route_mode,
        state={
            "character": "IRONCLAD",
            "act": act,
            "floor": 7,
            "hp": hp,
            "max_hp": 80,
            "gold": 99,
            "energy": 3,
            "deck": deck if deck is not None else [
                {"card": "STRIKE_IRONCLAD", "count": 5},
                {"card": "DEFEND_IRONCLAD", "count": 4},
            ],
            "relics": [],
            "potions": [],
            "max_potion_slots": 3,
        },
        map_context=route,
    )


def _candidate(candidate_id, action_kind, effects=None, **extra):
    if action_kind == "leave":
        payload = {
            "candidate_kind": "leave",
            "costs": [],
            **extra,
        }
    else:
        payload = {
            "candidate_kind": "rest_action",
            "action_id": action_kind,
            "costs": [],
            **extra,
        }
    if action_kind == "smith" and effects is None:
        effects = [{
            "kind": "upgrade_card",
            "entity_type": "cards",
            "target_mode": "choose",
            "source_code": "game_api:campfire_smith",
        }]
    if effects is not None:
        payload["effects"] = effects
    return DecisionCandidate.create(
        candidate_id,
        payload,
        label=candidate_id,
    )


def _request(candidates, *, world=None):
    world = world or _world()
    # These positive fixtures model a normal single Smith screen explicitly.
    # Missing/unknown eligibility is exercised independently in target tests.
    verified = []
    for candidate in candidates:
        payload = dict(candidate.payload)
        if payload.get("action_id") == "smith" and "deck_edit_targets" not in payload:
            targets = []
            for entry in world.deck:
                if entry.upgrades == 0:
                    for _ in range(entry.count):
                        targets.append({"target_id": f"fixture:{len(targets)}",
                                        "card": entry.card, "upgrades": entry.upgrades})
            payload["deck_edit_targets"] = {
                "operation": "upgrade", "source_code": "fixture:single_smith", "targets": targets,
            }
        verified.append(DecisionCandidate.create(candidate.candidate_id, payload,
                                                label=candidate.label, eligible=candidate.eligible))
    return DecisionRequest.create(
        decision_id="campfire:visit:1",
        decision_type=CAMPFIRE_ACTION,
        world=world,
        candidates=verified,
    )


def _heal(amount):
    return [{
        "kind": "hp_delta",
        "amount": amount,
        "source_code": "game_api:campfire_heal",
    }]


class CampfirePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.repository = RelationalRepository(
            os.path.join(cls.tempdir.name, "campfire.db")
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
        cls.policy = CampfirePolicy(cls.repository)
        contextual_db = Path(cls.tempdir.name) / "contextual.db"
        build_release_database(
            contextual_db, Path(ROOT) / "data/knowledge.json", Path(ROOT) / "data/community_scores.json",
        )
        cls.contextual_policy = CampfirePolicy(RelationalRepository(str(contextual_db)))

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_low_hp_dangerous_route_prefers_rest(self):
        for route, threat in ((_route("ELITE"), "精英"), (_route(), "首领")):
            with self.subTest(threat=threat):
                result = self._rest_or_smith(20, route=route, extra_card={"card": "BODY_SLAM"})
                self.assertEqual(result.recommended_candidate_id, "rest")
                self.assertGreater(self._rest_lead(result), 5)
                self.assertIn(threat, self._messages(result, "rest"))

    def test_clone_copies_full_upgraded_snapshot_and_can_dilute(self):
        for card, positive in (("SHRUG_IT_OFF", True), ("STRIKE_IRONCLAD", False)):
            with self.subTest(card=card):
                deck = [{"card": "STRIKE_IRONCLAD", "count": 5}, {"card": "DEFEND_IRONCLAD", "count": 4},
                        {"card": card, "count": 1, "upgrades": 1, "enchantment": "CLONE"}]
                effect = {"kind": "add_card", "entity_type": "cards", "entity_id": card,
                          "target_mode": "specific", "source_code": "game_api:rest_clone_option"}
                world = _world(hp=80, deck=deck, route=_route("ELITE"))
                result = self.contextual_policy.recommend(_request([
                    _candidate("clone", "CLONE", [effect]), _candidate("rest", "rest", _heal(24)),
                    _candidate("smith", "smith"),
                ], world=world))
                row = next(c for c in result.candidates if c.candidate_id == "clone")
                self.assertEqual(result.recommended_candidate_id == "clone", positive)
                self.assertGreater((row.score - 50) * (1 if positive else -1), 0)
                self.assertTrue(row.data_gaps)
                self.assertNotIn(card, row.factors[0]["message"])
                deck[-1]["count"] = 2
                world = _world(hp=80, deck=deck, route=_route("ELITE"))
                for count in (1, 2):
                    req = _request([_candidate("clone", "CLONE", [effect] * count)], world=world)
                    clone = self.contextual_policy.recommend(req).candidates[0]
                    if count == 1:
                        self.assertIsNone(clone.score)
                    else:
                        policy = self.contextual_policy.fitness_policy
                        ctx, _ = policy.deck_context(req)
                        score = policy.score_with_lookahead
                        delta = score(req, ctx, [*ctx.deck, *ctx.deck[-2:]])[0] - score(req, ctx, ctx.deck)[0]
                        self.assertAlmostEqual(clone.score, 50 + delta, places=4)

    def test_restore_is_discounted_pet_health_and_preserves_rest_comparison(self):
        def scores(hp, missing, route):
            result = self.contextual_policy.recommend(_request([
                _candidate("pet", "RESTORE", [{"kind": "hp_delta", "amount": missing,
                                                "source_code": "game_api:rest_wuppy_restore"}]),
                _candidate("rest", "rest", _heal(20)), _candidate("smith", "smith"),
            ], world=_world(hp=hp, route=route)))
            self.assertIsNotNone(result.recommended_candidate_id)
            return {row.candidate_id: row.score for row in result.candidates}
        elite = _route("ELITE")
        self.assertEqual(scores(80, 0, elite)["pet"], 50)
        healthy = scores(80, 20, elite)
        self.assertGreater(healthy["pet"], healthy["rest"])
        self.assertGreater(healthy["pet"], scores(80, 20, _route("MONSTER", "CAMPFIRE"))["pet"])
        critical = scores(10, 20, elite)
        self.assertGreater(critical["rest"], critical["pet"])
        self.assertGreater(critical["rest"], critical["smith"])

    def test_full_hp_prefers_known_upgrade_over_wasted_heal(self):
        result = self.policy.recommend(_request(
            [
                _candidate("rest", "rest", _heal(24)),
                _candidate("smith", "smith"),
            ],
            world=_world(hp=80),
        ))
        self.assertEqual(result.recommended_candidate_id, "smith")
        self.assertEqual(self._row(result, "rest").score, 50.0)
        self.assertIn("有效回血 0 点", self._messages(result, "rest"))

    def test_healing_is_capped_by_missing_hp(self):
        small = self.policy.recommend(_request(
            [_candidate("rest", "rest", _heal(5))],
            world=_world(hp=75),
        ))
        large = self.policy.recommend(_request(
            [_candidate("rest", "rest", _heal(50))],
            world=_world(hp=75),
        ))
        self.assertEqual(
            small.candidates[0].score,
            large.candidates[0].score,
        )

    def test_smith_without_structured_upgrade_target_is_unknown(self):
        result = self.policy.recommend(_request(
            [_candidate("smith", "smith")],
            world=_world(deck=[{
                "card": "STRIKE_IRONCLAD",
                "upgrades": 1,
            }]),
        ))
        self.assertEqual(result.status, "uncertain")
        self.assertIn("deck_edit:no_upgrade_target", result.data_gaps)

    def test_smith_value_with_unmodeled_targets_is_a_disclosed_lower_bound(self):
        # 2026-10-22: one card whose upgrade cannot be valued no longer blocks
        # the whole rest site. Smithing is worth at least the best upgrade that
        # can be valued, and the cards left out are disclosed.
        for deck in (
            [{"card": "STRIKE_IRONCLAD"}, {"card": "INFLAME"}],
            [{"card": "INFLAME"}, {"card": "STRIKE_IRONCLAD"}],
            [{"card": "STRIKE_IRONCLAD"}, {"card": "BASH"}],
        ):
            with self.subTest(deck=deck):
                result = self.policy.recommend(_request(
                    [
                        _candidate("rest", "rest", _heal(24)),
                        _candidate("smith", "smith"),
                    ],
                    world=_world(hp=80, deck=deck),
                ))
                smith = result.candidates[1]
                self.assertIsNotNone(smith.score)
                self.assertIn("deck_edit:upgrade_delta_partial:1", smith.data_gaps)
                upgrade = [f for f in smith.factors if f["code"] == "deck_upgrade_opportunity"]
                self.assertTrue(upgrade)
                # A bound, not the best target: the next screen cannot rank it either.
                self.assertIn("1 张牌的升级未估值", upgrade[0]["message"])
                self.assertNotIn("最佳升级目标", upgrade[0]["message"])
                self.assertEqual(result.status, "recommend")

    def test_smith_with_no_valued_target_stays_unknown(self):
        result = self.policy.recommend(_request(
            [
                _candidate("rest", "rest", _heal(24)),
                _candidate("smith", "smith"),
            ],
            world=_world(hp=80, deck=[{"card": "INFLAME"}, {"card": "BASH"}]),
        ))
        smith = result.candidates[1]
        self.assertIsNone(smith.score)
        self.assertIn("deck_edit:upgrade_delta_unknown", smith.data_gaps)
        self.assertEqual(result.status, "uncertain")

    def test_already_upgraded_unmodeled_card_does_not_block_smith(self):
        result = self.policy.recommend(_request(
            [
                _candidate("rest", "rest", _heal(24)),
                _candidate("smith", "smith"),
            ],
            world=_world(hp=80, deck=[
                {"card": "STRIKE_IRONCLAD"},
                {"card": "INFLAME", "upgrades": 1},
            ]),
        ))
        self.assertEqual(result.recommended_candidate_id, "smith")
        self.assertEqual(
            [g for g in result.data_gaps if g.startswith("deck_edit:")],
            ["deck_edit:upgrade_static_fallback"],
        )

    def test_known_cost_upgrade_remains_scoreable(self):
        result = self.policy.recommend(_request(
            [
                _candidate("rest", "rest", _heal(24)),
                _candidate("smith", "smith"),
            ],
            world=_world(hp=80, deck=[{"card": "BODY_SLAM"}]),
        ))
        self.assertEqual(result.recommended_candidate_id, "smith")
        self.assertEqual(
            [g for g in result.data_gaps if g.startswith("deck_edit:")],
            ["deck_edit:upgrade_static_fallback"],
        )

    def test_smith_respects_signed_and_absolute_upgrade_costs(self):
        original = self.repository.find_card("BASH")
        for cost, expected in (
            ("+1", "rest"),
            ("-1", "smith"),
            (1, "smith"),
            (0, "smith"),
            (3, "rest"),
        ):
            card = {**original, "cost": 2, "upgrade": {"cost": cost}}
            with self.subTest(cost=cost), patch.object(
                self.repository, "find_card", return_value=card
            ):
                result = self.policy.recommend(_request(
                    [
                        _candidate("rest", "rest", _heal(1)),
                        _candidate("smith", "smith"),
                    ],
                    world=_world(hp=79, deck=[{"card": "BASH"}]),
                ))
                self.assertEqual(result.recommended_candidate_id, expected)
                self.assertEqual(
                    [g for g in result.data_gaps if g.startswith("deck_edit:")],
                    ["deck_edit:upgrade_static_fallback"],
                )

    def test_unknown_special_action_without_effects_fails_closed(self):
        result = self.policy.recommend(_request([
            _candidate(
                "special",
                "special",
                description="获得神秘奖励。",
            ),
            _candidate("leave", "leave"),
        ]))
        self.assertEqual(result.status, "uncertain")
        self.assertTrue(any(
            gap.startswith("campfire:effects_invalid")
            for gap in result.data_gaps
        ))

    def test_structured_special_action_is_scoreable(self):
        result = self.policy.recommend(_request([
            _candidate("special", "special", [{
                "kind": "gold_delta",
                "amount": 120,
                "source_code": "catalog:campfire_action",
            }]),
            _candidate("leave", "leave"),
        ]))
        self.assertEqual(result.status, "recommend")
        self.assertEqual(result.recommended_candidate_id, "special")

    def test_special_action_recovery_competes_on_the_same_scale(self):
        result = self.contextual_policy.recommend(_request(
            [
                _candidate("rest", "rest", _heal(24)),
                _candidate("smith", "smith"),
                _candidate("special", "special", [*_heal(24), {
                    "kind": "gold_delta", "amount": 12, "source_code": "fixture:campfire_option",
                }]),
            ],
            world=_world(hp=46, route=_route("ELITE")),
        ))
        self.assertEqual(result.recommended_candidate_id, "special")
        rest, _, special = result.candidates
        self.assertAlmostEqual(special.score - rest.score, 1.0)
        self.assertIn("有效回血 24 点", self._messages(result, "special"))

    def test_unmodeled_special_action_keeps_the_final_choice_uncertain(self):
        result = self.policy.recommend(_request(
            [
                _candidate("rest", "rest", _heal(24)),
                _candidate("smith", "smith"),
                _candidate("special", "special", [{
                    "kind": "followup_choice", "certainty": "unknown",
                    "source_code": "game_api:rest_action_unmodeled",
                }]),
            ],
            world=_world(hp=46),
        ))
        self.assertEqual(result.status, "uncertain")
        self.assertIsNone(result.recommended_candidate_id)
        self.assertIsNone(self._row(result, "special").score)
        self.assertIsNotNone(self._row(result, "rest").score)
        self.assertIsNotNone(self._row(result, "smith").score)

    def test_hp_safety_floor_prevents_harmful_special(self):
        result = self.policy.recommend(_request(
            [
                _candidate("harm", "special", [{
                    "kind": "hp_delta",
                    "amount": -30,
                    "source_code": "catalog:campfire_action",
                }]),
                _candidate("leave", "leave"),
            ],
            world=_world(hp=35, route=_route("ELITE")),
        ))
        self.assertEqual(result.recommended_candidate_id, "leave")
        harmful = next(
            row for row in result.candidates if row.candidate_id == "harm"
        )
        self.assertIsNone(harmful.score)
        self.assertIsNone(harmful.rank)

    def test_unknown_action_id_fails_closed(self):
        result = self.policy.recommend(_request([
            _candidate("dig", "unverified_action"),
            _candidate("leave", "leave"),
        ]))
        self.assertEqual(result.status, "uncertain")
        self.assertTrue(any(
            gap.startswith("campfire:effects_invalid")
            for gap in result.data_gaps
        ))

    def test_same_input_is_deterministic(self):
        request = _request([
            _candidate("rest", "rest", _heal(20)),
            _candidate("smith", "smith"),
        ])
        first = self.policy.recommend(request).as_dict()
        second = self.policy.recommend(request).as_dict()
        self.assertEqual(first, second)

    def _rest_or_smith(self, hp, *, heal=24, route=None, extra_card=None, mode="balanced"):
        world = _world(hp=hp, route=route, route_mode=mode)
        if extra_card is not None:
            deck = [*(entry.as_dict() for entry in world.deck), extra_card]
            world = _world(hp=hp, route=route, route_mode=mode, deck=deck)
        policy = self.contextual_policy if route is not None else self.policy
        return policy.recommend(_request(
            [
                _candidate("rest", "rest", _heal(heal)),
                _candidate("smith", "smith"),
            ],
            world=world,
        ))

    @staticmethod
    def _row(result, candidate_id):
        return next(
            row for row in result.candidates
            if row.candidate_id == candidate_id
        )

    def _messages(self, result, candidate_id):
        return " ".join(item["message"] for item in self._row(result, candidate_id).factors)

    def _rest_lead(self, result):
        return self._row(result, "rest").score - self._row(result, "smith").score

    def test_mid_hp_compares_contextual_strong_and_weak_upgrades(self):
        route = _route("MONSTER", "CAMPFIRE")
        strong = self._rest_or_smith(46, route=route, extra_card={"card": "BODY_SLAM"})
        weak = self._rest_or_smith(46, route=route, extra_card={"card": "SHRUG_IT_OFF", "upgrades": 1})
        self.assertEqual(strong.recommended_candidate_id, "smith")
        self.assertEqual(weak.recommended_candidate_id, "rest")
        self.assertEqual(self._row(strong, "rest").score, self._row(weak, "rest").score)
        self.assertGreater(self._row(strong, "smith").score, self._row(weak, "smith").score)
        for action in ("rest", "smith"):
            reasons = self._messages(strong, action)
            for phrase in ("57.5%", "有效回血 24 点", "未见精英或首领", "全身撞击", "锻造更划算"):
                self.assertIn(phrase, reasons)
            self.assertNotIn("BODY_SLAM", reasons)
            self.assertIn("打击", self._messages(weak, action))
            self.assertIn("休息更稳", self._messages(weak, action))

    def test_mid_hp_flips_with_elite_or_boss_and_responds_to_distance(self):
        routes = (
            _route("MONSTER", "CAMPFIRE", "ELITE"),
            _route("MONSTER", "ELITE", "CAMPFIRE"),
            _route("ELITE", "CAMPFIRE", explicit_next=False),
            _route(),
        )
        results = [
            self._rest_or_smith(46, route=route, extra_card={"card": "BODY_SLAM"})
            for route in routes
        ]
        rest_scores = [self._row(result, "rest").score for result in results]
        self.assertEqual(rest_scores, sorted(set(rest_scores)))
        self.assertEqual(results[0].recommended_candidate_id, "smith")
        self.assertIn("未见精英或首领", self._messages(results[0], "rest"))
        self.assertIn("2 步内的精英", self._messages(results[1], "rest"))
        self.assertEqual(results[2].recommended_candidate_id, "rest")
        self.assertEqual(results[3].recommended_candidate_id, "rest")
        self.assertIn("1 步内的首领", self._messages(results[3], "smith"))

    def test_only_connected_branches_count_as_threats(self):
        route = _route("MONSTER", "CAMPFIRE", explicit_next=False)
        route["nodes"].append({"node_id": "elite", "kind": "ELITE", "row": 1, "edges": ["2"]})
        disconnected = self._rest_or_smith(46, route=route)
        route["nodes"][0]["edges"].append("elite")
        connected = self._rest_or_smith(46, route=route)
        self.assertIn("未见精英或首领", self._messages(disconnected, "rest"))
        self.assertIn("1 步内的精英", self._messages(connected, "rest"))
        self.assertGreater(self._row(connected, "rest").score, self._row(disconnected, "rest").score)

    def test_invalid_map_uses_neutral_health_and_static_upgrade(self):
        route = _route("ELITE")
        route["nodes"][1]["edges"] = ["0"]
        result = self._rest_or_smith(46, route=route)
        fallback = self._rest_or_smith(46)
        self.assertEqual([row.score for row in result.candidates], [row.score for row in fallback.candidates])
        self.assertIn("按中性压力估值", self._messages(result, "rest"))
        self.assertIn("升级收益来自已知静态效果", self._messages(result, "smith"))

    def test_mid_hp_route_modes_flip_in_order(self):
        route = _route("MONSTER", "CAMPFIRE")
        results = [
            self._rest_or_smith(46, route=route, extra_card={"card": "ANGER"}, mode=mode)
            for mode in ("growth", "balanced", "survival")
        ]
        leads = [self._rest_lead(result) for result in results]
        self.assertEqual(leads, sorted(set(leads)))
        self.assertEqual(results[0].recommended_candidate_id, "smith")
        self.assertEqual(results[2].recommended_candidate_id, "rest")
        self.assertIn("激进成长", self._messages(results[0], "smith"))
        self.assertIn("稳健生存", self._messages(results[2], "rest"))

    def test_more_effective_heal_changes_order_at_the_same_hp(self):
        small = self._rest_or_smith(48, heal=2)
        large = self._rest_or_smith(48, heal=24)
        self.assertEqual(small.recommended_candidate_id, "smith")
        self.assertEqual(large.recommended_candidate_id, "rest")
        self.assertIn("按中性压力估值", self._messages(large, "rest"))
        self.assertIn("升级收益来自已知静态效果", self._messages(large, "smith"))

    def test_near_full_hp_prefers_contextual_upgrade(self):
        result = self._rest_or_smith(79, route=_route(), extra_card={"card": "BODY_SLAM"})
        self.assertEqual(result.recommended_candidate_id, "smith")
        self.assertLess(self._row(result, "rest").score, 50.2)
        self.assertIn("有效回血 1 点", self._messages(result, "smith"))

    def test_later_act_and_local_survival_preference_raise_recovery(self):
        candidates = [_candidate("rest", "rest", _heal(24))]
        route = _route()
        results = [
            self.policy.recommend(_request(candidates, world=_world(hp=46, route=route, act=act)))
            for act in (1, 2, 3)
        ]
        scores = [self._row(result, "rest").score for result in results]
        self.assertEqual(scores, sorted(set(scores)))
        survival = CampfirePolicy(self.repository, ScoringPreferences(survival=1.25))
        result = survival.recommend(_request(candidates, world=_world(hp=46, route=route)))
        self.assertGreater(self._row(result, "rest").score, scores[0])

    def test_missing_chinese_name_uses_chinese_placeholder(self):
        with patch.object(self.policy.fitness_policy, "_card_name", return_value="STRIKE_IRONCLAD"):
            result = self._rest_or_smith(75)
        for action in ("rest", "smith"):
            reasons = self._messages(result, action)
            self.assertIn("中文名缺失", reasons)
            self.assertNotIn("STRIKE_IRONCLAD", reasons)

    def test_unknown_hp_is_a_disclosed_gap(self):
        result = self._rest_or_smith(None)
        self.assertEqual(result.status, "uncertain")
        self.assertIsNone(result.recommended_candidate_id)
        self.assertIn("campfire_rule:hp_missing", result.data_gaps)
        for row in result.candidates:
            self.assertIsNone(row.score)
            self.assertIn("campfire_rule:hp_missing", row.data_gaps)

    def test_historical_rest_rule_parameters_reject_invalid_values(self):
        valid = self.repository.mechanic_constant(REST_RULE_KEY)
        cases = {
            "missing": (None, "campfire_rule:parameters_missing"),
            "other version": (
                {**valid, "version": "campfire-rest-rule-v0"},
                "campfire_rule:parameters_unsupported_version",
            ),
            "no threshold": (
                {k: v for k, v in valid.items() if k != "heal_below_hp_ratio"},
                "campfire_rule:parameter_missing:heal_below_hp_ratio",
            ),
            "threshold as percent": (
                {**valid, "heal_below_hp_ratio": 60},
                "campfire_rule:parameter_invalid:heal_below_hp_ratio",
            ),
            "threshold not a number": (
                {**valid, "heal_below_hp_ratio": True},
                "campfire_rule:parameter_invalid:heal_below_hp_ratio",
            ),
            "no margin": (
                {k: v for k, v in valid.items() if k != "rule_margin"},
                "campfire_rule:parameter_missing:rule_margin",
            ),
            "zero margin": (
                {**valid, "rule_margin": 0},
                "campfire_rule:parameter_invalid:rule_margin",
            ),
        }
        for name, (params, gap) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(rest_rule_parameter_gaps(params), (gap,))

    def test_shipped_rest_rule_parameters_are_valid(self):
        with open(DEFAULT_GUIDE_PARAMETERS_PATH, encoding="utf-8") as stream:
            shipped = json.load(stream)[REST_RULE_KEY]
        self.assertEqual(rest_rule_parameter_gaps(shipped), ())

    def test_rule_does_not_push_an_upgrade_without_gain(self):
        original = self.repository.find_card("BASH")
        card = {**original, "cost": 2, "upgrade": {"cost": "+1"}}
        with patch.object(self.repository, "find_card", return_value=card):
            result = self.policy.recommend(_request(
                [
                    _candidate("rest", "rest", _heal(1)),
                    _candidate("smith", "smith"),
                ],
                world=_world(hp=79, deck=[{"card": "BASH"}]),
            ))
        self.assertEqual(result.recommended_candidate_id, "rest")
        self.assertIn("升级暂无正收益", self._messages(result, "smith"))

    def test_no_recommendation_when_heal_and_upgrade_have_zero_gain(self):
        original = self.repository.find_card("BASH")
        card = {**original, "cost": 2, "upgrade": {"cost": "+1"}}
        with patch.object(self.repository, "find_card", return_value=card):
            result = self.policy.recommend(_request(
                [_candidate("smith", "smith"), _candidate("rest", "rest", _heal(0))],
                world=_world(hp=80, deck=[{"card": "BASH"}]),
            ))
        self.assertIsNone(result.recommended_candidate_id)
        self.assertEqual(result.status, "uncertain")
        self.assertEqual([row.score for row in result.candidates], [50.0, 50.0])

    def test_static_upgrade_fallback_discloses_gap_for_defect_and_fool(self):
        for character, deck in (
            ("DEFECT", [{"card": "STRIKE_DEFECT", "count": 4}, {"card": "DEFEND_DEFECT", "count": 4}, {"card": "ZAP", "count": 1}]),
            ("FOOL", [{"card": "STRIKE_FOOL", "count": 4}, {"card": "DEFEND_FOOL", "count": 4}, {"card": "FOOLISH_SHOT", "count": 1}]),
        ):
            with self.subTest(character=character):
                world = WorldState.create(
                    run_id=f"campfire-{character.lower()}",
                    sequence=4,
                    route_mode="balanced",
                    state={
                        "character": character,
                        "act": 1,
                        "floor": 7,
                        "hp": 75,
                        "max_hp": 80,
                        "gold": 99,
                        "energy": 3,
                        "deck": deck,
                        "relics": [],
                        "potions": [],
                        "max_potion_slots": 3,
                    },
                    map_context=None,
                )
                result = self.contextual_policy.recommend(_request(
                    [_candidate("rest", "rest", _heal(24)), _candidate("smith", "smith")],
                    world=world,
                ))
                smith = self._row(result, "smith")
                self.assertIsNotNone(smith.score)
                self.assertEqual(result.confidence, "low")
                self.assertIn("deck_edit:upgrade_static_fallback", result.data_gaps)
                self.assertIn("deck_edit:upgrade_static_fallback", smith.data_gaps)
                self.assertTrue(any(g in smith.data_gaps for g in ("route_context_missing", "situation_needs_unavailable")))
                self.assertIn("缺少局面信息，仅按静态效果估算升级收益", self._messages(result, "smith"))


if __name__ == "__main__":
    unittest.main()
