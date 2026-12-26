import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from advisor.decision_core import DecisionCandidate, DecisionRequest, PolicyRegistry
from advisor.golden_set import load_golden_set, world_request
from advisor.neow import NEOW_BLESSING, NeowPolicy
from realtime.processor import RealtimeEventProcessor, RealtimeEventValidationError
from realtime.protocol import GameStateEvent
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


def option(index, relic, *, key=None, eligible=True):
    key = key or relic
    return DecisionCandidate.create(
        f"{index}:{key}",
        {"candidate_kind": "neow_blessing", "entity_id": relic, "blessing_id": key,
         "stage_id": "INITIAL", "option_id": key, "effects": []},
        label=key, display_index=index, eligible=eligible,
    )


class NeowPolicyTests(unittest.TestCase):
    """Neow / ancient relic choices on the real release database (TASK-027)."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        release = Path(cls.temporary.name) / "release.db"
        build_release_database(release, ROOT / "data" / "knowledge.json", ROOT / "data" / "community_scores.json")
        cls.repository = RelationalRepository(str(release))
        cls.policy = NeowPolicy(cls.repository)
        cls.view = next(s for s in load_golden_set() if s["id"] == "ironclad-f15-pommel-havoc-unrelenting")["scoring_view"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def request(self, candidates, *, gold=99, hp=80, decision="neow:run:1", relics=None, capture_warnings=None):
        view = copy.deepcopy(self.view)
        owned_relics = list(relics) if relics is not None else ["BURNING_BLOOD"]
        view["state"].update(
            deck=STARTER,
            gold=gold,
            hp=hp,
            max_hp=80,
            relics=owned_relics,
            relic_states=[
                {"relic": r, "display_amount": None, "stack_count": 1, "status": "NORMAL"}
                for r in owned_relics
            ],
            potions=[],
            capture_warnings=list(capture_warnings or ()),
        )
        return DecisionRequest.create(
            decision_id=decision, decision_type=NEOW_BLESSING, world=world_request(view).world,
            candidates=candidates,
        )

    @staticmethod
    def row(result, candidate_id):
        return next(c for c in result.candidates if c.candidate_id == candidate_id)

    def test_relic_options_are_scored_from_their_pickup_effects(self):
        result = PolicyRegistry([self.policy]).recommend(self.request([
            option(0, "GOLDEN_PEARL"), option(1, "PRECISE_SCISSORS"), option(2, "NUTRITIOUS_OYSTER"),
        ]))
        self.assertEqual(result.status, "recommend")
        codes = {c.candidate_id: [f["code"] for f in c.factors] for c in result.candidates}
        self.assertIn("resource:gold", codes["0:GOLDEN_PEARL"])
        self.assertIn("resource:max_hp", codes["2:NUTRITIOUS_OYSTER"])
        scissors = self.row(result, "1:PRECISE_SCISSORS")
        deck = next(f for f in scissors.factors if f["code"] == "relic_choice:deck")
        self.assertIn("移除", deck["message"])
        for row in result.candidates:
            self.assertIsNotNone(row.score)
            self.assertTrue(0 <= row.score <= 100)

    def test_a_relic_that_changes_nothing_in_the_deck_shows_no_deck_change(self):
        result = self.policy.recommend(self.request([option(0, "GOLDEN_PEARL"), option(1, "NUTRITIOUS_OYSTER")]))
        deck = [f for f in self.row(result, "0:GOLDEN_PEARL").factors if f["code"] == "relic_choice:deck"]
        self.assertTrue(not deck or abs(deck[0]["delta"]) < 1e-6)

    def test_gold_is_worth_less_when_already_rich(self):
        poor = self.policy.recommend(self.request([option(0, "GOLDEN_PEARL"), option(1, "NUTRITIOUS_OYSTER")], gold=0))
        rich = self.policy.recommend(self.request([option(0, "GOLDEN_PEARL"), option(1, "NUTRITIOUS_OYSTER")], gold=900))

        def gold_points(result):
            return next(f["delta"] for f in self.row(result, "0:GOLDEN_PEARL").factors if f["code"] == "resource:gold")
        self.assertGreater(gold_points(poor), gold_points(rich))

    def test_options_without_a_relic_or_a_fact_fail_closed(self):
        no_relic = DecisionCandidate.create(
            "x", {"candidate_kind": "neow_blessing", "blessing_id": "X", "stage_id": "INITIAL",
                  "option_id": "X", "effects": []}, label="X",
        )
        result = self.policy.recommend(self.request([option(0, "GOLDEN_PEARL"), no_relic]))
        self.assertEqual(result.status, "uncertain")
        self.assertIn("neow:relic_id_missing", result.data_gaps)
        unknown = self.policy.recommend(self.request([option(0, "GOLDEN_PEARL"), option(1, "NOT_A_RELIC")]))
        self.assertEqual(unknown.status, "uncertain")
        self.assertIn("relic_fact_missing:NOT_A_RELIC", unknown.data_gaps)

    def test_an_ineligible_option_does_not_block(self):
        result = self.policy.recommend(self.request([
            option(0, "GOLDEN_PEARL"), option(1, "NOT_A_RELIC", eligible=False),
        ]))
        self.assertEqual(result.recommended_candidate_id, "0:GOLDEN_PEARL")

    def test_sea_glass_reads_its_character_from_the_option_key(self):
        result = self.policy.recommend(self.request([option(0, "SEA_GLASS", key="SILENT"), option(1, "GOLDEN_PEARL")]))
        sea = self.row(result, "0:SILENT")
        self.assertIsNotNone(sea.score)
        self.assertFalse([g for g in sea.data_gaps if "add_card:pool" in g])

    def test_the_same_choice_gives_the_same_answer(self):
        candidates = [option(0, "NEW_LEAF"), option(1, "ARCANE_SCROLL"), option(2, "LEAD_PAPERWEIGHT")]
        first = self.policy.recommend(self.request(candidates)).as_dict()
        second = self.policy.recommend(self.request(candidates)).as_dict()
        self.assertEqual(first, second)

    def test_another_decision_type_is_refused(self):
        request = self.request([option(0, "GOLDEN_PEARL")])
        with self.assertRaises(ValueError):
            self.policy.recommend(DecisionRequest.create(
                decision_id="x", decision_type="card_reward", world=request.world, candidates=request.candidates,
            ))

    def test_confidence_downgrades_to_low_on_capture_warning_pen_nib_and_missing_relic(self):
        clean = self.policy.recommend(self.request([
            option(0, "GOLDEN_PEARL"), option(1, "NUTRITIOUS_OYSTER"),
        ]))
        self.assertEqual(clean.confidence, "medium")

        with_warning = self.policy.recommend(self.request(
            [option(0, "GOLDEN_PEARL"), option(1, "NUTRITIOUS_OYSTER")],
            capture_warnings=["relic_state_missing"],
        ))
        self.assertEqual(with_warning.confidence, "low")
        self.assertIn("capture_warning:relic_state_missing", with_warning.data_gaps)

        # Owned counter-relic disclosure keeps its data_gap without degrading unrelated offers to low.
        owned_pen_nib = self.policy.recommend(self.request(
            [option(0, "GOLDEN_PEARL"), option(1, "NUTRITIOUS_OYSTER")],
            relics=["BURNING_BLOOD", "PEN_NIB"],
        ))
        self.assertEqual(owned_pen_nib.confidence, "medium")
        self.assertTrue(any("PEN_NIB" in g for g in owned_pen_nib.data_gaps))

        close_pen_nib = self.policy.recommend(self.request([
            option(0, "PEN_NIB"), option(1, "NUTRITIOUS_OYSTER"),
        ]))
        self.assertEqual(close_pen_nib.confidence, "low")
        self.assertTrue(any("PEN_NIB" in g for g in close_pen_nib.data_gaps))

        owned_missing_relic = self.policy.recommend(self.request(
            [option(0, "GOLDEN_PEARL"), option(1, "NUTRITIOUS_OYSTER")],
            relics=["BURNING_BLOOD", "NOT_A_RELIC"],
        ))
        self.assertEqual(owned_missing_relic.confidence, "low")
        self.assertIn("relic_fact_missing:NOT_A_RELIC", owned_missing_relic.data_gaps)

        offered_missing_relic = self.policy.recommend(self.request([
            option(0, "GOLDEN_PEARL"), option(1, "NOT_A_RELIC"),
        ]))
        self.assertEqual(offered_missing_relic.status, "uncertain")
        self.assertEqual(offered_missing_relic.confidence, "low")


SCISSORS_ID = "event:PRECISE_SCISSORS_TEST"


def scissors_candidate(**payload_extra):
    # Shape emitted by EventDecisionObserver/VerifiedEventEffectReader for an
    # AncientEventModel option whose EventOption.Relic is PreciseScissors.
    return {
        "candidate_id": SCISSORS_ID,
        "kind": "neow_blessing",
        "entity_id": "PRECISE_SCISSORS",
        "label": "精密剪刀",
        "eligible": True,
        "unavailable_reason": None,
        "costs": [],
        "payload": {
            "blessing_id": "PRECISE_SCISSORS",
            "stage_id": "PAGE_0123456789ABCDEF",
            "option_id": "PRECISE_SCISSORS",
            "effects": [{
                "kind": "remove_card", "amount": 1, "min_amount": None, "max_amount": None,
                "entity_type": "cards", "entity_id": None, "target_mode": "choose",
                "certainty": "exact", "source_code": "game_api:precise_scissors_remove",
                "child_decision_type": None,
            }],
            **payload_extra,
        },
    }


class PreciseScissorsChildDecisionTests(unittest.TestCase):
    """PRECISE_SCISSORS ancient option links to an exact deck_edit/remove child (TASK-032 P1-5)."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.repository = RelationalRepository(os.path.join(cls.temporary.name, "scissors.db"))
        cls.repository.sync_catalog(ROOT / "data" / "knowledge.json")
        cls.base = json.loads((ROOT / "protocol" / "state-event.example.json").read_text(encoding="utf-8"))
        cls.schema = Draft202012Validator(
            json.loads((ROOT / "protocol" / "state-event.schema.json").read_text(encoding="utf-8"))
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def event(self, event_type, candidates, *, sequence, source, parent=None, decision_id):
        payload = copy.deepcopy(self.base)
        payload.update({
            "event_id": f"scissors-run:{event_type}:{sequence}",
            "event_type": event_type,
            "run_id": "scissors-run",
            "decision_id": decision_id,
            "sequence": sequence,
            "state_revision": sequence,
            "options": [],
            "candidates": candidates,
            "decision_parent": parent,
            "map_context": None,
            "decision": {"can_skip": False, "can_reroll": False, "reward_source": source},
        })
        return GameStateEvent.model_validate(payload)

    def close(self, processor, parent_event, selected):
        closed = parent_event.model_dump(mode="json")
        sequence = parent_event.sequence + 1
        closed.update({
            "event_id": f"{parent_event.run_id}:decision_closed:{sequence}",
            "event_type": "decision_closed", "sequence": sequence, "state_revision": sequence,
            "decision": None, "candidates": [], "decision_parent": None,
            "parent_event_id": parent_event.event_id,
            "outcome": {"kind": "selected", "selected_candidate_id": selected,
                        "selected_card": None, "selected_option_index": None},
        })
        return processor.process(GameStateEvent.model_validate(closed))

    def test_exact_remove_choose_one_passes_strict_protocol(self):
        parent = self.event("neow_choice", [scissors_candidate()], sequence=1, source="NEOW",
                            decision_id="scissors:neow")
        self.assertEqual(list(self.schema.iter_errors(parent.model_dump(mode="json"))), [])
        effect = parent.candidates[0].payload.effects[0]
        self.assertEqual((effect.kind, effect.target_mode, effect.amount, effect.certainty),
                         ("remove_card", "choose", 1, "exact"))
        self.assertIsNone(parent.candidates[0].payload.deck_edit_targets)

    def test_neow_blessing_still_rejects_deck_edit_targets(self):
        targets = {"operation": "remove", "source_code": "game_api:test",
                   "targets": [{"target_id": "deck:0", "card": "STRIKE_IRONCLAD", "upgrades": 0}]}
        with self.assertRaisesRegex(ValidationError, "deck_edit_targets"):
            self.event("neow_choice", [scissors_candidate(deck_edit_targets=targets)], sequence=1,
                       source="NEOW", decision_id="scissors:neow")

    def test_selecting_scissors_expects_and_accepts_a_remove_deck_edit_child(self):
        processor = RealtimeEventProcessor(self.repository)
        parent = self.event("neow_choice", [scissors_candidate()], sequence=1, source="NEOW",
                            decision_id="scissors:neow")
        processor.process(parent)
        close = self.close(processor, parent, SCISSORS_ID)
        expectation = close["child_expectation"]
        self.assertEqual(expectation["child_decision_type"], "deck_edit")
        self.assertEqual(expectation["operation"], "remove")
        self.assertEqual(expectation["source_type"], "neow_choice")
        parent_context = {
            "decision_id": "scissors:neow",
            "candidate_id": SCISSORS_ID,
            "source_type": "neow_choice",
            "source_id": "SOURCE_" + hashlib.sha256(SCISSORS_ID.encode("utf-8")).hexdigest()[:24].upper(),
        }
        child = self.event("deck_edit", [{
            "candidate_id": "remove:STRIKE_IRONCLAD", "kind": "deck_edit", "entity_id": "STRIKE_IRONCLAD",
            "label": "打击", "eligible": True, "unavailable_reason": None, "costs": [],
            "payload": {"operation": "remove", "upgrades": 0, "target_candidate_ids": []},
        }], sequence=3, source="DECK_EDIT", parent=parent_context, decision_id="scissors:deck_edit")
        self.assertEqual(processor.process(child)["status"], "processed")

    def test_selecting_scissors_rejects_non_remove_deck_edit_child(self):
        processor = RealtimeEventProcessor(self.repository)
        parent = self.event("neow_choice", [scissors_candidate()], sequence=1, source="NEOW",
                            decision_id="scissors:neow")
        processor.process(parent)
        self.close(processor, parent, SCISSORS_ID)
        parent_context = {
            "decision_id": "scissors:neow",
            "candidate_id": SCISSORS_ID,
            "source_type": "neow_choice",
            "source_id": "SOURCE_" + hashlib.sha256(SCISSORS_ID.encode("utf-8")).hexdigest()[:24].upper(),
        }
        wrong_child = self.event("deck_edit", [{
            "candidate_id": "upgrade:STRIKE_IRONCLAD", "kind": "deck_edit", "entity_id": "STRIKE_IRONCLAD",
            "label": "打击", "eligible": True, "unavailable_reason": None, "costs": [],
            "payload": {"operation": "upgrade", "upgrades": 0, "target_candidate_ids": []},
        }], sequence=3, source="DECK_EDIT", parent=parent_context, decision_id="scissors:deck_edit_bad")
        with self.assertRaisesRegex(RealtimeEventValidationError, "operation does not match parent expectation"):
            processor.process(wrong_child)


if __name__ == "__main__":
    unittest.main()
