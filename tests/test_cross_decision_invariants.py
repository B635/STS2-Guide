"""Cross-decision invariant and quality-gate test suite (TASK-032 Wave 2B).

All tests build a fresh temporary release database from tracked ``data/`` files
so the suite is self-contained on clean CI runners and never depends on local
gitignored build artifacts.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from advisor.campfire import CAMPFIRE_ACTION, CampfirePolicy
from advisor.deck_edit import DECK_EDIT, DeckEditPolicy
from advisor.deck_fitness import DeckFitnessPolicy, PARAMETERS_KEY
from advisor.deck_mechanics import (
    ORB_TYPES,
    Situation,
    _Engine,
    card_profile,
    deck_capabilities,
    relic_profile,
)
from advisor.decision_core import (
    DecisionCandidate,
    DecisionRequest,
    ROUTE_CHOICE,
    ROUTE_MODE_BALANCED,
    ROUTE_MODE_GROWTH,
    ROUTE_MODE_SURVIVAL,
    WorldState,
)
from advisor.event_policy import EVENT_OPTION, EventPolicy
from advisor.golden_set import card_reward_request, load_golden_set
from advisor.merchant import MERCHANT_CHOICE, MerchantPolicy
from advisor.route import RoutePolicy
from review import html_report
from review.engine import Engine
from review.run_review import is_grade_a_allowed_shared_gap, review_file
from storage.release_database import build_release_database


ROOT = Path(__file__).resolve().parents[1]
STRATIFIED_BENCH_PATH = ROOT / "data" / "card_reward_stratified_bench.json"
DEV_RUNS_DIR = ROOT / "coach" / "eval" / "runs" / "dev"
# Representative dev runs covering Grade A, Grade B, Grade C, and shops (including a Grade C shop).
DEV_REVIEW_RUNS = (
    "1773034032.run",
    "1773317604.run",
    "1774030566.run",
)

# Card-reward-only or pickup-modifier relics excluded when pairing free rewards with shops.
CARD_REWARD_EXCLUDED_RELICS = frozenset({
    "SINGING_BOWL",
    "PRAYER_WHEEL",
    "QUESTION_CARD",
    "FROZEN_EGG",
    "MOLTEN_EGG",
    "TOXIC_EGG",
    "BING_BONG",
    "FRESNEL_LENS",
})

ALL_SIX_CHARACTERS = (
    ("IRONCLAD", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH"),
    ("SILENT", "STRIKE_SILENT", "DEFEND_SILENT", "NEUTRALIZE"),
    ("DEFECT", "STRIKE_DEFECT", "DEFEND_DEFECT", "ZAP"),
    ("REGENT", "STRIKE_REGENT", "DEFEND_REGENT", "FALLING_STAR"),
    ("NECROBINDER", "STRIKE_NECROBINDER", "DEFEND_NECROBINDER", "BODYGUARD"),
    ("FOOL", "STRIKE_FOOL", "DEFEND_FOOL", "FOOLISH_SHOT"),
)

_SHARED: dict[str, object] = {}


def setUpModule() -> None:
    tempdir = tempfile.TemporaryDirectory()
    db_path = Path(tempdir.name) / "release.db"
    build_release_database(
        db_path,
        ROOT / "data" / "knowledge.json",
        ROOT / "data" / "community_scores.json",
    )
    engine = Engine(db_path)
    repo = engine.repository
    fitness = engine.deck_fitness
    _SHARED.update(
        tempdir=tempdir,
        db_path=db_path,
        engine=engine,
        repo=repo,
        fitness=fitness,
        merchant=MerchantPolicy(repo, fitness_policy=fitness),
        campfire=CampfirePolicy(repo, fitness_policy=fitness),
        event=EventPolicy(repo, fitness_policy=fitness),
        deck_edit=DeckEditPolicy(repo, fitness_policy=fitness),
        route=RoutePolicy(repo),
        params=repo.mechanic_constant(PARAMETERS_KEY),
        orbs={orb: repo.find_assembly_fact("orbs", orb) for orb in ORB_TYPES.values()},
    )


def tearDownModule() -> None:
    tempdir = _SHARED.get("tempdir")
    _SHARED.clear()
    if tempdir is not None:
        tempdir.cleanup()


def _deck_entry(card_id: str, count: int = 1, upgrades: int = 0) -> dict:
    return {
        "card": card_id,
        "count": count,
        "upgrades": upgrades,
        "enchantment": None,
        "enchantment_amount": None,
        "affliction": None,
        "affliction_amount": None,
    }


def _merchant_offer(
    candidate_id: str,
    offer_kind: str,
    *,
    entity_id: str | None = None,
    upgrades: int = 0,
    price: int | None = None,
    **modifiers,
) -> DecisionCandidate:
    if offer_kind == "leave":
        return DecisionCandidate.create(
            candidate_id, {"candidate_kind": "leave", "costs": []}, label=candidate_id,
        )
    payload: dict = {
        "candidate_kind": "merchant_offer",
        "offer_kind": offer_kind,
        "is_stocked": True,
        "costs": [{"kind": "gold", "amount": price, "resource_id": None}] if price is not None else [],
    }
    if entity_id is not None:
        payload["entity_id"] = entity_id
    if offer_kind == "card":
        payload["upgrades"] = upgrades
        payload.update(modifiers)
    return DecisionCandidate.create(candidate_id, payload, label=candidate_id)


def _standard_map_context(*, boss_id: str = "QUEEN_BOSS") -> dict:
    nodes = [
        {"node_id": "0:0", "row": 0, "col": 1, "kind": "MONSTER", "edges": ["1:0", "1:2"]},
        {"node_id": "1:0", "row": 1, "col": 0, "kind": "EVENT", "edges": ["2:0"]},
        {"node_id": "2:0", "row": 2, "col": 0, "kind": "CAMPFIRE", "edges": ["3:1"]},
        {"node_id": "1:2", "row": 1, "col": 2, "kind": "ELITE", "edges": ["2:2"]},
        {"node_id": "2:2", "row": 2, "col": 2, "kind": "SHOP", "edges": ["3:1"]},
        {"node_id": "3:1", "row": 3, "col": 1, "kind": "BOSS", "edges": []},
    ]
    return {
        "origin_node_id": "0:0",
        "nodes": nodes,
        "available_next_node_ids": ["1:0", "1:2"],
        "boss_node_ids": ["3:1"],
        "boss_encounter_ids": [boss_id],
        "node_count": len(nodes),
    }


def _upgrade_targets_from_deck(deck: list[dict], source_code: str) -> dict:
    targets = []
    idx = 0
    for entry in deck:
        for _ in range(int(entry.get("count") or 1)):
            targets.append({
                "target_id": f"upgrade:{idx}:{entry['card']}:{entry.get('upgrades', 0)}",
                "card": entry["card"],
                "upgrades": int(entry.get("upgrades") or 0),
            })
            idx += 1
    return {
        "operation": "upgrade",
        "source_code": source_code,
        "targets": targets,
    }


def _sample_stratified_paired_worlds(situations: list[dict], target_count: int = 45) -> list[dict]:
    """Deterministically sample >= 40 worlds spanning all 5 characters and Acts 1-3."""
    buckets: dict[tuple[str, int], list[dict]] = {}
    for item in situations:
        key = (str(item["character"]).upper(), int(item["act"]))
        buckets.setdefault(key, []).append(item)

    # Prioritize skip-labeled situations within each (character, act) bucket so we
    # maximize the number of free-reward-rejected candidates while covering every stratum.
    for key in buckets:
        buckets[key].sort(key=lambda s: (s.get("decision_type") != "skip", str(s["id"])))

    selected: list[dict] = []
    seen_ids: set[str] = set()
    ordered_keys = sorted(buckets.keys())
    cursor = {k: 0 for k in ordered_keys}
    while len(selected) < target_count:
        progressed = False
        for key in ordered_keys:
            if len(selected) >= target_count:
                break
            idx = cursor[key]
            items = buckets[key]
            if idx < len(items):
                item = items[idx]
                cursor[key] = idx + 1
                if item["id"] not in seen_ids:
                    seen_ids.add(item["id"])
                    selected.append(item)
                    progressed = True
        if not progressed:
            break
    return selected


class CrossDecisionInvariantTests(unittest.TestCase):
    """Five cross-decision invariant gates for TASK-032 Wave 2B."""

    # ------------------------------------------------------------------
    # 1. Reward vs Merchant card-purchase consistency
    # ------------------------------------------------------------------
    def test_reward_vs_merchant_rejected_cards_never_recommended_to_buy(self):
        bench = json.loads(STRATIFIED_BENCH_PATH.read_text(encoding="utf-8"))
        sampled = _sample_stratified_paired_worlds(bench["situations"], target_count=40)
        self.assertGreaterEqual(len(sampled), 40)

        characters_covered = {str(s["character"]).upper() for s in sampled}
        acts_covered = {int(s["act"]) for s in sampled}
        self.assertEqual(
            characters_covered,
            {"IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER"},
        )
        self.assertEqual(acts_covered, {1, 2, 3})

        fitness: DeckFitnessPolicy = _SHARED["fitness"]
        merchant: MerchantPolicy = _SHARED["merchant"]

        skip_worlds_checked = 0
        rejected_candidates_checked = 0
        shop_buys_for_rejected: list[tuple[str, int, str]] = []
        paid_price_acts: set[int] = set()

        with fitness.repository.catalog_session():
            for item in sampled:
                view = copy.deepcopy(item["scoring_view"])
                state = view["state"]
                # Remove card-reward-only / pickup-modifier relics so both policies see the same base deck.
                state["relics"] = [
                    r for r in (state.get("relics") or ())
                    if str(r).upper() not in CARD_REWARD_EXCLUDED_RELICS
                ]
                if isinstance(state.get("relic_states"), list):
                    state["relic_states"] = [
                        rs for rs in state["relic_states"]
                        if str(rs.get("relic") or "").upper() not in CARD_REWARD_EXCLUDED_RELICS
                    ]
                # Guarantee every tested shop price is affordable on the shared WorldState.
                state["gold"] = max(int(state.get("gold") or 0), 250)
                # Strip candidate-level enchantments/afflictions so both sides score plain cards.
                for cand in view.get("candidates") or ():
                    payload = cand.get("payload")
                    if isinstance(payload, dict):
                        payload["enchantment"] = None
                        payload["enchantment_amount"] = None
                        payload["affliction"] = None
                        payload["affliction_amount"] = None

                reward_req = card_reward_request(view)
                reward = fitness.recommend(reward_req)
                rows_by_id = {row.candidate_id: row for row in reward.candidates}
                skip_row = rows_by_id.get("skip")
                if skip_row is None or skip_row.rank is None:
                    continue

                if reward.recommended_candidate_id == "skip":
                    skip_worlds_checked += 1

                cand_by_id = {c.candidate_id: c for c in reward_req.candidates}
                rejected_cards = []
                for row in reward.candidates:
                    if row.candidate_id == "skip" or row.score is None or row.rank is None:
                        continue
                    if row.rank > skip_row.rank:
                        cand = cand_by_id[row.candidate_id]
                        rejected_cards.append((
                            row.candidate_id,
                            str(cand.payload.get("card") or "").upper(),
                            int(cand.payload.get("upgrades") or 0),
                        ))
                if not rejected_cards:
                    continue

                # Price 0 is the sharpest non-negative price bound (zero gold cost);
                # additionally verify positive prices (50G / 75G / 100G) across Acts 1-3.
                act = int(item["act"])
                prices = [0]
                if act not in paid_price_acts:
                    paid_price_acts.add(act)
                    prices.append({1: 50, 2: 75, 3: 100}[act])

                for price in prices:
                    offers = [
                        _merchant_offer(
                            f"buy:{cid}",
                            "card",
                            entity_id=card_id,
                            upgrades=upgrades,
                            price=price,
                        )
                        for cid, card_id, upgrades in rejected_cards
                    ]
                    offers.append(_merchant_offer("leave", "leave"))
                    shop_req = DecisionRequest.create(
                        decision_id=reward_req.decision_id,  # Align lookahead seed exactly.
                        decision_type=MERCHANT_CHOICE,
                        world=reward_req.world,
                        candidates=offers,
                    )
                    shop = merchant.recommend(shop_req)
                    shop_rows = {row.candidate_id: row for row in shop.candidates}
                    leave_row = shop_rows["leave"]
                    if shop.recommended_candidate_id != "leave":
                        shop_buys_for_rejected.append(
                            (item["id"], price, str(shop.recommended_candidate_id))
                        )
                    for cid, _, _ in rejected_cards:
                        buy_row = shop_rows[f"buy:{cid}"]
                        self.assertIsNotNone(buy_row.score, (item["id"], cid, price))
                        self.assertNotEqual(shop.recommended_candidate_id, buy_row.candidate_id, (item["id"], cid, price))
                        self.assertLess(leave_row.rank, buy_row.rank, (item["id"], cid, price))
                        self.assertLessEqual(buy_row.score, leave_row.score, (item["id"], cid, price))
                        price_factor = next(f for f in buy_row.factors if f["code"] == "merchant:price")
                        self.assertLessEqual(price_factor["delta"], 0.0, (item["id"], cid, price))
                        if price > 0 and price_factor["delta"] < -0.05:
                            self.assertLess(buy_row.score, leave_row.score, (item["id"], cid, price))
                        factor_codes = [f["code"] for f in buy_row.factors]
                        self.assertIn("merchant:below_pick_margin", factor_codes, (item["id"], cid, price))
                rejected_candidates_checked += len(rejected_cards)

        self.assertEqual(paid_price_acts, {1, 2, 3})
        self.assertGreaterEqual(skip_worlds_checked, 15)
        self.assertGreaterEqual(rejected_candidates_checked, 60)
        self.assertEqual(shop_buys_for_rejected, [])

    def _paired_card_scores(self, card_id, variants, *, relics=()):
        view = copy.deepcopy(next(
            s["scoring_view"] for s in load_golden_set() if s["id"] == "ironclad-f15-pommel-havoc-unrelenting"
        ))
        view["state"].update(
            gold=0, relics=list(relics),
            deck=[_deck_entry("STRIKE_IRONCLAD", 5), _deck_entry("DEFEND_IRONCLAD", 4), _deck_entry("BASH")],
            relic_states=[{"relic": r, "display_amount": None, "stack_count": 1, "status": "NORMAL"} for r in relics],
        )
        view["candidates"] = [
            dict(view["candidates"][0], candidate_id=key, entity_id=card_id, label=card_id,
                 payload={"card": card_id, "upgrades": 0, **fields})
            for key, fields in variants.items()
        ] + [view["candidates"][-1]]
        request = card_reward_request(view)
        reward = _SHARED["fitness"].recommend(request)
        shop = _SHARED["merchant"].recommend(DecisionRequest.create(
            decision_id=request.decision_id, decision_type=MERCHANT_CHOICE, world=request.world,
            candidates=[
                _merchant_offer(key, "card", entity_id=card_id, price=0, **fields)
                for key, fields in variants.items()
            ] + [_merchant_offer("leave", "leave")],
        ))
        return reward, shop

    def test_free_enchanted_offers_match_reward_delta_after_pickup_upgrade(self):
        for card, egg, enchantment in (
            ("POMMEL_STRIKE", "MOLTEN_EGG", "SHARP"),
            ("SHRUG_IT_OFF", "TOXIC_EGG", "NIMBLE"),
        ):
            with self.subTest(card=card):
                enchanted = {"enchantment": enchantment, "enchantment_amount": 8}
                reward, shop = self._paired_card_scores(card, {
                    "plain": {}, "enchanted": enchanted, "upgraded": dict(enchanted, upgrades=1),
                }, relics=[egg])
                plain, modified, upgraded, skip = reward.candidates
                buy, buy_modified, buy_upgraded, leave = shop.candidates
                self.assertGreater(modified.score, plain.score)
                self.assertGreater(buy_modified.score, buy.score)
                self.assertEqual(modified.score, upgraded.score)
                self.assertEqual(buy_modified.score, buy_upgraded.score)
                # Reward scores round to tenths and include a separate skip margin.
                margin = sum(f["delta"] for f in skip.factors if f["code"] == "deck_fitness:pick_margin")
                self.assertAlmostEqual(buy_modified.score - leave.score, modified.score - skip.score + margin, delta=0.1)
                self.assertAlmostEqual(buy_modified.score - buy.score, modified.score - plain.score, delta=0.1)

    def test_unsupported_shop_modifiers_match_reward_gaps_without_blocking(self):
        _, plain = self._paired_card_scores("TWIN_STRIKE", {"plain": {}})
        self.assertEqual(plain.confidence, "medium")
        for fields, gap in (
            ({"enchantment": "UNKNOWN"}, "enchantment_fact_missing:TWIN_STRIKE"),
            ({"enchantment": "VIGOROUS", "enchantment_amount": 4}, "enchantment_unsupported:TWIN_STRIKE:damage"),
            ({"affliction": "ENTANGLED", "affliction_amount": 2}, "card_instance_modifier_unmodeled:TWIN_STRIKE"),
        ):
            with self.subTest(fields=fields):
                reward, shop = self._paired_card_scores("TWIN_STRIKE", {"modified": fields})
                self.assertEqual(shop.candidates[0].score, plain.candidates[0].score)
                for result in (reward, shop):
                    candidate, baseline = result.candidates
                    self.assertIsNotNone(candidate.score)
                    self.assertIsNotNone(result.recommended_candidate_id)
                    self.assertIn(gap, candidate.data_gaps)
                    self.assertNotIn(gap, baseline.data_gaps)
                    self.assertIn("unmodeled_mechanic", [f["code"] for f in candidate.factors])
                    self.assertEqual(result.confidence, "low")

    # ------------------------------------------------------------------
    # 2. Smith vs Event-Upgrade vs Deck-Edit equivalence across 6 characters
    # ------------------------------------------------------------------
    def test_smith_event_upgrade_and_deck_edit_equivalence_all_six_characters(self):
        campfire: CampfirePolicy = _SHARED["campfire"]
        event: EventPolicy = _SHARED["event"]
        deck_edit: DeckEditPolicy = _SHARED["deck_edit"]
        fitness: DeckFitnessPolicy = _SHARED["fitness"]

        for character, strike_id, defend_id, sig_id in ALL_SIX_CHARACTERS:
            deck = [
                _deck_entry(strike_id, 4, 0),
                _deck_entry(defend_id, 4, 0),
                _deck_entry(sig_id, 1, 0),
            ]
            for contextual, map_context in (
                (True, _standard_map_context()),
                (False, None),
            ):
                with self.subTest(character=character, contextual=contextual):
                    world = WorldState.create(
                        run_id=f"xdec-upgrade-{character.lower()}-{int(contextual)}",
                        sequence=7,
                        route_mode=ROUTE_MODE_BALANCED,
                        state={
                            "character": character,
                            "act": 1,
                            "floor": 6,
                            "hp": 72,
                            "max_hp": 80,
                            "gold": 120,
                            "energy": 3,
                            "deck": deck,
                            "relics": [],
                            "potions": [],
                            "max_potion_slots": 3,
                        },
                        map_context=map_context,
                    )
                    decision_id = f"xdec:upgrade:{character.lower()}:{int(contextual)}"
                    targets = _upgrade_targets_from_deck(deck, "game_api:upgrade_targets")

                    smith_rec = campfire.recommend(DecisionRequest.create(
                        decision_id=decision_id,
                        decision_type=CAMPFIRE_ACTION,
                        world=world,
                        candidates=[
                            DecisionCandidate.create(
                                "smith",
                                {
                                    "candidate_kind": "rest_action",
                                    "action_id": "SMITH",
                                    "costs": [],
                                    "effects": [{
                                        "kind": "upgrade_card",
                                        "amount": 1,
                                        "entity_type": "cards",
                                        "target_mode": "choose",
                                        "certainty": "exact",
                                        "source_code": "game_api:rest_smith_option",
                                    }],
                                    "deck_edit_targets": targets,
                                },
                                label="锻造",
                            ),
                        ],
                    ))
                    event_rec = event.recommend(DecisionRequest.create(
                        decision_id=decision_id,
                        decision_type=EVENT_OPTION,
                        world=world,
                        candidates=[
                            DecisionCandidate.create(
                                "upgrade_opt",
                                {
                                    "candidate_kind": "event_option",
                                    "event_id": "AROMA_OF_CHAOS",
                                    "page_id": "INITIAL",
                                    "option_id": "LET_GO",
                                    "costs": [],
                                    "effects": [{
                                        "kind": "upgrade_card",
                                        "amount": 1,
                                        "entity_type": "cards",
                                        "target_mode": "choose",
                                        "certainty": "exact",
                                        "source_code": "catalog:event_effect_fixture",
                                    }],
                                    "deck_edit_targets": targets,
                                },
                                label="升级一张牌",
                            ),
                            DecisionCandidate.create(
                                "leave", {"candidate_kind": "leave", "costs": []}, label="离开",
                            ),
                        ],
                    ))
                    unique_targets = [
                        (f"deck:{idx}:{cid}", cid)
                        for idx, cid in enumerate((strike_id, defend_id, sig_id))
                    ]
                    edit_rec = deck_edit.recommend(DecisionRequest.create(
                        decision_id=decision_id,
                        decision_type=DECK_EDIT,
                        world=world,
                        candidates=[
                            DecisionCandidate.create(
                                tid,
                                {
                                    "candidate_kind": "deck_edit",
                                    "operation": "upgrade",
                                    "entity_id": cid,
                                    "upgrades": 0,
                                },
                                label=cid,
                            )
                            for tid, cid in unique_targets
                        ],
                    ))

                    smith_row = smith_rec.candidates[0]
                    event_row = next(r for r in event_rec.candidates if r.candidate_id == "upgrade_opt")
                    # In static fallback, DeckEditPolicy leaves recommended_candidate_id=None
                    # whenever any target has upgrade_delta_unknown, while still ranking the
                    # best statically scored target at rank 1 (matching Smith & Event lower bound).
                    edit_best = next(r for r in edit_rec.candidates if r.rank == 1)
                    if all(r.score is not None for r in edit_rec.candidates):
                        self.assertEqual(edit_rec.recommended_candidate_id, edit_best.candidate_id)

                    self.assertIsNotNone(smith_row.score)
                    self.assertIsNotNone(event_row.score)
                    self.assertIsNotNone(edit_best.score)
                    self.assertAlmostEqual(smith_row.score, edit_best.score, places=6)

                    smith_factor = next(f for f in smith_row.factors if f["code"] == "deck_upgrade_opportunity")
                    event_factor = next(f for f in event_row.factors if f["code"] == "deck_upgrade_opportunity")
                    edit_factor = next(f for f in edit_best.factors if f["code"] == "deck_upgrade_opportunity")
                    self.assertAlmostEqual(smith_factor["delta"], edit_factor["delta"], places=6)
                    if contextual:
                        expected_event_delta = max(-25.0, min(25.0, smith_factor["delta"] * 6.0))
                        self.assertAlmostEqual(event_factor["delta"], expected_event_delta, delta=0.001)
                        self.assertAlmostEqual(
                            event_row.score,
                            max(0.0, min(100.0, 50.0 + expected_event_delta)),
                            delta=0.001,
                        )
                    else:
                        self.assertAlmostEqual(smith_row.score, event_row.score, places=6)
                        self.assertAlmostEqual(smith_factor["delta"], event_factor["delta"], places=6)

                    best_card_name = fitness._card_name(edit_best.label)
                    self.assertIn(best_card_name, event_factor["message"])
                    self.assertIn(best_card_name, smith_factor["message"])

                    if not contextual:
                        for label, rec, row in (
                            ("smith", smith_rec, smith_row),
                            ("event", event_rec, event_row),
                            ("deck_edit", edit_rec, edit_best),
                        ):
                            self.assertTrue(rec.data_gaps, label)
                            self.assertIn("deck_edit:upgrade_static_fallback", rec.data_gaps, label)
                            self.assertIn("deck_edit:upgrade_static_fallback", row.data_gaps, label)
                            self.assertEqual(rec.confidence, "low", label)

    # ------------------------------------------------------------------
    # 3. Route resource reachability invariants
    # ------------------------------------------------------------------
    def test_route_unreachable_cards_never_inflate_power_or_flip_safe_route(self):
        route_policy: RoutePolicy = _SHARED["route"]

        def _make_route_request(
            character: str,
            deck: list[dict],
            *,
            relics: tuple[str, ...] = (),
            hp: int = 55,
            max_hp: int = 75,
            gold: int = 120,
            route_mode: str = ROUTE_MODE_BALANCED,
        ) -> DecisionRequest:
            ctx = _standard_map_context()
            nodes = ctx["nodes"]
            world = WorldState.create(
                run_id=f"route-xdec-{character.lower()}-{hp}-{gold}-{route_mode}",
                sequence=1,
                route_mode=route_mode,
                state={
                    "character": character,
                    "act": 1,
                    "floor": 3,
                    "hp": hp,
                    "max_hp": max_hp,
                    "gold": gold,
                    "ascension": 0,
                    "deck": deck,
                    "relics": list(relics),
                    "potions": [],
                },
                map_context=ctx,
            )
            return DecisionRequest.create(
                decision_id=f"route:{character.lower()}:{hp}:{gold}:{route_mode}",
                decision_type=ROUTE_CHOICE,
                world=world,
                candidates=[
                    DecisionCandidate.create("1:0", nodes[1], label="1:0"),  # Safe EVENT -> CAMPFIRE
                    DecisionCandidate.create("1:2", nodes[3], label="1:2"),  # Risky ELITE -> SHOP
                ],
            )

        regent_base = [_deck_entry("STRIKE_REGENT", 4), _deck_entry("DEFEND_REGENT", 4)]
        regent_unreachable = [
            *regent_base,
            _deck_entry("SEVEN_STARS", 1),
            _deck_entry("FALLING_STAR", 1),
        ]
        zero_arrow_base = [_deck_entry("STRIKE_IRONCLAD", 4), _deck_entry("DEFEND_IRONCLAD", 4)]
        zero_arrow_unreachable = [
            *zero_arrow_base,
            _deck_entry("HEAVY_SHOT", 1),
            _deck_entry("FOOLISH_SHOT", 1),
        ]

        cases = [
            ("REGENT", regent_base, regent_unreachable, ()),
            ("REGENT", regent_base, [*regent_base, _deck_entry("SEVEN_STARS", 1)], ("DIVINE_RIGHT",)),
            ("IRONCLAD", zero_arrow_base, zero_arrow_unreachable, ()),
        ]
        safe_route_checked = 0
        for character, base_deck, with_unreachable, relics in cases:
            for hp, gold, mode in (
                (38, 80, ROUTE_MODE_BALANCED),
                (55, 400, ROUTE_MODE_BALANCED),
                (42, 350, ROUTE_MODE_GROWTH),
                (62, 100, ROUTE_MODE_GROWTH),
                (50, 200, ROUTE_MODE_SURVIVAL),
            ):
                with self.subTest(character=character, relics=relics, hp=hp, gold=gold, mode=mode):
                    req_base = _make_route_request(
                        character, base_deck, relics=relics, hp=hp, gold=gold, route_mode=mode,
                    )
                    req_added = _make_route_request(
                        character, with_unreachable, relics=relics, hp=hp, gold=gold, route_mode=mode,
                    )
                    cap_base = route_policy._capabilities(req_base)
                    cap_added = route_policy._capabilities(req_added)
                    self.assertLessEqual(cap_added.immediate_power, cap_base.immediate_power + 1e-9)
                    self.assertLessEqual(cap_added.aoe, cap_base.aoe + 1e-9)
                    self.assertLessEqual(cap_added.growth, cap_base.growth + 1e-9)
                    self.assertLessEqual(cap_added.survival, cap_base.survival + 1e-9)

                    rec_base = route_policy.recommend(req_base)
                    rec_added = route_policy.recommend(req_added)
                    elite_base = next(r for r in rec_base.candidates if r.candidate_id == "1:2")
                    elite_added = next(r for r in rec_added.candidates if r.candidate_id == "1:2")
                    self.assertLessEqual(elite_added.score, elite_base.score + 1e-9)
                    if rec_base.recommended_candidate_id == "1:0":
                        safe_route_checked += 1
                        self.assertEqual(rec_added.recommended_candidate_id, "1:0")

        self.assertGreaterEqual(safe_route_checked, 9)

        # Positive controls: real star supply / arrow slots DO unlock combat capability.
        cap_regent_base = route_policy._capabilities(
            _make_route_request("REGENT", regent_base, relics=("DIVINE_RIGHT",))
        )
        cap_regent_reachable = route_policy._capabilities(
            _make_route_request(
                "REGENT",
                [*regent_base, _deck_entry("SEVEN_STARS", 1), _deck_entry("VENERATE", 2)],
                relics=("DIVINE_RIGHT",),
            )
        )
        self.assertGreater(cap_regent_reachable.immediate_power, cap_regent_base.immediate_power)
        self.assertGreater(cap_regent_reachable.aoe, 0.0)

        cap_fool_base = route_policy._capabilities(_make_route_request("FOOL", zero_arrow_base))
        cap_fool_shot = route_policy._capabilities(_make_route_request("FOOL", zero_arrow_unreachable))
        self.assertGreater(cap_fool_shot.immediate_power, cap_fool_base.immediate_power)

    # ------------------------------------------------------------------
    # 4. Potion & Relic zero-phantom-resource & settlement conservation
    # ------------------------------------------------------------------
    def _run_engine(
        self,
        cards,
        relics=(),
        *,
        turns: float = 6.0,
        orb_slots: float = 3.0,
        arrow_slots: float = 0.0,
    ):
        sit = Situation(
            turns,
            0.0,
            10.0,
            {"MONSTER": 1.0},
            1.0,
            0,
            orb_slots=orb_slots,
            arrow_slots=arrow_slots,
            orbs=_SHARED["orbs"],
        )
        engine = _Engine(list(cards), list(relics), sit, _SHARED["params"])
        caps, gaps = engine.run()
        return engine, caps, gaps

    def test_zero_arrow_shot_triggers_no_poison_and_unsummoned_osty_triggers_no_pet_hit(self):
        repo = _SHARED["repo"]
        shot = card_profile(repo, "FOOLISH_SHOT", 0)[0]
        heavy = card_profile(repo, "HEAVY_SHOT", 0)[0]
        envenom = card_profile(repo, "ENVENOM", 0)[0]
        gremlin_horn = relic_profile(repo, "GREMLIN_HORN")[0]

        # Fool + Silent: 0 arrow slots => shots never fire and never apply Envenom poison or kill triggers.
        for card in (shot, heavy):
            _, base_0, _ = self._run_engine([card], arrow_slots=0.0)
            _, venom_0, _ = self._run_engine([card, envenom], arrow_slots=0.0)
            _, horn_0, _ = self._run_engine([card], [gremlin_horn], arrow_slots=0.0)
            self.assertEqual(base_0["frontload"], 0.0)
            self.assertEqual(venom_0["frontload"], 0.0)
            self.assertEqual(horn_0, base_0)

            _, base_1, _ = self._run_engine([card], arrow_slots=1.0)
            _, venom_1, _ = self._run_engine([card, envenom], arrow_slots=1.0)
            self.assertGreater(venom_1["frontload"], base_1["frontload"])

        # Necrobinder: unsummoned Osty never triggers pet-hit mechanics; summoning enables them.
        poke = card_profile(repo, "POKE", 0)[0]
        power, = envenom.powers
        trigger, = power.mechanics
        pet_power = replace(
            power,
            mechanics=({**trigger, "filter": {**trigger["filter"], "dealer": "owner_or_owner_pet"}},),
        )
        pet_envenom = replace(envenom, powers=(pet_power,))
        phylactery = relic_profile(repo, "BOUND_PHYLACTERY")[0]

        _, no_osty, _ = self._run_engine([poke, pet_envenom])
        self.assertEqual(no_osty["frontload"], 0.0)
        _, with_osty_pet, _ = self._run_engine([poke, pet_envenom], [phylactery])
        _, with_osty_owner, _ = self._run_engine([poke, envenom], [phylactery])
        self.assertGreater(with_osty_pet["frontload"], with_osty_owner["frontload"])

    def test_star_potion_values_stardust_and_zeroes_decks_without_star_spenders(self):
        merchant: MerchantPolicy = _SHARED["merchant"]
        base_deck = [_deck_entry("STRIKE_REGENT", 4), _deck_entry("DEFEND_REGENT", 4)]
        stardust_deck = [*base_deck, _deck_entry("STARDUST", 1)]

        def _potion_delta(deck: list[dict]) -> float:
            world = WorldState.create(
                run_id="xdec-star-potion",
                sequence=5,
                state={
                    "character": "REGENT",
                    "act": 1,
                    "floor": 6,
                    "hp": 60,
                    "max_hp": 75,
                    "gold": 250,
                    "energy": 3,
                    "deck": deck,
                    "relics": [],
                    "potions": [],
                    "max_potion_slots": 3,
                },
                map_context=_standard_map_context(),
            )
            rec = merchant.recommend(DecisionRequest.create(
                decision_id="xdec:star_potion",
                decision_type=MERCHANT_CHOICE,
                world=world,
                candidates=[
                    _merchant_offer("star_pot", "potion", entity_id="STAR_POTION", price=50),
                    _merchant_offer("leave", "leave"),
                ],
            ))
            row = next(r for r in rec.candidates if r.candidate_id == "star_pot")
            return next(f["delta"] for f in row.factors if f["code"] == "merchant:potion")

        self.assertEqual(_potion_delta(base_deck), 0.0)
        self.assertGreater(_potion_delta(stardust_deck), 0.0)

    def test_dualcast_orb_evoke_conservation_under_three_slots_and_cracked_core(self):
        repo = _SHARED["repo"]
        core = relic_profile(repo, "CRACKED_CORE")[0]
        dualcast = card_profile(repo, "DUALCAST", 0)[0]

        frontloads = []
        for copies in (1, 2, 3):
            eng, caps, _ = self._run_engine([dualcast] * copies, [core], turns=6.0, orb_slots=3.0)
            total_evokes = sum(eng.orb_evokes.values()) * 6.0
            self.assertLessEqual(total_evokes, 2.0 + 1e-9, copies)
            self.assertAlmostEqual(total_evokes, 2.0, places=6, msg=f"copies={copies}")
            self.assertAlmostEqual(caps["frontload"], 16.0 / 6.0, places=6, msg=f"copies={copies}")
            frontloads.append(caps["frontload"])
        self.assertAlmostEqual(frontloads[0], frontloads[1], places=6)
        self.assertAlmostEqual(frontloads[1], frontloads[2], places=6)

    def test_sly_flick_flack_and_abrasive_conserve_draw_rate_and_once_per_fight_cap(self):
        repo = _SHARED["repo"]
        ff = card_profile(repo, "FLICK_FLACK", 0)[0]
        surv = card_profile(repo, "SURVIVOR", 0)[0]
        abr = card_profile(repo, "ABRASIVE", 0)[0]

        eng_ff, caps_ff, _ = self._run_engine([ff, surv], turns=6.0)
        self.assertAlmostEqual(caps_ff["frontload"], 7.0, places=6)
        self.assertLessEqual(eng_ff.last_plays[id(ff)], eng_ff.rates[id(ff)] + 1e-9)

        # Shared vs distinct duplicate Sly copies conserve draw rate identically.
        eng_shared, caps_shared, _ = self._run_engine([ff, ff, surv], turns=6.0)
        ff_a, ff_b = card_profile(repo, "FLICK_FLACK", 0)[0], card_profile(repo, "FLICK_FLACK", 0)[0]
        _, caps_sep, _ = self._run_engine([ff_a, ff_b, surv], turns=6.0)
        for axis in caps_shared:
            self.assertAlmostEqual(caps_shared[axis], caps_sep[axis], places=6, msg=axis)
        self.assertLessEqual(eng_shared.last_plays[id(ff)], eng_shared.rates[id(ff)] + 1e-9)

        # Abrasive is once-per-fight: Sly + Survivor cannot exceed 1 total play across the fight.
        self.assertTrue(abr.once_per_fight)
        eng_abr, caps_abr, _ = self._run_engine([abr, surv], turns=6.0)
        self.assertLessEqual(eng_abr.last_plays[id(abr)] * 6.0, 1.0 + 1e-9)
        self.assertLessEqual(eng_abr.last_plays[id(abr)], eng_abr.rates[id(abr)] + 1e-9)
        self.assertAlmostEqual(caps_abr["defense"], 9.0, places=6)

    def test_velvet_choker_duplicate_copies_match_shared_vs_separate_profiles(self):
        repo = _SHARED["repo"]
        choker = relic_profile(repo, "VELVET_CHOKER")[0]

        for card_id, capped_axis in (("FLASH_OF_STEEL", "frontload"), ("FINESSE", "defense")):
            with self.subTest(card_id=card_id):
                shared_profile = card_profile(repo, card_id, 0)[0]
                distinct_profiles = [card_profile(repo, card_id, 0)[0] for _ in range(8)]
                _, shared_caps, _ = self._run_engine([shared_profile] * 8, [choker])
                _, separate_caps, _ = self._run_engine(distinct_profiles, [choker])
                for axis in shared_caps:
                    self.assertAlmostEqual(shared_caps[axis], separate_caps[axis], places=6, msg=axis)
                # 0-cost draw-1 cards exceed 6 plays/turn uncapped, so Velvet Choker strictly caps them.
                _, uncapped_caps, _ = self._run_engine([shared_profile] * 8, ())
                self.assertLess(shared_caps[capped_axis], uncapped_caps[capped_axis])

    # ------------------------------------------------------------------
    # 5. Review Evidence Grade A / B / C invariants on real dev runs
    # ------------------------------------------------------------------
    def test_review_evidence_grade_invariants_across_dev_runs(self):
        engine: Engine = _SHARED["engine"]
        grade_a_total = 0
        grade_b_total = 0
        grade_c_total = 0
        shop_total = 0

        with engine.repository.catalog_session():
            for run_name in DEV_REVIEW_RUNS:
                run_path = DEV_RUNS_DIR / run_name
                self.assertTrue(run_path.is_file(), f"Missing dev run fixture: {run_path}")
                reviewed = review_file(engine, run_path)
                summary = reviewed.summary()
                breakdown = html_report._agreement_breakdown(reviewed)

                tier1_ids = set(summary["tier1"])
                tier2_ids = set(summary["tier2"])
                non_c_judged = 0

                for decision in reviewed.decisions.values():
                    rec = decision.record
                    grade = rec.get("evidence_grade")
                    self.assertIn(grade, ("A", "B", "C"), (run_name, rec["id"]))

                    if grade == "A":
                        grade_a_total += 1
                        substantive = [
                            g for g in (rec.get("shared_gaps") or ())
                            if not is_grade_a_allowed_shared_gap(g)
                        ]
                        self.assertEqual(substantive, [], (run_name, rec["id"], substantive))
                        by_id = {o["id"]: o for o in rec.get("options") or ()}
                        for cid in (rec.get("engine_top"), rec.get("chosen")):
                            if cid in by_id:
                                self.assertTrue(by_id[cid].get("fully_scored", True), (run_name, rec["id"], cid))
                                self.assertEqual(by_id[cid].get("gaps") or [], [], (run_name, rec["id"], cid))
                    elif grade == "B":
                        grade_b_total += 1
                        self.assertNotIn(rec["id"], tier1_ids, (run_name, rec["id"]))
                    else:
                        grade_c_total += 1
                        self.assertIsNone(rec.get("tier"), (run_name, rec["id"]))
                        self.assertIsNone(rec.get("gap"), (run_name, rec["id"]))
                        if "buy_or_leave_agree" in rec:
                            self.assertIsNone(rec["buy_or_leave_agree"], (run_name, rec["id"]))
                        self.assertNotIn(rec["id"], tier1_ids, (run_name, rec["id"]))
                        self.assertNotIn(rec["id"], tier2_ids, (run_name, rec["id"]))

                    if grade != "C" and rec.get("tier") is not None:
                        non_c_judged += 1

                    if rec.get("kind") == "shop":
                        shop_total += 1
                        self.assertIn(grade, ("B", "C"), (run_name, rec["id"]))
                        self.assertNotEqual(rec.get("tier"), 1, (run_name, rec["id"]))
                        self.assertNotIn(rec["id"], tier1_ids, (run_name, rec["id"]))

                # Grade C decisions (including skipped runs) are strictly excluded from judged denominators.
                self.assertEqual(summary["agreement"]["judged"], non_c_judged, run_name)
                self.assertEqual(breakdown["overall"]["judged"], non_c_judged, run_name)
                for skipped_row in reviewed.skipped:
                    grade_c_total += 1
                    self.assertNotIn(skipped_row.get("id"), tier1_ids, (run_name, skipped_row))
                    self.assertNotIn(skipped_row.get("id"), tier2_ids, (run_name, skipped_row))

        # Non-vacuous gate coverage across all three evidence grades and shops.
        self.assertGreater(grade_a_total, 0)
        self.assertGreater(grade_b_total, 0)
        self.assertGreater(grade_c_total, 0)
        self.assertGreater(shop_total, 0)


if __name__ == "__main__":
    unittest.main()
