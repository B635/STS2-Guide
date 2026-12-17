from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from advisor.decision_core import DecisionCandidate, DecisionRequest
from advisor.golden_set import load_golden_set, world_request
from advisor.merchant import MERCHANT_CHOICE, MerchantPolicy
from advisor.potion_value import PotionValuer, default_potion_facts_path, load_potion_facts
from storage.relational import RelationalRepository
from storage.release_database import build_release_database


ROOT = Path(__file__).resolve().parents[1]


def _card(card_id: str, count: int = 1, upgrades: int = 0) -> dict:
    return {
        "card": card_id,
        "count": count,
        "upgrades": upgrades,
        "enchantment": None,
        "enchantment_amount": None,
        "affliction": None,
        "affliction_amount": None,
    }


STARTER_IRONCLAD = [_card("STRIKE_IRONCLAD", 5), _card("DEFEND_IRONCLAD", 4), _card("BASH")]
STARTER_DEFECT = [_card("STRIKE_DEFECT", 4), _card("DEFEND_DEFECT", 4), _card("ZAP"), _card("DUALCAST")]


def _offer(candidate_id: str, kind: str, *, entity_id: str | None = None, price: int | None = None) -> DecisionCandidate:
    if kind == "leave":
        return DecisionCandidate.create(candidate_id, {"candidate_kind": "leave", "costs": []}, label=candidate_id)
    payload = {
        "candidate_kind": "merchant_offer",
        "offer_kind": kind,
        "is_stocked": True,
        **({"upgrades": 0} if kind == "card" else {}),
        "costs": [{"kind": "gold", "amount": price, "resource_id": None}] if price is not None else [],
    }
    if entity_id is not None:
        payload["entity_id"] = entity_id
    return DecisionCandidate.create(candidate_id, payload, label=candidate_id)


class PotionFactsIntegrityTests(unittest.TestCase):
    def test_all_67_knowledge_potions_present_with_valid_il_fingerprints(self):
        knowledge = json.loads((ROOT / "data" / "knowledge.json").read_text(encoding="utf-8"))
        k_ids = {str(p["id"]).upper() for p in knowledge["potions"]}
        self.assertEqual(len(k_ids), 67)

        manifest = json.loads((ROOT / "packaging" / "compatibility.json").read_text(encoding="utf-8"))
        facts_doc = load_potion_facts(ROOT / "data" / "assembly" / "potion_facts.json")
        self.assertEqual(
            facts_doc["assembly_sha256"],
            manifest["game"]["sts2_dll_sha256"],
        )
        self.assertEqual(facts_doc["game_version"], manifest["game"]["version"])
        potions = facts_doc["potions"]
        self.assertEqual(set(potions.keys()), k_ids)

        for pid, entry in potions.items():
            with self.subTest(potion=pid):
                self.assertTrue(entry["class_name"])
                fp = entry["fingerprint"]
                self.assertEqual(len(fp), 64)
                int(fp, 16)
                raw_sha = entry["raw_il_sha256"]
                self.assertEqual(len(raw_sha), 64)
                int(raw_sha, 16)
                self.assertIn(entry["status"], ("converted", "unknowable"))
                self.assertIn(entry["usage"], ("combat", "anytime", "automatic"))
                if entry["status"] == "converted":
                    self.assertTrue(isinstance(entry["effects"], list) and len(entry["effects"]) > 0)

    def test_default_path_supports_frozen_meipass_bundle(self):
        with patch.object(sys, "_MEIPASS", r"C:\bundle_root", create=True):
            resolved = default_potion_facts_path()
        self.assertEqual(resolved, Path(r"C:\bundle_root") / "data" / "assembly" / "potion_facts.json")

    def test_pyinstaller_spec_bundles_potion_facts(self):
        spec = (ROOT / "packaging" / "sts2-guide.spec").read_text(encoding="utf-8")
        self.assertIn("potion_facts.json", spec)
        self.assertIn('"data/assembly"', spec)


class PotionValuationBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        release = Path(cls.temporary.name) / "release.db"
        build_release_database(release, ROOT / "data" / "knowledge.json", ROOT / "data" / "community_scores.json")
        cls.repository = RelationalRepository(str(release))
        cls.policy = MerchantPolicy(cls.repository)
        golden = load_golden_set()
        cls.boss_view = next(s for s in golden if s["id"] == "ironclad-f15-pommel-havoc-unrelenting")["scoring_view"]
        cls.early_view = next(s for s in golden if s["id"] == "defect-f2-sweeping-beam")["scoring_view"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _world(self, view=None, **overrides):
        v = copy.deepcopy(view or self.boss_view)
        base = {
            "character": "IRONCLAD",
            "deck": STARTER_IRONCLAD,
            "gold": 250,
            "hp": 60,
            "max_hp": 80,
            "relics": [],
            "relic_states": [],
            "potions": [],
            "max_potion_slots": 3,
        }
        base.update(overrides)
        v["state"].update(base)
        return world_request(v).world

    def _potion_delta(self, potion_id: str, *, view=None, price: int = 50, policy: MerchantPolicy | None = None, **world_kwargs):
        pol = policy or self.policy
        req = DecisionRequest.create(
            decision_id=f"merchant:test:{potion_id}",
            decision_type=MERCHANT_CHOICE,
            world=self._world(view=view, **world_kwargs),
            candidates=[
                _offer("pot", "potion", entity_id=potion_id, price=price),
                _offer("leave", "leave"),
            ],
        )
        rec = pol.recommend(req)
        row = next(c for c in rec.candidates if c.candidate_id == "pot")
        pf = next((f for f in row.factors if f["code"] == "merchant:potion"), None)
        return rec, row, (pf["delta"] if pf else None)

    def test_every_one_of_67_potions_scores_finitely_in_merchant(self):
        facts = load_potion_facts()["potions"]
        cands = [_offer(f"p:{pid}", "potion", entity_id=pid, price=50) for pid in sorted(facts)]
        cands.append(_offer("leave", "leave"))
        req = DecisionRequest.create(
            decision_id="merchant:all67",
            decision_type=MERCHANT_CHOICE,
            world=self._world(hp=48, max_hp=80, gold=300),
            candidates=cands,
        )
        rec = self.policy.recommend(req)
        self.assertEqual(rec.status, "recommend")
        for row in rec.candidates:
            self.assertIsNotNone(row.score, row.candidate_id)
            self.assertTrue(math.isfinite(row.score) and 0.0 <= row.score <= 100.0)
            if row.candidate_id != "leave":
                codes = [f["code"] for f in row.factors]
                self.assertIn("merchant:potion", codes)
                self.assertIn("merchant:price", codes)

    def test_blood_potion_is_worth_more_at_low_hp_than_full_hp(self):
        _, _, low_hp = self._potion_delta("BLOOD_POTION", hp=24, max_hp=80)
        _, _, mid_hp = self._potion_delta("BLOOD_POTION", hp=56, max_hp=80)
        _, _, full_hp = self._potion_delta("BLOOD_POTION", hp=80, max_hp=80)
        self.assertIsNotNone(low_hp)
        self.assertGreater(low_hp, mid_hp)
        self.assertGreater(mid_hp, full_hp)

    def test_fairy_in_a_bottle_value_rises_under_low_hp_survival_pressure(self):
        _, _, low_hp = self._potion_delta("FAIRY_IN_A_BOTTLE", hp=20, max_hp=80)
        _, _, full_hp = self._potion_delta("FAIRY_IN_A_BOTTLE", hp=80, max_hp=80)
        self.assertGreater(low_hp, full_hp)

    def test_explosive_ampoule_rises_when_lacking_aoe_before_multi_enemy_elites(self):
        # Single-target starter deck facing early Act 1 map (multi-enemy elites/fights ahead)
        _, _, no_aoe_multi = self._potion_delta(
            "EXPLOSIVE_AMPOULE",
            view=self.early_view,
            deck=STARTER_IRONCLAD,
            hp=50,
            max_hp=80,
        )
        # Deck already loaded with real STS2 AoE (Whirlwind + Thunderclap) on the same map
        aoe_deck = [*STARTER_IRONCLAD, _card("WHIRLWIND", 2, upgrades=1), _card("THUNDERCLAP", 2, upgrades=1)]
        _, _, has_aoe_multi = self._potion_delta(
            "EXPLOSIVE_AMPOULE",
            view=self.early_view,
            deck=aoe_deck,
            hp=50,
            max_hp=80,
        )
        # Same starter deck when only single-enemy Boss remains (extra_enemies ~ 0)
        _, _, boss_only = self._potion_delta(
            "EXPLOSIVE_AMPOULE",
            view=self.boss_view,
            deck=STARTER_IRONCLAD,
            hp=50,
            max_hp=80,
        )
        self.assertGreater(no_aoe_multi, has_aoe_multi)
        self.assertGreater(no_aoe_multi, boss_only)

    def test_full_potion_belt_deducts_opportunity_cost_except_for_instant_use(self):
        held = [{"potion": "FIRE_POTION", "slot": 0}, {"potion": "BLOCK_POTION", "slot": 1}]
        _, _, open_slot = self._potion_delta(
            "STRENGTH_POTION", potions=[], max_potion_slots=2, hp=50, max_hp=80,
        )
        _, row_full, full_slot = self._potion_delta(
            "STRENGTH_POTION", potions=held, max_potion_slots=2, hp=50, max_hp=80,
        )
        self.assertLess(full_slot, open_slot)
        msg = next(f["message"] for f in row_full.factors if f["code"] == "merchant:potion")
        self.assertIn("药水栏已满", msg)

        # FRUIT_JUICE is drunk immediately in shop, so full belt does not charge a combat-potion discard penalty.
        _, _, juice_open = self._potion_delta("FRUIT_JUICE", potions=[], max_potion_slots=2, hp=50, max_hp=80)
        _, _, juice_full = self._potion_delta("FRUIT_JUICE", potions=held, max_potion_slots=2, hp=50, max_hp=80)
        self.assertAlmostEqual(juice_open, juice_full, places=4)

    def test_full_belt_with_all_unknown_held_potions_discloses_non_blocking_gap(self):
        held = [{"potion": "MYSTERY_HELD_A", "slot": 0}, {"potion": "MYSTERY_HELD_B", "slot": 1}]
        rec, row, val = self._potion_delta(
            "STRENGTH_POTION", potions=held, max_potion_slots=2, hp=50, max_hp=80,
        )
        self.assertIsNotNone(row.score)
        self.assertIsNotNone(val)
        self.assertIn("potion:held_potions_unmodeled", rec.data_gaps)
        self.assertEqual(rec.status, "recommend")

    def test_entropic_brew_scales_with_open_potion_slots(self):
        _, _, three_open = self._potion_delta("ENTROPIC_BREW", potions=[], max_potion_slots=3, hp=50, max_hp=80)
        _, _, one_open = self._potion_delta(
            "ENTROPIC_BREW",
            potions=[{"potion": "FIRE_POTION", "slot": 0}, {"potion": "BLOCK_POTION", "slot": 1}],
            max_potion_slots=3,
            hp=50,
            max_hp=80,
        )
        self.assertGreater(three_open, one_open * 2.0)

    def test_character_and_deck_specific_potions_respond_to_deck(self):
        # Defect orb potions: valuable on Defect, 0 on Ironclad without orbs
        _, _, focus_ironclad = self._potion_delta("FOCUS_POTION", character="IRONCLAD", deck=STARTER_IRONCLAD)
        _, _, focus_defect = self._potion_delta("FOCUS_POTION", character="DEFECT", deck=STARTER_DEFECT)
        self.assertEqual(focus_ironclad, 0.0)
        self.assertGreater(focus_defect, 0.0)

        _, _, dark_ironclad = self._potion_delta("ESSENCE_OF_DARKNESS", character="IRONCLAD", deck=STARTER_IRONCLAD)
        _, _, dark_defect = self._potion_delta("ESSENCE_OF_DARKNESS", character="DEFECT", deck=STARTER_DEFECT)
        self.assertEqual(dark_ironclad, 0.0)
        self.assertGreater(dark_defect, 0.0)

        # Soldiers' Stew: scales with Strike count
        _, _, stew_strikes = self._potion_delta("SOLDIERS_STEW", deck=STARTER_IRONCLAD)
        no_strikes = [_card("DEFEND_IRONCLAD", 5), _card("BASH", 2), _card("SHRUG_IT_OFF", 3)]
        _, _, stew_none = self._potion_delta("SOLDIERS_STEW", deck=no_strikes)
        self.assertGreater(stew_strikes, stew_none)
        self.assertEqual(stew_none, 0.0)

        # Blessing of the Forge: scales with un-upgraded card share
        upgraded_starter = [
            _card("STRIKE_IRONCLAD", 5, upgrades=1),
            _card("DEFEND_IRONCLAD", 4, upgrades=1),
            _card("BASH", 1, upgrades=1),
        ]
        _, _, forge_raw = self._potion_delta("BLESSING_OF_THE_FORGE", deck=STARTER_IRONCLAD)
        _, _, forge_upg = self._potion_delta("BLESSING_OF_THE_FORGE", deck=upgraded_starter)
        self.assertGreater(forge_raw, forge_upg)
        self.assertEqual(forge_upg, 0.0)

    def test_star_potion_values_star_x_cards_and_keeps_honest_gaps(self):
        regent_no_spenders = [_card("STRIKE_REGENT", 4), _card("DEFEND_REGENT", 4)]
        regent_with_stardust = [*regent_no_spenders, _card("STARDUST", 1)]

        rec_none, row_none, delta_none = self._potion_delta(
            "STAR_POTION", character="REGENT", deck=regent_no_spenders
        )
        rec_sd, row_sd, delta_sd = self._potion_delta(
            "STAR_POTION", character="REGENT", deck=regent_with_stardust
        )
        self.assertEqual(delta_none, 0.0)
        self.assertTrue(any("无耗星牌" in f.get("message", "") for f in row_none.factors))

        self.assertGreater(delta_sd, 0.0)
        self.assertFalse(any("无耗星牌" in f.get("message", "") for f in row_sd.factors))
        self.assertTrue(any("1 张耗星牌" in f.get("message", "") for f in row_sd.factors))
        self.assertIn("card_effect_unsupported:STARDUST:star_cost:X", rec_sd.data_gaps)

    def test_unknown_unknowable_and_multiplayer_potions_stay_unscored_without_blocking(self):
        custom_facts = copy.deepcopy(load_potion_facts())
        custom_facts["potions"]["MULTIPLAYER_BREW"] = {
            "class_name": "MultiplayerBrew",
            "fingerprint": "0" * 64,
            "raw_il_sha256": "0" * 64,
            "status": "converted",
            "usage": "combat",
            "target": "any_ally",
            "rarity": "rare",
            "pool": "shared",
            "multiplayer_only": True,
            "effects": [{"kind": "gain_block", "amount": 20}],
        }
        custom_facts["potions"]["BLACK_BOX_BREW"] = {
            "class_name": "BlackBoxBrew",
            "fingerprint": "1" * 64,
            "raw_il_sha256": "1" * 64,
            "status": "unknowable",
            "usage": "combat",
            "target": "any_player",
            "rarity": "rare",
            "pool": "shared",
            "multiplayer_only": False,
            "effects": [],
        }
        policy = MerchantPolicy(
            self.repository,
            potion_valuer=PotionValuer(self.repository, facts=custom_facts),
        )
        req = DecisionRequest.create(
            decision_id="merchant:unmodeled",
            decision_type=MERCHANT_CHOICE,
            world=self._world(),
            candidates=[
                _offer("p_unknown", "potion", entity_id="NOT_A_POTION", price=50),
                _offer("p_mp", "potion", entity_id="MULTIPLAYER_BREW", price=50),
                _offer("p_box", "potion", entity_id="BLACK_BOX_BREW", price=50),
                _offer("card", "card", entity_id="SHRUG_IT_OFF", price=50),
                _offer("leave", "leave"),
            ],
        )
        rec = policy.recommend(req)
        self.assertEqual(rec.status, "recommend")
        self.assertIsNotNone(rec.recommended_candidate_id)
        for cid, pid in (
            ("p_unknown", "NOT_A_POTION"),
            ("p_mp", "MULTIPLAYER_BREW"),
            ("p_box", "BLACK_BOX_BREW"),
        ):
            row = next(c for c in rec.candidates if c.candidate_id == cid)
            self.assertIsNone(row.score)
            self.assertIsNone(row.rank)
            self.assertIn(f"merchant:potion_unmodeled:{pid}", rec.data_gaps)
            self.assertNotEqual(rec.recommended_candidate_id, cid)


if __name__ == "__main__":
    unittest.main()
