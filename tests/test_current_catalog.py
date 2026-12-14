"""Regression samples for the checked-in 0.111.0 catalog, not policy quality."""
import json
import unittest
import tempfile
from pathlib import Path

from advisor.route import RoutePolicy
from storage.release_database import GUIDE_PARAMETER_KEYS, build_release_database
from storage.relational import RelationalRepository
from storage.effect_tags import derive_effect_tags
from test_route_decision import _route_request


ROOT = Path(__file__).resolve().parents[1]


class CurrentCatalogTests(unittest.TestCase):
    def test_shipped_database_can_produce_a_route_not_only_card_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "template.db"
            build_release_database(target, ROOT / "data/knowledge.json", ROOT / "data/community_scores.json")
            result = RoutePolicy(RelationalRepository(str(target))).recommend(_route_request())
            self.assertTrue(result.presentation["primary_path_node_ids"], result.data_gaps)

    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((ROOT / "data/knowledge.json").read_text(encoding="utf-8"))
        cls.cards = {card["id"]: card for card in cls.catalog["cards"]}

    def test_catalog_channel_version_and_ids(self):
        manifest = json.loads((ROOT / "packaging/compatibility.json").read_text(encoding="utf-8"))
        self.assertEqual(self.catalog["_source"]["entity_channel"], "beta")
        self.assertEqual(self.catalog["_source"]["game_version"], manifest["game"]["version"])
        owned = json.loads((ROOT / "data/guide_mechanics.json").read_text(encoding="utf-8"))
        for key, value in owned.items():
            if key in GUIDE_PARAMETER_KEYS:
                # Loaded into the release database directly, not via the catalog.
                continue
            self.assertEqual(self.catalog["mechanics"][key], value)
        for kind in ("characters", "cards", "relics", "potions", "monsters", "acts", "encounters"):
            ids = [item["id"] for item in self.catalog[kind]]
            self.assertTrue(ids, kind)
            self.assertEqual(len(ids), len(set(ids)), kind)

    def test_reworked_card_is_defense_not_old_energy_source(self):
        # v0.113.1 reworked Expect a Fight to 3-cost 15 Block + reduce Attack costs in hand by 1.
        card = self.cards["EXPECT_A_FIGHT"]
        self.assertEqual((card["cost"], card["block"]), (3, 15))
        tags = derive_effect_tags("cards", card)
        self.assertEqual(tags["block"][0], 15)

    def test_changed_upgrade_and_timing_facts_are_preserved(self):
        self.assertEqual(self.cards["RAMPAGE"]["damage"], 10)
        self.assertEqual(self.cards["RAMPAGE"]["upgrade"]["increase"], "+5")
        self.assertEqual(self.cards["MIRAGE"]["upgrade"], {"remove_exhaust": 1})
        self.assertEqual(self.cards["GUIDING_STAR"]["star_cost"], 1)
        self.assertIn("下个回合", self.cards["GUIDING_STAR"]["description"])
        self.assertEqual(self.cards["HYPERBEAM"]["damage"], 24)
        self.assertIn("本回合", self.cards["HYPERBEAM"]["description"])

    def test_v0115_fool_additions_removals_and_reworks_are_synced(self):
        # v0.114.0 Fool roster/reworks + v0.115.0 balance updates:
        # TWIN_SHOT damage 7->8, ARROW_STAB damage 13->14, OPTIMISM Exhaust keyword removed.
        self.assertNotIn("RAPID_SHOT", self.cards)
        self.assertNotIn("FREE_CARD", {p["id"] for p in self.catalog["powers"]})
        self.assertEqual(
            (self.cards["TWIN_SHOT"]["name"], self.cards["TWIN_SHOT"]["cost"], self.cards["TWIN_SHOT"]["damage"]),
            ("双重射击", 1, 8),
        )
        self.assertEqual(
            (self.cards["OPTIMISM"]["name"], self.cards["OPTIMISM"]["cost"], self.cards["OPTIMISM"]["keywords_key"]),
            ("乐观", 1, None),
        )
        self.assertEqual((self.cards["ARROW_STAB"]["cost"], self.cards["ARROW_STAB"]["damage"]), (2, 14))
        self.assertEqual((self.cards["THE_SHOT"]["cost"], self.cards["THE_SHOT"]["damage"]), (0, 20))


if __name__ == "__main__":
    unittest.main()
