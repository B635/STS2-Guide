"""The engine the review scores with: the release database and the shipped policies.

The database is rebuilt from tracked files only (``data/``), into
``build/coach/release.db``, whenever an input is newer than it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Mapping, Optional

from advisor.campfire import CampfirePolicy
from advisor.decision_core import PolicyRegistry
from advisor.golden_set import CARD_REWARD_VERSIONS
from advisor.history_requests import rarities, starting_decks_from_characters
from advisor.merchant import MerchantPolicy
from advisor.deck_fitness import PARAMETERS_KEY
from storage.assembly_facts import DEFAULT_EXTRACT_PATH, DEFAULT_FACTS_PATH
from storage.release_database import DEFAULT_GUIDE_PARAMETERS_PATH, build_release_database
from storage.relational import RelationalRepository

ROOT_DIR = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = ROOT_DIR / "data" / "knowledge.json"
COMMUNITY_PATH = ROOT_DIR / "data" / "community_scores.json"
DEFAULT_DATABASE = ROOT_DIR / "build" / "coach" / "release.db"

_CARD_TYPE_LABELS = {
    "Attack": "攻击",
    "Curse": "诅咒",
    "Power": "能力",
    "Quest": "任务",
    "Skill": "技能",
    "Status": "状态",
}
_CARD_RARITY_LABELS = {
    "Ancient": "先古",
    "Basic": "基础",
    "Common": "普通",
    "Curse": "诅咒",
    "Event": "事件",
    "Quest": "任务",
    "Rare": "稀有",
    "Status": "状态",
    "Token": "衍生",
    "Uncommon": "罕见",
}
_RELIC_RARITY_LABELS = {
    "Ancient": "先古遗物",
    "Common": "普通遗物",
    "Event": "事件遗物",
    "None": "遗物",
    "Rare": "稀有遗物",
    "Shop": "商店遗物",
    "Starter": "初始遗物",
    "Uncommon": "罕见遗物",
}


def _bundled_template_database() -> Optional[Path]:
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        return Path(bundle_root) / "data" / "sts2-guide-template.db"
    return None


def _use_sqlite_only() -> bool:
    return bool(getattr(sys, "frozen", False)) or not KNOWLEDGE_PATH.is_file()


def ensure_database(path: Optional[Path] = None) -> Path:
    if _use_sqlite_only():
        if path is not None:
            resolved = Path(path)
            if resolved.is_file():
                return resolved
        bundled = _bundled_template_database()
        if bundled is not None and bundled.is_file():
            return bundled
        if path is None:
            for candidate in (
                DEFAULT_DATABASE,
                ROOT_DIR / "build" / "release" / "sts2-guide-template.db",
            ):
                if candidate.is_file():
                    return candidate
        target = bundled or (Path(path) if path is not None else DEFAULT_DATABASE)
        raise FileNotFoundError(f"Release SQLite database not found: {target}")

    target = Path(path) if path is not None else DEFAULT_DATABASE
    if path is not None and target.is_file() and target.resolve() != DEFAULT_DATABASE.resolve():
        return target
    inputs = (KNOWLEDGE_PATH, COMMUNITY_PATH, Path(DEFAULT_EXTRACT_PATH), Path(DEFAULT_FACTS_PATH),
              Path(DEFAULT_GUIDE_PARAMETERS_PATH))
    newest = max(p.stat().st_mtime for p in inputs)
    if not target.is_file() or target.stat().st_mtime < newest:
        build_release_database(target, KNOWLEDGE_PATH, COMMUNITY_PATH)
    return target


def _load_knowledge_from_repository(repository: RelationalRepository) -> dict:
    """Build catalog metadata directly from SQLite when ``knowledge.json`` is absent."""
    buckets: dict[str, list[dict]] = {
        "cards": [],
        "relics": [],
        "potions": [],
        "encounters": [],
        "characters": [],
    }
    with repository.connect() as connection:
        rows = connection.execute(
            """
            SELECT entity_type, external_id, name, description, payload_json
            FROM catalog_entities
            WHERE entity_type IN ('cards', 'relics', 'potions', 'encounters', 'characters')
            ORDER BY entity_type, ordinal
            """
        ).fetchall()
    for row in rows:
        entity_type = str(row["entity_type"])
        external_id = str(row["external_id"] or "").strip()
        if not external_id:
            continue
        try:
            payload = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        item = dict(payload)
        item.setdefault("id", external_id)
        item["name"] = str(item.get("name") or row["name"] or external_id)
        if row["description"] and not item.get("description"):
            item["description"] = str(row["description"])
        if entity_type == "cards":
            if not item.get("type") and item.get("type_key"):
                item["type"] = _CARD_TYPE_LABELS.get(str(item["type_key"]), str(item["type_key"]))
            if not item.get("rarity") and item.get("rarity_key"):
                item["rarity"] = _CARD_RARITY_LABELS.get(str(item["rarity_key"]), str(item["rarity_key"]))
        elif entity_type == "relics":
            if not item.get("rarity") and item.get("rarity_key"):
                item["rarity"] = _RELIC_RARITY_LABELS.get(str(item["rarity_key"]), str(item["rarity_key"]))
        buckets[entity_type].append(item)
    return buckets


def _apply_upgrade_delta(base: Optional[int], upgrade: Optional[Mapping], key: str) -> Optional[int]:
    if base is None or not upgrade or key not in upgrade:
        return base
    raw = upgrade[key]
    if isinstance(raw, bool):
        return base
    if isinstance(raw, (int, float)):
        return int(base + raw)
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith(("+", "-")):
            try:
                return int(base + int(text))
            except ValueError:
                return base
    return base


def restore_icons(
    text: Optional[str],
    vars_map: Optional[Mapping],
    upgrade: Optional[Mapping] = None,
    *,
    upgraded: bool = False,
) -> str:
    """Restore inline star/energy icon amounts stripped from catalog Chinese descriptions."""
    cleaned = re.sub(r"\s*\n\s*", " ", text or "")
    if not cleaned:
        return cleaned
    v = vars_map or {}
    stars = v.get("Stars")
    energy = v.get("Energy")
    if upgraded:
        stars = _apply_upgrade_delta(stars, upgrade, "stars")
        energy = _apply_upgrade_delta(energy, upgrade, "energy")
    if stars is not None and energy is not None:
        cleaned = re.sub(
            r"获得与(?=[。，；]|$)",
            f"获得 {energy} 点能量与 {stars} 颗星",
            cleaned,
        )
        gains = [f"{stars} 颗星", f"{energy} 点能量"]
        matches = list(re.finditer(r"获得(?=[。，；并]|$)", cleaned))
        if len(matches) >= 2:
            idx = 0

            def _repl_pair(_match: re.Match) -> str:
                nonlocal idx
                piece = gains[idx] if idx < len(gains) else f"{energy} 点能量与 {stars} 颗星"
                idx += 1
                return f"获得 {piece}"

            cleaned = re.sub(r"获得(?=[。，；并]|$)", _repl_pair, cleaned)
        elif len(matches) == 1:
            cleaned = re.sub(r"获得(?=[。，；并]|$)", f"获得 {energy} 点能量与 {stars} 颗星", cleaned)
    elif stars is not None:
        cleaned = re.sub(r"获得(?=[。，；并]|$)", f"获得 {stars} 颗星", cleaned)
        cleaned = re.sub(rf"获得{re.escape(str(stars))}(?=[。，；并]|$)", f"获得 {stars} 颗星", cleaned)
    elif energy is not None:
        cleaned = re.sub(r"获得(?=[。，；并]|$)", f"获得 {energy} 点能量", cleaned)
        cleaned = re.sub(rf"获得{re.escape(str(energy))}(?=[。，；并]|$)", f"获得 {energy} 点能量", cleaned)
    return cleaned


class Catalog:
    """Display names and descriptions (the game's own Chinese text) by ID."""

    def __init__(self, knowledge: Mapping):
        self.cards = {c["id"]: c for c in knowledge.get("cards") or ()}
        self.relics = {r["id"]: r for r in knowledge.get("relics") or ()}
        self.potions = {p["id"]: p for p in knowledge.get("potions") or ()}
        self.encounters = {e["id"]: e for e in knowledge.get("encounters") or ()}
        self.characters = {c["id"]: c for c in knowledge.get("characters") or ()}

    def name(self, kind: str, entity_id: Optional[str]) -> Optional[str]:
        if entity_id is None:
            return None
        table = {
            "card": self.cards,
            "relic": self.relics,
            "potion": self.potions,
            "encounter": self.encounters,
            "character": self.characters,
        }[kind]
        row = table.get(entity_id)
        if not row:
            return entity_id
        return row.get("name") or entity_id

    def card(self, card_id: str) -> Optional[dict]:
        row = self.cards.get(card_id)
        if row is None:
            return None
        keys = ("id", "name", "description", "cost", "star_cost", "type", "rarity", "color", "target", "damage",
                "block", "hit_count", "cards_draw", "energy_gain", "keywords", "upgrade_description")
        out = {k: row.get(k) for k in keys if row.get(k) is not None}
        if "description" in out:
            out["description"] = restore_icons(
                out["description"], row.get("vars"), row.get("upgrade"), upgraded=False
            )
        if "upgrade_description" in out:
            out["upgrade_description"] = restore_icons(
                out["upgrade_description"], row.get("vars"), row.get("upgrade"), upgraded=True
            )
        return out

    def relic(self, relic_id: str) -> Optional[dict]:
        row = self.relics.get(relic_id)
        if row is None:
            return None
        return {k: row.get(k) for k in ("id", "name", "description", "rarity", "pool") if row.get(k) is not None}


class Engine:
    def __init__(self, database: Optional[Path] = None):
        self.database = ensure_database(database)
        self.repository = RelationalRepository(str(self.database))
        self.params = self.repository.mechanic_constant(PARAMETERS_KEY)
        # Kept by itself too: deck_trend asks it for the deck's capabilities and needs.
        self.deck_fitness = CARD_REWARD_VERSIONS["v2"](self.repository)
        self.card_rewards = PolicyRegistry([self.deck_fitness])
        self.campfire = CampfirePolicy(self.repository)
        self.merchant = MerchantPolicy(self.repository)
        if _use_sqlite_only():
            knowledge = _load_knowledge_from_repository(self.repository)
        else:
            knowledge = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
        self.catalog = Catalog(knowledge)
        self.rarity = rarities(knowledge)
        self.upgradable = {c["id"]: bool(c.get("upgrade")) for c in knowledge["cards"]}
        self.known_cards = {str(c["id"]).upper() for c in knowledge["cards"]}
        self.known_encounters = {str(e["id"]).upper() for e in knowledge["encounters"]}
        self.starting_decks = starting_decks_from_characters(knowledge.get("characters") or ())
