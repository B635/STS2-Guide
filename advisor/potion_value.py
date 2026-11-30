"""Assembly-verified potion valuation on the DeckFitness / resource_exchange scale.

Every potion fact comes from ``data/assembly/potion_facts.json`` (extracted
from ``sts2.dll`` IL and locked by per-class IL SHA-256 fingerprints). No
description text is parsed.

Scale alignment:
* Immediate recovery / permanent HP potions (``BLOOD_POTION`` when injured,
  ``FRUIT_JUICE``, ``AMBERGRIS`` heal) use ``resource_exchange.resource_points``
  directly.
* Automatic revive (``FAIRY_IN_A_BOTTLE``) prices lethal-hit prevention and
  30% max-HP recovery against remaining Elite/Boss lethality risk.
* Combat tactical potions are modeled as one burst reserved for the highest-
  pressure upcoming fight on this act's path (preferring Boss/Elite), weighting
  each contribution by the deck's current 6-dimension ``DeckFitness`` shortfalls
  and converting expected HP saved into ``resource_exchange`` points.
* When potion slots are full (``len(world.potions) >= world.max_potion_slots``)
  and the offered potion is not drunk immediately in the shop, the opportunity
  cost of discarding the weakest held potion is deducted (disclosing a
  non-blocking gap if all held potions are unmodeled).
* Unmodeled, unknowable, or multiplayer-only potions remain ``unmodeled=True``
  so ``MerchantPolicy`` marks them ``unscored`` without blocking other offers.
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from advisor.deck_fitness import DIMENSIONS
from advisor.resource_exchange import gold_points, resource_points
from advisor.scoring_preferences import DEFAULT_SCORING_PREFERENCES, ScoringPreferences


_BASIC_CARD_RE = re.compile(r"^(STRIKE|DEFEND)_[A-Z]+$")
_POTION_FACTS_CACHE: Dict[Path, Dict[str, Any]] = {}


def default_potion_facts_path() -> Path:
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        return Path(bundle_root) / "data" / "assembly" / "potion_facts.json"
    return Path(__file__).resolve().parents[1] / "data" / "assembly" / "potion_facts.json"


def load_potion_facts(path: Optional[Path] = None) -> Dict[str, Any]:
    resolved = (path or default_potion_facts_path()).resolve()
    cached = _POTION_FACTS_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.is_file():
        return {"assembly_sha256": "", "potions": {}}
    data = json.loads(resolved.read_text(encoding="utf-8"))
    _POTION_FACTS_CACHE[resolved] = data
    return data


@dataclass(frozen=True)
class PotionValuation:
    """Valuation result for one potion on the DeckFitness point scale."""

    potion_id: str
    points: Optional[float]
    note: str
    dimension: str
    unmodeled: bool = False
    blocking_gaps: Tuple[str, ...] = ()
    non_blocking_gaps: Tuple[str, ...] = ()
    opportunity_cost: float = 0.0
    replaced_potion_id: Optional[str] = None


@dataclass(frozen=True)
class _CombatSnapshot:
    """Precomputed combat/deck metrics shared across all potions in one shop."""

    hp: float
    max_hp: float
    hp_ratio: float
    combat_hp_rate: float
    turns: float
    enemy_count: float
    extra_enemies: float
    incoming_attack: float
    enemy_hits: float
    deck_dpt: float
    deck_bpt: float
    unblocked_per_turn: float
    fight_pressure: float
    has_boss: bool
    has_elite: bool
    satisfaction: Mapping[str, float]
    gap_boost: Mapping[str, float]
    deck_size: int
    base_energy: float
    avg_card_cost: float
    max_card_cost: float
    unupgraded_share: float
    weak_card_share: float
    attack_hits_per_turn: float
    block_plays_per_turn: float
    best_attack_damage: float
    avg_card_output: float
    best_card_output: float
    strike_dpt: float
    strike_count: int
    poison_cards: int
    exhaust_synergy_cards: int
    orb_channel_cards: int
    orb_slots: float
    star_spender_cards: int
    forge_cards: int
    osty_attack_cards: int
    arrow_attack_cards: int
    enemy_status_rate: float
    character: str


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _soft_cap(value: float, knee: float, scale: float) -> float:
    """Strictly increasing concave cap above ``knee``."""
    if value <= knee:
        return value
    return knee + scale * math.log1p((value - knee) / max(1e-6, scale))


class PotionValuer:
    """Evaluates IL-verified potions against one ``DeckContext`` and world state."""

    def __init__(
        self,
        repository=None,
        preferences: ScoringPreferences = DEFAULT_SCORING_PREFERENCES,
        *,
        facts: Optional[Mapping[str, Any]] = None,
        facts_path: Optional[Path] = None,
    ):
        self.repository = repository
        self.preferences = preferences
        if facts is not None:
            self._facts_doc = dict(facts)
        else:
            self._facts_doc = load_potion_facts(facts_path)
        raw_potions = self._facts_doc.get("potions")
        self._potions: Dict[str, Mapping[str, Any]] = (
            {str(k).upper(): v for k, v in raw_potions.items()}
            if isinstance(raw_potions, Mapping)
            else {}
        )
        self._names: Dict[str, str] = {}

    def _potion_name(self, potion_id: str) -> str:
        key = str(potion_id).upper()
        if key not in self._names:
            entity = self.repository.find_entity("potions", key) if self.repository is not None else None
            self._names[key] = str((entity or {}).get("name") or key)
        return self._names[key]

    def fact(self, potion_id: str) -> Optional[Mapping[str, Any]]:
        return self._potions.get(str(potion_id).upper())

    def is_scorable(self, potion_id: str) -> bool:
        return self._is_scorable_fact(self.fact(potion_id))

    def evaluate(
        self,
        potion_id: str,
        request,
        context,
        exchange: Mapping[str, Any],
        campfire: Mapping[str, Any],
        *,
        in_shop: bool = True,
        apply_slot_cost: bool = True,
        _snapshot: Optional[_CombatSnapshot] = None,
        _depth: int = 0,
    ) -> PotionValuation:
        """Compute DeckFitness-scale value for acquiring ``potion_id``."""
        pid = str(potion_id).strip().upper()
        fact = self.fact(pid)
        if not self._is_scorable_fact(fact):
            return self._unmodeled(pid)
        assert fact is not None

        world = request.world
        if world.hp is None or not world.max_hp:
            return PotionValuation(
                potion_id=pid,
                points=None,
                note="缺少当前生命值或最大生命值，无法估值药水。",
                dimension="survival",
                unmodeled=False,
                blocking_gaps=("resource:hp_missing",),
            )

        snap = _snapshot or self._build_snapshot(world, context, exchange, campfire)
        raw_points, dimension, detail, supported, effect_gaps = self._raw_value(
            pid, fact, world, context, exchange, campfire, snap, in_shop=in_shop, _depth=_depth
        )
        if not supported or raw_points is None:
            return self._unmodeled(pid)

        non_blocking: List[str] = list(effect_gaps)
        opportunity_cost = 0.0
        replaced_id: Optional[str] = None
        slot_note = ""

        if apply_slot_cost:
            held = world.potions or ()
            max_slots = world.max_potion_slots
            if max_slots is None and len(held) >= 2:
                non_blocking.append("potion:max_slots_unknown")
            is_full = max_slots is not None and len(held) >= int(max_slots)
            if is_full and not self._can_drink_immediately_in_shop(pid, fact, world):
                occ_cost, weakest_id, slot_gaps = self._slot_opportunity_cost(
                    request, context, exchange, campfire, snap, _depth=_depth
                )
                non_blocking.extend(slot_gaps)
                if weakest_id is not None and occ_cost > 0.0:
                    opportunity_cost = occ_cost
                    replaced_id = weakest_id
                    raw_points -= opportunity_cost
                    slot_note = (
                        f"；药水栏已满（{len(held)}/{max_slots}），"
                        f"扣减丢弃最弱现有药水「{self._potion_name(weakest_id)}」"
                        f"（-{opportunity_cost:.2f}）"
                    )

        name = self._potion_name(pid)
        note = f"{name}：{detail}{slot_note}"
        return PotionValuation(
            potion_id=pid,
            points=round(raw_points, 4),
            note=note,
            dimension=dimension,
            unmodeled=False,
            blocking_gaps=(),
            non_blocking_gaps=tuple(dict.fromkeys(non_blocking)),
            opportunity_cost=round(opportunity_cost, 4),
            replaced_potion_id=replaced_id,
        )

    @staticmethod
    def _is_scorable_fact(fact: Optional[Mapping[str, Any]]) -> bool:
        if not isinstance(fact, Mapping):
            return False
        if fact.get("status") != "converted":
            return False
        if fact.get("multiplayer_only"):
            return False
        effects = fact.get("effects")
        return isinstance(effects, list) and len(effects) > 0

    @staticmethod
    def _unmodeled(pid: str) -> PotionValuation:
        return PotionValuation(
            potion_id=pid,
            points=None,
            note="药水尚无可用程序集模型或为多人专属，暂不评分。",
            dimension="data_completeness",
            unmodeled=True,
            non_blocking_gaps=(f"merchant:potion_unmodeled:{pid}",),
        )

    @staticmethod
    def _can_drink_immediately_in_shop(
        pid: str,
        fact: Mapping[str, Any],
        world,
    ) -> bool:
        if fact.get("usage") != "anytime":
            return False
        effects = fact.get("effects") or ()
        kinds = {str(e.get("kind") or "") for e in effects if isinstance(e, Mapping)}
        # Permanent max HP gain (e.g. FRUIT_JUICE) is always drunk immediately.
        if "gain_max_hp" in kinds:
            return True
        # Merchant-throw gold potion (FOUL_POTION) is used directly in the shop.
        if "merchant_gain_gold" in kinds:
            return True
        # Anytime heal (BLOOD_POTION / AMBERGRIS) can be drunk immediately if missing HP.
        if "heal_percent_max_hp" in kinds and world.hp is not None and world.max_hp:
            return float(world.hp) < float(world.max_hp)
        return False

    def _slot_opportunity_cost(
        self,
        request,
        context,
        exchange: Mapping[str, Any],
        campfire: Mapping[str, Any],
        snap: _CombatSnapshot,
        *,
        _depth: int,
    ) -> Tuple[float, Optional[str], Tuple[str, ...]]:
        """Value of the weakest currently held potion that must be discarded."""
        held = request.world.potions or ()
        if not held:
            return 0.0, None, ()
        if _depth >= 2:
            return 0.0, None, ()

        known: List[Tuple[float, str]] = []
        unknown_ids: List[str] = []
        for item in held:
            hp_id = str(item.potion or "").strip().upper()
            if not hp_id:
                continue
            held_fact = self.fact(hp_id)
            if not self._is_scorable_fact(held_fact):
                unknown_ids.append(hp_id)
                continue
            # Anytime instant potions already in belt (e.g. FRUIT_JUICE or injured BLOOD_POTION)
            # can be drunk to free the slot with zero discard loss.
            if self._can_drink_immediately_in_shop(hp_id, held_fact, request.world):
                known.append((0.0, hp_id))
                continue
            val = self.evaluate(
                hp_id,
                request,
                context,
                exchange,
                campfire,
                in_shop=True,
                apply_slot_cost=False,
                _snapshot=snap,
                _depth=_depth + 1,
            )
            if val.unmodeled or val.points is None:
                unknown_ids.append(hp_id)
            else:
                known.append((max(0.0, float(val.points)), hp_id))

        if not known:
            return 0.0, None, ("potion:held_potions_unmodeled",)
        weakest_val, weakest_id = min(known, key=lambda pair: (pair[0], pair[1]))
        gaps = tuple(f"potion:held_potion_unmodeled:{uid}" for uid in sorted(set(unknown_ids)))
        return weakest_val, weakest_id, gaps

    def _build_snapshot(
        self,
        world,
        context,
        exchange: Mapping[str, Any],
        campfire: Mapping[str, Any],
    ) -> _CombatSnapshot:
        base_fit = context.score(context.deck)[0]
        caps = base_fit.capabilities
        needs = context.needs
        params = context.params
        cap_limit = float(params.get("satisfaction_cap", 3.0))

        satisfaction: Dict[str, float] = {}
        gap_boost: Dict[str, float] = {}
        for dim in DIMENSIONS:
            need_val = float(needs.values.get(dim, 0.0) or 0.0)
            cap_val = float(caps.get(dim, 0.0) or 0.0)
            s = (cap_val / need_val) if need_val > 0.0 else cap_limit
            satisfaction[dim] = s
            boost = 1.0 + 0.75 * max(0.0, 1.0 - s) - 0.15 * max(0.0, min(1.0, s - 1.2))
            gap_boost[dim] = boost

        seq = tuple(needs.fight_sequence or ())
        mix = needs.fight_mix or {}
        has_boss = ("BOSS" in seq) or float(mix.get("BOSS", 0.0) or 0.0) > 0.0
        has_elite = ("ELITE" in seq) or float(mix.get("ELITE", 0.0) or 0.0) > 0.0

        turns_cfg = params.get("fight_turns") or {"MONSTER": 4, "ELITE": 5, "BOSS": 7}
        hardest_nominal = float(
            turns_cfg["BOSS"] if has_boss else (turns_cfg["ELITE"] if has_elite else turns_cfg["MONSTER"])
        )
        turns = _clamp(
            max(float(needs.fight_turns), hardest_nominal) * (float(base_fit.tempo) ** 0.4),
            3.5,
            10.0,
        )
        extra_enemies = max(0.0, float(needs.extra_enemies or 0.0))
        enemy_count = 1.0 + extra_enemies
        incoming_attack = max(8.0, float(needs.incoming_attack or 12.0)) * (
            1.12 if (has_boss or has_elite) else 1.0
        )
        enemy_hits = max(
            1.0,
            float(needs.enemy_hits) if needs.enemy_hits is not None else enemy_count,
        )
        deck_dpt = max(8.0, float(caps.get("frontload", 0.0)) + float(caps.get("scaling", 0.0)))
        deck_bpt = max(0.0, float(caps.get("defense", 0.0)))
        unblocked_per_turn = max(0.35 * incoming_attack, incoming_attack - 0.80 * deck_bpt)
        fight_pressure = 1.0 + (0.15 if has_boss else 0.0) + (0.10 if has_elite else 0.0)

        hp = max(1.0, float(world.hp))
        max_hp = max(1.0, float(world.max_hp))
        hp_ratio = _clamp(hp / max_hp, 0.05, 1.0)
        threshold = float(campfire["heal_below_hp_ratio"])
        hp_pts = float(exchange["hp_points_at_threshold"])
        scale_min = float(exchange["hp_value_scale"]["min"])
        scale_max = float(exchange["hp_value_scale"]["max"])
        combat_hp_ratio = max(0.18, hp_ratio - 0.12)
        combat_hp_rate = hp_pts * _clamp(threshold / combat_hp_ratio, scale_min, scale_max)

        # Structural deck stats from CardProfile list
        deck_cards = [c for c in context.deck if c is not None]
        deck_size = max(1, len(context.deck))
        hand_size = float(params.get("hand_size", 5.0))
        base_energy = float(params.get("base_energy", 3.0))
        draw_rate = min(1.0, hand_size / deck_size)

        costs: List[float] = []
        unupgraded = 0
        weak_cards = 0
        atk_hits_sum = 0.0
        blk_plays_sum = 0.0
        best_atk_dmg = 6.0
        strike_dmg_sum = 0.0
        strike_count = 0
        poison_cards = 0
        exhaust_synergy = 0
        orb_channel_cards = 0
        star_spenders = 0
        forge_cards = 0
        osty_attacks = 0
        arrow_attacks = 0

        for card in deck_cards:
            if card.cost is not None and not card.x_cost:
                costs.append(float(card.cost))
            if card.upgraded_profile is not None:
                unupgraded += 1
            if card.card_type in ("Curse", "Status") or _BASIC_CARD_RE.match(card.card_id):
                weak_cards += 1
            if (card.star_cost or 0.0) > 0.0:
                star_spenders += 1
            if "OstyAttack" in card.tags:
                osty_attacks += 1
            if "Shoot" in card.tags:
                arrow_attacks += 1
            is_strike = "Strike" in card.tags
            if is_strike:
                strike_count += 1

            card_dmg = 0.0
            card_hits = 0.0
            card_blk_plays = 0.0
            for eff in card.effects:
                if not isinstance(eff, Mapping):
                    continue
                ek = str(eff.get("kind") or "")
                amt = float(eff.get("amount") or 0.0) if isinstance(eff.get("amount"), (int, float)) else 0.0
                hits = float(eff.get("hits") or 1.0) if isinstance(eff.get("hits"), (int, float)) else 1.0
                if ek == "damage":
                    if not eff.get("unpowered"):
                        card_hits += max(1.0, hits)
                    card_dmg += max(0.0, amt) * max(1.0, hits)
                    if eff.get("source") == "arrow":
                        arrow_attacks += 1
                elif ek == "block" and not eff.get("unpowered"):
                    card_blk_plays += 1.0
                elif ek == "apply_power" and str(eff.get("power") or "") == "Poison":
                    poison_cards += 1
                elif ek in ("exhaust_other", "exhaust_self"):
                    exhaust_synergy += 1
                elif ek == "channel_orb":
                    orb_channel_cards += 1
                elif ek == "forge":
                    forge_cards += 1

            if card.card_type == "Attack" and card_dmg > best_atk_dmg:
                best_atk_dmg = card_dmg
            if is_strike:
                strike_dmg_sum += max(6.0, card_dmg)
            atk_hits_sum += card_hits
            blk_plays_sum += card_blk_plays

        # Playability factor: energy limits how many drawn cards are played
        avg_cost = (sum(costs) / len(costs)) if costs else 1.1
        max_cost = max(costs) if costs else 1.0
        play_share = min(1.0, base_energy / max(1.0, hand_size * max(0.5, avg_cost)))
        attack_hits_per_turn = max(0.8, atk_hits_sum * draw_rate * play_share)
        block_plays_per_turn = max(0.6, blk_plays_sum * draw_rate * play_share)
        strike_dpt = strike_dmg_sum * draw_rate * play_share

        avg_card_output = max(6.0, (deck_dpt + 1.05 * deck_bpt) / max(1.0, base_energy))
        best_card_output = max(avg_card_output * 1.65, best_atk_dmg * 1.15)

        return _CombatSnapshot(
            hp=hp,
            max_hp=max_hp,
            hp_ratio=hp_ratio,
            combat_hp_rate=combat_hp_rate,
            turns=turns,
            enemy_count=enemy_count,
            extra_enemies=extra_enemies,
            incoming_attack=incoming_attack,
            enemy_hits=enemy_hits,
            deck_dpt=deck_dpt,
            deck_bpt=deck_bpt,
            unblocked_per_turn=unblocked_per_turn,
            fight_pressure=fight_pressure,
            has_boss=has_boss,
            has_elite=has_elite,
            satisfaction=satisfaction,
            gap_boost=gap_boost,
            deck_size=deck_size,
            base_energy=base_energy,
            avg_card_cost=avg_cost,
            max_card_cost=min(4.0, max_cost),
            unupgraded_share=unupgraded / deck_size,
            weak_card_share=weak_cards / deck_size,
            attack_hits_per_turn=attack_hits_per_turn,
            block_plays_per_turn=block_plays_per_turn,
            best_attack_damage=best_atk_dmg,
            avg_card_output=avg_card_output,
            best_card_output=best_card_output,
            strike_dpt=strike_dpt,
            strike_count=strike_count,
            poison_cards=poison_cards,
            exhaust_synergy_cards=exhaust_synergy,
            orb_channel_cards=orb_channel_cards,
            orb_slots=float(context.situation.orb_slots or 0.0),
            star_spender_cards=star_spenders,
            forge_cards=forge_cards,
            osty_attack_cards=osty_attacks,
            arrow_attack_cards=arrow_attacks,
            enemy_status_rate=max(0.0, float(needs.status_cards or 0.0)),
            character=str(world.character or "").upper(),
        )

    def _dmg_to_points(self, damage: float, snap: _CombatSnapshot, dim: str = "frontload") -> float:
        if damage <= 0.0:
            return 0.0
        turns_shaved = _soft_cap(damage / snap.deck_dpt, 1.5, 1.2)
        hp_saved = turns_shaved * snap.unblocked_per_turn * 0.80
        raw = hp_saved * snap.combat_hp_rate * snap.gap_boost[dim] * snap.fight_pressure
        contract_dim = "long_term_growth" if dim == "scaling" else "immediate_power"
        return self.preferences.adjust(raw, contract_dim)

    def _block_to_points(self, block: float, snap: _CombatSnapshot, *, turns_spread: float = 1.0) -> float:
        if block <= 0.0:
            return 0.0
        per_turn_cap = 1.35 * snap.incoming_attack
        usable = _soft_cap(block / max(1.0, turns_spread), per_turn_cap, 0.5 * per_turn_cap) * max(1.0, turns_spread)
        hp_saved = usable * 0.85
        raw = hp_saved * snap.combat_hp_rate * snap.gap_boost["defense"] * snap.fight_pressure
        return self.preferences.adjust(raw, "survival")

    def _raw_value(
        self,
        pid: str,
        fact: Mapping[str, Any],
        world,
        context,
        exchange: Mapping[str, Any],
        campfire: Mapping[str, Any],
        snap: _CombatSnapshot,
        *,
        in_shop: bool,
        _depth: int,
    ) -> Tuple[Optional[float], str, str, bool, Tuple[str, ...]]:
        effects = fact.get("effects") or ()
        if not effects:
            return None, "data_completeness", "", False, ()

        # Special composite: FOUL_POTION has mutually exclusive merchant-throw vs combat use
        effect_kinds = [str(e.get("kind") or "") for e in effects if isinstance(e, Mapping)]
        if "merchant_gain_gold" in effect_kinds and "combat_damage_all_creatures" in effect_kinds:
            gold_amt = float(next(e["amount"] for e in effects if e.get("kind") == "merchant_gain_gold"))
            dmg_amt = float(next(e["amount"] for e in effects if e.get("kind") == "combat_damage_all_creatures"))
            combat_val = max(
                0.0,
                self._dmg_to_points(dmg_amt * snap.enemy_count, snap, dim="aoe")
                - dmg_amt * snap.combat_hp_rate,
            )
            if in_shop and world.gold is not None:
                gold_val = gold_points(float(world.gold), gold_amt, world, exchange)
                if gold_val >= combat_val:
                    return gold_val, "resource_efficiency", f"商店内使用可获得 {gold_amt:g} 金币", True, ()
            return combat_val, "immediate_power", f"战斗内对全体单位造成 {dmg_amt:g} 伤害（含自伤）", True, ()

        total_points = 0.0
        dim_totals: Dict[str, float] = {}
        notes: List[str] = []
        gaps: List[str] = []

        def add(pts: float, dim: str, text: str) -> None:
            nonlocal total_points
            total_points += pts
            dim_totals[dim] = dim_totals.get(dim, 0.0) + abs(pts)
            if text:
                notes.append(text)

        for eff in effects:
            if not isinstance(eff, Mapping):
                return None, "data_completeness", "", False, ()
            kind = str(eff.get("kind") or "")

            if kind == "heal_percent_max_hp":
                pct = float(eff.get("percent") or 0.0)
                heal_amt = snap.max_hp * pct / 100.0
                missing_hp = max(0.0, snap.max_hp - snap.hp)
                if missing_hp > 0.0:
                    # Immediate heal right now via exact resource_exchange
                    pts, _, rgaps = resource_points({"hp": heal_amt}, world, exchange, campfire)
                    if rgaps:
                        return None, "survival", "", False, rgaps
                    # If injured by less than full heal_amt, carrying for later can capture some remainder
                    unused_share = max(0.0, (heal_amt - missing_hp) / max(1.0, heal_amt))
                    reserve = unused_share * heal_amt * 0.45 * snap.combat_hp_rate
                    add(pts + reserve, "survival", f"回复 {pct:g}% 最大生命（约 {heal_amt:.0f} HP，当前 {snap.hp:.0f}/{snap.max_hp:.0f}）")
                else:
                    # At full HP: cannot heal now; carried reserve value for upcoming fights
                    reserve = heal_amt * 0.45 * snap.combat_hp_rate
                    add(reserve, "survival", f"满血保留回复 {pct:g}% 最大生命（约 {heal_amt:.0f} HP，供后续掉血后使用）")

            elif kind == "gain_max_hp":
                amt = float(eff.get("amount") or 0.0)
                pts, _, rgaps = resource_points({"max_hp": amt}, world, exchange, campfire)
                if rgaps:
                    return None, "survival", "", False, rgaps
                add(pts, "survival", f"永久最大生命 +{amt:g}（同时回血并提高后续休息回复）")

            elif kind == "prevent_death_and_heal_percent":
                pct = float(eff.get("percent") or 30.0)
                revive_hp = max(1.0, snap.max_hp * pct / 100.0)
                overkill_buffer = min(0.20 * snap.max_hp, 0.75 * snap.incoming_attack)
                # Lethality risk rises with low HP, poor defense, and Boss/Elite ahead
                hp_risk = _clamp(1.15 - 0.85 * snap.hp_ratio, 0.25, 1.0)
                def_risk = _clamp(1.10 - 0.45 * min(1.5, snap.satisfaction["defense"]), 0.45, 1.15)
                boss_risk = 1.0 + (0.25 if snap.has_boss else 0.0) + (0.15 if snap.has_elite else 0.0)
                # Diminishing value if player already carries Fairy in a Bottle
                existing_fairies = sum(
                    1 for p in (world.potions or ()) if str(p.potion or "").upper() == "FAIRY_IN_A_BOTTLE"
                )
                dup_scale = 0.65 ** existing_fairies
                threshold = float(campfire["heal_below_hp_ratio"])
                hp_pts = float(exchange["hp_points_at_threshold"])
                scale_max = float(exchange["hp_value_scale"]["max"])
                # Priced near brink-of-death HP rate weighted by activation risk
                brink_rate = hp_pts * min(scale_max, max(1.8, threshold / 0.25))
                pts = (revive_hp + overkill_buffer) * brink_rate * hp_risk * def_risk * boss_risk * 0.42 * dup_scale
                add(
                    self.preferences.adjust(pts, "survival"),
                    "survival",
                    f"免死复活并回复 {pct:g}% 最大生命（约 {revive_hp:.0f} HP 容错缓冲）",
                )

            elif kind == "combat_extra_turn":
                extra_turns = float(eff.get("amount") or 1.0)
                # Full extra turn of deck damage + avoiding an enemy hit
                pts = (
                    self._dmg_to_points(snap.deck_dpt * extra_turns, snap, dim="frontload")
                    + self._block_to_points(0.5 * snap.deck_bpt * extra_turns, snap)
                )
                add(pts, "immediate_power", f"战斗中使用额外获得 {extra_turns:g} 个回合")

            elif kind == "deal_damage":
                amt = float(eff.get("amount") or 0.0)
                target = str(eff.get("target") or "single_enemy")
                if target == "all_enemies":
                    total_dmg = amt * snap.enemy_count
                    pts = self._dmg_to_points(total_dmg, snap, dim="aoe")
                    add(pts, "immediate_power", f"全体 {amt:g} 伤害（按当前路径约 {snap.enemy_count:.1f} 敌估 {total_dmg:.0f} 总伤）")
                else:
                    pts = self._dmg_to_points(amt, snap, dim="frontload")
                    add(pts, "immediate_power", f"单体 {amt:g} 爆发伤害")

            elif kind == "gain_block":
                amt = float(eff.get("amount") or 0.0)
                pts = self._block_to_points(amt, snap)
                add(pts, "survival", f"获得 {amt:g} 格挡")

            elif kind == "multiply_block":
                add_mult = float(eff.get("add_multiplier") or 2.0)
                # On a dedicated defensive turn, player generates ~1.3x average deck block
                turn_block = min(1.35 * snap.deck_bpt, 1.15 * snap.incoming_attack)
                gained = turn_block * add_mult * 0.60
                pts = self._block_to_points(gained, snap)
                add(pts, "survival", f"当前格挡翻倍增量（按牌组防守能力估约 +{gained:.0f} 有效格挡）")

            elif kind == "gain_energy":
                amt = float(eff.get("amount") or 0.0)
                energy_need_boost = 1.0 + 0.35 * max(0.0, 1.0 - snap.satisfaction["energy"])
                # Each energy converts roughly 1 extra card play (~avg_card_output)
                equiv_dmg = amt * snap.avg_card_output * 0.80 * energy_need_boost
                pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                add(pts, "resource_efficiency", f"当回合 +{amt:g} 能量")

            elif kind == "draw_cards":
                amt = float(eff.get("amount") or 0.0)
                # Hand selection + playable velocity; concave above 5 cards due to energy/hand limit
                eff_cards = _soft_cap(amt, 4.0, 3.0)
                equiv_dmg = eff_cards * snap.avg_card_output * 0.38 * snap.gap_boost["cycle"]
                pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                add(pts, "long_term_growth", f"抽 {amt:g} 张牌")

            elif kind == "randomize_hand_costs":
                # Snecko Oil: uniform {0,1,2,3} has mean 1.5; helps expensive decks, hurts cheap decks
                cost_delta = snap.avg_card_cost - 1.5
                # Affects ~4 played cards from the refreshed hand
                energy_shift = _clamp(cost_delta * 3.5, -2.2, 2.5)
                pts = self._dmg_to_points(max(0.0, energy_shift) * snap.avg_card_output * 0.70, snap, dim="frontload")
                if energy_shift < 0.0:
                    pts -= abs(energy_shift) * snap.avg_card_output * 0.45 / snap.deck_dpt * snap.unblocked_per_turn * snap.combat_hp_rate
                add(pts, "resource_efficiency", f"手牌随机费用 0-3（牌组均费 {snap.avg_card_cost:.2f}）")

            elif kind == "apply_power":
                p_pts, p_dim, p_note, p_ok = self._score_power_effect(eff, world, exchange, campfire, snap)
                if not p_ok:
                    return None, "data_completeness", "", False, ()
                add(p_pts, p_dim, p_note)

            elif kind == "discover_card":
                pool = str(eff.get("pool") or "")
                free = bool(eff.get("free_this_turn"))
                free_mult = 1.25 if free else 0.75
                if pool == "character_power":
                    # A chosen Power pays off across the whole Boss/Elite fight
                    equiv_dmg = snap.avg_card_output * 1.45 * (snap.turns / 5.0) * free_mult
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="scaling")
                    add(pts, "long_term_growth", "3 选 1 免费能力牌（长战局成长）")
                elif pool == "character_attack":
                    equiv_dmg = max(14.0, snap.avg_card_output * 1.30) * free_mult
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                    add(pts, "immediate_power", "3 选 1 免费攻击牌")
                elif pool == "character_skill":
                    equiv_blk = max(10.0, snap.avg_card_output * 1.15) * free_mult
                    pts = self._block_to_points(equiv_blk, snap)
                    add(pts, "survival", "3 选 1 免费技能牌")
                else:
                    # Colorless 3-choose-1 free
                    equiv_dmg = max(13.0, snap.avg_card_output * 1.25) * free_mult
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                    add(pts, "immediate_power", "3 选 1 免费无色牌")

            elif kind == "generate_cards":
                pool = str(eff.get("pool") or "")
                count = float(eff.get("count") or 1.0)
                free = bool(eff.get("free_this_turn"))
                upgraded = bool(eff.get("upgraded"))
                if pool == "character_one_of_each_type":
                    # Orobic Acid: 1 Attack + 1 Skill + 1 Power all free this turn
                    pts = (
                        self._dmg_to_points(max(10.0, snap.avg_card_output * 0.90), snap, dim="frontload")
                        + self._block_to_points(max(8.0, snap.avg_card_output * 0.80), snap)
                        + self._dmg_to_points(snap.avg_card_output * 1.05 * (snap.turns / 5.0), snap, dim="scaling")
                    )
                    add(pts, "immediate_power", "手牌加入 1 攻 + 1 技 + 1 能力（本回合 0 费）")
                elif pool == "melody_tags":
                    # Bottled Song: 3 free Melody cards (Wah/Cho/Ki)
                    equiv_dmg = count * max(9.0, snap.avg_card_output * 0.85)
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                    add(pts, "immediate_power", f"手牌加入 {count:g} 张免费旋律牌")
                else:
                    # Cosmic Concoction: 3 upgraded Colorless cards (not free)
                    per_card = max(8.0, snap.avg_card_output * (1.05 if free else 0.58) * (1.25 if upgraded else 1.0))
                    pts = self._dmg_to_points(count * per_card, snap, dim="scaling")
                    add(pts, "long_term_growth", f"手牌加入 {count:g} 张{'升级' if upgraded else ''}生成牌")

            elif kind == "add_named_cards":
                card_id = str(eff.get("card") or "").upper()
                count = float(eff.get("count") or 1.0)
                upgraded = bool(eff.get("upgraded"))
                if card_id == "SHIV":
                    dmg_each = 6.0 if upgraded else 4.0
                    pts = self._dmg_to_points(count * dmg_each, snap, dim="frontload")
                    add(pts, "immediate_power", f"手牌加入 {count:g} 张{'升级' if upgraded else ''}小刀（{count * dmg_each:g} 伤害）")
                elif card_id == "SOUL":
                    # Each Soul is 0-cost Exhaust: Draw 2 -> 2 Souls = 4 free draw
                    eff_draw = _soft_cap(count * 2.0, 4.0, 2.5)
                    equiv_dmg = eff_draw * snap.avg_card_output * 0.42 * snap.gap_boost["cycle"]
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                    add(pts, "long_term_growth", f"手牌加入 {count:g} 张灵魂（共 0 费抽 {count * 2:g}）")
                elif card_id == "JOY":
                    # Each Joy is 0-cost Exhaust: +1 Energy, Draw 1
                    equiv_dmg = count * snap.avg_card_output * 0.95
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                    add(pts, "resource_efficiency", f"手牌加入 {count:g} 张喜悦（+{count:g} 能量且抽 {count:g}）")
                else:
                    return None, "data_completeness", "", False, ()

            elif kind == "fill_hand_with_card":
                card_id = str(eff.get("card") or "").upper()
                if card_id == "SADNESS":
                    # Unplayable Retain Status filling ~4-5 hand slots hurts sustained draw in multi-turn fights
                    clog_penalty = max(0.15, (snap.turns - 2.0) * 0.14) * snap.avg_card_output * 0.55
                    pts = -self._dmg_to_points(clog_penalty, snap, dim="frontload")
                    add(pts, "deck_burden", "其余手牌槽填满不可打出保留状态（长战卡手代价）")
                else:
                    return None, "data_completeness", "", False, ()

            elif kind == "exhaust_from_hand":
                # Thinning weak/curse/status cards from hand improves remaining draws in combat
                junk_target = min(3.0, 5.0 * snap.weak_card_share + snap.enemy_status_rate * 1.5)
                synergy_bonus = 1.0 + 0.15 * min(3, snap.exhaust_synergy_cards)
                equiv_dmg = max(4.0, junk_target * snap.avg_card_output * 0.48 * synergy_bonus) * (snap.turns / 5.0)
                pts = self._dmg_to_points(equiv_dmg, snap, dim="scaling")
                add(pts, "long_term_growth", "消耗手牌中任意张牌（精简本场牌库）")

            elif kind == "exhaust_hand_and_draw":
                draw_cnt = float(eff.get("draw_count") or 10.0)
                # Huge refill after playing key cards, discounted for exhausting remaining hand cards
                eff_draw = _soft_cap(draw_cnt * 0.65, 5.0, 3.0)
                equiv_dmg = eff_draw * snap.avg_card_output * 0.44 * snap.gap_boost["cycle"]
                pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                add(pts, "long_term_growth", f"消耗当前手牌并抽 {draw_cnt:g} 张")

            elif kind == "discard_and_draw_any":
                # Selective hand mulligan (~3 weak cards replaced -> ~1.9 effective extra draw quality)
                equiv_dmg = 2.4 * snap.avg_card_output * 0.42 * snap.gap_boost["cycle"]
                pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                add(pts, "long_term_growth", "选择弃置手牌并重抽等量张数（滤牌稳态）")

            elif kind == "shuffle_hand_into_draw_and_draw":
                draw_cnt = float(eff.get("draw_count") or 5.0)
                # Playing good cards first then refilling 5 fresh cards yields ~3.5 effective draw
                equiv_dmg = _soft_cap(draw_cnt * 0.72, 4.0, 2.5) * snap.avg_card_output * 0.44 * snap.gap_boost["cycle"]
                pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                add(pts, "long_term_growth", f"手牌洗回抽牌堆并抽 {draw_cnt:g} 张")

            elif kind == "autoplay_from_draw_pile":
                count = float(eff.get("count") or 3.0)
                # Plays top 3 cards of deck for 0 energy, discounted 0.75 for untargeted/random order
                equiv_dmg = count * snap.avg_card_output * 0.75
                pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                add(pts, "immediate_power", f"免费自动打出抽牌堆顶 {count:g} 张牌")

            elif kind == "tutor_card":
                from_pile = str(eff.get("from_pile") or "draw")
                free = bool(eff.get("free_this_turn"))
                if from_pile == "discard":
                    # Liquid Memories: best played card back to hand at 0 cost
                    equiv_dmg = snap.best_card_output * (1.20 if free else 0.75)
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                    add(pts, "immediate_power", "从弃牌堆检索最强牌回手并本回合 0 费")
                else:
                    # Droplet of Precognition: tutor best card from draw pile (accelerate key Power/Defense)
                    equiv_dmg = snap.best_card_output * 0.92 * snap.gap_boost["cycle"]
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="scaling")
                    add(pts, "long_term_growth", "从抽牌堆精准检索 1 张关键牌入手")

            elif kind == "upgrade_hand":
                # Upgrades ~5 * unupgraded_share cards in hand for the rest of combat
                expected_upgraded = 5.0 * snap.unupgraded_share
                plays_per_card = max(1.0, snap.turns / max(2.5, snap.deck_size / 5.0))
                # Average STS2 card upgrade adds ~3.8 dmg/block equivalent per play
                equiv_dmg = expected_upgraded * 3.8 * min(2.2, plays_per_card)
                pts = self._dmg_to_points(equiv_dmg, snap, dim="scaling")
                add(pts, "long_term_growth", f"本场战斗升级整手牌（牌组未升级占比 {snap.unupgraded_share:.0%}）")

            elif kind == "set_hand_card_free_this_combat":
                # Makes a high-cost card in hand cost 0 for the whole combat
                cycle_plays = max(1.2, snap.turns / max(2.5, snap.deck_size / 5.0))
                saved_energy = max(1.0, snap.max_card_cost * 0.85) * min(2.5, cycle_plays)
                equiv_dmg = saved_energy * snap.avg_card_output * 0.65
                pts = self._dmg_to_points(equiv_dmg, snap, dim="scaling")
                add(pts, "resource_efficiency", f"令 1 张手牌本场战斗 0 费（牌组最高费 {snap.max_card_cost:g}）")

            elif kind == "add_replay_to_tagged_cards":
                tag = str(eff.get("tag") or "")
                amt = float(eff.get("amount") or 1.0)
                if tag == "Strike":
                    bonus_dmg = snap.strike_dpt * amt * snap.turns * 0.85
                    pts = self._dmg_to_points(bonus_dmg, snap, dim="scaling")
                    add(pts, "long_term_growth", f"所有打击牌额外打出 {amt:g} 次（牌组含 {snap.strike_count} 张打击牌）")
                else:
                    return None, "data_completeness", "", False, ()

            elif kind == "summon_osty":
                amt = float(eff.get("amount") or 15.0)
                # Osty HP absorbs incoming damage like durable block + empowers Osty attacks
                blk_pts = self._block_to_points(amt * 0.95, snap, turns_spread=1.5)
                osty_bonus = self._dmg_to_points(amt * 0.45 * min(2, snap.osty_attack_cards), snap, dim="frontload")
                add(blk_pts + osty_bonus, "survival", f"召唤 {amt:g} 生命奥斯提（承伤并强化奥斯提攻击）")

            elif kind == "forge":
                amt = float(eff.get("amount") or 15.0)
                # Forge creates/buffs Sovereign Blade; ~1.4 plays without extra Forge cards, up to 2.2 with Forge deck
                plays = 1.35 + 0.25 * min(3, snap.forge_cards)
                pts = self._dmg_to_points(amt * plays * 0.80, snap, dim="scaling")
                add(pts, "immediate_power", f"锻造 +{amt:g}（强化统御之刃，约 +{amt * plays:.0f} 战局总伤）")

            elif kind == "gain_stars":
                amt = float(eff.get("amount") or 3.0)
                if snap.star_spender_cards <= 0:
                    add(0.0, "resource_efficiency", f"获得 {amt:g} 颗星（当前牌组无耗星牌）")
                else:
                    util = min(1.0, 0.55 + 0.15 * snap.star_spender_cards)
                    equiv_dmg = amt * 6.5 * util
                    pts = self._dmg_to_points(equiv_dmg, snap, dim="frontload")
                    add(pts, "resource_efficiency", f"获得 {amt:g} 颗星（牌组含 {snap.star_spender_cards} 张耗星牌）")

            elif kind == "add_orb_slots":
                amt = float(eff.get("amount") or 2.0)
                if snap.orb_channel_cards <= 0 and snap.character != "DEFECT":
                    add(0.0, "long_term_growth", f"+{amt:g} 充能球栏位（当前牌组无充能球）")
                else:
                    orb_rate = min(1.0, 0.35 + 0.15 * snap.orb_channel_cards)
                    passive_value = amt * 4.5 * max(1.0, snap.turns - 1.5) * orb_rate
                    pts = self._dmg_to_points(passive_value * 0.6, snap, dim="scaling") + self._block_to_points(passive_value * 0.4, snap, turns_spread=max(1.0, snap.turns - 1.5))
                    add(pts, "long_term_growth", f"+{amt:g} 充能球栏位")

            elif kind == "channel_orb_per_slot":
                orb = str(eff.get("orb") or "DARK").upper()
                if orb != "DARK":
                    return None, "data_completeness", "", False, ()
                slots = snap.orb_slots
                if slots <= 0.0:
                    add(0.0, "long_term_growth", "每个充能球栏位生成 1 个黑暗充能球（当前无充能球栏位）")
                else:
                    # Each Dark Orb starts at 6 and charges 6/turn for ~2.5 turns before evoking (~21 dmg each)
                    charge_turns = min(3.0, max(1.5, snap.turns * 0.45))
                    total_dmg = slots * (6.0 + 6.0 * charge_turns) * 0.72
                    pts = self._dmg_to_points(total_dmg, snap, dim="scaling")
                    add(pts, "long_term_growth", f"每个充能球栏位生成 1 个黑暗充能球（{slots:g} 槽）")

            elif kind == "fill_random_potions":
                if _depth >= 1:
                    # Avoid recursion when Entropic Brew evaluates the pool or slot cost
                    add(0.0, "resource_efficiency", "随机填满空药水栏位")
                else:
                    rarity_odds = eff.get("rarity_odds") or {"common": 0.65, "uncommon": 0.25, "rare": 0.10}
                    mean_val = self._expected_random_potion_value(
                        world, context, exchange, campfire, snap, rarity_odds, _depth=_depth + 1
                    )
                    held_count = len(world.potions or ())
                    max_slots = int(world.max_potion_slots) if world.max_potion_slots is not None else 3
                    if world.max_potion_slots is None:
                        gaps.append("potion:max_slots_unknown")
                    # When bought and drunk: if slots available, refills all empty slots (including its own);
                    # if belt is full, replacing 1 slot refills only 1 slot.
                    slots_filled = max(1, max_slots - held_count)
                    pts = mean_val * slots_filled
                    add(pts, "resource_efficiency", f"随机填满 {slots_filled} 个药水槽（按单瓶期望 {mean_val:.2f} 折算）")

            else:
                return None, "data_completeness", "", False, ()

        primary_dim = max(dim_totals.items(), key=lambda kv: kv[1])[0] if dim_totals else "immediate_power"
        return total_points, primary_dim, "；".join(notes), True, tuple(gaps)

    def _score_power_effect(
        self,
        eff: Mapping[str, Any],
        world,
        exchange: Mapping[str, Any],
        campfire: Mapping[str, Any],
        snap: _CombatSnapshot,
    ) -> Tuple[float, str, str, bool]:
        power = str(eff.get("power") or "")
        amt = float(eff.get("amount") or 0.0)
        target = str(eff.get("target") or "self")

        if power == "Strength":
            total_dmg = amt * snap.attack_hits_per_turn * snap.turns * 0.85
            return self._dmg_to_points(total_dmg, snap, dim="scaling"), "long_term_growth", f"整场战斗 +{amt:g} 力量", True

        if power == "TemporaryStrength":
            peak_hits = max(2.0, snap.attack_hits_per_turn * 1.35)
            total_dmg = amt * peak_hits
            return self._dmg_to_points(total_dmg, snap, dim="frontload"), "immediate_power", f"本回合 +{amt:g} 力量", True

        if power == "Dexterity":
            total_blk = amt * snap.block_plays_per_turn * snap.turns * 0.80
            return self._block_to_points(total_blk, snap, turns_spread=snap.turns), "survival", f"整场战斗 +{amt:g} 敏捷", True

        if power == "TemporaryDexterity":
            peak_blk_plays = max(1.8, snap.block_plays_per_turn * 1.35)
            total_blk = amt * peak_blk_plays
            return self._block_to_points(total_blk, snap), "survival", f"本回合 +{amt:g} 敏捷", True

        if power == "Focus":
            if snap.orb_channel_cards <= 0 and snap.character != "DEFECT":
                return 0.0, "long_term_growth", f"+{amt:g} 集中（当前牌组无充能球）", True
            active_orbs = min(max(1.5, snap.orb_slots), 1.0 + 0.55 * snap.orb_channel_cards)
            total_out = amt * active_orbs * snap.turns * 0.80
            pts = (
                self._dmg_to_points(total_out * 0.55, snap, dim="scaling")
                + self._block_to_points(total_out * 0.45, snap, turns_spread=snap.turns)
            )
            return pts, "long_term_growth", f"整场战斗 +{amt:g} 集中（约 {active_orbs:.1f} 球受益）", True

        if power == "Ritual":
            # +amt Strength at end of every turn -> amt * T * (T - 1) / 2 Strength-turns
            str_turns = amt * snap.turns * max(1.0, snap.turns - 1.0) / 2.0
            total_dmg = str_turns * snap.attack_hits_per_turn * 0.75
            return self._dmg_to_points(total_dmg, snap, dim="scaling"), "long_term_growth", f"获得 {amt:g} 层仪式（每回合末 +{amt:g} 力量）", True

        if power == "Thorns":
            total_dmg = amt * snap.enemy_hits * snap.turns * 0.85
            return self._dmg_to_points(total_dmg, snap, dim="frontload"), "immediate_power", f"整场战斗 {amt:g} 层荆棘（敌均 {snap.enemy_hits:.1f} 段/回合）", True

        if power == "Plating":
            # Grants amt, amt-1, ... unpowered block at end of turn
            n_turns = min(int(amt), max(1, int(round(snap.turns))))
            total_blk = sum(max(0.0, amt - t) for t in range(n_turns)) * 0.80
            return self._block_to_points(total_blk, snap, turns_spread=max(1.0, float(n_turns))), "survival", f"获得 {amt:g} 层护甲片（持续回合末给格挡）", True

        if power == "BlockNextTurn":
            return self._block_to_points(amt, snap), "survival", f"下回合额外获得 {amt:g} 格挡", True

        if power == "Regen":
            # Heals amt + (amt-1) + ... over combat turns
            n_turns = min(int(amt), max(1, int(round(snap.turns))))
            heal_amt = sum(max(0.0, amt - t) for t in range(n_turns))
            # Combat heal offsets combat damage even when entering full HP
            pts, _, _ = resource_points({"hp": heal_amt}, world, exchange, campfire)
            combat_floor = heal_amt * 0.72 * snap.combat_hp_rate
            return max(pts * 0.90, combat_floor), "survival", f"获得 {amt:g} 层再生（战局内共回约 {heal_amt:.0f} 生命）", True

        if power == "Vulnerable":
            dur = min(amt, snap.turns)
            target_mult = 1.0 + 0.30 * snap.extra_enemies if target == "all_enemies" else 1.0
            bonus_dmg = 0.50 * snap.deck_dpt * dur * 0.78 * target_mult
            return self._dmg_to_points(bonus_dmg, snap, dim="frontload"), "immediate_power", f"施加 {amt:g} 层易伤", True

        if power == "Weak":
            dur = min(amt, snap.turns)
            share = 1.0 if target == "all_enemies" else (1.0 if snap.extra_enemies <= 0.1 else 0.70)
            prevented = 0.25 * snap.incoming_attack * share * dur * 0.82
            return self._block_to_points(prevented, snap, turns_spread=max(1.0, dur)), "survival", f"施加 {amt:g} 层虚弱", True

        if power == "Shrink":
            dur = min(amt, snap.turns)
            pct = float(eff.get("damage_decrease_percent") or 30.0) / 100.0
            share = 1.0 if snap.extra_enemies <= 0.1 else 0.72
            prevented = pct * snap.incoming_attack * share * dur * 0.85
            return self._block_to_points(prevented, snap, turns_spread=max(1.0, dur)), "survival", f"令目标 {dur:g} 回合攻击伤害降低 {pct * 100:g}%", True

        if power == "TemporaryStrengthLoss":
            # Shackling Potion: all enemies lose 7 Strength for 1 peak turn
            prevented = min(1.35 * snap.incoming_attack, amt * snap.enemy_hits) * 0.90
            return self._block_to_points(prevented, snap), "survival", f"全体敌人本回合 -{amt:g} 力量", True

        if power == "Poison":
            n_turns = min(int(amt), max(1, int(round(snap.turns))))
            total_dmg = sum(max(0.0, amt - t) for t in range(n_turns)) * 0.82
            if snap.poison_cards > 0:
                total_dmg *= 1.15
            return self._dmg_to_points(total_dmg, snap, dim="scaling"), "long_term_growth", f"施加 {amt:g} 层中毒（约 {total_dmg:.0f} 等效伤害）", True

        if power == "Demise":
            # Powdered Demise: 9 unblockable HP loss at end of every enemy turn (no decay)
            total_dmg = amt * snap.turns * 0.78
            return self._dmg_to_points(total_dmg, snap, dim="scaling"), "long_term_growth", f"目标每回合末失去 {amt:g} 生命（约 {total_dmg:.0f} 总伤）", True

        if power == "Doom":
            # Kills enemy when HP <= Doom at end of enemy turn (~0.82x immediate burst damage)
            return self._dmg_to_points(amt * 0.82, snap, dim="frontload"), "immediate_power", f"施加 {amt:g} 层灾厄", True

        if power == "Intangible":
            peak_dmg = 1.45 * snap.incoming_attack
            prevented = max(8.0, peak_dmg - snap.enemy_hits) * amt
            return self._block_to_points(prevented, snap, turns_spread=max(1.0, amt)), "survival", f"获得 {amt:g} 层无实体（挡下高压爆发回合）", True

        if power == "Buffer":
            hit_size = max(10.0, 1.15 * snap.incoming_attack / max(1.0, snap.enemy_hits * 0.7))
            return self._block_to_points(hit_size * amt, snap), "survival", f"获得 {amt:g} 层缓冲（抵消下次生命损失）", True

        if power == "Duplication":
            # Plays best card in hand twice for 0 energy
            equiv_dmg = snap.best_card_output * amt * 1.10
            return self._dmg_to_points(equiv_dmg, snap, dim="frontload"), "immediate_power", f"下 {amt:g} 张牌额外打出 1 次", True

        if power == "Gigantification":
            mult = float(eff.get("damage_multiplier") or 3.0)
            bonus_dmg = (mult - 1.0) * snap.best_attack_damage * amt * 0.90
            return self._dmg_to_points(bonus_dmg, snap, dim="frontload"), "immediate_power", f"下张攻击牌伤害 x{mult:g}（按牌组最高单攻 {snap.best_attack_damage:g} 估）", True

        if power == "Clarity":
            dur = min(amt, max(1.0, snap.turns - 1.0))
            per_turn = float(eff.get("extra_draw_per_turn") or 1.0)
            equiv_dmg = dur * per_turn * snap.avg_card_output * 0.36 * snap.gap_boost["cycle"]
            return self._dmg_to_points(equiv_dmg, snap, dim="scaling"), "long_term_growth", f"后续 {dur:g} 回合每回合多抽 {per_turn:g} 张", True

        if power == "Radiance":
            dur = min(amt, max(1.0, snap.turns - 1.0))
            per_turn = float(eff.get("energy_per_turn") or 1.0)
            energy_need_boost = 1.0 + 0.35 * max(0.0, 1.0 - snap.satisfaction["energy"])
            equiv_dmg = dur * per_turn * snap.avg_card_output * 0.72 * energy_need_boost
            return self._dmg_to_points(equiv_dmg, snap, dim="scaling"), "resource_efficiency", f"后续 {dur:g} 回合每回合 +{per_turn:g} 能量", True

        if power == "RetainHand":
            dur = min(amt, snap.turns)
            # Preserves defensive / combo cards across turns (~1.1 effective cards per retained turn)
            equiv_blk = dur * snap.avg_card_output * 0.62
            return self._block_to_points(equiv_blk, snap, turns_spread=max(1.0, dur)), "survival", f"保留手牌 {dur:g} 回合", True

        if power == "Aim":
            if snap.arrow_attack_cards <= 0 and snap.character != "FOOL":
                return 0.0, "immediate_power", f"+{amt:g} 瞄准（当前牌组无箭矢攻击）", True
            util = min(1.0, 0.45 + 0.20 * snap.arrow_attack_cards)
            return self._dmg_to_points(amt * util, snap, dim="frontload"), "immediate_power", f"下次箭矢攻击 +{amt:g} 伤害", True

        return 0.0, "data_completeness", "", False

    def _expected_random_potion_value(
        self,
        world,
        context,
        exchange: Mapping[str, Any],
        campfire: Mapping[str, Any],
        snap: _CombatSnapshot,
        rarity_odds: Mapping[str, Any],
        *,
        _depth: int,
    ) -> float:
        """Exact rarity-weighted mean value of one random out-of-combat potion."""
        char_pool = snap.character.lower()
        buckets: Dict[str, List[float]] = {"common": [], "uncommon": [], "rare": []}
        for pid, fact in self._potions.items():
            if pid == "ENTROPIC_BREW" or not self._is_scorable_fact(fact):
                continue
            pool = str(fact.get("pool") or "shared").lower()
            rarity = str(fact.get("rarity") or "").lower()
            if rarity not in buckets:
                continue
            if pool != "shared" and pool != char_pool:
                continue
            pts, _, _, ok, _ = self._raw_value(
                pid, fact, world, context, exchange, campfire, snap, in_shop=False, _depth=_depth
            )
            if ok and pts is not None:
                buckets[rarity].append(max(0.0, pts))

        total_w = 0.0
        weighted = 0.0
        for rarity, vals in buckets.items():
            if not vals:
                continue
            w = float(rarity_odds.get(rarity, 0.0) or 0.0)
            if w > 0.0:
                weighted += w * (sum(vals) / len(vals))
                total_w += w
        return (weighted / total_w) if total_w > 0.0 else 0.0
