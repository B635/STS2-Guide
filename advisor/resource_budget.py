"""Pure cross-decision resource budgets derived from one WorldState."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from advisor.choice_effects import AssessmentDraft, ChoiceEffect, EffectBundle
from advisor.decision_core import WorldState
from storage.relational import RelationalRepository

if TYPE_CHECKING:
    from advisor.deck_edit_value import DeckUpgradeValuer


RecoveryValue = Callable[[int, int, int], tuple[float, str]]


@dataclass(frozen=True)
class HealthBudget:
    hp: int | None
    max_hp: int | None
    safety_floor: int | None
    spendable_hp: int | None
    pressure: float

    @property
    def known(self) -> bool:
        return (
            self.hp is not None
            and self.max_hp is not None
            and self.safety_floor is not None
        )


@dataclass(frozen=True)
class GoldBudget:
    current: int | None

    @property
    def known(self) -> bool:
        return self.current is not None


@dataclass(frozen=True)
class PotionBudget:
    occupied_slots: int
    max_slots: int | None
    free_slots: int | None
    slot_identity_valid: bool
    potion_ids: tuple[str, ...]

    @property
    def known(self) -> bool:
        return self.max_slots is not None and self.slot_identity_valid


@dataclass(frozen=True)
class ResourceBudget:
    health: HealthBudget
    gold: GoldBudget
    potions: PotionBudget


def _route_pressure(world: WorldState) -> float:
    if world.map is None:
        return 0.0
    node_by_id = {node.node_id: node for node in world.map.nodes}
    frontier = list(world.map.available_next_node_ids)
    visited: set[str] = set()
    pressure = 0.0
    weights = (1.0, 0.6, 0.3)
    danger = {"MONSTER": 0.35, "ELITE": 1.1, "BOSS": 1.5}
    for depth, weight in enumerate(weights):
        next_frontier: list[str] = []
        kinds: list[str] = []
        for node_id in frontier:
            if node_id in visited:
                continue
            visited.add(node_id)
            node = node_by_id.get(node_id)
            if node is None:
                continue
            kinds.append(node.kind.upper())
            next_frontier.extend(node.edges)
        if kinds:
            pressure += (
                sum(danger.get(kind, 0.0) for kind in kinds)
                / len(kinds)
                * weight
            )
        frontier = next_frontier
        if not frontier:
            break
    return round(max(0.0, min(3.0, pressure)), 4)


def build_resource_budget(world: WorldState) -> ResourceBudget:
    pressure = _route_pressure(world)
    hp = (
        world.hp
        if isinstance(world.hp, int) and not isinstance(world.hp, bool)
        else None
    )
    max_hp = (
        world.max_hp
        if isinstance(world.max_hp, int)
        and not isinstance(world.max_hp, bool)
        else None
    )
    safety_floor = None
    spendable = None
    if hp is not None and max_hp is not None and 0 <= hp <= max_hp and max_hp > 0:
        ratio = 0.30 + min(0.20, pressure * 0.08)
        if world.route_mode == "survival":
            ratio += 0.10
        safety_floor = min(max_hp, max(1, math.ceil(max_hp * ratio)))
        spendable = max(0, hp - safety_floor)

    slots = [potion.slot for potion in world.potions]
    slot_identity_valid = (
        len(slots) == len(set(slots))
        and all(slot >= 0 for slot in slots)
    )
    max_slots = (
        world.max_potion_slots
        if isinstance(world.max_potion_slots, int)
        and not isinstance(world.max_potion_slots, bool)
        and world.max_potion_slots >= 0
        else None
    )
    if max_slots is not None:
        slot_identity_valid = slot_identity_valid and all(
            slot < max_slots for slot in slots
        )
    free_slots = (
        max(0, max_slots - len(slots))
        if max_slots is not None and slot_identity_valid
        else None
    )
    gold = (
        world.gold
        if isinstance(world.gold, int)
        and not isinstance(world.gold, bool)
        and world.gold >= 0
        else None
    )
    return ResourceBudget(
        health=HealthBudget(
            hp=hp,
            max_hp=max_hp,
            safety_floor=safety_floor,
            spendable_hp=spendable,
            pressure=pressure,
        ),
        gold=GoldBudget(current=gold),
        potions=PotionBudget(
            occupied_slots=len(slots),
            max_slots=max_slots,
            free_slots=free_slots,
            slot_identity_valid=slot_identity_valid,
            potion_ids=tuple(potion.potion for potion in world.potions),
        ),
    )


def score_price(
    draft: AssessmentDraft,
    budget: ResourceBudget,
    price: object,
) -> None:
    if (
        isinstance(price, bool)
        or not isinstance(price, int)
        or price < 0
    ):
        draft.gap("resource:actual_price_missing")
        return
    if not budget.gold.known:
        draft.gap("resource:gold_missing")
        return
    current = int(budget.gold.current or 0)
    if price > current:
        draft.gap("resource:eligibility_gold_inconsistent")
        return
    if price == 0:
        draft.add(
            "gold_cost_free",
            3.0,
            "该选项不消耗金币。",
            "resource_efficiency",
        )
        return
    spent_ratio = price / max(1, current)
    delta = -min(18.0, 3.0 + 12.0 * spent_ratio)
    draft.add(
        "gold_liquidity_cost",
        delta,
        "按当前真实价格计入购买后的金币灵活性。",
        "resource_efficiency",
    )
    remaining = current - price
    if remaining < 50:
        draft.add(
            "gold_low_liquidity",
            -3.0,
            "购买后剩余金币很少。",
            "resource_efficiency",
        )


def _exact_amount(effect: ChoiceEffect) -> float | None:
    return effect.amount if effect.certainty == "exact" else None


def _combined_resource_effects(
    draft: AssessmentDraft,
    bundle: EffectBundle,
) -> tuple[ChoiceEffect, ...]:
    """Coalesce same-direction deltas; the envelope is not an execution trace."""
    numeric: dict[str, list[ChoiceEffect]] = {}
    other = []
    for effect in bundle.effects:
        if effect.certainty == "exact" and effect.kind in {
            "hp_delta", "max_hp_delta", "gold_delta",
        }:
            numeric.setdefault(effect.kind, []).append(effect)
        else:
            other.append(effect)
    health_changed = {
        kind for kind in ("hp_delta", "max_hp_delta")
        if any(effect.amount != 0 for effect in numeric.get(kind, ()))
    }
    if len(health_changed) == 2:
        draft.gap("resource:coupled_health_effects_unmodeled")
    for kind, effects in sorted(numeric.items()):
        amounts = [float(effect.amount or 0) for effect in effects]
        if min(amounts) < 0 < max(amounts):
            draft.gap(f"resource:{kind}:order_unmodeled")
            continue
        if len(health_changed) == 2 and kind in health_changed:
            continue
        other.append(replace(effects[0], amount=sum(amounts)))
    return tuple(other)


def score_resource_effects(
    draft: AssessmentDraft,
    budget: ResourceBudget,
    bundle: EffectBundle,
    *,
    replacement_supported: bool = False,
    recovery_value: RecoveryValue | None = None,
) -> None:
    effects = _combined_resource_effects(draft, bundle)
    adds = [effect for effect in effects
            if effect.kind == "add_potion" and effect.certainty == "exact"]
    removes = [effect for effect in effects
               if effect.kind == "remove_potion" and effect.certainty == "exact"]
    if adds and removes:
        draft.gap("resource:potion_order_unmodeled")
    free_slots = int(budget.potions.free_slots or 0)
    inventory = Counter(budget.potions.potion_ids)
    if budget.potions.known and len(adds) > int(budget.potions.max_slots or 0):
        draft.gap("resource:potion_capacity_exceeded")
    for effect in effects:
        if effect.certainty != "exact":
            draft.gap(
                f"effect:{effect.kind}:"
                f"{effect.certainty}:{effect.source_code}"
            )
            continue
        amount = _exact_amount(effect)
        if effect.kind == "hp_delta":
            if not budget.health.known or amount is None:
                draft.gap("resource:hp_missing")
                continue
            hp = int(budget.health.hp or 0)
            max_hp = int(budget.health.max_hp or 0)
            after = max(0, min(max_hp, hp + int(amount)))
            effective = after - hp
            if amount >= 0 and recovery_value is not None:
                delta, message = recovery_value(hp, max_hp, effective)
                draft.add("hp_recovery", delta, message, "survival")
            elif effective > 0:
                urgency = 1.0 + budget.health.pressure
                draft.add(
                    "hp_recovery",
                    min(22.0, effective / max(1, max_hp) * 40.0 * urgency),
                    "按缺失生命和近期真实路线压力计算恢复价值。",
                    "survival",
                )
            elif effective < 0:
                floor = int(budget.health.safety_floor or 1)
                draft.add(
                    "hp_cost",
                    -min(30.0, abs(effective) / max(1, max_hp) * 45.0),
                    "该选项会消耗当前生命。",
                    "survival",
                )
                if after < floor:
                    draft.safety_violation = True
                    draft.add(
                        "hp_safety_floor_violation",
                        -80.0,
                        "该选项会使生命低于当前安全底线。",
                        "survival",
                    )
        elif effect.kind == "max_hp_delta":
            if not budget.health.known or amount is None:
                draft.gap("resource:max_hp_missing")
                continue
            after_max = int(budget.health.max_hp or 0) + int(amount)
            if after_max <= 0:
                draft.gap("resource:max_hp_effect_infeasible")
                continue
            if amount < 0 and min(int(budget.health.hp or 0), after_max) < int(
                budget.health.safety_floor or 1
            ):
                draft.safety_violation = True
                draft.add(
                    "hp_safety_floor_violation", -80.0,
                    "最大生命降低后无法维持当前安全底线。", "survival",
                )
            delta = max(-20.0, min(20.0, amount * 1.4))
            draft.add(
                "max_hp_change",
                delta,
                "最大生命变化影响后续整局生存空间。",
                "long_term_growth",
            )
        elif effect.kind == "gold_delta":
            if not budget.gold.known or amount is None:
                draft.gap("resource:gold_missing")
                continue
            if int(budget.gold.current or 0) + int(amount) < 0:
                draft.gap("resource:gold_effect_infeasible")
                continue
            draft.add(
                "gold_change",
                max(-18.0, min(18.0, amount / 12.0)),
                "金币变化按当前局资源灵活性计入。",
                "resource_efficiency",
            )
        elif effect.kind == "add_potion":
            if adds and removes:
                continue
            if effect.amount not in (None, 1):
                draft.gap("resource:potion_quantity_unmodeled")
                continue
            if not budget.potions.known:
                draft.gap("resource:potion_slots_missing")
            elif free_slots > 0:
                free_slots -= 1
                draft.add(
                    "potion_free_slot",
                    5.0,
                    "当前存在空药水槽。",
                    "resource_efficiency",
                )
            elif replacement_supported:
                draft.add(
                    "potion_replacement_cost",
                    -3.0,
                    "药水槽已满，计入替换现有药水的机会成本。",
                    "resource_efficiency",
                )
            else:
                draft.gap(
                    "resource:potion_capacity_exceeded" if len(adds) > 1
                    else "resource:potion_replacement_unresolved"
                )
        elif effect.kind == "remove_potion":
            if adds and removes:
                continue
            if effect.amount not in (None, 1):
                draft.gap("resource:potion_quantity_unmodeled")
                continue
            if not budget.potions.known:
                draft.gap("resource:potion_slots_missing")
            elif effect.target_mode != "specific" or not effect.entity_id:
                draft.gap("resource:potion_remove_target_unresolved")
            elif inventory[effect.entity_id] <= 0:
                draft.gap("resource:potion_remove_target_missing")
            else:
                inventory[effect.entity_id] -= 1


def contains_kind(effects: Iterable[ChoiceEffect], kind: str) -> bool:
    return any(effect.kind == kind for effect in effects)


_RELIC_FITNESS_TO_EVENT_SCALE = 6.0
_BLOCKING_RELIC_GAP_PREFIXES = (
    "relic_fact_missing:",
    "relic_fact_unreviewed:",
    "relic_mechanic_unsupported:",
    "relic_choice:between_fights_unmodeled:",
    "relic_choice:obtain_unmodeled:",
)


def _bundle_health_totals(bundle: EffectBundle) -> tuple[int, int]:
    hp_total = 0
    max_hp_total = 0
    for effect in bundle.effects:
        if effect.certainty != "exact" or effect.amount is None:
            continue
        if effect.kind == "hp_delta":
            hp_total += int(effect.amount)
        elif effect.kind == "max_hp_delta":
            max_hp_total += int(effect.amount)
    return hp_total, max_hp_total


def _score_relic_effect(
    draft: AssessmentDraft,
    budget: ResourceBudget,
    effect: ChoiceEffect,
    world: WorldState,
    repository: RelationalRepository,
    *,
    bundle_hp_delta: int,
    bundle_max_hp_delta: int,
    relic_valuation: tuple[float | None, Mapping[str, Any], tuple[str, ...]] | None,
    fitness_scale: float = _RELIC_FITNESS_TO_EVENT_SCALE,
) -> None:
    if not effect.entity_id:
        draft.gap(f"effect:{effect.kind}:entity_missing")
        return
    entity = repository.find_relic(effect.entity_id)
    if entity is None:
        draft.gap(f"unknown_relic:{effect.entity_id}")
        return
    relic_id = str(effect.entity_id).strip().upper()
    if (
        effect.kind == "add_relic"
        and relic_valuation is not None
        and repository.find_assembly_fact("relics", relic_id) is not None
    ):
        baseline, values, context_gaps = relic_valuation
        value = values.get(relic_id)
        if baseline is None or value is None or value.raw is None:
            for gap in (
                *(value.gaps if value is not None else ()),
                *context_gaps,
            ) or (f"relic:valuation_unavailable:{relic_id}",):
                draft.gap(gap)
            return

        deck_delta = float(value.raw) - float(baseline)
        res_delta = 0.0
        if value.resources:
            relic_hp = float(value.resources.get("hp") or 0.0)
            relic_max_hp = float(value.resources.get("max_hp") or 0.0)
            if budget.health.known:
                hp = int(budget.health.hp or 0)
                max_hp = int(budget.health.max_hp or 0)
                floor = int(budget.health.safety_floor or 1)
                if relic_max_hp < 0:
                    after_max = max_hp + min(0, bundle_max_hp_delta) + int(relic_max_hp)
                    if after_max <= 0:
                        draft.gap("resource:max_hp_effect_infeasible")
                        return
                    if min(hp, after_max) < floor and not draft.safety_violation:
                        draft.safety_violation = True
                        draft.add(
                            "hp_safety_floor_violation",
                            -80.0,
                            "获得该遗物的最大生命代价无法维持当前安全底线。",
                            "survival",
                        )
                if relic_hp < 0:
                    after_hp = max(0, min(max_hp, hp + min(0, bundle_hp_delta) + int(relic_hp)))
                    if after_hp < floor and not draft.safety_violation:
                        draft.safety_violation = True
                        draft.add(
                            "hp_safety_floor_violation",
                            -80.0,
                            "获得该遗物的生命代价会使生命低于当前安全底线。",
                            "survival",
                        )

            from advisor.resource_exchange import (
                CAMPFIRE_KEY,
                PARAMETERS_KEY as EXCHANGE_KEY,
                parameter_gaps,
                resource_points,
            )

            exchange = repository.mechanic_constant(EXCHANGE_KEY)
            campfire = repository.mechanic_constant(CAMPFIRE_KEY)
            exchange_gaps = parameter_gaps(exchange, campfire)
            if exchange_gaps:
                for gap in exchange_gaps:
                    draft.gap(gap)
                return
            res_delta, _, res_gaps = resource_points(
                value.resources,
                world,
                exchange,
                campfire,
            )
            if res_gaps:
                for gap in res_gaps:
                    draft.gap(gap)
                return

        unmodeled_gaps = tuple(
            gap for gap in value.gaps
            if gap.startswith(_BLOCKING_RELIC_GAP_PREFIXES)
        )
        if unmodeled_gaps and abs(deck_delta) < 1e-9 and not value.resources:
            for gap in unmodeled_gaps:
                draft.gap(gap)
            return

        scaled = max(
            -25.0,
            min(25.0, (deck_delta + res_delta) * fitness_scale),
        )
        name = str(entity.get("name") or relic_id)
        notes = "，".join(value.notes) if getattr(value, "notes", None) else ""
        message = (
            f"按结构化遗物评估计入 {name}"
            + (f"（{notes}）" if notes else "的当前局面价值。")
        )
        draft.add(
            "relic_change",
            scaled,
            message,
            "long_term_growth" if scaled >= 0 else "survival",
        )
        for gap in (*value.gaps, *context_gaps):
            draft.gap(gap, blocking=False)
        return

    delta = 8.0 if effect.kind == "add_relic" else -8.0
    draft.add(
        "relic_change",
        delta,
        "按结构化遗物身份计入长期资源变化。",
        "long_term_growth",
    )


def score_effect_bundle(
    draft: AssessmentDraft,
    budget: ResourceBudget,
    bundle: EffectBundle,
    world: WorldState,
    repository: RelationalRepository,
    *,
    upgrades: DeckUpgradeValuer,
    replacement_supported: bool = False,
    recovery_value: RecoveryValue | None = None,
    relic_valuation: tuple[float | None, Mapping[str, Any], tuple[str, ...]] | None = None,
    deck_fitness_scale: float | None = None,
) -> None:
    """Score an allowlisted effect bundle without interpreting any text."""
    score_resource_effects(
        draft,
        budget,
        bundle,
        replacement_supported=replacement_supported,
        recovery_value=recovery_value,
    )
    from advisor.deck_edit_value import score_deck_effect

    # EventPolicy uses Event-scale resource deltas (hp/gold/relics ~6x DeckFitness);
    # CampfirePolicy supplies a 1x DeckFitness-scale recovery_value.
    fitness_scale = (
        float(deck_fitness_scale)
        if deck_fitness_scale is not None
        else (1.0 if recovery_value is not None else _RELIC_FITNESS_TO_EVENT_SCALE)
    )
    bundle_hp_delta, bundle_max_hp_delta = _bundle_health_totals(bundle)
    for effect in bundle.effects:
        if effect.certainty != "exact":
            continue
        if effect.kind in {
            "add_card",
            "remove_card",
            "upgrade_card",
            "transform_card",
        }:
            score_deck_effect(
                draft, effect, world, repository,
                upgrades=upgrades,
                fitness_scale=fitness_scale,
            )
        elif effect.kind in {"add_relic", "remove_relic"}:
            _score_relic_effect(
                draft,
                budget,
                effect,
                world,
                repository,
                bundle_hp_delta=bundle_hp_delta,
                bundle_max_hp_delta=bundle_max_hp_delta,
                relic_valuation=relic_valuation,
                fitness_scale=fitness_scale,
            )
        elif effect.kind in {"add_potion", "remove_potion"}:
            if not effect.entity_id:
                draft.gap(f"effect:{effect.kind}:entity_missing")
                continue
            entity = repository.find_entity("potions", effect.entity_id)
            if entity is None:
                draft.gap(f"unknown_potion:{effect.entity_id}")
                continue
            draft.add(
                "potion_inventory_change",
                3.0 if effect.kind == "add_potion" else -3.0,
                "按结构化药水身份计入一次性资源变化。",
                "resource_efficiency",
            )
        elif effect.kind == "start_combat":
            if not budget.health.known:
                draft.gap("resource:hp_missing")
                continue
            hp_ratio = float(budget.health.hp or 0) / max(
                1,
                int(budget.health.max_hp or 1),
            )
            draft.add(
                "forced_combat_risk",
                -min(22.0, 5.0 + (1.0 - hp_ratio) * 18.0),
                "进入战斗的代价按当前生命状态计入。",
                "survival",
            )
        elif effect.kind == "followup_choice":
            draft.gap("effect:followup_choice_unresolved")
        elif effect.kind == "no_op":
            draft.add(
                "no_immediate_effect",
                0.0,
                "该候选没有已建模的即时资源变化。",
                "resource_efficiency",
            )
