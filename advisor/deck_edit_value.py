"""Deterministic upgrade/removal opportunity values from structured cards."""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import Counter
from functools import cached_property
import re
from typing import Any, Mapping

from advisor.character_mechanics import (
    build_mechanic_context,
    signals_for_card,
)
from advisor.choice_effects import AssessmentDraft, ChoiceEffect, factor
from advisor.contextual_scoring import card_energy_cost
from advisor.decision_core import DecisionRequest, WorldState
from advisor.deck_fitness import DeckFitnessPolicy
from advisor.deck_mechanics import enchant
from storage.relational import RelationalRepository


@dataclass(frozen=True)
class DeckEditOpportunity:
    operation: str
    target_id: str | None
    value: float | None
    data_gaps: tuple[str, ...] = ()
    contextual: bool = False


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*", value)
        if match:
            return float(match.group(1))
    return None


def _resolved_deck(
    world: WorldState,
    repository: RelationalRepository,
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    rows: list[dict[str, Any]] = []
    gaps: list[str] = []
    for entry in world.deck:
        card = repository.find_card(entry.card)
        if card is None:
            gaps.append(f"unknown_card:{entry.card}")
        rows.append({
            "entry": entry,
            "card": card,
        })
    return rows, tuple(dict.fromkeys(gaps))


def _upgrade_value(card: Mapping[str, Any]) -> float | None:
    upgrade = card.get("upgrade")
    if not isinstance(upgrade, Mapping) or not upgrade:
        return None
    if set(upgrade) - {
        "damage", "block", "cards_draw", "energy_gain", "hit_count", "cost",
    }:
        return None
    value = 0.0
    recognized = False
    for field_name, weight in (
        ("damage", 0.65),
        ("block", 0.75),
        ("cards_draw", 5.0),
        ("energy_gain", 7.0),
        ("hit_count", 2.0),
    ):
        delta = _number(upgrade.get(field_name))
        if field_name in upgrade and delta is None:
            return None
        if delta is not None:
            recognized = True
            value += delta * weight
    if "cost" in upgrade:
        base_cost = card_energy_cost(card)
        upgraded_cost = card_energy_cost(card, upgrades=1)
        if base_cost is None or upgraded_cost is None:
            return None
        recognized = True
        value += max(-8.0, min(8.0, (base_cost - upgraded_cost) * 8.0))
    if not recognized:
        return None
    return round(max(0.0, min(18.0, value)), 4)


class DeckUpgradeValuer:
    """Compare single-card upgrades against one baseline per decision."""

    def __init__(self, request: DecisionRequest, policy: DeckFitnessPolicy):
        self.request = request
        self.policy = policy
        self._values: dict[tuple[str, int], DeckEditOpportunity] = {}

    @cached_property
    def _context_result(self):
        return self.policy.deck_context(self.request)

    @cached_property
    def _baseline(self):
        context, _ = self._context_result
        return context.score(context.deck)

    @cached_property
    def _positions(self):
        positions = {}
        index = 0
        for entry in self.request.world.deck:
            positions.setdefault((entry.card, entry.upgrades), []).append((index, entry))
            index += entry.count
        return positions

    def value(self, card_id: str, upgrades: int) -> DeckEditOpportunity:
        key = (card_id, upgrades)
        if key not in self._values:
            self._values[key] = self._evaluate(card_id, upgrades)
        return self._values[key]

    def _evaluate(self, card_id: str, upgrades: int) -> DeckEditOpportunity:
        if upgrades != 0:
            return DeckEditOpportunity("upgrade", None, None, ("deck_edit:repeat_upgrade_unmodeled",))
        repository = self.policy.repository
        card = repository.find_card(card_id)
        if card is None:
            return DeckEditOpportunity("upgrade", None, None, (f"unknown_card:{card_id}",))
        positions = self._positions.get((card_id, upgrades))
        if not positions:
            return DeckEditOpportunity("upgrade", None, None, ("deck_edit:targets_state_mismatch",))
        context, context_gaps = self._context_result
        if context is None:
            value = _upgrade_value(card)
            gaps = ("deck_edit:upgrade_delta_unknown", *context_gaps) if value is None else ()
            return DeckEditOpportunity("upgrade", card_id, value, gaps)

        index, entry = positions[0]
        # The target wire identity does not distinguish instance modifiers.
        # Only evaluate a replacement when every matching entry has the same modifiers.
        if any(replace(other, count=entry.count) != entry for _, other in positions[1:]):
            return DeckEditOpportunity("upgrade", None, None, ("deck_edit:upgrade_target_instance_ambiguous",))
        upgraded, profile_gaps = self.policy._card(card_id.upper(), upgrades + 1)
        if upgraded is None or context.deck[index] is None:
            return DeckEditOpportunity(
                "upgrade", None, None, ("deck_edit:upgrade_delta_unknown", *profile_gaps),
            )
        if entry.enchantment:
            upgraded, enchant_gaps = enchant(
                upgraded, repository.find_assembly_fact("enchantments", entry.enchantment.upper()),
                float(entry.enchantment_amount or 1.0),
            )
            profile_gaps = (*profile_gaps, *enchant_gaps)

        baseline, baseline_gaps = self._baseline
        cards = list(context.deck)
        cards[index] = upgraded
        after, after_gaps = context.score(cards)
        gaps = tuple(dict.fromkeys((*context.gaps, *profile_gaps, *baseline_gaps, *after_gaps)))
        return DeckEditOpportunity("upgrade", card_id, after.raw - baseline.raw, gaps, contextual=True)


def verified_targets(world: WorldState, operation: str, facts):
    """Validate complete snapshot-scoped facts; never infer game eligibility."""
    if facts is None:
        return (), ("deck_edit:targets_unknown",)
    if not isinstance(facts, Mapping) or set(facts) != {"operation", "source_code", "targets"}:
        return (), ("deck_edit:targets_invalid",)
    source = facts["source_code"]
    targets = facts["targets"]
    if (facts["operation"] != operation or not isinstance(source, str)
            or not source.strip() or len(source) > 200
            or not isinstance(targets, (list, tuple)) or len(targets) > 200):
        return (), ("deck_edit:targets_invalid",)
    remaining = Counter()
    for entry in world.deck:
        remaining[(entry.card, entry.upgrades)] += entry.count
    ids = set()
    for target in targets:
        if not isinstance(target, Mapping) or set(target) != {"target_id", "card", "upgrades"}:
            return (), ("deck_edit:targets_invalid",)
        if any(not isinstance(target[key], str) or not target[key].strip()
               or len(target[key]) > limit for key, limit in (("target_id", 240), ("card", 200))):
            return (), ("deck_edit:targets_invalid",)
        if (type(target["upgrades"]) is not int or not 0 <= target["upgrades"] <= 9
                or target["target_id"] in ids):
            return (), ("deck_edit:targets_invalid",)
        ids.add(target["target_id"])
        key = (target["card"], target["upgrades"])
        if remaining[key] <= 0:
            return (), ("deck_edit:targets_state_mismatch",)
        remaining[key] -= 1
    if not targets:
        return (), (f"deck_edit:no_{operation}_target",)
    return targets, ()


def best_upgrade_opportunity(
    world: WorldState,
    target_facts,
    upgrades: DeckUpgradeValuer,
) -> DeckEditOpportunity:
    targets, gaps = verified_targets(world, "upgrade", target_facts)
    if gaps:
        return DeckEditOpportunity("upgrade", None, None, gaps)
    best = None
    unknown = 0
    scored_gaps: list[str] = []
    unknown_gaps: list[str] = []
    for target in targets:
        opportunity = upgrades.value(target["card"], target["upgrades"])
        if (target["upgrades"] > 0
                or any(gap.startswith("unknown_card:") for gap in opportunity.data_gaps)):
            return opportunity
        if opportunity.value is None:
            unknown += 1
            unknown_gaps.extend(opportunity.data_gaps)
            continue
        scored_gaps.extend(opportunity.data_gaps)
        if best is None or opportunity.value > best.value:
            best = opportunity
    if best is None:
        gaps = tuple(dict.fromkeys(("deck_edit:upgrade_delta_unknown", *unknown_gaps)))
        return DeckEditOpportunity("upgrade", None, None, gaps)
    # The best upgrade is at least the best one that can be valued: a lower
    # bound, disclosed when some targets could not be valued.
    partial = (f"deck_edit:upgrade_delta_partial:{unknown}",) if unknown else ()
    details = (gap for gap in unknown_gaps if gap != "deck_edit:upgrade_delta_unknown")
    gaps = tuple(dict.fromkeys((*partial, *scored_gaps, *details)))
    return DeckEditOpportunity("upgrade", best.target_id, best.value, gaps, best.contextual)


def _removal_value(
    *,
    world: WorldState,
    card: Mapping[str, Any],
    count: int,
    mechanic_context: Mapping[str, Any],
) -> float:
    type_key = str(card.get("type_key") or "").strip().lower()
    rarity = str(card.get("rarity_key") or "").strip().lower()
    card_id = str(card.get("id") or "")
    value = 0.0
    if type_key in {"curse", "status"} or rarity in {"curse", "status"}:
        value += 18.0
    if card_id.startswith(("STRIKE_", "DEFEND_")):
        value += 6.0
    if count >= 3:
        value += min(5.0, float(count - 2) * 1.5)
    if rarity in {"rare", "uncommon"}:
        value -= 4.0

    for signal in signals_for_card(world.character, card):
        if signal.role != "provider":
            continue
        complements = (
            mechanic_context.get("evidence", {})
            .get(signal.family, {})
        )
        complement_count = sum(
            int((complements.get(role) or {}).get("count") or 0)
            for role in ("payoff", "spender", "capacity", "multiplier")
        )
        if complement_count:
            value -= min(8.0, 2.0 + 1.5 * complement_count)
    return round(max(-12.0, min(22.0, value)), 4)


def best_remove_opportunity(
    world: WorldState,
    repository: RelationalRepository,
    target_facts=None,
) -> DeckEditOpportunity:
    targets, gaps = verified_targets(world, "remove", target_facts)
    if gaps:
        return DeckEditOpportunity("remove", None, None, gaps)
    rows, gaps = _resolved_deck(world, repository)
    if gaps:
        return DeckEditOpportunity("remove", None, None, gaps)
    mechanic_context = build_mechanic_context(
        world.character,
        rows,
    )
    best_id = None
    best_value = -100.0
    for target in targets:
        row = next(row for row in rows if row["entry"].card == target["card"]
                   and row["entry"].upgrades == target["upgrades"])
        card, entry = row["card"], row["entry"]
        value = _removal_value(
            world=world,
            card=card,
            count=entry.count,
            mechanic_context=mechanic_context,
        )
        if value > best_value:
            best_id = entry.card
            best_value = value
    if best_id is None:
        return DeckEditOpportunity(
            "remove",
            None,
            None,
            ("deck_edit:no_remove_target",),
        )
    return DeckEditOpportunity("remove", best_id, best_value)


def score_deck_effect(
    draft: AssessmentDraft,
    effect: ChoiceEffect,
    world: WorldState,
    repository: RelationalRepository,
    *,
    upgrades: DeckUpgradeValuer,
) -> None:
    if effect.certainty != "exact":
        draft.gap(f"deck_edit:{effect.kind}:uncertain")
        return
    if effect.target_mode == "choose" and effect.kind in {"upgrade_card", "remove_card"}:
        choices = [item for item in draft.candidate.payload.get("effects", ())
                   if isinstance(item, Mapping) and item.get("target_mode") == "choose"]
        if len(choices) != 1 or effect.amount not in (None, 1):
            draft.gap("deck_edit:multiple_selection_unmodeled")
            return
    if effect.kind == "upgrade_card":
        opportunity = (
            best_upgrade_opportunity(world, draft.candidate.payload.get("deck_edit_targets"), upgrades)
            if effect.target_mode == "choose"
            else _specific_upgrade(effect, draft.candidate.payload.get("upgrades", 0), upgrades)
        )
        _apply_opportunity(draft, opportunity, upgrades.policy, choose=effect.target_mode == "choose")
    elif effect.kind == "remove_card":
        opportunity = (
            best_remove_opportunity(world, repository, draft.candidate.payload.get("deck_edit_targets"))
            if effect.target_mode == "choose"
            else _specific_removal(effect, world, repository,
                                   upgrades=draft.candidate.payload.get("upgrades"))
        )
        _apply_opportunity(draft, opportunity, upgrades.policy, choose=effect.target_mode == "choose")
    elif effect.kind == "add_card":
        if not effect.entity_id:
            draft.gap("deck_edit:add_card_target_missing")
            return
        card = repository.find_card(effect.entity_id)
        if card is None:
            draft.gap(f"unknown_card:{effect.entity_id}")
            return
        type_key = str(card.get("type_key") or "").lower()
        intrinsic = 2.0
        if type_key in {"curse", "status"}:
            intrinsic = -16.0
        elif str(card.get("rarity_key") or "").lower() == "rare":
            intrinsic = 5.0
        draft.add(
            "deck_add_card",
            intrinsic,
            "按结构化卡牌类型计入牌组变化。",
            "deck_burden" if intrinsic < 0 else "long_term_growth",
        )
    elif effect.kind == "transform_card":
        draft.gap("deck_edit:transform_outcome_unknown")


def _specific_upgrade(
    effect: ChoiceEffect,
    upgrades: int,
    valuer: DeckUpgradeValuer,
) -> DeckEditOpportunity:
    if not effect.entity_id:
        return DeckEditOpportunity(
            "upgrade",
            None,
            None,
            ("deck_edit:upgrade_target_missing",),
        )
    return valuer.value(effect.entity_id, upgrades)


def _specific_removal(
    effect: ChoiceEffect,
    world: WorldState,
    repository: RelationalRepository,
    *,
    upgrades: int | None = None,
) -> DeckEditOpportunity:
    if not effect.entity_id:
        return DeckEditOpportunity(
            "remove",
            None,
            None,
            ("deck_edit:remove_target_missing",),
        )
    rows, gaps = _resolved_deck(world, repository)
    if gaps:
        return DeckEditOpportunity("remove", None, None, gaps)
    row = next(
        (
            item
            for item in rows
            if item["entry"].card == effect.entity_id
            and (upgrades is None or item["entry"].upgrades == upgrades)
        ),
        None,
    )
    if row is None or row["card"] is None:
        return DeckEditOpportunity(
            "remove",
            None,
            None,
            ("deck_edit:remove_target_not_in_deck",),
        )
    context = build_mechanic_context(world.character, rows)
    value = _removal_value(
        world=world,
        card=row["card"],
        count=row["entry"].count,
        mechanic_context=context,
    )
    return DeckEditOpportunity("remove", effect.entity_id, value)


def _unvalued_upgrades(gaps: tuple[str, ...]) -> int:
    """Cards left out of a lower-bound upgrade value (0: none)."""
    prefix = "deck_edit:upgrade_delta_partial:"
    return sum(int(g[len(prefix):]) for g in gaps if g.startswith(prefix))


def _apply_opportunity(
    draft: AssessmentDraft,
    opportunity: DeckEditOpportunity,
    policy: DeckFitnessPolicy,
    *,
    choose: bool,
) -> None:
    if opportunity.value is None:
        for gap in opportunity.data_gaps:
            draft.gap(gap)
        return
    for gap in opportunity.data_gaps:
        draft.gap(gap, blocking=False)
    name = policy._card_name(opportunity.target_id) if opportunity.target_id else ""
    if opportunity.operation == "upgrade":
        unvalued = _unvalued_upgrades(opportunity.data_gaps)
        if unvalued:
            message = f"可估值的升级中最好的是 {name}，另有 {unvalued} 张牌的升级未估值。"
        elif choose and not opportunity.data_gaps:
            message = f"当前最佳升级目标为 {name}。"
        elif choose:
            message = f"按已计入的效果估值，{name} 的升级收益最高。"
        else:
            message = f"计入 {name} 的升级收益。"
        args = ("deck_upgrade_opportunity", opportunity.value, message, "long_term_growth")
        if opportunity.contextual:
            draft.factors.append(factor(*args))
        else:
            draft.add(*args)
        if opportunity.data_gaps:
            draft.add(
                "unmodeled_mechanic", 0.0,
                "部分信息尚未计入评分，分数只反映已计入的部分。", "data_completeness",
            )
    else:
        draft.add(
            "deck_remove_opportunity",
            opportunity.value,
            f"当前最佳移除目标为 {name}。" if choose else f"计入移除 {name} 的收益。",
            "deck_burden",
        )
