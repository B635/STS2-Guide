"""Deterministic campfire action policy using structured effects only."""
from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import replace
from functools import partial
from typing import Any, Mapping

from advisor.choice_effects import (
    AssessmentDraft,
    EffectBundle,
    bundle_with_costs,
    finalize_recommendation,
)
from advisor.decision_core import DecisionRequest, Recommendation, WorldState
from advisor.deck_edit_value import DeckUpgradeValuer, best_upgrade_opportunity
from advisor.deck_fitness import DeckFitnessPolicy
from advisor.resource_budget import (
    RecoveryValue,
    ResourceBudget,
    build_resource_budget,
    score_effect_bundle,
)
from storage.relational import RelationalRepository
from advisor.versions import CAMPFIRE_POLICY_VERSION
from advisor.scoring_preferences import DEFAULT_SCORING_PREFERENCES, ScoringPreferences


CAMPFIRE_ACTION = "campfire_action"
# Historical 60% rule used by scripts/analyze_rest_choices.py.
REST_RULE_KEY = "campfire_rest_rule_v1"
_REST_RULE_VERSION = "campfire-rest-rule-v1"
_REST_RULE_FIELDS = ("heal_below_hp_ratio", "rule_margin")

_CLONE_SOURCE = "game_api:rest_clone_option"
_RESTORE_SOURCE = "game_api:rest_wuppy_restore"
_NEUTRAL_HP_TARGET = 0.60
_HP_POINTS_AT_TARGET = 0.14
_MIN_HP_RATIO = 0.20
_RECOVERY_CAP = 22.0
_THREAT_BONUS = {"ELITE": 0.22, "BOSS": 0.28}
_THREAT_LABEL = {"ELITE": "精英", "BOSS": "首领"}
_REST_WEIGHT = {"survival": 1.18, "growth": 0.85}
_GROWTH_UPGRADE_WEIGHT = 1.18
_MODE_LABEL = {"survival": "稳健生存", "balanced": "智能均衡", "growth": "激进成长"}


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def rest_rule_parameter_gaps(params: object) -> tuple[str, ...]:
    """Fail closed: the rule only runs on complete, valid hand-set values."""
    if not isinstance(params, Mapping):
        return ("campfire_rule:parameters_missing",)
    if params.get("version") != _REST_RULE_VERSION:
        return ("campfire_rule:parameters_unsupported_version",)
    missing = [key for key in _REST_RULE_FIELDS if key not in params]
    if missing:
        return tuple(f"campfire_rule:parameter_missing:{key}" for key in missing)
    invalid = []
    ratio = params["heal_below_hp_ratio"]
    if not _finite_number(ratio) or not 0 < float(ratio) < 1:
        invalid.append("heal_below_hp_ratio")
    margin = params["rule_margin"]
    if not _finite_number(margin) or not 0 < float(margin) <= 20:
        invalid.append("rule_margin")
    return tuple(f"campfire_rule:parameter_invalid:{key}" for key in invalid)


def rest_rule_prefers_heal(hp: int, max_hp: int, params: Mapping[str, Any]) -> bool:
    """Rest below the HP ratio threshold, smith from it upwards."""
    return hp / max_hp < float(params["heal_below_hp_ratio"])


def _rest_shape(bundle: EffectBundle) -> str | None:
    """Recognise the plain rest and smith actions by their structured effect."""
    if len(bundle.effects) != 1:
        return None
    effect = bundle.effects[0]
    if effect.source_code == _RESTORE_SOURCE:
        return None
    if effect.kind == "hp_delta" and (
        (effect.amount is not None and effect.amount >= 0)
        or (effect.min_amount is not None and effect.min_amount >= 0)
    ):
        return "heal"
    if effect.kind == "upgrade_card":
        return "smith"
    return None


def _campfire_world(world: WorldState) -> WorldState:
    world_map = world.map
    if world_map is None:
        return world
    nodes = {node.node_id: node for node in world_map.nodes}
    if len(nodes) != len(world_map.nodes) or any(
        child in nodes and nodes[child].row <= node.row
        for node in world_map.nodes
        for child in node.edges
    ):
        return replace(world, map=None)
    origin_id = world_map.current_node_id or world_map.origin_node_id
    if origin_id:
        origin = nodes.get(origin_id)
        starts = world_map.available_next_node_ids
        if origin is None or not set(starts) <= set(origin.edges):
            return replace(world, map=None)
        if not starts and origin.edges:
            # The current snapshot can contain children before route choice opens.
            return replace(world, map=replace(world_map, available_next_node_ids=origin.edges))
    return world


def _route_healing_target(world: WorldState) -> tuple[float, str]:
    """Use the strongest reachable threat before the next preparation stop."""
    fallback = (_NEUTRAL_HP_TARGET, "前方地图不可用，按中性压力估值")
    world_map = world.map
    if world_map is None or not world_map.available_next_node_ids:
        return fallback
    nodes = {node.node_id: node for node in world_map.nodes}

    queue = deque((node_id, 1) for node_id in world_map.available_next_node_ids)
    visited = set()
    nearest = {}
    incomplete = False
    while queue:
        node_id, distance = queue.popleft()
        if node_id in visited:
            continue
        visited.add(node_id)
        node = nodes.get(node_id)
        if node is None or node.kind.upper() == "UNKNOWN":
            incomplete = True
            continue
        kind = node.kind.upper()
        if kind in _THREAT_BONUS:
            nearest.setdefault(kind, distance)
        if kind in {"CAMPFIRE", "BOSS"}:
            continue
        if not node.edges:
            incomplete = True
        queue.extend((child, distance + 1) for child in node.edges)
    if not nearest:
        return fallback if incomplete else (_NEUTRAL_HP_TARGET, "到下次篝火的可达路段未见精英或首领")
    act = world.act if world.act in (1, 2, 3) else 1
    bonus = max(_THREAT_BONUS[kind] / distance for kind, distance in nearest.items())
    threats = "、".join(
        f"{distance} 步内的{_THREAT_LABEL[kind]}" for kind, distance in nearest.items()
    )
    target = _NEUTRAL_HP_TARGET + bonus * (1.0 + 0.10 * (act - 1))
    return target, f"第 {act} 幕可达路径上有 {threats}"


def _recovery_value(
    hp: int, max_hp: int, effective: int, *, target: float, route_note: str, mode: str,
) -> tuple[float, str]:
    ratio = hp / max_hp
    urgency = (target / max(_MIN_HP_RATIO, ratio)) ** 2
    points = min(_RECOVERY_CAP, effective * _HP_POINTS_AT_TARGET * urgency)
    note = f"当前生命 {ratio:.1%}，有效回血 {effective} 点。{route_note}。"
    if effective:
        note += f"回血参考线 {target:.0%}，{_MODE_LABEL[mode]}。"
    return points * _REST_WEIGHT.get(mode, 1.0), note


class CampfirePolicy:
    decision_type = CAMPFIRE_ACTION

    def __init__(self, repository: RelationalRepository,
                 preferences: ScoringPreferences = DEFAULT_SCORING_PREFERENCES,
                 fitness_policy: DeckFitnessPolicy | None = None):
        self.repository = repository
        self.preferences = preferences
        self.fitness_policy = fitness_policy or DeckFitnessPolicy(repository, preferences)

    def recommend(self, request: DecisionRequest) -> Recommendation:
        if request.decision_type != self.decision_type:
            raise ValueError("campfire policy received another decision type")
        world = _campfire_world(request.world)
        budget = build_resource_budget(world)
        mode = world.route_mode if world.route_mode in _MODE_LABEL else "balanced"
        target, route_note = _route_healing_target(world)
        recovery_value = partial(_recovery_value, target=target, route_note=route_note, mode=mode)
        if world is not request.world:
            request = replace(request, world=world)
        upgrades = DeckUpgradeValuer(request, self.fitness_policy)
        drafts = []
        shapes: dict[str, list[AssessmentDraft]] = {"heal": [], "smith": []}
        ineffective_ids = set()
        for candidate in request.candidates:
            draft = AssessmentDraft(candidate, preferences=self.preferences)
            drafts.append(draft)
            if not candidate.eligible:
                continue
            kind = str(
                candidate.payload.get("candidate_kind") or ""
            ).strip()
            if kind == "leave":
                draft.add(
                    "campfire_leave",
                    -2.0,
                    "离开会放弃本次篝火机会。",
                    "long_term_growth",
                )
                continue
            if kind != "rest_action":
                draft.gap(
                    f"campfire:unknown_candidate_kind:{kind or 'missing'}"
                )
                continue
            if not str(candidate.payload.get("action_id") or "").strip():
                draft.gap("campfire:action_id_missing")
                continue
            shape = self._score_effect_action(
                draft,
                budget,
                upgrades,
                recovery_value,
                mode,
            )
            if shape is not None:
                if shape in shapes:
                    shapes[shape].append(draft)
                if draft.score is not None and draft.score <= draft.base_score:
                    ineffective_ids.add(candidate.candidate_id)
        self._explain_comparison(shapes["heal"], shapes["smith"])
        result = finalize_recommendation(
            request,
            drafts,
            policy_version=CAMPFIRE_POLICY_VERSION,
        )
        if result.recommended_candidate_id in ineffective_ids:
            return replace(result, recommended_candidate_id=None, status="uncertain", confidence="low")
        return result

    def _score_clone(self, draft: AssessmentDraft, bundle: EffectBundle, request: DecisionRequest) -> None:
        if not bundle.is_fully_exact or any(
            e.source_code != _CLONE_SOURCE or e.kind != "add_card" or e.entity_type != "cards"
            or e.target_mode != "specific" or not e.entity_id or e.amount is not None
            for e in bundle.effects
        ):
            draft.gap("campfire:invalid_clone")
            return
        context, gaps = self.fitness_policy.deck_context(request)
        if context is None:
            for gap in gaps or ("campfire:clone_context_missing",):
                draft.gap(gap)
            return
        # v9 effects identify models only. Match the entire enchanted multiset
        # before copying profiles, preserving upgrades even for duplicate IDs.
        copies = []
        offset = 0
        for entry in request.world.deck:
            if entry.enchantment:
                fact = self.repository.find_assembly_fact("enchantments", entry.enchantment.upper())
                if fact and any((m.get("effect") or {}).get("option") == "CLONE" for m in fact.get("mechanics", ())):
                    copies.extend(context.deck[offset:offset + entry.count])
            offset += entry.count
        if (None in copies or Counter(c.card_id for c in copies) != Counter(e.entity_id for e in bundle.effects)):
            draft.gap("campfire:clone_snapshot_mismatch")
            return
        score = self.fitness_policy.score_with_lookahead
        before, base_gaps = score(request, context, context.deck)
        after, clone_gaps = score(request, context, [*context.deck, *copies])
        for gap in (*context.gaps, *base_gaps, *clone_gaps):
            draft.gap(gap, blocking=False)
        names = []
        for card in copies:
            name = self.fitness_policy._card_name(card.card_id)
            names.append(name if re.search(r"[\u3400-\u9fff]", name) else "一张牌（中文名缺失）")
        delta = after - before
        draft.add("campfire_clone", delta,
                  f"复制{'、'.join(names)}，整副牌的适合度变化 {delta:+.2f} 分。", "long_term_growth")

    def _score_effect_action(
        self,
        draft: AssessmentDraft,
        budget: ResourceBudget,
        upgrades: DeckUpgradeValuer,
        recovery_value: RecoveryValue,
        mode: str,
    ) -> str | None:
        try:
            bundle = bundle_with_costs(draft.candidate.payload)
        except ValueError as exc:
            draft.gap(f"campfire:effects_invalid:{_gap_token(exc)}")
            return None
        sources = {effect.source_code for effect in bundle.effects}
        if _CLONE_SOURCE in sources:
            self._score_clone(draft, bundle, upgrades.request)
            return "clone"
        if _RESTORE_SOURCE in sources:
            effect = bundle.effects[0]
            if (len(bundle.effects) != 1 or effect.kind != "hp_delta" or not bundle.is_fully_exact
                    or effect.target_mode != "none" or effect.amount is None or effect.amount < 0):
                draft.gap("campfire:invalid_restore")
                return None
            target, note = _route_healing_target(upgrades.request.world)
            # Only attacks can be intercepted. Never apply the player's low-HP multiplier.
            pressure = target / _NEUTRAL_HP_TARGET
            points = effect.amount * _HP_POINTS_AT_TARGET * 0.55 * pressure
            draft.add("campfire_restore", points * _REST_WEIGHT.get(mode, 1.0),
                      f"瓦皮恢复 {effect.amount:g} 点生命，可替你承受攻击，无法抵挡其他失血。{note}。",
                      "survival")
            return "restore"
        shape = _rest_shape(bundle)
        if shape is not None and not budget.health.known:
            draft.gap("campfire_rule:hp_missing")
            if shape == "smith":
                return shape
        score_effect_bundle(
            draft,
            budget,
            bundle,
            upgrades.request.world,
            self.repository,
            upgrades=upgrades,
            recovery_value=recovery_value,
            replacement_supported=(
                draft.candidate.payload.get("replacement_supported") is True
            ),
            deck_fitness_scale=1.0,
        )
        upgrade_factors = [
            item for item in draft.factors if item["code"] == "deck_upgrade_opportunity"
        ]
        if shape == "smith" and upgrade_factors:
            self._describe_upgrade(draft, bundle, upgrades, upgrade_factors[0])
        if mode == "growth":
            delta = sum(max(0.0, item["delta"]) for item in upgrade_factors)
            if delta:
                draft.add(
                    "campfire_growth_preference", delta * (_GROWTH_UPGRADE_WEIGHT - 1.0),
                    "激进成长偏好提高已有的正升级收益。", "resource_efficiency",
                )
        return shape

    @staticmethod
    def _describe_upgrade(
        draft: AssessmentDraft, bundle: EffectBundle, upgrades: DeckUpgradeValuer,
        item: dict[str, Any],
    ) -> None:
        effect = bundle.effects[0]
        opportunity = (
            best_upgrade_opportunity(
                upgrades.request.world, draft.candidate.payload.get("deck_edit_targets"), upgrades,
            )
            if effect.target_mode == "choose"
            else upgrades.value(effect.entity_id, draft.candidate.payload.get("upgrades", 0))
        )
        name = upgrades.policy._card_name(opportunity.target_id)
        if not re.search(r"[\u3400-\u9fff]", name):
            item["message"] = item["message"].replace(name, "一张牌（中文名缺失）")
        if item["delta"] <= 0:
            item["message"] += "可估值的升级暂无正收益。"
        elif not opportunity.contextual:
            item["message"] += "升级收益来自已知静态效果。"

    @staticmethod
    def _explain_comparison(heals: list[AssessmentDraft], smiths: list[AssessmentDraft]) -> None:
        if not heals or not smiths:
            return
        scored_heals = [draft for draft in heals if draft.score is not None]
        scored_smiths = [draft for draft in smiths if draft.score is not None]
        if not scored_heals or not scored_smiths:
            for draft in (*heals, *smiths):
                draft.add(
                    "campfire_tradeoff", 0.0, "资料不足，暂无法比较休息和锻造。", "resource_efficiency",
                )
            return
        heal = max(scored_heals, key=lambda draft: draft.score)
        smith = max(scored_smiths, key=lambda draft: draft.score)
        heal_note = next(item["message"] for item in heal.factors if item["code"] == "hp_recovery")
        upgrade_note = next(item["message"] for item in smith.factors if item["code"] == "deck_upgrade_opportunity")
        for draft in (*scored_heals, *scored_smiths):
            rest_score = draft.score if draft in scored_heals else heal.score
            smith_score = draft.score if draft in scored_smiths else smith.score
            if rest_score > smith_score:
                outcome = "本次回血收益更高，休息更稳。"
            elif smith_score > rest_score:
                outcome = "本次升级收益更高，锻造更划算。"
            else:
                outcome = "休息与锻造的收益相同。"
            counterpart = upgrade_note if draft in scored_heals else heal_note
            draft.add("campfire_tradeoff", 0.0, counterpart + outcome, "resource_efficiency")


def _gap_token(error: Exception) -> str:
    return "_".join(str(error).lower().split())[:80]
