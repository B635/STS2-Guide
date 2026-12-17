"""Merchant policy v2 (TASK-027 ticket 06): every offer on the deck-fitness scale.

Each stocked, affordable offer is scored as 50 plus what it does to the deck
(the same engine, needs and lookahead over the act's coming rewards as a card
reward) minus the gold it costs, priced with ``resource_exchange``:

* a card: the deck with it (relic modifiers on added cards applied);
* a relic: ``RelicChoiceValuer`` (pickup changes, combat mechanics, gold / HP);
* card removal: the best of the cards the game lets the player remove
  (``deck_edit_targets``, verified by the Mod), removed;
* a potion: ``PotionValuer`` (assembly-verified ``data/assembly/potion_facts.json``
  effects on the same ``DeckFitness`` / ``resource_exchange`` scale, with full-belt
  opportunity cost; unmodeled or multiplayer-only potions stay unscored without
  blocking other offers).

Leaving keeps the gold (50). Buying one offer changes the shop's state and the
Mod sends it again, so the next purchase is scored on the new deck and gold.
No community prior is used.
"""
from __future__ import annotations

from dataclasses import replace
from typing import List, Sequence

from advisor.choice_effects import AssessmentDraft, actual_gold_cost, factor, finalize_recommendation
from advisor.deck_edit_value import DeckRemovalValuer, verified_targets
from advisor.deck_fitness import PARAMETERS_KEY as FITNESS_PARAMETERS_KEY
from advisor.deck_fitness import DeckFitnessPolicy, _pick_margin, clears_pick_margin
from advisor.decision_core import DecisionRequest, Recommendation
from advisor.potion_value import PotionValuer
from advisor.relic_choice import RelicChoiceValuer
from advisor.resource_exchange import CAMPFIRE_KEY
from advisor.resource_exchange import PARAMETERS_KEY as EXCHANGE_KEY
from advisor.resource_exchange import gold_points, parameter_gaps, resource_points
from advisor.scoring_preferences import DEFAULT_SCORING_PREFERENCES, ScoringPreferences
from advisor.versions import MERCHANT_POLICY_VERSION
from storage.relational import RelationalRepository


MERCHANT_CHOICE = "merchant_choice"
_OFFER_KINDS = frozenset({"card", "relic", "potion", "card_removal"})


class MerchantPolicy:
    decision_type = MERCHANT_CHOICE

    def __init__(
        self, repository: RelationalRepository,
        preferences: ScoringPreferences = DEFAULT_SCORING_PREFERENCES,
        fitness_policy: DeckFitnessPolicy | None = None,
        potion_valuer: PotionValuer | None = None,
    ):
        self.repository = repository
        self.preferences = preferences
        self.fitness_policy = fitness_policy or DeckFitnessPolicy(repository, preferences)
        self.valuer = RelicChoiceValuer(self.fitness_policy)
        self.potion_valuer = potion_valuer or PotionValuer(repository, preferences)

    def recommend(self, request: DecisionRequest) -> Recommendation:
        if request.decision_type != self.decision_type:
            raise ValueError("merchant policy received another decision type")
        drafts = [AssessmentDraft(candidate, preferences=self.preferences) for candidate in request.candidates]
        # The candidate's own shape first: a malformed offer reports its own gap.
        offers: List[tuple] = []
        for draft in drafts:
            candidate = draft.candidate
            if not candidate.eligible:
                continue
            kind = _kind(draft)
            if kind == "leave":
                draft.factors.append(factor("merchant_leave", 0.0, "离开商店，保留金币。", "resource_efficiency"))
                continue
            if kind != "merchant_offer":
                draft.gap(f"merchant:unknown_candidate_kind:{kind or 'missing'}")
                continue
            offer = str(candidate.payload.get("offer_kind") or "").strip()
            if offer not in _OFFER_KINDS:
                draft.gap(f"merchant:unknown_offer_kind:{offer or 'missing'}")
                continue
            if candidate.payload.get("is_stocked") is not True:
                draft.gap("merchant:eligible_offer_not_stocked")
                continue
            if offer != "card_removal" and not _entity(draft):
                draft.gap("merchant:entity_id_missing")
                continue
            try:
                price = actual_gold_cost(candidate.payload)
            except ValueError as exc:
                draft.gap(f"merchant:costs_invalid:{_gap_token(exc)}")
                continue
            if offer == "card_removal":
                # The game's own removable set, checked before anything is scored.
                targets, target_gaps = verified_targets(request.world, "remove", candidate.payload.get("deck_edit_targets"))
                if target_gaps:
                    for gap in target_gaps:
                        draft.gap(gap)
                    continue
                offers.append((draft, offer, price, targets))
                continue
            if offer == "potion":
                pid = _entity(draft)
                if not self.potion_valuer.is_scorable(pid):
                    draft.unscored = True
                    draft.gap(f"merchant:potion_unmodeled:{pid}", blocking=False)
                    draft.factors.append(factor(
                        "insufficient_data", 0.0, "药水尚无可用程序集效果事实或暂不支持，暂不评分。", "data_completeness",
                    ))
                    continue
            offers.append((draft, offer, price, None))
        context, context_gaps = self.fitness_policy.deck_context(request) if offers else (None, ())
        exchange = self.repository.mechanic_constant(EXCHANGE_KEY)
        campfire = self.repository.mechanic_constant(CAMPFIRE_KEY)
        # Static removal estimates are not comparable with deck-fitness gold costs.
        setup_gaps = (
            *(() if context is not None else (context_gaps or ("merchant:situation_unscored",))),
            *parameter_gaps(exchange, campfire),
        )
        if offers and setup_gaps:
            for draft, _, _, _ in offers:
                for gap in setup_gaps:
                    draft.gap(gap)
            offers = []
        shared = ()
        if offers:
            scoring = _Scoring(self.fitness_policy, request, context, context_gaps)
            shared = tuple(dict.fromkeys((*context_gaps, *scoring.shared_gaps)))
            relic_ids = [(_entity(d), {}) for d, offer, _, _ in offers if offer == "relic"]
            relic_values = {}
            if relic_ids:
                _, relic_values, relic_gaps = self.valuer.evaluate(request, relic_ids)
                if not relic_values:
                    for draft, offer, _, _ in offers:
                        if offer == "relic":
                            for gap in relic_gaps:
                                draft.gap(gap)
            held = float(request.world.gold) if request.world.gold is not None else None
        partly: List[str] = []
        for draft, offer, price, targets in offers:
            candidate = draft.candidate
            if offer == "potion":
                potion_val = self.potion_valuer.evaluate(_entity(draft), request, context, exchange, campfire)
                if potion_val.unmodeled:
                    draft.unscored = True
                    for gap in potion_val.non_blocking_gaps:
                        draft.gap(gap, blocking=False)
                    draft.factors.append(factor(
                        "insufficient_data", 0.0, potion_val.note, "data_completeness",
                    ))
                    continue
                if potion_val.points is None:
                    for gap in potion_val.blocking_gaps or (f"merchant:potion_unscored:{_entity(draft)}",):
                        draft.gap(gap)
                    continue
                draft.factors.append(factor("merchant:potion", potion_val.points, potion_val.note, potion_val.dimension))
                if held is None:
                    draft.gap("resource:gold_missing")
                    continue
                draft.factors.append(factor(
                    "merchant:price", gold_points(held, -price, request.world, exchange),
                    f"花 {price} 金币（现有 {held:g}）：这些金币在之后的商店能买到的价值；金币越多每枚越不值钱",
                    "resource_efficiency",
                ))
                if potion_val.non_blocking_gaps:
                    partly.append(candidate.candidate_id)
                    for gap in potion_val.non_blocking_gaps:
                        draft.gap(gap, blocking=False)
                continue
            extra_factor = None
            if offer == "card":
                value, note, gaps, extra_factor = scoring.card(
                    _entity(draft),
                    candidate.payload.get("upgrades"),
                    enchantment=candidate.payload.get("enchantment"),
                    enchantment_amount=candidate.payload.get("enchantment_amount"),
                    affliction=candidate.payload.get("affliction"),
                )
            elif offer == "relic":
                value, note, gaps = scoring.relic(relic_values.get(_entity(draft)), draft, exchange, campfire)
            else:
                value, note, gaps = scoring.removal(targets)
            if value is None:
                for gap in gaps:
                    draft.gap(gap)
                continue
            draft.factors.append(factor("merchant:deck", value, note, "long_term_growth"))
            if extra_factor is not None:
                draft.factors.append(extra_factor)
            if held is None:
                draft.gap("resource:gold_missing")
                continue
            draft.factors.append(factor(
                "merchant:price", gold_points(held, -price, request.world, exchange),
                f"花 {price} 金币（现有 {held:g}）：这些金币在之后的商店能买到的价值；金币越多每枚越不值钱",
                "resource_efficiency",
            ))
            gaps = tuple(g for g in gaps if g not in shared)
            if gaps:
                partly.append(candidate.candidate_id)
                for gap in gaps:
                    draft.gap(gap, blocking=False)
                draft.factors.append(factor(
                    "unmodeled_mechanic", 0.0, "部分效果尚未计入评分（见数据缺口），分数只反映已计入的部分。",
                    "data_completeness",
                ))
        for draft, _, _, _ in offers:
            if draft.score is not None:
                for gap in shared:
                    draft.gap(gap, blocking=False)
                if shared and not any(f["code"] == "unmodeled_mechanic" for f in draft.factors):
                    draft.factors.append(factor(
                        "unmodeled_mechanic", 0.0, "牌组、遗物或遭遇信息不完整，部分效果未计入估值。",
                        "data_completeness",
                    ))
        recommendation = finalize_recommendation(
            request, drafts, policy_version=MERCHANT_POLICY_VERSION,
            payload={"shared_gaps": list(shared)},
        )
        return replace(recommendation, confidence=self._confidence(recommendation, partly, shared))

    def _confidence(self, recommendation: Recommendation, partly: Sequence[str], shared: Sequence[str]) -> str:
        """Shared mechanics can affect every comparison. Encounter-pool
        approximations alone do not invalidate an otherwise clear lead."""

        if any(not g.startswith("encounter_pool_partial:") for g in shared):
            return "low"
        if any(g.startswith("capture_warning:") for g in recommendation.data_gaps):
            return "low"
        if recommendation.recommended_candidate_id is None:
            return "low"
        params = self.repository.mechanic_constant(FITNESS_PARAMETERS_KEY) or {}
        allowance, near_tie = params.get("confidence_gap_allowance"), params.get("near_tie_points")
        if not isinstance(allowance, (int, float)) or not isinstance(near_tie, (int, float)):
            return "low"
        scored = sorted((c for c in recommendation.candidates if c.score is not None), key=lambda c: -c.score)
        best = scored[0]
        if len(scored) > 1 and best.score - scored[1].score < near_tie:
            return "low"
        if any(c.candidate_id in partly and best.score - c.score <= allowance for c in scored):
            return "low"
        return "medium"


class _Scoring:
    """Deck values for one shop screen, all against the same lookahead base."""

    def __init__(self, policy: DeckFitnessPolicy, request: DecisionRequest, context, context_gaps=()):
        self.policy = policy
        self.request = request
        self.context = context
        self.removals = DeckRemovalValuer(request, policy, context_result=(context, context_gaps))
        self.base, engine_gaps = policy.score_with_lookahead(request, context, context.deck)
        self.shared_gaps = (*context.gaps, *engine_gaps)

    def card(
        self,
        card_id: str,
        upgrades,
        *,
        enchantment=None,
        enchantment_amount=None,
        affliction=None,
    ) -> tuple:
        if type(upgrades) is not int or not 0 <= upgrades <= 9:
            return None, "", ("merchant:card_upgrades_unknown",), None
        profile, profile_gaps = self.policy._card_instance(
            card_id.upper(),
            upgrades,
            enchantment=enchantment,
            enchantment_amount=enchantment_amount,
            affliction=affliction,
            added_relics=self.context.relics,
        )
        if profile is None:
            return None, "", (f"unknown_card:{card_id}",), None
        cards = [*self.context.deck, profile]
        after, engine_gaps = self.policy.score_with_lookahead(self.request, self.context, cards)
        delta = after - self.base
        margin = _pick_margin(self.context.params, self.request.world.act)
        worth_taking = clears_pick_margin(self.base, after, margin)
        extra_factor = None
        if not worth_taking:
            act = self.request.world.act
            act_label = f"第 {act} 幕" if act is not None else "当前幕"
            extra_factor = factor(
                "merchant:below_pick_margin",
                -delta if delta > 0.0 else 0.0,
                f"{act_label}选牌门槛为 {margin:g} 分，此牌净增益（{delta:+.2f}）未跨过门槛，商店不计为正向购牌收益。",
                "long_term_growth",
            )
        return (
            delta,
            f"加入 {self.policy._card_name(card_id)} 后的牌组适合度（计入本幕后续选牌）",
            (*profile_gaps, *engine_gaps),
            extra_factor,
        )

    def relic(self, value, draft: AssessmentDraft, exchange, campfire) -> tuple:
        if value is None or value.raw is None:
            return None, "", tuple(value.gaps if value else ("merchant:relic_unscored",))
        name = self.policy._relic_name(value.relic_id)
        note = f"拿 {name} 后的牌组适合度（计入本幕后续选牌）" + ("：" + "，".join(value.notes) if value.notes else "")
        total = value.raw - self.base
        gaps = list(value.gaps)
        if value.resources:
            points, reasons, resource_gaps = resource_points(value.resources, self.request.world, exchange, campfire)
            if resource_gaps:
                return None, "", resource_gaps
            for reason in reasons:
                draft.factors.append(factor(**reason))
        return total, note, tuple(gaps)

    def removal(self, targets) -> tuple:
        best = self.removals.best(targets)
        if best.value is None:
            return None, "", best.data_gaps
        name = self.policy._card_name(best.target_id)
        if best.partial_target:
            note = "可移除目标均缺少部分机制，仅按已知效果估算"
        elif any(g.startswith("deck_edit:keep_block_turn_variance:") for g in best.data_gaps):
            note = "跨回合保留格挡收益难以估算，优先比较其他牌"
        else:
            note = "按可估值目标比较"
        return best.value, f"移除 {name}（{note}）", best.data_gaps


def _kind(draft: AssessmentDraft) -> str:
    return str(draft.candidate.payload.get("candidate_kind") or "").strip()


def _entity(draft: AssessmentDraft) -> str:
    return str(draft.candidate.payload.get("entity_id") or "").strip().upper()


def _gap_token(error: Exception) -> str:
    return "_".join(str(error).lower().split())[:80]
