"""Allowlisted structured event-option policy.

Event descriptions are presentation data only.  This module intentionally
never reads a description/title field and cannot derive effects from prose.
"""
from __future__ import annotations

import re

from advisor.choice_effects import (
    AssessmentDraft,
    EffectBundle,
    bundle_with_costs,
    finalize_recommendation,
)
from advisor.deck_fitness import DeckFitnessPolicy
from advisor.decision_core import DecisionRequest, Recommendation
from advisor.relic_choice import RelicChoiceValuer
from advisor.resource_budget import (
    build_resource_budget,
    score_effect_bundle,
)
from advisor.scoring_preferences import DEFAULT_SCORING_PREFERENCES, ScoringPreferences
from storage.relational import RelationalRepository
from advisor.versions import EVENT_POLICY_VERSION


EVENT_OPTION = "event_option"


class EventPolicy:
    decision_type = EVENT_OPTION

    def __init__(self, repository: RelationalRepository,
                 preferences: ScoringPreferences = DEFAULT_SCORING_PREFERENCES,
                 fitness_policy: DeckFitnessPolicy | None = None):
        self.repository = repository
        self.preferences = preferences
        self._fitness_policy = fitness_policy
        self._relic_valuer: RelicChoiceValuer | None = (
            RelicChoiceValuer(fitness_policy) if fitness_policy is not None else None
        )

    def _get_relic_valuer(self) -> RelicChoiceValuer:
        if self._relic_valuer is None:
            if self._fitness_policy is None:
                self._fitness_policy = DeckFitnessPolicy(
                    self.repository,
                    self.preferences,
                )
            self._relic_valuer = RelicChoiceValuer(self._fitness_policy)
        return self._relic_valuer

    def _evaluate_event_relics(
        self,
        request: DecisionRequest,
        bundles: dict[str, EffectBundle],
    ):
        relic_ids: list[str] = []
        seen: set[str] = set()
        for bundle in bundles.values():
            for effect in bundle.effects:
                if (
                    effect.certainty != "exact"
                    or effect.kind != "add_relic"
                    or not effect.entity_id
                ):
                    continue
                relic_id = str(effect.entity_id).strip().upper()
                if not relic_id or relic_id in seen:
                    continue
                if self.repository.find_assembly_fact("relics", relic_id) is None:
                    continue
                seen.add(relic_id)
                relic_ids.append(relic_id)
        if not relic_ids:
            return None
        return self._get_relic_valuer().evaluate(
            request,
            [(relic_id, {}) for relic_id in relic_ids],
        )

    def recommend(self, request: DecisionRequest) -> Recommendation:
        if request.decision_type != self.decision_type:
            raise ValueError("event policy received another decision type")
        budget = build_resource_budget(request.world)
        scopes = {
            (
                str(candidate.payload.get("event_id") or "").strip(),
                str(candidate.payload.get("page_id") or "").strip(),
            )
            for candidate in request.candidates
            if candidate.eligible
            and str(
                candidate.payload.get("candidate_kind") or ""
            ).strip() == "event_option"
        }
        scope_mismatch = len(scopes) > 1
        drafts = []
        valid_bundles: dict[str, tuple[AssessmentDraft, EffectBundle, bool]] = {}
        for candidate in request.candidates:
            draft = AssessmentDraft(candidate, preferences=self.preferences)
            drafts.append(draft)
            if not candidate.eligible:
                continue
            candidate_kind = str(
                candidate.payload.get("candidate_kind") or ""
            ).strip()
            if candidate_kind == "leave":
                draft.add(
                    "event_leave",
                    0.0,
                    "离开会保留当前已观察到的资源。",
                    "resource_efficiency",
                )
                continue
            if candidate_kind != "event_option":
                draft.gap(
                    "event:unknown_candidate_kind:"
                    + (candidate_kind or "missing")
                )
                continue
            if scope_mismatch:
                draft.gap("event:candidate_scope_mismatch")
                continue
            event_id = str(candidate.payload.get("event_id") or "").strip()
            page_id = str(candidate.payload.get("page_id") or "").strip()
            option_id = str(candidate.payload.get("option_id") or "").strip()
            if not event_id:
                draft.gap("event:event_id_missing")
                continue
            if not page_id:
                draft.gap("event:page_id_missing")
                continue
            if not option_id:
                draft.gap("event:option_id_missing")
                continue
            if not self._known_option(event_id, page_id, option_id):
                draft.gap(
                    f"event:unknown_option:{event_id}:{page_id}:{option_id}"
                )
                continue
            try:
                bundle = bundle_with_costs(candidate.payload)
            except ValueError as exc:
                draft.gap(f"event:effects_invalid:{_gap_token(exc)}")
                continue
            valid_bundles[candidate.candidate_id] = (
                draft,
                bundle,
                candidate.payload.get("replacement_supported") is True,
            )

        relic_valuation = self._evaluate_event_relics(
            request,
            {cid: entry[1] for cid, entry in valid_bundles.items()},
        )
        for draft, bundle, replacement_supported in valid_bundles.values():
            score_effect_bundle(
                draft,
                budget,
                bundle,
                request.world,
                self.repository,
                replacement_supported=replacement_supported,
                relic_valuation=relic_valuation,
            )
        return finalize_recommendation(
            request,
            drafts,
            policy_version=EVENT_POLICY_VERSION,
        )

    def _known_option(
        self,
        event_id: str,
        page_id: str,
        option_id: str,
    ) -> bool:
        event = self.repository.event_tree(event_id)
        if event is None:
            return False
        pages = event.get("_pages") or ()
        known_page_ids = {str(row.get("id") or "") for row in pages}
        fingerprint = re.fullmatch(r"PAGE_[0-9A-F]{16}", page_id) is not None
        # The runtime key is an API identity, not prose: preserve it in the
        # candidate and resolve only this event's exact author page/option.
        # Never strip an arbitrary suffix or silently retry another page.
        if "." in option_id:
            match = re.fullmatch(
                re.escape(event_id) + r"\.pages\.([A-Z0-9_]+)\.options\.([A-Z0-9_]+)",
                option_id,
            )
            if match is None:
                return False
            catalog_page, catalog_option = match.groups()
            if not fingerprint and page_id != catalog_page:
                # Shared "ALL" options (e.g. ABYSSAL_BATHS EXIT_BATHS/LINGER,
                # ENDLESS_CONVEYOR dishes) appear on other real pages of the event.
                if not (catalog_page == "ALL" and page_id in known_page_ids):
                    return False
            matching_pages = [row for row in pages if str(row.get("id") or "") == catalog_page]
            return len(matching_pages) == 1 and sum(
                str(option.get("id") or "") == catalog_option
                for option in matching_pages[0].get("options") or ()
            ) == 1
        page = next(
            (
                row
                for row in pages
                if str(row.get("id") or "") == page_id
            ),
            None,
        )
        if page is not None:
            if any(
                str(option.get("id") or "") == option_id
                for option in page.get("options") or ()
            ):
                return True
            all_page = next(
                (row for row in pages if str(row.get("id") or "") == "ALL"),
                None,
            )
            return all_page is not None and any(
                str(option.get("id") or "") == option_id
                for option in all_page.get("options") or ()
            )
        # Older replay fixtures can have a short option ID and an opaque
        # runtime page fingerprint. Require a unique catalog occurrence;
        # an explicit but unknown page is not such a fingerprint.
        if not fingerprint:
            return False
        matching_pages = [
            row
            for row in pages
            if any(
                str(option.get("id") or "") == option_id
                for option in row.get("options") or ()
            )
        ]
        return len(matching_pages) == 1


def _gap_token(error: Exception) -> str:
    return "_".join(str(error).lower().split())[:80]
