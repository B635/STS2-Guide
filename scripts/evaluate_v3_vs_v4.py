"""Reproducible offline evaluation: V3 (deck_fitness_3) vs V4 (deck_fitness_4)
and 6-character high-frequency x high-impact mechanic gap prioritization.

Strictly read-only with respect to repository data:
- Builds a fresh release SQLite database inside ``tempfile.TemporaryDirectory()``
  using ``storage.release_database.build_release_database`` from current workspace
  code and data.
- Strictly excludes all 15 holdout test runs listed in ``coach/eval/split.json``
  and asserts zero test-set leakage across every evaluated dataset and corpus.

Usage:
    D:\\miniconda3\\envs\\sts2\\python.exe scripts/evaluate_v3_vs_v4.py
    D:\\miniconda3\\envs\\sts2\\python.exe scripts/evaluate_v3_vs_v4.py --json-out path/to/out.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from advisor.decision_core import PolicyRegistry, Recommendation
from advisor.deck_fitness import (
    DeckFitnessPolicy,
    DeckFitnessV4Policy,
    PARAMETERS_KEY,
)
from advisor.deck_mechanics import (
    card_profile,
    enchant,
    power_use,
    relic_profile,
)
from advisor.golden_set import (
    DEFAULT_GOLDEN_SET_PATH,
    card_reward_request,
    load_golden_set,
)
from advisor.history_requests import starting_decks, unscorable_reason
from advisor.run_history import RunHistoryError, bare_id, load_run, replay_run
from review.benchmark_stats import (
    bootstrap_rate_ci,
    cohens_kappa,
    compare_policy_predictions,
    mcnemar_test,
    paired_bootstrap_ci,
)
from storage.relational import RelationalRepository
from storage.release_database import build_release_database

SPLIT_PATH = ROOT_DIR / "coach" / "eval" / "split.json"
DEV_RUNS_DIR = ROOT_DIR / "coach" / "eval" / "runs" / "dev"
COLLECTED_RUNS_DIR = ROOT_DIR / "build" / "collected-runs"
STRATIFIED_BENCH_PATH = ROOT_DIR / "data" / "card_reward_stratified_bench.json"
KNOWLEDGE_PATH = ROOT_DIR / "data" / "knowledge.json"
COMMUNITY_SCORES_PATH = ROOT_DIR / "data" / "community_scores.json"
FACTS_PATH = ROOT_DIR / "data" / "assembly" / "facts.json"

SIX_CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
REALTIME_BUDGET_MS = 300.0


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _latency_summary(times_ms: Sequence[float]) -> Dict[str, Any]:
    if not times_ms:
        return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0, "over_300ms": 0}
    return {
        "n": len(times_ms),
        "p50_ms": round(_percentile(times_ms, 0.50), 2),
        "p95_ms": round(_percentile(times_ms, 0.95), 2),
        "max_ms": round(max(times_ms), 2),
        "mean_ms": round(statistics.fmean(times_ms), 2),
        "over_300ms": sum(1 for t in times_ms if t > REALTIME_BUDGET_MS),
    }


def _gap_reason(gap: str) -> str:
    """Keep gap category prefix + detail while stripping redundant entity ID."""
    parts = gap.split(":")
    if len(parts) >= 3:
        return f"{parts[0]}:{':'.join(parts[2:])}"
    return gap


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _load_test_run_ids() -> Set[str]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    return {str(rid) for rid in (split.get("test") or ())}


def _discover_non_test_runs(excluded_test_ids: Set[str]) -> List[Tuple[str, Path, str]]:
    """Discover deduplicated non-test .run files from dev + collected-runs."""
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    dev_ids = {str(rid) for rid in (split.get("dev") or ())}
    seen: Dict[str, Tuple[Path, str]] = {}

    if DEV_RUNS_DIR.is_dir():
        for path in sorted(DEV_RUNS_DIR.rglob("*.run")):
            assert "runs/test" not in path.as_posix().lower(), f"Test path leaked: {path}"
            rid = path.stem
            if rid in excluded_test_ids:
                continue
            seen[rid] = (path, "coach_dev")

    if COLLECTED_RUNS_DIR.is_dir():
        for path in sorted(COLLECTED_RUNS_DIR.rglob("*.run")):
            if "runs/test" in path.as_posix().lower():
                continue
            rid = path.stem
            if rid in excluded_test_ids or rid in seen:
                continue
            origin = "coach_dev" if rid in dev_ids else "collected_non_test"
            seen[rid] = (path, origin)

    # Belt-and-suspenders leakage assertion
    leaked = set(seen.keys()) & excluded_test_ids
    assert not leaked, f"Test run leakage detected: {sorted(leaked)}"
    return [(rid, seen[rid][0], seen[rid][1]) for rid in sorted(seen.keys())]


def _score_of(rec: Recommendation, candidate_id: Optional[str]) -> Optional[float]:
    if candidate_id is None:
        return None
    for cand in rec.candidates:
        if cand.candidate_id == candidate_id:
            return cand.score
    return None


def _candidate_has_gap(rec: Recommendation, candidate_id: str) -> bool:
    for cand in rec.candidates:
        if cand.candidate_id == candidate_id:
            if cand.data_gaps:
                return True
            if any(f.get("code") == "unmodeled_mechanic" for f in cand.factors):
                return True
            return False
    return False


def _any_candidate_has_gap(rec: Recommendation) -> bool:
    return any(
        _candidate_has_gap(rec, c.candidate_id)
        for c in rec.candidates
        if c.candidate_id != "skip"
    )


_MECHANIC_GAP_PREFIXES = (
    "card_",
    "relic_",
    "power_",
    "enchantment_",
    "effect_",
    "orb_",
)


def _has_any_mechanic_gap(rec: Recommendation) -> bool:
    if _any_candidate_has_gap(rec):
        return True
    return any(g.startswith(_MECHANIC_GAP_PREFIXES) for g in rec.data_gaps)


def _top1_top2_margin(rec: Recommendation) -> Optional[float]:
    scores = sorted(
        (float(c.score) for c in rec.candidates if c.score is not None),
        reverse=True,
    )
    if len(scores) < 2:
        return None
    return round(scores[0] - scores[1], 2)


def _run_pair_on_view(
    view: Mapping[str, Any],
    v3_reg: PolicyRegistry,
    v4_reg: PolicyRegistry,
) -> Dict[str, Any]:
    req = card_reward_request(view)

    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    rec_v3 = v3_reg.recommend(req)
    v3_cpu_ms = (time.process_time() - t0_cpu) * 1000.0
    v3_wall_ms = (time.perf_counter() - t0_wall) * 1000.0

    t1_wall = time.perf_counter()
    t1_cpu = time.process_time()
    rec_v4 = v4_reg.recommend(req)
    v4_cpu_ms = (time.process_time() - t1_cpu) * 1000.0
    v4_wall_ms = (time.perf_counter() - t1_wall) * 1000.0

    return {
        "req": req,
        "v3": rec_v3,
        "v4": rec_v4,
        "v3_wall_ms": v3_wall_ms,
        "v3_cpu_ms": v3_cpu_ms,
        "v4_wall_ms": v4_wall_ms,
        "v4_cpu_ms": v4_cpu_ms,
    }


def evaluate_golden(
    situations: Sequence[Mapping[str, Any]],
    v3_reg: PolicyRegistry,
    v4_reg: PolicyRegistry,
    excluded_test_ids: Set[str],
    n_resamples: int,
) -> Dict[str, Any]:
    # Verify 0 test-set leakage
    gs_runs = {str((s.get("source") or {}).get("run") or "") for s in situations}
    assert not (gs_runs & excluded_test_ids), "Golden set overlaps with test split!"

    v3_preds: List[str] = []
    v4_preds: List[str] = []
    gold_labels: List[str] = []
    v3_hits: List[bool] = []
    v4_hits: List[bool] = []
    v3_err_first = 0
    v4_err_first = 0
    v3_conf = collections.Counter()
    v4_conf = collections.Counter()
    v3_wall_ms: List[float] = []
    v3_cpu_ms: List[float] = []
    v4_wall_ms: List[float] = []
    v4_cpu_ms: List[float] = []
    stage2_triggered = 0

    skip_gold_v3_hit = 0
    skip_gold_v4_hit = 0
    skip_gold_total = 0
    pick_gold_v3_hit = 0
    pick_gold_v4_hit = 0
    pick_gold_v3_false_skip = 0
    pick_gold_v4_false_skip = 0
    pick_gold_total = 0

    gold_pvs: List[str] = []
    v3_pvs: List[str] = []
    v4_pvs: List[str] = []

    diffs: List[Dict[str, Any]] = []
    conf_diffs: List[Dict[str, Any]] = []
    confirmed_v3_hits = 0
    confirmed_v4_hits = 0
    confirmed_total = 0

    for sit in situations:
        res = _run_pair_on_view(sit["scoring_view"], v3_reg, v4_reg)
        r3: Recommendation = res["v3"]
        r4: Recommendation = res["v4"]
        v3_wall_ms.append(res["v3_wall_ms"])
        v3_cpu_ms.append(res["v3_cpu_ms"])
        v4_wall_ms.append(res["v4_wall_ms"])
        v4_cpu_ms.append(res["v4_cpu_ms"])

        best_set = set(sit["best"])
        err_set = set(sit.get("obvious_errors") or ())
        p3 = r3.recommended_candidate_id or "NONE"
        p4 = r4.recommended_candidate_id or "NONE"
        h3 = p3 in best_set
        h4 = p4 in best_set

        v3_preds.append(p3)
        v4_preds.append(p4)
        gold_labels.append(sit["best"][0])
        v3_hits.append(h3)
        v4_hits.append(h4)

        if p3 in err_set:
            v3_err_first += 1
        if p4 in err_set:
            v4_err_first += 1
        v3_conf[r3.confidence] += 1
        v4_conf[r4.confidence] += 1

        if sit["label_status"] == "confirmed":
            confirmed_total += 1
            confirmed_v3_hits += int(h3)
            confirmed_v4_hits += int(h4)

        stage2 = r4.payload.get("stage2") or {}
        if stage2.get("triggered"):
            stage2_triggered += 1

        is_gold_skip = "skip" in best_set
        gold_pvs.append("skip" if is_gold_skip else "pick")
        v3_pvs.append("skip" if p3 == "skip" else "pick")
        v4_pvs.append("skip" if p4 == "skip" else "pick")

        if is_gold_skip:
            skip_gold_total += 1
            skip_gold_v3_hit += int(p3 == "skip")
            skip_gold_v4_hit += int(p4 == "skip")
        else:
            pick_gold_total += 1
            pick_gold_v3_hit += int(h3)
            pick_gold_v4_hit += int(h4)
            pick_gold_v3_false_skip += int(p3 == "skip")
            pick_gold_v4_false_skip += int(p4 == "skip")

        if r3.confidence != r4.confidence:
            st = sit["scoring_view"]["state"]
            conf_diffs.append({
                "id": sit["id"],
                "character": st["character"],
                "act": st["act"],
                "floor": st["floor"],
                "choice": p3,
                "gold_best": list(sit["best"]),
                "v3_confidence": r3.confidence,
                "v4_confidence": r4.confidence,
                "v3_margin": _top1_top2_margin(r3),
                "v4_margin": _top1_top2_margin(r4),
                "v3_scores": {c.candidate_id: c.score for c in r3.candidates},
                "v4_scores": {c.candidate_id: c.score for c in r4.candidates},
            })

        if p3 != p4:
            if not h3 and h4:
                outcome = "improved"
            elif h3 and not h4:
                outcome = "regressed"
            elif p4 in err_set:
                outcome = "obvious_error_regression"
            else:
                outcome = "neutral_both_miss"
            st = sit["scoring_view"]["state"]
            stage2_cands = stage2.get("candidates") or {}
            diffs.append({
                "id": sit["id"],
                "character": st["character"],
                "act": st["act"],
                "floor": st["floor"],
                "v3_choice": p3,
                "v3_score": _score_of(r3, p3),
                "v3_alt_v4_score": _score_of(r3, p4),
                "v4_choice": p4,
                "v4_score": _score_of(r4, p4),
                "v4_alt_v3_score": _score_of(r4, p3),
                "gold_best": list(sit["best"]),
                "obvious_errors": list(sit.get("obvious_errors") or ()),
                "outcome": outcome,
                "v3_hit": h3,
                "v4_hit": h4,
                "v3_confidence": r3.confidence,
                "v4_confidence": r4.confidence,
                "v3_choice_has_gap": _candidate_has_gap(r3, p3),
                "v4_choice_has_gap": _candidate_has_gap(r4, p4),
                "stage2_v3_cand": stage2_cands.get(p3),
                "stage2_v4_cand": stage2_cands.get(p4),
            })

    v3_ci = bootstrap_rate_ci(v3_hits, n_resamples=n_resamples, seed=42)
    v4_ci = bootstrap_rate_ci(v4_hits, n_resamples=n_resamples, seed=43)
    paired_ci = paired_bootstrap_ci(v3_hits, v4_hits, n_resamples=n_resamples, seed=44)
    mcn = mcnemar_test(v3_hits, v4_hits)
    kappa_v3_v4 = cohens_kappa(v3_preds, v4_preds, n_bootstrap=min(2000, n_resamples), seed=45)
    kappa_pvs_v3 = cohens_kappa(gold_pvs, v3_pvs, n_bootstrap=min(2000, n_resamples), seed=46)
    kappa_pvs_v4 = cohens_kappa(gold_pvs, v4_pvs, n_bootstrap=min(2000, n_resamples), seed=47)

    return {
        "n": len(situations),
        "confirmed_n": confirmed_total,
        "v3_hits": sum(v3_hits),
        "v3_hit_rate": round(sum(v3_hits) / len(situations), 4),
        "v3_confirmed_hits": confirmed_v3_hits,
        "v4_hits": sum(v4_hits),
        "v4_hit_rate": round(sum(v4_hits) / len(situations), 4),
        "v4_confirmed_hits": confirmed_v4_hits,
        "v3_obvious_errors_first": v3_err_first,
        "v4_obvious_errors_first": v4_err_first,
        "v3_vs_v4_exact_match": sum(1 for a, b in zip(v3_preds, v4_preds) if a == b),
        "v3_vs_v4_exact_match_rate": round(sum(1 for a, b in zip(v3_preds, v4_preds) if a == b) / len(situations), 4),
        "stage2_triggered": stage2_triggered,
        "skip_judgment": {
            "gold_skip_total": skip_gold_total,
            "v3_skip_hits": skip_gold_v3_hit,
            "v3_skip_recall": round(skip_gold_v3_hit / skip_gold_total, 4) if skip_gold_total else None,
            "v4_skip_hits": skip_gold_v4_hit,
            "v4_skip_recall": round(skip_gold_v4_hit / skip_gold_total, 4) if skip_gold_total else None,
            "gold_pick_total": pick_gold_total,
            "v3_pick_hits": pick_gold_v3_hit,
            "v4_pick_hits": pick_gold_v4_hit,
            "v3_false_skips": pick_gold_v3_false_skip,
            "v4_false_skips": pick_gold_v4_false_skip,
            "v3_total_skips": sum(1 for x in v3_pvs if x == "skip"),
            "v4_total_skips": sum(1 for x in v4_pvs if x == "skip"),
            "v3_pvs_accuracy": round(sum(1 for a, b in zip(gold_pvs, v3_pvs) if a == b) / len(situations), 4),
            "v4_pvs_accuracy": round(sum(1 for a, b in zip(gold_pvs, v4_pvs) if a == b) / len(situations), 4),
            "v3_pvs_kappa": kappa_pvs_v3.to_dict(),
            "v4_pvs_kappa": kappa_pvs_v4.to_dict(),
        },
        "confidence": {
            "v3": dict(v3_conf),
            "v4": dict(v4_conf),
        },
        "stats": {
            "v3_hit_ci": v3_ci.to_dict(),
            "v4_hit_ci": v4_ci.to_dict(),
            "paired_delta_ci": paired_ci.to_dict(),
            "mcnemar": mcn.to_dict(),
            "v3_vs_v4_exact_kappa": kappa_v3_v4.to_dict(),
        },
        "latency": {
            "v3_wall": _latency_summary(v3_wall_ms),
            "v3_cpu": _latency_summary(v3_cpu_ms),
            "v4_wall": _latency_summary(v4_wall_ms),
            "v4_cpu": _latency_summary(v4_cpu_ms),
        },
        "diffs": diffs,
        "confidence_diffs": conf_diffs,
    }


def evaluate_stratified_bench(
    bench_payload: Mapping[str, Any],
    v3_reg: PolicyRegistry,
    v4_reg: PolicyRegistry,
    excluded_test_ids: Set[str],
    n_resamples: int,
) -> Dict[str, Any]:
    situations = bench_payload.get("situations") or []
    bench_runs = {str(s["source"]["run"]) for s in situations}
    assert not (bench_runs & excluded_test_ids), "Stratified benchmark overlaps with test split!"

    v3_preds: List[str] = []
    v4_preds: List[str] = []
    ref_preds: List[str] = []
    player_choices: List[str] = []
    strata: List[str] = []

    v3_wall_ms: List[float] = []
    v3_cpu_ms: List[float] = []
    v4_wall_ms: List[float] = []
    v4_cpu_ms: List[float] = []

    v3_conf = collections.Counter()
    v4_conf = collections.Counter()
    stage2_triggered = 0

    records: List[Dict[str, Any]] = []

    for sit in situations:
        res = _run_pair_on_view(sit["scoring_view"], v3_reg, v4_reg)
        r3: Recommendation = res["v3"]
        r4: Recommendation = res["v4"]
        v3_wall_ms.append(res["v3_wall_ms"])
        v3_cpu_ms.append(res["v3_cpu_ms"])
        v4_wall_ms.append(res["v4_wall_ms"])
        v4_cpu_ms.append(res["v4_cpu_ms"])

        p3 = r3.recommended_candidate_id or "NONE"
        p4 = r4.recommended_candidate_id or "NONE"
        pc = str(sit["player_choice"])
        ref_top = str((sit.get("baseline_reference") or {}).get("engine_top") or "NONE")

        v3_preds.append(p3)
        v4_preds.append(p4)
        ref_preds.append(ref_top)
        player_choices.append(pc)
        strata.append(str(sit["stratum"]))

        v3_conf[r3.confidence] += 1
        v4_conf[r4.confidence] += 1

        stage2 = r4.payload.get("stage2") or {}
        if stage2.get("triggered"):
            stage2_triggered += 1

        cand_has_gap = _any_candidate_has_gap(r3)
        sit_has_gap = _has_any_mechanic_gap(r3)

        records.append({
            "id": sit["id"],
            "character": sit["character"],
            "act": int(sit["act"]),
            "floor": int(sit["floor"]),
            "decision_type": sit["decision_type"],
            "margin_bucket": sit["margin_bucket"],
            "stratum": sit["stratum"],
            "player_choice": pc,
            "ref_top": ref_top,
            "v3_choice": p3,
            "v4_choice": p4,
            "v3_score": _score_of(r3, p3),
            "v4_score": _score_of(r4, p4),
            "v3_agreed": p3 == pc,
            "v4_agreed": p4 == pc,
            "ref_agreed": ref_top == pc,
            "v3_eq_v4": p3 == p4,
            "v3_conf": r3.confidence,
            "v4_conf": r4.confidence,
            "v3_is_skip": p3 == "skip",
            "v4_is_skip": p4 == "skip",
            "player_is_skip": pc == "skip",
            "cand_has_gap": cand_has_gap,
            "sit_has_gap": sit_has_gap,
            "v3_choice_has_gap": _candidate_has_gap(r3, p3),
            "v4_choice_has_gap": _candidate_has_gap(r4, p4),
            "stage2_triggered": bool(stage2.get("triggered")),
            "stage2_cands": stage2.get("candidates") or {},
            "v3_margin": _top1_top2_margin(r3),
        })

    # Core statistical comparison reusing review/benchmark_stats.py
    paired_vs_player = compare_policy_predictions(
        v3_preds,
        v4_preds,
        player_choices,
        strata=strata,
        n_resamples=n_resamples,
        seed=101,
    )
    unstratified_paired_delta = paired_bootstrap_ci(
        [p == g for p, g in zip(v3_preds, player_choices)],
        [p == g for p, g in zip(v4_preds, player_choices)],
        strata=None,
        n_resamples=n_resamples,
        seed=102,
    )
    ref_vs_v3 = compare_policy_predictions(
        ref_preds,
        v3_preds,
        player_choices,
        strata=strata,
        n_resamples=n_resamples,
        seed=103,
    )

    # Pick vs Skip kappas and McNemar on skip shift
    player_pvs = ["skip" if r["player_is_skip"] else "pick" for r in records]
    v3_pvs = ["skip" if r["v3_is_skip"] else "pick" for r in records]
    v4_pvs = ["skip" if r["v4_is_skip"] else "pick" for r in records]
    pvs_v3_vs_player = cohens_kappa(player_pvs, v3_pvs, n_bootstrap=2000, seed=104)
    pvs_v4_vs_player = cohens_kappa(player_pvs, v4_pvs, n_bootstrap=2000, seed=105)
    pvs_v3_vs_v4 = cohens_kappa(v3_pvs, v4_pvs, n_bootstrap=2000, seed=106)
    skip_shift_mcnemar = mcnemar_test(
        [r["v3_is_skip"] for r in records],
        [r["v4_is_skip"] for r in records],
    )
    exact_v3_vs_v4_kappa = cohens_kappa(v3_preds, v4_preds, n_bootstrap=2000, seed=107)

    def _slice_summary(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {"n": 0}
        v3_h = [r["v3_agreed"] for r in subset]
        v4_h = [r["v4_agreed"] for r in subset]
        m = mcnemar_test(v3_h, v4_h)
        flips = [r for r in subset if not r["v3_eq_v4"]]
        return {
            "n": n,
            "v3_agree": sum(v3_h),
            "v3_agree_rate": round(sum(v3_h) / n, 4),
            "v4_agree": sum(v4_h),
            "v4_agree_rate": round(sum(v4_h) / n, 4),
            "net_gain": sum(v4_h) - sum(v3_h),
            "v3_eq_v4": n - len(flips),
            "v3_eq_v4_rate": round((n - len(flips)) / n, 4),
            "flip_count": len(flips),
            "flip_rate": round(len(flips) / n, 4),
            "improved": sum(1 for r in flips if not r["v3_agreed"] and r["v4_agreed"]),
            "regressed": sum(1 for r in flips if r["v3_agreed"] and not r["v4_agreed"]),
            "neutral_flip": sum(1 for r in flips if r["v3_agreed"] == r["v4_agreed"]),
            "player_skip_rate": round(sum(r["player_is_skip"] for r in subset) / n, 4),
            "v3_skip_rate": round(sum(r["v3_is_skip"] for r in subset) / n, 4),
            "v4_skip_rate": round(sum(r["v4_is_skip"] for r in subset) / n, 4),
            "mcnemar_exact_p": round(m.exact_p_value, 6),
        }

    by_character = {
        ch: _slice_summary([r for r in records if r["character"] == ch])
        for ch in sorted({r["character"] for r in records})
    }
    by_act = {
        f"act{act}": _slice_summary([r for r in records if r["act"] == act])
        for act in sorted({r["act"] for r in records})
    }
    by_decision_type = {
        dt: _slice_summary([r for r in records if r["decision_type"] == dt])
        for dt in ("pick", "skip")
    }
    by_margin_bucket = {
        mb: _slice_summary([r for r in records if r["margin_bucket"] == mb])
        for mb in ("close_call", "high_margin")
    }

    # Incomplete-mechanics stability splits
    cand_with_gap = [r for r in records if r["cand_has_gap"]]
    cand_no_gap = [r for r in records if not r["cand_has_gap"]]
    sit_with_gap = [r for r in records if r["sit_has_gap"]]
    sit_no_gap = [r for r in records if not r["sit_has_gap"]]

    flips = [r for r in records if not r["v3_eq_v4"]]
    asymmetric_to_gapped = [
        r for r in flips if (not r["v3_choice_has_gap"]) and r["v4_choice_has_gap"]
    ]
    asymmetric_from_gapped = [
        r for r in flips if r["v3_choice_has_gap"] and (not r["v4_choice_has_gap"])
    ]
    flip_pick_to_skip = [r for r in flips if (not r["v3_is_skip"]) and r["v4_is_skip"]]
    flip_skip_to_pick = [r for r in flips if r["v3_is_skip"] and (not r["v4_is_skip"])]
    flip_card_to_card = [r for r in flips if (not r["v3_is_skip"]) and (not r["v4_is_skip"])]

    return {
        "n": len(records),
        "unique_runs": len(bench_runs),
        "stage2_triggered": stage2_triggered,
        "v3_eq_v4_count": sum(r["v3_eq_v4"] for r in records),
        "v3_eq_v4_rate": round(sum(r["v3_eq_v4"] for r in records) / len(records), 4),
        "skip_rates": {
            "player": round(sum(r["player_is_skip"] for r in records) / len(records), 4),
            "player_count": sum(r["player_is_skip"] for r in records),
            "v3": round(sum(r["v3_is_skip"] for r in records) / len(records), 4),
            "v3_count": sum(r["v3_is_skip"] for r in records),
            "v4": round(sum(r["v4_is_skip"] for r in records) / len(records), 4),
            "v4_count": sum(r["v4_is_skip"] for r in records),
            "baseline_ref": round(sum(1 for p in ref_preds if p == "skip") / len(records), 4),
            "baseline_ref_count": sum(1 for p in ref_preds if p == "skip"),
        },
        "confidence": {
            "v3": dict(v3_conf),
            "v4": dict(v4_conf),
        },
        "stats": {
            "paired_vs_player_stratified": paired_vs_player,
            "paired_vs_player_unstratified": unstratified_paired_delta.to_dict(),
            "baseline_ref_vs_v3": ref_vs_v3,
            "v3_vs_v4_exact_kappa": exact_v3_vs_v4_kappa.to_dict(),
            "pvs_kappa_v3_vs_player": pvs_v3_vs_player.to_dict(),
            "pvs_kappa_v4_vs_player": pvs_v4_vs_player.to_dict(),
            "pvs_kappa_v3_vs_v4": pvs_v3_vs_v4.to_dict(),
            "skip_shift_mcnemar": skip_shift_mcnemar.to_dict(),
        },
        "latency": {
            "v3_wall": _latency_summary(v3_wall_ms),
            "v3_cpu": _latency_summary(v3_cpu_ms),
            "v4_wall": _latency_summary(v4_wall_ms),
            "v4_cpu": _latency_summary(v4_cpu_ms),
        },
        "by_character": by_character,
        "by_act": by_act,
        "by_decision_type": by_decision_type,
        "by_margin_bucket": by_margin_bucket,
        "gap_stability": {
            "candidate_with_gap": _slice_summary(cand_with_gap),
            "candidate_without_gap": _slice_summary(cand_no_gap),
            "situation_with_gap": _slice_summary(sit_with_gap),
            "situation_without_gap": _slice_summary(sit_no_gap),
            "flip_directions": {
                "total_flips": len(flips),
                "pick_to_skip": len(flip_pick_to_skip),
                "pick_to_skip_improved": sum(1 for r in flip_pick_to_skip if r["v4_agreed"]),
                "pick_to_skip_regressed": sum(1 for r in flip_pick_to_skip if r["v3_agreed"]),
                "skip_to_pick": len(flip_skip_to_pick),
                "skip_to_pick_improved": sum(1 for r in flip_skip_to_pick if r["v4_agreed"]),
                "skip_to_pick_regressed": sum(1 for r in flip_skip_to_pick if r["v3_agreed"]),
                "card_to_card": len(flip_card_to_card),
                "card_to_card_improved": sum(1 for r in flip_card_to_card if not r["v3_agreed"] and r["v4_agreed"]),
                "card_to_card_regressed": sum(1 for r in flip_card_to_card if r["v3_agreed"] and not r["v4_agreed"]),
                "asymmetric_full_to_gapped_count": len(asymmetric_to_gapped),
                "asymmetric_full_to_gapped_cases": [
                    {
                        "id": r["id"],
                        "v3": r["v3_choice"],
                        "v4": r["v4_choice"],
                        "player": r["player_choice"],
                        "v3_agreed": r["v3_agreed"],
                        "v4_agreed": r["v4_agreed"],
                    }
                    for r in asymmetric_to_gapped
                ],
                "asymmetric_gapped_to_full_count": len(asymmetric_from_gapped),
            },
        },
        "flips": [
            {
                "id": r["id"],
                "character": r["character"],
                "act": r["act"],
                "floor": r["floor"],
                "v3_choice": r["v3_choice"],
                "v3_score": r["v3_score"],
                "v4_choice": r["v4_choice"],
                "v4_score": r["v4_score"],
                "player_choice": r["player_choice"],
                "v3_agreed": r["v3_agreed"],
                "v4_agreed": r["v4_agreed"],
                "cand_has_gap": r["cand_has_gap"],
                "v3_choice_has_gap": r["v3_choice_has_gap"],
                "v4_choice_has_gap": r["v4_choice_has_gap"],
                "stage2_v3": (r["stage2_cands"] or {}).get(r["v3_choice"]),
                "stage2_v4": (r["stage2_cands"] or {}).get(r["v4_choice"]),
            }
            for r in flips
        ],
    }


def _suggest_fix(entity_kind: str, gaps: Sequence[str]) -> str:
    joined = " | ".join(gaps)
    if entity_kind == "power":
        if "power_unreviewed" in joined or "power_missing" in joined or "power_status:" in joined:
            return "data/assembly/facts.json 补齐 Power IL 审查并在 advisor/deck_mechanics.py:power_use() 建模"
        if "retain_hand" in joined:
            return "advisor/deck_mechanics.py:power_use() + _Engine 补齐手牌保留（Retain）跨回合防卡手/留防御收益"
        if "card_generated" in joined or "effect:add_card" in joined:
            return "advisor/deck_mechanics.py:power_use() + _Engine 补齐衍生牌触发/每回合随机加牌期望"
        if "power_applied" in joined:
            return "advisor/deck_mechanics.py:power_use() + _Engine 补齐施加特定 Debuff/Power 时的联动触发"
        if "card_target" in joined:
            return "advisor/deck_mechanics.py:power_use() + _Engine 补齐单体改群体（如 SeekingEdge 君王之剑改 AOE）"
        if "key:set" in joined:
            return "advisor/deck_mechanics.py:power_use() + _Engine 补齐首牌/固定减费至 0（cost_modifier:set）建模"
        return "advisor/deck_mechanics.py:power_use() / _Engine 补齐该能力触发器或效果建模"
    if entity_kind == "relic":
        if "Plating" in joined or "power:" in joined:
            return "advisor/deck_mechanics.py:power_use() 补齐 Plating 等能力后，relic_profile() 自动生效"
        if "card_reward_choice" in joined or "PAELS_WING" in joined:
            return "advisor/deck_mechanics.py:relic_profile()（属局外选牌交互遗物，需在选牌/遗物策略侧建跨战期望）"
        if "cost" in joined or "discount" in joined:
            return "advisor/deck_mechanics.py:relic_profile() + _Engine 费用减免建模"
        return "advisor/deck_mechanics.py:relic_profile() + _Engine 补齐遗物触发器/效果建模"
    # card
    if "DOOM" in joined or "doom" in joined.lower():
        return "advisor/deck_mechanics.py:card_profile() / _Engine 补齐 DOOM（厄运）施加与致死阈值折算（或支持 amount_from:damage_dealt）"
    if "effect:move_card" in joined:
        return "advisor/deck_mechanics.py:_move_to_hand() / _Engine 补齐弃牌堆检索与牌库顶放回（控牌序/精准抽牌）估值"
    if "target_intends_attack" in joined:
        return "advisor/deck_mechanics.py:effect_unsupported() / _Engine 按敌方攻击意图占比（Situation.incoming_attack）折算条件虚弱收益"
    if "choice_upgraded" in joined:
        return "advisor/deck_mechanics.py:card_profile() / _upgrade_branch() 补齐升级后“随机→自选消耗/弃牌”分支差异"
    if "draw_pile_empty" in joined:
        return "advisor/deck_mechanics.py:effect_unsupported() / _Engine 按抽牌堆清空条件概率折算高风险高爆发牌（如 GrandFinale）"
    if "effect_key:powered" in joined:
        return "advisor/deck_mechanics.py:effect_unsupported() / _Engine 支持未受力量/易伤加成（powered:false）的纯伤害/衍生灵魂收益"
    if "card_effect_text_only" in joined:
        return "data/assembly/facts.json 将 text-only 效果结构化 + advisor/deck_mechanics.py:card_profile()/_Engine 消费"
    if "power_applied" in joined or "card_generated" in joined or "power_unsupported" in joined or "power_effect_unsupported" in joined:
        return "advisor/deck_mechanics.py:power_use() 与 _Engine 补齐对应 Power 触发器建模"
    if "mechanics" in joined:
        return "advisor/deck_mechanics.py:card_profile() / _Engine 补齐卡牌被动触发器（mechanics 列表）建模"
    return "advisor/deck_mechanics.py:card_profile() / effect_unsupported() / _Engine 补齐未支持效果"


def analyze_coverage_and_gaps(
    repository: RelationalRepository,
    v3_policy: DeckFitnessPolicy,
    golden_situations: Sequence[Mapping[str, Any]],
    bench_payload: Mapping[str, Any],
    excluded_test_ids: Set[str],
) -> Dict[str, Any]:
    knowledge = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))

    cards_meta = {str(c["id"]).upper(): c for c in knowledge.get("cards") or ()}
    relics_meta = {str(r["id"]).upper(): r for r in knowledge.get("relics") or ()}
    facts_by_key = {str(e.get("entity_key") or ""): e for e in facts.get("entities") or ()}

    # Build power name/class map from facts
    power_class_to_id: Dict[str, str] = {}
    power_id_to_class: Dict[str, str] = {}
    for e in facts.get("entities") or ():
        ek = str(e.get("entity_key") or "")
        if ek.startswith("powers:"):
            pid = ek.split(":", 1)[1]
            cls = str(e.get("class") or "").removesuffix("Power")
            if cls:
                power_class_to_id[cls.upper()] = pid
                power_class_to_id[cls] = pid
                power_id_to_class[pid] = cls

    # 1. Coverage rates across all 6 characters + other entity groups
    card_gaps_map: Dict[str, Tuple[str, ...]] = {}
    relic_gaps_map: Dict[str, Tuple[str, ...]] = {}
    power_gaps_map: Dict[str, Tuple[str, ...]] = {}

    by_group = collections.defaultdict(lambda: [0, 0])  # [total, full]
    power_total_incl_unreviewed = 0
    power_full_incl_unreviewed = 0

    for entry in facts.get("entities") or ():
        kind, _, eid = str(entry.get("entity_key") or "").partition(":")
        status = entry.get("status")
        if kind == "powers":
            power_total_incl_unreviewed += 1
        if status != "converted":
            if kind == "powers":
                power_gaps_map[eid] = (f"power_status:{status}",)
            continue

        if kind == "cards":
            grp = str(cards_meta.get(eid, {}).get("color") or "OTHER").upper()
            seen: List[str] = []
            for up in (0, 1):
                _, found = card_profile(repository, eid, up)
                seen.extend(found)
            gaps = tuple(dict.fromkeys(seen))
            card_gaps_map[eid] = gaps
        elif kind == "relics":
            grp = "RELIC"
            _, gaps = relic_profile(repository, eid)
            relic_gaps_map[eid] = gaps
        elif kind == "powers":
            grp = "POWER"
            cls = str(entry.get("class") or "").removesuffix("Power")
            _, gaps = power_use(repository, cls, 1)
            power_gaps_map[eid] = gaps
            if not gaps:
                power_full_incl_unreviewed += 1
        elif kind == "enchantments":
            grp = "ENCHANTMENT"
            strike, _ = card_profile(repository, "STRIKE_IRONCLAD", 0)
            _, gaps = enchant(strike, entry, 1.0)
        else:
            continue
        by_group[grp][0] += 1
        by_group[grp][1] += int(len(gaps) == 0)

    # Single-player reward pool coverage per character (the 6 playable characters)
    reward_pool_coverage: Dict[str, Dict[str, Any]] = {}
    for ch in SIX_CHARACTERS:
        sp_total = 0
        sp_full = 0
        all_pool_total = 0
        all_pool_full = 0
        for cid, _rarity in repository.card_reward_pool(ch):
            all_pool_total += 1
            gaps = card_gaps_map.get(cid, ())
            if not gaps:
                all_pool_full += 1
            fact = facts_by_key.get(f"cards:{cid}")
            if fact is not None and fact.get("multiplayer_only"):
                continue
            sp_total += 1
            if not gaps:
                sp_full += 1
        col_tot, col_full = by_group.get(ch, [0, 0])
        reward_pool_coverage[ch] = {
            "color_pool_full": col_full,
            "color_pool_total": col_tot,
            "color_pool_rate": round(col_full / col_tot, 4) if col_tot else 0.0,
            "reward_pool_all_full": all_pool_full,
            "reward_pool_all_total": all_pool_total,
            "reward_pool_all_rate": round(all_pool_full / all_pool_total, 4) if all_pool_total else 0.0,
            "sp_reward_pool_full": sp_full,
            "sp_reward_pool_total": sp_total,
            "sp_reward_pool_rate": round(sp_full / sp_total, 4) if sp_total else 0.0,
        }

    # 2. Scan deduplicated non-test corpus (dev + collected-runs + stratified bench + golden set)
    non_test_runs = _discover_non_test_runs(excluded_test_ids)
    decks = starting_decks(KNOWLEDGE_PATH)
    known_cards = {str(c["id"]).upper() for c in knowledge.get("cards") or ()}
    known_encounters = {
        str(e["entity_key"]).split(":", 1)[1]
        for e in facts.get("entities") or ()
        if str(e.get("entity_key") or "").startswith("encounters:")
    }

    bench_keys: Set[Tuple[str, int, int]] = set()
    # Map (run_id, floor, occurrence_idx) -> bench situation id
    bench_occ_counter: Dict[Tuple[str, int], int] = collections.Counter()
    for s in bench_payload.get("situations") or ():
        rk = (str(s["source"]["run"]), int(s["floor"]))
        bench_occ_counter[rk] += 1
        bench_keys.add((rk[0], rk[1], bench_occ_counter[rk]))

    # Collect deduplicated scorable situations
    corpus_situations: List[Dict[str, Any]] = []
    corpus_stats = collections.Counter()
    run_chars = collections.Counter()

    for rid, path, origin in non_test_runs:
        try:
            raw = load_run(path)
        except Exception:
            corpus_stats["unreadable_runs"] += 1
            continue
        players = raw.get("players") or ()
        if len(players) != 1:
            corpus_stats["multiplayer_runs_skipped"] += 1
            continue
        ch = bare_id(players[0]["character"])
        if ch not in decks:
            corpus_stats["unknown_char_runs_skipped"] += 1
            continue
        try:
            rep = replay_run(raw, decks[ch], rid)
        except (AttributeError, KeyError, TypeError, ValueError, RunHistoryError):
            corpus_stats["replay_error_runs_skipped"] += 1
            continue
        if rep["problems"]:
            corpus_stats["replay_mismatch_runs_skipped"] += 1
            continue

        corpus_stats["replayed_single_player_runs"] += 1
        run_chars[ch] += 1
        win = bool(raw.get("win", False))
        floor_occ: Dict[int, int] = collections.Counter()
        for sit in rep["situations"]:
            view = sit["scoring_view"]
            if unscorable_reason(view, known_cards, known_encounters) is not None:
                corpus_stats["unscorable_run_decisions"] += 1
                continue
            fl = int(sit["source"]["floor"])
            floor_occ[fl] += 1
            in_bench = (rid, fl, floor_occ[fl]) in bench_keys
            corpus_situations.append({
                "source_tag": "stratified_bench" if in_bench else f"run_history:{origin}",
                "run_id": rid,
                "character": ch,
                "win": win,
                "view": view,
                "is_golden": False,
            })

    # Add 79 golden set situations (distinct live/reconstructed snapshots)
    for sit in golden_situations:
        src = sit.get("source") or {}
        rid = str(src.get("run_id") or src.get("run") or sit["id"])
        corpus_situations.append({
            "source_tag": "golden_set",
            "run_id": rid,
            "character": str(sit["scoring_view"]["state"]["character"]).upper(),
            "win": False,
            "view": sit["scoring_view"],
            "is_golden": True,
        })

    corpus_stats["total_deduplicated_decisions"] = len(corpus_situations)
    corpus_stats["from_golden_set"] = sum(1 for x in corpus_situations if x["is_golden"])
    corpus_stats["from_stratified_bench"] = sum(
        1 for x in corpus_situations if x["source_tag"] == "stratified_bench"
    )
    corpus_stats["from_extra_non_test_runs"] = (
        corpus_stats["total_deduplicated_decisions"]
        - corpus_stats["from_golden_set"]
        - corpus_stats["from_stratified_bench"]
    )

    # Track per-entity stats across all deduplicated decisions
    v3_reg = PolicyRegistry([v3_policy])
    params = repository.mechanic_constant(PARAMETERS_KEY) or {}
    conf_allowance = float(params.get("confidence_gap_allowance", 4.0))

    def _new_bucket() -> Dict[str, Any]:
        return {
            "candidate_offers": 0,
            "deck_or_relic_decisions": 0,
            "golden_candidate_offers": 0,
            "golden_deck_or_relic": 0,
            "runtime_gap_decisions": 0,
            "close_call_decisions": 0,
            "competitive_candidate_offers": 0,  # within 3.0 pts of Top-1
            "confidence_degrade_offers": 0,     # within confidence_gap_allowance of Top-1
            "win_run_decisions": 0,
            "distinct_runs": set(),
            "decision_indices": set(),
            "characters_seen": collections.Counter(),
            "gap_codes": collections.Counter(),
        }

    entity_stats: Dict[str, Dict[str, Any]] = collections.defaultdict(_new_bucket)

    for idx, item in enumerate(corpus_situations):
        view = item["view"]
        run_id = item["run_id"]
        ch = item["character"]
        is_golden = item["is_golden"]
        is_win = item["win"]

        req = card_reward_request(view)
        rec = v3_reg.recommend(req)
        margin = _top1_top2_margin(rec)
        is_close = (margin is not None and margin < 2.0)
        top_score = _score_of(rec, rec.recommended_candidate_id)

        # Track cards offered as candidates
        seen_cands_in_dec: Set[str] = set()
        for cand_env, assess in zip(view.get("candidates") or (), rec.candidates):
            if cand_env.get("candidate_id") == "skip":
                continue
            cid = str((cand_env.get("payload") or {}).get("card") or cand_env.get("entity_id") or "").upper()
            if not cid:
                continue
            up = int((cand_env.get("payload") or {}).get("upgrades") or 0)
            _, c_gaps = v3_policy._card(cid, up)
            all_c_gaps = tuple(dict.fromkeys((*c_gaps, *assess.data_gaps)))
            if not all_c_gaps:
                continue
            key = f"cards:{cid}"
            b = entity_stats[key]
            b["candidate_offers"] += 1
            if is_golden:
                b["golden_candidate_offers"] += 1
            if is_close:
                b["close_call_decisions"] += 1
            if top_score is not None and assess.score is not None:
                diff_to_top = top_score - float(assess.score)
                if diff_to_top <= 3.0:
                    b["competitive_candidate_offers"] += 1
                if diff_to_top <= conf_allowance and rec.confidence == "low":
                    b["confidence_degrade_offers"] += 1
            if is_win and idx not in b["decision_indices"]:
                b["win_run_decisions"] += 1
            b["distinct_runs"].add(run_id)
            b["decision_indices"].add(idx)
            b["characters_seen"][ch] += 1
            for g in all_c_gaps:
                b["gap_codes"][_gap_reason(g)] += 1
            seen_cands_in_dec.add(cid)

        # Track owned deck cards with gaps
        seen_deck_in_dec: Set[str] = set()
        for entry in (view.get("state") or {}).get("deck") or ():
            cid = str(entry.get("card") or "").upper()
            if not cid or cid in seen_deck_in_dec:
                continue
            up = int(entry.get("upgrades") or 0)
            _, c_gaps = v3_policy._card(cid, up)
            if not c_gaps:
                continue
            seen_deck_in_dec.add(cid)
            key = f"cards:{cid}"
            b = entity_stats[key]
            b["deck_or_relic_decisions"] += 1
            if is_golden:
                b["golden_deck_or_relic"] += 1
            if is_close and cid not in seen_cands_in_dec:
                b["close_call_decisions"] += 1
            if is_win and idx not in b["decision_indices"]:
                b["win_run_decisions"] += 1
            b["distinct_runs"].add(run_id)
            b["decision_indices"].add(idx)
            b["characters_seen"][ch] += 1
            for g in c_gaps:
                b["gap_codes"][_gap_reason(g)] += 1

        # Track owned relics with gaps
        seen_relics_in_dec: Set[str] = set()
        for rid_raw in (view.get("state") or {}).get("relics") or ():
            relic_id = str(rid_raw).upper()
            if not relic_id or relic_id in seen_relics_in_dec:
                continue
            _, r_gaps = v3_policy._relic(relic_id)
            if not r_gaps:
                continue
            seen_relics_in_dec.add(relic_id)
            key = f"relics:{relic_id}"
            b = entity_stats[key]
            b["deck_or_relic_decisions"] += 1
            if is_golden:
                b["golden_deck_or_relic"] += 1
            if is_close:
                b["close_call_decisions"] += 1
            if is_win and idx not in b["decision_indices"]:
                b["win_run_decisions"] += 1
            b["distinct_runs"].add(run_id)
            b["decision_indices"].add(idx)
            b["characters_seen"][ch] += 1
            for g in r_gaps:
                b["gap_codes"][_gap_reason(g)] += 1

        # Track runtime power gaps directly emitted in rec.data_gaps
        seen_powers_in_dec: Set[str] = set()
        for g in rec.data_gaps:
            if not g.startswith("power_"):
                continue
            parts = g.split(":")
            if len(parts) < 2:
                continue
            raw_pname = parts[1]
            pid = power_class_to_id.get(raw_pname) or power_class_to_id.get(raw_pname.upper()) or raw_pname.upper()
            if pid in seen_powers_in_dec:
                continue
            seen_powers_in_dec.add(pid)
            key = f"powers:{pid}"
            b = entity_stats[key]
            b["runtime_gap_decisions"] += 1
            if is_golden:
                b["golden_deck_or_relic"] += 1
            if is_close:
                b["close_call_decisions"] += 1
            if is_win and idx not in b["decision_indices"]:
                b["win_run_decisions"] += 1
            b["distinct_runs"].add(run_id)
            b["decision_indices"].add(idx)
            b["characters_seen"][ch] += 1
            b["gap_codes"][_gap_reason(g)] += 1

    # Rank gap-bearing entities by frequency x impact
    ranked_gaps: List[Dict[str, Any]] = []
    for entity_key, b in entity_stats.items():
        kind_plural, _, eid = entity_key.partition(":")
        entity_kind = kind_plural.rstrip("s")
        n_dec = len(b["decision_indices"])
        if n_dec == 0:
            continue

        if entity_kind == "card":
            meta = cards_meta.get(eid, {})
            zh_name = str(meta.get("name") or eid)
            owner = str(meta.get("color") or "OTHER").upper()
        elif entity_kind == "relic":
            meta = relics_meta.get(eid, {})
            zh_name = str(meta.get("name") or eid)
            pool = str(meta.get("pool") or "SHARED").upper()
            owner = pool
        else:
            zh_name = power_id_to_class.get(eid, eid)
            owner = b["characters_seen"].most_common(1)[0][0] if b["characters_seen"] else "SHARED"

        weighted_freq = (
            2.0 * b["candidate_offers"]
            + 0.5 * b["deck_or_relic_decisions"]
            + 3.0 * b["golden_candidate_offers"]
            + 1.0 * b["golden_deck_or_relic"]
            + 1.5 * b["runtime_gap_decisions"]
        )
        close_ratio = b["close_call_decisions"] / max(1, n_dec)
        comp_ratio = (
            b["competitive_candidate_offers"] / max(1, b["candidate_offers"])
            if b["candidate_offers"] > 0
            else 0.0
        )
        win_ratio = b["win_run_decisions"] / max(1, n_dec)
        conf_ratio = (
            b["confidence_degrade_offers"] / max(1, b["candidate_offers"])
            if b["candidate_offers"] > 0
            else 0.0
        )
        impact_multiplier = round(
            1.0 + 1.0 * close_ratio + 0.5 * comp_ratio + 0.5 * win_ratio + 0.3 * conf_ratio,
            3,
        )
        priority_score = round(weighted_freq * impact_multiplier, 2)
        top_gaps = [g for g, _ in b["gap_codes"].most_common(4)]

        ranked_gaps.append({
            "entity_key": entity_key,
            "entity_id": eid,
            "entity_kind": entity_kind,
            "zh_name": zh_name,
            "character": owner,
            "gap_codes": top_gaps,
            "priority_score": priority_score,
            "weighted_freq": round(weighted_freq, 2),
            "impact_multiplier": impact_multiplier,
            "decision_freq": n_dec,
            "distinct_runs": len(b["distinct_runs"]),
            "candidate_offers": b["candidate_offers"],
            "deck_or_relic_decisions": b["deck_or_relic_decisions"],
            "runtime_gap_decisions": b["runtime_gap_decisions"],
            "golden_candidate_offers": b["golden_candidate_offers"],
            "golden_deck_or_relic": b["golden_deck_or_relic"],
            "close_call_decisions": b["close_call_decisions"],
            "competitive_candidate_offers": b["competitive_candidate_offers"],
            "confidence_degrade_offers": b["confidence_degrade_offers"],
            "win_run_decisions": b["win_run_decisions"],
            "suggested_fix": _suggest_fix(entity_kind, top_gaps),
        })

    ranked_gaps.sort(key=lambda r: (-r["priority_score"], -r["decision_freq"], r["entity_key"]))

    # Also summarize FOOL card gaps by gap reason (since FOOL has 0 legacy v0.98 runs)
    fool_gap_reasons: Dict[str, List[Dict[str, str]]] = collections.defaultdict(list)
    for cid, rarity in repository.card_reward_pool("FOOL"):
        fact = facts_by_key.get(f"cards:{cid}")
        if fact is not None and fact.get("multiplayer_only"):
            continue
        gaps = card_gaps_map.get(cid, ())
        if not gaps:
            continue
        zh_name = str(cards_meta.get(cid, {}).get("name") or cid)
        for g in gaps:
            fool_gap_reasons[_gap_reason(g)].append({"id": cid, "name": zh_name, "rarity": rarity})

    fool_spotlight = [
        {
            "gap_reason": reason_key,
            "card_count": len(items),
            "cards": items[:8],
        }
        for reason_key, items in sorted(fool_gap_reasons.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]

    # Top global gap reasons across all converted entities
    global_reasons: Dict[str, List[str]] = collections.defaultdict(list)
    for cid, gaps in card_gaps_map.items():
        for g in gaps:
            global_reasons[_gap_reason(g)].append(f"cards:{cid}")
    for rid, gaps in relic_gaps_map.items():
        for g in gaps:
            global_reasons[_gap_reason(g)].append(f"relics:{rid}")
    for pid, gaps in power_gaps_map.items():
        for g in gaps:
            global_reasons[_gap_reason(g)].append(f"powers:{pid}")

    return {
        "corpus_stats": dict(corpus_stats),
        "replayed_runs_by_char": dict(run_chars),
        "six_char_coverage": reward_pool_coverage,
        "other_group_coverage": {
            grp: {
                "full": by_group[grp][1],
                "total": by_group[grp][0],
                "rate": round(by_group[grp][1] / by_group[grp][0], 4) if by_group[grp][0] else 0.0,
            }
            for grp in sorted(by_group.keys())
            if grp not in SIX_CHARACTERS
        },
        "power_all_coverage": {
            "full": power_full_incl_unreviewed,
            "total_incl_unreviewed": power_total_incl_unreviewed,
            "rate": round(power_full_incl_unreviewed / power_total_incl_unreviewed, 4)
            if power_total_incl_unreviewed else 0.0,
        },
        "top20_gaps": ranked_gaps[:20],
        "top30_gaps": ranked_gaps[:30],
        "total_observed_gap_entities": len(ranked_gaps),
        "fool_spotlight": fool_spotlight[:10],
        "top_global_gap_reasons": [
            {"reason": k, "entity_count": len(v), "sample": v[:6]}
            for k, v in sorted(global_reasons.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:15]
        ],
    }


def _print_summary(report: Mapping[str, Any]) -> None:
    gs = report["golden_set"]
    sb = report["stratified_bench"]
    cov = report["coverage_and_gaps"]

    print("=" * 76)
    print("PART 1A: 79-Case Golden Set (V3 vs V4)")
    print("=" * 76)
    print(
        f"V3: {gs['v3_hits']}/{gs['n']} ({gs['v3_hit_rate']:.2%}) "
        f"95% CI [{gs['stats']['v3_hit_ci']['ci_low']:.2%}, {gs['stats']['v3_hit_ci']['ci_high']:.2%}], "
        f"obvious_err={gs['v3_obvious_errors_first']}, conf={gs['confidence']['v3']}"
    )
    print(
        f"V4: {gs['v4_hits']}/{gs['n']} ({gs['v4_hit_rate']:.2%}) "
        f"95% CI [{gs['stats']['v4_hit_ci']['ci_low']:.2%}, {gs['stats']['v4_hit_ci']['ci_high']:.2%}], "
        f"obvious_err={gs['v4_obvious_errors_first']}, conf={gs['confidence']['v4']}"
    )
    print(
        f"Exact V3==V4: {gs['v3_vs_v4_exact_match']}/{gs['n']} ({gs['v3_vs_v4_exact_match_rate']:.2%}), "
        f"Stage-2 triggered: {gs['stage2_triggered']}/{gs['n']}, "
        f"McNemar exact p={gs['stats']['mcnemar']['exact_p_value']}"
    )
    sj = gs["skip_judgment"]
    print(
        f"Skip hits: V3={sj['v3_skip_hits']}/{sj['gold_skip_total']} ({sj['v3_skip_recall']:.2%}), "
        f"V4={sj['v4_skip_hits']}/{sj['gold_skip_total']} ({sj['v4_skip_recall']:.2%}) | "
        f"Pick-vs-Skip acc: V3={sj['v3_pvs_accuracy']:.2%} (k={sj['v3_pvs_kappa']['kappa']:.3f}), "
        f"V4={sj['v4_pvs_accuracy']:.2%} (k={sj['v4_pvs_kappa']['kappa']:.3f})"
    )
    print(f"Latency (wall ms) V3={gs['latency']['v3_wall']} | V4={gs['latency']['v4_wall']}")
    print(f"Golden Set V3!=V4 diffs ({len(gs['diffs'])}):")
    for d in gs["diffs"]:
        print(
            f"  - {d['id']} ({d['character']} A{d['act']}F{d['floor']}): "
            f"V3={d['v3_choice']}({d['v3_score']}) -> V4={d['v4_choice']}({d['v4_score']}), "
            f"best={d['gold_best']} [{d['outcome']}]"
        )

    print("\n" + "=" * 76)
    print("PART 1B: 260-Case Stratified Benchmark (V3 vs V4)")
    print("=" * 76)
    ps = sb["stats"]["paired_vs_player_stratified"]
    print(
        f"V3 vs player: {ps['baseline']['mean']:.2%} "
        f"[{ps['baseline']['ci_low']:.2%}, {ps['baseline']['ci_high']:.2%}]"
    )
    print(
        f"V4 vs player: {ps['candidate']['mean']:.2%} "
        f"[{ps['candidate']['ci_low']:.2%}, {ps['candidate']['ci_high']:.2%}]"
    )
    print(
        f"Stratified delta: {ps['paired_delta']['delta']:+.2%} "
        f"[{ps['paired_delta']['ci_low']:+.2%}, {ps['paired_delta']['ci_high']:+.2%}], "
        f"McNemar exact p={ps['mcnemar']['exact_p_value']} "
        f"(b={ps['mcnemar']['baseline_only']}, c={ps['mcnemar']['candidate_only']}, net={ps['mcnemar']['net_gain']:+d})"
    )
    print(
        f"V3==V4: {sb['v3_eq_v4_count']}/{sb['n']} ({sb['v3_eq_v4_rate']:.2%}), "
        f"exact kappa={sb['stats']['v3_vs_v4_exact_kappa']['kappa']:.3f}, "
        f"Stage-2 triggered={sb['stage2_triggered']}/{sb['n']}"
    )
    print(
        f"Skip rate: player={sb['skip_rates']['player']:.2%}, "
        f"V3={sb['skip_rates']['v3']:.2%}, V4={sb['skip_rates']['v4']:.2%} "
        f"(skip shift McNemar p={sb['stats']['skip_shift_mcnemar']['exact_p_value']})"
    )
    print(f"Confidence: V3={sb['confidence']['v3']} | V4={sb['confidence']['v4']}")
    print(f"Latency (wall ms) V3={sb['latency']['v3_wall']} | V4={sb['latency']['v4_wall']}")
    print(f"Latency (cpu  ms) V3={sb['latency']['v3_cpu']} | V4={sb['latency']['v4_cpu']}")
    print("Gap stability:")
    for k in ("candidate_with_gap", "candidate_without_gap", "situation_with_gap", "situation_without_gap"):
        s = sb["gap_stability"][k]
        if s["n"] == 0:
            print(f"  {k:22} n=  0")
            continue
        print(
            f"  {k:22} n={s['n']:3d} flip={s['flip_count']:2d} ({s['flip_rate']:.1%}) "
            f"V3={s['v3_agree_rate']:.1%} V4={s['v4_agree_rate']:.1%} net={s['net_gain']:+d} "
            f"(+{s['improved']}/-{s['regressed']})"
        )
    print("  Flip directions:", sb["gap_stability"]["flip_directions"])

    print("\n" + "=" * 76)
    print("PART 2: 6-Character Coverage & Top 20 Mechanic Gaps")
    print("=" * 76)
    print("Corpus stats:", cov["corpus_stats"])
    print("6-Character Coverage (full color pool / single-player reward pool):")
    for ch, c in cov["six_char_coverage"].items():
        print(
            f"  {ch:12} color={c['color_pool_full']:2d}/{c['color_pool_total']:2d} ({c['color_pool_rate']:.1%}) | "
            f"sp_reward={c['sp_reward_pool_full']:2d}/{c['sp_reward_pool_total']:2d} ({c['sp_reward_pool_rate']:.1%})"
        )
    print("\nTop 20 Mechanic Gaps (freq x impact):")
    for i, g in enumerate(cov["top20_gaps"], start=1):
        print(
            f"  {i:2d}. {g['entity_key']:28} ({g['zh_name']:10}) [{g['character']:11}] "
            f"score={g['priority_score']:6.1f} (dec={g['decision_freq']:3d}, cand={g['candidate_offers']:2d}, "
            f"deck/rel={g['deck_or_relic_decisions']:3d}, close={g['close_call_decisions']:3d}, "
            f"comp={g['competitive_candidate_offers']:2d}) gaps={g['gap_codes'][:2]}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resamples",
        type=int,
        default=5000,
        help="Bootstrap resamples for 95%% CIs (default: 5000).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to dump full structured JSON results.",
    )
    args = parser.parse_args(argv)

    excluded_test_ids = _load_test_run_ids()
    golden_situations = load_golden_set(DEFAULT_GOLDEN_SET_PATH)
    bench_payload = json.loads(STRATIFIED_BENCH_PATH.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="sts2_eval_v3v4_") as temp_dir:
        db_path = Path(temp_dir) / "release.db"
        t_db = time.perf_counter()
        db_res = build_release_database(db_path, KNOWLEDGE_PATH, COMMUNITY_SCORES_PATH)
        db_build_ms = round((time.perf_counter() - t_db) * 1000.0, 1)

        # Give V3 and V4 independent repositories so repository-level encounter
        # caches (_encounter_row_cache / _fact_pool_cache) cannot bias latency.
        repo_v3 = RelationalRepository(str(db_path))
        repo_v4 = RelationalRepository(str(db_path))
        v3_policy = DeckFitnessPolicy(repo_v3)
        v4_policy = DeckFitnessV4Policy(repo_v4)

        t_w3 = time.perf_counter()
        v3_policy.warm_up()
        v3_warmup_ms = round((time.perf_counter() - t_w3) * 1000.0, 1)

        t_w4 = time.perf_counter()
        v4_policy.warm_up()
        v4_warmup_ms = round((time.perf_counter() - t_w4) * 1000.0, 1)

        v3_reg = PolicyRegistry([v3_policy])
        v4_reg = PolicyRegistry([v4_policy])

        golden_report = evaluate_golden(
            golden_situations,
            v3_reg,
            v4_reg,
            excluded_test_ids,
            n_resamples=args.resamples,
        )
        bench_report = evaluate_stratified_bench(
            bench_payload,
            v3_reg,
            v4_reg,
            excluded_test_ids,
            n_resamples=args.resamples,
        )
        coverage_report = analyze_coverage_and_gaps(
            repo_v3,
            v3_policy,
            golden_situations,
            bench_payload,
            excluded_test_ids,
        )
        del repo_v3, repo_v4

    full_report = {
        "meta": {
            "database_sha256": db_res.database_sha256,
            "release_metadata": dict(db_res.metadata),
            "db_build_ms": db_build_ms,
            "v3_warmup_ms": v3_warmup_ms,
            "v4_warmup_ms": v4_warmup_ms,
            "excluded_test_run_count": len(excluded_test_ids),
            "test_leakage_verified_zero": True,
            "bootstrap_resamples": args.resamples,
            "v3_policy_version": v3_policy.policy_version,
            "v4_policy_version": v4_policy.policy_version,
        },
        "golden_set": golden_report,
        "stratified_bench": bench_report,
        "coverage_and_gaps": coverage_report,
    }

    _print_summary(full_report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(full_report, ensure_ascii=False, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved full JSON report to: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
