"""Offline decision audit against an existing release DB. Run from a source checkout."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from advisor.campfire import CampfirePolicy
from advisor.deck_edit import DeckEditPolicy
from advisor.deck_fitness import DeckFitnessV4Policy
from advisor.decision_core import DecisionRequest
from advisor.event_policy import EventPolicy
from advisor.golden_set import card_reward_request, load_golden_set
from advisor.merchant import MERCHANT_CHOICE, MerchantPolicy
from advisor.route import RoutePolicy
from review.benchmark_stats import paired_bootstrap_ci
from review.engine import Engine
from review.run_review import review_file

COACH = ROOT / "coach/eval"
REPORT = ROOT / "docs/eval/070-hardening-and-cross-decision-report.md"
HOLDOUT = "1791474137"


@dataclass(frozen=True)
class Result:
    run: str
    act: int
    character: str
    reference: str
    v3: str | None
    v4: str | None


def run_delta(rows, baseline, candidate):
    """Pair within each run, then resample runs with equal weight."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.run].append(row)
    if len(groups) < 2:
        return None
    return paired_bootstrap_ci(
        [mean(map(baseline, group)) for group in groups.values()],
        [mean(map(candidate, group)) for group in groups.values()],
        seed=42, n_resamples=10000,
    )


def summary(name, rows):
    n = len(rows)
    if not n:
        return f"| {name} | 0 | — | — | — | — | — | — |"
    v3 = lambda r: r.reference == r.v3
    v4 = lambda r: r.reference == r.v4
    ref = lambda r: r.reference == "skip"
    engine = lambda r: r.v3 == "skip"

    def rate(metric):
        hits = sum(map(metric, rows))
        return f"{hits} ({hits / n:.1%})"

    def delta(a, b):
        ci = run_delta(rows, a, b)
        if ci is None:
            return "—"
        return f"{ci.delta * 100:+.1f} [{ci.ci_low * 100:+.1f}, {ci.ci_high * 100:+.1f}]"

    return (f"| {name} | {n} / {len({r.run for r in rows})} | {rate(v3)} | {rate(v4)} | "
            f"{delta(v3, v4)} | {rate(engine)} | {rate(ref)} | {delta(ref, engine)} |")


def diagnose(gap, margin, lookahead, gaps):
    """Compare the player's pick to skip using displayed score differences."""
    if gap is None:
        return "未评分"
    if gap < 1:
        return "近似平局"
    if gap < margin:
        return "门槛翻转"
    if gap + lookahead < 0:
        return "前瞻翻转"
    if gaps:
        return "候选缺口"
    return "其余分差"


def disagreement(item, rec):
    by_id = {c.candidate_id: c for c in rec.candidates}
    skip, pick = by_id["skip"], by_id[item["player_choice"]]

    def factor(row, code):
        return next((f["delta"] for f in row.factors if f["code"] == "deck_fitness:" + code), 0.0)

    gap = None if pick.score is None else round(skip.score - pick.score, 1)
    margin, ahead = factor(skip, "pick_margin"), factor(pick, "lookahead")
    return (diagnose(gap, margin, ahead, pick.data_gaps), item["id"], pick.candidate_id,
            gap, margin, ahead, pick.data_gaps)


def act_two(rows, misses):
    act = [r for r in rows if r.act == 2]
    engine_skips = sum(r.v3 == "skip" for r in act)
    player_skips = sum(r.reference == "skip" for r in act)
    reverse = sum(r.reference == "skip" and r.v3 not in ("skip", None) for r in act)
    counts = Counter(m[0] for m in misses)
    gaps = Counter(gap for m in misses for gap in set(m[-1]))
    flips = sum(gap is not None and gap < margin for _, _, _, gap, margin, _, _ in misses)
    negative = sum(m[5] < 0 for m in misses)
    ahead_flips = sum(m[3] is not None and m[3] + m[5] < 0 for m in misses)
    lines = [
        "", "### 第 2 幕跳过分歧", "",
        f"按题计算，V3 跳过 {engine_skips}/{len(act)}，玩家跳过 {player_skips}/{len(act)}，"
        f"相差 {(engine_skips - player_skips) * 100 / len(act):+.1f} 个百分点。"
        f"引擎跳过、玩家拿牌 {len(misses)} 次，反向 {reverse} 次。"
        f"前者中，去掉门槛后玩家所选牌可超过跳过的有 {flips} 次，"
        f"前瞻拉低该牌相对分数的有 {negative} 次（单独去掉前瞻可翻转 {ahead_flips} 次），"
        f"存在该牌机制缺口的有 {sum(bool(m[-1]) for m in misses)} 次。"
        "三项可重叠。只比较玩家所选牌与跳过，未调整权重或重排其他牌。", "",
        "以下按跳过分减玩家所选牌分归类，先匹配者优先。未评分单列，分差小于 1 为近似平局。"
        "移除跳过门槛后玩家牌严格领先计门槛翻转，否则单独移除相对前瞻后严格领先计前瞻翻转。"
        "剩余按有无候选缺口分组。分数精度为 0.1，前瞻为 0.01。缺口只表示证据不足。", "",
        "、".join(f"{name} {counts[name]}" for name in
                  ("未评分", "近似平局", "门槛翻转", "前瞻翻转", "候选缺口", "其余分差")) + "。", "",
        "按分差降序列出前 8 例，另补各组首例。", "",
        "| 样本 | 玩家所选 | 分差 | 门槛 | 相对前瞻 | 归类 | 首个候选缺口 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    seen = set()
    for i, (group, name, pick, gap, margin, ahead, details) in enumerate(
        sorted(misses, key=lambda m: (m[3] is None, -(m[3] or 0), m[1]))
    ):
        if i < 8 or group not in seen:
            lines.append(f"| {name} | {pick} | {gap if gap is not None else '—'} | {margin} | "
                         f"{ahead:+.2f} | {group} | {details[0] if details else '—'} |")
            seen.add(group)
    if gaps:
        lines += ["", "候选缺口示例（每题每项计一次）为 " +
                  "、".join(f"{k} × {v}" for k, v in sorted(gaps.items(), key=lambda p: (-p[1], p[0]))[:5]) + "。"]
    return lines


def reward_report(title, items, engine, v4, split, *, observed):
    rows, misses = [], []
    errors = 0
    for item in items:
        run = str(item["source"]["run" if observed else "run_id"])
        if not run or run in split["test"]:
            raise ValueError(f"Invalid benchmark run: {run}")
        view = item["scoring_view"]
        request = card_reward_request(view)
        rec = engine.deck_fitness.recommend(request)
        top = rec.recommended_candidate_id
        other = v4.recommend(request).recommended_candidate_id
        if not observed and len(item["best"]) != 1:
            raise ValueError("Golden skip rates require one unambiguous reference per decision")
        ref = item["player_choice"] if observed else item["best"][0]
        row = Result(run, view["state"]["act"], item["character"], ref, top, other)
        rows.append(row)
        errors += top in item.get("obvious_errors", ())
        if observed and row.act == 2 and top == "skip" and ref != "skip":
            misses.append(disagreement(item, rec))

    lines = [
        f"## {title}", "",
        "| 分组 | 题 / 局 | V3 一致 | V4 一致 | 一致率 V4−V3 | V3 跳过 | 参照跳过 | 跳过率 V3−参照 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        summary("全部", rows),
    ]
    for act in (1, 2, 3):
        lines.append(summary(f"第 {act} 幕", [r for r in rows if r.act == act]))
    for character in sorted({r.character for r in rows}):
        lines.append(summary(character, [r for r in rows if r.character == character]))
    if observed:
        lines.append(summary("开发局", [r for r in rows if r.run in split["dev"]]))
        held = [r for r in rows if r.run not in split["dev"]]
        lines.append(summary("采集留出局", held))
        lines.append(summary("留出局第 2 幕", [r for r in held if r.act == 2]))
    lines.extend(["", f"未决 V3 {sum(r.v3 is None for r in rows)}，V4 {sum(r.v4 is None for r in rows)}。"])
    if observed:
        lines.extend(act_two(rows, misses))
    else:
        lines.append(f"V3 obvious_errors_first = {errors}。")
    return lines + [""]


def merchant_check(engine, items, gates):
    """Compare rejected plain cards at zero and positive prices in identical worlds."""
    merchant = MerchantPolicy(engine.repository, fitness_policy=engine.deck_fitness)
    checked = contradictions = unknown = 0
    for item in items:
        view = copy.deepcopy(item["scoring_view"])
        state = view["state"]
        state["gold"] = max(250, state.get("gold") or 0)
        excluded = gates.CARD_REWARD_EXCLUDED_RELICS
        state["relics"] = [r for r in state["relics"] if r.upper() not in excluded]
        if isinstance(state.get("relic_states"), list):
            state["relic_states"] = [
                r for r in state["relic_states"] if str(r.get("relic")).upper() not in excluded
            ]
        for candidate in view["candidates"]:
            for key in ("enchantment", "enchantment_amount", "affliction", "affliction_amount"):
                if key in candidate["payload"]:
                    candidate["payload"][key] = None
        req = card_reward_request(view)
        reward = engine.deck_fitness.recommend(req)
        skip = next(c for c in reward.candidates if c.candidate_id == "skip")
        if skip.rank is None:
            continue
        rejected = {c.candidate_id for c in reward.candidates if c.rank and c.rank > skip.rank}
        if not rejected:
            continue
        for price in (0, 50 + 25 * (item["act"] - 1)):
            offers = [
                gates._merchant_offer(
                    "buy:" + c.candidate_id, "card", entity_id=c.payload["card"],
                    price=price, upgrades=c.payload.get("upgrades") or 0,
                ) for c in req.candidates if c.candidate_id in rejected
            ]
            offers.append(gates._merchant_offer("leave", "leave"))
            shop = merchant.recommend(DecisionRequest.create(
                decision_id=req.decision_id, decision_type=MERCHANT_CHOICE,
                world=req.world, candidates=offers,
            ))
            if shop.recommended_candidate_id is None:
                unknown += 1
            else:
                checked += 1
                contradictions += shop.recommended_candidate_id != "leave"
    if not checked:
        raise ValueError("No paired shop decisions")
    return f"{contradictions}/{checked} ({contradictions / checked:.2%})，未决 {unknown}"


def cross_decision(engine, items, split):
    with patch.object(sys, "path", [str(ROOT / "tests"), *sys.path]):
        import test_cross_decision_invariants as gates

    repo, policy = engine.repository, engine.deck_fitness
    # Reuse the executable fixtures without the suite's temporary DB setup.
    case = gates.CrossDecisionInvariantTests()
    with patch.dict(gates._SHARED, {
        "fitness": policy,
        "campfire": CampfirePolicy(repo, fitness_policy=policy),
        "event": EventPolicy(repo, fitness_policy=policy),
        "deck_edit": DeckEditPolicy(repo, fitness_policy=policy),
        "route": RoutePolicy(repo),
    }):
        case.test_smith_event_upgrade_and_deck_edit_equivalence_all_six_characters()
        case.test_route_unreachable_cards_never_inflate_power_or_flip_safe_route()
    shop = merchant_check(engine, items, gates)
    grades = Counter()
    for run in split["dev"]:
        reviewed = review_file(engine, COACH / "runs/dev" / f"{run}.run")
        grades.update(reviewed.summary()["evidence_counts"])
    review = review_file(engine, COACH / "runs/test" / f"{HOLDOUT}.run")
    tier = review.summary()["tier1"]
    expected = ["F15-card", "F12-card", "F09-card", "F02-card"]
    passed = tier == expected and all(review.decision(k).record["evidence_grade"] == "A" for k in tier)
    return [
        "## 跨决策核对", "",
        f"- 免费拒绝却在商店购买的比例为 {shop}。按分层样本配对，剔除拾取修饰，"
        "只出售低于跳过的牌，每个局面分别测免费和按幕 50/75/100 金，按商店决策计数。",
        f"- 篝火升级、事件升级和牌组编辑在 {len(gates.ALL_SIX_CHARACTERS)} 个角色的有地图与静态回退场景中，"
        "分数及升级因子一致。路线资源门禁通过，检查星辰、箭槽不可达与可达对照。",
        f"- {len(split['dev'])} 局开发复盘含跳过记录，证据 A / B / C 为 "
        f"{grades['A']} / {grades['B']} / {grades['C']}，C 不进入已判定分母。",
        f"- 单独留出 {HOLDOUT}.run，Tier-1 为 {', '.join(tier) or '无'}，"
        f"与固定名单和 A 级要求核对{'通过' if passed else '失败'}。仅作回归，不估计泛化准确率。",
    ]


def evaluate(db):
    if not db.is_file():
        raise FileNotFoundError(db)
    split = json.loads((COACH / "split.json").read_text(encoding="utf-8"))
    if HOLDOUT not in split["test"] or set(split["dev"]) & set(split["test"]):
        raise ValueError("Invalid review split")
    golden = load_golden_set()
    bench = json.loads((ROOT / "data/card_reward_stratified_bench.json").read_text(encoding="utf-8"))["situations"]
    engine = Engine(db)
    v4 = DeckFitnessV4Policy(engine.repository)
    lines = [
        "# 0.7.0 选牌和跨决策离线评测", "",
        f"使用 {engine.deck_fitness.policy_version}（V3），实验对照为 {v4.policy_version}（V4）。"
        "Golden 用确认标签，分层样本用玩家操作，两者单独统计。一致率不代表胜率。两组均无愚者选牌。", "",
        "比例按题统计。差值按局等权，先求各局配对均值差，再整局重采样 10,000 次"
        "（种子 42），列出百分点及 95% 区间。少于两局不报区间。"
        "分层样本排除复盘测试局，按来源将开发局以外的整局留出对照。"
        "这些采集局已用于历史评测，仅作回顾性比较。Golden 使用独立快照 ID。", "",
    ]
    with engine.repository.catalog_session():
        lines += reward_report("Golden 确认标签", golden, engine, v4, split, observed=False)
        lines += reward_report("分层玩家选择", bench, engine, v4, split, observed=True)
        lines += cross_decision(engine, bench, split)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "build/release/sts2-guide-template.db")
    report = evaluate(parser.parse_args().db)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(report)
