// The review as one self-contained HTML file (simplified Chinese, like the
// game's names). Written by the program from the engine's records and the
// verified findings; the model never writes HTML.

import { readFileSync } from "node:fs";
import path from "node:path";
import type { FlagResult } from "./agent.js";
import { REPO_ROOT } from "./engine.js";
import { KIND_LABELS, evidenceGradeLabel, factorLabel, notStrictLabel, skippedLabel } from "./labels.js";
import { characterName, describe, entityNames } from "./names.js";
import { mentionedNames } from "./verifier.js";
import type { Prepass } from "./prepass.js";
import type { DecisionDetail, EvidenceGrade } from "./schemas.js";
import type { Summary } from "./summary.js";

export const STYLE = `:root{--bg:#fbfaf7;--fg:#1d1b18;--muted:#6b665e;--card:#fff;--line:#e4e0d8;--accent:#9a4d1f;--tag:#f1e7dc;--ok:#2f6b3a;--ok-soft:#e8f3ea;--warn:#9a5b0c;--warn-soft:#fbf0dd}
@media (prefers-color-scheme:dark){:root{--bg:#171614;--fg:#ece8e1;--muted:#a39d93;--card:#211f1c;--line:#36332e;--accent:#e09a62;--tag:#3a2c20;--ok:#7fc28c;--ok-soft:#1d3323;--warn:#e5a955;--warn-soft:#382a17}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:760px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 12px}
h3{font-size:16px;margin:4px 0 8px}.meta,.where,.note,.caveat,footer{color:var(--muted);font-size:13px}
.summary{font-size:16px;padding:12px 14px;border-left:3px solid var(--accent);background:var(--card)}
.glossary{list-style:none;margin:6px 0 10px;padding:8px 10px;border:1px dashed var(--line);border-radius:6px;font-size:13px;color:var(--muted)}
.glossary b{color:var(--fg);margin-right:6px}.gmeta{margin-right:8px;font-size:12px}
.flag{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:12px 0}
.reasons{padding-left:18px;margin:6px 0}.tag{display:inline-block;background:var(--tag);border-radius:4px;padding:0 6px;margin-right:6px;font-size:12px}
.ev{display:inline-block;border-radius:999px;padding:1px 7px;margin-right:6px;font-size:12px;font-weight:600;vertical-align:middle}
.ev-a{background:var(--ok-soft);color:var(--ok)}.ev-b{background:var(--warn-soft);color:var(--warn);border:1px solid var(--warn)}.ev-c{background:var(--bg);color:var(--muted);border:1px solid var(--line)}
.ev-callout{margin:8px 0;padding:8px 10px;border-radius:6px;font-size:13px;border-left:3px solid var(--warn);background:var(--warn-soft);color:var(--fg)}
.ev-reason{display:block;font-size:12px;color:var(--muted);margin-top:2px}
.rate{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}.rate button{border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:6px;padding:3px 10px;cursor:pointer}
.rate button.on{background:var(--accent);color:#fff;border-color:var(--accent)}.rate input{flex:1;min-width:140px;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:6px;padding:3px 8px}
table{width:100%;border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left}tr.t1 td{font-weight:600}
.table{overflow-x:auto}#copy{margin-top:8px;padding:6px 14px;border-radius:6px;border:1px solid var(--accent);background:var(--accent);color:#fff;cursor:pointer}
#copied{color:var(--ok);margin-left:8px}
`;

export function ratingScript(payload: unknown): string {
  return `
const REVIEW = ${JSON.stringify(payload).replace(/</g, "\\u003c")};
const ratings = {};
document.querySelectorAll(".flag").forEach((card) => {
  const flag = card.dataset.flag, note = card.querySelector("input");
  card.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    card.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    ratings[flag] = { rating: b.dataset.v, note: note.value };
  }));
  note.addEventListener("input", () => { if (ratings[flag]) ratings[flag].note = note.value; });
});
const copy = document.getElementById("copy");
if (copy) copy.addEventListener("click", async () => {
  const text = "STS2-COACH-RATINGS " + JSON.stringify({ ...REVIEW, ratings });
  try { await navigator.clipboard.writeText(text); }
  catch { const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove(); }
  document.getElementById("copied").hidden = false;
});
`;
}

const FALLBACK_BUILD = "v0.115.0";

export function readCurrentBuild(
  compatPath = path.join(REPO_ROOT, "packaging", "compatibility.json"),
  fallback = FALLBACK_BUILD,
): string {
  try {
    const raw = JSON.parse(readFileSync(compatPath, "utf-8")) as { game?: { version?: unknown } };
    const version = typeof raw.game?.version === "string" ? raw.game.version.trim() : "";
    if (!version) return fallback;
    return version.startsWith("v") ? version : `v${version}`;
  } catch {
    return fallback;
  }
}

export const CURRENT_BUILD = readCurrentBuild();

export interface ReportMeta {
  model: string | null;
  cost_usd: number;
  seconds: number;
  generated_at: string;
}

const esc = (s: unknown) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

function optionName(detail: DecisionDetail, id: string | null): string {
  if (id === "bought_unscored") return "已购买（未计分项）";
  return detail.options.find((o) => o.id === id)?.name ?? id ?? "-";
}

export function evidenceBadge(grade?: EvidenceGrade | null, reason?: string | null): string {
  if (!grade) return "";
  const cls = grade === "A" ? "ev-a" : grade === "B" ? "ev-b" : "ev-c";
  const title = reason ? ` title="${esc(reason)}"` : "";
  return `<span class="ev ${cls}" data-evidence="${esc(grade)}"${title}>${esc(evidenceGradeLabel(grade))}</span>`;
}

/** The cards, relics and potions a text names, each with what it does, so the reader need not know them by heart. */
export function glossary(names: string[], text: string): string {
  const all = [...new Set([...names, ...mentionedNames(text, entityNames())])];
  const rows = all
    .map((n) => describe(n))
    .filter((d) => d !== undefined)
    .map((d) => `<li><b>${esc(d.name)}</b><span class="gmeta">${esc(d.meta)}</span>${esc(d.description)}</li>`);
  return rows.length ? `<ul class="glossary">${rows.join("")}</ul>` : "";
}

export function headline(detail: DecisionDetail): string {
  return `引擎认为「${optionName(detail, detail.engine_top)}」比你选的「${optionName(detail, detail.chosen)}」高 ${detail.gap} 分`;
}

export function flagCard(detail: DecisionDetail, result: FlagResult | undefined, index: number, key = detail.id): string {
  const f = result?.finding;
  if (!f) return "";
  const main = f.reasons[0] ? `，主要因为${factorLabel(f.reasons[0].factor)}` : "";
  const reasons = f.reasons.map((r) => `<li><span class="tag">${esc(factorLabel(r.factor))}</span>${esc(r.text)}</li>`).join("");
  const partly = detail.options.filter((o) => !o.fully_scored).map((o) => o.name);
  const caveat = partly.length
    ? `<p class="caveat">引擎没能完整计算：${esc(partly.join("、"))}（部分效果未计入，分数是下限）。</p>`
    : "";
  const evBadge = evidenceBadge(detail.evidence_grade, detail.evidence_reason);
  const evCallout =
    detail.evidence_grade === "B"
      ? `<p class="ev-callout"><b>${detail.kind === "shop" ? "证据 B（估算参考）· 商店价格提示：" : "证据 B（估算参考）："}</b>${esc(
          detail.evidence_reason ?? (detail.kind === "shop" ? "商店价格按基础稀有度估算（不含打折/会员卡等），仅供参考" : "含估算、缺口或低置信度，仅供参考"),
        )}。本条仅提供参考角度，不直接定性为玩家失误。</p>`
      : detail.evidence_grade === "C"
        ? `<p class="caveat"><b>证据 C（不评价）：</b>${esc(detail.evidence_reason ?? "缺少关键状态或未完成评分，不作失误评价")}。</p>`
        : detail.evidence_reason
          ? `<p class="note">证据说明：${esc(detail.evidence_reason)}</p>`
          : "";
  const text = [...f.reasons.map((r) => r.text), f.what_if_text ?? "", f.advice].join(" ");
  // The engine's pick and the player's choice first, then the other options, then anything else the text names.
  const first = [detail.engine_top, detail.chosen].map((id) => optionName(detail, id));
  const cards = glossary([...first, ...detail.options.map((o) => o.name)], text);
  return `<section class="flag" data-flag="${esc(key)}"${detail.evidence_grade ? ` data-evidence="${esc(detail.evidence_grade)}"` : ""}>
  <div class="where">${evBadge}第 ${detail.act} 幕 · 第 ${detail.floor} 层 · ${esc(KIND_LABELS[detail.kind] ?? detail.kind)} · 生命 ${detail.hp}/${detail.max_hp} · 金币 ${detail.gold}</div>
  <h3>${index + 1}. ${esc(headline(detail))}${esc(main)}</h3>
  ${evCallout}
  ${cards}
  <ul class="reasons">${reasons}</ul>
  ${f.what_if_text ? `<p class="whatif"><b>如果当时…</b>${esc(f.what_if_text)}</p>` : ""}
  <p class="advice"><b>下次可以注意：</b>${esc(f.advice)}</p>
  ${caveat}
  <div class="rate" role="group" aria-label="这条建议">
    <button data-v="useful">有用</button><button data-v="not_useful">没用</button><button data-v="engine_wrong">引擎错了</button>
    <input type="text" placeholder="备注（可不填）" maxlength="200">
  </div>
</section>`;
}

export function renderReport(pre: Prepass, explained: FlagResult[], summary: Summary, meta: ReportMeta): string {
  const s = pre.summary;
  const results = new Map(explained.map((r) => [r.flag, r]));
  const shown = pre.flags.filter((d) => d.evidence_grade !== "C" && results.get(d.id)?.status === "verified");
  const dropped = explained.filter((r) => r.status !== "verified").map((r) => r.flag);
  const rate = s.agreement.rate === null ? "-" : `${Math.round(s.agreement.rate * 100)}%`;
  const ec =
    s.evidence_counts ??
    (pre.decisions.decisions.some((d) => d.evidence_grade) || pre.decisions.skipped.some((x) => x.evidence_grade)
      ? {
          A: pre.decisions.decisions.filter((d) => d.evidence_grade === "A").length,
          B: pre.decisions.decisions.filter((d) => d.evidence_grade === "B").length,
          C: pre.decisions.decisions.filter((d) => d.evidence_grade === "C").length + pre.decisions.skipped.length,
        }
      : undefined);
  const scoredCount = ec ? ec.A + ec.B : Object.values(s.decisions_scored).reduce((a, b) => a + b, 0);
  const skippedCount = ec ? ec.C : Object.values(s.decisions_skipped).reduce((a, b) => a + b, 0);
  const versionNote =
    s.build_id && s.build_id !== CURRENT_BUILD
      ? `<p class="note">这局是 ${esc(s.build_id)} 版打的，引擎数据是 ${CURRENT_BUILD} 版，个别卡牌数值可能已经改过。</p>`
      : "";
  const notShown = s.tier1.length - pre.flags.length;
  const evidenceLine = ec
    ? `<p class="meta">证据分级：${evidenceBadge("A", "可准确还原并完整计分")}${ec.A} · ${evidenceBadge("B", "估算价/机制缺口/低置信度，仅供参考")}${ec.B} · ${evidenceBadge("C", "未评分或缺少关键状态，不作失误评价")}${ec.C}</p>`
    : "";
  const rows = pre.decisions.decisions
    .map((d) => {
      const chosenLabel = d.chosen_name ?? (d.chosen === "bought_unscored" ? "已购买（未计分项）" : d.chosen ?? "-");
      const isGradeC = d.evidence_grade === "C";
      const effectiveTier = isGradeC ? null : d.tier;
      const effectiveGap = isGradeC ? null : d.gap;
      const tier =
        effectiveTier === 1
          ? "值得想一想"
          : effectiveTier === 2
            ? `不同（${notStrictLabel(d.not_strict_because)}）`
            : effectiveTier === 0
              ? d.chosen !== d.engine_top
                ? d.kind === "shop"
                  ? "一致（均选择消费，具体购买项不同）"
                  : "一致（具体选项不同）"
                : "一致"
              : "未判断";
      const evCell = d.evidence_grade
        ? `${evidenceBadge(d.evidence_grade, d.evidence_reason)}${d.evidence_reason ? `<span class="ev-reason">${esc(d.evidence_reason)}</span>` : ""}`
        : "-";
      return `<tr class="t${effectiveTier ?? "x"}"${d.evidence_grade ? ` data-evidence="${esc(d.evidence_grade)}"` : ""}><td>${d.floor}</td><td>${esc(KIND_LABELS[d.kind])}</td><td>${esc(chosenLabel)}</td><td>${esc(d.engine_top_name ?? "-")}</td><td>${effectiveGap ?? ""}</td><td>${esc(tier)}</td><td>${evCell}</td></tr>`;
    })
    .join("\n");
  const skipped = pre.decisions.skipped
    .map((x) => {
      const badge = evidenceBadge(x.evidence_grade ?? "C", x.evidence_reason ?? "缺少关键状态或未完成评分，不作失误评价");
      return `<li>${badge}第 ${x.floor} 层${esc(KIND_LABELS[x.kind] ?? x.kind)}：${esc(skippedLabel(x.reason))}</li>`;
    })
    .join("");
  const payload = { run_id: s.run_id, model: meta.model, generated_at: meta.generated_at, flags: shown.map((d) => d.id) };

  return `<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>复盘 · ${esc(characterName(s.character))} · ${esc(s.run_id)}</title>
<style>${STYLE}</style></head><body><main>
<h1>${esc(characterName(s.character))} · 进阶 ${s.ascension ?? 0} · ${s.win ? "胜利" : `败于 ${esc(s.killed_by ?? "?")}`}</h1>
<p class="meta">${esc(s.build_id ?? "")} · 评了 ${scoredCount} 个决定，${skippedCount} 个没法评 · 引擎和你的选择一致 ${s.agreement.agree}/${s.agreement.judged}（${rate}）</p>
${evidenceLine}
<p class="note">这些是一个确定性评分引擎的看法，不是定论：在你过去的对局里，引擎和你的选择大约只有一半一致。只有证据 A（可准确还原且完整计分）的明显分歧会进入“值得想一想”；证据 B（如按基础稀有度估算价格的商店，不含打折/会员卡等，或含未建模机制缺口/低置信度）仅供思路参考，不直接定性为玩家失误；证据 C（未评分或关键状态缺失）不作失误评价。</p>
${versionNote}
<p class="summary">${esc(summary.text)}</p>
<h2>值得想一想（${shown.length}）</h2>
${shown.map((d, i) => flagCard(d, results.get(d.id), i)).join("\n") || "<p>这局没有需要特别注意的决定。</p>"}
${notShown > 0 ? `<p class="note">另外还有 ${notShown} 个类似的决定没有展开，见附录。</p>` : ""}
${dropped.length ? `<p class="note">${dropped.length} 条说明没有通过核对，没有列出（${esc(dropped.join("、"))}）。</p>` : ""}
${shown.length ? `<button id="copy">复制评分</button><span id="copied" hidden>已复制，贴回聊天就好</span>` : ""}
<h2>附录：全部决定</h2>
<p class="note">休息点的升级价值只算得到下限，目前不会被列为“值得想一想”。商店按基础稀有度估算价格（不含打折/会员卡等，属证据 B 仅参考），只比较买或离开且不进入“值得想一想”。</p>
<div class="table"><table><thead><tr><th>层</th><th>类型</th><th>你的选择</th><th>引擎首选</th><th>分差</th><th>结果</th><th>证据等级</th></tr></thead><tbody>
${rows}
</tbody></table></div>
${skipped ? `<p class="note">没法评的决定：</p><ul class="note">${skipped}</ul>` : ""}
<footer><p>STS2 Guide 复盘教练 · ${esc(meta.generated_at)} · ${meta.model ? `模型 ${esc(meta.model)}，费用约 $${meta.cost_usd.toFixed(4)}，` : "未使用模型，"}用时 ${meta.seconds.toFixed(0)} 秒 · 每条说明都已和引擎的工具结果核对</p></footer>
</main>
<script>${ratingScript(payload)}</script></body></html>
`;
}
