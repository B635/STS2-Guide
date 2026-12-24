import { describe, expect, it } from "vitest";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { REPO_ROOT } from "../src/engine.js";
import { describe as describeEntity, restoreIcons } from "../src/names.js";
import { CURRENT_BUILD, flagCard, readCurrentBuild, renderReport } from "../src/report.js";
import type { Prepass } from "../src/prepass.js";
import { FLAG, SUMMARY } from "./fixtures.js";

describe("report build version and shop rendering", () => {
  it("reads CURRENT_BUILD from packaging/compatibility.json and falls back safely", () => {
    const compat = JSON.parse(readFileSync(path.join(REPO_ROOT, "packaging", "compatibility.json"), "utf-8")) as {
      game?: { version?: string };
    };
    const rawVersion = String(compat.game?.version ?? "").trim();
    const expected = rawVersion.startsWith("v") ? rawVersion : `v${rawVersion}`;
    expect(CURRENT_BUILD).toBe(expected);
    expect(readCurrentBuild("/nonexistent/compatibility.json")).toBe("v0.115.0");
    const tmp = mkdtempSync(path.join(os.tmpdir(), "sts2-compat-"));
    try {
      const custom = path.join(tmp, "compatibility.json");
      writeFileSync(custom, JSON.stringify({ game: { version: "0.114.0" } }), "utf-8");
      expect(readCurrentBuild(custom)).toBe("v0.114.0");
      writeFileSync(custom, JSON.stringify({ game: { version: "v0.115.2" } }), "utf-8");
      expect(readCurrentBuild(custom)).toBe("v0.115.2");
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("renders shop tier===0 with distinct purchase faithfully without claiming identical item", () => {
    const pre: Prepass = {
      summary: SUMMARY,
      decisions: {
        decisions: [
          {
            id: "F15-shop",
            kind: "shop",
            floor: 15,
            act: 1,
            chosen: "removal",
            chosen_name: "删牌",
            engine_top: "card:2:OFFERING",
            engine_top_name: "祭品",
            confidence: "medium",
            tier: 0,
            gap: 4.2,
            not_strict_because: [],
          },
          {
            id: "F22-shop",
            kind: "shop",
            floor: 22,
            act: 2,
            chosen: "bought_unscored",
            chosen_name: null,
            engine_top: "card:1:SOW",
            engine_top_name: "播种",
            confidence: "medium",
            tier: 0,
            gap: null,
            not_strict_because: [],
          },
        ],
        skipped: [],
      },
      flags: [],
    };
    const html = renderReport(pre, [], { text: "总结", source: "program", cost_usd: 0 }, { model: null, cost_usd: 0, seconds: 1, generated_at: "2026-11-26" });
    expect(html).toContain("<td>15</td><td>商店</td><td>删牌</td><td>祭品</td><td>4.2</td><td>一致（均选择消费，具体购买项不同）</td>");
    expect(html).toContain("<td>22</td><td>商店</td><td>已购买（未计分项）</td><td>播种</td><td></td><td>一致（均选择消费，具体购买项不同）</td>");
    expect(html).toContain(`引擎数据是 ${CURRENT_BUILD} 版`);
  });

  it("renders evidence A/B/C badges, evidence_counts, and B-grade shop estimation callout", () => {
    const pre: Prepass = {
      summary: { ...SUMMARY, evidence_counts: { A: 1, B: 1, C: 1 } },
      decisions: {
        decisions: [
          {
            id: "F06-card",
            kind: "card_reward",
            floor: 6,
            act: 1,
            chosen: "0:POMMEL_STRIKE",
            chosen_name: "剑柄打击",
            engine_top: "1:BLOOD_WALL",
            engine_top_name: "血墙",
            confidence: "medium",
            tier: 1,
            gap: 2.4,
            not_strict_because: [],
            evidence_grade: "A",
            evidence_reason: "可准确还原选牌与当前牌组现场",
          },
          {
            id: "F15-shop",
            kind: "shop",
            floor: 15,
            act: 1,
            chosen: "leave",
            chosen_name: "离开商店",
            engine_top: "card:2:OFFERING",
            engine_top_name: "祭品",
            confidence: "medium",
            tier: 2,
            gap: 5.1,
            not_strict_because: ["shop_price_estimated"],
            evidence_grade: "B",
            evidence_reason: "商店价格按基础稀有度估算（不含打折/会员卡等），仅供参考",
          },
        ],
        skipped: [
          {
            id: "F35-card",
            kind: "card_reward",
            floor: 35,
            reason: "unknown_boss:DOORMAKER_BOSS",
            evidence_grade: "C",
            evidence_reason: "缺少关键状态或未完成评分，不作失误评价",
          },
        ],
      },
      flags: [{ ...FLAG, evidence_grade: "A", evidence_reason: "可准确还原选牌与当前牌组现场" }],
    };
    const html = renderReport(
      pre,
      [
        {
          flag: "F06-card",
          status: "verified",
          finding: {
            decision_id: "F06-card",
            reasons: [{ factor: "deck_fitness:defense", evidence: "T1", text: "防御每回合 6.9 → 8.9。" }],
            advice: "防御偏低时优先补格挡。",
          },
          errors: [],
          evidence: [],
          toolCalls: 0,
          repairs: 0,
          usage: { prompt_tokens: 0, completion_tokens: 0, cost_usd: 0, llm_calls: 0 },
        },
      ],
      { text: "总结", source: "program", cost_usd: 0 },
      { model: null, cost_usd: 0, seconds: 1, generated_at: "2026-11-26" },
    );
    expect(html).toContain("证据分级：");
    expect(html).toContain("证据 A");
    expect(html).toContain("证据 B（估算参考）");
    expect(html).toContain("证据 C（不评价）");
    expect(html).toContain("商店价格按基础稀有度估算（不含打折/会员卡等），仅供参考");
    expect(html).toContain("<th>证据等级</th>");

    const shopCard = flagCard(
      {
        ...FLAG,
        id: "F15-shop",
        kind: "shop",
        tier: 2,
        evidence_grade: "B",
        evidence_reason: "商店价格按基础稀有度估算（不含打折/会员卡等），仅供参考",
      },
      {
        flag: "F15-shop",
        status: "verified",
        finding: {
          decision_id: "F15-shop",
          reasons: [{ factor: "deck_fitness:defense", evidence: "T1", text: "防线偏薄。" }],
          advice: "仅从基础价估算角度参考。",
        },
        errors: [],
        evidence: [],
        toolCalls: 0,
        repairs: 0,
        usage: { prompt_tokens: 0, completion_tokens: 0, cost_usd: 0, llm_calls: 0 },
      },
      0,
    );
    expect(shopCard).toContain('data-evidence="B"');
    expect(shopCard).toContain("证据 B（估算参考）· 商店价格提示");
    expect(shopCard).toContain("不直接定性为玩家失误");
  });

  it("renders Grade-C scored decisions as unjudged with empty gap and excludes them from findings", () => {
    const pre: Prepass = {
      summary: { ...SUMMARY, evidence_counts: { A: 0, B: 0, C: 1 } },
      decisions: {
        decisions: [
          {
            id: "F21-shop",
            kind: "shop",
            floor: 21,
            act: 2,
            chosen: "relic:0:TINGSHA",
            chosen_name: "碰铃",
            engine_top: "leave",
            engine_top_name: "离开商店",
            confidence: "medium",
            tier: null,
            gap: null,
            not_strict_because: ["choice_not_scored"],
            evidence_grade: "C",
            evidence_reason: "缺少关键状态或未完成评分，不作失误评价",
          },
        ],
        skipped: [],
      },
      flags: [
        {
          ...FLAG,
          id: "F21-shop",
          kind: "shop",
          tier: null,
          gap: null,
          evidence_grade: "C",
          evidence_reason: "缺少关键状态或未完成评分，不作失误评价",
        },
      ],
    };
    const html = renderReport(
      pre,
      [
        {
          flag: "F21-shop",
          status: "verified",
          finding: {
            decision_id: "F21-shop",
            reasons: [{ factor: "merchant:deck", evidence: "T1", text: "不应显示" }],
            advice: "不应显示",
          },
          errors: [],
          evidence: [],
          toolCalls: 0,
          repairs: 0,
          usage: { prompt_tokens: 0, completion_tokens: 0, cost_usd: 0, llm_calls: 0 },
        },
      ],
      { text: "总结", source: "program", cost_usd: 0 },
      { model: null, cost_usd: 0, seconds: 1, generated_at: "2026-12-18" },
    );
    expect(html).toContain("<td>21</td><td>商店</td><td>碰铃</td><td>离开商店</td><td></td><td>未判断</td>");
    expect(html).toContain("评了 0 个决定，1 个没法评");
    expect(html).not.toContain("不应显示");
  });
});

describe("names icon restoration", () => {
  it("restores both Stars and Energy simultaneously and covers upgrade_description", () => {
    // Dual Stars + Energy in separate clauses (BIG_BANG)
    expect(restoreIcons("抽1张牌。\n获得。\n获得。\n铸造5。", { Stars: 1, Energy: 1 })).toBe(
      "抽1张牌。 获得 1 颗星。 获得 1 点能量。 铸造5。",
    );
    // Dual Stars + Energy joined by 与 (CONVERGENCE) + upgrade delta on stars
    expect(restoreIcons("在本回合保留你的手牌。\n在下个回合，\n获得与。", { Stars: 1, Energy: 1 }, { stars: "+1" }, false)).toBe(
      "在本回合保留你的手牌。 在下个回合， 获得 1 点能量与 1 颗星。",
    );
    expect(restoreIcons("在本回合保留你的手牌。\n在下个回合，\n获得与。", { Stars: 1, Energy: 1 }, { stars: "+1" }, true)).toBe(
      "在本回合保留你的手牌。 在下个回合， 获得 1 点能量与 2 颗星。",
    );
    // Energy followed by 并 (THE_STAR)
    expect(restoreIcons("在下个回合获得并抽3张牌。", { Energy: 3 }, { energy: "+1" }, false)).toBe(
      "在下个回合获得 3 点能量并抽3张牌。",
    );
    expect(restoreIcons("在下个回合获得并抽4张牌。", { Energy: 3 }, { energy: "+1" }, true)).toBe(
      "在下个回合获得 4 点能量并抽4张牌。",
    );

    // Real catalog lookup via describe()
    const bigBang = describeEntity("大爆炸");
    expect(bigBang?.description).toContain("1 颗星");
    expect(bigBang?.description).toContain("1 点能量");

    const convergence = describeEntity("汇流");
    expect(convergence?.description).toContain("1 点能量与 1 颗星");
    expect(convergence?.upgrade_description).toContain("1 点能量与 2 颗星");

    const bloodletting = describeEntity("放血");
    expect(bloodletting?.description).toContain("2 点能量");
    expect(bloodletting?.upgrade_description).toContain("3 点能量");
  });
});
