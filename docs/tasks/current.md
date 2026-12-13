# 当前实现任务

- 状态：进行中
- 当前任务：**`0.4.0` 决策可信度版本**（基于 `main` `dc64b75` / 候选 `Guide 0.3.18-alpha.0` / `Mod 0.3.18` / `Steam STS2 v0.114.0`）
- 最后更新：2026-12-12（`0.3.17` / `0.3.18` 已合入 `main` `dc64b75`，完成全量 956/956 门禁、安装包构建与本机 Mod 安装核对；现推进 `0.4.0` 决策可信度迭代）
- 执行范围：
  - **Wave 1（P0，进行中）**：统一删牌估值与误删修复、修复无效攻击触发（0 箭等无源触发误命中）、打通商店缺口（`context.gaps`）与置信度传递、文档收口（消除多会话文档版本分裂）。
  - **Wave 2（P1，待推进）**：V3/V4 对照评估、赛后复盘 A/B/C 证据分级、高频机制补齐。
  - **`0.3.18` 实机验收待办**：本机 Steam 已安装 `0.3.18` Mod 三件套且哈希与发行产物一致，但全部 7 类局内决策、多角色（含愚者）与 3 屏原地只读分数角标的 Steam 局内实机验收尚未完成。
- 已完成并合入 `main`：
  - `0.3.17` / `0.3.18`（`3953001`、`ee01522`、`dc64b75`，承接并完成 [`TASK-029-game-v0113/README.md`](TASK-029-game-v0113/README.md) `feature/v0113` / `v0.113.1` 适配并升级至 `Steam STS2 v0.114.0`；全量 956/956 门禁与候选安装包已完成，实机验收待办）
  - [`TASK-028-review-coach/README.md`](TASK-028-review-coach/README.md)（`6a3f37b`，CI run `45192359824`）
  - [`TASK-030-fact-pipeline/README.md`](TASK-030-fact-pipeline/README.md)（`b199bbd`，CI run `45212225100`）
  - [`TASK-031-coach-eval-loop/README.md`](TASK-031-coach-eval-loop/README.md)（`87900da`，CI run `45221075729`）
- 历史待真机验收：[`TASK-025-deck-fitness/12-five-character-live.md`](TASK-025-deck-fitness/12-five-character-live.md)（票 01–11 已完成）、[`TASK-026-route-shop-and-combat-floor.md`](TASK-026-route-shop-and-combat-floor.md)
- 暂停任务：[`TASK-027-relic-choice-and-shop/README.md`](TASK-027-relic-choice-and-shop/README.md)（Neow／古神遗物选择与商店 v2）
