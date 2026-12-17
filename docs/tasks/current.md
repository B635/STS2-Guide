# 当前实现任务

- 状态：待实现
- 当前任务：[`TASK-032-050-credibility-and-architecture/README.md`](TASK-032-050-credibility-and-architecture/README.md) — **`0.5.0-alpha.0` 结算正确性、跨决策一致性与引擎解耦**（目标基线：`0.5.0-alpha.0` / Mod `0.5.0` / `Steam STS2 v0.115.0` / `Policy Bundle v13`；分波次推进 Wave 0 零漂移拆分与 Mod UI 加固 → Wave 1A 结算守恒与资源可达性 → Wave 1B 跨决策购牌准入/实例解析/缺口与复盘证据 A/B/C → Wave 2 高频原语、跨决策基准门禁与版本同步）
- 最后更新：2026-12-17（已由产品与架构复核确认 `0.5.0` 行为边界并登记 `TASK-032`；前序 `0.4.0-alpha.0` 已合入 `main` `b41c572`，998/998 全量门禁与 CI 3/3 全绿，但**尚未安装本机 `0.4.0` 安装包/Mod 三件套，Steam 局内实机验收仍待办**）
- 实机验收诚实待办（跨 `0.4.0-alpha.0` / `0.5.0-alpha.0` 保留，不继承旧版本结论）：
  - **本机安装与核对**：关闭游戏与旧版 Guide 后，安装对应安装包与 Mod 三件套并核对产物与哈希（当前**尚未完成**本机安装核对）；
  - **Steam 局内实机验收**：在 Steam 正常窗口内逐项验收全部 7 类局内决策、多角色（含愚者）与 3 屏原地只读分数角标（当前**尚未完成** Steam 局内实机验收）。
- 已完成并合入 `main`：
  - `0.4.0-alpha.0` / Mod `0.4.0` / `Steam STS2 v0.115.0` / `Policy Bundle v12`（`b41c572`，全量门禁 `998 / 998` PASS、GitHub Actions CI `3/3` 全绿、`dist\installer\STS2-Guide-0.4.0-alpha.0-win-x64-setup.exe` 与 payload 审计通过；**本机安装与 Steam 局内实机验收仍待办**）
  - `0.3.17` / `0.3.18`（`3953001`、`ee01522`、`dc64b75`，承接并完成 [`TASK-029-game-v0113/README.md`](TASK-029-game-v0113/README.md) `feature/v0113` / `v0.113.1` 适配并升级至 `Steam STS2 v0.114.0`；全量 956/956 门禁与候选安装包已完成，已被 `0.4.0` / `v0.115.0` 覆盖）
  - [`TASK-028-review-coach/README.md`](TASK-028-review-coach/README.md)（`6a3f37b`，CI run `45192359824`）
  - [`TASK-030-fact-pipeline/README.md`](TASK-030-fact-pipeline/README.md)（`b199bbd`，CI run `45212225100`）
  - [`TASK-031-coach-eval-loop/README.md`](TASK-031-coach-eval-loop/README.md)（`87900da`，CI run `45221075729`）
- 历史待真机验收：[`TASK-025-deck-fitness/12-five-character-live.md`](TASK-025-deck-fitness/12-five-character-live.md)（票 01–11 已完成）、[`TASK-026-route-shop-and-combat-floor.md`](TASK-026-route-shop-and-combat-floor.md)
- 暂停任务：[`TASK-027-relic-choice-and-shop/README.md`](TASK-027-relic-choice-and-shop/README.md)（Neow／古神遗物选择与商店 v2）
