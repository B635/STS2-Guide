# 当前实现任务

- 状态：待实现
- 当前任务：[`TASK-033-060-polish-and-eval/README.md`](TASK-033-060-polish-and-eval/README.md) — **`0.6.0-alpha.0` 高频限时/计数遗物机制、Phase 4 引擎解耦、多决策评测、商店附魔与混合 UI 升级**（目标发行基线：`0.6.0-alpha.0` / Mod `0.6.0` / `Steam STS2 v0.115.0` / `Policy Bundle v14`；分为 Wave A1 Codex `gpt-6.3-astra high`、Wave A2 Swarm UI、Wave B 商店附魔协同协议扩展、Wave C 全量门禁打包与 CI `3/3` 全绿）
- 最后更新：2026-12-21（已登记 `TASK-033` 并置为 `待实现`；前序 `0.5.0-alpha.0`（`bbdcc1b`，全量门禁 `1,042 / 1,042` PASS 与 GitHub Actions CI `3/3` 全绿）已完成合入，但**尚未完成本机安装核对与 Steam 局内实机验收**，不以自动测试、打包或 CI 通过替代真机完成）
- 实机验收诚实待办（跨 `0.4.0-alpha.0` / `0.5.0-alpha.0` / `0.6.0-alpha.0` 保留，不继承旧版本结论）：
  - **本机安装与核对**：`0.5.0-alpha.0`（`bbdcc1b`）尚未安装本机安装包/Mod 三件套；后续须在关闭游戏与旧版 Guide 后安装对应候选安装包与 Mod 三件套并核对产物与哈希（当前**尚未完成**本机安装核对）；
  - **Steam 局内实机验收**：在 Steam 正常窗口内逐项验收全部 7 类局内决策、多角色（含愚者）、3 屏原地只读分数角标、策略侧栏混合 UI 升级、商店附魔商品与 `PRECISE_SCISSORS` 单牌移除联动（当前**尚未完成** Steam 局内实机验收）。
- 已完成并合入 `main`：
  - `0.5.0-alpha.0` / Mod `0.5.0` / `Steam STS2 v0.115.0` / `Policy Bundle v13`（[`TASK-032-050-credibility-and-architecture/README.md`](TASK-032-050-credibility-and-architecture/README.md)，`bbdcc1b`，`release_fingerprint` `5b98eaa888e150b1a6bd8cd347678a4020615e98319762fc5ff1d78f08d26635`，全量门禁 `1,042 / 1,042` PASS、GitHub Actions CI `3/3` 全绿、Mod `0.5.0` 三件套 0 警告 0 错误、冻结 EXE、`dist\installer\STS2-Guide-0.5.0-alpha.0-win-x64-setup.exe` 与 payload 审计通过；**待本机安装与 Steam 局内实机验收**）
  - `0.4.0-alpha.0` / Mod `0.4.0` / `Steam STS2 v0.115.0` / `Policy Bundle v12`（`b41c572`，全量门禁 `998 / 998` PASS、GitHub Actions CI `3/3` 全绿、`dist\installer\STS2-Guide-0.4.0-alpha.0-win-x64-setup.exe` 与 payload 审计通过；未完成本机安装与 Steam 局内实机验收，已被 `0.5.0-alpha.0` 取代）
  - `0.3.17` / `0.3.18`（`3953001`、`ee01522`、`dc64b75`，承接并完成 [`TASK-029-game-v0113/README.md`](TASK-029-game-v0113/README.md) `feature/v0113` / `v0.113.1` 适配并升级至 `Steam STS2 v0.114.0`；全量 956/956 门禁与候选安装包已完成，已被 `0.4.0` / `v0.115.0` 覆盖）
  - [`TASK-028-review-coach/README.md`](TASK-028-review-coach/README.md)（`6a3f37b`，CI run `45192359824`）
  - [`TASK-030-fact-pipeline/README.md`](TASK-030-fact-pipeline/README.md)（`b199bbd`，CI run `45212225100`）
  - [`TASK-031-coach-eval-loop/README.md`](TASK-031-coach-eval-loop/README.md)（`87900da`，CI run `45221075729`）
- 历史待真机验收：[`TASK-025-deck-fitness/12-five-character-live.md`](TASK-025-deck-fitness/12-five-character-live.md)（票 01–11 已完成）、[`TASK-026-route-shop-and-combat-floor.md`](TASK-026-route-shop-and-combat-floor.md)
- 暂停任务：[`TASK-027-relic-choice-and-shop/README.md`](TASK-027-relic-choice-and-shop/README.md)（Neow／古神遗物选择与商店 v2）
