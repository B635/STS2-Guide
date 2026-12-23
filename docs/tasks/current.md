# 当前实现任务

- 状态：待安装与真机验收
- 当前任务：[`TASK-033-060-polish-and-eval/README.md`](TASK-033-060-polish-and-eval/README.md) — **`0.6.0-alpha.0` 高频限时/计数遗物机制、Phase 4 引擎解耦、多决策评测、商店附魔与混合 UI 升级**（目标发行基线：`0.6.0-alpha.0` / Mod `0.6.0` / `Steam STS2 v0.115.0` / `Policy Bundle v14`，`release_fingerprint` `66fb187bdbca6d4d3dd64530e05c10236ea3c0e927492b1de7a885e78a5995a1`；Wave A2 `ba2ee1b`、Wave A1 `6be7c18`、Wave B `9e0c169` 与 Wave C 本地全量门禁 `1,054 / 1,054` PASS、Mod `0.6.0` 三件套 0 警告 0 错误、冻结 EXE、`STS2-Guide-0.6.0-alpha.0-win-x64-setup.exe` 及 payload 审计已通过；待推送核验 GitHub Actions CI `3/3` 全绿与独立审查，并待本机安装与 Steam 局内实机验收）
- 最后更新：2026-12-22（`TASK-033` Wave A1/A2/B 已合入 `main` 且 Wave C 完成 `0.6.0-alpha.0` 版本同步与本地全量门禁 `1,054 / 1,054` PASS、安装包构建与 payload 审计；推送后仍待确认 GitHub Actions CI `3/3` 全绿与独立审查，且**尚未完成本机安装核对与 Steam 局内实机验收**，不以自动测试、打包或 CI 通过替代真机完成）
- 实机验收诚实待办（跨 `0.4.0-alpha.0` / `0.5.0-alpha.0` / `0.6.0-alpha.0` 保留，不继承旧版本结论）：
  - **本机安装与核对**：前序 `0.4.0-alpha.0` / `0.5.0-alpha.0` 与当前 `0.6.0-alpha.0` 均尚未安装本机安装包/Mod 三件套；须在关闭游戏与旧版 Guide 后安装 `STS2-Guide-0.6.0-alpha.0-win-x64-setup.exe` 与 Mod `0.6.0` 三件套并核对产物与哈希（当前**尚未完成**本机安装核对）；
  - **Steam 局内实机验收**：在 Steam 正常窗口内逐项验收全部 7 类局内决策、多角色（含愚者）、3 屏原地只读分数角标（含投影与描边对比度优化）、策略侧栏混合 UI 升级（置信度提示、相对基准分差、低于基准视觉弱化、动态贴合高度）、商店附魔商品、限时/计数遗物提示与 `PRECISE_SCISSORS` 单牌移除联动（当前**尚未完成** Steam 局内实机验收）。
- 已完成并合入 `main`：
  - `0.5.0-alpha.0` / Mod `0.5.0` / `Steam STS2 v0.115.0` / `Policy Bundle v13`（[`TASK-032-050-credibility-and-architecture/README.md`](TASK-032-050-credibility-and-architecture/README.md)，`bbdcc1b`，`release_fingerprint` `5b98eaa888e150b1a6bd8cd347678a4020615e98319762fc5ff1d78f08d26635`，全量门禁 `1,042 / 1,042` PASS、GitHub Actions CI `3/3` 全绿、Mod `0.5.0` 三件套 0 警告 0 错误、冻结 EXE、`dist\installer\STS2-Guide-0.5.0-alpha.0-win-x64-setup.exe` 与 payload 审计通过；未完成本机安装与 Steam 局内实机验收，已被 `0.6.0-alpha.0` 取代）
  - `0.4.0-alpha.0` / Mod `0.4.0` / `Steam STS2 v0.115.0` / `Policy Bundle v12`（`b41c572`，全量门禁 `998 / 998` PASS、GitHub Actions CI `3/3` 全绿、`dist\installer\STS2-Guide-0.4.0-alpha.0-win-x64-setup.exe` 与 payload 审计通过；未完成本机安装与 Steam 局内实机验收，已被 `0.5.0-alpha.0` 取代）
  - `0.3.17` / `0.3.18`（`3953001`、`ee01522`、`dc64b75`，承接并完成 [`TASK-029-game-v0113/README.md`](TASK-029-game-v0113/README.md) `feature/v0113` / `v0.113.1` 适配并升级至 `Steam STS2 v0.114.0`；全量 956/956 门禁与候选安装包已完成，已被 `0.4.0` / `v0.115.0` 覆盖）
  - [`TASK-028-review-coach/README.md`](TASK-028-review-coach/README.md)（`6a3f37b`，CI run `45192359824`）
  - [`TASK-030-fact-pipeline/README.md`](TASK-030-fact-pipeline/README.md)（`b199bbd`，CI run `45212225100`）
  - [`TASK-031-coach-eval-loop/README.md`](TASK-031-coach-eval-loop/README.md)（`87900da`，CI run `45221075729`）
- 历史待真机验收：[`TASK-025-deck-fitness/12-five-character-live.md`](TASK-025-deck-fitness/12-five-character-live.md)（票 01–11 已完成）、[`TASK-026-route-shop-and-combat-floor.md`](TASK-026-route-shop-and-combat-floor.md)
- 暂停任务：[`TASK-027-relic-choice-and-shop/README.md`](TASK-027-relic-choice-and-shop/README.md)（Neow／古神遗物选择与商店 v2）
