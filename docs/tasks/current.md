# 当前实现任务

- 状态：待安装与真机验收
- 当前任务：**`0.4.0-alpha.0` / Mod `0.4.0` / `Steam STS2 v0.115.0` 决策可信度与版本同步**（`sts2.dll` SHA-256 `395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0`，`Policy Bundle v12`：`card_reward:deck_fitness_3`、`route:mode_aware_risk_v4`、`merchant_deck_fitness_v8`、`campfire_structured_v7`、`neow_relic_choice_v6`、`event_structured_allowlist_v6`、`deck_edit:structured_targets_v6`，唯一事实见 [`packaging/compatibility.json`](../../packaging/compatibility.json)）
- 最后更新：2026-12-14（已完成 998/998 全量门禁、安装包构建与 payload 审计；尚未安装本机 `0.4.0` 安装包/Mod 三件套，待本机安装与 Steam 局内实机验收）
- 本轮已完成源码、全量门禁与打包项：
  - **P0 决策可信度**：`DeckRemovalValuer` 跨决策删牌统一估值（42/42 一致）、0-源无效攻击命中门控修复、商店/遗物上下文缺口（`context.gaps`）与置信度传递；
  - **P1 复盘、实证与机制扩展**：赛后复盘与 AI Coach 证据分级 A/B/C、V3/V4 实证基准（[`docs/eval/040-v3-vs-v4-and-gap-priority.md`](../eval/040-v3-vs-v4-and-gap-priority.md)，维持 `deck_fitness_3`）与 11 项高频通用机制补齐（6 角色覆盖率提升）、篝火 `Clone`/`Wuppy` 支持、14 项无答案单调性性质测试；
  - **`v0.115.0` 同步**：119 条跨模型 IL 复核（`stale == 0`）、67 种药水事实对齐 `v0.115.0`、兼容清单 / Mod / 协议示例 / 文档同步至 `0.4.0-alpha.0 / Mod 0.4.0 / STS2 0.115.0`；
  - **全量门禁与桌面安装包构建**（`pwsh -NoProfile -File .\scripts\build_public_beta.ps1 -Python D:\miniconda3\envs\sts2\python.exe`，退出码 `0`，耗时 `5m26s`）：全量门禁 **`998 / 998` PASS**（`Ran 998 tests in 223.406s — OK`，0 失败 / 0 错误 / 0 跳过，含无头 Godot Mono 4.5.1 `DrawerLayoutTests::test_production_drawer_fits_content_and_scrolls_only_when_needed` 与调用本机 `v0.115.0` `sts2.dll` 的 C# `ModBehaviorTests`）；Mod `0.4.0` 三件套编译 **0 个警告、0 个错误**（DLL `329216` bytes / JSON `355` bytes / PCK `692` bytes，逐项 SHA-256 见 [`docs/project-status.md`](../project-status.md)）；冻结 EXE `dist\STS2 Guide.exe`（`70897438` bytes，SHA-256 `31a458827f967723d32c9b0edd18f9dcbd1e324a2a4bf2d8a6568786ea7a448e`，`--startup-check` 冒烟通过且无残留锁）；Inno Setup 6 安装包 `dist\installer\STS2-Guide-0.4.0-alpha.0-win-x64-setup.exe`（`68.93 MB` / `72282346` bytes，SHA-256 `4869BABD7E847145B2071D7AA446CC6E248A9CD79B86DC0F3E2CA7EE2CC246B6`）；`scripts/audit_public_beta.py` payload 审计通过（`dist\release-manifest.json`，`release_fingerprint` `378104b0378c609fd77f7d812216f21dd89718dcfd07bef964b9396da7647e60`）。
- 下一步待办：
  - **本机安装与核对**：关闭游戏与旧版 Guide 后，安装 `dist\installer\STS2-Guide-0.4.0-alpha.0-win-x64-setup.exe` 与 `0.4.0` Mod 三件套并核对安装产物与哈希（当前**尚未安装**本机 `0.4.0` 安装包/Mod 三件套）；
  - **Steam 局内实机验收**：在 Steam 正常窗口内逐项验收全部 7 类局内决策、多角色（含愚者）与 3 屏原地只读分数角标（当前**尚未完成** Steam 局内实机验收，不继承旧版本结论）。
- 已完成并合入 `main`：
  - `0.3.17` / `0.3.18`（`3953001`、`ee01522`、`dc64b75`，承接并完成 [`TASK-029-game-v0113/README.md`](TASK-029-game-v0113/README.md) `feature/v0113` / `v0.113.1` 适配并升级至 `Steam STS2 v0.114.0`；全量 956/956 门禁与候选安装包已完成，已被 `0.4.0` / `v0.115.0` 覆盖）
  - [`TASK-028-review-coach/README.md`](TASK-028-review-coach/README.md)（`6a3f37b`，CI run `45192359824`）
  - [`TASK-030-fact-pipeline/README.md`](TASK-030-fact-pipeline/README.md)（`b199bbd`，CI run `45212225100`）
  - [`TASK-031-coach-eval-loop/README.md`](TASK-031-coach-eval-loop/README.md)（`87900da`，CI run `45221075729`）
- 历史待真机验收：[`TASK-025-deck-fitness/12-five-character-live.md`](TASK-025-deck-fitness/12-five-character-live.md)（票 01–11 已完成）、[`TASK-026-route-shop-and-combat-floor.md`](TASK-026-route-shop-and-combat-floor.md)
- 暂停任务：[`TASK-027-relic-choice-and-shop/README.md`](TASK-027-relic-choice-and-shop/README.md)（Neow／古神遗物选择与商店 v2）
