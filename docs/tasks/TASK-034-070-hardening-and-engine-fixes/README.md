# TASK-034：`0.7.0-alpha.0` 实机前离线加固、评分引擎结构修复与复盘评测卫生

- 状态：待安装与真机验收
- 创建日期：2026-12-23
- 基线提交：`main` `febb0b1`（`0.6.0-alpha.0` / Mod `0.6.0` / `Policy Bundle v14`，全量门禁 `1,054 / 1,054` PASS，GitHub Actions CI Run #11 `51334716894` `3/3` GREEN；尚未完成本机安装与 Steam 局内实机验收）
- 目标发行基线：`0.7.0-alpha.0` / Mod `0.7.0` / `Steam STS2 v0.115.0` / `Policy Bundle v15`
- 关联文档：[`docs/product-spec.md`](../../product-spec.md)（第 2.3 节、第 2.8 节末尾）、[`AGENTS.md`](../../../AGENTS.md)、[`docs/tasks/README.md`](../README.md)

## 1. 目标与边界

本任务承接 `0.6.0-alpha.0`（`febb0b1`）之后的实机前离线加固里程碑，在进入强制 Steam `v0.115.0` 局内真机验收前集中消除已识别的稳定性、评分结构与复盘/评测隐患，聚焦四个波次：

1. **Wave 1A — Mod 与实时链路 P0 稳定性加固**：
   - 修复 Alt+F4/进程崩溃后的孤儿决策状态，保证自动恢复而不再引发整局死锁；
   - 修复 `ContextDrawer` `IsInsideTree()` / `GetViewport()` 空引用风险与延迟重定位安全边界；
   - 统一 Mod 端与 Python 文件桥/托盘的 Windows 文件共享模式（`FileShare.ReadWrite | FileShare.Delete`）与有界 I/O 重试；
   - 补齐 `RunManager.CleanUp` 观察器与 `RunStateReader.Clear()` 状态清理；
   - 修复 `StateEventWriter` 子-父决策恢复（`deck_edit_targets` 8 键修复）、事件转战斗、商店删牌取消、重掷与窄视口边界，并修复 `.host.lock` 与 spool 序列保序问题。
2. **Wave 1B — 评分引擎结构完整度与通用原语**：
   - 补齐多流派 `scaling` 归因（Focus/充能球、锻造/君王之刃、中毒、末日、Osty、旋律/箭袋）；
   - 修复循环感知的能力牌/消耗牌稀释与 `SELF_POWERS` 生效期、`Sovereign Blade` 重抽率与非互相挤占的 `Retain` 能量分配、`DOUBLE_ENERGY` 与平滑能量方差余量；
   - 对齐 `EventPolicy` 6 倍升级/删牌尺度，修复 `RelicChoiceValuer` 已审来源判定（恢复 73 件已审遗物进入估值），保留 `enchantment_amount=0`，并将计数遗物非阻断披露与商店/Neow 低置信锁解耦；
   - 新增 4 项高频真实决策通用原语（`when: energy_spent`、带过滤条件的 `effect:move_card`、职业卡池均值 `add_card:pool`、`effect:add_keyword`），零实体 ID 硬编码；
   - 从生产冻结 EXE 打包中退役实验性 V4（`combat_calibration.json`）。
3. **Wave 1C — 赛后复盘、AI Coach 与评测卫生**：
   - 直接从 `cards_gained` 恢复商店购牌记录并封堵 `bought_unscored -> Grade B` 泄漏；
   - 将回放告警与 `EXTRA_REST_OPTION_RELICS` 透传至 `_evidence()`，将 Grade C 严格排除出 `decisions_scored`，`_deck_key` 纳入附魔检查，阵亡幕从顶层 `acts` 解析 Boss，`what_if` 去重；
   - 修复 `realtime/post_run_review.py` `--out` 参数，为 MCP `review_run` 增加路径/大小沙箱，为 `coach` 增加 `AGENT_TOOLS` 白名单与 Critic fail-closed `[parse_error]`；
   - 在 `review/benchmark_stats.py` 实现按局聚类 Bootstrap（run-level cluster bootstrap）。
4. **Wave 2 — `0.7.0-alpha.0` 全量发行门禁与强制真机验收红线**：
   - 同步版本与发行身份至 `0.7.0-alpha.0` / Mod `0.7.0` / `Steam STS2 v0.115.0` / `Policy Bundle v15`，完成全量构建门禁、安装包、payload 审计与 GitHub Actions CI `3/3` 全绿，转入 `待安装与真机验收`。

**不变边界**：
- 本地、只读、Harmony Postfix、`affects_gameplay: false`，不自动点击、不改存档、不联网；
- 评分不使用社区先验，不引入在线学习；**在取得新鲜且未泄露的 `v0.115.0` 真机对局数据前，严禁对 `pick_margin_by_act` 等权重做盲目拟合**；
- 新增 4 项评分原语必须完全由程序集结构化事实驱动，**零实体 ID 硬编码**；
- 不破坏协议 v9 生产契约及 v1–v8 历史回放兼容；涉及未知游戏 API 须经本机 `v0.115.0` `sts2.dll` 程序集核实并记录类型、成员与验证方式；
- **强制实机验收门禁**：`0.7.0-alpha.0` 进入 `待安装与真机验收` 后，在完成覆盖全 6 角色（含愚者 `FOOL`）的 Steam `v0.115.0` 局内实机验收前，**不得继续堆叠下一个未经实机验证的发行版本**。

## 2. 波次分工、文件范围与验收标准

### Wave 1A：Mod 与实时链路 P0 稳定性加固

- **工作内容**：
  1. **Alt+F4 / 崩溃孤儿决策自动恢复**：当旧会话或未关闭的决策检查点因异常退出滞留时，自动检测并恢复活跃决策状态，确保不再引发整局死锁；
  2. **`ContextDrawer` 场景树与重定位防崩溃**：为 `ContextDrawer` 补齐 `IsInsideTree()` / `GetViewport()` 空引用保护与延迟重定位安全检查，消除场景切换/销毁时的 NRE；
  3. **Windows 文件共享与有界 I/O 重试**：在 Mod 端文件读写与 Python 实时桥/托盘路径统一使用 `FileShare.ReadWrite | FileShare.Delete` 及有界重试策略，优雅容忍短暂共享锁冲突；
  4. **对局清理观察与读取器重置**：接入经本机 `v0.115.0` 程序集核实的 `RunManager.CleanUp` Harmony Postfix 观察器并确保 `RunStateReader.Clear()` 彻底清理缓存状态；
  5. **`StateEventWriter` 子-父恢复与场景边缘加固**：修复 `StateEventWriter` 子决策关闭后的父决策恢复逻辑（含 `deck_edit_targets` 8 键完整恢复）；加固事件触发战斗、商店删牌取消、奖励/选项重掷与窄视口布局；
  6. **主机锁与 Spool 序列保序**：修复 `.host.lock` 锁生命周期/回收与 spool 事件文件序列排序逻辑，避免乱序或残留锁阻塞重启。
- **主要涉及文件范围**：
  - Mod 端：`mod/STS2Guide.ReadOnlyExporter/`（`ContextDrawer.cs`、`StateEventWriter.cs`、`RunLifecycleObserver.cs`、`RunStateReader.cs`、`AdviceFileReader.cs`、`BackendLiveness.cs`、`EventDecisionObserver.cs`、`MerchantObserver.cs`、`DeckEditObserver.cs`、`CardRewardObserver.cs`、`GenericAdviceController.cs`、`InPlaceScoreBadges.cs`、`InPlaceBadgeBinding.cs`、`InPlaceBadgeLayout.cs`、`ObserverSafety.cs`、`ModEntry.cs`）；
  - Realtime 端：`realtime/file_bridge.py`、`realtime/processor.py`、`realtime/session.py`、`realtime/checkpoint.py`、`realtime/host.py`、`realtime/controller.py`、`realtime/runtime_status.py`；
  - 测试：`tests/` 下对应实时桥、会话/锁、spool 序列、Mod 契约/行为测试及无头 Godot Mono `DrawerLayoutTests`。
- **可验证验收标准**：
  - 每项 P0 缺陷均具备最小复现与回归测试（含孤儿决策恢复、`IsInsideTree()/GetViewport()` 场景树退出安全、Windows 共享读写重试、`RunManager.CleanUp` 与 `RunStateReader.Clear()` 清理、`deck_edit_targets` 8 键父恢复、事件进战斗/商店删牌取消/重掷/窄视口、`.host.lock` 与 spool 序列保序）；
  - `RunManager.CleanUp` 及任何新增/变更游戏 API 均在实施报告写明本机 `v0.115.0` `sts2.dll` 核实的类型、成员与验证方式，全部保持 Harmony Postfix 与 `affects_gameplay: false`；
  - Mod 编译 `0` 警告 `0` 错误，C# `ModBehaviorTests`、无头 Godot Mono `DrawerLayoutTests` 与相关 Python 回归全绿。

### Wave 1B：评分引擎结构完整度与高频通用原语

- **工作内容**：
  1. **多流派 `scaling` 归因修复**：统一并补全 Focus/充能球、锻造/君王之刃（Forge/Blade）、中毒（Poison）、末日（Doom）、Osty、旋律/箭袋（Melody/Quiver）在成长维度 `scaling` 的归因，消除跨角色成长漏算；
  2. **循环稀释与 `SELF_POWERS` 生效期修复**：按循环感知（cycle-aware）正确处理能力牌（Power）与消耗牌（Exhaust）对后续循环的稀释影响，并修复 `SELF_POWERS` 生效期估算；
  3. **`Sovereign Blade` 与 `Retain` 能量分配修复**：修正 `Sovereign Blade` 重抽率计算，并修正 `Retain` 牌的能量分配使其不互相挤占（non-cannibalizing）；
  4. **`DOUBLE_ENERGY` 与能量方差余量平滑**：修复 `DOUBLE_ENERGY` 建模并引入平滑的能量方差余量，避免离散边界跳变；
  5. **`EventPolicy` 尺度对齐与 `RelicChoiceValuer` 已审来源修复**：修复 `EventPolicy` 升级/删牌 6 倍尺度偏差以对齐主引擎尺度；修复 `RelicChoiceValuer` 已审来源判定（provenance check），恢复 73 件已审遗物进入正常估值；
  6. **附魔零值与计数遗物置信度解耦**：修复 `enchantment_amount=0` 被误当缺失丢弃的问题；将计数遗物运行期计数未知的非阻断披露与商店/Neow 低置信锁（low-confidence lock）分离，避免单件计数遗物把整屏决策锁死为低置信；
  7. **4 项高频真实决策通用原语（零实体 ID 硬编码）**：按程序集事实结构新增 `when: energy_spent`、带过滤条件的 `effect:move_card`、职业卡池均值 `add_card:pool`、`effect:add_keyword`；
  8. **退役实验性 V4 打包产物**：从生产冻结 EXE 打包清单（`packaging/sts2-guide.spec` 及相关审计/构建脚本）中移除实验性 V4 产物 `data/combat_calibration.json`；
  9. **明确不做**：不调整或盲目拟合 `pick_margin_by_act` 等评分权重参数。
- **主要涉及文件范围**：
  - 评分与策略：`advisor/deck_mechanics.py`、`advisor/mechanics/`（`estimates.py`、`settlement.py`、`profiles.py`、`helpers.py`、`schema.py`）、`advisor/deck_fitness.py`、`advisor/character_mechanics.py`、`advisor/event_policy.py`、`advisor/relic_choice.py`、`advisor/merchant.py`、`advisor/neow.py`；
  - 打包退役：`packaging/sts2-guide.spec`、`scripts/audit_public_beta.py`（及对应打包/审计测试）；
  - 测试：`tests/` 下引擎、跨决策不变量、单调性、事件、遗物、商店、附魔与打包审计测试。
- **可验证验收标准**：
  - 上述每一项结构修复均有可复现的对照单元测试与数值/尺度/归因断言；
  - `RelicChoiceValuer` 回归证明 73 件已审遗物已恢复估值且 `stale == 0`；
  - `enchantment_amount=0` 在协议解析、选牌与商店链路完整保留；计数遗物非阻断披露仍保留在原因/边界说明中，且不再触发商店/Neow 整屏低置信锁；
  - 4 项新增通用原语均通过程序集事实驱动、零实体 ID 硬编码检查及对照局面单测，引擎覆盖率与 Golden 79 保持 `obvious_errors_first == 0`；
  - `packaging/sts2-guide.spec` 与发布审计确认生产冻结 EXE 不再包含 `combat_calibration.json`；
  - 确认未修改 `pick_margin_by_act` 等参数进行盲目权重拟合；
  - Python 全量测试与跨决策不变量套件全绿。

### Wave 1C：赛后复盘、AI Coach 与评测卫生

- **工作内容**：
  1. **复盘商店购牌恢复与分级封堵**：直接从 `cards_gained` 恢复商店购牌记录，封堵 `bought_unscored -> Grade B` 泄漏；
  2. **证据完整性与 Grade C 严格排除**：将回放告警（replay warnings）与 `EXTRA_REST_OPTION_RELICS` 透传至 `_evidence()`；从 `decisions_scored` 计数分母中严格排除 Grade C；
  3. **牌组键、阵亡幕 Boss 与 `what_if` 修复**：`_deck_key` 纳入附魔（enchantment）维度检查；阵亡幕回退至顶层 `acts` 解析 Boss；对 `what_if` 备选结果去重；
  4. **CLI 与 MCP 安全加固**：修复 `realtime/post_run_review.py` `--out` 输出参数处理；在 `review/mcp_server.py` 为 `review_run` 增加路径白名单/穿越拦截与文件体积上限沙箱；
  5. **Coach 工具白名单与 Critic Fail-Closed**：在 `coach/` 中固化 `AGENT_TOOLS` 允许列表并拒绝未授权工具调用；Critic 解析失败时严格 fail-closed 标记 `[parse_error]`，不得放行未通过校验的输出；
  6. **统计卫生**：将 `review/benchmark_stats.py` 升级为按局聚类 Bootstrap（run-level cluster bootstrap），消除同局多次决策独立重采样造成的置信区间虚窄。
- **主要涉及文件范围**：
  - 复盘与评测：`review/run_review.py`、`review/engine.py`、`review/html_report.py`、`review/mcp_server.py`、`review/tools.py`、`review/benchmark_stats.py`、`realtime/post_run_review.py`；
  - AI Coach：`coach/src/agent.ts`、`coach/src/critic.ts`、`coach/src/verifier.ts`（及编译产物 `coach/dist/` 与对应测试）；
  - 测试：`tests/` 下复盘、MCP 沙箱、`post_run_review`、统计检验测试及 `coach/` TypeScript 测试套件。
- **可验证验收标准**：
  - 商店 `cards_gained` 恢复、`bought_unscored` 不再漏入 Grade B、回放告警与 `EXTRA_REST_OPTION_RELICS` 进入 `_evidence()`、Grade C 排除出 `decisions_scored`、`_deck_key` 含附魔、阵亡幕顶层 `acts` 解析 Boss、`what_if` 去重均有单元测试验证；
  - `realtime/post_run_review.py --out`、MCP `review_run` 越界路径/超大文件拒绝测试通过；
  - `coach` TypeScript 构建与单测全绿，覆盖 `AGENT_TOOLS` 白名单拦截与 Critic `[parse_error]` fail-closed 行为；
  - `review/benchmark_stats.py` 聚类 Bootstrap 通过确定性种子与按局重采样单测。

### Wave 2：`0.7.0-alpha.0` 全量发行门禁、安装包构建与 CI `3/3` 全绿

- **工作内容**：
  - 集成 Wave 1A / 1B / 1C，统一升级发行身份至 **`0.7.0-alpha.0` / Mod `0.7.0` / `Steam STS2 v0.115.0` / `Policy Bundle v15`**（同步 `packaging/compatibility.json`、策略版本号、Mod 清单/内嵌元数据、协议示例、安装脚本元数据、`release_fingerprint`、`docs/project-status.md`、`docs/tasks/current.md` 与本任务单第 4 节）；
  - 执行完整发行构建门禁（`pwsh -NoProfile -File .\scripts\build_public_beta.ps1 -Python D:\miniconda3\envs\sts2\python.exe`）与 `scripts/audit_public_beta.py` payload 审计；
  - 完成独立审查并核验推送后的 GitHub Actions CI `3/3` 全绿，随后将状态置为 **`待安装与真机验收`**。
- **主要涉及文件范围**：
  - `packaging/compatibility.json`、`packaging/installer.iss`、`packaging/version_info.txt`、`packaging/sts2-guide.spec`、`advisor/versions.py`、`realtime/version.py`、`mod/STS2Guide.ReadOnlyExporter/` 版本与内嵌清单、`protocol/*.example.json`、`docs/project-status.md`、`docs/tasks/current.md`、`docs/tasks/TASK-034-070-hardening-and-engine-fixes/README.md`。
- **可验证验收标准**：
  - 全量 Python 单元测试（含无头 Godot Mono `DrawerLayoutTests` 与 C# `ModBehaviorTests`）与 Coach TypeScript 测试全绿，0 失败 / 0 错误 / 0 跳过；
  - Mod `0.7.0` 三件套（DLL / JSON / PCK）编译 `0` 警告 `0` 错误；
  - 冻结 EXE `--startup-check`、Inno Setup 6 安装包（`STS2-Guide-0.7.0-alpha.0-win-x64-setup.exe`）与 `scripts/audit_public_beta.py` payload 审计全部通过（且确认不含 `combat_calibration.json`）；
  - GitHub Actions CI `3/3` 全绿，独立审查无阻断项。

## 3. 实机验收诚实边界与强制实机门禁

- 遵循 `AGENTS.md` 完成定义：**代码存在、自动测试通过、安装包构建完成、CI `3/3` 全绿**均不等于**本机安装核对或 Steam 局内实机验收完成**。
- 前序 `0.4.0-alpha.0`（`b41c572`）、`0.5.0-alpha.0`（`bbdcc1b`）与 `0.6.0-alpha.0`（`febb0b1`）均**尚未完成**本机安装包/Mod 三件套安装核对及 Steam 正常窗口局内实机验收；任何旧版本实机结论均不得继承。
- `TASK-034` 各波次代码、全量门禁、安装包构建、CI `3/3` 与独立审查全部通过后，状态转入 **`待安装与真机验收`**，并触发**强制实机门禁**——在完成以下真机回归之前，**不得继续堆叠下一个未经实机验证的发行版本，也不得盲目拟合 `pick_margin_by_act` 权重**：
  1. 关闭游戏与旧版 Guide 后，安装 `STS2-Guide-0.7.0-alpha.0-win-x64-setup.exe` 与 Mod `0.7.0` 三件套并核对产物及 SHA-256 哈希；
  2. 在 Steam `v0.115.0` 正常窗口内完成覆盖**全部 6 个角色（含愚者 `FOOL`）**与**全部 7 类局内决策**（`card_reward`、`route_choice`、`merchant`、`rest_site`、`neow_choice`、`event_choice`、`deck_edit`）的实机回归，重点核查 3 屏原地只读分数角标、策略侧栏混合 UI、商店附魔商品、限时/计数遗物提示、`PRECISE_SCISSORS` 单牌移除联动，以及 `0.7.0` Alt+F4 孤儿决策恢复、事件进战斗、商店删牌取消、重掷与窄视口表现。

## 4. 实施与审查记录

### 4.1 Wave 1A 实施记录

已合入 `main`（提交 `7ffd7b1`，2026-12-23）：

- **崩溃恢复与孤儿决策自动解锁**：修复 Alt+F4 或进程异常退出留在决策中途导致的整局死锁，重启后自动恢复活跃决策状态。
- **`ContextDrawer` 视口安全与延迟重定位**：补齐 `IsInsideTree()` / `GetViewport()` 空引用保护与延迟重定位安全边界，并通过无头 Godot Mono `DrawerLayoutTests` 回归覆盖。
- **Windows 文件共享锁与主机锁/Spool 保序**：新增 `SharedFileIo.cs`（`FileShare.ReadWrite | FileShare.Delete` 与有界重试），并加固 Python 端 `.host.lock` Win32 锁语义与 spool 事件文件序列排序。
- **对局清理与观察器/读取器重置**：在 `RunLifecycleObserver.cs` 中使用 Harmony Postfix（`affects_gameplay: false`）挂接已核实的 `MegaCrit.Sts2.Core.Runs.RunManager.CleanUp`，统一清理事件/商店/牌组编辑会话、隐藏抽屉/路线面板并调用 `RunStateReader.Clear()`。
- **父子决策与场景边界加固**：修复 `StateEventWriter` 7/8 键父子恢复逻辑（含 `deck_edit_targets`）、事件触发战斗时的会话清理、商店删牌取消后的父状态恢复、奖励重掷失效、以及卡牌升级等级限幅 `0..9`。

### 4.2 Wave 1B 实施记录

已合入 `main`（提交 `4a4fee6`，2026-12-26）：

- **多流派 `scaling` 归因与结算守恒**：补齐多流派成长归因并与 `frontload` 保持守恒；修复两阶段循环稀释与 `SELF_POWERS` 生效期；修复 `Sovereign Blade` 重抽率与非互相挤占的 `Retain` 能量分配；修复 `DOUBLE_ENERGY` 并引入平滑常 CV 能量余量（`cv=0.055`）。
- **跨决策尺度对齐、遗物来源与置信度解耦**：对齐 `EventPolicy` 6× 升级/删牌尺度；修复 `RelicChoiceValuer` 已审来源判定，恢复 `+73` 件已审遗物进入估值；保留 `enchantment_amount=0` 不被误作缺失；将计数遗物非阻断披露与商店/Neow `"low"` 置信锁解耦；补充手持诅咒 Weak/Frail 通用惩罚（`DOUBT`/`SHAME`）。
- **4 项高频通用原语与覆盖率**：新增 `when: energy_spent`、带过滤条件 `move_card`/`tutor`、职业卡池均值 `add_card:pool`、`add_keyword`，`advisor/` 保持**零实体 ID 硬编码**；未对 `pick_margin_by_act` 做盲目权重拟合。引擎覆盖率（`scripts/report_engine_coverage.py`）由 `0.6.0` 的 `772/1271` 提升至 **`804/1271 (63%)`**（`+32` 实体：`IRONCLAD 69%`、`SILENT 68%`、`DEFECT 77%`、`REGENT 70%`、`NECROBINDER 64%`、`FOOL 65%`、`CURSE 78%`、`RELIC 76%`）。

### 4.3 Wave 1C 实施记录

已合入 `main`（提交 `5a34e38`，2026-12-24）：

- **复盘证据完整性与分母卫生**：经 `cards_gained` 恢复商店职业牌记录并封堵 `bought_unscored -> Grade B` 泄漏；将回放告警与 `EXTRA_REST_OPTION_RELICS` 透传至 `_evidence()`；将 Grade C 严格排除出 `decisions_scored`；`_deck_key` 纳入附魔跟踪；阵亡幕回退顶层 Boss 解析；对 `what_if` 结果去重。
- **CLI、MCP 与 AI Coach 安全加固**：修复 `realtime/post_run_review.py --out` 参数处理；为 MCP `review_run` 增加路径/大小沙箱；在 `coach/` 中固化 `AGENT_TOOLS` 允许列表并实现 Critic fail-closed `[parse_error]`。
- **评测统计卫生**：在 `review/benchmark_stats.py` 实现按局聚类 Bootstrap（run-level cluster bootstrap）。
- **Coach 本地校验**：`npm --prefix coach` 下 `typecheck` PASS、`build` PASS、本地非 MCP 单测 **`57 / 57` PASS**（含 MCP 的 `engine.test.ts` 全量 `60 / 60` 由 GitHub Actions CI `coach` 任务核验）。

### 4.4 Wave 2 全量发行门禁、安装包产物与 CI 证据

2026-12-26 已完成 Wave 1A（`7ffd7b1`）、Wave 1B（`4a4fee6`）、Wave 1C（`5a34e38`）与 Wave 2（`7379099` 退役未使用的 `combat_calibration.json` + `0.7.0-alpha.0` 发布同步）集成，本地全量发行门禁、桌面安装包构建与离线评测全部通过：

- **发行身份（[`packaging/compatibility.json`](../../../packaging/compatibility.json)）**：
  - `guide.version`: `0.7.0-alpha.0`，`mod.version`: `0.7.0`（`STS2GuideReadOnlyExporter`），`game.version`: `0.115.0`（`sts2.dll` SHA-256 不变：`395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0`）；
  - `policy.bundle_version`: `extended-decision-policy-v15`（`card_reward:deck_fitness_3_3`、`route:mode_aware_risk_v7`、`merchant_deck_fitness_v11`、`campfire_structured_v10`、`neow_relic_choice_v9`、`event_structured_allowlist_v9`、`deck_edit:structured_targets_v9`）；
  - 发行 SQLite 模板（`build/release/sts2-guide-template.db`）：`database_sha256` 为 `7cedeea0a2dafb8bc5a72b54419bdb16f06e1d0868a1eb8d47b1c1af2b4838bc`，`snapshot_id` 为 `knowledge-2e4bfb527ed48fef-facts-8f5a909193363077-params-04c428da318425c3`；
  - `release_fingerprint`: `e24da2cf3c8fb718c2809dc106b33f9476f6030593e2503e47681ab897707ee1`。
- **全量构建与门禁**（`scripts/build_public_beta.ps1`）：
  - **全量 Python/Mod/Godot 门禁**：**`1,078 / 1,078` PASS**（耗时 `235.226s`，0 失败 / 0 错误 / 0 跳过），含 `ModBehaviorTests`、无头 Godot Mono 4.5.1 `DrawerLayoutTests` 与 `Wave1BEngineHardeningTests`；
  - **Mod `0.7.0` 三件套编译**：**`0` 警告、`0` 错误**
    - `STS2GuideReadOnlyExporter.dll`（`357,376` bytes，SHA-256 `7cf40ba2eeff18f22e2eb5db6b2fdff84a0e334e090cb5f8a3a8e468df9507d1`）；
    - `STS2GuideReadOnlyExporter.json`（`355` bytes，SHA-256 `6aaf89cee4aa347ff40a23fd435aeec4ac4931a731ccfcf0190c7f13f9b4958c`）；
    - `STS2GuideReadOnlyExporter.pck`（`692` bytes，SHA-256 `3e40a2fcc58cbba2cb16d2e76836c4ad85a259741d541986108cab017206b966`）；
  - **冻结 EXE**：`dist\STS2 Guide.exe`（`70,939,462` bytes，SHA-256 `09d730ebf7f07de14238370dab152a738227e66ae91fa95bec2e4fa794e546c2`），`--startup-check` exit `0`（已从 PyInstaller 规格移除未使用的 `combat_calibration.json`）；
  - **Inno Setup 6 安装包**：`dist\installer\STS2-Guide-0.7.0-alpha.0-win-x64-setup.exe`（`72,334,347` bytes，SHA-256 `a458793f7da0ef7eecf5be3fd374989703d1c905cc293bf49499595fbc2f6a17`）；
  - **Payload 审计**：`scripts/audit_public_beta.py` PASS（`dist\release-manifest.json`）。
- **离线决策评测报告**（[`docs/eval/070-hardening-and-cross-decision-report.md`](../../eval/070-hardening-and-cross-decision-report.md)）：
  - Golden（`79` 题 / `8` 局）：V3 `33/79 (41.8%)`、V4 `32/79 (40.5%)`、`obvious_errors_first = 0`、V3 跳过 `36/79 (45.6%)` 对参照 `32/79 (40.5%)`（`+5.5 pp`）；
  - Stratified（`260` 题 / `26` 局）：V3 `121/260 (46.5%)`、V4 `121/260 (46.5%)`、第 2 幕跳过 `80/97 (82.5%)` 对玩家 `51/97 (52.6%)`（引擎跳过/玩家拿牌 `33`，反向 `4`）；
  - 跨决策一致性：免费拒绝却在商店购买 `0/504 (0.00%)`，6 角色 Smith/Event/DeckEdit 与路线可达性门禁 PASS，10 局 dev runs 证据 `A/B/C = 15/218/16`（Grade C 排除出已判定分母），留出 `1791474137.run` Tier-1（`F15-card, F12-card, F09-card, F02-card`）全部 Grade A PASS。
- **待核验与实机边界**：推送后仍待确认 GitHub Actions CI `3/3` 全绿（含 `coach` 全量 `60/60` over MCP）；本机 `STS2-Guide-0.7.0-alpha.0-win-x64-setup.exe` / Mod `0.7.0` 三件套安装核对与覆盖全部 6 角色（含 `FOOL`）及 7 类决策的 Steam `v0.115.0` 局内实机验收**尚未执行**。

### 4.5 独立审查结论

待推送后确认 GitHub Actions CI `3/3` 全绿并完成独立审查；本机安装核对与 Steam `v0.115.0` 局内实机验收仍待执行，强制实机门禁生效。
