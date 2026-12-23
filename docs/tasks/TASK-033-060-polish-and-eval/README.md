# TASK-033：`0.6.0-alpha.0` 高频限时/计数遗物机制、Phase 4 引擎解耦、多决策评测、商店附魔与混合 UI 升级

- 状态：待安装与真机验收
- 创建日期：2026-12-21
- 基线提交：`main` `bbdcc1b`（`0.5.0-alpha.0` / Mod `0.5.0` / `Policy Bundle v13`，全量门禁 `1,042 / 1,042` PASS 与 GitHub Actions CI `3/3` 全绿；尚未完成本机安装与 Steam 局内实机验收）
- 目标发行基线：`0.6.0-alpha.0` / Mod `0.6.0` / `Steam STS2 v0.115.0` / `Policy Bundle v14`
- 关联文档：[`docs/product-spec.md`](../../product-spec.md)（第 2.3 节、第 2.8 节末尾）、[`AGENTS.md`](../../../AGENTS.md)、[`docs/tasks/README.md`](../README.md)

## 1. 目标与边界

本任务承接 `0.5.0-alpha.0`（`bbdcc1b`）之后的持续产品化迭代，聚焦四项可验证目标：

1. **高频限时/跨战计数遗物机制、Phase 4 引擎解耦与多决策评测（Wave A1）**：
   - 按程序集 IL 事实建模限时与跨战计数遗物原语（`uses.combats`、`limit: next_combat_only`、`counter: run`，如 `BONE_TEA`、`EMBER_TEA`、`TEA_OF_DISCOURTESY`、`PEN_NIB`、`NUNCHAKU`、`INK_BOTTLE`、`HAPPY_FLOWER`），按剩余战斗窗口折现或期望周期计算，运行期计数未知时显式披露，绝不伪造精确计数；
   - 以零行为漂移完成 `advisor/deck_mechanics.py` Phase 4 结构解耦，继续保持 `advisor/deck_mechanics.py` 稳定门面；
   - 新增 `scripts/evaluate_decisions.py` 多决策离线评估与第 2 幕跳过率诊断工具，输出留出法/成对 Bootstrap 报告（先诊断再调参，不盲改权重）。
2. **混合模式 UI 体验升级（Wave A2）**：
   - 保持纯只读零侵入与策略侧栏 `<= 30%` 视口红线，升级 `ContextDrawer` 视觉排版，展示后端置信度提示（低置信/接近平局）、相对“跳过/离开”基准分差、低于基准项视觉弱化与展开理由后动态贴合高度；
   - 优化原地只读分数角标的投影与对比度可读性，并通过无头 Godot Mono 布局回归与 C# 行为测试。
3. **商店卡牌商品附魔协同协议扩展（Wave B）**：
   - 在 v9 协议上以向后兼容可选字段增加商店卡牌商品 `enchantment` / `enchantment_amount` / `affliction`，同步 schema、示例、`realtime/protocol.py`、`MerchantObserver.cs`、`advisor/merchant.py` 与跨端测试，并与选牌候选共用统一实例解析链。
4. **版本同步、全量发行门禁打包与 CI 3/3 全绿（Wave C）**：
   - 同步兼容清单、Mod、协议示例、打包产物与状态文档至 `0.6.0-alpha.0` / Mod `0.6.0` / `Steam STS2 v0.115.0` / `Policy Bundle v14`，完成全量门禁、安装包构建、payload 审计与 GitHub Actions CI `3/3` 全绿。

**不变边界**：
- 本地、只读、Harmony Postfix、`affects_gameplay: false`，不自动点击、不改存档、不联网；
- 评分不使用社区先验，不引入在线学习或盲目权重拟合；
- 商店附魔字段为 v9 向后兼容可选增量字段，旧录制回放缺省时安全降级；
- `ContextDrawer` 保持纯只读且视口宽度不超过 `30%`，不修改候选原始校验语义；
- 不以自动测试、安装包构建或 CI 通过替代本机安装与 Steam 局内实机验收。

## 2. 波次分工与验收标准

### Wave A1：限时/计数遗物原语 + `deck_mechanics.py` Phase 4 零漂移解耦 + `scripts/evaluate_decisions.py`

- **指定实现角色**：Codex `gpt-6.3-astra high`
- **工作内容**：
  - **`advisor/deck_mechanics.py` Phase 4 零漂移解耦**：先在 `0.5.0` 基线上锁定 Golden 79 与 Stratified 260 输出哈希，在独立纯拆分步骤中完成 Phase 4 模块化拆出并保持 `advisor/deck_mechanics.py` 门面与对外符号兼容，验证严格逐字节零漂移；
  - **高频限时/跨战计数遗物原语**：在零漂移拆分基线上接入 `uses.combats`、`limit: next_combat_only`、`counter: run` 原语（覆盖 `BONE_TEA`、`EMBER_TEA`、`TEA_OF_DISCOURTESY`、`PEN_NIB`、`NUNCHAKU`、`INK_BOTTLE`、`HAPPY_FLOWER` 等程序集事实条目），按剩余战斗窗口折现或期望周期建模；当运行期当前计数不可得或未知时显式披露估值边界/缺口，绝不伪造精确计数；
  - **多决策质量评测与第 2 幕诊断工具链（`scripts/evaluate_decisions.py`）**：离线聚合多决策基准，输出留出法（holdout）与成对 Bootstrap 置信区间报告，并专项诊断第 2 幕跳过率、高分差/低分差区间与跨决策一致性表现；本波次仅产出可复现诊断报告与工具测试，不盲改评分权重。
- **涉及主要文件**：
  - `advisor/deck_mechanics.py`、`advisor/mechanics/`（Phase 4 拆分与限时/计数遗物原语）；
  - `scripts/evaluate_decisions.py`（多决策离线评估与第 2 幕跳过率诊断）；
  - 对应单元测试与回归测试（`tests/`）。
- **验收标准**：
  - Phase 4 纯拆分提交在 Golden 79 与 Stratified 260 上与 `0.5.0` 基线逐字节零漂移；
  - 新增限时/计数遗物均附程序集事实核对、单调性/窗口折现单测与未知计数显式披露断言，且 Golden 79 保持 `obvious_errors_first == 0`；
  - `scripts/evaluate_decisions.py` 可离线稳定运行并输出留出法/成对 Bootstrap 及第 2 幕跳过率诊断摘要，附单元测试；
  - Python 全量单测通过。

### Wave A2：混合模式 UI 体验升级与 Godot Mono 布局回归

- **指定实现角色**：Swarm UI
- **工作内容**：
  - **`ContextDrawer` 升级**（`ContextDrawer.cs`、`ContextDrawerRow.cs`、`ContextDrawerRowView.cs` 及相关只读展示组件）：
    - 展示来自后端已验证建议的置信度提示（低置信 / 接近平局）；
    - 展示候选相对“跳过 / 离开”基准的分差，并对低于基准项进行视觉弱化；
    - 展开本地评分依据后动态贴合抽屉高度，并优化行距、对齐、截断与排版层次；
    - 严守纯只读零侵入、`<= 30%` 视口宽度红线与无效/失联即时清除语义。
  - **原地只读分数角标视觉优化**（`InPlaceScoreBadges.cs`、`InPlaceBadgeLayout.cs`、`InPlaceBadgeBinding.cs`）：优化角标投影、描边/对比度与清晰度，不干扰原生按钮点击。
  - **布局与行为回归**：补充无头 Godot Mono `DrawerLayoutTests`（覆盖动态高度、置信度提示、相对基准分差、低于基准视觉弱化、窄窗/大字体与 `<= 30%` 视口红线）与 C# `ModBehaviorTests`。
- **验收标准**：
  - Mod 编译 `0` 警告 `0` 错误；
  - 无头 Godot Mono `DrawerLayoutTests` 与 C# `ModBehaviorTests` 全绿；
  - 全部改动保持纯只读、`affects_gameplay: false`，未引入任何点击拦截或协议破坏性变更。

### Wave B：商店商品附魔协同协议扩展

- **工作内容**：
  - **协议与消费者基础**：在 `protocol/state-event.schema.json`、对应协议示例（`protocol/examples/*.json`）与 `realtime/protocol.py` 中，为商店卡牌商品新增向后兼容的可选字段 `enchantment`、`enchantment_amount`、`affliction`；历史录制缺失这些字段时必须安全降级并保持向后兼容；
  - **Mod 生产者**：在 `mod/STS2Guide.ReadOnlyExporter/MerchantObserver.cs` 中使用经本机 `v0.115.0` `sts2.dll` 程序集核实的类型与成员只读导出商店卡牌商品的附魔、附魔数值与折磨字段（不得通过 UI 文本或宽泛反射猜测），实施报告写明核实的类型、成员与验证方式；
  - **商店策略集成**：在 `advisor/merchant.py` 中接入与选牌候选统一的卡牌实例解析链（拾取升级 → 附魔/折磨 → 未支持修饰器显式报候选缺口），保证附魔/折磨对商店卡牌估值与选牌一致；
  - **跨端测试**：补充 schema 校验、旧录制兼容回放、C# `MerchantObserver` 导出行为测试及 `advisor/merchant.py` 附魔/折磨协同与未支持修饰器缺口回归测试。
- **验收标准**：
  - `protocol/state-event.schema.json`、协议示例、`realtime/protocol.py`、`MerchantObserver.cs`、`advisor/merchant.py` 与跨端测试完全一致；
  - 既有 v1–v9 历史录制回放测试全部通过；
  - Mod 编译 `0` 警告 `0` 错误，Python 与 C# 全量测试全绿。

### Wave C：`0.6.0-alpha.0` 全量门禁打包与 CI `3/3` 全绿

- **工作内容**：
  - 统一升级发行身份至 **`0.6.0-alpha.0` / Mod `0.6.0` / `Steam STS2 v0.115.0` / `Policy Bundle v14`**（同步 `packaging/compatibility.json`、Mod 清单/内嵌元数据、协议示例、策略版本号、`release_fingerprint` 与文档）；
  - 执行完整发行构建与审计（`pwsh -NoProfile -File .\scripts\build_public_beta.ps1 -Python D:\miniconda3\envs\sts2\python.exe` 与 `scripts/audit_public_beta.py`）；
  - 完成独立审查并确认推送后的 GitHub Actions CI `3/3` 全绿。
- **验收标准**：
  - 全量 Python 单元测试（含无头 Godot Mono `DrawerLayoutTests` 与 C# `ModBehaviorTests`）全绿，0 失败 / 0 错误 / 0 跳过；
  - Mod `0.6.0` 三件套（DLL / JSON / PCK）编译 `0` 警告 `0` 错误；
  - 冻结 EXE `--startup-check`、Inno Setup 6 安装包（`STS2-Guide-0.6.0-alpha.0-win-x64-setup.exe`）与 `scripts/audit_public_beta.py` payload 审计全部通过；
  - GitHub Actions CI `3/3` 全绿，独立审查无阻断项。

## 3. 实机验收诚实边界

- 遵循 `AGENTS.md` 完成定义：**代码存在、自动测试通过、安装包构建完成、CI `3/3` 全绿**均不等于**本机安装核对或 Steam 局内实机验收完成**。
- 前序 `0.4.0-alpha.0`（`b41c572`）与 `0.5.0-alpha.0`（`bbdcc1b`）均**尚未完成**本机安装包/Mod 三件套安装核对及 Steam 正常窗口局内实机验收；旧版本实机结论不得直接继承。
- `TASK-033` 各波次代码、全量门禁、安装包构建、CI `3/3` 与独立审查全部通过后，状态先转入 **`待安装与真机验收`**，明确保留以下实机待办，仅在补齐真实本机安装与局内回归证据后才可标记已验收：
  1. 关闭游戏与旧版 Guide 后，安装 `STS2-Guide-0.6.0-alpha.0-win-x64-setup.exe` 与 Mod `0.6.0` 三件套并核对文件与哈希；
  2. 在 Steam 正常窗口局内逐项验收全 7 类决策、多角色（含愚者）、3 屏原地只读分数角标（含投影与对比度可读性）、策略侧栏置信度/分差/低于基准弱化/动态贴合高度、商店附魔商品观察、限时/计数遗物提示与 `PRECISE_SCISSORS` 单牌移除联动。

## 4. 实施与审查记录

### 4.1 Wave A1 实施记录（Codex `gpt-6.3-astra high`）

已合入 `main`（提交 `6be7c18`，2026-12-22）：

- **`advisor/deck_mechanics.py` Phase 4 零漂移模块化拆出**：从 `advisor/deck_mechanics.py` 提取 `advisor/mechanics/estimates.py` 与 `advisor/mechanics/settlement.py`，主文件由 `2,389` 行缩减至 `1,079` 行并保持对外门面符号稳定。
- **限时与跨战持久计数遗物原语**：按程序集 IL 事实新增 `uses.combats`、`limit: next_combat_only`、`counter: run` 原语，覆盖 `BONE_TEA`、`EMBER_TEA`、`TEA_OF_DISCOURTESY`、`PEN_NIB`、`NUNCHAKU`、`INK_BOTTLE`、`HAPPY_FLOWER`，无任何实体 ID 硬编码；运行期当前计数未知时显式披露 `relic_runtime_counter_unknown:`，不伪造精确计数。引擎全量覆盖由 `766` 提升至 `772/1271`，遗物覆盖达到 `236/315`（`75%`）。
- **多决策评测与第 2 幕跳过率诊断**：新增 `scripts/evaluate_decisions.py` 与诊断报告 [`docs/eval/060-act2-and-cross-decision-report.md`](../../eval/060-act2-and-cross-decision-report.md)；成对聚类 Bootstrap 拆解第 2 幕跳过分歧为 14 例阈值翻转 / 4 例接近平局 / 4 例候选缺口 / 11 例其他缺口；跨决策检查确认免费拒绝却付费购买为 `0/512`，`1791474137.run` Tier-1 一致性通过。

### 4.2 Wave A2 实施记录（Swarm UI）

已合入 `main`（提交 `ba2ee1b`，2026-12-22）：

- **混合模式 `ContextDrawer` 升级**：接入后端置信度提示（低置信/接近平局）、相对“跳过/离开”带符号基准分差、三层信息层级与低于基准视觉弱化、展开/收起评分依据后动态重算抽屉高度，以及防截断宽度 `316F`（仍严守 `<= 30%` 视口宽度红线与纯只读零侵入边界）。
- **原地只读分数角标视觉优化**：增强角标投影与描边对比度，不干扰原生按钮交互。
- **布局回归验证**：补充并通过无头 Godot Mono 4.5.1 `DrawerLayoutTests` 回归，覆盖上述排版、动态高度与红线约束。

### 4.3 Wave B 实施记录（商店附魔协同协议扩展）

2026-12-22 工作区改动已通过指定 Python 测试，C# 编译、行为测试与真机验证待执行。

- v9 商店卡牌与选牌共用可选、可空的 `enchantment`、`enchantment_amount`、`affliction`、`affliction_amount`，名称与数值不强制配对。非卡牌商品的以上字段和 `upgrades` 仅允许缺省或 null。已同步商店示例、Schema 与 Python 校验，保留 `deck_edit` 的升级字段。回放覆盖 v1–v7 现有夹具、由 v7 补齐偏好的 v8 样例及 v9 示例。
- 用 PEReader 只读检查本机 v0.115.0 `sts2.dll` 元数据（SHA-256 `395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0`），确认以下公开 getter。以 `MegaCrit.Sts2.Core` 为根命名空间，`Entities.Merchant.MerchantCardEntry.CreationResult` 返回 `Entities.Cards.CardCreationResult`，其 `Card` 返回 `Models.CardModel`。复用 `RunStateReader.cs:236–272` 的 `Title`（仅用于显示）、`CurrentUpgradeLevel`、`Enchantment`、`Affliction` 与 `Models.EnchantmentModel.Amount`、`Models.AfflictionModel.Amount`。沿用 `StableIds.FromType` 与非负数值处理。商品快照和徽标复核按同一组值比较，新增纯 C# 身份与序列化测试。
- 已验证 `RealtimeEventProcessor._candidate_payload` 透传四字段。历史商店请求保留零值。拾取升级先于附魔，免费商品与选牌的分差在显示舍入范围内一致（熔火蛋 + SHARP、毒素蛋 + NIMBLE）。VIGOROUS 有每战一次限制，现有引擎未建模。它与未知附魔、折磨均按候选披露非阻断缺口，折磨层数不推算分值。
- 指定 Python 测试 **311/311** 通过（protocol* 15、v9_decision_pipeline 11、merchant_decision 21、cross_decision_invariants 11、deck_fitness 199、review 26、compatibility 28）。补测 merchant_upgrade_protocol 4、deck_target_protocol 7、mod_runtime_commit_contracts 24，合计 **346/346**，无跳过。未执行 C# 构建、ModBehaviorTests、Godot 布局测试、安装或 Steam 局内验收，未改发行身份。

### 4.4 Wave C 全量发行门禁、安装包产物与 CI 证据

2026-12-22 已完成 Wave A2（`ba2ee1b`）、Wave A1（`6be7c18`）、Wave B（`9e0c169`）集成与 `0.6.0-alpha.0` 版本同步，本地全量发行门禁与桌面安装包构建全部通过：

- **发行身份（[`packaging/compatibility.json`](../../../packaging/compatibility.json)）**：
  - `guide.version`: `0.6.0-alpha.0`，`mod.version`: `0.6.0`，`game.version`: `0.115.0`（`sts2.dll` SHA-256 `395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0`）；
  - `policy.bundle_version`: `extended-decision-policy-v14`（`card_reward:deck_fitness_3_2`、`route:mode_aware_risk_v6`、`merchant_deck_fitness_v10`、`campfire_structured_v9`、`neow_relic_choice_v8`、`event_structured_allowlist_v8`、`deck_edit:structured_targets_v8`）；
  - `snapshot_id`: `knowledge-2e4bfb527ed48fef-facts-8f5a909193363077-params-04c428da318425c3`；
  - `release_fingerprint`: `66fb187bdbca6d4d3dd64530e05c10236ea3c0e927492b1de7a885e78a5995a1`。
- **全量构建与门禁**（`pwsh -NoProfile -File .\scripts\build_public_beta.ps1 -Python D:\miniconda3\envs\sts2\python.exe`，退出码 `0`，耗时 `4m36s`）：
  - **全量 Python/C#/Godot 门禁**：**`1,054 / 1,054` PASS**（`Ran 1054 tests in 176.954s — OK`，0 失败 / 0 错误 / 0 跳过），含无头 Godot Mono 4.5.1 `DrawerLayoutTests` 与 C# `ModBehaviorTests`（含 `MerchantEntryIdentityTests`）；
  - **Mod `0.6.0` 三件套编译**：**`0` 警告、`0` 错误**
    - `STS2GuideReadOnlyExporter.dll`（`350720` bytes，SHA-256 `1eeefac310be346730deef46d4a0576cfde298d587d485022b45f95720f1d384`）；
    - `STS2GuideReadOnlyExporter.json`（`355` bytes，SHA-256 `23090f978baa4ed7c24a805c00c9e583ed24f177524419c52076edb85888c5fb`）；
    - `STS2GuideReadOnlyExporter.pck`（`692` bytes，SHA-256 `7dc1b5bc7b680e4481f4775bd725e77483e5e26b0ef010b030efb96009099171`）；
  - **冻结 EXE**：`dist\STS2 Guide.exe`（`70918623` bytes，SHA-256 `5ac496333554f969efeea83ee314b70d8853279bc57fe4585de504d0694ae39`），`--startup-check` 通过；
  - **Inno Setup 6 安装包**：`dist\installer\STS2-Guide-0.6.0-alpha.0-win-x64-setup.exe`（`68.96 MB` / `72311275` bytes，SHA-256 `e7c46d80fb0ab917b33ba3967ced65e8600c80de7c62107ac08b213478feeca4`）；
  - **Payload 审计**：`scripts/audit_public_beta.py` 通过（`dist\release-manifest.json`）。
- **待核验与实机边界**：推送后仍待确认 GitHub Actions CI `3/3` 全绿；本机 `STS2-Guide-0.6.0-alpha.0-win-x64-setup.exe` / Mod `0.6.0` 三件套安装核对与 Steam 局内实机验收**尚未执行**。

### 4.5 独立审查结论

待推送后确认 GitHub Actions CI `3/3` 全绿并完成独立审查；本机安装核对与 Steam 局内实机验收仍待执行。
