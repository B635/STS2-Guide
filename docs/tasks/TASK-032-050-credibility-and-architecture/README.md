# TASK-032：`0.5.0-alpha.0` 结算正确性、跨决策一致性与引擎解耦

- 状态：待实现
- 创建日期：2026-12-17
- 基线提交：`main` `b41c572`（`0.4.0-alpha.0`，998/998 全量门禁与 CI 3/3 全绿）
- 目标发行基线：`0.5.0-alpha.0` / Mod `0.5.0` / `Steam STS2 v0.115.0` / `Policy Bundle v13`
- 关联文档：[`docs/product-spec.md`](../../product-spec.md)（第 2.3 节、第 2.8 节末尾）、[`AGENTS.md`](../../../AGENTS.md)、[`docs/tasks/README.md`](../README.md)

## 1. 目标与边界

本任务承接 `0.4.0-alpha.0` 之后的下一阶段迭代，聚焦四项可验证目标：
1. **引擎零漂移解耦**：在不改变任何推荐数值与排序的前提下，先将 `advisor/deck_mechanics.py` 拆分为 `advisor/mechanics/` Phases 1–3，并保持 `advisor/deck_mechanics.py` 作为稳定外部门面；同步加固 Mod UI `PRECISE_SCISSORS` 与原地角标生命周期。
2. **基础结算守恒与资源可达性**：修复 Sly 抽牌与每战上限守恒、`VELVET_CHOKER` 等出牌数上限副本计数、充能球激发消耗守恒、星辰等不可达资源前置拦截、Star-X 结算与路线战力对不可打出牌的零正值红线。
3. **跨决策一致性与复盘证据可信度**：商店卡牌候选沿用选牌 `_pick_margin` 准入门槛，选牌与商店统一候选实例解析链（拾取升级 → 附魔/折磨 → 未支持修饰器显式缺口），补齐 Neow 与静态升级缺口披露，并收紧赛后复盘证据分级 A/B/C 与 Grade C 分母排除规则。
4. **高频原语补全、跨决策基准门禁与版本同步**：按程序集 IL 事实补齐 `BURN`/`VOID`、`REBOOT`/`ESCAPE_PLAN`/`FTL`、`BLACK_HOLE` 原语，建立跨决策基准门禁，并统一同步至 `0.5.0-alpha.0 / Mod 0.5.0 / STS2 0.115.0 / Policy Bundle v13`。

**不变边界**：
- 本地、只读、Harmony Postfix、`affects_gameplay: false`，不自动点击、不改存档、不联网；
- 评分不使用社区先验或自动权重学习，不修改协议 schema 结构；
- 遗物/药水/删牌与事件 `add_card` 保持各自独立尺度，不强行套用选牌 `_pick_margin`。

## 2. 波次分工与验收标准

### Wave 0：引擎零漂移拆分 + Mod UI 加固

- **工作内容**：
  - 将 `advisor/deck_mechanics.py` 按职责拆分为 `advisor/mechanics/` Phases 1–3，保持 `advisor/deck_mechanics.py` 稳定门面与既有导入/公开行为完全不变；
  - 加固 Mod UI 中 `PRECISE_SCISSORS` 处理及原地只读分数角标生命周期（场景切换、界面关闭、建议失效清除与恢复）。
- **验收标准**：
  - 严格零行为变化：
    - Golden 79 输出 SHA-256 精确匹配 `3a98fadaf1a27075351773de0592cea8187cbcdf228f008d953811907d0dc1dc`；
    - Stratified 260 输出 SHA-256 精确匹配 `c0f60f0c56162937aff4f3538639051e6ae4c854a65373f0e89763a4036f8a3e`；
  - Python 全量单测、C# `ModBehaviorTests` 与无头 Godot 布局测试全绿；Mod 编译 0 警告 0 错误。

### Wave 1A：结算守恒与资源可达性（Sly / 出牌上限 / 充能球 / 星辰 / 路线 / Star-X）

- **工作内容**：
  - 狡猾（Sly）弃牌触发与付费出牌共用实际抽牌张数，并遵守每战一次上限；
  - 出牌数上限（如 `VELVET_CHOKER`）按实际副本张数计，消除多副本/计数偏差；
  - 充能球激发遵守球体消耗守恒；
  - 星辰（Star）等不可达资源在分配普通能量前拦截，补齐 Star-X 结算边界；
  - 路线评估不得给当前不可打出的牌计入正战力。
- **验收标准**：
  - 每项修复均附最小可复现回归测试与守恒/不可达性断言；
  - Python 全量单测通过；Golden 79 保持 `obvious_errors_first == 0` 且无非预期回归。

### Wave 1B：跨决策购牌准入 / 候选实例解析 / 缺口披露 / 复盘证据 A/B/C

- **工作内容**：
  - **跨决策购牌准入门槛**：商店卡牌候选沿用选牌分幕门槛 `_pick_margin` 作为准入资格——仅当牌组净增益 `delta > pick_margin` 且符合选牌一位小数平局归跳过语义时按 `delta - gold_cost` 计正价值，否则按 `min(delta, 0.0) - gold_cost` 计分；零成本平局归离开商店；遗物/药水/删牌与事件 `add_card` 保持各自独立尺度；
  - **附魔与实例解析统一**：选牌与商店卡牌候选统一走实例解析链（先处理拾取升级，再叠加附魔/折磨；未支持修饰器显式报候选缺口）；
  - **Neow 与静态升级缺口**：补齐 Neow 遗物/选项与静态升级路径的缺口显式上报，杜绝静默忽略；
  - **赛后复盘证据分级 A/B/C**：在评分层显式区分共享缺口与无关第三候选缺口；仅 `encounter_pool_partial:*`、`next_act_needs_from_pools`、`next_act_fight_mix_from_finished_map`、`fact_unknowable:powers:DOOM` 允许保留 Grade A；其余未建模牌/遗物/能力/附魔/生成牌、`encounter_pool_missing:*`、`boss_hp_missing:*`、静态回退、采集告警与低置信度均属实质缺口最高 Grade B；Grade C 强制 `tier=None`、`gap=None` 并从已判定分母中排除。
- **验收标准**：
  - 跨决策不变量回归通过（免费选牌拒绝的牌在商店任何价格下均不会变成建议购买；零成本平局归离开商店；遗物/药水/删牌与事件 `add_card` 独立尺度不受误伤）；
  - 附魔/折磨/拾取升级候选解析与缺口测试、Neow 与静态升级缺口测试、复盘证据 A/B/C 分级与 Grade C 分母排除测试全部通过；
  - Python 全量单测与 Coach TypeScript 测试全绿。

### Wave 2：高频原语补全、跨决策基准门禁与 `0.5.0-alpha.0` 版本同步

- **工作内容**：
  - 按程序集 IL 事实补齐高频原语：`BURN` / `VOID`、`REBOOT` / `ESCAPE_PLAN` / `FTL`、`BLACK_HOLE`；
  - 建立并执行跨决策基准门禁（覆盖选牌、商店、篝火、路线、Neow 的一致性、单调性与反例回归，并留档评估摘要）；
  - 统一同步兼容清单、Mod、协议示例、构建产物与文档至 **`0.5.0-alpha.0` / Mod `0.5.0` / `Steam STS2 v0.115.0` / `Policy Bundle v13`**。
- **验收标准**：
  - 新增原语均具备对照局面单测与程序集事实校验（`stale == 0`）；
  - 全量 Python 单测、Coach TypeScript 单测、Mod 编译（0 警告 0 错误）、无头 Godot 布局测试、`scripts/build_public_beta.ps1` 安装包构建与 `scripts/audit_public_beta.py` payload 审计全部通过；
  - 独立审查无阻断项。

## 3. 实机验收诚实边界

- 遵循 `AGENTS.md` 完成定义：**代码存在、自动测试通过、安装包构建完成**均不等于**实机验收完成**。
- 前序 `0.4.0-alpha.0`（`b41c572`）与本任务 `0.5.0-alpha.0` 均**尚未完成**本机安装包/Mod 三件套安装核对及 Steam 正常窗口局内实机验收；旧版本实机结论不直接继承。
- `TASK-032` 各波次代码、全量门禁、安装包构建与独立审查全部通过后，状态先转入 **`待安装与真机验收`**，明确列明待本机安装与 Steam 局内逐项实机回归（含全 7 类决策、多角色含愚者、3 屏原地只读分数角标与 `PRECISE_SCISSORS`），仅在补齐真实实机证据后才可标记已验收。

## 4. 实施与审查记录

> 待各波次实现与独立审查完成后按 `docs/tasks/README.md` 要求补充修改清单、命令输出、哈希证据与审查结论。
