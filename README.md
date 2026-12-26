# STS2 Guide：本地实时决策 Agent

> **English summary.** A read-only decision copilot for *Slay the Spire 2*: a C# mod reports the current
> decision, a deterministic Python engine scores the options in real time (no LLM, 300 ms budget), and a
> TypeScript **post-run review coach** explains finished runs with an LLM agent over the same engine
> (MCP tools, per-claim verification against tool results, a lead / investigator / critic follow-up chat,
> dev/test-split evaluation). See [`docs/review-coach.md`](docs/review-coach.md). Unofficial fan project,
> not affiliated with Mega Crit; game text belongs to Mega Crit.

STS2 Guide 是《Slay the Spire 2》的本地、只读、状态驱动策略副驾驶。用户正常操作游戏，
只读 Mod 感知当前决策，本地后台离线计算建议，游戏内 `Context Drawer` 主动显示结果。

它不自动点击、不修改存档、不联网，也不把大模型放进实时推荐主链路。当前产品依据见
[`docs/product-spec.md`](docs/product-spec.md)，代码、安装和真机的真实完成度见
[`docs/project-status.md`](docs/project-status.md)。

## 玩家：当前可测试范围

当前开发候选 **Guide 0.7.0-alpha.0 / Mod 0.7.0** 对应 **Windows、STS2 0.115.0、单人原版内容**（`sts2.dll` SHA-256 `395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0`，`Policy Bundle v15`）。
精确身份以 [`packaging/compatibility.json`](packaging/compatibility.json) 为准；游戏更新后
需要重新验证并更新 Guide，不要绕过兼容检查。**这不是已公开验收的稳定版，7 类决策与多角色完整真机验收仍在进行中。**

- 兼容清单已开放全部 **7 类局内决策**（选牌 `card_reward`、路线 `route_choice`、商店 `merchant`、
  篝火 `rest_site`、Neow 祝福 `neow_choice`、事件 `event_choice`、牌组编辑 `deck_edit`）供候选包验收，
  包含 67 瓶药水估值、37 个确定性问号事件（59 选项）与动态篝火推荐（含 `Clone`/`Wuppy`）；推荐分是当前局面适合度，不是胜率；
  跳过/离开是正式候选，未知或未建模项保留 `--` 与限制披露。
- `0.7.0` 核心交付（`TASK-034`）：
  - **Mod/实时 P0 稳定性加固（Wave 1A）**：修复 Alt+F4 决策中崩溃孤儿状态死锁、`ContextDrawer` 视口 NRE 与延迟重定位、Windows `SharedFileIo`（`FileShare.ReadWrite | Delete`）与 `.host.lock`/spool 序列保序、`RunManager.CleanUp` 重置、`StateEventWriter` 7/8 键父子恢复、事件转战斗清理、商店删牌取消恢复、重掷失效与升级等级限幅 `0..9`；
  - **评分引擎结构修复与高频通用原语（Wave 1B）**：多流派 `scaling` 归因与 `frontload` 守恒、两阶段循环稀释与 `SELF_POWERS` 生效期、`Sovereign Blade` 重抽与非挤占 `Retain`、`DOUBLE_ENERGY` 与平滑常 CV 能量余量（`cv=0.055`）、`EventPolicy` 6× 升级/删牌尺度对齐、`RelicChoiceValuer` 已审来源修复（+73 件已审遗物）、`enchantment_amount=0` 保留、计数遗物披露与 `"low"` 置信解耦、手持诅咒 Weak/Frail 通用惩罚（`DOUBT`/`SHAME`）及 4 项通用原语（`when: energy_spent`、带过滤条件 `move_card`/`tutor`、职业卡池均值 `add_card:pool`、`add_keyword`），全量引擎覆盖 `772 → 804/1271 (63%)`（+32 实体，零实体 ID 硬编码）；
  - **赛后复盘、AI Coach 与评测卫生（Wave 1C & Wave 2）**：经 `cards_gained` 恢复商店职业牌并封堵 `bought_unscored -> Grade B` 泄漏、透传回放告警与 `EXTRA_REST_OPTION_RELICS`、Grade C 严格排除出 `decisions_scored`、`_deck_key` 附魔追踪、阵亡幕顶层 Boss 回退、`what_if` 去重、`post_run_review.py --out` 修复、MCP `review_run` 沙箱、Coach `AGENT_TOOLS` 白名单与 Critic fail-closed `[parse_error]`、按局聚类 Bootstrap（`review/benchmark_stats.py`）、退役打包中未使用的 `combat_calibration.json`，以及离线多决策评测（[`docs/eval/070-hardening-and-cross-decision-report.md`](docs/eval/070-hardening-and-cross-decision-report.md)，Golden 79 `obvious_errors_first = 0`、0/504 免费拒绝却商店购买、`1791474137.run` Tier-1 全 Grade A 通过）。
- 路线可选智能均衡 / 稳健生存 / 激进成长，只画一条主路线，偏离后按实际节点重规划。
- 界面采用**混合模式**：选牌、商店与牌组编辑在原生候选旁显示只读分数角标（含投影与描边对比度优化）；左侧抽屉展示 Top-5 精简候选
  （含置信度提示、相对“跳过/离开”基准分差与低于基准视觉弱化，可按需展开其余项），长名称可悬停查看，点击候选旁的 `+` / `−` 按需展开至多三条本地评分依据并动态贴合高度
  （非完整模拟或胜率解释，不会替你选择；无可用依据时入口变灰）。
- 托盘提供一键导出离线赛后 HTML 复盘（含 A/B/C 证据分级，并可选配置 AI Coach 追问）。
- 多角色（含新角色愚者）共用评分内核，当前已完成 **1,078/1,078 全量门禁**（含无头 Godot Mono 4.5.1 `DrawerLayoutTests`、调用本机 `v0.115.0` `sts2.dll` 的 C# `ModBehaviorTests` 与 `Wave1BEngineHardeningTests`）、Coach 本地 `typecheck`/`build`/`57/57` 非 MCP 单测（含 MCP 的全量 `60/60` 由 GitHub Actions CI `coach` 任务核验）、安装包构建（`STS2-Guide-0.7.0-alpha.0-win-x64-setup.exe`）与 payload 审计，**待本机安装与 Steam 局内实机验收**；
  自动验证不代替实机回归、保存继续和外部试装，不宣称已经全部验收完成。

## 玩家：安装与运行

拿到候选包后：

1. 关闭游戏，在旧 Guide 托盘选择“完全退出”。不要同时运行开发 Host 和安装版。
2. 运行交付的 `STS2-Guide-<版本>-win-x64-setup.exe`，按向导确认 Steam 的 STS2 安装目录。
   安装包包含 EXE、只读 Mod 和数据库，无需另外安装 Python。
3. 从 **Steam** 正常启动游戏，再单独启动 **STS2 Guide**。它常驻托盘，不操作游戏。
4. 在支持的局内决策（选牌、路线、商店、篝火、Neow、事件、牌组编辑）中查看左侧抽屉、原地只读角标或路线；离开后不应保留上一屏建议。
5. 游戏关闭后 Worker 停止、托盘待机；要结束整个 Guide，请选择托盘“完全退出”。

当前最新候选 **0.7.0-alpha.0 / Mod 0.7.0**（`STS2 0.115.0` / `Policy Bundle v15`）已完成 1,078/1,078 全量门禁、安装包构建与 payload 审计，**尚未安装本机 `0.7.0` 安装包/Mod 三件套，待本机安装与 Steam `v0.115.0` 局内实机验收**（执行强制实机门禁：完成覆盖全 6 角色与 7 类决策的实机回归前，不继续堆叠下一版本）；
各版本真实验证进度与待验收项以 [`docs/project-status.md`](docs/project-status.md) 为准，不能直接继承旧版本或其他角色的结论。
没有虚构的下载或演示入口。

## 玩家：为什么显示 `--` 或没有路线？

| 提示 | 含义 |
|---|---|
| 等待当前建议 | 尚未拿到当前有效结果，或正在确认后台活跃；等待刷新 |
| 评分所需数据不足 | 已确认缺少本次评分必需的数据，不编造分数；有效快照到来后重算 |
| 建议暂不可用 | 读取/协议/身份/兼容校验失败，或后台未确认活跃；不据此猜具体根因 |

后台失联后撤下旧分数和路线，恢复后重新校验当前局、决策及候选。约 5 秒心跳停滞会
触发失效；游戏主线程暂停时不承诺实际 UI 的墙钟时限。后台活跃、局面有效时，不会
仅因建议文件变旧而清空。某些界面没有抽屉，是因为场景尚未支持。

遇到问题先看托盘状态、游戏版本，必要时完全退出 Guide 后重启。托盘提供“打开日志目录”
和“导出脱敏诊断”。反馈时附版本、角色、界面、提示和复现步骤，不要上传游戏目录、
存档或 `.env`。升级语义、复杂延迟收益与协同仍有启发式局限，自动测试不证明策略最优。

### 分享对局记录

游戏每打完一局会自己写一份对局记录（`.run`）。托盘“导出对局记录”把这台电脑上的全部记录打包成
`%APPDATA%\SlayTheSpire2\STS2Guide
un-records\STS2-对局记录-<收集者>-<时间>.zip` 并打开该目录，
发给作者即可（QQ／微信都行）。记录只含对局本身（角色、牌组、地图、选择），不含账号；压缩包里也不含
Steam ID 所在的目录名。收集者是第一次导出时随机生成的编号，只用来区分不同玩家的记录。

作者把收到的 zip 都放进同一个目录，然后导入（重复发送的同一局只算一次）：

```bash
python scripts/import_run_history.py --all-runs --collected <放 zip 的目录> --output build/history-all
```

## 赛后复盘教练（LLM Agent）

实时建议不用大模型；赛后的解释和追问才交给 LLM。`coach/`（TypeScript）通过 MCP 调用同一个评分引擎：

```
.run 对局记录 → Python 引擎重算整局（10 个 MCP 工具，stdio）
  → 程序挑出引擎有把握的分歧（每局最多 5 条）
  → 每条一个调查 Agent：检验“如果当时…”，交出结构化结论
  → 程序验证器：因子、数字、卡名必须对得上工具结果，否则退回一次，再不行丢弃
  → HTML 报告；`coach ask` 可继续追问（主 Agent ＋ 并行调查 Agent ＋ 审查 Agent，带跨局笔记）
```

| 评估（`deepseek-flash`） | 结果 |
|---|---|
| 测试集 15 局、31 条结论通过验证 | 29（进入报告的 100% 已核对） |
| 15 局费用 / 每局用时 | $0.084 / 8.4 秒 |
| 换成贵 4 倍的 `deepseek-v4-pro` | 28/31，没有更好 |
| 对话：开发集 20 题，最终回答通过程序核对 | 100%；草稿被审查退回 35% |
| 审查 Agent 校准（40 例盲测 × 3 轮，`b5 → c1`） | Recall 100%，FPR `28.3% → 11.7%`（−16.7pp），F1 `0.876 → 0.945`，三轮全一致 `90.0% → 97.5%` |
| 作者人工评分（测试集 29 条结论）与引擎闭环 | 有用 31%、没用 21%、引擎错了 48%；修复超基础能量高费打出率缺陷后，79 题金样本/10 局 dev/9 条有用结论 0 退化，4 费 `埋葬` 误报消除（`tier 1 → 0`） |

对局先切成开发集和测试集再调 prompt，所有输出存在 `coach/eval/`，指标不用密钥也能重算。
设计取舍、限制和运行方法见 [`docs/review-coach.md`](docs/review-coach.md)。
设计与评估由作者完成，代码实现有 AI 协助。

## 程序集 IL 事实提取与对抗复核管线（Fact Pipeline）

实时引擎依赖按类代码指纹锁定的程序集机制事实，不靠描述正则。`fact_pipeline/`（Python）将版本更新时的 IL 事实审核工程化为自动多 Agent 流水线：

```text
sts2.dll（只读 Sts2FactExtractor）＋ extract / Codex 对照预取
  → 起草 Agent（受控只读工具，提交时走 merge_fact_reviews 确定性校验，错则自修）
  → 独立对抗复核 Agent（隔离上下文，思考模式先独立读 IL 再给 verdict）
  → 分流：agree 进 auto_approved；disagree 返修 1 轮再复核；仍分歧或需新词表进人工裁决队列
```

| 评估（`deepseek-flash`，思考模式复核） | 结果 |
|---|---|
| `dev` 24 条迭代（`p1 → p2 → p3`） | 自动通过 Core 准确率 `25.0% → 59.1% → 68.2%`，拦错率 `5.6% → 33.3%`，0 误杀 |
| `test` 60 条盲测（仅运行一次，含历史分歧难题） | 过门禁 60/60，自动通过 48/60（80%），Core 准确 43.8%（对比仅起草基线 +10.4pp），复核拦错率 45.9%、0 误杀、人工分流精准率 100%（12/12） |
| 盲测 60 条总费用 / 缓存命中率 | $0.82（$0.014/条）/ 76.7% |
| `v0.113.1` 57 条新增遗物/能力实战跑批 | 44/57 自动通过（0 校验报错）、13/57 精准分流人工队列，总费用 $0.83 |

完整架构、四组 `dev` 对照（含 `deepseek-v4-pro` 跨模型复核）、盲测分层拆解与已知限制见 [`docs/fact-pipeline.md`](docs/fact-pipeline.md)。

## 实现概览

### 高级本地评分偏好（0.3.9 起）

在 `%APPDATA%\SlayTheSpire2\STS2Guide\scoring-preferences.json` 创建以下文件，完全退出
Guide 托盘后重启生效。设置了 `STS2_GUIDE_EXCHANGE_DIR` 时，文件位于自定义交换目录。
示例也见 [`packaging/scoring-preferences.example.json`](packaging/scoring-preferences.example.json)。

```json
{
  "schema_version": 1,
  "survival": 1.0,
  "immediate_power": 1.0,
  "long_term_growth": 1.0
}
```

分别表示生存、即时输出、长期成长，允许范围均为 **0.75–1.25**；1.0 是默认值。
删除文件恢复默认。格式、版本、字段或数值非法时整份恢复默认并记入日志，不会部分生效。
游戏退出或 Worker 自动重启不会重新加载；新的应用配置会重新计算当前检查点的建议。

只调整明确分类的软评分因素，不调整金币价格、候选资格、致命代价或未知数据；调低生存
不会减轻生命代价的负分。选牌调整后重新比较跳过。商店内部卡牌估值不重复加权，外层仅
调整已分类维度；并非所有因子都会变化。路线仍使用地图侧栏的三个模式，不受该文件影响。

### 新增机制估值的边界（0.3.10）

- 完美打击按真实Strike标签和拿取后的永久牌组估算战前基准，并区分升级参数；不把它
  当成含力量、临时生成/移除或敌方修正后的实战伤害。缺资料或存在未建模实例修改时
  保留限制。展开评分依据可看到估算范围，即使该项不额外加分也不会静默丢弃说明。
- 商店实验策略在 0.3.10 阶段先新增了鲜血药水的当前恢复机会（最大生命 20%，截断且不超过缺血；
  购买不等于饮用，不计算未来保留价值或战斗用药联动）。0.3.17–0.3.18 已进一步补齐 `v0.114.0` 全部
  67 种药水的程序集 IL 事实与同尺度估值，并在候选清单中开放商店供实机验收；自动测试通过仍不等于实机验收完成。

### 已有决策链路

0.3.11源码进一步修正坚毅的主动耗竭提供者关系，并披露随机/选择目标价值未预测；
无情猛攻的下一张攻击免费仍未估值，会明确显示机制限制，不能套用任意高费牌降费。
商店实验策略对结实绷带检查主动弃牌来源，未知牌组保留缺口，不把缺血当成触发条件。
这些增量需要各自真机证据，不代表已公开启用商店。

P0 已建立普通选牌闭环：

1. C# / Harmony Postfix 只读观察真实 Card Reward；
2. Mod 通过生产 JSON Schema v9 原子写入权威当前事件、通用候选与路线偏好；
3. Python Host 校验 Run、sequence、decision 和候选身份；
4. 本地确定性推荐器结合牌组、HP、遗物、药水、金币、地图与 Boss 计算适配度；
5. Godot 左侧抽屉显示卡牌与“跳过”的推荐分；
6. 用户自己选择，关闭后 advice 被 owner-scoped 清理。

P0.5 已建立统一 `WorldState`、`DecisionRequest`、决策生命周期、策略注册表、
`Recommendation` 和 `Context Drawer`。其上的 P1 自动实现让路线只显示一条当前主路线，
可切换智能均衡、稳健生存和激进成长；五个角色共用评分内核，只通过薄 adapter 提供
角色机制信号。当前候选仍需完整真机，开关 enabled 不是公开验收通过证明。

工作区在 TASK-009 基础上持续迭代，完成了 Merchant、Rest/Smith、Neow、Event 和 Deck Edit
共用 v9 候选 envelope、资源预算、事件管线与通用 Drawer；`explain/` 提供不参与实时打分的
确定性只读解释边界。0.3.6–0.3.9 阶段逐步补齐了固定多段伤害、升级费用、真实可移除/可升级目标、
父子决策校验、防御遗物与临近已知 Boss 准备（当时扩展能力保持 `pending_validation`）。

0.3.17–0.3.18（`STS2 0.114.0`）已在 `packaging/compatibility.json` 中启用全部 7 类局内决策供候选包验收：
接入 67 种药水 IL 估值、37 个确定性问号事件（59 选项，其余未锁定选项严格降级 `--`）、动态篝火推荐、
混合模式 UI（Top-5 精简抽屉 + 选牌/商店/牌组编辑 3 屏原地只读分数角标）及托盘一键离线赛后复盘。
0.4.0-alpha.0（`Mod 0.4.0` / `STS2 0.115.0` / `Policy Bundle v12`）进一步完成删牌跨决策统一估值
（`DeckRemovalValuer` 42/42 一致）、0-源无效攻击命中门控修复、商店/遗物上下文缺口与置信度传递、
赛后复盘与 AI Coach 证据分级 A/B/C、V3/V4 实证基准与 11 项高频通用机制补齐（6 角色覆盖率提升）、
篝火 `Clone`/`Wuppy` 支持、14 项无答案单调性性质测试及 `v0.115.0` 119 条跨模型 IL 复核（`stale == 0`）。
0.5.0-alpha.0（`Mod 0.5.0` / `STS2 0.115.0` / `Policy Bundle v13`，`TASK-032`）继续完成
`advisor/mechanics/{schema,profiles,helpers}.py` 零漂移解耦（339/339 精确 SHA-256 一致）、
`PRECISE_SCISSORS` 单牌移除联动与三屏原地只读角标生命周期加固、Sly/出牌上限/充能球/星辰可达性与 Star-X 结算守恒、
商店购牌准入资格规则、选牌候选先蛋升级再附魔/折磨解析、Neow 与静态升级回退披露、复盘证据分级共享缺口白名单与 Grade-C 分母排除、
以及 `BURN`/`VOID`/`ESCAPE_PLAN`/`FTL`/`REBOOT`/`BLACK_HOLE` 原语与 5 组跨决策不变量门禁（`1,042/1,042` PASS）。
0.6.0-alpha.0（`Mod 0.6.0` / `STS2 0.115.0` / `Policy Bundle v14`，`TASK-033`）进一步完成限时与跨战持久计数遗物原语
（`uses.combats`、`limit: next_combat_only`、`counter: run`，未知运行期计数诚实披露 `relic_runtime_counter_unknown:`，引擎覆盖 `766 → 772/1271`、遗物 `236/315 = 75%`）、
`advisor/deck_mechanics.py` Phase 4 零漂移拆出（`2,389 → 1,079` 行，提取 `advisor/mechanics/{estimates,settlement}.py`）、
`scripts/evaluate_decisions.py` 多决策评测与第 2 幕跳过率诊断、混合模式 UI 升级（置信度提示、相对基准分差、三层层级与低于基准弱化、展开理由动态贴合高度、角标投影/描边对比度优化）
以及商店卡牌商品附魔/折磨 v9 向后兼容协议扩展（`1,054/1,054` PASS）。
0.7.0-alpha.0（`Mod 0.7.0` / `STS2 0.115.0` / `Policy Bundle v15`，`TASK-034`）集中完成实机前离线加固与引擎结构修复：
Mod/实时链路 Alt+F4 孤儿决策恢复、`ContextDrawer` 视口安全、`SharedFileIo` 与 `.host.lock`/spool 保序、`RunManager.CleanUp` 重置、7/8 键父子恢复及事件/商店/重掷边界加固；
多流派 `scaling` 归因与 `frontload` 守恒、两阶段循环稀释与 `SELF_POWERS` 生效期、`Sovereign Blade`/非挤占 `Retain`、`DOUBLE_ENERGY` 与平滑常 CV 能量余量、`EventPolicy` 6× 尺度对齐、`RelicChoiceValuer` +73 件已审遗物恢复、`enchantment_amount=0`、计数遗物披露与低置信解耦、手持诅咒通用惩罚及 4 项高频通用原语（引擎覆盖 `772 → 804/1271 (63%)`，零实体 ID 硬编码）；
复盘 `cards_gained` 商店职业牌恢复、封堵 `bought_unscored -> Grade B` 泄漏、Grade C 排除出 `decisions_scored`、MCP 沙箱、Coach 工具白名单与 Critic fail-closed `[parse_error]`、按局聚类 Bootstrap，以及从冻结 EXE 退役 `combat_calibration.json`（`1,078/1,078` PASS）。
`enabled` 仅代表开放供候选实机验收，不等于真机验收通过；最新验证状态见 [`docs/project-status.md`](docs/project-status.md)。

## 实时架构

```text
STS2
  → Read-only Mod (C# / Harmony Postfix)
  → schema-valid temporary JSON events
  → Local Host (Python / Pydantic)
      → active-run checkpoint
      → WorldState + DecisionRequest
      → Policy Registry
      → Recommendation
  → advice-event.json
  → Godot Context Drawer / Overlay
  → user acts in the original game UI
```

核心技术：

| 层 | 技术 | 职责 |
|---|---|---|
| 游戏感知 | C#、.NET 9、Harmony Postfix | 读取真实游戏 API，不改变游戏行为 |
| 游戏内展示 | Godot `Control` | Drawer、候选分和后续只读地图 Overlay |
| 本地后台 | Python 3.9、Pydantic | 协议、身份、生命周期、策略调度和原子文件桥 |
| 结构化数据 | SQLite | 卡牌、遗物、药水、怪物、遭遇、规则和最终摘要 |
| 当前局恢复 | 单一 `active-run.json` | 当前世界状态与一个当前决策，不保存事件历史 |
| 协议 | 生产 JSON Schema v9 | 完整快照、通用候选、父子决策、发布指纹与路线偏好；旧 v1-v8 仅离线回放 |

详细数据流见 [`docs/realtime-architecture.md`](docs/realtime-architecture.md)，结构化数据与
长文本边界见 [`docs/data-architecture.md`](docs/data-architecture.md)。

## 数据与隐私边界

| 数据 | 存储 | 生命周期 |
|---|---|---|
| 当前角色、资源、牌组、地图和当前决策 | `active-run.json` | 当前局原子替换 |
| 待处理状态事件 | `events/*.json` | 处理成功后删除 |
| 当前建议 | `advice-event.json` | 决策关闭、失效或换局后清理 |
| 最终胜负、楼层、牌组、遗物、药水 | SQLite `run_summaries` | 一局只保存一条摘要 |
| 卡牌、遗物、敌人、遭遇与机制 | SQLite | 可重建静态结构化数据 |
| 攻略正文 | 原文快照 + 可选向量索引 | 仅供以后主动解释，不进入实时主链路 |

P0/P1 不保存逐决策训练历史，不做自我学习。本机 Mobalytics tier 文件被 Git 忽略，
不自动抓取、不提交、不打包；缺失时推荐器安全降级。

## 开发环境

项目约定的 Python 环境：

```text
D:\miniconda3\envs\sts2\python.exe
```

安装 P0 Python 依赖：

```powershell
conda activate sts2
pip install -r requirements-p0.txt
```

运行完整自动测试：

```powershell
& "D:\miniconda3\envs\sts2\python.exe" -m unittest discover -s tests -v
```

执行 P0 自动审查（不替代安装和真机）：

```powershell
& .\scripts\run_p0_review.ps1
```

## 构建、安装与运行

开发者构建完整候选安装包（测试、SQLite、Mod/PCK、EXE 自检与 payload 审计，不安装）：

```powershell
& .\scripts\build_public_beta.ps1 -Python "D:\miniconda3\envs\sts2\python.exe"
```

EXE 输出在 `dist/`，安装包在 `dist/installer/`（Git 忽略）。发行构建强制执行所选 GamePath 的程序集身份测试；
普通开发环境无程序集可跳过该测试，跳过不能当作发行通过。以下安装/运行命令仅供另行
安排真机测试时使用，不要与托盘安装版同时启动。

先复制 `mod/STS2Guide.ReadOnlyExporter/local.props.example` 为被 Git 忽略的 `local.props`，
填写本机 STS2 与 Godot .NET 路径。游戏关闭后，一条命令生成、安装并核对 Mod 三件套：

```powershell
& .\scripts\install_p0_mod.ps1
```

脚本会构建 DLL/JSON/PCK、复制到游戏 `mods` 目录，并比对 workspace/game SHA-256。仅想
检查当前安装是否匹配时使用：

```powershell
& .\scripts\install_p0_mod.ps1 -VerifyOnly
```

开发模式运行后台：

```powershell
& "D:\miniconda3\envs\sts2\python.exe" -m realtime.host --console-log
```

构建单一后台 EXE 并执行完整初始化冒烟：

```powershell
$env:STS2_PYTHON = "D:\miniconda3\envs\sts2\python.exe"
& .\scripts\build_p0_exe.ps1
```

最终用户体验是分别启动游戏和 `STS2 Guide.exe`。后台运行，不需要 Vue、FastAPI、API Key
或网络。

## Public Beta 路线、角色与扩展决策套件

当前策略核心任务见
[`docs/tasks/TASK-008-public-beta-strategy-core.md`](docs/tasks/TASK-008-public-beta-strategy-core.md)，
路线 API 与纵向切片证据见
[`docs/tasks/TASK-007-p1-route-vertical-slice.md`](docs/tasks/TASK-007-p1-route-vertical-slice.md)，
扩展决策自动实现见
[`docs/tasks/TASK-009-extended-decision-suite.md`](docs/tasks/TASK-009-extended-decision-suite.md)。
P0.5 与路线 API 的旧版本证据仅供历史参考；不能沿用为当前 `0.115.0` 候选的验收。
当前自动验证与未完成真机项分别记录于 project-status。主要边界：

- `map_choice` 继续只是地图观察；只有真实可操作状态才产生 `route_choice`；
- 候选必须是游戏真实允许的下一节点，路径每条边来自 `MapPoint.Children`；
- 普通怪物和精英只计算遭遇池期望风险，不伪造确定敌人；
- Overlay 绑定真实地图视觉节点，不使用截图坐标，不修改原生绘制内容；
- 路线模式是同局保存的软偏好，新局恢复智能均衡；偏离推荐后按实际位置重新规划；
- 五角色共享通用攻防、HP、遗物、路线与跳过规则，角色 adapter 不持有最终分数；
- Overlay 的滚动、缩放与窗口变换需在当前候选重新真机确认；
- 实时策略只查询 SQLite 和当前局状态，不调用向量库、RAG 或 LLM。
- Merchant 使用真实商品模型、价格、资格和离开候选；购买后同一决策动态更新；
- Rest/Smith、商店移除及其他单目标 Deck Edit 使用明确父子决策；多选组合未建模时隐藏；
- Event/Neow 只消费真实 option ID 和结构化效果，未知收益不从描述文本推断；
- 通用 Drawer 显示分数/不可用状态，并在悬浮提示中给出最多三个已计算原因；
- `explain/` 只复述冻结 Recommendation，默认不打进实时 EXE，也尚未接入游戏内按钮。

## 旧实验入口

仓库仍保留 Vue、FastAPI、Streamlit、Hybrid Search、Reranker、HyDE、LangGraph 和 LLM
问答实验，用于历史对照或未来 P2 攻略解释。它们不是当前实时产品依赖，也不是 P1
优先级；不要为了 Agent 标签继续把这些组件接入实时决策链路。

## 外部数据与参考代码

- Spire Codex 只在构建期提供结构化数据，运行时不联网；
- STS2MCP 和 STS2SourceCode 只用于定位 API，再由当前本机程序集与真机验证；
- 不复制 BoberInSpire、STS2MCP 或游戏源码的实现、权重和数据文件；
- 外部来源、授权与使用边界见
  [`docs/api-reference-sources.md`](docs/api-reference-sources.md) 和
  [`docs/data-source-audit.md`](docs/data-source-audit.md)。
