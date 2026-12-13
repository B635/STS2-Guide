# 0.4.0 Wave 2：V3 vs V4 只读实测对照评估与 6 角色高频机制缺口优先级报告（P1-B）

> - 生成方式：基于当前工作区最新代码与数据，通过 `storage.release_database.build_release_database` 在临时目录构建最新发行库，运行可复现离线脚本 [scripts/evaluate_v3_vs_v4.py](../../scripts/evaluate_v3_vs_v4.py) 实测产出。
> - 发行库身份：`schema_version=9`、`database_sha256=c0ac88253b36...`、`assembly_facts_sha256=79d3e0bc1a92...`、`guide_parameters_sha256=04c428da3184...`。
> - 防泄漏校验：严格排除 `coach/eval/split.json["test"]` 全部 **15 局**留出测试对局，脚本内含断言校验 **`test_leakage = 0`**。
> - 延迟公平性：V3 与 V4 使用各自独立的 `RelationalRepository` 实例并分别 `warm_up()`（V3 预热 `4982.4 ms`，V4 预热 `5045.0 ms`），避免仓库级 `_encounter_row_cache` / `_fact_pool_cache` 交叉污染延迟数据。

---

## 执行摘要与 Go / No-Go 结论

### 核心对照一览

| 评测集 | 样本数 | `deck_fitness_3` (V3) | `deck_fitness_4` (V4) | 配对净变化 (V4 − V3) | 统计显著性 (McNemar 精确 p) | 跳过率 (真实 / V3 / V4) | 墙钟延迟 P50 / P95 / Max (ms) | `>300ms` 次数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **79 题黄金标准集** | 79 | **33/79 (41.77%)**<br>明显错误排第一 `0` | **33/79 (41.77%)**<br>明显错误排第一 `0` | **+0 (0.00%)**<br>95% CI `[0.00%, 0.00%]` | `p = 1.000`<br>（79/79 首选完全一致） | `40.5% / 53.2% / 53.2%` | V3: `99.9 / 176.3 / 217.1`<br>V4: `128.6 / 220.7 / 280.4` | V3: `0`<br>V4: `0` |
| **260 题分层基准** | 260 | **116/260 (44.62%)**<br>95% CI `[38.46%, 50.77%]` | **115/260 (44.23%)**<br>95% CI `[38.08%, 50.38%]` | **−1 (−0.38%)**<br>分层 CI `[-2.31%, +1.54%]` | `p = 1.000`<br>（`b=4` 退步 vs `c=3` 改善） | `42.7% / 53.5% / 58.1%`<br>（跳过偏移 `p = 0.000488`） | V3: `99.5 / 257.1 / 487.2`<br>V4: `136.3 / 278.4 / 493.0` | V3: `9` (3.5%)<br>V4: `13` (5.0%) |

### Go / No-Go 明确结论：**NO-GO（不切换生产默认实时策略）**

遵循「若 V4 未带来统计或质量上的明显改善，绝不为了算法复杂度而切换默认实时策略」原则，本轮实测给出明确 **NO-GO** 建议，**`0.4.0` 继续保持 `card_reward:deck_fitness_3` 作为生产默认实时策略**，依据如下：

1. **黄金标准集零增益**：V4 在 76/79 (96.2%) 局面触发了 Stage-2，但 **79/79 首选与 V3 100% 完全一致**（命中 `33/79 = 41.77%`、跳过命中 `23/32 = 71.88%`、明显错误 `0`、McNemar `p = 1.000`）。不仅没有带来任何正确率提升，还在 5 个未命中题目上把置信度从 `low` 抬升为 `medium`。
2. **260 题分层基准轻微负漂移且无显著改善**：V4 与玩家真实选择一致率由 `44.62%` 微降至 `44.23%`（净差 `−1`，分层配对 Bootstrap 95% CI `[-2.31%, +1.54%]`，McNemar 精确 `p = 1.000`），选牌/跳过二元一致性 Cohen's $\kappa$ 从 `0.254` 下降至 `0.203`（`−0.050`）。
3. **存在统计显著的单向过度跳过偏差**：在 260 题产生的 15 次 V3→V4 首选翻转中，**12 次为 `选牌 → 跳过`，0 次为 `跳过 → 选牌`**（跳过率从 `53.46%` 飙升至 `58.08%`，远高于玩家实际的 `42.69%`，McNemar 精确 `p = 0.000488`，$\chi^2_{\text{cc}} = 10.083$）。根因是 V4 Stage-2 的微模拟项结构性偏向惩罚拿牌（`downside_risk = min(0, sim_risk_saved)` 与 `-clump_penalty * max(0, clump_delta)` 仅对卡牌扣分、不对称于 `skip`，而 `cal_rel` 在卡牌间零和、`retain_gain` 仅对极少数保留牌生效）。
4. **显著增加实时延迟且放大 300ms 预算违约**：在独立缓存预热条件下，V4 单次墙钟 P50 增加 `+28.7 ~ +36.7 ms`（`+28% ~ +33%`），260 题基准墙钟 P95 升至 `278.42 ms`（逼近 `300 ms` 实时预算红线），超过 `300 ms` 的局面由 V3 的 `9/260 (3.5%)` 增加到 V4 的 `13/260 (5.0%)`（CPU 耗时超标由 `8` 升至 `11`）。

---

## Part 1：V3（`deck_fitness_3`）vs V4（`deck_fitness_4`）实测对照

复现命令：

```powershell
& "D:\miniconda3\envs\sts2\python.exe" scripts/evaluate_v3_vs_v4.py
```

### 1.1 79 题黄金标准集（`data/golden_set/card_reward.json`）

全部 79 题均为 `label_status = confirmed`（78 题真机实时快照 + 1 题重建快照），与 `split.json["test"]` 零重叠。其中标准答案为 `skip` 的 32 题，选牌的 47 题。

| 指标 | V3 (`deck_fitness_3`) | V4 (`deck_fitness_4`) | 差异 / 说明 |
|---|---:|---:|---|
| 首选命中（全部 / 已确认） | **33 / 79 (41.77%)** | **33 / 79 (41.77%)** | `0`（McNemar 精确 `p = 1.000`） |
| 命中率 Bootstrap 95% CI | `[31.65%, 53.16%]` | `[31.65%, 53.16%]` | 配对差值 CI `[0.00%, 0.00%]` |
| `obvious_errors_first` | **0** | **0** | 均零触发明显错误 |
| V3 与 V4 首选完全一致 | — | **79 / 79 (100.00%)** | Cohen's $\kappa = 1.000$ |
| V4 Stage-2 触发率 | — | **76 / 79 (96.20%)** | 几乎全触发，但零翻转首选 |
| 跳过题命中 (`best = skip`, n=32) | **23 / 32 (71.88%)** | **23 / 32 (71.88%)** | 相同 |
| 选牌题命中 (`best = card`, n=47) | **10 / 47 (21.28%)** | **10 / 47 (21.28%)** | 相同 |
| 误跳过数（`best = card` 但推 `skip`） | **19 / 47** | **19 / 47** | 总推跳过数均为 `42/79 (53.16%)` |
| 选牌 vs 跳过二元准确率 / $\kappa$ | `64.56%` / `0.300` | `64.56%` / `0.300` | 均属 `fair` 区间 |
| 置信度分布 (`medium` / `low` / `high`) | `66 / 13 / 0` | `68 / 11 / 0` | 10 题置信度变化（6 升 4 降，净 `+2 medium`） |
| 墙钟延迟 P50 / P95 / Max (ms) | `99.86 / 176.25 / 217.14` | `128.56 / 220.74 / 280.41` | P50 `+28.7 ms`，Max `+63.3 ms`，均 `0` 次超 300ms |
| CPU 延迟 P50 / P95 / Max (ms) | `93.75 / 171.88 / 218.75` | `125.00 / 220.31 / 250.00` | Mean `100.47` vs `133.50 ms`（`+32.9%`） |

#### 黄金集 V3 vs V4 首选差异逐题清单

> **实测结果：0 题。** 在当前工作区代码与最新发行库下，V3 与 V4 在 79 题黄金标准集上没有产生任何一题首选差异（79/79 首选一致）。

#### 黄金集置信度变化诊断（10 题，首选未变但分差跨过 `near_tie_points` 阈值）

虽然首选未变，但 V4 Stage-2 对卡牌候选的下行扣分拉开了 `skip` 与卡牌的分差，或压缩了卡牌领先 `skip` 的分差，导致 10 题置信度变化：

| 场景 ID | 首选（V3=V4） | 标准答案 | 是否命中 | 置信度变化 | Top1–Top2 分差变化 | 影响性质 |
|---|---|---|---|---|---|---|
| `silent-f3-ricochet` | `0:DAGGER_SPRAY` | `2:RICOCHET` | miss | `low → medium` | `0.3 → 0.5` | 误判上抬高置信度（不利） |
| `regent-f7-alignment` | `skip` | `2:ALIGNMENT` | miss | `low → medium` | `0.3 → 1.0` | 误判上抬高置信度（不利） |
| `necrobinder-f2-flatten` | `skip` | `2:FLATTEN` | miss | `low → medium` | `0.3 → 2.3` | 误判上抬高置信度（不利） |
| `necrobinder-f5-skip` | `1:DEFY` | `skip` | miss | `low → medium` | `0.2 → 0.9` | 误判上抬高置信度（不利） |
| `silent-2f28-f14-dagger-throw` | `skip` | `2:DAGGER_THROW` | miss | `low → medium` | `0.2 → 0.7` | 误判上抬高置信度（不利） |
| `silent-2f28-f29-skip` | `skip` | `skip` | **HIT** | `low → medium` | `0.4 → 0.9` | 命中题抬高置信度（有利） |
| `defect-f15-rocket-punch` | `2:COMPILE_DRIVER` | `1:ROCKET_PUNCH` | miss | `medium → low` | `1.7 → 0.4` | 误判上降低置信度（有利） |
| `silent-f9-skip` | `0:HAZE` | `skip` | miss | `medium → low` | `1.5 → 0.3` | 误判上降低置信度（有利） |
| `defect-8080-f9-darkness` | `1:LIGHTNING_ROD` | `0:DARKNESS` | miss | `medium → low` | `0.7 → 0.4` | 误判上降低置信度（有利） |
| `necrobinder-f19-friendship` | `1:FRIENDSHIP` | `1:FRIENDSHIP` | **HIT** | `medium → low` | `0.5 → 0.1` | 命中题压低置信度（不利） |

可见 6 例 `low → medium` 中有 **5 例发生在误判题**，置信度校准并未因 V4 而变优。

---

### 1.2 260 题分层基准（`data/card_reward_stratified_bench.json`）

该基准覆盖 **26 局非测试单人对局**、5 个角色、45 个分层桶（`Character × Act × DecisionType × MarginBucket`），与 `split.json["test"]` 严格零重叠。每题带有 `player_choice`（玩家实际选择）与 Wave 1 之前冻结的 `baseline_reference.engine_top`。

#### 总体对比与统计检验（复用 `review/benchmark_stats.py`，5000 次 Bootstrap 重采样）

| 指标 | 实测数值 | 95% 置信区间 / 检验统计量 |
|---|---:|---|
| 既有 `baseline_reference` vs 玩家一致率 | `117 / 260 (45.00%)` | CI `[39.23%, 51.15%]`（与当前 V3 差 `−1` 题，McNemar `p = 1.000`） |
| **V3 vs 玩家一致率** | **116 / 260 (44.62%)** | Bootstrap 95% CI **`[38.46%, 50.77%]`** |
| **V4 vs 玩家一致率** | **115 / 260 (44.23%)** | Bootstrap 95% CI **`[38.08%, 50.38%]`** |
| **配对差值 (V4 − V3)**（按 45 桶分层 Bootstrap） | **−0.38%**（净差 `−1`） | 分层 95% CI **`[-2.31%, +1.54%]`**，双侧 `p = 0.838`（非分层 `p = 0.859`） |
| **McNemar 检验（玩家一致率）** | `both_ok=112, b(V3独中)=4, c(V4独中)=3, both_err=141` | 精确双侧 **`p = 1.000`**，$\chi^2_{\text{cc}} = 0.000$（`p = 1.000`），**不显著** |
| **V3 vs V4 首选完全一致率** | **245 / 260 (94.23%)** | Cohen's $\kappa = \mathbf{0.916}$ `[0.872, 0.954]`（`almost_perfect`） |
| 三方（玩家/V3/V4）Fleiss' $\kappa$ | `0.469` | 平均成对 $\kappa = 0.485$；Exact $\kappa(\text{player, V3}) = 0.281$ |
| 选牌 vs 跳过 $\kappa$（玩家 vs V3 / V4） | V3: **`0.254`** `[0.136, 0.365]`<br>V4: **`0.203`** `[0.085, 0.311]` | V4 与玩家选/跳节奏一致性下降 `−0.050` |
| **跳过率**（玩家 / V3 / V4 / 旧基线） | `42.69% (111)` / `53.46% (139)` / `58.08% (151)` / `53.08% (138)` | **V3→V4 跳过偏移 McNemar 精确 `p = 0.000488`**，$\chi^2_{\text{cc}} = 10.083$（`p = 0.001496`，**高度显著**） |
| V4 Stage-2 触发率 | `250 / 260 (96.15%)` | 仅 10 题因分差 `> 4.5` 跳过 Stage-2 |
| 置信度分布（`medium` / `low`） | V3: `200 / 60` (`76.9% / 23.1%`)<br>V4: `206 / 54` (`79.2% / 20.8%`) | 与黄金集相同，V4 略微抬升 `medium` 比例 |

#### 按角色、幕数、决策类型与分差桶分层对比

| 分层维度 | 切片 | `n` | V3 一致率 | V4 一致率 | 净变化 | V3=V4 一致率 | 翻转数 (+优/−劣/平) | 跳过率 (玩家 / V3 / V4) | McNemar p |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **角色** | `DEFECT` | 78 | 50.0% (39) | 48.7% (38) | −1 | 94.9% | 4 (+0 / −1 / 3) | 52.6% / 59.0% / 64.1% | 1.000 |
| **角色** | `IRONCLAD` | 40 | 55.0% (22) | 55.0% (22) | 0 | 92.5% | 3 (+1 / −1 / 1) | 45.0% / 52.5% / 57.5% | 1.000 |
| **角色** | `NECROBINDER` | 52 | 44.2% (23) | 44.2% (23) | 0 | 92.3% | 4 (+1 / −1 / 2) | 42.3% / 44.2% / 50.0% | 1.000 |
| **角色** | `REGENT` | 63 | 34.9% (22) | 33.3% (21) | −1 | 95.2% | 3 (+0 / −1 / 2) | 33.3% / 49.2% / 52.4% | 1.000 |
| **角色** | `SILENT` | 27 | 37.0% (10) | 40.7% (11) | +1 | 96.3% | 1 (+1 / −0 / 0) | 33.3% / 66.7% / 70.4% | 1.000 |
| **幕数** | `Act 1` | 134 | 35.8% (48) | 35.1% (47) | −1 | 91.0% | 12 (+3 / −4 / 5) | 29.1% / 28.4% / 35.1% | 1.000 |
| **幕数** | `Act 2` | 97 | 48.5% (47) | 48.5% (47) | 0 | 97.9% | 2 (+0 / −0 / 2) | 52.6% / 76.3% / 78.4% | 1.000 |
| **幕数** | `Act 3` | 29 | 72.4% (21) | 72.4% (21) | 0 | 96.6% | 1 (+0 / −0 / 1) | 72.4% / 93.1% / 96.6% | 1.000 |
| **类型** | `pick`（玩家拿牌） | 149 | 26.8% (40) | 24.8% (37) | **−3** | 91.3% | 13 (+1 / −4 / 8) | 0.0% / 42.3% / 49.0% | 0.375 |
| **类型** | `skip`（玩家跳过） | 111 | 68.5% (76) | 70.3% (78) | **+2** | 98.2% | 2 (+2 / −0 / 0) | 100.0% / 68.5% / 70.3% | 0.500 |
| **分差** | `close_call (<2.0)` | 186 | 47.9% (89) | 47.3% (88) | −1 | 93.6% | 12 (+3 / −4 / 5) | 47.9% / 73.1% / 78.0% | 1.000 |
| **分差** | `high_margin (≥2.0)` | 74 | 36.5% (27) | 36.5% (27) | 0 | 96.0% | 3 (+0 / −0 / 3) | 29.7% / 4.1% / 8.1% | 1.000 |

**关键分层洞察**：
- **全部 5 个角色的跳过率都因 V4 单调上升**（+3.2 pp ~ +5.8 pp），在 **Act 1** 尤其集中（15 次翻转中有 12 次发生在 Act 1，使 Act 1 跳过率从与玩家接近的 `28.4%` 拉升至 `35.1%`）。
- 在 `pick` 题上，V4 将已偏高的误跳过率从 `42.3%` 进一步推高至 `49.0%`（净损失 `−3`），仅在 `skip` 题换回 `+2`，得不偿失。

#### 260 题基准全部 15 次 V3 ≠ V4 翻转明细

| # | 场景 ID | 角色 / 幕层 | V3 选择 (分) | V4 选择 (分) | 玩家选择 | 变化 | 候选有缺口 | V3 候选 Stage-2 Δ (`cal` / `sim`) | 机制根因 |
|---:|---|---|---|---|---|---|:---:|---|---|
| 1 | `defect-1772785657-f07` | DEFECT A1F07 | `0:FUSION` (52.1) | `skip` (52.0) | `0:FUSION` | **退步** | 否 | `-0.465` (`+0.008 / -0.473`) | 回能辅助牌孤立微模拟显负减伤被压回 `skip` |
| 2 | `defect-1773984305-f14` | DEFECT A1F14 | `2:FLAK_CANNON` (62.4) | `skip` (61.9) | `0:COMPACT` | 平局 | 否 | `-0.557` (`+0.012 / -0.569`) | 下行扣分压回 `skip` |
| 3 | `defect-1772785657-f20` | DEFECT A2F20 | `2:COMPILE_DRIVER` (59.9) | `skip` (59.4) | `0:COOLHEADED` | 平局 | 否 | `-0.459` (`+0.017 / -0.476`) | 过牌攻击牌微模拟显负被压回 `skip` |
| 4 | `defect-1772785657-f42` | DEFECT A3F42 | `1:SPINNER` (71.3) | `skip` (71.0) | `0:GLASSWORK` | 平局 | 否 | `-0.768` (`+0.060 / -0.829`) | 能力牌慢启动被微模拟压回 `skip` |
| 5 | `ironclad-1772775790-f01` | IRONCLAD A1F01 | `2:BLOOD_WALL` (45.5) | `0:SETUP_STRIKE` (45.6) | `0:SETUP_STRIKE` | **改善** | 否 | `-0.077` (`-0.015 / -0.062`) | 2 费自损血防牌卡手扣分，改推 1 费攻击牌 |
| 6 | `ironclad-1772775790-f17` | IRONCLAD A1F17 | `2:DEMON_FORM` (60.4) | `skip` (59.4) | `0:THRASH` | 平局 | 是 | `-1.843` (`-0.029 / -1.814`) | 3 费慢成长能力牌在微模拟大扣分压回 `skip` |
| 7 | `ironclad-1772816067-f02` | IRONCLAD A1F02 | `0:BLUDGEON` (42.1) | `skip` (42.0) | `0:BLUDGEON` | **退步** | 否 | `-0.061` (`+0.019 / -0.079`) | 高费爆发牌实际大减伤却因 `clump_penalty` 同分输 `skip` |
| 8 | `necrobinder-1772783591-f02` | NECROBINDER A1F02 | `2:INVOKE` (41.4) | `skip` (41.1) | `0:NO_ESCAPE` | 平局 | 是 | `-0.306` (`-0.006 / -0.300`) | 压回 `skip` |
| 9 | `necrobinder-1772900314-f12` | NECROBINDER A1F12 | `0:POKE` (56.1) | `1:DEMESNE` (55.4) | `0:POKE` | **退步** | 是 | `-0.830` (`+0.015 / -0.845`) | `POKE` 被重扣 `-0.845` 翻给 `DEMESNE` (`-0.455`) |
| 10 | `necrobinder-1772900314-f13` | NECROBINDER A1F13 | `2:REAP` (67.2) | `skip` (66.8) | `skip` | **改善** | 否 | `-2.000` (`+0.012 / -2.323`) | 3 费高卡手高战损牌正确压回 `skip` |
| 11 | `necrobinder-1773854988-f02` | NECROBINDER A1F02 | `2:DRAIN_POWER` (41.6) | `skip` (41.4) | `0:SHROUD` | 平局 | 是 | `-0.393` (`+0.009 / -0.402`) | 压回 `skip` |
| 12 | `regent-1772782606-f13` | REGENT A1F13 | `0:GUIDING_STAR` (42.4) | `2:CRUSH_UNDER` (42.4) | `0:GUIDING_STAR` | **退步** | 否 | `-0.577` (`-0.014 / -0.563`) | 储君星辉攻击牌被微模拟扣分翻给 `CRUSH_UNDER` |
| 13 | `regent-1772790145-f17` | REGENT A1F17 | `2:GUARDS` (50.8) | `skip` (49.6) | `0:BEAT_INTO_SHAPE` | 平局 | 是 | `-1.237` (`0.000 / -1.237`) | 2 费衍生牌压回 `skip` |
| 14 | `regent-1773073604-f28` | REGENT A2F28 | `2:PROPHESIZE` (48.3) | `skip` (46.5) | `0:VOID_FORM` | 平局 | 是 | `-1.877` (`0.000 / -1.877`) | 2 费过牌卡手压回 `skip` |
| 15 | `silent-1774030566-f17` | SILENT A1F17 | `1:ECHOING_SLASH` (57.4) | `skip` (56.8) | `skip` | **改善** | 是 | `-1.843` (`+0.056 / -1.900`) | 离散回合高战损正确压回 `skip` |

---

### 1.3 单次推荐延迟与 300ms 实时预算核对

产品规格要求本地实时选牌推荐单次耗时控制在 **300ms** 预算内。在独立预热后的冷/热隔离实测中：

| 评测集 | 策略 | 墙钟 P50 (ms) | 墙钟 P95 (ms) | 墙钟 Max (ms) | 墙钟均值 (ms) | 墙钟 `>300ms` | CPU P50 / P95 / Max (ms) | CPU `>300ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Golden Set (79)** | V3 | `99.86` | `176.25` | `217.14` | `103.67` | **0 (0.0%)** | `93.75 / 171.88 / 218.75` | 0 |
| **Golden Set (79)** | V4 | `128.56` | `220.74` | `280.41` | `137.36` | **0 (0.0%)** | `125.00 / 220.31 / 250.00` | 0 |
| **Stratified Bench (260)** | V3 | `99.53` | `257.10` | `487.24` | `118.73` | **9 (3.5%)** | `93.75 / 250.78 / 484.38` | 8 |
| **Stratified Bench (260)** | V4 | `136.27` | `278.42` | `493.00` | `151.79` | **13 (5.0%)** | `125.00 / 266.41 / 468.75` | 11 |

- **延迟评估**：两套策略在 Golden Set 上均满足 300ms 预算；但在包含较大牌组/多遗物后期的 260 题基准上，V3 已因 Stage-1 lookahead 在 9 个后期局面超出 300ms，而 V4 的 Stage-2 微模拟（96.2% 触发率）额外叠加约 **+33 ms 均值 / +36.7 ms P50**，将墙钟 P95 推高至 `278.42 ms`、`>300ms` 违约增至 **13 次（5.0%）**，削弱了实时安全边际。

---

### 1.4 不完整机制稳定性（含机制缺口 vs 无机制缺口分组）

为检验 V4 微模拟在遇到未完整建模卡牌/遗物/能力时是否出现异常翻盘或不稳定，按两种口径拆分 260 题（已排除 `map_context_missing` 等非机制上下文告警）：

| 拆分口径 | 分组 | `n` | V3≠V4 翻转数 (翻转率) | V3 一致率 | V4 一致率 | 净变化 (+优 / −劣) | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| **候选牌级机制缺口** | 含机制缺口（≥1 候选牌有缺口） | 153 | `7` (`4.6%`) | 40.5% | 40.5% | `0` (`+1 / −1`) | 1.000 |
| **候选牌级机制缺口** | 无机制缺口（全部候选牌完整） | 107 | `8` (`7.5%`) | 50.5% | 49.5% | `−1` (`+2 / −3`) | 1.000 |
| **整局级机制缺口** | 含机制缺口（牌组/遗物/候选/能力任一有缺口） | 229 | `12` (`5.2%`) | 44.5% | 44.1% | `−1` (`+2 / −3`) | 1.000 |
| **整局级机制缺口** | 无机制缺口（全局面完整建模） | 31 | `3` (`9.7%`) | 45.2% | 45.2% | `0` (`+1 / −1`) | 1.000 |

- **异常翻盘核查**：
  - 在 260 题基准的 15 次翻转中，**未观察到**“完整建模牌被 V4 扣分后反被含缺口牌反超”（`asymmetric_full_to_gapped_count = 0`）或反向异常（`asymmetric_gapped_to_full_count = 0`），说明 V4 的 `partly_scored` 保护护栏在当前分层集上未诱发崩溃性翻盘。
  - 值得注意的是：**无候选缺口组（`n=107`）的基准一致率高达 `50.5%`，比含候选缺口组（`40.5%`）高出整整 `+10.0 个百分点`**！这直接证明：**补齐高频机制缺口对提升选牌质量的空间，远大于在现有近似上叠加复杂 Stage-2 微模拟。**

### 1.5 未来重评 V4 的前置条件

若后续版本考虑重启 `deck_fitness_4` 上线评估，必须先解决以下 4 项结构性问题，再在 Golden Set + 260 题基准达到统计正向增益后方能重新提请 Go/No-Go：
1. **消除相对 `skip` 的单向负偏置**：不能只对卡牌施加 `downside_risk` 与 `clump_penalty` 而不计入对等的正向尾部救险收益，避免 `pick → skip` 单向偏移（当前 `12:0`）。
2. **修正高费爆发牌 `clump_penalty` 误杀**：当微模拟已证明高费牌大幅减伤（如 `BLUDGEON`）时，不应因孤立卡手率扣分把它压成与 `skip` 同分而判负。
3. **补强纯过牌/回能辅助牌的微模拟表征**：避免 `FUSION`、`COMPILE_DRIVER`、`WISP` 等在孤立微模拟中仅体现为“占抽牌位”。
4. **收紧 Stage-2 触发窗口并压缩 P95 延迟**：例如把 `close_gap` 从 `4.5` 收窄至真正胶着区间（如 `<= 1.5`），避免 96.2% 的非胶着局面都白白支付 `+35 ms` 延迟。

---

## Part 2：6 角色完整建模率与高频 × 高影响机制缺口 Top 20 优先级清单

### 2.1 6 角色与全实体无缺口完整建模率

基于最新构建的发行数据库，对全部已转换事实调用生产 `card_profile(repo, id, upgrades)`（同时校验 `upgrades=0` 与 `upgrades=1`，两者均无缺口才计为完整建模）、`relic_profile()`、`power_use()` 与 `enchant()`：

#### 6 角色卡牌池覆盖率

| 角色 | 中文名 | 全颜色卡池完整 / 总数 | 全颜色完整率 | 单人选牌池完整 / 总数（排除联机专属） | 单人选牌池完整率 |
|---|---|---:|---:|---:|---:|
| `DEFECT` | 故障机器人 | `61 / 91` | **67.0%** | `54 / 80` | **67.5%** |
| `IRONCLAD` | 铁甲战士 | `58 / 90` | **64.4%** | `54 / 80` | **67.5%** |
| `FOOL` | 愚者 | `57 / 91` | **62.6%** | `51 / 80` | **63.7%** |
| `SILENT` | 静默猎手 | `55 / 91` | **60.4%** | `50 / 80` | **62.5%** |
| `REGENT` | 储君 | `50 / 91` | **54.9%** | `44 / 80` | **55.0%** |
| `NECROBINDER` | 亡灵契约师 | `46 / 91` | **50.5%** | `39 / 80` | **48.8%** |

> **关键发现**：`NECROBINDER` 的单人选牌池完整率最低（`48.8%`），其中相当一部分来自 `powers:DOOM` 仍残留 `unknowable` 标记导致全部 7 张厄运牌被标为 `fact_unknowable:DOOM`（见下文 Top 20 深度拆解）。

#### 其他实体类别完整建模率

| 实体类别 | 完整建模 / 总数（已转换事实） | 完整率 | 备注 |
|---|---:|---:|---|
| `RELIC`（遗物） | `223 / 315` | **70.8%** | 高频遗物缺口集中在少数被动触发/跨战遗物 |
| `POWER`（能力，仅已转换） | `78 / 217` | **35.9%** | 另含 `86` 个 `unreviewed`（多为怪物能力），全量 `78 / 303 (25.7%)` |
| `COLORLESS`（无色牌） | `18 / 66` | **27.3%** | 多含特殊衍生/检索/跨回合效果 |
| `ENCHANTMENT`（附魔） | `5 / 22` | **22.7%** | 含局外附魔如 `CLONE` |
| `EVENT` / `TOKEN` / `CURSE` / `STATUS` / `QUEST` | `15/32` · `20/39` · `10/18` · `6/13` · `4/4` | `46.9% ~ 100%` | `QUEST` 100% 完整 |

---

### 2.2 非测试开发语料审计与优先级排序口径

- **扫描语料（严格 0 测试集泄漏）**：
  - `coach/eval/runs/dev/` + `build/collected-runs/` 去重后共 **110 局非测试对局**（严格排除 `split.json["test"]` 15 局）→ 过滤 32 局多人联机与 5 局重放不一致后保留 **73 局单人对局**（`REGENT 19 / IRONCLAD 14 / DEFECT 14 / SILENT 13 / NECROBINDER 13 / FOOL 0`），产出 344 条可评分选牌决策（其中 `260` 条在 `card_reward_stratified_bench.json` 中，`84` 条为额外非测试决策，已去重不重复计数）。
  - `data/golden_set/card_reward.json`：**79 条**独立真机/重建选牌决策。
  - **去重后合计**：**423 条真实选牌决策**，全部经由生产 `DeckFitnessPolicy.recommend()` 实跑，共观测到 **219 个**带缺口的活跃实体（卡牌 / 遗物 / 运行时能力）。
  - *样本边界说明*：本机历史 `.run` 对局来自 `v0.98.x` 阶段，尚无 `FOOL`（愚者）真实对局记录；因此在 Top 20 之外单列 **2.4 节「愚者（FOOL）缺口专题」** 补全 6 角色视角。

- **透明排序公式（频次 × 影响度）**：
  - $\text{weighted\_freq} = 2.0 \cdot N_{\text{候选出现}} + 0.5 \cdot N_{\text{牌组/遗物持仓}} + 3.0 \cdot N_{\text{黄金集候选}} + 1.0 \cdot N_{\text{黄金集持仓}} + 1.5 \cdot N_{\text{运行时能力缺口}}$
  - $\text{impact\_multiplier} = 1.0 + 1.0 \cdot r_{\text{胶着局(<2分)}} + 0.5 \cdot r_{\text{高分竞争(距榜首≤3分)}} + 0.5 \cdot r_{\text{胜局占比}} + 0.3 \cdot r_{\text{拉低置信度占比}}$
  - $\text{priority\_score} = \text{weighted\_freq} \times \text{impact\_multiplier}$

---

### 2.3 Top 20 最值得优先补齐的机制缺口清单

| 排名 | 实体 ID | 中文名 | 角色/归属 | 类型 | 核心缺口码 | 优先级分 | 出现频次（决策/局/候选/持仓） | 影响度实证（胶着/高竞争/胜局/降置信） | 为何影响排位 | 建议改动点 |
|---:|---|---|---|---|---|---:|---|---|---|---|
| **1** | `cards:NEGATIVE_PULSE` | 负能量脉冲 | `NECROBINDER` | 卡牌 | `fact_unknowable:DOOM` | **94.4** | 39 决策 / 6 局（候选 11，持仓 34，黄金 1） | 胶着 27 / 高竞争 11 / 降置信 2 | 引擎已按 1:1 伤害计入 Doom，但 `powers:DOOM` 残留 `unknowable` 标记导致全部 7 张厄运牌被误标 `partly_scored`、触发低置信度与提示噪音 | 核查 `data/assembly/facts.json` (`powers:DOOM`) 或 `advisor/deck_mechanics.py:_unknowable()`，对已建立确定性折算的 Doom 区分「已估值近似」与「完全未建模」 |
| **2** | `powers:SMOKESTACK` | Smokestack | `DEFECT` | 能力 | `power_mechanic_unsupported:card_generated` | **81.0** | 30 决策 / 3 局（运行时触发 30） | 胶着 19 / 胜局 10 | 机器人主流衍生/状态体系核心能力（搭配 #19 `cards:SMOKESTACK`），触发器 `card_generated` 完全未计入，导致整套衍生流成长与输出被系统低估 | `advisor/deck_mechanics.py:power_use()` + `_Engine` 补齐 `when: card_generated` 触发频率统计（按牌组内 `add_card` 频率驱动） |
| **3** | `cards:GO_FOR_THE_EYES` | 眼部攻击 | `DEFECT` | 卡牌 | `fact_unknowable:GO_FOR_THE_EYES`, `card_effect_unsupported:condition:target_intends_attack` | **77.7** | 25 决策 / 5 局（候选 9，持仓 19，黄金 1） | 胶着 19 / 高竞争 6 / **胜局 21** / 降置信 1 | 机器人 0 费核心普通牌、极高胜局出现率；条件虚弱（`target_intends_attack`）目前计为 0，严重低估其 0 费防伤减损价值 | `advisor/deck_mechanics.py:effect_unsupported()` + `_Engine` 按 `Situation` 敌方攻击回合占比折算条件虚弱期望 |
| **4** | `cards:BLIGHT_STRIKE` | 荒疫打击 | `NECROBINDER` | 卡牌 | `fact_unknowable:DOOM`, `card_effect_unsupported:effect_key:amount_from` | **75.2** | 24 决策 / 7 局（候选 9，持仓 15，**黄金 4**） | 胶着 17 / 高竞争 4 / 胜局 2 / 降置信 1 | 除 #1 的 Doom 标记外，核心效果 `amount_from: damage_dealt` 未解析，导致其附加等额厄运的**真实伤害直接漏计一半**，且在黄金集高达 4 次候选出现 | `advisor/deck_mechanics.py:card_profile()` + `_Engine` 支持 `amount_from: damage_dealt` 关联前序攻击伤害 |
| **5** | `cards:GRAND_FINALE` | 华丽收场 | `SILENT` | 卡牌 | `card_effect_unsupported:condition:draw_pile_empty` | **74.1** | 30 决策 / 3 局（候选 2，持仓 28，黄金 15） | 胶着 19 / 高竞争 1 / 胜局 14 | 静默猎手 0 费 50 群伤特化核，条件 `draw_pile_empty` 未支持导致持仓牌组输出与选牌估值失真（黄金集高频出现） | `advisor/deck_mechanics.py:effect_unsupported()` + `_Engine` 按牌组抽滤/过牌速率估算清空抽牌堆触发概率 |
| **6** | `relics:GORGET` | 护喉甲 | `SHARED` | 遗物 | `relic_mechanic_unsupported:power:Plating:self` | **71.8** | **50 决策** / 5 局（持仓 50，黄金 18） | 胶着 29 / 胜局 9 | 跨角色最高频未建模遗物（战始施加 4 层 `Plating` 每回合末护甲），未计入导致高防开局牌组仍被判定缺防御而过度推荐低效防牌 | `advisor/deck_mechanics.py:power_use()` 支持 `Plating`（含未格挡掉层衰减期望）后，`relic_profile()` 自动生效 |
| **7** | `powers:SHROUD` | Shroud | `NECROBINDER` | 能力 | `power_mechanic_unsupported:power_applied` | **69.2** | 26 决策 / 4 局（运行时触发 26，黄金 1） | 胶着 19 | 亡灵契约师厄运防线核心能力（搭配 #12 `cards:SHROUD` 每次施加厄运得格挡），`power_applied` 触发器未建模导致厄运体系防御严重低估 | `advisor/deck_mechanics.py:power_use()` + `_Engine` 补齐 `when: power_applied` 按牌组施加对应 Debuff 频率计防御 |
| **8** | `cards:TRUE_GRIT` | 坚毅 | `IRONCLAD` | 卡牌 | `card_effect_unsupported:effect_key:choice_upgraded` | **66.0** | 20 决策 / 3 局（候选 9，持仓 13） | 胶着 15 / **高竞争 8** / 胜局 16 / 降置信 3 | 战士最常用普通防牌与精简牌组核心；仅因 `choice_upgraded` 键未识别就被打缺口，8/9 次出现在高分竞争位并 3 次拉低置信度 | **极低成本高收益**：`advisor/deck_mechanics.py:_upgrade_branch()` / `effect_unsupported()` 支持 `choice_upgraded` 升级分支 |
| **9** | `cards:SCOURGE` | 鞭打 | `NECROBINDER` | 卡牌 | `fact_unknowable:DOOM` | **62.1** | 18 决策 / 5 局（候选 3，持仓 15，黄金 9） | 胶着 15 / 高竞争 3 / 降置信 2 | 与 #1 同源：13 点厄运 + 抽 1 牌的核心单卡被 `fact_unknowable:DOOM` 拖累置信度（黄金集 9 次出现） | 与 #1 联动修复 `powers:DOOM` 缺口定性后同步清零 |
| **10** | `cards:COSMIC_INDIFFERENCE` | 宇宙冷漠 | `REGENT` | 卡牌 | `card_effect_unsupported:effect:move_card` | **61.6** | 30 决策 / 5 局（候选 6，持仓 27） | 胶着 22 / 高竞争 5 / 胜局 13 / 降置信 1 | 储君高频防御 + 弃牌堆检索放回牌库顶单卡，目前只算 6 防、控牌序/检索循环价值完全缺失 | `advisor/deck_mechanics.py:_move_to_hand()` / `_Engine` 统一支持 `move_card`（`from: discard/hand -> to: draw top`），一次性解锁全库 **20 张**同类牌 |
| **11** | `cards:PHOTON_CUT` | 光子切割 | `REGENT` | 卡牌 | `card_effect_unsupported:effect:move_card` | **55.1** | 10 决策 / 6 局（**候选 9**，黄金 1） | 胶着 9 / **高竞争 8** / **降置信 5** | 储君前期主力过牌攻击牌（10 伤 + 抽 1 + 手牌放回牌库顶）；9 次候选中有 8 次距榜首 ≤3 分、5 次直接拉低整次推荐置信度 | 与 #10 同属 `effect:move_card`，一次建模同时打通 #10、#11 与 `ALL_FOR_ONE`/`HEADBUTT` 等 20 张牌 |
| **12** | `cards:SHROUD` | 厄运之衣 | `NECROBINDER` | 卡牌 | `power_mechanic_unsupported:power_applied` | **53.5** | 26 决策 / 4 局（候选 7，持仓 21，黄金 1） | 胶着 19 / 高竞争 3 | #7 `powers:SHROUD` 的来源能力牌；7 次作为候选出现时几乎被评为白板，严重误导厄运构筑选牌 | 与 #7 联动修复 `power_applied` 触发器后自动完整建模 |
| **13** | `relics:PAELS_WING` | 佩尔之翼 | `SHARED` | 遗物 | `fact_unknowable:PAELS_WING`, `relic_mechanic_unsupported:card_reward_choice` | **53.2** | 30 决策 / 3 局（持仓 30，黄金 14） | 胶着 17 / 胜局 16 | 每跳过 2 次选牌献祭换 1 件遗物，**直接改变跳过（`skip`）的真实机会成本**！当前未计入，导致持此遗物时低估跳过收益 | 在 `advisor/deck_fitness.py` 的 `pick_margin` 链路中按 `relics:PAELS_WING` 注入 0.5 件随机遗物期望价值（复用 `advisor/relic_choice.py` 估值） |
| **14** | `powers:WELL_LAID_PLANS` | WellLaidPlans | `SILENT` | 能力 | `power_mechanic_unsupported:retain_hand` | **52.1** | 14 决策 / 3 局（运行时触发 14，黄金 6） | **胶着 13** | 静默猎手顶级核心能力「计划妥当」（每回合保留 1–2 张手牌），`retain_hand` 缺口导致跨回合防卡手与留防御价值全部归零（全库影响 7 个实体） | `advisor/deck_mechanics.py:power_use()` + `_Engine` 为 `retain_hand` 赋予循环稳定性与峰值防御利用率增益 |
| **15** | `cards:RIGHT_HAND_HAND` | 得力助手 | `NECROBINDER` | 卡牌 | `card_effect_unsupported:mechanics` | **50.6** | 15 决策 / 3 局（候选 4，持仓 11，黄金 5） | 胶着 8 / 高竞争 3 / 胜局 8 / 降置信 1 | 亡灵契约师高频 0 费随从联动牌（花 ≥2 费出牌时自动从弃牌堆回手），`mechanics` 被动触发未解析导致其近乎零费循环输出被严重低估 | `advisor/deck_mechanics.py:card_profile()` + `_Engine` 支持卡牌 `mechanics` 列表中 `when: card_played` + `move_card(self, discard -> hand)` 回手循环（全库共 **30 张**卡受 `mechanics` 缺口影响） |
| **16** | `powers:CREATIVE_AI` | CreativeAi | `DEFECT` | 能力 | `power_mechanic_unsupported:effect:add_card` | **50.3** | 16 决策 / 2 局（运行时触发 16） | 胶着 10 / **胜局 15** | 机器人主流长线成长核心「创造性 AI」，`power` 内 `effect:add_card` 未建模导致长战成长维度大缺口（全库影响 **16 个**实体） | `advisor/deck_mechanics.py:power_use()` + `_Engine` 建模每回合从卡池生成随机能力/攻击牌的长线成长期望 |
| **17** | `powers:SEEKING_EDGE` | SeekingEdge | `REGENT` | 能力 | `power_mechanic_unsupported:card_target` | **48.0** | 18 决策 / 3 局（运行时触发 18） | 胶着 14 | 储君君王之剑流核心能力（把 `SOVEREIGN_BLADE` 改为全体目标 AOE），未建模导致君王之剑构筑长期误报“缺群伤” | `advisor/deck_mechanics.py:power_use()` + `_Engine` 识别 `card_target: all_enemies` 修饰符，将君王之剑伤害同步计入 `aoe` 维度 |
| **18** | `cards:CAPTURE_SPIRIT` | 捕捉灵魂 | `NECROBINDER` | 卡牌 | `card_effect_unsupported:effect_key:powered` | **47.8** | 26 决策 / 4 局（候选 4，持仓 22） | 胶着 18 / **高竞争 4** / 胜局 13 / 降置信 1 | 亡灵契约师核心灵魂产出牌（3 点非力量加成伤害 + 洗入 3 张灵魂），仅因 `powered: false` 键未白名单化被标缺口并影响基础伤害计算 | **极低成本高收益**：`advisor/deck_mechanics.py:effect_unsupported()` + `card_profile()` 支持 `powered: false`（不吃力量/易伤修饰的固定伤害） |
| **19** | `cards:SMOKESTACK` | 烟囱 | `DEFECT` | 卡牌 | `power_mechanic_unsupported:card_generated` | **46.8** | 30 决策 / 3 局（候选 4，持仓 27） | 胶着 19 / 高竞争 3 / 胜局 10 | #2 `powers:SMOKESTACK` 的来源能力牌；4 次候选出现时因能力缺口几乎无正向成长分 | 与 #2 联动修复 `card_generated` 触发器后自动完整建模 |
| **20** | `powers:VOID_FORM` | VoidForm | `REGENT` | 能力 | `power_mechanic_unsupported:key:set` | **45.7** | 15 决策 / 3 局（运行时触发 15） | **胶着 13** / 胜局 5 | 储君顶级稀有能力「虚空形态」（每回合前若干张牌费用置 0），`cost_modifier` 中的 `key: set` 未支持导致核心回能爆发完全未计分 | `advisor/deck_mechanics.py:power_use()` + `_Engine` 支持每回合首 $k$ 张牌费用 `set: 0` 的等效回能折算 |

> **工程收口建议（按 ROI 排序）**：
> - **立即可收的 3 个小改动**：① `TRUE_GRIT`（`choice_upgraded`）；② `CAPTURE_SPIRIT`（`powered: false`）；③ 梳理 `powers:DOOM` 的 `unknowable` 归类（立即把亡灵契约师无缺口覆盖率从 `48.8%` 抬升至 `~57.5%`，并消除 3 个 Top 10 噪音缺口）。
> - **高杠杆通用原语（一修多得）**：① `effect:move_card`（解锁 #10、#11 与全库 20 张牌）；② `card_effect_unsupported:mechanics`（解锁 #15 与全库 30 张牌）；③ `power_mechanic_unsupported:effect:add_card` / `card_generated` / `retain_hand`（分别覆盖 16 / 10 / 7 个实体）；④ `Plating`（解锁 #6 `GORGET`）；⑤ `PAELS_WING` 在 `deck_fitness.py` 中对 `skip` 加权。

---

### 2.4 愚者（`FOOL`）缺口专题（补齐 6 角色盲区）

因本机历史对局来自 `v0.98.x` 尚未包含愚者局，单列愚者单人选牌池（`51 / 80 = 63.7%` 完整，余 **29 张**含缺口）的高频缺口聚类：

| 缺口原因 | 影响愚者牌数 | 代表单卡（中文名） | 建议改动点 |
|---|---:|---|---|
| `card_effect_unsupported:effect_text_only:amount_text` | **5** | `BLOSSOM_SHOT`（绽放射击）、`CHO_KI`（啾 叽）、`OPTIMISM`（乐观）、`RAIN_SHOT`（散雨射击）、`SHOW_OFF`（炫技） | `data/assembly/facts.json` 将 `amount_text` 结构化后接入 `card_profile()` |
| `card_effect_unsupported:effect:move_card` | **3** | `KI_CHANT`（叽 唱诵）、`LOCKED_IN`（凝神）、`WAH_KI`（哇 叽） | 与 Top 20 #10/#11 共用 `move_card` 建模，一并受益 |
| `card_effect_unsupported:mechanics` | **3** | `BOUNCE`（弹跳）、`EPIC_RETRIEVAL`（取箭神技）、`WHISTLING_ARROWS`（呼哨箭矢） | 与 Top 20 #15 共用卡牌被动 `mechanics` 建模 |
| `card_effect_unsupported:power_effect_key:amount_text` | **2** | `ENNUI`（倦怠）、`SHOW_OFF`（炫技） | 结构化对应 Power 效果字段 |
| 其他单卡缺口（各 1 张） | **5** | `BLOT_OUT_THE_SKY`（`add_card:pool`）、`TIMBER`（`condition:target_killed`）、`CHO_CHORUS`（`effect:auto_play`）、`RAIN_SHOT`（`remove_power` / `excludes_primary_target`）、`OPTIMISM`（`effect_filter:unsupported`） | 按需纳入 `deck_mechanics.py` 通用效果支持 |

---

## Part 3：篝火特殊动作只读核对（`RestSiteObserver.cs` 与 `advisor/campfire.py`）

### 3.1 当前实现现状（只读核对）

1. **Mod 观测层（[mod/STS2Guide.ReadOnlyExporter/RestSiteObserver.cs](../../mod/STS2Guide.ReadOnlyExporter/RestSiteObserver.cs) L138–192）**：
   - `ReadEffect(RestSiteOption option, Player player)` 仅显式识别两种基础动作：
     - `HealRestSiteOption` → `Kind = "hp_delta"`（通过 `HealRestSiteOption.GetHealAmount(player)` 读取精确或区间回血值，已包含 `RegalPillow` 等修饰器）；
     - `SmithRestSiteOption` → `Kind = "upgrade_card"`, `TargetMode = "choose"`，并配合 `DeckEditTargetReader.Read(player, "upgrade")` 输出真实可升级牌列表。
   - **所有其余 `RestSiteOption` 子类**一律落入兜底分支（L179–191）：
     ```csharp
     Kind = "followup_choice", Certainty = "unknown",
     SourceCode = "game_api:rest_action_unmodeled:" + StableIds.FromType(option.GetType(), "RestSiteOption")
     ```
2. **Python 推荐层（[advisor/campfire.py](../../advisor/campfire.py) L170–282）**：
   - `CampfirePolicy._score_effect_action()` 调用 `bundle_with_costs()` + `score_effect_bundle()`（[advisor/resource_budget.py](../../advisor/resource_budget.py)），按「路线动态血线 `_route_healing_target` + 有效回血 `_recovery_value`」与「`DeckUpgradeValuer` 真实升级收益」对比休息与锻造。
   - 当遇到 `Kind = "followup_choice"` 且 `Certainty = "unknown"` 时，`score_effect_bundle()` 会严格 fail-closed 记为缺口、该候选 `score = None`（抽屉显示 `--`，不伪造分数）。

### 3.2 `Clone`（佩尔的增生组织）与 `Wuppy`（瓦皮恢复）的程序集事实与建模切入点

经核对 `data/assembly/facts.json`（已在 `v0.114.0` `sts2.dll` `ddceb879...` 上完成 IL 验证）：

| 篝火动作 | 关联实体 | 程序集已验证真实机制（`v0.114.0`） | Mod 侧切入点（`RestSiteObserver.cs`） | 后端策略侧切入点（`advisor/campfire.py`） |
|---|---|---|---|---|
| **`Clone`**<br>（`CloneRestSiteOption`，`OptionId="CLONE"`） | `relics:PAELS_GROWTH`（佩尔的增生组织）<br>`enchantments:CLONE` | `v0.114.0` 起由 `Clone.TryModifyRestSiteOptions`（从 `PaelsGrowth` 迁入）在玩家牌组含 `Clone` 附魔牌时注入 `CloneRestSiteOption`。`IsEnabled` 检查 `Owner.Deck.Cards.Any(card.Enchantment is Clone)`；`OnSelect` 快照全部带 `Clone` 附魔的牌，调用 `RunState.CloneCard` + `CardPileCmd.Add(Deck)` 为**每张**带 `Clone` 附魔的牌各向牌组新增 1 张完整复制（保留升级状态与 `Clone` 附魔；**不**按附魔层数重复复制）。 | 在 `RestSiteObserver.ReadEffect`（或 `BuildCandidate`）识别 `CloneRestSiteOption`：遍历 `player.Deck.Cards` 中 `card.Enchantment is Clone` 的真实快照，为每张待复制牌输出一条确定性 `ChoiceEffect`（`Kind = "add_card"`, `EntityType = "cards"`, `EntityId = StableIds.CardId(card)`, `TargetMode = "specific"`, `Certainty = "exact"`, `SourceCode = "game_api:rest_clone_option"`；可同步透传升级数）。 | `CampfirePolicy` 可复用已有的 `DeckFitnessPolicy`（或 `DeckUpgradeValuer` 同源的 `DeckContext`），直接计算「当前牌组 + 全部待克隆牌副本」相对于当前牌组的 `deck_fitness` 净增益 $\Delta F_{\text{clone}}$（含 `lookahead`），与休息回血分和锻造升级分在同一量纲直接对比；需注意多次克隆后可能出现负收益（稀释牌组），与 `ineffective_ids` 保护天然契合。 |
| **`Wuppy`**<br>（`RestoreRestSiteOption`，`OptionId="RESTORE"`） | `relics:WUPPY`（瓦皮）<br>`monsters:WUPPY`<br>`powers:WUPPYS_LOYALTY` | 瓦皮为事件宠物遗物，`MaxHp = 60`，`CurrentHp` 带 `SavedPropertyAttribute` 跨战持久化；战斗中 `WuppysLoyaltyPower` 在瓦皮存活时将敌方受加成攻击重定向至瓦皮吸收。篝火阶段 `Wuppy.TryModifyRestSiteOptions` 注入 `RestoreRestSiteOption`；`IsEnabled` 比较首个 `Wuppy` 遗物的 `CurrentHp < MaxHp`；`OnSelect` 将所有 `Wuppy` 遗物的 `CurrentHp` 恢复至 `MaxHp`。 | 在 `RestSiteObserver.ReadEffect` 识别 `RestoreRestSiteOption`：直接读取 `player.Relics.OfType<Wuppy>()` 的真实 `MaxHp - CurrentHp` 合计恢复量 `missingHp`（无需猜测），输出 `Kind = "hp_delta"`（或专用 `SourceCode = "game_api:rest_wuppy_restore"`，带 `Amount = missingHp`、`Certainty = "exact"`），避免与玩家本体回血混淆。 | 在 `advisor/campfire.py` 中对 `source_code == "game_api:rest_wuppy_restore"` 单独估值：瓦皮血量在后续战斗中替玩家承伤（但瓦皮死亡后不会导致玩家直接战败，且无法替非攻击掉血承伤），因此可按路线剩余精英/Boss 压力（复用 `_route_healing_target`）对有效恢复量 `missingHp` 施加折现系数（如相对玩家本体回血的有效承伤折算），并结合玩家当前血线与锻造收益同量纲排序。 |

### 3.3 附：其他已在 `facts.json` 验证的特殊篝火动作现状

除 `CLONE` 与 `RESTORE` 外，`data/assembly/facts.json` 还已验证以下 6 个特殊篝火选项（目前在 `RestSiteObserver.cs` 中同样落入 `rest_action_unmodeled` 兜底，可纳入后续篝火扩展排期）：

- `LIFT`（`LiftRestSiteOption` — `relics:GIRYA` 杠铃，最多 3 次，每次永久 `+1` 战始力量）；
- `DIG`（`DigRestSiteOption` — `relics:SHOVEL` 铲子，获取下一件随机遗物，可复用 `relic_choice` 期望价值）；
- `COOK`（`CookRestSiteOption` — 自选移除 2 张可移除牌并 `+5` 最大生命与回血，可复用 `DeckEditTargetReader` + 删牌估值 + 最大生命收益）；
- `HATCH`（`HatchRestSiteOption` — `cards:BYRDONIS_EGG` 孵化）；
- `EVOLVE`（`EvolveRestSiteOption` — `relics:BYRDPIP` 累计打出 6 次 `BYRD_SWOOP` 后替换为 `relics:BYRDINE`）；
- `KINDLE`（`KindleRestSiteOption` — `relics:PUMPKIN_CANDLE` 重新点燃 +5 场战斗）。
