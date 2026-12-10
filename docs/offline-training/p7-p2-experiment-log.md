# P7 / P2 实验日志

记录日期 2026-12-09（America/Los_Angeles）。P2 主线使用无文本先验的 EntityV2、结构化实体先验和 Rust 一步战斗预览，平面骨干为 `256d × 6L`。本页记录已完成的纯模型贪心评估、决策时搜索探针和提前终止的实验。已删除的实验只引用当时的交接记录，并在相应条目标明证据出处。

## 1. 总览与主线演进表

全解锁 Legend 12，按预注册顺序评估 `dev2` 和留出集 `final`，每个分片 256 局。`best` 由 `dev2` 选出，`last` 为预算终点。合并胜率包含选档集，留出表现单看 `final`。截断计入分母。P2 主线评估上限为每战役 512 次决策、每战 128 个动作。历史基线保留原模拟器版本，30M Fixed 已修免费召唤，评估早于无目标卷轴修复。见[预注册种子](preregistration.json)与[150M 评估协议](../../.local/offline-training/p7-p2-ablation/p2-struct-150m/eval-512-summary.json)。

| 纯 DL 贪心（0 搜索） | 累计采样步数 | `dev2` /256 | `final` /256 | 合并 /512 | 截断 |
|---|---:|---:|---:|---:|---:|
| P0-v2 30M `best` | 约 30M | 16 | 12 | 28（5.47%） | 13 |
| P2 30M Pre-fix `last` | 30,100,083 | 42 | 48 | 90（17.58%） | 34 |
| P2 30M Fixed `last` | 30,100,083 | 45 | 51 | 96（18.75%） | 23 |
| P2 150M `best` | 150,096,817 | 95 | 96 | 191（37.30%） | 25 |
| P2 150M `last` | 150,255,940 | 81 | 93 | 174（33.98%） | 31 |
| P2 300M `best` | 218,328,922 | 119 | 137（53.52%） | 256（50.00%） | 34 |
| P2 300M `last` | 300,114,026 | 114 | 120 | 234（45.70%） | 20 |
| P2 退火 +100M `best` | 287,454,077 | 135 | 127（49.61%） | 262（51.17%） | 16 |
| P2 退火 +100M `last` | 318,420,602 | 127 | 135（52.73%） | 262（51.17%） | 16 |

150M 从 Fixed 30M 的 `last` 续训，300M 从 150M 的 `best` 续训。退火分支从累计 218.3M 的 300M `best` 起跑，终点累计 318.4M。退火 `best` 与 `last` 都比 300M `best` 多赢 6 局，但留出集分别少赢 10 局和 2 局。两档相对 300M `best` 的留出集配对 McNemar 精确检验 `p` 分别为 0.3318 和 0.9132。见 [P0-v2](../../.local/offline-training/p6-ppo/p0-timeout64-xp-30m/eval-512-summary.json)、[150M](../../.local/offline-training/p7-p2-ablation/p2-struct-150m/eval-512-summary.json)、[300M](../../.local/offline-training/p7-p2-ablation/p2-struct-300m/eval-512-summary.json)与[退火 100M](../../.local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/eval-512-summary.json)评估摘要。

决策时搜索单列为能力探针。300M `best` + 32 sims 获得 **419/512（81.84%）**，留出集 **219/256（85.55%）**。退火 `best` 在 128 sims 达到 **459/512（89.65%）**。详见[第 4 节](#4-神经网络树搜索-03264128-sim-缩放实测)和 [300M 搜索摘要](../../.local/offline-training/p7-p2-ablation/p2-struct-300m-search/eval-512-search-summary.json)。

## 2. 模拟器关键修复记录

- **`DREAMCATCHER` 免费召唤（`90cc63f`）。** 按具体技能槽判定并扣用免费召唤资格，消除了历史修复交接记录里的 11/11 个已知死循环。30M 同档复评从 90 增至 96 胜，截断从 34 降至 23。150M 正式重跑的两档共 1,024 条复放完全匹配，56 局截断均已复放，重复免费召唤候选为 0。见 [150M 摘要](../../.local/offline-training/p7-p2-ablation/p2-struct-150m/eval-512-summary.json)与[复放审计](../../.local/offline-training/p7-p2-ablation/p2-struct-150m/eval-summon-audit.json)。
- **无目标卷轴 panic（同一提交）。** 150M 首次续训完成第 25 轮和 3,077,779 个新增采样步后，在第 26 轮 rollout 的 `scroll.rs:1180` 对空目标的 `Option` 执行 `unwrap()`。`camp.rs` 收紧 Chill 等需要有效 Astral 的施法规则，`battle/scroll.rs` 让结算跳过已经失去目标的效果并保留其余施法响应。触发时具体卷轴和调用路径未记录。正式续训用原始 Fixed 30M 档重启，失败尝试的日志和指标另存。见[首次尝试日志](../../.local/offline-training/p7-p2-ablation/archive/p2-struct-150m-attempt1-scroll-panic/run.log)。
- **300M 合法行动点退还组合。** `best` 的 `final` 种子 `10000000000184` 在 B10 触发重复召唤审计，`Martyrdom` 施放 120 次，同回合及动作计数器的最长连续重复为 95 次。`Dreamcatcher` 允许反复使用需付费的 `Martyrdom`，后者按损失生命获得 Revenge，`Icicles` 可消耗 Revenge 恢复移动并退还行动点。复放记录到两个目标格交替、Revenge 和合法掩码变化，战斗在 128 动作上限截断，该局仍计入分母。两档共 54 局截断全部复放，只有这个候选。见 [300M 复放审计](../../.local/offline-training/p7-p2-ablation/p2-struct-300m/eval-summon-audit.json)。

## 3. 负结果与失败实验完整复盘（含已删错误运行与轻量化归档）

### 3.1 Qwen4-35B 文本先验三阶段消融

| 30M 方案 | `best` /512 | `last` /512 | 诊断与产物状态 |
|---|---:|---:|---|
| 旧版 `concat` | 38 | 41 | 历史交接记录的熵低点为 `0.179`，KL 峰值为 `5.72`。`p2-struct-qwen4-30m` 已删。 |
| 未缩放 `gated` | 81 | 72 | 独立门控减轻了拼接干扰。历史诊断中 `LayerNorm(256)` 的输出模长约 `15.8`，与结构先验有尺度差。`p2-struct-qwen4-gated-30m` 已删。 |
| `1/sqrt(d)` 缩放 `gated` | 90 | 56 | `d=256` 时缩放为 `0.0625`。最佳档 `dev2`/`final` 为 44/46，末档为 19/37。结果已轻量化归档。 |
| Fixed 无文本对照 | — | 96 | `last` 的 `dev2`/`final` 为 45/51。 |

提交 `8b103bb` 将各实体族的文本投影和结构投影解耦，文本残差使用零初始化的 `tanh(gate)`、归一化后缩放和独立学习率组。缩放档末期四族 `tanh(gate)` 依次为 `+0.0107`（job）、`−0.0162`（upgrade）、`+0.0049`（scroll）、`+0.0221`（summon），多数门控绝对值在约 1%–2%，scroll 约 0.5%。归一化缩放后的未门控模长约 `0.987`，实际注入模长占结构分支约 `0.47%–1.38%`。三阶段作为不同实现的诊断记录，当前主线选用无文本检查点。前两组原始汇总随早前清理删除，胜数与训练诊断援引历史交接（#25、#26、#30、#104）。见[缩放档汇总](../../.local/offline-training/p7-p2-ablation/archive/p2-struct-qwen4-gated-scaled-30m/eval-512-summary.json)。

### 3.2 搜索→纯 DL 蒸馏消融

1. **离线正向 KL ExIt。** 冻结 300M `best` 的搜索教师在 4,096 局新种子战役中收集了 913,388 条决策，共 16 个压缩 NPZ 分片。小规模 PoC 在 `dev2` 选出 `anchor-lr3e5` 第 3 个 epoch，纯贪心 `126/256` 对起点 `119/256`，配对 `p=0.4944`，留出集未评估。全量 6L 组在 `dev2` 选第 1 个 epoch，`dev2` 124、`final` 129，合并 **253/512（49.41%）**，起点为 256/512（50.00%）。旧简化 Loop-3 全量组交接值为 **48.44%**，`p2-loop3-exit-v1` 已删。6L PoC、全量组结果和可复用数据均已归档。见[数据清单](../../.local/offline-training/p7-p2-ablation/archive/exit-search-data-v1/manifest.json)、[PoC 摘要](../../.local/offline-training/p7-p2-ablation/archive/p2-struct-exit-v1/poc-summary.json)与[全量 6L 摘要](../../.local/offline-training/p7-p2-ablation/archive/p2-struct-exit-full-v1/eval-512-greedy-summary.json)。
2. **在线解析反向 KL OPD 初版。** 学生执行自己的动作，使用正在更新的同一个模型作为搜索先验和 critic。未 bootstrap 的整局 MC 回报令同期记录的 `value_mse` 处于约 `0.83–0.95`，伴随共享骨干和教师 critic 一起更新，搜索目标也随之漂移。纯贪心 `dev2` 从 **135/256 → 117/256**。当时诊断为 MC value 更新污染了教师，同时低搜索预算放大了目标噪声。此重跑前版本已删，数字取自交接记录 #100–#101。
3. **冻结教师后的在线解析反向 KL OPD。** 以退火 `best` 的冻结副本作搜索教师（锁定 32-sim 评估为 **83.59%**）。学生仍执行自己的动作，训练在合法动作上精确求和计算 `KL(学生 ∥ 教师)`，对搜索增量限幅，关闭 value 和营地 PPO 损失。第 0、3、6 轮纯贪心 `dev2` 为 **135 → 121 → 120/256**，第 6 轮触发预定停止阈值，512 局评估未运行。这个结果与 AlphaDefect §2–3 的定性观察一致，决策时搜索可以明显改善动作选择，而对应的蒸馏实验未能把收益转移到贪心策略。见[冻结教师指标](../../.local/offline-training/p7-p2-ablation/archive/p2-struct-anneal-opd/best.pt.metrics.jsonl)和 [AlphaDefect 搜索与蒸馏](../../AlphaDefect-Public/docs/10_search_ensembles_distillation.md#2-what-search-buys-at-decision-time)。

### 3.3 6L 平面网络的五项触顶诊断

以下五项用于判断这条训练配方是否进入平台期。

1. **贪心通关率。** 退火 `best` 和 `last` 均为 **51.17%**，相对起点 50.00% 多赢 6 局。
2. **留出复核。** 退火两档 `final` 为 127 和 135，均低于起点的 137。第 1 节给出同种子配对检验。
3. **训练 rollout。** 首末各 50 个更新的采样胜率从 **39.43% 升到 47.22%**，逐渐接近贪心评估；采样局与固定评估局的对照口径不同。
4. **价值误差与更新幅度。** 相同两个窗口的 `value_mse` 为 **0.11449 → 0.11601**（约 `0.115` 的平台），熵 `0.62716 → 0.46027`，平均 `approx_kl` 为 `0.01225 → 0.01310`。熵下降和训练胜率改善未伴随价值误差下降。
5. **同一权重的搜索增益。** 退火 `best` 加 32 sims 后多赢 166 局（+32.42 个百分点），显示短程动作顺序和局部后果仍有可观的推理空间。6L 平台是这一组检查点与训练配方的经验诊断。

见[退火训练窗口和配对比较](../../.local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/eval-512-summary.json)与[搜索缩放汇总](../../.local/offline-training/p7-p2-ablation/p2-struct-anneal-100m-search/eval-512-search-scaling-summary.json)。

### 3.4 简化 Loop-3 的 `+3.0` 势垒与 Inkling-2-Mini 续训

已删除的 `p2-loop3-ppo-150m` 在新增 `62.3M` 步时将 `value_mse` 降到 `0.094`，交接记录同时记载 `+3.0` 深度偏置使 Pass 0 仍占 `68.8%` 聚合权重。来源为旧运行交接（#104），原始指标已随旧目录删除。

替换结构为 **Inkling-2-Mini** 的 `Prelude(L0) → Core(L1..L4 × 3) → Coda(L5)`，共 14 个有效层。每次 Core 从同一 Prelude 状态起步，`LoopMessageBank` 保留上一遍的块状态，`MessageController` 以零初始化的 `gain` / `forget` 控制跨遍消息。归档时 `p2-inkling-loop3-ppo-150m` 在物理 GPU 0 续训中。第 46 轮，`gain_weight` / `forget_weight` 的平均 L2 范数分别达到 **0.844 / 0.939**，这是控制器权重范数。初始编译 BF16 贪心 `dev2` 为 140/256，平面起点为 135/256。启动审计在同状态回放中定位到编译 BF16 的动作差异（#93–#94）；最终 512 局结果待续训结束后评估。见[续训指标](../../.local/offline-training/p7-p2-ablation/p2-inkling-loop3-ppo-150m/best.pt.metrics.jsonl)。

## 4. 神经网络树搜索 0/32/64/128-sim 缩放实测

固定退火 `best` 策略网络，使用同一批预注册种子。从 300M 搜索的 `dev2` 校准冻结候选数 `k=4`、门控阈值 `tau=0.90`、`min_visits=4`、`strength=0.06` 和 `battle` critic，预算从 32 加到 64、128。0 sims 是历史贪心回放。见 [300M 搜索配置](../../.local/offline-training/p7-p2-ablation/p2-struct-300m-search/eval-512-search-summary.json)和[退火搜索缩放摘要](../../.local/offline-training/p7-p2-ablation/p2-struct-anneal-100m-search/eval-512-search-scaling-summary.json)。

| Sims | `dev2` /256 | `final` /256 | 合并 /512 | 通过 B1–B11 | B12 条件胜率 | 每次 sim 模拟动作 | 平摊 ms/决策 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 135 | 127 | 262（51.17%） | 332/512 | 262/332（78.92%） | — | 0.157 |
| 32 | 212 | 216 | 428（83.59%） | 492/512 | 428/492（86.99%） | 2.638 | 2.575 |
| 64 | 223 | 221 | 444（86.72%） | 495/512 | 444/495（89.70%） | 3.211 | 5.739 |
| 128 | 230 | 229 | 459（89.65%） | 502/512 | 459/502（91.43%） | 3.777 | 12.967 |

128 sims 的实测胜率为 89.65%，达到或超过 90% 仍待验证。约 3.8 步指每次模拟平均执行的动作数。128 vs 32 sims 的合并配对精确 `p=0.0002444`，64 vs 32 为 `p=0.07637`。贪心耗时来自 GPU 0、96 workers，包含启动。搜索耗时来自 GPU 1、12 workers，排除建图。各预算的免费召唤循环候选均为 0。见[搜索缩放摘要](../../.local/offline-training/p7-p2-ablation/p2-struct-anneal-100m-search/eval-512-search-scaling-summary.json)。

## 5. 目录与轻量化归档清单

路径相对 `.local/offline-training/p7-p2-ablation/`。主线训练目录保留全部权重和日志，继续使用原路径。搜索目录保留评估与审计产物。体积是归档时的 `du -sh` 快照，运行中的 Inkling 目录会继续增长。

| 主线目录 | 归档后 |
|---|---:|
| `p2-struct-30m/` | 165M |
| `p2-struct-150m/` | 167M（原 330M） |
| `p2-struct-300m/` | 167M |
| `p2-struct-300m-search/` | 656K |
| `p2-struct-anneal-100m/` | 166M |
| `p2-struct-anneal-100m-search/` | 264K |
| `p2-inkling-loop3-ppo-150m/` | 114M |
| `archive/` | 105M |

| `archive/` 子目录 | 归档前 → 后 | 保留内容 |
|---|---:|---|
| `p2-struct-qwen4-gated-scaled-30m/` | 166M → 1008K | 训练日志、指标、评估 JSON、逐种子结果、召唤审计。 |
| `p2-struct-exit-v1/` | 83M → 88K | 两个 PoC 子试验、选档摘要、训练及评估产物。 |
| `p2-struct-exit-full-v1/` | 28M → 124K | 全量 6L 训练日志、评估摘要和逐种子结果。 |
| `p2-struct-anneal-opd/` | 163M → 24K | 冻结教师重跑的日志与 JSONL 指标。 |
| `p2-struct-150m-attempt1-scroll-panic/` | 164M → 56K | 原 `p2-struct-150m/attempt1-scroll-panic/` 中的日志与指标。 |
| `exit-search-data-v1/` | 104M → 104M | 完整 manifest、16 个原始压缩分片及校验记录。 |

五个训练归档合计删除 **10 个 `*.pt`**，释放已分配空间 **629,637,120 字节**（约 600.47 MiB），这些文件的逻辑长度合计 629,612,150 字节。扣除新建 `archive/` 目录占用的 4,096 字节，实验目录净减少 **629,633,024 字节**。归档前后已核对其余文件的 inode 和长度。保留的摘要和日志仍含运行时原路径，查找移位产物时使用上表对应的归档目录。
