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

## 3. 已移除的不可追溯实验

本会话早期有一批实验（ExIt/Qwen4 文本先验、OPD、Loop-3 PPO、AttnRes 蒸馏的三次尝试）
在产生时没有对应的可构建 commit，`target/` 与 `.local/` 又都在 gitignore 中，因此其结果无法复核，
已连同权重一并删除，不再引用。现行要求见仓库根目录 `AGENTS.md` 的 Experiment Provenance Policy：
每条结果都必须绑定 commit hash、干净/脏标记、配置与数据 manifest 摘要。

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

路径相对 `.local/offline-training/p7-p2-ablation/`。主线训练目录保留全部权重和日志，继续使用原路径。搜索目录保留评估与审计产物。体积是归档时的 `du -sh` 快照，

| 主线目录 | 归档后 |
|---|---:|
| `p2-struct-30m/` | 165M |
| `p2-struct-150m/` | 167M（原 330M） |
| `p2-struct-300m/` | 167M |
| `p2-struct-300m-search/` | 656K |
| `p2-struct-anneal-100m/` | 166M |
| `p2-struct-anneal-100m-search/` | 264K |
| `archive/` | 104M |

| `archive/` 子目录 | 归档前 → 后 | 保留内容 |
|---|---:|---|
| `p2-struct-150m-attempt1-scroll-panic/` | 164M → 56K | 原 `p2-struct-150m/attempt1-scroll-panic/` 中的日志与指标。 |
| `exit-search-data-v1/` | 104M → 104M | 完整 manifest、16 个原始压缩分片及校验记录。 |

历史归档合计删除 **10 个 `*.pt`**，释放已分配空间 **629,637,120 字节**（约 600.47 MiB），这些文件的逻辑长度合计 629,612,150 字节。扣除新建 `archive/` 目录占用的 4,096 字节，实验目录净减少 **629,633,024 字节**。归档前后已核对其余文件的 inode 和长度。保留的摘要和日志仍含运行时原路径，查找移位产物时使用上表对应的归档目录。
