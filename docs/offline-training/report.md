# Legend 12 深搜索教师与离线训练报告

工作目录 `~/Disk/AIAgent/AttackAstra`，起点 `920c64c`。本报告只记录实际运行结果；未跑或未达标
的项目单列。数据契约见 [`data-contract.md`](data-contract.md)，教师验收见
[`acceptance-report.md`](acceptance-report.md)。

**2026-12-08 后续训练决定**：PPO 只采用完整战役采样，使用 dev2 选定的第 910 轮直接战役检查点
`.local/models/legend-ppo-gpu-campaign.pt` 作为续训起点。下文的两种路线是已完成的对照记录。
续训命令和 DSH 目标见 [交接文档](../dsh-offline-training-handoff.md#p4-直接战役-ppo)。

## P0 深搜索教师

### 实现

- `src/legend/deep_search.rs`：按完整回合扩展的随机束搜索。根节点沿真实合法动作扩展
  （基础技能、卷轴、召唤、结束回合）；结束回合触发真实敌方响应，响应后的状态作为回合边界；
  最多继续 3 个敌方响应边界。每个候选使用独立的未来随机样本；候选分数为跨样本均值，终局
  胜负权重高于启发式。
- `src/legend/teacher.rs`：随机组队后从选队长开始；队长用首战浅层 rollout 比较；营地规则
  按卷轴静态强度净值、召唤/升级首个合法报价行动；单战超过 64 个动作回退到两步战术策略，
  256 个动作硬截断。
- 随机组队 API：`LegendCampaign::full_unlock_random_roster`；`BattleTeacher` 支持
  `Deep/OneStep/Tactical` 三种对照；`LegendBatch::full_unlock_random` 与 ABI v7 FFI
  暴露同一协议给 Python 评测。

### 验收

预登记 256 局见 [`preregistration.json`](preregistration.json)。冻结配置（3 边界 / 24 宽 /
8 样本 / 24,000 步）在独立留出清单上通关 **74/256 = 28.9%**，Wilson 95% 区间
**23.70%–34.74%**，截断 9 局计入分母。最终评测清单 `final` 上教师通关 **59/256 = 23.0%**，
截断 6。

| 配置 | 通关 | 截断 | 搜索模拟 step |
| --- | ---: | ---: | ---: |
| 一步贪心 | 0/256 | 10 | 0 |
| 两步战术 | 7/256 | 7 | 0 |
| 深搜索轻量 | 10/256 | 15 | 6,838,602 |
| 深搜索标准 | 44/256 | 8 | 99,138,968 |
| 深搜索加深（验收） | 74/256 | 9 | 534,051,576 |

## P1 数据

- `tools/legend_collect.rs`：主轨迹 + 胜局关键状态分支；JSONL 分片原子发布；每片带
  manifest；记录种子、阵容、搜索候选、实际动作、下一行引用、终局/截断、战斗与整局标签。
- 训练集：`train` 前缀 512 局，102,652 条决策，137 局通关（26.8%），截断 12。
- 分支：4,119 条，来自 137 个胜局，823 个根状态；323 个根同时出现胜负分支；
  41% 的根存在与原动作不同的结算。
- 验证：`tools/legend_replay.rs` 重放 32 个训练分片（128 局）和 16 个 dev2 分片
  （64 局），观测、合法动作、首条队长动作、下一行链接、终局标记与分支根动作全部一致。
- 数据指纹：`34fe1cbf...`（训练集，见 [`data.json`](data.json)）。

## P2 双头 Transformer

- `python/entity_v2.py`：共享 pre-norm Transformer encoder；d_model=128 / 4 层 / 4 头 /
  FFN 384 / GELU。全局、31 格子、3 英雄、卷轴/召唤/升级/报价 token；格子注意力带相对
  坐标偏置；局内与局外候选头散射回 `[B,592]`；共享价值头输出通关 logit、未来清关回归和
  单战胜负 logit。
- 参数 1,305,321（正式 128/4），冒烟 64/2 为 279,593。
- 31 个单元测试通过（形状、混合阶段、掩码、梯度路由、检查点 ABI/schema 校验）。
- 检查点携带模型配置、ABI v6、feature schema 和训练数据 manifest 摘要。

## P3 离线训练与评测

日期 2026-12-08。两组都从 `.local/models/legend-bc.pt` 出发。该检查点是先前从零训练的
硬标签 BC，已训练 5 个 epoch（`legend-bc.pt.metrics.jsonl`），`training.soft_labels.enabled=false`。
续训固定：全部 102,652 条主轨迹决策、1 epoch、batch 256、AdamW `3e-4`、weight decay `0.01`、
seed 17，dev2 只用预登记清单前 64 个种子。两组唯一差别是 `--branch-weight`。

运行时间（同一批 48 个分片）：

```sh
PYTHONPATH=python .local/torch-venv/bin/python python/train_offline.py \
  --data '.local/offline-training/train-v1/shard-*.jsonl' \
  --data '.local/offline-training/dev2-v1/shard-*.jsonl' \
  --val-split dev2 --rollout-episodes 64 --epochs 1 --threads 12 \
  --init .local/models/legend-bc.pt --branch-weight 0 \
  --out .local/models/legend-bc-hard-1ep.pt
```

分支组命令相同，`--branch-weight 0.1 --out .local/models/legend-bc-branch-codex.pt`。

### 固定数据对照

| 组 | 检查点 | 分支权重 | 训练损失 | 验证损失 | 验证命中率 | 训练秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 epoch 起点 | `legend-bc.pt` | 0 | — | 1.5036 | 0.4404 | 710 |
| 硬标签对照 | `legend-bc-hard-1ep.pt` | 0 | 1.4173 | **1.5955** | **0.4468** | 193.3 |
| 分支排序 | `legend-bc-branch-codex.pt` | 0.1 | 1.5029 | 1.6024 | 0.4447 | 273.3 |

分支排序实际使用 **323 个根、1,622 个动作对**（检查点
`training.branch_preferences = {weight: 0.1, eligible_roots: 323, pairs: 1622}`；每轮排序损失
0.7594）。配对规则同 `python/branch_supervision.py`：同根、同 `horizon`、同续跑策略、
同 `paired_sample` 的胜/负动作才配对，未结算、重复和冲突标签剔除，先在根内平均再按局内/
局外归约。两组数据 manifest 摘要一致（`fe459ae5…`），起点权重也一致
（`init_manifest_digest` 均为 `fe459ae5…`）。

### 配对评测

同一组 64 个 dev2 种子（`6000000000000`–`6000000000063`，预登记顺序前 64 个），同一评估
进程、同一命令行（`--episodes 64 --split dev2 --batch-size 64 --workers 8 --threads 4`）。
`teacher` 使用冻结的深搜索配置，`teacher-outside` 让教师打局外、模型打局内，
`teacher-battle` 让教师打局内、模型打局外，`model` 全模型。

| 组 | 首战通过 | 通关 | 总清关 | 截断 | 决策数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全教师 | **64/64** | **15/64** | 468 | 2 | 12,694 |
| BC 硬标签 全模型 | 13/64 | 0/64 | 14 | 2 | 1,642 |
| BC 硬标签 教师局外 + 模型局内 | 8/64 | 0/64 | 9 | 6 | 1,935 |
| BC 硬标签 模型局外 + 教师局内 | 64/64 | 16/64 | 475 | 2 | 13,300 |
| BC 分支排序 全模型 | 10/64 | 0/64 | 11 | 4 | 1,775 |
| BC 分支排序 教师局外 + 模型局内 | 9/64 | 0/64 | 9 | 7 | 2,076 |
| BC 分支排序 模型局外 + 教师局内 | 64/64 | 18/64 | 503 | 2 | 13,866 |

逐局配对（对照 vs 分支）首战翻盘 9:6（对照独赢 9 局，分支独赢 6 局），平均清关差
`-0.047`（sd 0.575）。两个模型对教师都没有独赢局，教师独有胜局各 15 局。

### 结论

- 纯硬标签对照在离线损失、首战通过（13 vs 10）和总清关（14 vs 11）上都略好；分支排序在
  `0.1` 权重下的开发集信号为负，配对差异未达显著，本轮不采纳为默认热启动。
- 局内冷启动是主因：模型打局内时首战只有 8–9/64；而模型打局外、教师打局内时有 16–18/64，
  高于全教师 15/64。局外头没有明显拖后腿，后续 PPO 优先训练局内。
- 共同起点选 `legend-bc-hard-1ep.pt`（按通关数、总清关、截断、离线损失依次选档）。

### 限制

- 64 个开发种子的配对差异分辨率有限（首战 ±3 局已在噪声内），分支权重只测了 `0.1`。
- 本轮两组墙钟差 80.0 秒（193.3 vs 273.3），但硬标签那轮与 PPO 并发、两组都比 5-epoch
  基线单轮均值高 36%/92%，排序项微基准只解释约 19–31 秒，因此该差值不作因果归因。
- 4,119 条原始分支中有 412 条完全重复（同根、同动作、同结果，仅 `branch_id` 不同），有效
  唯一动作标签 3,707 条；根与动作对计数不受影响。
- `train_offline.py` 的 dev rollout 与四组评测都用贪心策略；采样策略未在此表评估。

## P4 AlphaDefect 式在线 PPO

### 协议与算力

- 算法参考 `AlphaDefect-Public@51b6ccb`。更新规则按 P4.2：`γ=1`、局内/局外 `λ=0.95`、PPO
  clip `0.2`、每批最多 2 轮、近似 KL 超过 `0.03` 停止本批、`0.5×value MSE`、熵系数
  `0.01/0.05`、Adam `eps=1e-5`、`lr=3e-4`、梯度裁剪 `1.0`。局内逐步 GAE 与局外决策链
  `gae_macro` 分段语义见 `python/train_legend_ppo.py`。
- 所有 PPO 训练使用物理 GPU 1：
  `CUDA_VISIBLE_DEVICES=GPU-be84f373-8086-e1bd-3cee-d094e1afbfc2`，解释器
  `.venv/bin/python`（Python 3.13.9，torch 2.11.0+cu128），`--device cuda:0`；设备为
  NVIDIA RTX PRO 6000 Blackwell Workstation Edition。该卡上另有一个约 80 GB 的既有进程，
  本轮进程约 3 GB，实测利用率 11–21%，耗时按实测记录。
- 共同起点 `.local/models/legend-bc-hard-1ep.pt`。128 个并行环境槽，minibatch 256，
  `--segment-steps 64`，动作上限 512 决策 / 128 战斗动作，清关奖励 `0.1`，胜利 `+1` /
  失败 `-1`，seed 17。开发集固定 dev2 前 64 个种子，每 10 轮贪心评估，选档键为
  `(整局通关数, 总清关数, -截断数)`；独立 final 为 256 个留出种子。

### 实验组与预算

| 组 / 阶段 | 初始化 | 轮次 | 实采决策 | 记录耗时 | 墙钟 | 最佳轮次（步数） | 检查点 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 直接战役 | BC | **1000** | **4,809,688** | 4,641.4 s | 77m24s | 910（4,362,061） | `.local/models/legend-ppo-gpu-campaign.pt` |
| 课程·单战 | BC | **100** | **190,447** | 177.3 s | 3m10s | 10（19,241） | `.local/models/legend-ppo-gpu-battle.pt` |
| 课程·战役 | 单战最佳 | **900** | **4,103,380** | 4,049.6 s | 67m32s | 890（4,052,142） | `.local/models/legend-ppo-gpu-battle-campaign.pt` |
| 课程合计 | — | **1000** | **4,293,827** | 4,226.9 s | 70m42s | — | — |

课程组两段合计 1000 轮，达到轮次上限；整段实采 4,293,827 条决策，为直接组 4,809,688 的
**89.3%**。战役阶段预算 4,619,241 未用尽：1000 轮上限先触发（课程战役平均 4,559 决策/轮，
直接组平均 4,810）。按实际被选中的最佳检查点计，直接组 4,362,061、课程组 4,242,589
（单战 190,447 + 战役 4,052,142），对齐 **97.3%**。两组都从同一 BC 权重和 seed 17 出发，
开发集与 final 种子相同。

### 开发集四组诊断（dev2 前 64 个种子，同一 GPU 评测）

| 检查点 | 诊断 | 首战通过 | 通关 | 总清关 | 截断 | 决策 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| — | 全教师 | 64/64 | 15/64 | 468 | 2 | 12,694 |
| BC 热启动 | 全模型 | 13/64 | 0/64 | 14 | 2 | 1,642 |
| BC 热启动 | 教师局外 + 模型局内 | 8/64 | 0/64 | 9 | 6 | 1,935 |
| BC 热启动 | 模型局外 + 教师局内 | 64/64 | 15/64 | 479 | 2 | 13,305 |
| 单战练习 | 全模型 | 22/64 | 0/64 | 32 | 1 | 1,797 |
| 单战练习 | 教师局外 + 模型局内 | 21/64 | 0/64 | 26 | 1 | 1,652 |
| 单战练习 | 模型局外 + 教师局内 | 64/64 | 15/64 | 475 | 3 | 13,334 |
| 直接战役 PPO | 全模型 | **46/64** | 0/64 | **92** | 2 | 3,226 |
| 直接战役 PPO | 教师局外 + 模型局内 | **43/64** | 0/64 | 69 | 1 | 2,640 |
| 直接战役 PPO | 模型局外 + 教师局内 | 63/64 | **19/64** | 501 | 2 | 14,184 |
| 课程 PPO | 全模型 | 44/64 | 0/64 | 83 | 0 | 2,823 |
| 课程 PPO | 教师局外 + 模型局内 | 38/64 | 0/64 | 67 | 0 | 2,433 |
| 课程 PPO | 模型局外 + 教师局内 | 64/64 | **25/64** | **595** | 0 | 15,376 |

- 直接组把全模型首战从 13/64 提到 46/64，总清关 14→92；教师局外+模型局内从 8/64 提到
  43/64，说明增益主要来自局内头。模型局外+教师局内同时从 15/64 升到 19/64，局外头没有退化。
- 课程组的局内增益略低（全模型 44/64，教师局外 38/64），但局外头最强（教师局内 25/64、
  595 清关）；两组全模型都还没有整局通关。
- BC 与 PPO 行都在 GPU 上用同一评测脚本复跑（教师行沿用 P3 的同一批 64 个种子；教师模式
  不涉及模型设备）。BC 的 GPU 行与 P3 的 CPU 结果相差 ≤1 胜 / ≤4 清关，属贪心动作的设备数值差异。

### 选档与独立 final

按 `(通关数, 总清关, -截断)` 选档：直接组 `(0, 92, -2)` 优于课程组 `(0, 83, 0)`，冻结直接组
检查点 `.local/models/legend-ppo-gpu-campaign.pt`（最佳轮 910）在 256 个 final 种子上评测。

| 诊断 | 首战通过 | 通关 | 总清关 | 截断 | 决策 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全教师 | 251/256 | **59/256（23.0%）** | 1,801 | 7 | 48,367 |
| 全模型（冻结） | 165/256（64.5%） | 0/256 | 326 | 3 | 11,450 |
| 教师局外 + 模型局内 | 140/256 | 0/256 | 229 | 2 | 9,254 |
| 模型局外 + 教师局内 | 253/256 | **97/256（37.9%）** | 2,129 | 3 | 56,569 |

- final 上冻结模型首战 64.5%（dev 同一检查点 71.9%，BC 为 20.3%）；但整局通关仍为 0，卡在
  局内后段。模型局外+教师局内的 37.9% 高于全教师 23.0%，说明局外头是当前最强项，局内头是瓶颈。
- 教师 final 的通关数与 P0 验收一致（59/256、1,801 清关）；截断 7 vs 验收报告的 6，差异来自
  评测循环的 128 动作上限。

关键比率（final 256）：冻结全模型首战 **165/256 = 64.5%**、平均清关 1.27、通关 **0%**、
截断 **3/256 = 1.2%**；全教师首战 98.0%、平均清关 7.03、通关 23.0%、截断 2.7%；模型局外+
教师局内首战 98.8%、平均清关 8.32、通关 37.9%、截断 1.2%。开发集上直接组全模型首战 71.9%、
平均清关 1.44、截断 3.1%；课程组 68.8%、1.30、0%。

### 复现命令

```sh
export CUDA_VISIBLE_DEVICES=GPU-be84f373-8086-e1bd-3cee-d094e1afbfc2
export PYTHONPATH=python
PY=.venv/bin/python

# 1) 直接战役组，1000 轮
$PY python/train_legend_ppo.py --init .local/models/legend-bc-hard-1ep.pt \
  --out .local/models/legend-ppo-gpu-campaign.pt --iterations 1000 \
  --batch-size 128 --threads 8 --workers 8 --eval-every 10 --eval-episodes 64 \
  --device cuda:0

# 2) 课程组·单战练习，100 轮（前缀重放 + 当前策略出招）
$PY python/train_legend_ppo.py --init .local/models/legend-bc-hard-1ep.pt \
  --out .local/models/legend-ppo-gpu-battle.pt --iterations 100 \
  --battle-data '.local/offline-training/train-v1/shard-*.jsonl' \
  --batch-size 128 --threads 8 --workers 8 --eval-every 10 --eval-episodes 64 \
  --device cuda:0

# 3) 课程组·战役，900 轮 / 4,619,241 决策预算（与单战合计 1000 轮）
$PY python/train_legend_ppo.py --init .local/models/legend-ppo-gpu-battle.pt \
  --out .local/models/legend-ppo-gpu-battle-campaign.pt --iterations 900 \
  --max-sampled-steps 4619241 \
  --batch-size 128 --threads 8 --workers 8 --eval-every 10 --eval-episodes 64 \
  --device cuda:0

# 3b) 交接文档 P4.6 的 100 轮补充组
$PY python/train_legend_ppo.py --init .local/models/legend-bc-hard-1ep.pt \
  --out .local/models/legend-ppo-gpu-campaign-100.pt --iterations 100 \
  --batch-size 128 --threads 8 --workers 8 --eval-every 10 --eval-episodes 64 \
  --device cuda:0
$PY python/train_legend_ppo.py --init .local/models/legend-ppo-gpu-battle.pt \
  --out .local/models/legend-ppo-gpu-battle-campaign-100.pt --iterations 90 \
  --max-sampled-steps 439392 \
  --batch-size 128 --threads 8 --workers 8 --eval-every 10 --eval-episodes 64 \
  --device cuda:0

# 4) 四组诊断（dev2 前 64 个种子）；final 用 --split final --episodes 256
$PY python/eval_legend_model.py --checkpoint <ckpt> --mode <model|teacher-outside|teacher-battle> \
  --device cuda:0 --preregistration docs/offline-training/preregistration.json \
  --split dev2 --episodes 64 --batch-size 64 --workers 8 --threads 4 \
  --out .local/offline-training/p4-eval/<name>.json --rows .local/offline-training/p4-eval/<name>.rows.jsonl
```

`tools/legend_ppo_experiments.sh` 封装了上述三个阶段；四组诊断的原始 JSON/行数据在
`.local/offline-training/p4-eval/` 与 `p4-final/`。本次为等预算对照新增了
`--max-sampled-steps`，`eval_legend_model.py` 增加了 `--device`（默认 `cpu`）。

### 交接文档 P4.6 的 100 轮预算（补充对照）

交接文档 P4.6 写“每条 PPO 对照路线最多 100 轮、先练单战再转战役的课程组两段合计最多 100 轮”，
本轮目标文本要求直接组 1000 轮、课程组合计最多 1000 轮。两处不一致；主结果按目标文本执行
（上两节），这里按交接文档的 100 轮预算补跑同一套对照。

| 组 / 阶段 | 轮次 | 实采决策 | 记录耗时 | 墙钟 | 最佳轮次（步数） | 检查点 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 直接战役 | 100 | 458,633 | 422.0 s | 7m04s | 40（115,595） | `.local/models/legend-ppo-gpu-campaign-100.pt` |
| 课程·单战 | 10 | 19,241 | 25.9 s | — | 10（19,241） | `.local/models/legend-ppo-gpu-battle.pt` |
| 课程·战役 | 90 | 288,166 | 286.2 s | 4m49s | 90（288,166） | `.local/models/legend-ppo-gpu-battle-campaign-100.pt` |
| 课程合计 | 100 | 307,407 | 312.1 s | 约 5m | — | — |

单战阶段复用同一 seed/配置的单战运行第 10 轮检查点（前 10 轮记录 25.9 s、19,241 决策），
没有重新采样。课程合计为直接组的 **67.0%**；战役阶段预算 439,392 未用尽，90 轮上限先触发。

开发集四组（同 64 个种子）：

| 检查点 | 诊断 | 首战通过 | 通关 | 总清关 | 截断 |
| --- | --- | ---: | ---: | ---: | ---: |
| — | 全教师 | 64/64 | 15/64 | 468 | 2 |
| 直接 100 轮 | 全模型 | 26/64 | 0/64 | 42 | 2 |
| 直接 100 轮 | 教师局外 + 模型局内 | 22/64 | 0/64 | 29 | 1 |
| 直接 100 轮 | 模型局外 + 教师局内 | 63/64 | 11/64 | 436 | 2 |
| 课程 100 轮 | 全模型 | 36/64 | 0/64 | 51 | 0 |
| 课程 100 轮 | 教师局外 + 模型局内 | 32/64 | 0/64 | 41 | 0 |
| 课程 100 轮 | 模型局外 + 教师局内 | 64/64 | 15/64 | 478 | 2 |

按选档键课程组 `(0, 51, 0)` 优于直接组 `(0, 42, -2)`，冻结课程检查点。final 256：

| 诊断 | 首战通过 | 通关 | 总清关 | 截断 | 决策 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全教师 | 251/256 | **59/256（23.0%）** | 1,801 | 7 | 48,367 |
| 全模型（冻结 100 轮课程） | 122/256（47.7%） | 0/256 | 192 | 0 | 8,044 |
| 教师局外 + 模型局内 | 100/256 | 0/256 | 154 | 0 | 7,306 |
| 模型局外 + 教师局内 | 252/256 | **74/256（28.9%）** | 1,956 | 10 | 52,927 |

在更小的在线预算下，100 轮课程组的首战通过（47.7%）低于 1000 轮主结果（64.5%），但明显高于
BC 热启动；整局通关仍为 0。模型局外+教师局内 74/256 仍高于全教师 59/256。

### 限制

- 课程组在 1000 轮上限内实采 4,293,827 决策，为直接组的 89.3%；若按决策完全对齐，需要约
  1113 轮，超出两段合计 1000 轮的硬上限。比较按实际消耗报告。
- 选档与四组诊断都用 64 个开发种子；冻结检查点是开发集最佳轮，dev 数值有选择偏差，final
  才是独立估计。final 只有全模型一轮冻结评测，没有在 final 上再选档。
- 双轨 GAE 与 AlphaDefect 有一处语义差异：截断且后继为战斗状态时，最后一条局外行的优势
  被置 `NaN` 丢弃，参考实现的 `gae_macro` 仍训练该行；本环境原生截断标志不置位，但动作上限
  截断会出现，每批受影响约 0–2 行。
- PPO 奖励按 P4 简化为清关 `0.1` + 终局 `±1`，未复刻 AlphaDefect 的稠密 shaping；value 头
  为零初始化标量，critic 在切换单战/战役时重置。
- 100 轮补充组同样由轮次上限先于决策预算触发：课程合计 307,407，为直接 100 轮 458,633 的
  67.0%；两套预算都按实际消耗报告，未在检查点之外补采样。
- GPU 1 与另一进程共享；墙钟包含该争用，且 final/诊断评测与训练共用同一张卡。
