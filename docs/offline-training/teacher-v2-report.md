# Legend 12 教师 v2：模型局外 + 深搜索局内

日期 2026-12-08（America/Los_Angeles）。工作目录 `~/Disk/AIAgent/AttackAstra`，neon 分支，起点
提交 `1ea992f`，本轮教师改动尚未提交。环境为全解锁 Legend 12、随机合法阵容、从选队长开始、
局内与局外都由教师决策；12 战制，败局与截断都计入分母。

## 结论

在**预登记的 256 个全新留出战役**（`12000000000000`–`12000000000255`，与既有 train/dev/dev2/
acceptance/final 清单无交集）上，冻结配置通关 **136 局**：

| 指标 | 数值 |
| --- | ---: |
| 通关数 / 启动数 | **136 / 256** |
| 通关率 | **53.13%** |
| Wilson 95% 区间 | **47.01% – 59.15%** |
| 截断（计入分母） | 6（2.34%） |
| 首战通过 | 254 / 256（99.22%） |
| 平均清关数 | 9.77 / 12 |
| 决策数 | 65,467 |
| 搜索展开（模拟 step） | 2,656,461,419（约 2.66B） |
| 256 局评测墙钟 | 496.8 s（8 workers + 模型局外 GPU） |

目标为至少 128/256。实际 136，超过目标 8 局；95% 区间下界 47.0%，点估计高于 50%。

## 两个起点与基线（同一批 256 个开发种子）

开发集为 `dev`（`4398046511104`–`+255`），所有候选使用同一战役/单战动作上限
（512 决策 / 128 战斗动作，`eval_legend_model.py` 默认），同一评测循环、同一配对种子。

| 起点 | 局外 | 局内 | 通关 | 首战 | 总清关 | 截断 | 秒 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| P0 深搜索教师 | Rust 规则 | deep 3/24/8 | 64 | 249 | 1,843 | 10 | 104 |
| 模型局外 + 深搜索 | 第 910 轮模型 | deep 3/24/8 | 91 | 250 | 1,978 | 9 | 140 |
| 模型局外 + 深搜索（课程组局外头） | 课程组模型 | deep 3/24/8 | 101 | 248 | 2,109 | 7 | 148 |

纯教师基线复现了 P0 报告的 64/256（25.0%）。第 910 轮模型局外头把开发集通关率抬到 35.5%，
说明队长/营地决策是第一个瓶颈；局内深搜索仍是第二个瓶颈。

## 改进路径（开发集 256）

| 候选 | 局外 | 局内配置（边界/宽/样本/步） | 回退 | 通关 | 首战 | 总清关 | 截断 | 秒 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| P0 教师 | 规则 | 3/24/8/24k | 64 | 64 | 249 | 1,843 | 10 | 104 |
| 基线混合 | 第 910 轮 | 3/24/8/24k | 64 | 91 | 250 | 1,978 | 9 | 140 |
| 课程局外 | 课程组 | 3/24/8/24k | 64 | 101 | 248 | 2,109 | 7 | 148 |
| deep2 | 第 910 轮 | 4/32/12/48k | 64 | 116 | 253 | 2,283 | 5 | 329 |
| deep2 | 课程组 | 4/32/12/48k | 64 | 119 | 252 | 2,328 | 6 | 334 |
| deep2 | 课程组 | 4/32/12/48k | 48 | 115 | 253 | 2,264 | 8 | 313 |
| deep2 | 课程组 | 4/32/12/48k | 32 | 113 | 253 | 2,246 | 6 | 300 |
| deep2 + one-step | 课程组 | 4/32/12/48k | 64 | 121 | 252 | 2,338 | 6 | 328 |
| deep3 | 第 910 轮 | 5/40/16/96k | 64 | 128 | 256 | 2,328 | 7 | 633 |
| deep3 | 课程组 | 5/40/16/96k | 64 | 127 | 255 | 2,359 | 7 | 665 |
| deep3 + one-step | 第 910 轮 | 5/40/16/96k | 64 | 126 | 256 | 2,329 | 7 | 648 |
| deep3x | 课程组 | 5/40/24/128k | 64 | 134 | 254 | 2,397 | 7 | 920 |
| **deep4** | **课程组** | **4/40/16/64k** | **64** | **134** | **255** | **2,457** | **5** | **494** |
| deep4 + one-step | 课程组 | 4/40/16/64k | 64 | 133 | 255 | 2,456 | 5 | 497 |
| deep4，256 动作上限 | 课程组 | 4/40/16/64k | 64 | 134 | 255 | 2,457 | 5 | 502 |

- 战斗搜索是主要增益来源：deep→deep2→deep3/deep4 在开发集上把通关从 91 抬到 134
  （+43）。把回退阈值从 64 降到 48/32 无增益；在 128 动作上限下把回退推到 128 会让搜索
  拖长战斗，截断从 5% 暴涨到 28%，通关跌到 57，已放弃。回合上限 128 与 256 在开发集上结果
  相同（91/91、116/116、134/134），因此验收沿用 128。
- 局外头：课程组检查点（`legend-ppo-gpu-battle-campaign.pt`，PPO 课程组第 890 轮最佳）在
  deep/deep2 上比第 910 轮直接组检查点高 3–10 局；deep3 上低 1 局（在噪声内）。综合更强的
  搜索配置，本轮采用课程组局外头。
- `deep3x`（5 边界/24 样本）与 `deep4`（4 边界/16 样本）同为 134；选 `deep4`，搜索成本约为
  前者的一半。

## 逐关瓶颈

开发集 256 局（冻结配置）与验收 256 局的逐关到达/损失：

| 阶段 | 开发集到达 | 开发集损失 | 验收到达 | 验收损失 |
| --- | ---: | ---: | ---: | ---: |
| 第 1 战 | 256 | 1 | 256 | 2 |
| 第 2 战 | 255 | 2 | 254 | 3 |
| 第 3 战 | 253 | 18 | 251 | 17 |
| 第 4 战 | 235 | 8 | 234 | 7 |
| 第 5 战 | 227 | 7 | 227 | 5 |
| 第 6 战 | 220 | 12 | 222 | 12 |
| 第 7 战 | 208 | 9 | 210 | 6 |
| 第 8 战 | 199 | 9 | 204 | 5 |
| 第 9 战 | 190 | 9 | 199 | 6 |
| 第 10 战 | 181 | 1 | 193 | 6 |
| 第 11 战 | 180 | 5 | 187 | 3 |
| 第 12 战 | 175 | 41 | 184 | 48 |
| 通关 | 134 | — | 136 | — |

对比基线混合（91 胜）：到达第 3 战 241、第 6 战 181、第 12 战 126，最终战 91/126（72.2%）。
冻结配置把到达第 12 战的数量从 126 提到 175（开发）/184（验收），最终战胜率 76.6%/73.9%。
当前最大瓶颈仍是**最终战**（开发 41 局、验收 48 局输），其次是第 3 战（17–18 局）和第 6 战
（12 局）。截断集中在少数长战斗（5–6 局，2%），已计入分母。

## 冻结配置与复现

- 局外：`.local/models/legend-ppo-gpu-battle-campaign.pt`（PPO 课程组最佳检查点）。
- 局内：Rust 随机束搜索 `deep4`：4 个敌方响应边界、beam 40、16 个独立未来样本、每根决策
  最多 64,000 模拟 step、每回合最多 12 个原子动作；超过 64 个战斗动作后切到两步战术回退。
- 搜索随机流由 `mix_seed(seed, SEARCH_SEED_SALT)` 与决策序号派生，在副本上模拟；真实战役
  RNG 不被搜索消耗。搜索只接触当前公开状态。
- 工程控制：`ASTRA_TEACHER_CONFIG`（`light|standard|deep|deep2|deep3|deep3x|deep4`）、
  `ASTRA_TEACHER_FALLBACK`（默认 64）、`ASTRA_TEACHER_FALLBACK_POLICY`
  （`tactical|one-step`，默认 tactical）；新的
  `astrals_v7_legend_teacher_expansions` 让评测报告精确搜索展开。
- 构建：`cargo build --release --locked --lib --bin legend-teacher`（Python 通过
  `target/release/libastrals_sim.so` 调用同一实现）。
- 预登记：[`teacher-v2-preregistration.json`](teacher-v2-preregistration.json)，SHA-256
  `e7326c4b927ba63df0335112956d72ff93bd7040f5759837fc03364d676fcd40`；种子清单在验收运行
  前生成，冻结配置字段在选档后补全。

验收命令：

```sh
export CUDA_VISIBLE_DEVICES=GPU-be84f373-8086-e1bd-3cee-d094e1afbfc2
export PYTHONPATH=python
ASTRA_TEACHER_CONFIG=deep4 ASTRA_TEACHER_FALLBACK=64 \
  .venv/bin/python python/eval_legend_model.py \
  --checkpoint .local/models/legend-ppo-gpu-battle-campaign.pt \
  --mode teacher-battle --device cuda:0 \
  --preregistration docs/offline-training/teacher-v2-preregistration.json \
  --split acceptance-v2 --episodes 256 --batch-size 64 --workers 8 --threads 4 \
  --out docs/offline-training/teacher-v2-acceptance.json \
  --rows .local/offline-training/teacher-v2-acceptance-rows.jsonl
```

开发集同一命令把 `--split acceptance-v2` 换成 `--split dev`，输出改为
`.local/offline-training/teacher-v2-eval/<name>.json`。

## 交付物

- 冻结配置的逐局结果：`.local/offline-training/teacher-v2-acceptance-rows.jsonl`（256 行，
  `seed/result/cleared/decisions/truncated`），SHA-256
  `346a33661922f031f4a8b3a6a0ebf5b3a272007aed70203c04adb1f51a19fe27`。
- 汇总：[`teacher-v2-acceptance.json`](teacher-v2-acceptance.json)，SHA-256
  `42c5bc607b31276264d99aede95503c76a7a14dcc766129aba14e5207524369f`。
- 开发集候选：`.local/offline-training/teacher-v2-eval/*.json`（每个候选含逐局行文件）。
- 代码：`src/legend/deep_search.rs`（deep2/deep3/deep3x/deep4）、
  `src/legend/campaign.rs`（教师 plan 与搜索计数）、`src/legend/teacher.rs`（可配置回退）、
  `src/ffi/legend.rs`、`python/astrals.py`、`python/eval_legend_model.py`。

## 限制

- 开发集 16 个候选中取最大，存在赢家诅咒；136/256 的验收是独立估计，点估计 53.1%、区间下界
  47.0%。若要求 95% 区间下界也高于 50%，本轮尚未达到（需要 144 局）。
- 教师是混合体：局外使用学习模型（PPO 检查点），不是纯搜索。目标允许以该混合为起点；若要求
  纯 Rust 教师，最强仍是 P0 的 64/256（deep，256 动作上限）。
- 搜索成本按每次战斗决策的展开统计，不含队长选择的两步战术首战评估；与 P0 报告口径一致。
  2.66B 展开、497 s 为 8 workers + GPU 局外推理的实测；P0 的 51.7 s 是 96 workers 的原生
  运行，墙钟不可直接比较。
- 评测行不含阵容与队长字段；阵容由种子确定，逐局种子已交付，可在需要时重放提取。
- 开发集上 128 与 256 动作上限结果相同只在 3 组候选上核对；验收沿用 128。
- 本轮实际墙钟约 56 分钟（04:25–05:21），16 个开发候选与 1 次验收，CPU 预算未用尽。
