# P5 训练流程试跑

2026-12-08，在 `neon` 分支使用 Rust Release 库与项目 `.venv`，从直接战役 PPO 第 910 轮检查点开始，完成教师采集、学生状态标注、监督训练和一轮战役 PPO。两批采集数据均按实际动作完整回放，核对每步合法掩码、观测与最终结局。教师示范另外通过了冻结教师逐步动作对照。

| 项目 | 物理 GPU 1 | CPU |
| --- | ---: | ---: |
| 教师战役数 / 决策数 | 4 / 1,229 | 4 / 1,059 |
| 学生战役数 / 决策数 | 8 / 300 | 8 / 305 |
| 首战分歧标签 / 常规标签 | 51 / 24 | 51 / 24 |
| 配对未来样本 | 8 | 8 |
| 对照组各自监督行数 / 更新数 | 64 / 2 | 64 / 2 |
| 混合组实际使用的学生状态标签 | 16 | 16 |
| PPO 新采战役数 / 决策数 / 更新数 | 2 / 33 / 4 | 2 / 39 / 4 |

GPU 上从 `opd.pt` 启动 PPO 时，33 条决策中有 31 条局内、2 条局外，`excluded_rows=0`。每组开发评估只使用 `dev2` 的前两个种子。监督选档保留原始学生，PPO 选档保留第 0 轮，实际更新记在第 1 轮指标中。CPU 和 GPU 的部分贪心动作不同，逐步复核应使用与采集相同的设备和批量配置。

GPU 原始报告与 PPO 逐轮指标在 `.local/offline-training/p5-smoke-20261208/gpu1/fit/report.json` 和 `.local/offline-training/p5-smoke-20261208/gpu1/ppo-smoke.pt.metrics.jsonl`。同目录有采集与核对日志。CPU 对应产物在 `p5-smoke-20261208/cpu`。正式预算见 [DSH 交接文档](../dsh-offline-training-handoff.md#p5-教师-v2-示范与学生状态纠错)。

## GPU 1 复现命令

从项目根目录在 Bash 中执行。此处 PPO 用 `--segment-steps 0` 验证完整战役轨迹可以直接更新双轨 GAE。正式续训可沿用 P4 的营地分段设置。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=GPU-be84f373-8086-e1bd-3cee-d094e1afbfc2
export PYTHONPATH=python
PY=.venv/bin/python
P5_SMOKE=$(mktemp -d /tmp/legend-p5-gpu.XXXXXX)
printf 'smoke directory %s\n' "$P5_SMOKE"
cargo build --release --locked --lib

"$PY" -u python/legend_p5.py collect demo --episodes 4 --out "$P5_SMOKE/demo" \
  --device cuda:0 --slots 4 --workers 4 --threads 1 | tee "$P5_SMOKE/demo.log"
"$PY" -u python/legend_p5.py check --data "$P5_SMOKE/demo" --teacher-parity \
  --device cuda:0 --slots 4 --workers 4 --threads 1 | tee "$P5_SMOKE/check.log"
"$PY" -u python/legend_p5.py collect opd --opd-scope legacy --episodes 8 --out "$P5_SMOKE/opd" \
  --device cuda:0 --slots 4 --workers 4 --threads 1 | tee "$P5_SMOKE/opd.log"
"$PY" -u python/legend_p5.py check --data "$P5_SMOKE/opd" --workers 4 | tee -a "$P5_SMOKE/check.log"
"$PY" -u python/legend_p5.py fit --demo "$P5_SMOKE/demo" --opd "$P5_SMOKE/opd" \
  --out "$P5_SMOKE/fit" --demo-episodes 4 --opd-episodes 8 --rows 64 \
  --correction-labels 12 --regular-labels 4 --dev-episodes 2 --minibatch 32 \
  --device cuda:0 --slots 4 --workers 4 --threads 1 | tee "$P5_SMOKE/fit.log"
"$PY" -u python/train_legend_ppo.py --init "$P5_SMOKE/fit/opd.pt" --out "$P5_SMOKE/ppo-smoke.pt" \
  --device cuda:0 --iterations 1 --batch-size 2 --segment-steps 0 --minibatch 32 \
  --workers 2 --threads 1 --eval-every 1 --eval-episodes 2 --dev-split dev2 \
  | tee "$P5_SMOKE/ppo-smoke.log"
```
