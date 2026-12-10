# Harness 架构提案（待批准）

对照 OpenAI *Harness engineering: leveraging Codex in an agent-first world* 与
Anthropic *Harness design for long-running applications*，为 AttackAstra 设计。

> 状态：**提案，未执行**。批准后按 §7 顺序落地。

---

## 1. 设计前提

本项目的 agent 失败模式（本次会话实际发生，全部有据可查）：

| 失败模式 | 实例 | 对应原则 |
|---|---|---|
| 自我评分虚高 | 把 `dev2 30→36`（恰好等于基线）说成"价值驱动有效" | Anthropic：生成/评估分离 |
| 静默无效实验 | 实验 B 设 `epochs=32`，但 `kl_limit` 提前 break，只跑 830 步 | OpenAI：机械强制检查 |
| 中间 commit 不可编译 | 快照桥的 `mod snap;` 声明被拆到后来的 commit | OpenAI：机械强制检查 |
| 状态不可查询 | 从 `run.log` 肉眼看，训练器自报指标当结论 | OpenAI：Application legibility |
| 单文件规范膨胀 | `AGENTS.md` 63 行，含 4 个事故案例 | OpenAI：渐进式披露 |
| 资源盲区 | sglang 占 GPU1 80 GB 三天未察觉 | OpenAI：环境可读性 |

结论：**文档规范本身已经存在，缺的是机械执行与评估独立性。**

---

## 2. 目录结构

```text
repo/
├── AGENTS.md                      # ≤80 行：地图 + 一键命令 + 铁律 + 索引
├── init.sh                        # 环境一键拉起（env check + build + 自检）
│
├── docs/
│   ├── ARCHITECTURE.md            # 域划分、依赖方向、数据信任边界
│   ├── plans/
│   │   ├── active/<slug>.md       # 进行中的计划，含验收判据
│   │   └── completed/<slug>.md    # 归档，保留判据与结论
│   ├── incidents/<date>-<slug>.md # 每个事故一页，AGENTS.md 只留索引
│   ├── mod-tutor/                 # 已有，保留
│   └── offline-training/          # 已有，保留
│
├── .agent/
│   ├── tasks.json                 # 结构化任务清单（唯一事实来源）
│   ├── progress.txt               # 极简交接日志（追加，不改历史）
│   └── experiments/               # 实验登记与产物引用
│       ├── registry.json          # 所有实验的索引与状态
│       └── <id>/
│           ├── spec.json          # 跑前写死：假设/单变量/通过判据
│           ├── start.json         # commit + dirty + config + 数据摘要
│           ├── metrics.jsonl      # 追加式训练指标（训练器自报，辅助）
│           └── eval.json          # 独立评测器输出（唯一结论依据）
│
└── tools/
    ├── check_experiment.py        # 跑前机械检查（拦无效实验）
    ├── check_harness.py           # 仓库一致性检查（CI 可跑）
    └── eval_verdict.py            # 只读 eval.json，按 spec 判 pass/fail
```

**关键区别**：`metrics.jsonl`（训练器自报）与 `eval.json`（独立评测）**物理分开**。
结论只能引用 `eval.json`。

---

## 3. 四层强制机制

### L1 铁律（AGENTS.md，≤80 行）

只放不可协商的：

1. 任何结果必须能追到可构建的 commit
2. 一个实验只改一个变量
3. 结论只能来自 `eval.json`
4. 不得覆盖他人构建目录
5. 交接前必须更新 `.agent/progress.txt` 与 `tasks.json`

事故案例移到 `docs/incidents/`，AGENTS.md 只留一行索引。

### L2 机械检查（`tools/check_experiment.py`）

在**任何训练启动前**执行，失败即拒绝：

| 检查 | 能拦住的实例 |
|---|---|
| `git status` 干净（或显式 `--allow-dirty` 并在 spec 记录 diff） | 本次多次脏树启动 |
| `commit` 可被 `git cat-file -e` 解析 | 伪造/失效 hash |
| `spec.json` 的 `single_variable` 与基线 spec 的 diff 恰为 1 项 | 我三次"边改损失边改步数" |
| **参数相容性**：`epochs > 2` 且 `kl_limit` 为默认值 → 拒绝并提示"会提前 break" | **实验 B 白跑 12 分钟** |
| **预估步数 ≥ 阈值**（例如 5,000） | 830 步的实验本不该被当成"验证" |
| GPU 显存预检（所需 ≤ 可用） | sglang 占 80 GB 的盲区 |
| 输出目录不存在或空 | 防止覆盖历史结果 |

检查失败时**输出修复指令**（OpenAI 的 "remediation right back to the agent"），不是只报错。

### L3 评估分离

- **生成者**（主 agent）：写代码、跑实验、产出 `metrics.jsonl`
- **评估者**（只读 subagent）：只读 `eval.json` + `spec.json`，按事先写死的 `pass_criteria` 判定

评估者**不得读取**生成者的解读文字。输出仅：

```json
{"experiment":"dagger-battleppo-v1","verdict":"tie",
 "evidence":{"dev2":36,"baseline":36,"pass_criteria":">=40"},
 "note":"reached baseline, did not exceed it"}
```

`tie` 是必要选项——上次的 "36 vs 36" 若走这个流程，不会被说成"有效"。

### L4 环境可读性（`init.sh` + 自检）

`init.sh` 做四件事：

1. 打印 GPU 表格（含占用进程），**明确标出被占用的卡**
2. 校验 native 库存在且含所需符号，打印 sha256
3. Python 依赖自检（`torch`/`onnxruntime` 版本）
4. 一次性 build 与冒烟测试，失败即退出

目的：新会话不需要摸索，也不会再出现"不知道 GPU1 被占"的情况。

---

## 4. tasks.json 的 schema

```json
{
  "version": 1,
  "tasks": [
    {
      "id": "dagger-scale-1",
      "title": "Scale DAgger to >=200k optimizer steps",
      "status": "planned",
      "owner": "generator",
      "depends_on": ["harness-l3"],
      "acceptance": {
        "metric": "dev2_256",
        "baseline": 135,
        "pass": ">=145",
        "fail": "<=130"
      },
      "artifacts": [".agent/experiments/dagger-scale-v1"]
    }
  ]
}
```

要点：
- `status` 是二元可判定的（`planned` / `running` / `passed` / `failed` / `abandoned`）
- `acceptance` **必须在 `status=planned` 时写死**，`running` 之后不得修改
- 无 `acceptance` 的任务不允许进入 `running`

---

## 5. progress.txt 的格式

追加式，每条 3–5 行，**不改历史**：

```text
[2026-12-10T10:20Z] commit=e74dfdf
did: battle PPO term + on_policy guard; 11 tests pass
left: 830 steps is too few to conclude anything; kl_limit blocks scaling
next: harness L2 check first, then decide batch size
```

上下文重置后，新会话读最后 3 条即可恢复。

---

## 6. 与现有资产的关系

**保留不动**：
- `docs/mod-tutor/`、`docs/offline-training/`（已有内容迁入索引，不重写）
- `docs/validation.md`、`docs/implementation-plan.md`
- `AGENTS.md` 里 Model Policy 一节（Mod 用 DeepSeek、其他用 GPT-Sol）

**迁移**：
- `AGENTS.md` 的 Provenance Policy 与 4 个事故 → `docs/incidents/` 各一页 + 一行索引
- 实验日志的结论 → 保持原处，但新增实验必须走 `.agent/experiments/`

**新增**：`init.sh`、`tools/{check_experiment,check_harness,eval_verdict}.py`、`.agent/*`

---

## 7. 执行顺序（分批，每批可单独验收）

| 批次 | 内容 | 验收 | 预计 |
|---|---|---|---|
| **1** | `AGENTS.md` 精简 + `docs/incidents/` 迁移 + `docs/ARCHITECTURE.md` | AGENTS.md ≤80 行；每页事故可独立打开；无内容丢失 | 1 h |
| **2** | `tools/check_experiment.py` + `tasks.json` schema | 用实验 B 的参数复现，检查必须拒绝并给出修复指令 | 1.5 h |
| **3** | `init.sh` + `tools/check_harness.py` | 新会话执行 `./init.sh` 能打印 GPU/库/依赖并跑通冒烟 | 1 h |
| **4** | `tools/eval_verdict.py` + 评估者流程 | 用 `dagger-battleppo-v1` 的历史数据回放，判定必须是 `tie` 而非 `pass` | 1 h |

第 2 批是核心——它直接防止"白跑"与"多变量"。

---

## 8. 不做什么

- 不引入新的训练框架或实验管理平台（MLflow 等）；用文件 + 脚本，可读可 diff
- 不重写已有文档内容；只做索引与迁移
- 不为 Mod 侧单独建 harness（它已有 CONTRACT.md 与 verify.sh，只需接上 tasks.json）
- 不在本提案阶段修改任何训练代码

---

## 9. 需要你确认的三点

1. `.agent/` 用点号前缀（隐藏目录），还是用 `harness/`（更显眼）？
2. 第 2 批的"预估步数阈值"定多少？（我建议 5,000；低于此不称"验证"）
3. 评估者 subagent 是否强制每实验都用，还是只在"要下结论"时启用？
