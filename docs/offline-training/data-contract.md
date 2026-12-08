# Legend 12 离线数据契约 v1

本文件固定 P1 的 JSONL 格式。Rust 采集器与 Python 训练/校验脚本以本文件为准；格式版本为
`legend-offline-v1`，ABI 为 `v6`（448 个 `int16` 观测字段、592 个动作 ID）。

## 文件与记录

每个分片是一个 UTF-8 JSONL 文件，第一行是 `manifest`，随后是若干 `episode`、`decision`
和 `branch` 记录。记录之间没有顺序依赖，但同一 `episode_id` 的 `decision.index` 唯一且
连续。分片原子发布：写入 `*.tmp` 后重命名。

```json
{"type":"manifest","format":"legend-offline-v1","abi":"v6","obs_fields":448,
 "action_count":592,"engine_commit":"920c64c","created_unix":0,
 "split":"train","collector":"legend-data","search":{...},"episodes":256}
```

### episode

```json
{"type":"episode","episode_id":"train-000000","campaign_seed":2000000000000,
 "team_seed":123,"search_seed":456,"split":"train",
 "roster":["TEMPLAR_JOB","ACOLYTE_JOB","GLADIATOR_JOB"],"leader":1,
 "result":"victory|defeat|truncated","cleared":12,"decisions":180,
 "battle_actions":42,"search_expansions":1234567,"elapsed_s":1.2,
 "config":{"boundaries":3,"beam_width":24,"samples":8,"max_steps":24000},
 "fallback_battle_actions":64,"max_battle_actions":256}
```

- `cleared` 是已结算的清关数，0–12。`truncated` 计入教师分母。
- 环境先按合法角色槽位随机抽三名英雄；`leader` 是第一条策略决策的结果。
- `team_seed`、`search_seed` 由 `campaign_seed` 独立派生并记录。

### decision

```json
{"type":"decision","episode_id":"train-000000","index":0,
 "phase":"draft|camp|battle","battle_id":0,
 "obs":[448 个整数],"legal":[95,96,97],"action":96,
 "next":1,"terminated":false,"truncated":false,
 "reward":0,"campaign_reward":0,
 "cleared_before":0,"future_clear":12,
 "battle_result":null,"campaign_result":"victory",
 "search":{"depth":2,"expansions":8000,"truncated":false,
   "samples":8,"budget":24000,"best_score":1000,
   "candidates":[{"action":96,"score":1000,"samples":8,"boundaries":3},
                  {"action":95,"score":120,"samples":8,"boundaries":2}]}}
```

- `battle_id` 在战斗决策上是 0–11 的全局战斗序号；`draft` 和 `camp` 决策固定为 `0`。
  `battle_result` 只出现在 `phase="battle"` 的行，营地与选队长行为 `null`。
- `next` 指向同一分片内同 `episode_id` 的下一条决策；终局或截断为 `-1`，此时该行保留
  最后已观察状态。加载器用下一条决策的 `obs`/`legal` 作为 `next_obs`/`next_legal`。
- `future_clear = 最终 cleared - cleared_before`，只在整局结束后回填；截断局按实际
  已结算数量计算，`truncated=true`。
- `battle_result` 是该 `battle_id` 战斗的实际结果 `"win"`/`"loss"`/`"truncated"`，
  同一战斗的每条决策都带同一标签；`campaign_result` 是整局结果。
- `campaign_reward` 只在最后一行给 `+1`（通关）、`-1`（失败）或 `0`（截断）。
- `search` 只出现在有搜索的战斗决策。`candidates` 至少保留根最优 6 个候选；
  `best_score` 是所选动作的跨样本均值分数。分数只用于同一决策内的比较。

### branch

```json
{"type":"branch","branch_id":"train-000000-b0001",
 "root_episode_id":"train-000000","root_decision_index":37,
 "root_phase":"battle|camp|draft","root_battle_id":8,
 "split":"train","action":153,"is_original":false,
 "continuation":"tactical|deep-light","paired_sample":3,
 "horizon":"battle|campaign","steps":12,
 "outcome":"win|loss|truncated","cleared_final":9,
 "cleared_delta":1,"reward":0,"root_roster":[...],"root_leader":1}
```

- 分支从源战役的关键状态恢复后执行一个替代动作，再用登记好的续跑策略推进。
- `outcome` 是分支自己观察到的结算；源战役的通关标签只属于源轨迹。
- 所有分支继承源战役的 `split`；根状态和所有分支必须留在同一划分。

## 划分与种子

- `train`、`dev`、`acceptance`、`final` 的种子清单在
  [`preregistration.json`](preregistration.json) 中预先登记。
- 同一根战役的所有分支进入同一划分。
- 教师验收只统计 `acceptance` 清单中的独立主轨迹；模型最终评测用 `final` 清单。
- 训练批次按独立战役和根状态采样，不能只按行打乱。

## 标签规则

- 只有真实终局给 `campaign_result`；截断不给通关标签。
- 单战胜负只来自已结算战斗。`truncated` 战斗省略胜负标签。
- 决策行记录动作前的观测。末行缺少真实后继时，`next_valid=false`，保留动作监督并屏蔽非终止的转移目标。
- 分支排序使用相同根、评估范围、续跑策略和配对随机样本的实际胜负标签。分支步数可以不同。
- `future_clear` 只在整局结束后由实际清关数回填；截断局仍给已实现部分。
- 搜索软标签只使用同一决策内比较过的候选；温度、分数尺度和样本数随记录保存。
- 近似搜索分数与分支实际回报分开保存，不能互相替代。
