# Attack of the Astrals 模拟器交接

> **历史交接 · 2026-12-07 已完成。** DSH `#251ff013` 已通过模拟器 v1 验收。下文保留开工时的基线和任务。当前验收结果与后续训练设计见 [validation.md](validation.md) 和 [training.md](training.md)。

本轮接续 DSH `#251ff013`，补齐 Steam build `27106769` 的全解锁 **Legend 12** 模拟器规则。优先完成营地升级从选择、装备到入战生效的流程，再核对连锁事件和不同阵容的跨区域轨迹。交付范围为纯 CPU、无头 Rust 模拟器，支持 100 个以上并行环境，同轨迹单槽相对 Godot 达到 1,000×。模型设计、训练和策略胜率属于后续阶段。

## 已完成的基线

- Mana Rift 的 Soul 复活后死亡事件传播已修复，既有 51 条复制与卷轴历史回放通过。Last Rites 和 Axe Boomerang 的已复现连锁偏差也已修复。新增复制接复制、满库存、胜利一击入库、嵌套施放的最近卷轴，以及两条跨营地成长回放，详见 [validation.md](validation.md)。
- `legend-full` 接入 78/78 种召唤、84/84 种卷轴、12/12 个队长能力。ABI v6 有 448 个 `i16` 观测和 592 个动作编号。`obs[447]` 是本场最近卷轴，按目录 1-based 编码，`0` 表示无记录。v5 保留前 447 个字段，已在固定战役上逐步核对。
- 本轮起点 `cargo test --locked` 为 64 通过。DSH 此前的格式检查、Clippy、Release、Python 7 项测试、128 槽串并行与选择性重置均通过。同轨迹单槽曾测得 16,096× 和 14,776×，Rust 256 槽和 Python 128 槽也已测过。原始验收日志在 `.local/acceptance/logs/` 和 `.local/lead/accept-20261207T053425-0800/`。

## P0 营地升级实际效果

216 个常规升级已有营地选项和装备入口。目前只有 `PATHOS`、`LAST_RITES`、`AXE_BOOMERANG`、`CONQUEST` 在战斗引擎中有专门的被动效果，另有通用卷轴池及库存替换逻辑。10 个英雄技能替换升级属于剩余待核对或补齐的 212 项。以 `data/legend-camp-catalog.json` 和 `.local/audit/upgrades.tsv` 的 216 条 ID 建立可持续更新的覆盖清单。每条记录原版 `.gd` / `.tres`、生效时机、Rust 入口、回放或仍缺的证据。`.local/audit/findings.md` 可作检索入口，其中的结论以当前 Rust 和后续原版回放为准。

1. **先做三个端到端用例。** `TITANIC_STRENGTH` 验证装备后入战的生命属性。`PEARLESCENT_ARMOR` 用受伤且具有 `REVENGE` 的英雄触发回合开始治疗，同时测无 `REVENGE` 的对照和阈值分支。`SPEAKER_OF_THE_FLAME` 走一次真实营地装备、下一战施放，对照替换前后的合法落点、消耗、实际命中和状态。固定战役会选到 `PEARLESCENT_ARMOR`，需要用定向回放确认它实际生效。
2. **按原版钩子扩充。** 从 `src/legend/camp.rs` 的 `choose_upgrade` / `equip` 和 `src/legend/battle.rs` 的 `LegendBattle::from_party` 追踪装备状态如何进入每场战斗。参考原版 `.local/recovered/src/Ability.gd` 的属性、能力和事件钩子。`.tres` 中存在数值模板的升级需要检查使用模板的脚本和时机。对 10 种技能替换参考 `.local/recovered/content/champions/ChampionPassive_PrimarySkillReplacement.gd`，让动作掩码和实际施放使用同一个已装备技能定义，并实现对应的技能效果。核对已接入的通用卷轴池、赠送、库存替换，与升级特有的被动、事件拦截和额外 XP。
3. **扩充覆盖并逐批验收。** 每批升级提交可触发的 Godot 轨迹和 Rust 回归，覆盖适用的生效条件、叠加或替换、结算和跨关保留。核对局内外观测能区分影响决策的装备升级或有效技能，兼容现有动作编号与 ABI。持续更新覆盖清单，给每个仍无可达回放的分支记录具体缺口。首批三个用例用于建立机制和夹具，216 项的最终交付按清单验收。

## P1 补原版连锁和跨区域回放

- **Soul / Bomb 同一聚合。** 捕获两者在同一个 `MinionActionAggregate` 中死亡，且先后顺序能改变后续目标、HP、死亡链或 XP 的案例。记录原版响应登记与实际分发、事件父子关系及每次响应后的状态。对照 `src/legend/battle/scroll.rs`、`src/legend/battle.rs`，当前相关路径采用固定的 soul→earth→air→bomb 顺序。现有单独触发夹具继续保留，根据原版同批实测决定是否修改。
- **不同阵容跨区域。** 保留现有 Axe Boomerang 和 Last Rites 两条跨营地轨迹，新增至少一条采用不同阵容、队长及成长选择的跨区域轨迹。让新升级与替换技能在后续战斗实际触发，逐步对比合法掩码、单位位置与 HP、状态、事件顺序、卷轴库存、胜负、XP、等级及下场装备。`validation.md` 另记录当前仅有固定 12 场路线，若原版 Legend 12 的分支可达，登记入口及对照证据，避免把固定路线当成路线全集。

## 运行和验收

在 `~/Disk/AIAgent/AttackAstra` 下执行。原版回放使用 `.local/recovered` 和 `.local/godot/Godot_v4.7-stable_linux.x86_64`。REA 证据在 `.local/rea-evidence.json`，记录 ID `ev_c4c444e690969aed946f3c46daf13c29b67f1d9183ade5e3dc428f6e0042460c`。新增抓取参考 `tools/oracle/probe.gd`、`.local/legend-acceptance-v6/collect.py` 和 `tests/legend-growth-oracle.jsonl`。保留原始输出和复现命令，检查 Godot 退出状态、`SCRIPT ERROR`、预期帧数及触发条件。`tools/run-oracle.sh` 改写 recovered 工程的探针并使用共享 `.local/oracle-user`，同一工作目录的 Godot 抓取须串行。Agent Team 可按升级实现、只读规则核对、原版抓取与验收分工，协调共享文件写入。

```bash
cargo fmt --all -- --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo build --release --locked
/opt/anaconda3/envs/RoboDojo/bin/python -m unittest discover -s python -v
mapfile -t campaign_args < tests/legend-full-campaign.args
bash tools/run-oracle.sh legend-full-bench "${campaign_args[@]}"
target/release/astrals legend-campaign-bench 1 1 1000
target/release/astrals legend-campaign-bench 256 8 32
/opt/anaconda3/envs/RoboDojo/bin/python python/bench_batch.py \
    --scenario legend-full --slots 128 --workers 8 --separate-observe
```

固定战役历史基线为 seed `70368744178741`，Templar/Acolyte/Gladiator，Acolyte 队长，12 场、128 个战斗动作、818 XP、6 级、摘要 `3110278213`。原版与 Rust 先校验同轨迹。如修复使轨迹发生变化，用 Godot 证据定位和审核基线差异，再重新计时。各跑至少三次，以 Godot `campaign_seconds` 中位数除以 Rust 单槽每局耗时中位数（`campaign_seconds / campaigns`），另报 Rust 256 槽和 Python 128 槽的吞吐。更新 [validation.md](validation.md) 与对应 README 说明，标注升级与回放覆盖、仍未证实的分支和当前版本实测结果。
