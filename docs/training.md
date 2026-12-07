# Training design

The all-unlocked Legend 12 environment passed simulator v1 acceptance on
December 7, 2026. The PPO, imitation and search results below are historical
baselines from earlier experiments. The next experiments use `legend-full`
ABI v6. See [simulator validation](validation.md).

## Current baseline

On-policy masked PPO with direct Rust transitions. A small policy scores actor/destination pairs and end-turn separately; the critic reads the same encoded observation. The alternate `attention` encoder applies two width-64 attention blocks to a public context token and unit tokens. Neither receives the seed or the RNG state. Single-battle experiments used one training seed, 409,600 transitions, 128 slots, and 512 evaluation episodes. Results are within-fixture only; the scenario, roster and board are not held out.

| Fixture | Random legal | MLP greedy | MLP sampled | Attention greedy | Attention sampled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple Arena | 151/512 | 476/512 | 444/512 | Not run | Not run |
| Fire Waves | 82/512 | 512/512 | 480/512 | 512/512 | 509/512 |

On a second set of 512 environment seeds starting at `1099511635968`, the reloaded Fire Waves attention checkpoint won 512 greedy and 512 sampled games; random won 95. Its training loop took 113.0 s versus 20.6 s for the Fire Waves MLP at the same budget. The single training seed and saturated greedy scores do not establish architecture superiority.

## Two-battle experiment

`camp-arena` starts with 43 XP, claims the first victory, offers original level-two upgrades filtered to the three implemented effects, and equips one for the second encounter. It conditions the offer seed on having two supported options. The second encounter is independently seeded and either Simple Arena or Fire Waves. The policy has a separate masked camp head and an actor/destination battle head; both share state features and a critic. Reward is +1 for winning both battles, -1 for a defeat, and 0 for the camp choice or a time limit. This is a curriculum, not the original campaign.

Two training seeds, 409,600 transitions each; same 512 held-out environment seeds starting at `1099511635968`. The three greedy-battle columns use the same checkpoint and battle action rule, changing only how the upgrade is picked.

| Training seed | Learned camp | Random camp | Always prioritize Acolyte | Sample both heads |
| --- | ---: | ---: | ---: | ---: |
| 17 | 419/512 | 394/512 | 419/512 | 430/512 |
| 29 | 372/512 | 267/512 | 372/512 | 420/512 |

Uniform random in both phases won 74/512 on this seed range. Against randomized camp choices the paired counts were 25/0 and 105/0 (learned-only wins / baseline-only wins). Both greedy heads picked the Acolyte option every time, exactly matching the simple heuristic. This shows that the loop trains and that upgrades affect outcomes, **not** that the model learned a context-dependent improvement over that heuristic. The two independently trained battle policies showed different sensitivity to the upgrade.

```sh
python python/train_ppo.py --scenario camp-arena --seed 17
python python/train_ppo.py --scenario camp-arena --seed 29 --eval-seed 1099511635968 \
  --out .local/models/camp-arena-ppo-seed29.pt
python python/train_ppo.py --checkpoint .local/models/camp-arena-ppo.pt --eval-seed 1099511635968
```

## Legend battle search and policy

A paired depth ablation uses 256 development seeds starting at `4398046511104`, with a fixed Templar/Acolyte/Gladiator team, Acolyte captain, and the same camp heuristic, tactical score and root chance sampling. The one-step policy selects the best average score immediately after an action. The two-step policy evaluates a follow-up decision for the four best root candidates. Both resample future chance outcomes inside the lookahead. The tactical score accounts for HP, surviving units, a few buffs, remaining scrolls and turn count. It only evaluates the current encounter.

| Battle policy | Cleared ≥1 | Cleared ≥5 | Furthest clear | Truncated | Cleared all 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-step greedy | 184 | 16 | 8 | 4 | 0 |
| Two-step tactical search | 211 | 74 | 10 | 5 | 0 |

Two-step search cleared more encounters on 149 seeds, the same number on 72, and fewer on 35. On `4398046511279`, it went six fights further. Godot opening replays verify that the one-step action `15` deals 7 damage total across the Manticore and Ooze. The two-step branch starts with action `19` for the same total and moves the Ooze into range of action `43`. The Ooze reaches 1 HP after the Acolyte's follow-up. The six-fight comparison comes from Rust.

The `entity` encoder conditions each champion's board token and battle logits on their basic skill, summons, equipped upgrades and captain slot. Its camp head scores the offered entities and scroll replacements. With the same 199,808 imitation decisions, two passes through the data and training seed 17, greedy evaluation on the above 256 development seeds cleared the first encounter on 32 seeds with `mlp` and 60 with `entity`. The entity checkpoint reproduced its results when reloaded. Both models cleared zero full campaigns. This is a single-seed comparison at a fixed data and epoch budget. The two-step teacher itself cleared zero in 2,048 training episodes, reaching 11 victories in three of them.

```sh
cargo build --release --locked
target/release/legend-baseline --one-step 256 4398046511104 8
target/release/legend-baseline 256 4398046511104 8
target/release/legend-baseline 2048 35184372088832 8 .local/legend-teacher-v3.jsonl
python python/train_legend_imitation.py .local/legend-teacher-v3.jsonl --epochs 2 --threads 6 --architecture entity --out .local/models/legend-entity.pt
```

## What to transfer from chess

Checked December 6, 2026. Stockfish's [official release](https://stockfishchess.org/blog/2026/stockfish-19/) was Stockfish 19 (September 5, 2026), with SFNNv16 NNUE. In the latest final archive that was verified, [TCEC S29](https://github.com/TCEC-Chess/tcecgames/releases/tag/S29-final), the [100-game PGN](https://raw.githubusercontent.com/TCEC-Chess/tcecgames/S29-final/master-archive/TCEC_Season_29_-_Superfinal.pgn) totals Stockfish 59, Reckless 41. That is a specific tournament result, not a universal engine ranking or confirmation of a later event. Leela's [network page](https://lczero.org/play/networks/) lists BT4-it332 as the competition submission; its [network schema](https://github.com/LeelaChessZero/lc0/blob/master/proto/net.proto) specifies attention policy and WDL value formats. Leela is the more direct reference for a trainable policy/value model; use Stockfish as the reference for CPU inference and engine profiling, not for two-player minimax here.

AlphaDefect's local `ARCHITECTURE.md` and `game-v0.114.0/python/sts2rl/model.py` give a closer example of masked PPO, policy/value scoring for both decision phases, and information-set search evaluated separately. The simulator does not depend on AlphaDefect and neither project shares game logic.

## Next implementation steps

1. **Battle model.** Learn a candidate scorer over legal `(unit, ability, destination/target)` actions. Add contextual board and unit tokens; include public enemy intent, terrain, buffs and cooldowns as their rules are reconstructed. Win/loss is the initial objective; use separate value targets for long-horizon run return, remaining HP or XP rather than claiming a shaped reward is equivalent.
2. **Camp head.** Score upgrade and summon offers and scroll keep/replace actions from the `legend-full` mask. Condition scores on the roster, equipment and upcoming encounter information exposed to the player. Track the documented upgrade approximations when interpreting results. Evaluate the camp head with a frozen battle policy and paired seeds against fixed-priority and tactical baselines. Hold out maps and rosters as well as seeds before comparing models. See [Legend upgrade effects](validation.md#legend-upgrade-effects).
3. **Search teacher.** After rules and observations stabilize, compare a fixed-node-budget stochastic lookahead against the same checkpoint without search. Use the Rust transition model and explicit random outcomes or sampled states consistent with the public observation. Do not clone the live hidden PRNG into the planner: that supplies future outcomes. Use [Gumbel policy improvement](https://openreview.net/forum?id=bERaNdoegnO) as a low-budget candidate-allocation reference and [Stochastic MuZero](https://openreview.net/forum?id=X6D9bAHhBQ1) for the distinction between decision and chance nodes; a learned dynamics model is not required when the relevant Rust transitions are known.
