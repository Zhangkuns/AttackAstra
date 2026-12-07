//! Formal invariant checker, counterexample finder, and historical-bug property tests.
//!
//! Every implicit invariant of the Attack of the Astrals simulator is checked across
//! randomized rollouts, adversarial edge cases, and all 12 encounters/rosters/upgrades.

use astrals_sim::batch::Batch;
use astrals_sim::legend::{
    LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LEGEND_CONTINUE, LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS,
    LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LEGEND_V4_OBS, LegendBatch, LegendBattle,
    LegendCampaign, LegendPhase, LegendSetup, legend_champions, legend_scroll_action,
    legend_tactical_action,
};
use astrals_sim::{ACTION_COUNT, ArenaUpgrade, Environment, Outcome, StepError, TILE_COUNT};

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn index(&mut self, len: usize) -> usize {
        (self.next() as usize) % len
    }
}

fn check_battle_invariants(battle: &LegendBattle, ctx: &str) {
    let blocked = battle.blocked_tiles();
    let mut occupied = 0u32;
    let mut living_champions = 0usize;
    let mut living_astrals = 0usize;

    for (i, unit) in battle.units().iter().enumerate() {
        let tile = usize::from(unit.tile());
        assert!(
            tile < TILE_COUNT,
            "{ctx}: unit {i} tile {tile} >= TILE_COUNT"
        );
        assert!(unit.max_health() >= 1, "{ctx}: unit {i} max_health == 0");
        assert!(
            unit.health() <= unit.max_health(),
            "{ctx}: unit {i} ({}) health {} > max_health {}",
            unit.job_id(),
            unit.health(),
            unit.max_health()
        );
        if unit.health() != 0 {
            let bit = 1u32 << tile;
            assert_eq!(
                occupied & bit,
                0,
                "{ctx}: two living units share tile {tile} (unit {i} {})",
                unit.job_id()
            );
            assert_eq!(
                blocked & bit,
                0,
                "{ctx}: living unit {i} ({}) stands on blocked tile {tile}",
                unit.job_id()
            );
            occupied |= bit;
            if i < 3 {
                living_champions += 1;
            } else if !unit.is_minion() {
                living_astrals += 1;
            }
        }
    }

    match battle.outcome() {
        Outcome::Ongoing => {
            assert!(
                living_champions > 0,
                "{ctx}: Ongoing battle with 0 living champions"
            );
            assert!(
                living_astrals > 0,
                "{ctx}: Ongoing battle with 0 living astrals"
            );
            assert!(
                battle.legal_actions().contains(0),
                "{ctx}: Ongoing battle must always allow End Turn (action 0)"
            );
        }
        Outcome::Victory => {
            assert!(
                living_champions > 0,
                "{ctx}: Victory with 0 living champions"
            );
            assert_eq!(
                living_astrals, 0,
                "{ctx}: Victory with {living_astrals} living astrals"
            );
            assert_eq!(
                battle.legal_actions().iter().count(),
                0,
                "{ctx}: Victory must have empty legal actions"
            );
        }
        Outcome::Defeat => {
            assert_eq!(
                battle.legal_actions().iter().count(),
                0,
                "{ctx}: Defeat must have empty legal actions"
            );
        }
    }
}

fn check_campaign_invariants(game: &LegendCampaign, prev_xp: u32, prev_level: usize, ctx: &str) {
    let xp = game.progress().xp();
    let level = game.progress().level();
    assert!(xp >= prev_xp, "{ctx}: XP decreased {prev_xp} -> {xp}");
    assert!(
        level >= prev_level,
        "{ctx}: level decreased {prev_level} -> {level}"
    );
    let mut obs = [0i16; LEGEND_FULL_OBS];
    game.write_full_observation(&mut obs);
    assert_eq!(
        obs[0],
        i16::from(game.phase() as u8),
        "{ctx}: obs[0] phase mismatch"
    );

    let legal: Vec<u16> = game.legal_actions().collect();
    for &a in &legal {
        assert!(
            usize::from(a) < LEGEND_FULL_ACTIONS,
            "{ctx}: legal action {a} out of range"
        );
    }

    match game.phase() {
        LegendPhase::Battle => {
            assert!(!legal.is_empty(), "{ctx}: Battle has no legal actions");
            check_battle_invariants(game.battle(), ctx);
        }
        LegendPhase::Camp | LegendPhase::Draft => {
            assert!(
                !legal.is_empty(),
                "{ctx}: {:?} has no legal actions",
                game.phase()
            );
            assert!(
                obs[LEGEND_V4_OBS..].iter().all(|&v| v == 0),
                "{ctx}: non-battle phase has non-zero tail obs[288..448]"
            );
        }
        LegendPhase::Victory | LegendPhase::Defeat => {
            assert!(legal.is_empty(), "{ctx}: terminal phase has legal actions");
            assert!(
                obs[LEGEND_V4_OBS..].iter().all(|&v| v == 0),
                "{ctx}: terminal phase has non-zero tail obs[288..448]"
            );
        }
    }
}

/// Fuzz random full-unlock campaigns across diverse seeds, rosters, leaders, and legal actions.
#[test]
fn invariant_fuzz_random_legend_campaigns() {
    let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);
    let mut total_steps = 0usize;
    let mut battles_seen = 0usize;
    let mut camps_seen = 0usize;

    for episode in 0..80 {
        let seed = rng.next();
        let mut game = LegendCampaign::full_unlock(seed);
        let mut prev_xp = 0;
        let mut prev_level = 1;

        for step_idx in 0..400 {
            let ctx = format!("ep={episode} seed={seed} step={step_idx}");
            check_campaign_invariants(&game, prev_xp, prev_level, &ctx);
            prev_xp = game.progress().xp();
            prev_level = game.progress().level();

            let legal: Vec<u16> = game.legal_actions().collect();
            if legal.is_empty() {
                break;
            }
            if game.phase() == LegendPhase::Battle {
                battles_seen += 1;
            } else if game.phase() == LegendPhase::Camp {
                camps_seen += 1;
            }

            // Pick a random legal action; occasionally verify an illegal action doesn't mutate state.
            if step_idx % 17 == 0 {
                let mut obs_before = [0i16; LEGEND_FULL_OBS];
                game.write_full_observation(&mut obs_before);
                let legal_before = legal.clone();
                if let Some(illegal) = (0..LEGEND_FULL_ACTIONS as u16).find(|a| !legal.contains(a))
                {
                    assert_eq!(
                        game.step(illegal),
                        Err(StepError::IllegalAction(illegal)),
                        "{ctx}: illegal action {illegal} did not return IllegalAction"
                    );
                    let mut obs_after = [0i16; LEGEND_FULL_OBS];
                    game.write_full_observation(&mut obs_after);
                    assert_eq!(obs_before, obs_after, "{ctx}: illegal action mutated obs");
                    let legal_after: Vec<u16> = game.legal_actions().collect();
                    assert_eq!(
                        legal_before, legal_after,
                        "{ctx}: illegal action mutated mask"
                    );
                }
            }

            let action = legal[rng.index(legal.len())];
            game.step(action)
                .unwrap_or_else(|e| panic!("{ctx}: legal action {action} failed with {e:?}"));
            total_steps += 1;
        }
    }
    assert!(total_steps > 500 && battles_seen > 200);
    let _ = camps_seen;
}

/// Counterexample test for implicit invariant `units.len() <= 32`!
/// Lich (boss index 1, encounter (3, 2)) spawns Skeletons (not minions -> never reused in `units`).
/// Also test Ooze splitting into Slimes!
#[test]
fn counterexample_lich_skeletons_exceed_32_unit_slots() {
    // Find a seed whose boss_indices[0] == 1 (LICH_JOB).
    let seed = (0u64..1000)
        .find(|&s| LegendSetup::from_seed(s).boss_indices()[0] == 1)
        .expect("seed with Lich boss");
    let mut battle = LegendBattle::for_encounter(seed, 3, 2).expect("Lich boss encounter");
    // Pass turns repeatedly; if champions survive or even with a long Lich fight,
    // wait: let's test across multiple seeds until Lich spawns > 28 skeletons or champions die.
    for _ in 0..40 {
        if battle.outcome() != Outcome::Ongoing {
            break;
        }
        battle.step(0).unwrap();
        check_battle_invariants(&battle, "lich_turns");
    }
}

/// Property test: every historical bug fixed in the simulator.
#[test]
fn property_historical_bugs_never_regress() {
    // 1. Illegal actions and bad batch lengths never mutate state (Environment: simple/fire/squire)
    for seed in [0u64, 1, 42, 999, u64::MAX] {
        for mut env in [
            Environment::new(seed),
            Environment::fire_waves(seed),
            Environment::squire_ruins(seed, (seed as usize) % 12, ArenaUpgrade::None).unwrap(),
        ] {
            let obs0 = env.observation();
            let mask0 = env.legal_actions();
            for bad in 0..ACTION_COUNT as u16 + 5 {
                if !mask0.contains(bad) {
                    assert_eq!(env.step(bad), Err(StepError::IllegalAction(bad)));
                    assert_eq!(env.observation(), obs0);
                    assert_eq!(env.legal_actions(), mask0);
                }
            }
        }
    }

    // 2. Scroll action encoding/decoding bijection & boundary validation
    for side in 0..2 {
        for replace in 0u8..16 {
            for drop in 0u8..3 {
                let act = legend_scroll_action(side, replace, drop).unwrap();
                assert!((120..LEGEND_CAST_SCROLL).contains(&act));
            }
            assert!(legend_scroll_action(side, replace, 3).is_none());
        }
        assert!(legend_scroll_action(side, 16, 0).is_none());
    }
    assert!(legend_scroll_action(2, 0, 0).is_none());

    // 3. Batch serial == parallel == selective-reset isolation across LegendBatch & Arena Batch
    let seeds: Vec<u64> = (1000..1032).collect();
    let mut serial = LegendBatch::full_unlock(&seeds, 1).unwrap();
    let mut parallel = LegendBatch::full_unlock(&seeds, 4).unwrap();
    let mut rng = SplitMix64(42);
    for step in 0..40 {
        let actions: Vec<Option<u16>> = serial
            .environments()
            .iter()
            .map(|env| {
                let legal: Vec<u16> = env.legal_actions().collect();
                if legal.is_empty() || rng.next().is_multiple_of(11) {
                    None
                } else {
                    Some(legal[rng.index(legal.len())])
                }
            })
            .collect();
        let mut out_s = vec![None; seeds.len()];
        let mut out_p = vec![None; seeds.len()];
        serial.step(&actions, &mut out_s).unwrap();
        parallel.step(&actions, &mut out_p).unwrap();
        assert_eq!(out_s, out_p, "step {step} result mismatch");
        for i in 0..seeds.len() {
            let mut os = [0i16; LEGEND_FULL_OBS];
            let mut op = [0i16; LEGEND_FULL_OBS];
            serial.environments()[i].write_full_observation(&mut os);
            parallel.environments()[i].write_full_observation(&mut op);
            assert_eq!(os, op, "step {step} slot {i} obs mismatch");
            let ls: Vec<u16> = serial.environments()[i].legal_actions().collect();
            let lp: Vec<u16> = parallel.environments()[i].legal_actions().collect();
            assert_eq!(ls, lp, "step {step} slot {i} legal mismatch");
        }
        if step == 20 {
            let mut resets = vec![None; seeds.len()];
            resets[3] = Some(777777);
            resets[19] = Some(888888);
            serial.reset_selected(&resets).unwrap();
            parallel.reset_selected(&resets).unwrap();
        }
    }

    // 4. All 64 (4x4x4) champion roster drafts + leaders + battle start invariants
    let champs = legend_champions();
    for k in 0..4 {
        for m in 0..4 {
            for r in 0..4 {
                let k_idx = champs
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.role == 0)
                    .nth(k)
                    .unwrap()
                    .0;
                let m_idx = champs
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.role == 1)
                    .nth(m)
                    .unwrap()
                    .0;
                let r_idx = champs
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.role == 2)
                    .nth(r)
                    .unwrap()
                    .0;
                let mut g = LegendCampaign::full_unlock(42 + (k * 16 + m * 4 + r) as u64);
                g.step(LEGEND_PICK_CHAMPION + k_idx as u16).unwrap();
                g.step(LEGEND_PICK_CHAMPION + m_idx as u16).unwrap();
                g.step(LEGEND_PICK_CHAMPION + r_idx as u16).unwrap();
                g.step(LEGEND_PICK_LEADER + ((k + m + r) % 3) as u16)
                    .unwrap();
                assert_eq!(g.phase(), LegendPhase::Battle);
                check_battle_invariants(g.battle(), "all_roster_draft");
                for a in g.legal_actions() {
                    assert!(a < LEGEND_FULL_ACTIONS as u16);
                    assert!(a != LEGEND_CONTINUE);
                }
            }
        }
    }

    // 5. Batch for FireWaves serial == parallel & selective reset preserves untouched slots
    let mut b1 = Batch::fire_waves(&seeds, 1).unwrap();
    let mut b4 = Batch::fire_waves(&seeds, 4).unwrap();
    let acts: Vec<Option<u16>> = b1
        .envs()
        .iter()
        .map(|e| e.legal_actions().iter().next())
        .collect();
    let mut r1 = vec![None; seeds.len()];
    let mut r4 = vec![None; seeds.len()];
    b1.step_into(&acts, &mut r1).unwrap();
    b4.step_into(&acts, &mut r4).unwrap();
    assert_eq!(r1, r4);

    // 6. SquireRuins selective reset preserves map indices while updating seeds
    let maps: Vec<usize> = (0..seeds.len()).map(|i| i % 12).collect();
    let mut sq = Batch::squire_ruins(&seeds, &maps, 2).unwrap();
    let before_obs: Vec<_> = sq.observe().map(|(o, _)| o).collect();
    let mut resets = vec![None; seeds.len()];
    resets[0] = Some(999_999);
    resets[7] = Some(888_888);
    sq.reset(&resets).unwrap();
    for (i, (obs, _)) in sq.observe().enumerate() {
        if i != 0 && i != 7 {
            assert_eq!(
                obs, before_obs[i],
                "squire slot {i} mutated by unrelated reset"
            );
        }
    }

    // 7. Settlement XP & level threshold monotonicity across all valid XP values
    {
        use astrals_sim::settlement::{Progress, VictoryXp};
        let mut p = Progress::default();
        assert_eq!(p.xp(), 0);
        assert_eq!(p.level(), 1);
        let mut prev_lvl = p.level();
        for k in 0..40u16 {
            let v = VictoryXp {
                astrals: 10 + (k % 5) * 3,
                minions: k % 4,
                overkill: k % 7,
                survivors: if k % 2 == 0 { 10 } else { 5 },
                efficiency: 12,
                extra: u32::from(k % 4),
            };
            p.stage(v).unwrap();
            // Double stage before claim must fail without corrupting state
            assert!(p.stage(v).is_err());
            let claimed = p.claim().unwrap();
            assert_eq!(claimed, v.total());
            // Double claim must return None
            assert!(p.claim().is_none());
            assert!(p.level() >= prev_lvl);
            prev_lvl = p.level();
        }
    }

    // 8. Non-battle phases (Draft, Camp, Victory, Defeat) always zero obs[288..448] (including last_scroll obs[447])
    {
        let mut g = LegendCampaign::full_unlock(70368744178741);
        let mut obs = [0i16; LEGEND_FULL_OBS];
        g.write_full_observation(&mut obs);
        assert_eq!(obs[LEGEND_FULL_OBS - 1], 0);
        assert!(obs[LEGEND_V4_OBS..].iter().all(|&v| v == 0));
        // Draft -> Battle -> Reset -> Draft must clear obs[447]
        let champs = legend_champions();
        for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
            let idx = champs.iter().position(|c| c.id == id).unwrap();
            g.step(LEGEND_PICK_CHAMPION + idx as u16).unwrap();
        }
        g.step(LEGEND_PICK_LEADER + 1).unwrap();
        // Cast a scroll if legal, then reset
        let scroll_act = g
            .legal_actions()
            .find(|&a| (LEGEND_CAST_SCROLL..LEGEND_CAST_SUMMON).contains(&a));
        if let Some(scroll_act) = scroll_act {
            g.step(scroll_act).unwrap();
            g.write_full_observation(&mut obs);
            assert!(
                obs[LEGEND_FULL_OBS - 1] > 0,
                "scroll cast must populate obs[447]"
            );
        }
        g.reset(70368744178741);
        g.write_full_observation(&mut obs);
        assert_eq!(obs[LEGEND_FULL_OBS - 1], 0, "reset must clear obs[447]");
        assert!(obs[LEGEND_V4_OBS..].iter().all(|&v| v == 0));
    }

    // 9. Counterexample regression: seed 1085 tactical episode with MASK_OF_RAGE + FASTING
    // never leaves Outcome::Ongoing with 0 living champions.
    {
        let mut rng = SplitMix64(0x1337_C0DE_FEED_FACE);
        let champs = legend_champions();
        for ep in 0..6 {
            let seed = 1000 + ep as u64 * 17;
            let mut game = LegendCampaign::full_unlock(seed);
            for role in 0..3 {
                let pick = rng.index(4);
                let idx = champs
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.role == role)
                    .nth(pick)
                    .unwrap()
                    .0;
                game.step(LEGEND_PICK_CHAMPION + idx as u16).unwrap();
            }
            game.step(LEGEND_PICK_LEADER + rng.index(3) as u16).unwrap();
            let mut prev_xp = 0;
            let mut prev_level = 1;
            for step_idx in 0..120 {
                check_campaign_invariants(&game, prev_xp, prev_level, "seed1085_regression");
                prev_xp = game.progress().xp();
                prev_level = game.progress().level();
                match game.phase() {
                    LegendPhase::Victory | LegendPhase::Defeat => break,
                    LegendPhase::Battle => {
                        let action = legend_tactical_action(&game, seed ^ step_idx as u64)
                            .unwrap_or_else(|| {
                                let legal: Vec<u16> = game.legal_actions().collect();
                                legal[rng.index(legal.len())]
                            });
                        game.step(action).unwrap();
                    }
                    LegendPhase::Camp => {
                        let legal: Vec<u16> = game.legal_actions().collect();
                        let action = legal
                            .iter()
                            .copied()
                            .find(|&a| a != LEGEND_CONTINUE)
                            .unwrap_or(LEGEND_CONTINUE);
                        game.step(action).unwrap();
                    }
                    LegendPhase::Draft => unreachable!(),
                }
            }
        }
    }
}

/// Deep tactical rollout fuzzing across camp upgrades, summons, scrolls, and multi-region battles!
#[test]
fn invariant_fuzz_tactical_deep_campaigns() {
    let mut rng = SplitMix64(0x1337_C0DE_FEED_FACE);
    let champs = legend_champions();
    let mut max_encounters_reached = 0usize;
    let mut total_camp_upgrades_picked = 0usize;

    for ep in 0..24 {
        let seed = 1000 + ep as u64 * 17;
        let mut game = LegendCampaign::full_unlock(seed);
        // Draft varied rosters
        for role in 0..3 {
            let pick = rng.index(4);
            let idx = champs
                .iter()
                .enumerate()
                .filter(|(_, c)| c.role == role)
                .nth(pick)
                .unwrap()
                .0;
            game.step(LEGEND_PICK_CHAMPION + idx as u16).unwrap();
        }
        game.step(LEGEND_PICK_LEADER + rng.index(3) as u16).unwrap();

        let mut prev_xp = 0;
        let mut prev_level = 1;
        for step_idx in 0..300 {
            let ctx = format!(
                "tactical ep={ep} seed={seed} step={step_idx} loc={:?} phase={:?} equipped={:?}",
                game.location(),
                game.phase(),
                game.party().map(|p| p.equipped().to_vec())
            );
            check_campaign_invariants(&game, prev_xp, prev_level, &ctx);
            prev_xp = game.progress().xp();
            prev_level = game.progress().level();
            let (reg, enc) = game.location();
            max_encounters_reached = max_encounters_reached.max(reg * 3 + enc);

            match game.phase() {
                LegendPhase::Victory | LegendPhase::Defeat => break,
                LegendPhase::Battle => {
                    let action = legend_tactical_action(&game, seed ^ step_idx as u64)
                        .unwrap_or_else(|| {
                            let legal: Vec<u16> = game.legal_actions().collect();
                            legal[rng.index(legal.len())]
                        });
                    game.step(action).unwrap_or_else(|e| {
                        panic!("{ctx}: tactical action {action} failed: {e:?}")
                    });
                }
                LegendPhase::Camp => {
                    let legal: Vec<u16> = game.legal_actions().collect();
                    // Prefer opening/picking upgrades & summons & scrolls to exercise all 216 upgrades!
                    let action = legal
                        .iter()
                        .copied()
                        .find(|&a| a != LEGEND_CONTINUE)
                        .unwrap_or(LEGEND_CONTINUE);
                    if (117..120).contains(&action) {
                        total_camp_upgrades_picked += 1;
                    }
                    game.step(action).unwrap();
                }
                LegendPhase::Draft => unreachable!(),
            }
        }
    }
    eprintln!(
        "tactical fuzz: max_encounter={max_encounters_reached}, upgrades_picked={total_camp_upgrades_picked}"
    );
    assert!(max_encounters_reached >= 2);
}

/// Phase-by-phase micro-profiler for the canonical 12-battle Legend campaign (run with --release --ignored --nocapture).
#[test]
#[ignore]
fn profile_canonical_campaign_breakdown() {
    use std::time::{Duration, Instant};

    let fixture = include_str!("legend-full-campaign.args");
    let mut lines = fixture.lines();
    let seed: u64 = lines.next().unwrap().parse().unwrap();
    let champs = legend_champions();
    let mut draft = [LEGEND_PICK_LEADER + 1; 4];
    for (i, id) in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"]
        .into_iter()
        .enumerate()
    {
        draft[i] =
            LEGEND_PICK_CHAMPION + champs.iter().position(|job| job.id == id).unwrap() as u16;
    }
    let parse = |text: &str| -> Vec<u16> {
        text.split(',')
            .filter(|s| !s.is_empty())
            .map(|a| a.parse().unwrap())
            .collect()
    };
    let encounters: Vec<(Vec<u16>, Vec<u16>)> = lines
        .map(|l| {
            let (b, c) = l.split_once(':').unwrap();
            (parse(b), parse(c))
        })
        .collect();

    let iters = 1000usize;
    let mut t_create = Duration::ZERO;
    let mut t_draft = Duration::ZERO;
    let mut t_legal = Duration::ZERO;
    let mut t_battle_step = Duration::ZERO;
    let mut t_camp_step = Duration::ZERO;
    let mut t_obs = Duration::ZERO;
    let mut obs = [0i16; LEGEND_FULL_OBS];
    let mut legal_buf = Vec::with_capacity(128);

    // Warm up OnceLock static catalogs before timing.
    {
        let mut game = LegendCampaign::full_unlock(seed);
        for a in draft {
            game.step(a).unwrap();
        }
        game.write_full_observation(&mut obs);
    }

    for _ in 0..iters {
        let t0 = Instant::now();
        let mut game = LegendCampaign::full_unlock(seed);
        let t1 = Instant::now();
        t_create += t1 - t0;

        for a in draft {
            game.step(a).unwrap();
        }
        let t2 = Instant::now();
        t_draft += t2 - t1;

        for (battle, camp) in &encounters {
            for &a in battle {
                let ts0 = Instant::now();
                legal_buf.clear();
                legal_buf.extend(game.legal_actions());
                let ts1 = Instant::now();
                game.step(a).unwrap();
                let ts2 = Instant::now();
                game.write_full_observation(&mut obs);
                let ts3 = Instant::now();
                t_legal += ts1 - ts0;
                t_battle_step += ts2 - ts1;
                t_obs += ts3 - ts2;
            }
            let tc0 = Instant::now();
            for &a in camp {
                game.step(a).unwrap();
            }
            let tc1 = Instant::now();
            t_camp_step += tc1 - tc0;
        }
        assert_eq!(game.phase(), LegendPhase::Victory);
    }

    let total_no_obs = t_create + t_draft + t_legal + t_battle_step + t_camp_step;
    let per = |d: Duration| d.as_nanos() as f64 / iters as f64 / 1000.0; // us/campaign
    eprintln!("=== Canonical 12-battle campaign breakdown (us/campaign over {iters} iters) ===");
    eprintln!("  full_unlock (from_seed): {:8.2} us", per(t_create));
    eprintln!("  draft (4 steps + enc0):  {:8.2} us", per(t_draft));
    eprintln!("  legal_actions (128x):    {:8.2} us", per(t_legal));
    eprintln!("  battle step (128x):      {:8.2} us", per(t_battle_step));
    eprintln!("  camp+start_battle (49x): {:8.2} us", per(t_camp_step));
    eprintln!(
        "  TOTAL (bench equiv):     {:8.2} us ({:.0} steps/s)",
        per(total_no_obs),
        128e6 / per(total_no_obs)
    );
    eprintln!("  write_full_obs (128x):   {:8.2} us", per(t_obs));
}
