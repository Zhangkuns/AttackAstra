use astrals_sim::batch::Batch;
use astrals_sim::camp::{Camp, Phase, START_XP};
use astrals_sim::settlement::Progress;
use astrals_sim::upgrades::{UpgradeDraft, UpgradeError};
use astrals_sim::{
    ACTION_COUNT, ArenaUpgrade, Environment, Observation, StepError, policy_action, rollout,
};

#[test]
fn equipped_passive_replays() {
    for (passive, fire, trace, count) in [
        (
            ArenaUpgrade::Pathos,
            false,
            include_str!("pathos-traces.jsonl"),
            634,
        ),
        (
            ArenaUpgrade::LastRites,
            true,
            include_str!("fire-last-rites-traces.jsonl"),
            672,
        ),
        (
            ArenaUpgrade::AxeBoomerang,
            true,
            include_str!("fire-axe-boomerang-traces.jsonl"),
            725,
        ),
        (
            ArenaUpgrade::Pathos,
            true,
            include_str!("fire-pathos-traces.jsonl"),
            576,
        ),
        (
            ArenaUpgrade::LastRites,
            false,
            include_str!("last-rites-traces.jsonl"),
            790,
        ),
        (
            ArenaUpgrade::AxeBoomerang,
            false,
            include_str!("axe-boomerang-traces.jsonl"),
            814,
        ),
    ] {
        let mut rows = trace.lines();
        let mut total = 0;
        for ep in 0..32 {
            let seed = 42 + ep;
            let mut env = Environment::arena(seed, fire, passive);
            let mut policy = seed as u32;
            let mut i = 0;
            while let Some(a) = policy_action(&mut policy, env.legal_actions()) {
                let legal = env.legal_actions().iter().collect::<Vec<_>>();
                env.step(a).unwrap();
                let mut row = serde_json::json!([ep, i, legal, a, env.observation()]);
                if fire {
                    row.as_array_mut()
                        .unwrap()
                        .push(serde_json::json!(env.wisps().collect::<Vec<_>>()));
                }
                let expected: serde_json::Value =
                    serde_json::from_str(rows.next().unwrap()).unwrap();
                assert_eq!(row, expected, "{passive:?}, seed {seed}, step {i}");
                i += 1;
            }
            total += i;
        }
        assert_eq!(total, count);
        assert!(rows.next().is_none());
    }
}

#[test]
fn camp_claim_then_equip_changes_next_battle() {
    let first = (42u64..74)
        .find_map(|seed| {
            let mut env = Environment::new(seed);
            let mut policy = seed as u32;
            let mut actions = Vec::new();
            while let Some(a) = policy_action(&mut policy, env.legal_actions()) {
                actions.push(a);
                env.step(a).unwrap();
            }
            env.victory_xp().map(|xp| (seed, actions, xp.total()))
        })
        .unwrap();
    let mut combat_differs = false;
    for seed2 in 42..74 {
        let mut drafts = [
            Camp::new(first.0, 57, seed2, true).unwrap(),
            Camp::new(first.0, 57, seed2, true).unwrap(),
        ];
        let mut oracle = [
            Environment::fire_waves(seed2),
            Environment::fire_waves(seed2),
        ];
        // Reward seed 57: AXE_BOOMERANG, EN_GARDE, PATHOS. Only the two
        // implemented choices should be legal, with identical battle seeds.
        for (i, camp) in drafts.iter_mut().enumerate() {
            for &a in &first.1 {
                let step = camp.step(a).unwrap();
                assert!(!step.terminated && !step.truncated && step.reward == 0);
            }
            assert_eq!(camp.phase(), Phase::Draft);
            assert_eq!(
                camp.observation()[25..28],
                [(START_XP + first.2) as i16, 2, 0]
            );
            assert_eq!(camp.legal_mask() >> ACTION_COUNT, 0b101);
            assert_eq!(camp.step(95), Err(StepError::IllegalAction(95)));
            let (id, upgrade) = [(94, ArenaUpgrade::Pathos), (96, ArenaUpgrade::AxeBoomerang)][i];
            camp.step(id).unwrap();
            assert_eq!(camp.phase(), Phase::Second);
            assert_eq!(camp.observation()[27], upgrade as i16);
            oracle[i] = Environment::arena(seed2, true, upgrade);
            assert_eq!(camp.legal_mask() >> ACTION_COUNT, 0);
        }
        let mut policy = seed2 as u32;
        while let Some(a) = policy_action(&mut policy, oracle[0].legal_actions()) {
            if !oracle[1].legal_actions().contains(a) {
                break;
            }
            for (camp, env) in drafts.iter_mut().zip(&mut oracle) {
                assert_eq!(camp.step(a), env.step(a));
                let state = env.observation();
                assert_eq!(camp.observation()[4..20], state.4.as_flattened()[..]);
            }
            if oracle[0].observation() != oracle[1].observation() {
                combat_differs = true;
                break;
            }
        }
    }
    assert!(combat_differs);
}

#[test]
fn upgrade_choices_match_original_catalog_rng_and_rotation() {
    type Frame = (u64, u8, Vec<String>, String, Vec<String>);
    let mut rows = include_str!("upgrade-traces.jsonl").lines();
    for seed in 42u64..74 {
        let mut draft = UpgradeDraft::new(seed);
        let mut policy = seed as u32;
        for level in 2..=7 {
            let expected: Frame = serde_json::from_str(rows.next().unwrap()).unwrap();
            let mut offer = draft.offer(level).unwrap().to_vec();
            assert_eq!(draft.offer(level).unwrap(), offer);
            assert_eq!(
                draft.choose("not-an-upgrade"),
                Err(UpgradeError::NotOffered)
            );
            assert_eq!(draft.pending(), offer);
            policy = policy.wrapping_mul(1664525).wrapping_add(1013904223);
            let id = offer[policy as usize % offer.len()].id;
            assert_eq!(draft.choose(id).unwrap().id, id);
            assert_eq!(draft.choose(id), Err(UpgradeError::NoOffer));
            assert_eq!(
                (
                    seed,
                    level,
                    offer.drain(..).map(|x| x.id.to_owned()).collect(),
                    id.to_owned(),
                    draft.equipped().iter().map(|x| x.id.to_owned()).collect()
                ),
                expected,
            );
        }
    }
    assert!(rows.next().is_none());
}

#[test]
fn fire_waves_match_original_turn_and_spawn_order() {
    type Frame = (usize, usize, Vec<u16>, u16, Observation, Vec<(u8, u8)>);
    let mut count = 0;
    let mut episodes = 0;
    let mut env = Environment::fire_waves(42);
    let mut policy = 42;
    for line in include_str!("fire-waves-traces.jsonl").lines() {
        let (ep, step, mask, action, obs, wisps): Frame = serde_json::from_str(line).unwrap();
        if step == 0 {
            assert!(ep == 0 || env.finished());
            env.reset(42 + ep as u64);
            policy = 42 + ep as u32;
            episodes += 1;
        }
        let legal = env.legal_actions();
        assert_eq!(
            legal.iter().collect::<Vec<_>>(),
            mask,
            "episode {ep}, step {step}"
        );
        assert_eq!(policy_action(&mut policy, legal), Some(action));
        env.step(action).unwrap();
        assert_eq!(
            env.observation(),
            obs,
            "episode {ep}, step {step}, action {action}"
        );
        assert_eq!(
            env.wisps().collect::<Vec<_>>(),
            wisps,
            "episode {ep}, step {step}, action {action}"
        );
        count += 1;
    }
    assert_eq!(episodes, 32);
    assert_eq!(count, 715);
    assert!(env.finished());
}

#[test]
fn victory_settlement_matches_original() {
    for (factory, range, trace) in [
        (
            Environment::new as fn(u64) -> Environment,
            42..74,
            include_str!("simple-arena-xp.jsonl"),
        ),
        (
            Environment::fire_waves,
            42..106,
            include_str!("fire-waves-xp.jsonl"),
        ),
    ] {
        let mut observed = Vec::new();
        for seed in range {
            let mut env = factory(seed);
            let mut policy = seed as u32;
            while let Some(action) = policy_action(&mut policy, env.legal_actions()) {
                env.step(action).unwrap();
            }
            if let Some(result) = env.victory_xp() {
                for old_xp in [0, 43, 141, 289, 489, 685, 999, 1234] {
                    let mut progress = Progress::new(old_xp);
                    assert_eq!(progress.claim(), None);
                    assert_eq!(progress.stage(result), Ok(()));
                    assert_eq!(progress.stage(result), Err(result));
                    assert_eq!(progress.pending(), Some(result));
                    assert_eq!(progress.claim(), Some(result.total()));
                    assert_eq!(progress.claim(), None);
                    observed.push([
                        seed as u32,
                        old_xp,
                        result.astrals.into(),
                        result.minions.into(),
                        result.overkill.into(),
                        result.survivors.into(),
                        result.efficiency.into(),
                        result.total(),
                        progress.xp(),
                        progress.level() as u32,
                    ]);
                }
            }
        }
        let expected: Vec<[u32; 10]> = trace
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(observed.len(), 80);
        assert_eq!(observed, expected);
    }
}

#[test]
fn every_godot_frame_matches() {
    let mut trace = include_str!("simple-arena-traces.jsonl").lines();
    type Frame = (usize, usize, Vec<u16>, u16, Observation);
    let mut steps = 0;
    for episode in 0..32 {
        steps += rollout(42 + episode as u64, |step, legal, action, state| {
            let expected: Frame = serde_json::from_str(trace.next().unwrap()).unwrap();
            let actual = (episode, step, legal.iter().collect(), action, state);
            assert_eq!(actual, expected, "episode {episode}, step {step}");
        });
    }
    assert_eq!(steps, 840);
    assert!(trace.next().is_none());
}

#[test]
fn invalid_actions_and_bad_batch_lengths_do_not_mutate() {
    let mut batch = Batch::new(&[1, 2, 3], 2).unwrap();
    let old = batch.envs().to_vec();
    let mut out = [None; 3];
    assert!(batch.step_into(&[Some(0)], &mut out).is_err());
    assert!(batch.step_into(&[Some(0); 3], &mut out[..2]).is_err());
    assert!(batch.reset(&[Some(42)]).is_err());
    assert_eq!(batch.envs(), old);
    let bad = ACTION_COUNT as u16;
    batch
        .step_into(&[Some(bad), None, Some(0)], &mut out)
        .unwrap();
    assert_eq!(out[0], Some(Err(StepError::IllegalAction(bad))));
    assert_eq!(out[1], None);
    assert!(out[2].unwrap().is_ok());
    assert_eq!(batch.envs()[..2], old[..2]);
    assert_ne!(batch.envs()[2], old[2]);
}

#[test]
fn parallel_128_slots_match_serial_including_partial_reset() {
    let seeds: Vec<_> = (42..170).collect();
    let mut serial: Vec<_> = seeds.iter().copied().map(Environment::new).collect();
    let mut batch = Batch::new(&seeds, 8).unwrap();
    let mut policies: Vec<_> = seeds.iter().map(|&s| s as u32).collect();
    let mut out = vec![None; seeds.len()];
    assert_eq!(batch.workers(), 8);
    for turn in 0..120 {
        let resets: Vec<_> = serial
            .iter()
            .enumerate()
            .map(|(i, e)| e.finished().then_some(seeds[i] + 128 * turn))
            .collect();
        batch.reset(&resets).unwrap();
        let mut expected = Vec::new();
        let mut actions = Vec::new();
        for (i, env) in serial.iter_mut().enumerate() {
            if let Some(seed) = resets[i] {
                env.reset(seed);
            }
            let action = policy_action(&mut policies[i], env.legal_actions()).unwrap();
            actions.push(Some(action));
            expected.push(Some(env.step(action)));
        }
        batch.step_into(&actions, &mut out).unwrap();
        assert_eq!(out, expected);
        assert_eq!(batch.envs(), serial);
    }
}
