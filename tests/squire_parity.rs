use astrals_sim::batch::{Batch, SquireBatchError};
use astrals_sim::route::{SquireBiome, SquireFirstRegion};
use astrals_sim::{ArenaUpgrade, Environment, Observation, policy_action, squire_maps};

type Frame = (usize, usize, Vec<u16>, u16, Observation, Vec<(u8, u8)>);

#[test]
fn every_squire_ruins_frame_matches() {
    let mut rows = include_str!("squire-ruins-traces.jsonl").lines();
    let mut count = 0;
    assert_eq!(squire_maps().len(), 12);
    for map in 0..12 {
        let mut env = Environment::squire_ruins(42, map, ArenaUpgrade::None).unwrap();
        for ep in 0..16 {
            let seed = 42 + ep as u64;
            env.reset(seed);
            let mut policy = seed as u32;
            let mut step = 0;
            while let Some(action) = policy_action(&mut policy, env.legal_actions()) {
                let at = || format!("map {map}, seed {seed}, step {step}");
                let line = rows
                    .next()
                    .unwrap_or_else(|| panic!("missing frame: {}", at()));
                let (m, expected): (usize, Frame) = serde_json::from_str(line).unwrap();
                let (ex_ep, ex_step, legal, ex_action, obs, wisps) = expected;
                assert_eq!((m, ex_ep, ex_step), (map, ep, step), "{}", at());
                assert_eq!(
                    env.legal_actions().iter().collect::<Vec<_>>(),
                    legal,
                    "{}",
                    at()
                );
                assert_eq!(action, ex_action, "{}", at());
                env.step(action).unwrap();
                assert_eq!(env.observation(), obs, "{}, action {action}", at());
                assert_eq!(env.wisps().collect::<Vec<_>>(), wisps, "{}", at());
                step += 1;
            }
            assert!(step > 0 && env.finished(), "map {map}, seed {seed}");
            count += step;
        }
    }
    assert!(rows.next().is_none());
    assert_eq!(count, 4356);
}

#[test]
fn squire_batch_isolates_slots_and_preserves_map_on_reset() {
    let seeds: Vec<_> = (42..170).collect();
    let maps: Vec<_> = (0..seeds.len()).map(|i| i % squire_maps().len()).collect();
    assert!(matches!(
        Batch::squire_ruins(&[1], &[], 1),
        Err(SquireBatchError::Length(_))
    ));
    assert!(matches!(
        Batch::squire_ruins(&[1, 2], &[0, 12], 1),
        Err(SquireBatchError::Map { slot: 1, index: 12 })
    ));
    let mut serial = Batch::squire_ruins(&seeds, &maps, 1).unwrap();
    let mut parallel = Batch::squire_ruins(&seeds, &maps, 8).unwrap();
    assert_eq!(parallel.workers(), 8);
    let mut policies: Vec<_> = seeds.iter().map(|&s| s as u32).collect();
    let mut expected = vec![None; seeds.len()];
    let mut actual = expected.clone();
    let mut partial_reset = false;
    for tick in 0..120 {
        assert_eq!(serial.envs(), parallel.envs());
        let resets: Vec<_> = serial
            .envs()
            .iter()
            .zip(&seeds)
            .map(|(env, &seed)| env.finished().then_some(seed + tick * 128))
            .collect();
        partial_reset |= resets.iter().any(Option::is_some) && resets.iter().any(Option::is_none);
        let old = serial.envs().to_vec();
        serial.reset(&resets).unwrap();
        parallel.reset(&resets).unwrap();
        for (i, env) in serial.envs().iter().enumerate() {
            if let Some(seed) = resets[i] {
                assert_eq!(
                    env,
                    &Environment::squire_ruins(seed, maps[i], ArenaUpgrade::None).unwrap()
                );
            } else {
                assert_eq!(env, &old[i]);
            }
        }
        let actions: Vec<_> = serial
            .envs()
            .iter()
            .zip(&mut policies)
            .enumerate()
            .map(|(i, (env, policy))| {
                (i % 13 != 0)
                    .then(|| policy_action(policy, env.legal_actions()))
                    .flatten()
            })
            .collect();
        serial.step_into(&actions, &mut expected).unwrap();
        parallel.step_into(&actions, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(serial.envs(), parallel.envs());
    }
    assert!(partial_reset);
}

#[test]
fn first_region_matches_original_world_draws() {
    let mut count = 0;
    let mut ruins = 0;
    for (n, line) in include_str!("squire-route.jsonl").lines().enumerate() {
        let (seed, biome, scenarios): (u64, String, [u16; 3]) = serde_json::from_str(line).unwrap();
        assert_eq!(seed, 42 + n as u64);
        let biome = match biome.as_str() {
            "MOUNTAIN_BIOME" => SquireBiome::Mountain,
            "RUINS_BIOME" => SquireBiome::Ruins,
            "HARBOR_BIOME" => SquireBiome::Harbor,
            _ => panic!("unknown biome {biome}"),
        };
        let route = SquireFirstRegion::for_three_biome_fixture(seed);
        assert_eq!(route.biome(), biome, "seed {seed}");
        assert_eq!(route.scenario_indices(), scenarios, "seed {seed}");
        if biome == SquireBiome::Ruins {
            let map = squire_maps()
                .iter()
                .position(|m| m.original_index == scenarios[0])
                .unwrap();
            assert_eq!(
                route.first_battle(),
                Environment::squire_ruins(seed, map, ArenaUpgrade::None)
            );
            ruins += 1;
        } else {
            assert!(route.first_battle().is_none());
        }
        count += 1;
    }
    assert_eq!(count, 64);
    assert_eq!(ruins, 25);
}
