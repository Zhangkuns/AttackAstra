use astrals_sim::legend::LegendSetup;
use serde_json::{Value, json};
use std::collections::BTreeSet;

#[test]
fn all_unlocked_legend_setup_matches_original() {
    let mut first_biomes = BTreeSet::new();
    let traces = include_str!("legend-training.jsonl");
    assert_eq!(traces.lines().count(), 64);
    for (i, line) in traces.lines().enumerate() {
        let seed = 42 + i as u64;
        let expected: Value = serde_json::from_str(line).unwrap();
        let setup = LegendSetup::from_seed(seed);
        first_biomes.insert(setup.regions()[0].biome_id);
        let regions = setup.regions().map(|r| (r.biome_id, r.scenario_indices));
        assert_eq!(
            json!([
                seed,
                regions,
                setup.boss_indices(),
                setup.common_enemy_ids(),
                setup.first_enemy_ids(),
            ]),
            expected,
            "seed {seed}",
        );
    }
    assert_eq!(first_biomes.len(), 6);
}

#[test]
fn all_unlocked_legend_first_enemy_starts_match_original() {
    let traces = include_str!("legend-first-starts.jsonl");
    assert_eq!(traces.lines().count(), 64);
    for (i, line) in traces.lines().enumerate() {
        let seed = 42 + i as u64;
        let setup = LegendSetup::from_seed(seed);
        let starts = setup
            .first_enemy_starts()
            .map(|e| (e.job_id, e.coordinates, e.health));
        assert_eq!(
            json!([seed, starts]),
            serde_json::from_str::<Value>(line).unwrap(),
            "seed {seed}",
        );
    }
}

fn assert_legend_replay(
    seed: u64,
    region: usize,
    encounter: usize,
    frames: impl IntoIterator<Item = Value>,
) {
    let mut battle =
        astrals_sim::legend::LegendBattle::for_encounter(seed, region, encounter).unwrap();
    assert_legend_frames(&mut battle, seed, region, encounter, frames);
    assert!(battle.legal_actions().iter().next().is_none());
}

fn assert_legend_frames(
    battle: &mut astrals_sim::legend::LegendBattle,
    seed: u64,
    region: usize,
    encounter: usize,
    frames: impl IntoIterator<Item = Value>,
) {
    for expected in frames {
        let frame = expected[1].as_i64().unwrap();
        if frame >= 0 {
            let mask: Vec<_> = battle.legal_actions().iter().collect();
            assert_eq!(
                json!(mask),
                expected[2],
                "action mask before frame {frame}, seed {seed}, encounter {region}/{encounter}, action {}",
                expected[3]
            );
            battle.step(expected[3].as_u64().unwrap() as u16).unwrap();
        }
        assert_legend_frame_state(battle, seed, region, encounter, &expected);
    }
}

fn assert_legend_frame_state(
    battle: &astrals_sim::legend::LegendBattle,
    seed: u64,
    region: usize,
    encounter: usize,
    expected: &Value,
) {
    let frame = expected[1].as_i64().unwrap();
    let roster_len = 3 + LegendSetup::from_seed(seed)
        .encounter(region, encounter)
        .unwrap()
        .enemies
        .len();
    let roster: Vec<_> = battle.units()[..roster_len]
        .iter()
        .map(|u| {
            let [x, y] = battle.board().coords[u.tile() as usize];
            json!([x, y, u.health(), u8::from(u.used())])
        })
        .collect();
    let mut minions: Vec<_> = battle.units()[roster_len..]
        .iter()
        .filter(|u| u.health() != 0 && (expected.get(6).is_some() || u.is_minion()))
        .map(|u| {
            if u.job_id() == "THE_SOUL" {
                (
                    u.tile(),
                    json!([u.tile(), u.health(), u.job_id(), u.max_health()]),
                )
            } else if u.is_minion() {
                (u.tile(), json!([u.tile(), u.health()]))
            } else {
                (u.tile(), json!([u.tile(), u.health(), u.job_id()]))
            }
        })
        .collect();
    minions.sort_unstable_by_key(|entry| entry.0);
    let minions: Vec<_> = minions.into_iter().map(|entry| entry.1).collect();
    assert_eq!(
        json!([
            battle.turn(),
            battle.outcome() as u8,
            battle.actions(),
            battle.overkill(),
            roster
        ]),
        expected[4],
        "state after frame {frame}, seed {seed}, encounter {region}/{encounter}, action {}",
        expected[3]
    );
    if let Some(blocked) = expected.get(6) {
        assert_eq!(
            json!(battle.blocked_tiles()),
            *blocked,
            "obstacles after frame {frame}, seed {seed}, encounter {region}/{encounter}, action {}",
            expected[3]
        );
    }
    assert_eq!(
        json!(minions),
        expected[5],
        "minions after frame {frame}, seed {seed}, encounter {region}/{encounter}, action {}",
        expected[3]
    );
}

#[test]
fn tactical_opening_branches_match_original() {
    // From a paired depth ablation, the same Templar opening can hit the
    // Manticore or displace the Ooze into range of the Acolyte's next skill.
    let seed = 4_398_046_511_279;
    let branches: Vec<Vec<Value>> =
        serde_json::from_str(include_str!("legend-tactical-opening-oracle.json")).unwrap();
    for frames in branches {
        let mut battle = astrals_sim::legend::LegendBattle::for_encounter(seed, 0, 0).unwrap();
        assert_legend_frames(&mut battle, seed, 0, 0, frames);
    }
}

#[test]
fn legend_ruins_seed45_matches_each_oracle_transition() {
    assert_legend_replay(
        45,
        0,
        0,
        include_str!("legend-seed45-oracle.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap()),
    );
}

#[test]
fn legend_all_biomes_match_each_oracle_transition() {
    let mut seeds = BTreeSet::new();
    for traces in [
        include_str!("legend-ruins-oracle.jsonl"),
        include_str!("legend-seed45-oracle.jsonl"),
        include_str!("legend-harbor-oracle.jsonl"),
        include_str!("legend-mountain-oracle.jsonl"),
        include_str!("legend-swamp-oracle.jsonl"),
        include_str!("legend-forest-oracle.jsonl"),
        include_str!("legend-desert-oracle.jsonl"),
    ] {
        let frames: Vec<Value> = traces
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        for group in frames.chunk_by(|a, b| a[0] == b[0]) {
            let seed = group[0][0].as_u64().unwrap();
            assert!(seeds.insert(seed));
            assert_legend_replay(seed, 0, 0, group.iter().cloned());
        }
    }
    assert_eq!(seeds, (42..=105).collect());
}

#[test]
fn all_twelve_legend_encounters_match_original_setup() {
    let mut encounters = BTreeSet::new();
    for line in include_str!("legend-campaign-starts.jsonl").lines() {
        let expected: Value = serde_json::from_str(line).unwrap();
        let seed = expected[0].as_u64().unwrap();
        let region = expected[1].as_u64().unwrap() as usize;
        let battle = expected[2].as_u64().unwrap() as usize;
        assert!(encounters.insert((seed, region, battle)));
        let setup = LegendSetup::from_seed(seed);
        let encounter = setup.encounter(region, battle).unwrap();
        let starts: Vec<_> = encounter
            .enemies
            .iter()
            .map(|e| (e.job_id, e.coordinates, e.health))
            .collect();
        assert_eq!(
            json!([
                seed,
                region,
                battle,
                encounter.scenario_index,
                encounter.minions_per_turn,
                encounter.spawn_jobs,
                starts
            ]),
            expected
        );
    }
    assert_eq!(encounters.len(), 64 * 12);
}

#[test]
fn second_legend_encounter_replays_match_original() {
    let frames: Vec<Value> = include_str!("legend-second-oracle.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let mut seeds = BTreeSet::new();
    for group in frames.chunk_by(|a, b| a[0] == b[0]) {
        let seed = group[0][0].as_u64().unwrap();
        assert!(seeds.insert(seed));
        assert_legend_replay(seed, 0, 1, group.iter().cloned());
    }
    assert_eq!(seeds, (42..=73).collect());
}

#[test]
fn third_legend_encounter_replays_match_original() {
    let frames: Vec<Value> = include_str!("legend-third-oracle.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let mut seeds = BTreeSet::new();
    for group in frames.chunk_by(|a, b| a[0] == b[0]) {
        let seed = group[0][0].as_u64().unwrap();
        assert!(seeds.insert(seed));
        assert_legend_replay(seed, 0, 2, group.iter().cloned());
    }
    assert_eq!(seeds, (42..=105).collect());
}

#[test]
fn final_legend_encounter_replays_match_original() {
    let frames: Vec<Value> = include_str!("legend-boss-oracle.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let mut seeds = BTreeSet::new();
    for group in frames.chunk_by(|a, b| a[0] == b[0]) {
        let seed = group[0][0].as_u64().unwrap();
        assert!(seeds.insert(seed));
        assert_legend_replay(seed, 3, 2, group.iter().cloned());
    }
    assert_eq!(seeds, (42..=105).collect());
}

#[test]
fn remaining_legend_encounters_match_original() {
    let mut checked = BTreeSet::new();
    let frames: Vec<(usize, usize, Value)> = include_str!("legend-later-oracle.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for group in frames.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1 && a.2[0] == b.2[0]) {
        let (region, encounter, ref first) = group[0];
        let seed = first[0].as_u64().unwrap();
        assert!(checked.insert((region, encounter, seed)));
        assert_legend_replay(
            seed,
            region,
            encounter,
            group.iter().map(|frame| frame.2.clone()),
        );
    }
    assert_eq!(checked.len(), 9 * 64);
}

#[test]
fn scripted_legend_victories_match_original_settlement() {
    use astrals_sim::legend::LegendBattle;
    for line in include_str!("legend-wins-oracle.jsonl").lines() {
        let (region, encounter, frames, xp): (usize, usize, Vec<Value>, [u16; 5]) =
            serde_json::from_str(line).unwrap();
        let seed = frames[0][0].as_u64().unwrap();
        let mut battle = LegendBattle::for_encounter(seed, region, encounter).unwrap();
        assert_legend_frames(&mut battle, seed, region, encounter, frames);
        let got = battle.victory_xp().expect("scripted victory");
        assert_eq!(
            [
                got.astrals,
                got.minions,
                got.overkill,
                got.survivors,
                got.efficiency
            ],
            xp,
            "seed {seed}, encounter {region}/{encounter}"
        );
    }
}

#[test]
fn linked_legend_victory_claims_and_advances_with_battle_rng() {
    use astrals_sim::legend::{LEGEND_CONTINUE, LegendCampaign, LegendPhase};
    let trace: Vec<Value> =
        serde_json::from_str(include_str!("legend-linked-oracle.json")).unwrap();
    let mut game = LegendCampaign::new(45);
    for frame in trace[0]["frames"].as_array().unwrap().iter().skip(1) {
        game.step(frame[3].as_u64().unwrap() as u16).unwrap();
    }
    assert_eq!(game.phase(), LegendPhase::Camp);
    let xp: u32 = trace[0]["xp"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .sum();
    assert_eq!(game.progress().xp(), xp);
    assert_eq!(game.progress().pending(), None);
    assert!(game.step(0).is_err());
    assert_eq!(game.progress().xp(), xp);
    game.step(LEGEND_CONTINUE).unwrap();
    assert_eq!(game.phase(), LegendPhase::Battle);
    assert_eq!(game.location(), (0, 1));
    assert_eq!(game.progress().xp(), xp);
    assert_legend_frames(
        &mut game.battle().clone(),
        45,
        0,
        1,
        trace[1]["frames"].as_array().unwrap().iter().cloned(),
    );
}

#[test]
fn legend_batch_serial_parallel_and_selective_reset() {
    use astrals_sim::legend::{LegendBatch, LegendCampaign};
    fn fingerprint(env: &LegendCampaign) -> impl Eq + std::fmt::Debug + use<> {
        let battle = env.battle();
        (
            env.location(),
            env.phase(),
            env.progress(),
            battle.turn(),
            battle.actions(),
            battle.blocked_tiles(),
            battle.units().to_vec(),
            env.legal_actions().collect::<Vec<_>>(),
        )
    }
    let seeds: Vec<_> = (42..170).collect();
    let mut serial = LegendBatch::new(&seeds, 1).unwrap();
    let mut parallel = LegendBatch::new(&seeds, 8).unwrap();
    let mut left = vec![None; seeds.len()];
    let mut right = left.clone();
    for frame in 0..24 {
        let mut actions: Vec<_> = serial
            .environments()
            .iter()
            .enumerate()
            .map(|(i, env)| {
                let legal: Vec<_> = env.legal_actions().collect();
                (!legal.is_empty()).then(|| legal[(i * 17 + frame * 31) % legal.len()])
            })
            .collect();
        actions[0] = Some(u16::MAX);
        actions[1] = None;
        let before = fingerprint(serial.environments().first().unwrap());
        serial.step(&actions, &mut left).unwrap();
        parallel.step(&actions, &mut right).unwrap();
        assert_eq!(left, right);
        assert_eq!(
            left[0],
            Some(Err(astrals_sim::StepError::IllegalAction(u16::MAX)))
        );
        assert_eq!(left[1], None);
        assert_eq!(before, fingerprint(&serial.environments()[0]));
        for (lt, rt) in serial.environments().iter().zip(parallel.environments()) {
            assert_eq!(fingerprint(lt), fingerprint(rt));
        }
    }
    let before = fingerprint(&parallel.environments()[1]);
    let mut resets = vec![None; seeds.len()];
    resets[0] = Some(309);
    parallel.reset_selected(&resets).unwrap();
    assert_eq!(before, fingerprint(&parallel.environments()[1]));
    assert_eq!(
        fingerprint(&LegendCampaign::new(309)),
        fingerprint(&parallel.environments()[0])
    );
}

#[test]
fn legend_all_basic_rosters_match_original() {
    use astrals_sim::legend::LegendBattle;
    let mut rosters = BTreeSet::new();
    for line in include_str!("legend-rosters-oracle.jsonl").lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        let seed = row[0].as_u64().unwrap();
        let roster = std::array::from_fn(|i| row[1][i].as_str().unwrap());
        assert!(rosters.insert(roster.map(str::to_owned)));
        let mut battle = LegendBattle::for_basic_roster(seed, 0, 0, roster).unwrap();
        for (unit, id) in battle.units().iter().zip(roster) {
            assert_eq!(unit.job_id(), id);
        }
        assert_legend_frames(
            &mut battle,
            seed,
            0,
            0,
            row[2].as_array().unwrap().iter().cloned(),
        );
        assert!(battle.legal_actions().iter().next().is_none());
    }
    assert_eq!(rosters.len(), 64);
}

#[test]
fn full_unlock_camp_keeps_inventory_across_a_replayed_victory() {
    use astrals_sim::legend::{
        LEGEND_CONTINUE, LEGEND_OPEN_SCROLL, LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER,
        LegendCampaign, LegendPhase, LegendReward, legend_champions, legend_scroll_action,
    };
    let camp: Value = serde_json::from_str(include_str!("legend-linked-camp-oracle.json")).unwrap();
    let battles: Vec<Value> =
        serde_json::from_str(include_str!("legend-linked-oracle.json")).unwrap();
    let inventory = |game: &LegendCampaign| {
        let party = game.party().unwrap();
        json!([
            party.scrolls(),
            party
                .equipped()
                .iter()
                .map(|u| [u.owner, u.id])
                .collect::<Vec<_>>(),
            party.summons(),
        ])
    };
    let mut game = LegendCampaign::full_unlock(45);
    assert_eq!(game.phase(), LegendPhase::Draft);
    assert!(game.step(LEGEND_PICK_LEADER).is_err());
    for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
        let index = legend_champions()
            .iter()
            .position(|job| job.id == id)
            .unwrap();
        game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
    }
    game.step(LEGEND_PICK_LEADER + 2).unwrap();
    assert_eq!(inventory(&game), camp["start"]);
    for frame in battles[0]["frames"].as_array().unwrap().iter().skip(1) {
        game.step(frame[3].as_u64().unwrap() as u16).unwrap();
    }
    assert_eq!(game.phase(), LegendPhase::Camp);
    assert_eq!(game.progress().xp(), 37);
    assert_eq!(
        game.legal_actions().collect::<Vec<_>>(),
        [LEGEND_OPEN_SCROLL]
    );
    assert!(game.step(LEGEND_CONTINUE).is_err());
    game.step(LEGEND_OPEN_SCROLL).unwrap();
    let Some(LegendReward::Scrolls(offers)) = game.party().unwrap().reward() else {
        panic!("scroll reward expected");
    };
    assert_eq!(json!(offers), camp["scroll"][2]);
    let claim = legend_scroll_action(0, 0, 0).unwrap();
    assert!(game.legal_actions().any(|action| action == claim));
    game.step(claim).unwrap();
    assert_eq!(inventory(&game), camp["scroll"][6]);
    assert_eq!(game.legal_actions().collect::<Vec<_>>(), [LEGEND_CONTINUE]);
    game.step(LEGEND_CONTINUE).unwrap();
    assert_eq!(game.phase(), LegendPhase::Battle);
    assert_eq!(game.location(), (0, 1));
    assert_eq!(game.progress().xp(), 37);
    assert_eq!(inventory(&game), camp["scroll"][6]);
    assert_legend_frames(
        &mut game.battle().clone(),
        45,
        0,
        1,
        [camp["second_start"].clone()],
    );
}

#[test]
fn taking_last_rites_at_camp_changes_damage_in_the_next_battle() {
    use astrals_sim::legend::{
        LEGEND_CONTINUE, LEGEND_OPEN_SCROLL, LEGEND_OPEN_UPGRADE, LEGEND_PICK_CHAMPION,
        LEGEND_PICK_LEADER, LEGEND_PICK_UPGRADE, LegendCampaign, LegendPhase, LegendReward,
        legend_champions, legend_scroll_action,
    };
    let oracle: Value =
        serde_json::from_str(include_str!("legend-linked-upgrade-oracle.json")).unwrap();
    let seed = oracle["battles"][0][0][0].as_u64().unwrap();
    let mut game = LegendCampaign::full_unlock(seed);
    for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
        let index = legend_champions()
            .iter()
            .position(|job| job.id == id)
            .unwrap();
        game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
    }
    game.step(LEGEND_PICK_LEADER + 1).unwrap();
    let replay = |game: &mut LegendCampaign, encounter: usize, frame: &Value| {
        if let Some(action) = frame[3].as_u64() {
            assert_eq!(json!(game.legal_actions().collect::<Vec<_>>()), frame[2]);
            game.step(action as u16).unwrap();
        }
        assert_legend_frame_state(game.battle(), seed, 0, encounter, frame);
    };
    for frame in oracle["battles"][0].as_array().unwrap() {
        replay(&mut game, 0, frame);
    }
    assert_eq!(game.phase(), LegendPhase::Camp);
    game.step(LEGEND_OPEN_SCROLL).unwrap();
    let Some(LegendReward::Scrolls(offers)) = game.party().unwrap().reward() else {
        panic!("expected camp scroll reward");
    };
    assert_eq!(json!(offers), oracle["scroll"][2]);
    game.step(legend_scroll_action(0, 0, 0).unwrap()).unwrap();
    game.step(LEGEND_OPEN_UPGRADE).unwrap();
    let Some(LegendReward::Upgrades(offers)) = game.party().unwrap().reward() else {
        panic!("expected level-up upgrades after the first fight");
    };
    assert_eq!(
        json!(offers.iter().map(|u| [u.owner, u.id]).collect::<Vec<_>>()),
        oracle["upgrade"][2]
    );
    assert_eq!(offers[0].id, "LAST_RITES");
    assert_eq!(offers[2].id, "ICONOCLAST");
    let mut control = game.clone();
    game.step(LEGEND_PICK_UPGRADE).unwrap();
    control.step(LEGEND_PICK_UPGRADE + 2).unwrap();
    let party = game.party().unwrap();
    assert_eq!(
        json!([
            party.scrolls(),
            party
                .equipped()
                .iter()
                .map(|u| [u.owner, u.id])
                .collect::<Vec<_>>(),
            party.summons(),
        ]),
        oracle["upgrade"][4]
    );
    game.step(LEGEND_CONTINUE).unwrap();
    control.step(LEGEND_CONTINUE).unwrap();
    assert_eq!(game.location(), (0, 1));
    let frames = oracle["battles"][1].as_array().unwrap();
    for (index, frame) in frames.iter().enumerate() {
        replay(&mut game, 1, frame);
        if let Some(action) = frame[3].as_u64() {
            control.step(action as u16).unwrap();
        }
        if index + 1 != frames.len() {
            assert_eq!(game.battle().units(), control.battle().units());
        }
    }
    for index in [3, 5] {
        assert_eq!(
            game.battle().units()[index].health() + 4,
            control.battle().units()[index].health()
        );
    }
}

#[test]
fn gladiator_signature_earthshaker_matches_original() {
    use astrals_sim::legend::{
        LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LEGEND_FULL_OBS, LEGEND_PICK_CHAMPION,
        LEGEND_PICK_LEADER, LegendCampaign, legend_champions,
    };
    for line in include_str!("legend-earthshaker-oracle.jsonl").lines() {
        let frames: Vec<Value> = serde_json::from_str(line).unwrap();
        let seed = frames[0][0].as_u64().unwrap();
        let mut game = LegendCampaign::full_unlock(seed);
        for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
            let index = legend_champions()
                .iter()
                .position(|job| job.id == id)
                .unwrap();
            game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
        }
        game.step(LEGEND_PICK_LEADER + 2).unwrap();
        assert_eq!(game.party().unwrap().summons()[2], ["SKILL_EARTHSHAKER"]);
        let mut spent = false;
        for frame in frames {
            let index = frame[1].as_i64().unwrap();
            let legal = || {
                game.legal_actions()
                    .filter(|a| !(LEGEND_CAST_SCROLL..LEGEND_CAST_SUMMON).contains(a))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                json!(legal()),
                frame[2],
                "seed {seed}, before frame {index}"
            );
            if let Some(action) = frame[3].as_u64() {
                let action = action as u16;
                game.step(action).unwrap();
                if action >= LEGEND_CAST_SUMMON {
                    assert!(!spent);
                    spent = true;
                    assert!(game.step(action).is_err());
                }
            }
            if game.phase() == astrals_sim::legend::LegendPhase::Battle {
                let mut observation = [0; LEGEND_FULL_OBS];
                game.write_full_observation(&mut observation);
                assert_eq!(
                    observation[astrals_sim::legend::LEGEND_V4_OBS - 4],
                    i16::from(spent)
                );
                if spent {
                    assert!(!game.legal_actions().any(|a| a >= LEGEND_CAST_SUMMON));
                }
            }
            assert_legend_frame_state(game.battle(), seed, 0, 0, &frame);
        }
        assert!(spent);
    }
}

#[test]
fn acolyte_leader_rebirth_matches_original() {
    use astrals_sim::legend::{LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LegendCampaign};
    let mut game = None;
    for line in include_str!("legend-shibboleth-oracle.jsonl").lines() {
        let [frame, flags]: [Value; 2] = serde_json::from_str(line).unwrap();
        let seed = frame[0].as_u64().unwrap();
        let index = frame[1].as_i64().unwrap();
        if index == -1 {
            let mut fresh = LegendCampaign::full_unlock(seed);
            for champion in [10, 0, 6] {
                fresh.step(LEGEND_PICK_CHAMPION + champion).unwrap();
            }
            fresh.step(LEGEND_PICK_LEADER + 1).unwrap();
            game = Some(fresh);
        }
        let game = game.as_mut().unwrap();
        assert_legend_frames(&mut game.battle().clone(), seed, 0, 0, [frame.clone()]);
        if index >= 0 {
            game.step(frame[3].as_u64().unwrap() as u16).unwrap();
        }
        assert_eq!(
            json!(
                game.battle().units()[..3]
                    .iter()
                    .map(|u| u.has_rebirth())
                    .collect::<Vec<_>>()
            ),
            flags,
            "rebirth flags for seed {seed}, frame {index}"
        );
    }
}

#[test]
fn legend_guard_and_rush_match_original_through_next_battle() {
    use astrals_sim::legend::{
        LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LEGEND_CONTINUE, LEGEND_OPEN_SCROLL,
        LEGEND_OPEN_UPGRADE, LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LEGEND_PICK_UPGRADE,
        LEGEND_SKIP_SCROLL, LegendCampaign, LegendPhase,
    };
    let mut saw_protect_consumed = false;
    let mut saw_long_movement = false;
    for line in include_str!("legend-scroll-oracle.jsonl").lines() {
        let oracle: Value = serde_json::from_str(line).unwrap();
        let seed = oracle["seed"].as_u64().unwrap();
        let mut game = LegendCampaign::full_unlock(seed);
        for index in [2, 0, 6] {
            game.step(LEGEND_PICK_CHAMPION + index).unwrap();
        }
        game.step(LEGEND_PICK_LEADER + 2).unwrap();
        for (encounter, battle) in oracle["battles"].as_array().unwrap().iter().enumerate() {
            let frames = battle["frames"].as_array().unwrap();
            let scrolls = battle["scrolls"].as_array().unwrap();
            assert_eq!(frames.len(), scrolls.len());
            for (frame, scroll) in frames.iter().zip(scrolls) {
                assert_eq!(frame[0], scroll[0]);
                assert_eq!(frame[1], scroll[1]);
                if let Some(action) = frame[3].as_u64() {
                    let action = action as u16;
                    let index = frame[1].as_i64().unwrap();
                    assert_eq!(
                        json!(game.legal_actions().collect::<Vec<_>>()),
                        frame[2],
                        "legal actions at seed {seed} encounter {encounter} frame {index}"
                    );
                    let units = game.battle().units();
                    let protected = units[1].has_protect();
                    if (1..94).contains(&action) {
                        let actor = usize::from((action - 1) / 31);
                        let destination = usize::from((action - 1) % 31);
                        let start = units[actor].tile();
                        // An action absent before Rush demonstrates its extended mask.
                        if encounter == 0 && index == 2 && destination != usize::from(start) {
                            saw_long_movement |=
                                !frames[2][2].as_array().unwrap().contains(&json!(action));
                        }
                    }
                    game.step(action).unwrap();
                    saw_protect_consumed |= protected && !game.battle().units()[1].has_protect();
                    if (LEGEND_CAST_SCROLL..LEGEND_CAST_SUMMON).contains(&action) {
                        let before = game.legal_actions().collect::<Vec<_>>();
                        assert!(game.step(action).is_err());
                        assert_eq!(game.legal_actions().collect::<Vec<_>>(), before);
                    }
                }
                assert_legend_frame_state(game.battle(), seed, 0, encounter, frame);
                assert_eq!(json!(game.party().unwrap().scrolls()), scroll[2]);
                let champions = &game.battle().units()[..3];
                assert_eq!(
                    json!(
                        champions
                            .iter()
                            .map(|u| u.has_protect())
                            .collect::<Vec<_>>()
                    ),
                    scroll[3]
                );
                assert_eq!(
                    json!(champions.iter().map(|u| u.haste()).collect::<Vec<_>>()),
                    scroll[4]
                );
            }
            if let Some(xp) = battle["xp"].as_array() {
                assert_eq!(game.phase(), LegendPhase::Camp);
                assert_eq!(
                    u64::from(game.progress().xp()),
                    xp.iter().map(|v| v.as_u64().unwrap()).sum::<u64>()
                );
                game.step(LEGEND_OPEN_SCROLL).unwrap();
                game.step(LEGEND_SKIP_SCROLL).unwrap();
                while game
                    .legal_actions()
                    .any(|action| action == LEGEND_OPEN_UPGRADE)
                {
                    game.step(LEGEND_OPEN_UPGRADE).unwrap();
                    game.step(LEGEND_PICK_UPGRADE).unwrap();
                }
                game.step(LEGEND_CONTINUE).unwrap();
            }
        }
    }
    assert!(saw_protect_consumed);
    assert!(saw_long_movement);
}

#[test]
fn templar_leader_inquisition_matches_original() {
    use astrals_sim::legend::{
        LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LegendCampaign, legend_champions,
    };

    let seed = 42;
    let mut game = LegendCampaign::full_unlock(seed);
    for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
        let index = legend_champions()
            .iter()
            .position(|job| job.id == id)
            .unwrap();
        game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
    }
    game.step(LEGEND_PICK_LEADER).unwrap();
    for line in include_str!("legend-inquisition-oracle.jsonl").lines() {
        let [frame, revenge]: [Value; 2] = serde_json::from_str(line).unwrap();
        if let Some(action) = frame[3].as_u64() {
            let basic = game.battle().legal_actions().iter().collect::<Vec<_>>();
            assert_eq!(json!(basic), frame[2], "before frame {}", frame[1]);
            game.step(action as u16).unwrap();
        }
        assert_legend_frame_state(game.battle(), seed, 0, 0, &frame);
        let actual = game.battle().units()[..3]
            .iter()
            .map(|unit| unit.revenge())
            .collect::<Vec<_>>();
        assert_eq!(json!(actual), revenge[1], "after frame {}", frame[1]);
    }
}

#[test]
fn gladiator_leader_war_cry_matches_original() {
    use astrals_sim::legend::{
        LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER,
        LegendCampaign, LegendPhase, legend_champions,
    };
    for line in include_str!("legend-warcry-oracle.jsonl").lines() {
        let frames: Vec<[Value; 3]> = serde_json::from_str(line).unwrap();
        let seed = frames[0][0][0].as_u64().unwrap();
        let mut game = LegendCampaign::full_unlock(seed);
        for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
            let index = legend_champions()
                .iter()
                .position(|job| job.id == id)
                .unwrap();
            game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
        }
        game.step(LEGEND_PICK_LEADER + 2).unwrap();
        for [frame, speed, expected_legal] in frames {
            let index = frame[1].as_i64().unwrap();
            if let Some(action) = frame[3].as_u64() {
                game.step(action as u16).unwrap();
            }
            assert_legend_frame_state(game.battle(), seed, 0, 0, &frame);
            let units = &game.battle().units()[..3];
            assert_eq!(
                json!(
                    units
                        .iter()
                        .map(|unit| u8::from(unit.has_speed_up()))
                        .collect::<Vec<_>>()
                ),
                speed,
                "speed after frame {index}, seed {seed}",
            );
            let actual_legal: Vec<_> = if game.phase() == LegendPhase::Battle {
                game.legal_actions()
                    .filter(|a| !(LEGEND_CAST_SCROLL..LEGEND_CAST_SUMMON).contains(a))
                    .collect()
            } else {
                Vec::new()
            };
            assert_eq!(
                json!(actual_legal),
                expected_legal,
                "actions after frame {index}, seed {seed}"
            );
        }
    }
}

#[test]
fn acolyte_signature_open_the_gate_matches_original() {
    use astrals_sim::legend::{
        LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER,
        LegendCampaign, LegendPhase, legend_champions,
    };
    for line in include_str!("legend-open-gate-oracle.jsonl").lines() {
        let frames: Vec<[Value; 2]> = serde_json::from_str(line).unwrap();
        let seed = frames[0][0][0].as_u64().unwrap();
        let mut game = LegendCampaign::full_unlock(seed);
        for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
            let index = legend_champions()
                .iter()
                .position(|job| job.id == id)
                .unwrap();
            game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
        }
        game.step(LEGEND_PICK_LEADER + 1).unwrap();
        assert_eq!(game.party().unwrap().summons()[1], ["SKILL_OPEN_THE_GATE"]);
        for [frame, expected_legal] in frames {
            let index = frame[1].as_i64().unwrap();
            if let Some(action) = frame[3].as_u64() {
                game.step(action as u16).unwrap();
            }
            assert_legend_frame_state(game.battle(), seed, 0, 0, &frame);
            let actual_legal: Vec<_> = if game.phase() == LegendPhase::Battle {
                game.legal_actions()
                    .filter(|a| !(LEGEND_CAST_SCROLL..LEGEND_CAST_SUMMON).contains(a))
                    .collect()
            } else {
                Vec::new()
            };
            assert_eq!(
                json!(actual_legal),
                expected_legal,
                "actions after frame {index}, seed {seed}"
            );
        }
    }
}

#[test]
fn legend_cross_region_campaign_and_summon_branches_match_original() {
    assert_full_campaign_replay(include_str!("legend-cross-region-oracle.jsonl"), false);
}

#[test]
fn full_legend_campaign_matches_original_through_final_boss() {
    assert_full_campaign_replay(include_str!("legend-full-campaign-oracle.jsonl"), true);
}

fn assert_full_campaign_replay(trace: &str, complete: bool) {
    use astrals_sim::legend::{
        LEGEND_CONTINUE, LEGEND_FULL_OBS, LEGEND_OPEN_SCROLL, LEGEND_OPEN_SUMMON,
        LEGEND_OPEN_UPGRADE, LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LEGEND_PICK_SUMMON,
        LEGEND_PICK_UPGRADE, LEGEND_SKIP_SCROLL, LegendCampaign, LegendParty, LegendPhase,
        LegendReward, legend_champions, legend_scroll_action,
    };
    let seed = 70368744178741;
    let setup = LegendSetup::from_seed(seed);
    let mut game = LegendCampaign::full_unlock(seed);
    for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
        let index = legend_champions()
            .iter()
            .position(|job| job.id == id)
            .unwrap();
        game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
    }
    game.step(LEGEND_PICK_LEADER + 1).unwrap();
    let inventory = |party: &LegendParty| {
        json!([
            party.scrolls(),
            party
                .equipped()
                .iter()
                .map(|u| [u.owner, u.id])
                .collect::<Vec<_>>(),
            party.summons(),
        ])
    };
    let mut reverse_polarity_start = None;
    let mut verified_splits = 0;
    let mut actions = 0;
    assert_eq!(trace.lines().count(), if complete { 12 } else { 8 });
    for (i, row) in trace.lines().enumerate() {
        let expected: Value = serde_json::from_str(row).unwrap();
        if !complete && i == 3 {
            reverse_polarity_start = Some(game.clone());
        } else if !complete && i == 7 {
            game = reverse_polarity_start.take().unwrap();
        }
        let (region, encounter) = game.location();
        assert_eq!(
            json!([
                region,
                encounter,
                setup.encounter(region, encounter).unwrap().scenario_index,
                inventory(game.party().unwrap()),
            ]),
            expected["encounter"]
        );
        let mut last_skill_code = 0;
        for pair in expected["frames"].as_array().unwrap() {
            let frame = &pair[0];
            assert_eq!(frame[0], seed);
            if let Some(action) = frame[3].as_u64() {
                let legal: Vec<_> = game.legal_actions().collect();
                assert_eq!(
                    json!(legal),
                    frame[2],
                    "mask at {region}/{encounter}, frame {}",
                    frame[1]
                );
                game.step(action as u16).unwrap();
                actions += 1;
                if !complete && i == 6 && frame[1] == 10 {
                    assert_eq!(game.phase(), LegendPhase::Battle);
                    assert_eq!(frame[5][0], json!([7, 2, "SLIME"]));
                    assert_eq!(frame[5][2], json!([16, 2, "SLIME"]));
                    verified_splits += 1;
                }
            }
            assert_legend_frame_state(game.battle(), seed, region, encounter, frame);
            let champions = &game.battle().units()[..3];
            assert_eq!(
                json!(
                    champions
                        .iter()
                        .map(|unit| unit.speed_up())
                        .collect::<Vec<_>>()
                ),
                pair[1]
            );
            if complete {
                assert_eq!(
                    json!(
                        champions
                            .iter()
                            .map(|unit| unit.has_rebirth())
                            .collect::<Vec<_>>()
                    ),
                    pair[2],
                    "Rebirth at {region}/{encounter}, frame {}",
                    frame[1]
                );
                assert_eq!(
                    json!([
                        game.party().unwrap().scrolls(),
                        champions
                            .iter()
                            .map(|unit| unit.has_protect())
                            .collect::<Vec<_>>(),
                        champions
                            .iter()
                            .map(|unit| unit.haste())
                            .collect::<Vec<_>>(),
                    ]),
                    pair[3],
                    "scrolls and modifiers at {region}/{encounter}, frame {}",
                    frame[1]
                );
            }
            let mut observation = [0; LEGEND_FULL_OBS];
            game.write_full_observation(&mut observation);
            if game.phase() == LegendPhase::Battle {
                assert_eq!(observation[444], frame[4][3].as_i64().unwrap() as i16);
                for unit in game
                    .battle()
                    .units()
                    .iter()
                    .filter(|unit| unit.health() > 0)
                {
                    let modifier = 288 + usize::from(unit.tile()) * 5;
                    assert_eq!(observation[modifier + 1], unit.revenge() as i16);
                }
                if frame[3].is_null() || frame[3] == 0 {
                    assert_eq!(observation[443], last_skill_code);
                }
                last_skill_code = observation[443];
            } else {
                assert_eq!(observation[288..], [0; LEGEND_FULL_OBS - 288]);
            }
            for unit in champions.iter().filter(|unit| unit.health() > 0) {
                let flags = observation[8 + usize::from(unit.tile()) * 7 + 6];
                assert_eq!(flags >> 8, unit.speed_up().min(127) as i16);
                assert_eq!((flags >> 7) & 1, i16::from(unit.has_speed_up()));
            }
        }
        if !complete && i >= 6 {
            assert_eq!(game.phase(), LegendPhase::Battle);
            continue;
        }
        let final_battle = complete && i == 11;
        assert_eq!(
            game.phase(),
            if final_battle {
                LegendPhase::Victory
            } else {
                LegendPhase::Camp
            }
        );
        let xp = game.battle().victory_xp().unwrap();
        assert_eq!(
            json!([
                xp.astrals,
                xp.minions,
                xp.overkill,
                xp.survivors,
                xp.efficiency
            ]),
            expected["legend_xp"]
        );
        assert_eq!(
            json!([game.progress().xp(), game.progress().level()]),
            expected["progress"]
        );
        if final_battle {
            assert_eq!(
                expected["victory"],
                json!([4, game.progress().xp(), game.progress().level()])
            );
            assert!(game.legal_actions().next().is_none());
            break;
        }
        for entry in expected["camp"].as_array().unwrap() {
            let action = match entry[0].as_str().unwrap() {
                "scroll" => {
                    game.step(LEGEND_OPEN_SCROLL).unwrap();
                    let Some(LegendReward::Scrolls(offers)) = game.party().unwrap().reward() else {
                        panic!("expected scroll offers");
                    };
                    assert_eq!(json!(offers), entry[2]);
                    entry[3].as_u64().map_or(LEGEND_SKIP_SCROLL, |side| {
                        legend_scroll_action(
                            side as usize,
                            entry[4].as_u64().unwrap() as u8,
                            entry[5].as_u64().unwrap() as u8,
                        )
                        .unwrap()
                    })
                }
                "summon" => {
                    game.step(LEGEND_OPEN_SUMMON).unwrap();
                    let Some(LegendReward::Summons { owner, offers }) =
                        game.party().unwrap().reward()
                    else {
                        panic!("expected summon offers");
                    };
                    assert_eq!(json!([owner, offers]), json!([entry[1], entry[2]]));
                    LEGEND_PICK_SUMMON + entry[3].as_u64().unwrap() as u16
                }
                "upgrade" => {
                    game.step(LEGEND_OPEN_UPGRADE).unwrap();
                    let Some(LegendReward::Upgrades(offers)) = game.party().unwrap().reward()
                    else {
                        panic!("expected upgrade offers");
                    };
                    assert_eq!(
                        json!(offers.iter().map(|u| [u.owner, u.id]).collect::<Vec<_>>()),
                        entry[2]
                    );
                    LEGEND_PICK_UPGRADE
                        + offers
                            .iter()
                            .position(|u| u.id == entry[3].as_str().unwrap())
                            .unwrap() as u16
                }
                kind => panic!("unexpected camp reward {kind}"),
            };
            game.step(action).unwrap();
            assert_eq!(
                inventory(game.party().unwrap()),
                *entry.as_array().unwrap().last().unwrap()
            );
        }
        game.step(LEGEND_CONTINUE).unwrap();
    }
    if complete {
        assert_eq!(actions, 128);
        assert_eq!(game.phase(), LegendPhase::Victory);
    } else {
        assert_eq!(verified_splits, 1);
    }
}
