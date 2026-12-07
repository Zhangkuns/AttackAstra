use astrals_sim::legend::{
    LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LegendCampaign, LegendPhase, LegendSetup,
    legend_champions,
};
use rayon::prelude::*;
use serde_json::json;
use std::error::Error;
use std::time::{Duration, Instant};

const FIXTURE: &str = include_str!("../tests/legend-full-campaign.args");
const DIGEST: u32 = 3_110_278_213;

struct Encounter {
    battle: Vec<u16>,
    camp: Vec<u16>,
    initial_roster: usize,
}

struct Replay {
    seed: u64,
    draft: [u16; 4],
    encounters: Vec<Encounter>,
}

impl Replay {
    fn load() -> Self {
        let mut lines = FIXTURE.lines();
        let seed = lines.next().unwrap().parse().unwrap();
        let setup = LegendSetup::from_seed(seed);
        let mut draft = [LEGEND_PICK_LEADER + 1; 4];
        for (i, id) in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"]
            .into_iter()
            .enumerate()
        {
            draft[i] = LEGEND_PICK_CHAMPION
                + legend_champions()
                    .iter()
                    .position(|job| job.id == id)
                    .unwrap() as u16;
        }
        let parse = |text: &str| {
            text.split(',')
                .filter(|text| !text.is_empty())
                .map(|action| action.parse().unwrap())
                .collect()
        };
        let encounters = lines
            .enumerate()
            .map(|(i, line)| {
                let (battle, camp) = line.split_once(':').unwrap();
                Encounter {
                    battle: parse(battle),
                    camp: parse(camp),
                    initial_roster: 3 + setup.encounter(i / 3, i % 3).unwrap().enemies.len(),
                }
            })
            .collect();
        Self {
            seed,
            draft,
            encounters,
        }
    }

    fn run(&self) -> Duration {
        let mut game = LegendCampaign::full_unlock(self.seed);
        let mut digest = 0u32;
        let mut combat_time = Duration::ZERO;
        let mut extras = Vec::new();
        let mut legal = Vec::new();
        for action in self.draft {
            game.step(action).unwrap();
        }
        for encounter in &self.encounters {
            let start = Instant::now();
            for &action in &encounter.battle {
                legal.clear();
                legal.extend(game.legal_actions());
                assert!(legal.contains(&action));
                game.step(action).unwrap();
                let battle = game.battle();
                let mut fold = |value| digest = digest.wrapping_mul(31).wrapping_add(value);
                fold(action.into());
                fold(legal.len() as u32);
                for &candidate in &legal {
                    fold(candidate.into());
                }
                fold(battle.turn());
                fold(battle.outcome() as u32);
                fold(battle.actions() as u32);
                fold(battle.overkill());
                for unit in &battle.units()[..encounter.initial_roster] {
                    let [x, y] = battle.board().coords[usize::from(unit.tile())];
                    fold(x as u32);
                    fold(y as u32);
                    fold(unit.health().into());
                    fold(unit.used().into());
                }
                fold(battle.blocked_tiles());
                extras.clear();
                extras.extend(
                    battle.units()[encounter.initial_roster..]
                        .iter()
                        .filter(|unit| unit.health() > 0)
                        .map(|unit| (unit.tile(), unit.health())),
                );
                extras.sort_unstable_by_key(|entry| entry.0);
                fold(extras.len() as u32);
                for &(tile, health) in &extras {
                    fold(tile.into());
                    fold(health.into());
                }
            }
            combat_time += start.elapsed();
            for &action in &encounter.camp {
                game.step(action).unwrap();
            }
        }
        assert_eq!(game.phase(), LegendPhase::Victory);
        assert_eq!((game.progress().xp(), game.progress().level()), (818, 6));
        assert_eq!(digest, DIGEST);
        combat_time
    }
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let slots: usize = args.next().map_or(Ok(128), |s| s.parse())?;
    let workers: usize = args.next().map_or(Ok(8), |s| s.parse())?;
    let repeats: usize = args.next().map_or(Ok(32), |s| s.parse())?;
    let campaigns = slots
        .checked_mul(repeats)
        .ok_or("campaign count overflow")?;
    if campaigns == 0 || workers == 0 || args.next().is_some() {
        return Err(
            "Usage: astrals legend-campaign-bench [slots=128] [workers=8] [campaigns-per-slot=32]"
                .into(),
        );
    }
    let replay = Replay::load();
    let steps_per_campaign: usize = replay
        .encounters
        .iter()
        .map(|encounter| encounter.battle.len())
        .sum();
    let steps = campaigns
        .checked_mul(steps_per_campaign)
        .ok_or("step count overflow")?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    replay.run();
    let start = Instant::now();
    let combat_time: Duration = pool.install(|| {
        (0..slots)
            .into_par_iter()
            .map(|_| (0..repeats).map(|_| replay.run()).sum::<Duration>())
            .sum()
    });
    let campaign_seconds = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({"slots": slots, "workers": workers, "campaigns": campaigns, "steps": steps,
        "steps_per_campaign": steps_per_campaign, "digest": DIGEST, "xp": 818, "level": 6,
        "campaign_seconds": campaign_seconds, "combat_worker_seconds": combat_time.as_secs_f64(),
        "steps_per_second": steps as f64 / campaign_seconds})
    );
    Ok(())
}
