use astrals_sim::legend::{
    LEGEND_FULL_OBS, LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LEGEND_SKIP_SCROLL, LegendCampaign,
    LegendPhase, LegendReward, legend_champions, legend_one_step_action, legend_tactical_action,
};
use rayon::prelude::*;
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    time::Instant,
};

#[derive(serde::Serialize)]
struct Decision {
    observation: Vec<i16>,
    legal: Vec<u16>,
    action: u16,
}

#[derive(serde::Serialize)]
struct Episode {
    seed: u64,
    cleared: usize,
    steps: usize,
    truncated: bool,
    decisions: Vec<Decision>,
}

fn take_action(campaign: &mut LegendCampaign, action: u16, decisions: Option<&mut Vec<Decision>>) {
    if let Some(decisions) = decisions {
        let mut observation = [0; LEGEND_FULL_OBS];
        campaign.write_full_observation(&mut observation);
        decisions.push(Decision {
            observation: observation.to_vec(),
            legal: campaign.legal_actions().collect(),
            action,
        });
    }
    campaign.step(action).unwrap();
}

fn run(seed: u64, planner_seed: u64, record: bool, one_step: bool) -> Episode {
    let mut campaign = LegendCampaign::full_unlock(seed);
    let mut decisions = Vec::new();
    for id in ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"] {
        let index = legend_champions()
            .iter()
            .position(|job| job.id == id)
            .unwrap();
        take_action(
            &mut campaign,
            LEGEND_PICK_CHAMPION + index as u16,
            record.then_some(&mut decisions),
        );
    }
    take_action(
        &mut campaign,
        LEGEND_PICK_LEADER + 1,
        record.then_some(&mut decisions),
    );
    let mut steps = 4;
    while steps < 1024 {
        let action = match campaign.phase() {
            LegendPhase::Battle => {
                let sample =
                    planner_seed.wrapping_add((steps as u64).wrapping_mul(0x9e3779b97f4a7c15));
                if one_step {
                    legend_one_step_action(&campaign, sample).unwrap()
                } else {
                    legend_tactical_action(&campaign, sample).unwrap()
                }
            }
            LegendPhase::Camp => {
                let party = campaign.party().unwrap();
                if matches!(party.reward(), Some(LegendReward::Scrolls(_))) {
                    campaign
                        .legal_actions()
                        .find(|&a| a != LEGEND_SKIP_SCROLL)
                        .unwrap_or(LEGEND_SKIP_SCROLL)
                } else {
                    campaign.legal_actions().next().unwrap()
                }
            }
            LegendPhase::Defeat | LegendPhase::Victory => break,
            LegendPhase::Draft => unreachable!(),
        };
        take_action(&mut campaign, action, record.then_some(&mut decisions));
        steps += 1;
    }
    let (region, encounter) = campaign.location();
    let cleared = region * 3
        + encounter
        + usize::from(matches!(
            campaign.phase(),
            LegendPhase::Victory | LegendPhase::Camp
        ));
    let truncated = !matches!(campaign.phase(), LegendPhase::Victory | LegendPhase::Defeat);
    Episode {
        seed,
        cleared,
        steps,
        truncated,
        decisions,
    }
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let one_step = args.first().is_some_and(|arg| arg == "--one-step");
    if one_step {
        args.remove(0);
    }
    assert!(
        args.len() <= 4,
        "usage: legend-baseline [--one-step] [episodes] [start-seed] [workers] [new-dataset.jsonl]"
    );
    let parse = |index: usize, default| {
        args.get(index)
            .map_or(default, |arg| arg.parse::<u64>().expect("integer"))
    };
    let episodes = parse(0, 128);
    let seed = parse(1, 1 << 42);
    let workers = parse(2, 8) as usize;
    let mut dataset = args
        .get(3)
        .map(|path| {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .map(BufWriter::new)
        })
        .transpose()?;
    let record = dataset.is_some();
    assert!(episodes > 0 && workers > 0 && seed.checked_add(episodes - 1).is_some());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let start = Instant::now();
    let mut histogram = [0; 13];
    let mut truncated = 0;
    let mut steps = 0;
    // Stream bounded blocks so large demonstration collections do not retain every episode.
    for start in (0..episodes).step_by(64) {
        let end = start.saturating_add(64).min(episodes);
        let rows = pool.install(|| {
            (start..end)
                .into_par_iter()
                .map(|index| run(seed + index, index ^ 0xfe34f99b16072e9c, record, one_step))
                .collect::<Vec<_>>()
        });
        for row in rows {
            histogram[row.cleared] += 1;
            truncated += usize::from(row.truncated);
            steps += row.steps;
            if let Some(writer) = &mut dataset {
                serde_json::to_writer(&mut *writer, &row)?;
                writer.write_all(b"\n")?;
            }
        }
    }
    if let Some(writer) = &mut dataset {
        writer.flush()?;
    }
    println!(
        "{}",
        serde_json::json!({
            "episodes": episodes, "seed": seed, "workers": workers,
            "search_depth": if one_step { 1 } else { 2 },
            "wins": histogram[12], "cleared_encounters_histogram": histogram,
            "truncated": truncated, "steps": steps,
            "seconds": start.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}
