#[path = "../legend_bench.rs"]
mod legend_bench;

use astrals_sim::batch::Batch;
use astrals_sim::{ArenaUpgrade, Environment, fold_observation, policy_action};
use serde_json::json;
use std::io::{self, Write};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    if mode == "legend-campaign-bench" {
        return legend_bench::run(args);
    }
    if mode == "batch-bench" {
        let slots = args.next().map_or(Ok(128), |s| s.parse())?;
        let workers = args.next().map_or(Ok(8), |s| s.parse())?;
        let repeats = args.next().map_or(Ok(4096), |s| s.parse())?;
        if slots == 0 || workers == 0 || repeats == 0 || args.next().is_some() {
            return Err(
                "Usage: astrals batch-bench [slots=128] [workers=8] [episodes-per-slot=4096]"
                    .into(),
            );
        }
        return batch_bench(slots, workers, repeats);
    }
    if !matches!(
        mode.as_str(),
        "replay" | "bench" | "fire-replay" | "fire-bench" | "map-replay" | "map-bench"
    ) {
        return Err(concat!(
            "Usage: astrals replay|bench|fire-replay|fire-bench [episodes=1] [seed=42]\n",
            "       astrals map-replay|map-bench <episodes> <seed> <map-index>"
        )
        .into());
    }
    let episodes: usize = args.next().map_or(Ok(1), |s| s.parse())?;
    let seed: u64 = args.next().map_or(Ok(42), |s| s.parse())?;
    let map = if mode.starts_with("map-") {
        Some(
            args.next()
                .ok_or("map modes require a zero-based map index")?
                .parse::<usize>()?,
        )
    } else {
        None
    };
    if episodes == 0 || seed.checked_add(episodes as u64 - 1).is_none() || args.next().is_some() {
        return Err("expected a positive count and a seed range that fits u64".into());
    }
    let trace = mode.ends_with("replay");
    let fire = mode.starts_with("fire-") || map.is_some();
    let mut env = if let Some(map) = map {
        Environment::squire_ruins(seed, map, ArenaUpgrade::None)
            .ok_or_else(|| format!("unknown Squire Ruins map index {map}"))?
    } else if fire {
        Environment::fire_waves(seed)
    } else {
        Environment::new(seed)
    };
    if !trace {
        let mut policy = seed as u32;
        while let Some(action) = policy_action(&mut policy, env.legal_actions()) {
            std::hint::black_box(env.step(action)?);
        }
    }
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let start = Instant::now();
    let mut steps = 0;
    let mut digest = 0;
    for ep in 0..episodes {
        env.reset(seed + ep as u64);
        let mut policy = (seed + ep as u64) as u32;
        let mut i = 0;
        loop {
            let legal = env.legal_actions();
            let Some(action) = policy_action(&mut policy, legal) else {
                break;
            };
            env.step(action)?;
            let state = env.observation();
            digest = fold_observation(digest, action, state);
            if fire {
                digest = digest
                    .wrapping_mul(31)
                    .wrapping_add(env.wisps().count() as u32);
                for (tile, hp) in env.wisps() {
                    digest = digest.wrapping_mul(31).wrapping_add(u32::from(tile));
                    digest = digest.wrapping_mul(31).wrapping_add(u32::from(hp));
                }
            }
            if trace {
                let ids: Vec<_> = legal.iter().collect();
                let mut row = json!([ep, i, ids, action, state]);
                if fire {
                    row.as_array_mut()
                        .unwrap()
                        .push(json!(env.wisps().collect::<Vec<_>>()));
                }
                writeln!(out, "{row}")?;
            }
            i += 1;
        }
        steps += i;
    }
    writeln!(
        out,
        "{}",
        json!({"steps": steps, "digest": digest, "seconds": start.elapsed().as_secs_f64()})
    )?;
    out.flush()?;
    Ok(())
}

fn batch_bench(
    slots: usize,
    workers: usize,
    repeats: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let seeds: Vec<_> = (0..slots as u64).map(|s| s + 42).collect();
    let mut batch = Batch::new(&seeds, workers)?;
    let _ = batch.map_environments(|_, e| std::hint::black_box(e.observation()));
    let start = Instant::now();
    let runs = batch.map_environments(|slot, env| {
        let mut count = 0;
        let mut digest = 0;
        for ep in 0..repeats {
            let seed = seeds[slot].wrapping_add((ep as u64).wrapping_mul(slots as u64));
            env.reset(seed);
            let mut policy = seed as u32;
            while let Some(action) = astrals_sim::policy_action(&mut policy, env.legal_actions()) {
                env.step(action).unwrap();
                digest = fold_observation(digest, action, env.observation());
                count += 1;
            }
        }
        (count, digest)
    });
    let seconds = start.elapsed().as_secs_f64();
    let steps: usize = runs.iter().map(|r| r.0).sum();
    let digest = runs
        .iter()
        .fold(0u32, |d, r| d.wrapping_mul(31).wrapping_add(r.1));
    println!(
        "{}",
        json!({"slots": slots, "workers": batch.workers(), "episodes": slots * repeats,
        "steps": steps, "digest": digest, "seconds": seconds, "steps_per_second": steps as f64 / seconds})
    );
    Ok(())
}
