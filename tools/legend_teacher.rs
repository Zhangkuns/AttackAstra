//! Deep-search teacher trial on the shared Legend evaluation cohort.
//!
//! Each campaign starts from the environment's random legal roster. The first
//! policy action is the captain draft. Battle decisions use stochastic beam
//! search; camp decisions use the rule teacher.

use astrals_sim::legend::{
    BattleTeacher, CampaignStats, SearchConfig, TEAM_SEED_SALT, mix_seed, play_campaign,
};
use rayon::prelude::*;
use serde_json::json;
use std::time::Instant;

// Same ordered campaign seeds as python/legend_cohort.py, but with teacher search.
const COHORT: &str = "dagger-ablation-10k-heldout-v1";
const SEED_BASE: u64 = 85_000_000_000_000;
const EPISODES: u64 = 10_000;

struct Args {
    teacher: BattleTeacher,
    teacher_name: String,
    episodes: u64,
    seed: u64,
    workers: usize,
    max_decisions: usize,
    split: String,
    rows: Option<String>,
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut policy = "deep".to_string();
    let mut config_name = "standard".to_string();
    let mut episodes = EPISODES;
    let mut seed = SEED_BASE;
    let mut workers = 32usize;
    let mut max_decisions = 512usize;
    let mut split = None;
    let mut rows = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--policy" => policy = args.next().expect("policy name"),
            "--config" => config_name = args.next().expect("config name"),
            "--episodes" => episodes = args.next().unwrap().parse().unwrap(),
            "--seed" => seed = args.next().unwrap().parse().unwrap(),
            "--workers" => workers = args.next().unwrap().parse().unwrap(),
            "--max-decisions" => max_decisions = args.next().unwrap().parse().unwrap(),
            "--split" => split = Some(args.next().unwrap()),
            "--rows" => rows = Some(args.next().unwrap()),
            other => panic!("unknown argument {other}"),
        }
    }
    let config = SearchConfig::named(&config_name).expect("light|standard|deep");
    let teacher = match policy.as_str() {
        "deep" => BattleTeacher::Deep(config),
        "tactical" => BattleTeacher::Tactical,
        "one-step" => BattleTeacher::OneStep,
        other => panic!("unknown policy {other}"),
    };
    assert!(episodes > 0 && episodes != 256 && workers > 0);
    assert!(seed.checked_add(episodes - 1).is_some());
    let full = seed == SEED_BASE && episodes == EPISODES && max_decisions == 512;
    let split = split.unwrap_or_else(|| if full { COHORT } else { "diagnostic" }.to_string());
    assert!(!matches!(split.as_str(), "dev2" | "final"));
    assert!(split != COHORT || full);
    Args {
        teacher,
        teacher_name: format!("{policy}:{config_name}"),
        episodes,
        seed,
        workers,
        max_decisions,
        split,
        rows,
    }
}

#[cfg(test)]
#[test]
fn cohort_matches_heldout_spec() {
    let spec: serde_json::Value = serde_json::from_str(include_str!(
        "../harness/experiments/dagger-ablation-10k-heldout-v1/spec.json"
    ))
    .unwrap();
    assert_eq!(spec["id"], COHORT);
    assert_eq!(spec["config"]["seed_base"], SEED_BASE);
    assert_eq!(spec["config"]["episodes"], EPISODES);
}

#[derive(Default)]
struct Aggregate {
    histogram: [u64; 13],
    wins: u64,
    truncated: u64,
    decisions: u64,
    expansions: u64,
    rosters: std::collections::BTreeMap<[String; 3], u64>,
    leaders: [u64; 3],
    cleared_sum: u64,
    seconds: f64,
}

fn flush_rows(path: &str, rows: &mut Vec<serde_json::Value>) {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("rows output");
    for row in rows.drain(..) {
        writeln!(file, "{row}").expect("rows write");
    }
}

fn merge(aggregate: &mut Aggregate, stats: CampaignStats, roster: [&str; 3], leader: usize) {
    let cleared = stats.cleared.min(12);
    aggregate.histogram[cleared] += 1;
    aggregate.wins += u64::from(stats.victory);
    aggregate.truncated += u64::from(stats.truncated);
    aggregate.decisions += stats.decisions as u64;
    aggregate.expansions += stats.search_expansions;
    aggregate.cleared_sum += cleared as u64;
    aggregate.seconds = aggregate.seconds.max(0.0);
    let key = roster.map(str::to_string);
    *aggregate.rosters.entry(key).or_default() += 1;
    if leader < 3 {
        aggregate.leaders[leader] += 1;
    }
}

fn main() {
    let args = parse_args();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers)
        .build()
        .unwrap();
    let started = Instant::now();
    let mut aggregate = Aggregate::default();
    let mut episode_seconds = 0.0f64;
    let mut row_lines = Vec::new();
    let mut blocks = 0usize;
    for start in (0..args.episodes).step_by(32) {
        let end = (start + 32).min(args.episodes);
        let rows = pool.install(|| {
            (start..end)
                .into_par_iter()
                .map(|index| {
                    let seed = args.seed + index;
                    let (campaign, stats) =
                        play_campaign(seed, args.teacher, args.max_decisions, None);
                    let party = campaign.party().expect("party");
                    (stats, party.jobs(), party.leader(), seed)
                })
                .collect::<Vec<_>>()
        });
        blocks += 1;
        for (stats, roster, leader, seed) in rows {
            episode_seconds += stats.elapsed_seconds;
            if let Some(path) = &args.rows {
                row_lines.push(json!({
                    "seed": seed,
                    "cleared": stats.cleared,
                    "victory": stats.victory,
                    "defeat": stats.defeat,
                    "truncated": stats.truncated,
                    "truncated_battle": stats.truncated_battle,
                    "decisions": stats.decisions,
                    "expansions": stats.search_expansions,
                    "seconds": stats.elapsed_seconds,
                    "roster": roster,
                    "leader": leader,
                }));
                if row_lines.len() >= 32 {
                    flush_rows(path, &mut row_lines);
                }
            }
            merge(&mut aggregate, stats, roster, leader);
        }
        eprintln!(
            "progress {}/{} wins {} truncated {} elapsed {:.1}s",
            end,
            args.episodes,
            aggregate.wins,
            aggregate.truncated,
            started.elapsed().as_secs_f64()
        );
    }
    if let Some(path) = &args.rows {
        flush_rows(path, &mut row_lines);
    }
    aggregate.seconds = started.elapsed().as_secs_f64();
    let paired_seconds = episode_seconds / args.workers.max(1) as f64;
    let roster_unique = aggregate.rosters.len();
    let roster_max = aggregate.rosters.values().copied().max().unwrap_or(0);
    println!(
        "{}",
        json!({
            "teacher": args.teacher_name,
            "search": match args.teacher {
                BattleTeacher::Deep(config) => json!({
                    "boundaries": config.boundaries,
                    "beam_width": config.beam_width,
                    "samples": config.samples,
                    "max_steps": config.max_steps,
                    "max_round_actions": config.max_round_actions,
                }),
                _ => serde_json::Value::Null,
            },
            "split": args.split,
            "seed": args.seed,
            "episodes": args.episodes,
            "workers": args.workers,
            "wins": aggregate.wins,
            "win_rate": aggregate.wins as f64 / args.episodes as f64,
            "cleared_sum": aggregate.cleared_sum,
            "cleared_encounters_histogram": aggregate.histogram,
            "cleared_at_least_8": aggregate.histogram[8..].iter().sum::<u64>(),
            "cleared_at_least_10": aggregate.histogram[10..].iter().sum::<u64>(),
            "truncated": aggregate.truncated,
            "decisions": aggregate.decisions,
            "search_expansions": aggregate.expansions,
            "seconds": aggregate.seconds,
            "worker_seconds": paired_seconds,
            "campaigns_per_hour": args.episodes as f64 / aggregate.seconds * 3600.0,
            "decisions_per_second": aggregate.decisions as f64 / aggregate.seconds,
            "simulated_steps_per_second": aggregate.expansions as f64 / aggregate.seconds,
            "roster_unique": roster_unique,
            "roster_max_share": roster_max as f64 / args.episodes as f64,
            "leader_counts": aggregate.leaders,
            "team_seed_offset": TEAM_SEED_SALT,
            "mix_check": mix_seed(args.seed, TEAM_SEED_SALT),
            "blocks": blocks,
        })
    );
}
