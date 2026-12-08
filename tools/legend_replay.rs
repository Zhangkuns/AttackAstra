//! Replay and validate collected Legend offline data against the simulator.
//!
//! Checks observation equality, legal-action equality, first-decision leader
//! drafting, next-state links, terminal/truncated markers and branch root
//! legality on a bounded number of campaigns.

use astrals_sim::legend::{LEGEND_FULL_OBS, LegendCampaign, LegendPhase, TEAM_SEED_SALT, mix_seed};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};

#[derive(Deserialize)]
struct EpisodeRecord {
    episode_id: String,
    campaign_seed: u64,
    split: String,
    result: String,
    decisions: usize,
}

#[derive(Deserialize)]
struct DecisionRecord {
    episode_id: String,
    index: usize,
    phase: String,
    obs: Vec<i16>,
    legal: Vec<u16>,
    action: u16,
    next: i64,
    terminated: bool,
    truncated: bool,
    campaign_result: Option<String>,
    future_clear: usize,
    cleared_before: usize,
}

#[derive(Deserialize)]
struct BranchRecord {
    root_episode_id: String,
    root_decision_index: usize,
    action: u16,
    split: String,
}

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let path = args.first().expect("data shard path");
    let limit = args
        .get(1)
        .map_or(usize::MAX, |value| value.parse().expect("limit"));
    let file = std::fs::File::open(path).expect("open shard");
    let mut episodes: BTreeMap<String, EpisodeRecord> = BTreeMap::new();
    let mut decisions: BTreeMap<String, Vec<DecisionRecord>> = BTreeMap::new();
    let mut branches: BTreeMap<String, Vec<BranchRecord>> = BTreeMap::new();
    for line in BufReader::new(file).lines() {
        let line = line.expect("read line");
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(&line).expect("json");
        match value["type"].as_str().expect("type") {
            "episode" => {
                let record: EpisodeRecord = serde_json::from_value(value).expect("episode");
                episodes.insert(record.episode_id.clone(), record);
            }
            "decision" => {
                let record: DecisionRecord = serde_json::from_value(value).expect("decision");
                decisions
                    .entry(record.episode_id.clone())
                    .or_default()
                    .push(record);
            }
            "branch" => {
                let record: BranchRecord = serde_json::from_value(value).expect("branch");
                branches
                    .entry(record.root_episode_id.clone())
                    .or_default()
                    .push(record);
            }
            _ => {}
        }
    }
    let mut checked = 0usize;
    let mut checked_decisions = 0usize;
    for (episode_id, episode) in episodes.iter().take(limit) {
        let rows = decisions.get(episode_id).expect("decisions");
        let mut campaign = LegendCampaign::full_unlock_random_roster(
            episode.campaign_seed,
            mix_seed(episode.campaign_seed, TEAM_SEED_SALT),
        );
        let mut ordered = rows.iter().collect::<Vec<_>>();
        ordered.sort_by_key(|row| row.index);
        assert_eq!(ordered.len(), episode.decisions, "{episode_id} count");
        for (position, row) in ordered.iter().enumerate() {
            assert_eq!(row.index, position, "{episode_id} index");
            assert_eq!(
                row.phase,
                match campaign.phase() {
                    LegendPhase::Battle => "battle",
                    LegendPhase::Camp => "camp",
                    LegendPhase::Draft => "draft",
                    _ => "terminal",
                },
                "{episode_id} phase {}",
                row.index
            );
            let mut obs = [0i16; LEGEND_FULL_OBS];
            campaign.write_full_observation(&mut obs);
            assert_eq!(
                &obs[..],
                row.obs.as_slice(),
                "{episode_id} obs {}",
                row.index
            );
            let mut legal = campaign.legal_actions().collect::<Vec<_>>();
            let mut recorded = row.legal.clone();
            legal.sort_unstable();
            recorded.sort_unstable();
            assert_eq!(legal, recorded, "{episode_id} legal {}", row.index);
            assert!(recorded.contains(&row.action), "{episode_id} action legal");
            if position == 0 {
                assert_eq!(row.phase, "draft", "{episode_id} first phase");
                assert!(
                    (107..110).contains(&row.action),
                    "{episode_id} first action is leader"
                );
            }
            let expected_next = if position + 1 == ordered.len() {
                -1
            } else {
                position as i64 + 1
            };
            assert_eq!(row.next, expected_next, "{episode_id} next {}", row.index);
            assert_eq!(
                row.campaign_result.as_deref(),
                Some(episode.result.as_str()),
                "{episode_id} campaign label"
            );
            assert!(row.future_clear <= 12 && row.cleared_before <= 12);
            if expected_next == -1 {
                assert!(row.terminated || row.truncated, "{episode_id} terminal");
            }
            campaign.step(row.action).expect("legal replay action");
            checked_decisions += 1;
        }
        match episode.result.as_str() {
            "victory" => assert_eq!(campaign.phase(), LegendPhase::Victory),
            "defeat" => assert_eq!(campaign.phase(), LegendPhase::Defeat),
            "truncated" => assert!(!matches!(
                campaign.phase(),
                LegendPhase::Victory | LegendPhase::Defeat
            )),
            other => panic!("unknown result {other}"),
        }
        if let Some(rows) = branches.get(episode_id) {
            for branch in rows {
                assert_eq!(branch.split, episode.split, "branch split");
                let root = ordered
                    .get(branch.root_decision_index)
                    .expect("branch root decision");
                assert!(
                    root.legal.contains(&branch.action),
                    "branch action legal at root"
                );
            }
        }
        checked += 1;
    }
    println!(
        "{}",
        serde_json::json!({
            "shard": path,
            "episodes": checked,
            "decisions": checked_decisions,
            "branches": branches.values().map(Vec::len).sum::<usize>(),
            "ok": true,
        })
    );
}
