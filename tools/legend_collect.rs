//! Offline data collector for the Legend 12 deep-search teacher.
//!
//! Main trajectories are collected with the frozen deep-search config. Winning
//! campaigns additionally replay key decision states and execute representative
//! alternative actions under a paired future-random seed. Branches are settled
//! by the real simulator; their labels are independent of the source campaign.

use astrals_sim::legend::{
    BattleTeacher, LegendCampaign, LegendPhase, SEARCH_SEED_SALT, SearchConfig, SearchResult,
    TEAM_SEED_SALT, legend_teacher_decision, mix_seed,
};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const OBS: usize = 448;
const MAX_DECISIONS: usize = 4096;
const MAX_BATTLE_ACTIONS: usize = 256;
const FALLBACK_BATTLE_ACTIONS: usize = 64;
const BRANCH_CONTINUATION: &str = "deep-light";

#[derive(Serialize)]
struct ManifestRow {
    r#type: &'static str,
    format: &'static str,
    abi: &'static str,
    obs_fields: usize,
    action_count: usize,
    engine_commit: &'static str,
    split: String,
    collector: &'static str,
    config: ConfigRow,
    episodes: usize,
}

#[derive(Clone, Serialize)]
struct ConfigRow {
    boundaries: u8,
    beam_width: usize,
    samples: usize,
    max_steps: usize,
    max_round_actions: usize,
    fallback_battle_actions: usize,
    max_battle_actions: usize,
}

impl From<&SearchConfig> for ConfigRow {
    fn from(config: &SearchConfig) -> Self {
        Self {
            boundaries: config.boundaries,
            beam_width: config.beam_width,
            samples: config.samples,
            max_steps: config.max_steps,
            max_round_actions: config.max_round_actions,
            fallback_battle_actions: FALLBACK_BATTLE_ACTIONS,
            max_battle_actions: MAX_BATTLE_ACTIONS,
        }
    }
}

#[derive(Serialize)]
struct EpisodeRow {
    r#type: &'static str,
    episode_id: String,
    campaign_seed: u64,
    team_seed: u64,
    search_seed: u64,
    split: String,
    roster: [String; 3],
    leader: usize,
    result: &'static str,
    cleared: usize,
    decisions: usize,
    battle_actions: usize,
    search_expansions: u64,
    elapsed_s: f64,
    config: ConfigRow,
}

#[derive(Serialize, Clone)]
struct CandidateRow {
    action: u16,
    score: i32,
    samples: u16,
    boundaries: u8,
}

#[derive(Serialize, Clone)]
struct SearchRow {
    depth: u8,
    expansions: usize,
    truncated: bool,
    samples: usize,
    budget: usize,
    best_score: i32,
    candidates: Vec<CandidateRow>,
}

#[derive(Serialize)]
struct DecisionRow {
    r#type: &'static str,
    episode_id: String,
    index: usize,
    phase: &'static str,
    battle_id: Option<usize>,
    obs: Vec<i16>,
    legal: Vec<u16>,
    action: u16,
    next: i64,
    terminated: bool,
    truncated: bool,
    reward: i32,
    campaign_reward: i32,
    cleared_before: usize,
    future_clear: usize,
    battle_result: Option<&'static str>,
    campaign_result: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search: Option<SearchRow>,
}

#[derive(Serialize)]
struct BranchRow {
    r#type: &'static str,
    branch_id: String,
    root_episode_id: String,
    root_decision_index: usize,
    root_phase: &'static str,
    root_battle_id: usize,
    split: String,
    action: u16,
    is_original: bool,
    continuation: &'static str,
    paired_sample: u32,
    horizon: &'static str,
    steps: usize,
    outcome: &'static str,
    cleared_final: usize,
    cleared_delta: i64,
    reward: i32,
    root_roster: [String; 3],
    root_leader: usize,
}

struct Snapshot {
    campaign: LegendCampaign,
    index: usize,
    action: u16,
    candidates: Vec<(u16, i32)>,
    battle_id: usize,
}

struct EpisodeData {
    episode: EpisodeRow,
    decisions: Vec<DecisionRow>,
    branches: Vec<BranchRow>,
}

fn phase_name(phase: LegendPhase) -> &'static str {
    match phase {
        LegendPhase::Battle => "battle",
        LegendPhase::Camp => "camp",
        LegendPhase::Draft => "draft",
        LegendPhase::Victory | LegendPhase::Defeat => "terminal",
    }
}

fn battle_id(campaign: &LegendCampaign) -> usize {
    let (region, encounter) = campaign.location();
    (region * 3 + encounter).min(11)
}

fn cleared_now(campaign: &LegendCampaign) -> usize {
    let (region, encounter) = campaign.location();
    let base = (region * 3 + encounter).min(12);
    if matches!(campaign.phase(), LegendPhase::Camp | LegendPhase::Victory) {
        (base + 1).min(12)
    } else {
        base
    }
}

fn observation(campaign: &LegendCampaign) -> Vec<i16> {
    let mut obs = [0i16; OBS];
    campaign.write_full_observation(&mut obs);
    obs.to_vec()
}

fn search_row(search: &SearchResult, config: &SearchConfig) -> SearchRow {
    SearchRow {
        depth: search.depth,
        expansions: search.expansions,
        truncated: search.truncated,
        samples: config.samples,
        budget: config.max_steps,
        best_score: search.candidates.first().map_or(0, |c| c.score),
        candidates: search
            .candidates
            .iter()
            .take(6)
            .map(|candidate| CandidateRow {
                action: candidate.action,
                score: candidate.score,
                samples: candidate.samples,
                boundaries: candidate.boundaries,
            })
            .collect(),
    }
}

fn snapshot_worth_saving(
    snapshot: &Snapshot,
    battle_snapshots: usize,
    camp_snapshots: usize,
    last_battle_turn: &mut Option<(usize, u32)>,
) -> bool {
    match snapshot.campaign.phase() {
        LegendPhase::Draft => true,
        LegendPhase::Camp => {
            camp_snapshots < 3
                && snapshot
                    .campaign
                    .party()
                    .is_some_and(|party| party.reward().is_some())
        }
        LegendPhase::Battle => {
            if battle_snapshots >= 6 {
                return false;
            }
            let battle = snapshot.campaign.battle();
            let id = snapshot.battle_id;
            if *last_battle_turn == Some((id, battle.turn())) {
                return false;
            }
            *last_battle_turn = Some((id, battle.turn()));
            id >= 3 && battle.turn() <= 2
        }
        _ => false,
    }
}

fn select_roots(snapshots: Vec<Snapshot>, victory: bool) -> Vec<Snapshot> {
    if !victory {
        return Vec::new();
    }
    let mut drafts = Vec::new();
    let mut camps = Vec::new();
    let mut battles = Vec::new();
    for snapshot in snapshots {
        match snapshot.campaign.phase() {
            LegendPhase::Draft => drafts.push(snapshot),
            LegendPhase::Camp => camps.push(snapshot),
            LegendPhase::Battle => battles.push(snapshot),
            _ => {}
        }
    }
    drafts.truncate(1);
    camps.sort_by_key(|snapshot| snapshot.battle_id);
    camps = camps.into_iter().rev().take(2).collect();
    battles.sort_by_key(|snapshot| (snapshot.battle_id, snapshot.index));
    battles.dedup_by_key(|snapshot| snapshot.battle_id);
    battles = battles.into_iter().rev().take(4).collect();
    let mut roots = drafts;
    roots.extend(camps);
    roots.extend(battles);
    roots
}

fn branch_alternatives(snapshot: &Snapshot) -> Vec<u16> {
    let original = snapshot.action;
    let mut legal = snapshot
        .campaign
        .legal_actions()
        .filter(|action| *action != original)
        .collect::<Vec<_>>();
    let mut chosen = Vec::new();
    match snapshot.campaign.phase() {
        LegendPhase::Draft => {
            chosen.append(&mut legal);
        }
        LegendPhase::Camp => {
            // Prefer reward choices over opening/leaving, then keep other
            // representative actions.
            legal.sort_by_key(|action| {
                let group = match *action {
                    110..=119 => 0,
                    120..=215 => 1,
                    94 => 3,
                    _ => 2,
                };
                (group, *action)
            });
            chosen.extend(legal.into_iter().take(4));
        }
        LegendPhase::Battle => {
            chosen.extend(snapshot.candidates.iter().map(|&(action, _)| action));
            let legal_all = snapshot.campaign.legal_actions().collect::<Vec<_>>();
            if chosen.len() < 4 {
                // Fallback decisions have no search candidates; keep one
                // representative action per actor family plus end turn.
                for actor in 0..3u16 {
                    let low = 1 + actor * 31;
                    let high = low + 31;
                    if let Some(action) = legal_all
                        .iter()
                        .copied()
                        .filter(|action| (low..high).contains(action))
                        .find(|action| !chosen.contains(action))
                    {
                        chosen.push(action);
                    }
                }
            }
            if legal_all.contains(&0) {
                chosen.push(0);
            }
            let mut seen = std::collections::BTreeSet::new();
            chosen.retain(|action| seen.insert(*action) && legal_all.contains(action));
            chosen.truncate(6);
        }
        _ => {}
    }
    chosen
}

struct BranchOutcome {
    outcome: &'static str,
    cleared_final: usize,
    steps: usize,
}

fn rollout_branch(
    campaign: &mut LegendCampaign,
    config: &SearchConfig,
    sample_seed: u64,
    start_phase: LegendPhase,
) -> BranchOutcome {
    campaign.resample_future_rng(sample_seed);
    let mut steps = 0usize;
    let mut saw_battle = start_phase == LegendPhase::Battle;
    if start_phase == LegendPhase::Battle && campaign.phase() != LegendPhase::Battle {
        return BranchOutcome {
            outcome: match campaign.phase() {
                LegendPhase::Camp | LegendPhase::Victory => "win",
                LegendPhase::Defeat => "loss",
                _ => "truncated",
            },
            cleared_final: cleared_now(campaign),
            steps: 0,
        };
    }
    while steps < 256 {
        match campaign.phase() {
            LegendPhase::Victory => break,
            LegendPhase::Defeat => break,
            LegendPhase::Camp => {
                if saw_battle && start_phase != LegendPhase::Battle {
                    // Camp after the next battle's settlement.
                    break;
                }
            }
            LegendPhase::Draft => {}
            LegendPhase::Battle => saw_battle = true,
        }
        let Some(decision) = legend_teacher_decision(
            campaign,
            BattleTeacher::Deep(*config),
            sample_seed ^ steps as u64,
            steps,
        ) else {
            break;
        };
        if campaign.step(decision.action).is_err() {
            break;
        }
        steps += 1;
        if start_phase == LegendPhase::Battle && campaign.phase() != LegendPhase::Battle {
            break;
        }
    }
    let outcome = match campaign.phase() {
        LegendPhase::Victory => "win",
        LegendPhase::Defeat => "loss",
        LegendPhase::Camp if saw_battle => "win",
        _ => "truncated",
    };
    BranchOutcome {
        outcome,
        cleared_final: cleared_now(campaign),
        steps,
    }
}

fn build_branches(
    snapshots: Vec<Snapshot>,
    episode_id: &str,
    split: &str,
    roster: [String; 3],
    leader: usize,
    victory: bool,
    config: &SearchConfig,
) -> Vec<BranchRow> {
    let roots = select_roots(snapshots, victory);
    let mut branches = Vec::new();
    for (root_index, snapshot) in roots.iter().enumerate() {
        let alternatives = branch_alternatives(snapshot);
        let paired_sample = 0u32;
        let sample_seed = mix_seed(
            snapshot.index as u64 ^ (root_index as u64) << 32,
            0x6a09_e667_f3bc_c908,
        );
        for (alt_index, &action) in std::iter::once(&snapshot.action)
            .chain(alternatives.iter())
            .enumerate()
        {
            let mut campaign = snapshot.campaign.clone();
            if campaign.step(action).is_err() {
                continue;
            }
            let start_phase = snapshot.campaign.phase();
            let start_cleared = cleared_now(&snapshot.campaign);
            let result = rollout_branch(&mut campaign, config, sample_seed, start_phase);
            let reward = match result.outcome {
                "win" => 1,
                "loss" => -1,
                _ => 0,
            };
            branches.push(BranchRow {
                r#type: "branch",
                branch_id: format!("{episode_id}-b{root_index:02}{alt_index:02}"),
                root_episode_id: episode_id.to_string(),
                root_decision_index: snapshot.index,
                root_phase: phase_name(start_phase),
                root_battle_id: snapshot.battle_id,
                split: split.to_string(),
                action,
                is_original: alt_index == 0,
                continuation: BRANCH_CONTINUATION,
                paired_sample,
                horizon: "battle",
                steps: result.steps,
                outcome: result.outcome,
                cleared_final: result.cleared_final,
                cleared_delta: result.cleared_final as i64 - start_cleared as i64,
                reward,
                root_roster: roster.clone(),
                root_leader: leader,
            });
        }
    }
    branches
}

fn collect_episode(
    seed: u64,
    split: &str,
    config: &SearchConfig,
    episode_index: u64,
    branches_enabled: bool,
) -> EpisodeData {
    let started = Instant::now();
    let episode_id = format!("{split}-{seed:013}-{episode_index:04}");
    let team_seed = mix_seed(seed, TEAM_SEED_SALT);
    let search_seed = mix_seed(seed, SEARCH_SEED_SALT);
    let mut campaign = LegendCampaign::full_unlock_random_roster(seed, team_seed);
    let mut decisions = Vec::new();
    let mut snapshots = Vec::new();
    let mut battle_results: [Option<&'static str>; 12] = [None; 12];
    let mut last_battle_turn = None;
    let mut battle_actions = 0usize;
    let mut last_phase = campaign.phase();
    let mut current_battle = None;
    let mut search_expansions = 0u64;
    let mut total_battle_actions = 0usize;

    for index in 0..MAX_DECISIONS {
        let phase = campaign.phase();
        if !matches!(
            phase,
            LegendPhase::Battle | LegendPhase::Camp | LegendPhase::Draft
        ) {
            break;
        }
        if phase != last_phase {
            if last_phase == LegendPhase::Battle {
                let result = match phase {
                    LegendPhase::Camp | LegendPhase::Victory => "win",
                    LegendPhase::Defeat => "loss",
                    _ => "truncated",
                };
                if let Some(id) = current_battle {
                    battle_results[id] = Some(result);
                }
            }
            last_phase = phase;
            if phase == LegendPhase::Battle {
                battle_actions = 0;
                current_battle = Some(battle_id(&campaign));
            }
        }
        if phase == LegendPhase::Battle {
            battle_actions += 1;
            total_battle_actions += 1;
            if battle_actions > MAX_BATTLE_ACTIONS {
                if let Some(id) = current_battle {
                    battle_results[id] = Some("truncated");
                }
                break;
            }
        }
        let effective = if phase == LegendPhase::Battle && battle_actions > FALLBACK_BATTLE_ACTIONS
        {
            BattleTeacher::Tactical
        } else {
            BattleTeacher::Deep(*config)
        };
        let Some(decision) = legend_teacher_decision(&campaign, effective, search_seed, index)
        else {
            break;
        };
        let legal = campaign.legal_actions().collect::<Vec<_>>();
        let search = decision.search.as_ref().map(|search| {
            search_expansions += search.expansions as u64;
            search_row(search, config)
        });
        let snapshot = Snapshot {
            campaign: campaign.clone(),
            index,
            action: decision.action,
            candidates: decision
                .search
                .as_ref()
                .map(|search| {
                    search
                        .candidates
                        .iter()
                        .take(10)
                        .map(|candidate| (candidate.action, candidate.score))
                        .collect()
                })
                .unwrap_or_default(),
            battle_id: if campaign.phase() == LegendPhase::Battle {
                battle_id(&campaign)
            } else {
                0
            },
        };
        let battle_snapshots = snapshots
            .iter()
            .filter(|snapshot: &&Snapshot| snapshot.campaign.phase() == LegendPhase::Battle)
            .count();
        let camp_snapshots = snapshots
            .iter()
            .filter(|snapshot: &&Snapshot| snapshot.campaign.phase() == LegendPhase::Camp)
            .count();
        if branches_enabled
            && snapshot_worth_saving(
                &snapshot,
                battle_snapshots,
                camp_snapshots,
                &mut last_battle_turn,
            )
        {
            snapshots.push(snapshot);
        }
        decisions.push(DecisionRow {
            r#type: "decision",
            episode_id: episode_id.clone(),
            index,
            phase: phase_name(phase),
            battle_id: Some(if phase == LegendPhase::Battle {
                battle_id(&campaign)
            } else {
                0
            }),
            obs: observation(&campaign),
            legal,
            action: decision.action,
            next: index as i64 + 1,
            terminated: false,
            truncated: false,
            reward: 0,
            campaign_reward: 0,
            cleared_before: cleared_now(&campaign),
            future_clear: 0,
            battle_result: None,
            campaign_result: None,
            search,
        });
        if campaign.step(decision.action).is_err() {
            break;
        }
    }

    if let Some(id) = current_battle
        && battle_results[id].is_none()
    {
        battle_results[id] = Some(match campaign.phase() {
            LegendPhase::Camp | LegendPhase::Victory => "win",
            LegendPhase::Defeat => "loss",
            _ => "truncated",
        });
    }
    let victory = campaign.phase() == LegendPhase::Victory;
    let defeat = campaign.phase() == LegendPhase::Defeat;
    let result = if victory {
        "victory"
    } else if defeat {
        "defeat"
    } else {
        "truncated"
    };
    let final_cleared = if victory { 12 } else { cleared_now(&campaign) };
    for decision in &mut decisions {
        decision.future_clear = final_cleared.saturating_sub(decision.cleared_before);
        decision.campaign_result = Some(result);
        decision.battle_result = if decision.phase == "battle" {
            decision
                .battle_id
                .and_then(|id| battle_results.get(id).copied().flatten())
        } else {
            None
        };
        decision.campaign_reward = 0;
    }
    if let Some(last) = decisions.last_mut() {
        last.next = -1;
        last.terminated = victory || defeat;
        last.truncated = !(victory || defeat);
        last.campaign_reward = if victory {
            1
        } else if defeat {
            -1
        } else {
            0
        };
    }
    let party = campaign.party().expect("party after campaign");
    let roster = party.jobs().map(str::to_string);
    let leader = party.leader();
    let episode = EpisodeRow {
        r#type: "episode",
        episode_id: episode_id.clone(),
        campaign_seed: seed,
        team_seed,
        search_seed,
        split: split.to_string(),
        roster: roster.clone(),
        leader,
        result,
        cleared: final_cleared,
        decisions: decisions.len(),
        battle_actions: total_battle_actions,
        search_expansions,
        elapsed_s: started.elapsed().as_secs_f64(),
        config: ConfigRow::from(config),
    };
    let branches = if branches_enabled && victory {
        build_branches(
            snapshots,
            &episode_id,
            split,
            roster,
            leader,
            victory,
            &SearchConfig {
                boundaries: 1,
                beam_width: 8,
                samples: 2,
                max_steps: 800,
                max_round_actions: 5,
            },
        )
    } else {
        Vec::new()
    };
    EpisodeData {
        episode,
        decisions,
        branches,
    }
}

fn write_shard(
    path: &Path,
    split: &str,
    config: &SearchConfig,
    episodes: &[EpisodeData],
) -> std::io::Result<()> {
    let tmp = path.with_extension("jsonl.tmp");
    let file = File::create(&tmp)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(
        &mut writer,
        &ManifestRow {
            r#type: "manifest",
            format: "legend-offline-v1",
            abi: "v6",
            obs_fields: OBS,
            action_count: 592,
            engine_commit: "920c64c",
            split: split.to_string(),
            collector: "legend-collect",
            config: ConfigRow::from(config),
            episodes: episodes.len(),
        },
    )?;
    writer.write_all(b"\n")?;
    for episode in episodes {
        serde_json::to_writer(&mut writer, &episode.episode)?;
        writer.write_all(b"\n")?;
        for decision in &episode.decisions {
            serde_json::to_writer(&mut writer, decision)?;
            writer.write_all(b"\n")?;
        }
        for branch in &episode.branches {
            serde_json::to_writer(&mut writer, branch)?;
            writer.write_all(b"\n")?;
        }
    }
    writer.flush()?;
    std::fs::rename(tmp, path)
}

fn flush_block(
    output: &Path,
    split: &str,
    config: &SearchConfig,
    block_index: usize,
    episodes: &[EpisodeData],
    shards: &mut Vec<serde_json::Value>,
    aggregate: &mut serde_json::Value,
) -> std::io::Result<()> {
    let path = output.join(format!("shard-{block_index:04}.jsonl"));
    write_shard(&path, split, config, episodes)?;
    let mut wins = 0u64;
    let mut truncated = 0u64;
    let mut decisions = 0u64;
    let mut branches = 0u64;
    let mut expansions = 0u64;
    for episode in episodes {
        wins += u64::from(episode.episode.result == "victory");
        truncated += u64::from(episode.episode.result == "truncated");
        decisions += episode.episode.decisions as u64;
        branches += episode.branches.len() as u64;
        expansions += episode.episode.search_expansions;
    }
    shards.push(json!({
        "file": path.file_name().unwrap().to_string_lossy(),
        "episodes": episodes.len(),
        "wins": wins,
        "truncated": truncated,
        "decisions": decisions,
        "branches": branches,
        "search_expansions": expansions,
    }));
    aggregate["episodes"] =
        json!(aggregate["episodes"].as_u64().unwrap_or(0) + episodes.len() as u64);
    aggregate["wins"] = json!(aggregate["wins"].as_u64().unwrap_or(0) + wins);
    aggregate["truncated"] = json!(aggregate["truncated"].as_u64().unwrap_or(0) + truncated);
    aggregate["decisions"] = json!(aggregate["decisions"].as_u64().unwrap_or(0) + decisions);
    aggregate["branches"] = json!(aggregate["branches"].as_u64().unwrap_or(0) + branches);
    aggregate["search_expansions"] =
        json!(aggregate["search_expansions"].as_u64().unwrap_or(0) + expansions);
    Ok(())
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut episodes = 512u64;
    let mut seed = 2_000_000_000_000u64;
    let mut workers = 32usize;
    let mut split = "train".to_string();
    let mut output = PathBuf::from(".local/offline-training/train-v1");
    let mut config_name = "deep".to_string();
    let mut branches = true;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--episodes" => episodes = args.next().unwrap().parse().unwrap(),
            "--seed" => seed = args.next().unwrap().parse().unwrap(),
            "--workers" => workers = args.next().unwrap().parse().unwrap(),
            "--split" => split = args.next().unwrap(),
            "--out" => output = PathBuf::from(args.next().unwrap()),
            "--config" => config_name = args.next().unwrap(),
            "--no-branches" => branches = false,
            other => panic!("unknown argument {other}"),
        }
    }
    let config = SearchConfig::named(&config_name).expect("light|standard|deep");
    std::fs::create_dir_all(&output)?;
    // Remove stale shards only in the tool-owned run directory.
    for entry in std::fs::read_dir(&output)? {
        let path = entry?.path();
        if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with("shard-"))
        {
            std::fs::remove_file(path)?;
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let started = Instant::now();
    let mut shards = Vec::new();
    let mut aggregate = json!({
        "episodes": 0, "wins": 0, "truncated": 0, "decisions": 0,
        "branches": 0, "search_expansions": 0,
    });
    let mut histogram = [0u64; 13];
    let mut rosters: BTreeMap<String, u64> = BTreeMap::new();
    for (block_index, start) in (0..episodes).step_by(16).enumerate() {
        let end = (start + 16).min(episodes);
        let rows = pool.install(|| {
            (start..end)
                .into_par_iter()
                .map(|index| collect_episode(seed + index, &split, &config, index, branches))
                .collect::<Vec<_>>()
        });
        for episode in &rows {
            histogram[episode.episode.cleared.min(12)] += 1;
            *rosters
                .entry(format!("{:?}", episode.episode.roster))
                .or_default() += 1;
        }
        flush_block(
            &output,
            &split,
            &config,
            block_index,
            &rows,
            &mut shards,
            &mut aggregate,
        )?;
        eprintln!(
            "progress {}/{} wins {} branches {} elapsed {:.1}s",
            end,
            episodes,
            aggregate["wins"],
            aggregate["branches"],
            started.elapsed().as_secs_f64()
        );
    }
    let manifest = json!({
        "format": "legend-offline-v1",
        "abi": "v6",
        "engine_commit": "920c64c",
        "split": split,
        "seed": seed,
        "episodes": episodes,
        "workers": workers,
        "config": ConfigRow::from(&config),
        "shards": shards,
        "aggregate": aggregate,
        "cleared_histogram": histogram,
        "unique_rosters": rosters.len(),
        "roster_max_share": rosters.values().copied().max().unwrap_or(0) as f64
            / episodes.max(1) as f64,
        "seconds": started.elapsed().as_secs_f64(),
        "command": format!(
            "legend-collect --episodes {episodes} --seed {seed} --workers {workers} --split {split} --config {config_name}"
        ),
    });
    let manifest_path = output.join("run-manifest.json");
    let file = File::create(&manifest_path)?;
    serde_json::to_writer_pretty(BufWriter::new(file), &manifest)?;
    println!("{manifest}");
    Ok(())
}
