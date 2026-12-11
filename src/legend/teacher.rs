//! Campaign-level teacher policies for the offline-training pipeline.
//!
//! The environment draws the roster. The policy acts from the captain draft
//! onward: a shallow first-battle rollout compares the three visible captain
//! choices, the camp rule resolves every offered reward, and battle decisions
//! use the stochastic beam search from [`super::deep_search`].

use super::camp::scroll_power_static;
use super::deep_search::{SearchConfig, SearchResult, legend_deep_search};
use super::{
    LEGEND_CONTINUE, LEGEND_OPEN_SCROLL, LEGEND_OPEN_SUMMON, LEGEND_OPEN_UPGRADE,
    LEGEND_PICK_SCROLL, LEGEND_PICK_SUMMON, LEGEND_PICK_UPGRADE, LEGEND_SKIP_SCROLL,
    LegendCampaign, LegendPhase, LegendReward, legend_one_step_action, legend_tactical_action,
};

pub const TEAM_SEED_SALT: u64 = 0x243f_6a88_85a3_08d3;
pub const SEARCH_SEED_SALT: u64 = 0x1319_8a2e_0370_7344;
/// Hard battle-action cap used by the teacher and by preregistered
/// acceptance. A campaign that reaches it is counted as truncated.
pub const MAX_BATTLE_ACTIONS: usize = 256;
/// After this many actions in one battle the teacher falls back to the
/// two-step tactical policy. Deep search can otherwise keep choosing a
/// sampled end-turn line that never resolves in the live chance stream.
pub const FALLBACK_BATTLE_ACTIONS: usize = 64;

pub fn mix_seed(base: u64, salt: u64) -> u64 {
    let mut z = base.wrapping_add(salt).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BattleTeacher {
    Deep(SearchConfig),
    Tactical,
    OneStep,
}

pub type DecisionTrace = (usize, u16, u8, Option<SearchResult>);

#[derive(Clone, Debug)]
pub struct TeacherDecision {
    pub action: u16,
    pub search: Option<SearchResult>,
    pub leader_scores: Option<Vec<(u16, i32)>>,
}

/// Compare the three captain choices with a shallow tactical rollout of the
/// first battle. This is the "visible captain ability and current payoff"
/// heuristic before the shared model replaces it.
pub fn legend_leader_action(campaign: &LegendCampaign, planner_seed: u64) -> Option<u16> {
    if campaign.phase() != LegendPhase::Draft {
        return None;
    }
    let mut scored = campaign
        .legal_actions()
        .map(|action| {
            let mut trial = campaign.clone();
            trial.step(action).expect("legal leader choice");
            let score = play_first_battle(&mut trial, planner_seed);
            (action, score)
        })
        .collect::<Vec<_>>();
    scored.sort_unstable_by_key(|&(action, score)| (std::cmp::Reverse(score), action));
    scored.first().map(|&(action, _)| action)
}

fn play_first_battle(campaign: &mut LegendCampaign, planner_seed: u64) -> i32 {
    let mut steps = 0u32;
    while campaign.phase() == LegendPhase::Battle && steps < 512 {
        let Some(action) = legend_tactical_action(campaign, planner_seed ^ u64::from(steps)) else {
            break;
        };
        if campaign.step(action).is_err() {
            break;
        }
        steps += 1;
    }
    match campaign.phase() {
        LegendPhase::Camp | LegendPhase::Victory => {
            // `battle()` panics when the campaign is still in Draft, and reaching here in
            // Draft is possible: a champion pick that fails to leave the draft lands in
            // this arm. Reading the score off a battle that does not exist would abort the
            // process, and an abort inside the simulator FFI takes the whole game down. A
            // pick that cannot be evaluated is scored as a losing one instead, which is
            // what it is: the draft did not progress.
            let Some(battle) = campaign.battle_opt() else {
                return -100_000 - steps as i32;
            };
            100_000
                + battle
                    .units()
                    .iter()
                    .take(3)
                    .map(|unit| i32::from(unit.health()) * 100)
                    .sum::<i32>()
                - steps as i32
        }
        _ => {
            let Some(battle) = campaign.battle_opt() else {
                return -100_000 - steps as i32;
            };
            let enemies_left = battle
                .units()
                .iter()
                .skip(3)
                .filter(|unit| unit.health() != 0)
                .map(|unit| i32::from(unit.health()))
                .sum::<i32>();
            -100_000 - enemies_left * 100 - steps as i32
        }
    }
}

/// One camp decision. Rewards are opened whenever available; scroll offers
/// are compared by the static power gained minus the power discarded. Summon
/// and upgrade offers take the first legal option until a model replaces this.
pub fn legend_camp_action(campaign: &LegendCampaign) -> Option<u16> {
    let party = campaign.party()?;
    let legal = campaign.legal_actions().collect::<Vec<_>>();
    if legal.is_empty() {
        return None;
    }
    match party.reward() {
        None => {
            for open in [LEGEND_OPEN_UPGRADE, LEGEND_OPEN_SUMMON, LEGEND_OPEN_SCROLL] {
                if legal.contains(&open) {
                    return Some(open);
                }
            }
            legal.contains(&LEGEND_CONTINUE).then_some(LEGEND_CONTINUE)
        }
        Some(LegendReward::Scrolls(offers)) => {
            let current = party
                .scrolls()
                .iter()
                .map(|scroll| scroll.map_or(0, scroll_power_static))
                .collect::<Vec<_>>();
            let mut best = None;
            for &action in &legal {
                if action < LEGEND_PICK_SCROLL {
                    continue;
                }
                if action == LEGEND_SKIP_SCROLL {
                    if best.is_none() {
                        best = Some((0i32, 0i32, action));
                    }
                    continue;
                }
                let offset = action - LEGEND_PICK_SCROLL;
                let side = usize::from(offset / 48);
                let replace = u8::try_from(offset / 3 % 16).unwrap_or(0);
                let drop = u8::try_from(offset % 3).unwrap_or(0);
                let Some(group) = offers.get(side) else {
                    continue;
                };
                let gained = group
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| drop & (1 << index) == 0)
                    .map(|(_, id)| i32::from(scroll_power_static(id)))
                    .sum::<i32>();
                let lost = (0..current.len())
                    .filter(|slot| replace & (1 << slot) != 0)
                    .map(|slot| i32::from(current[slot]))
                    .sum::<i32>();
                let candidate = (gained - lost, gained, action);
                if best.is_none_or(|old| candidate > old) {
                    best = Some(candidate);
                }
            }
            let (delta, _, action) = best?;
            if delta <= 0 && legal.contains(&LEGEND_SKIP_SCROLL) {
                Some(LEGEND_SKIP_SCROLL)
            } else {
                Some(action)
            }
        }
        Some(LegendReward::Summons { offers, .. }) => legal
            .iter()
            .copied()
            .find(|action| {
                (LEGEND_PICK_SUMMON..LEGEND_PICK_UPGRADE).contains(action)
                    && usize::from(*action - LEGEND_PICK_SUMMON) < offers.len()
            })
            .or_else(|| legal.first().copied()),
        Some(LegendReward::Upgrades(offers)) => legal
            .iter()
            .copied()
            .find(|action| {
                (LEGEND_PICK_UPGRADE..LEGEND_PICK_SCROLL).contains(action)
                    && usize::from(*action - LEGEND_PICK_UPGRADE) < offers.len()
            })
            .or_else(|| legal.first().copied()),
    }
}

/// One policy decision from the live campaign. Battle search seeds are derived
/// from `decision_seed` and the decision index, keeping the true campaign RNG
/// out of the planner.
pub fn legend_teacher_decision(
    campaign: &LegendCampaign,
    teacher: BattleTeacher,
    decision_seed: u64,
    decision_index: usize,
) -> Option<TeacherDecision> {
    match campaign.phase() {
        LegendPhase::Battle => {
            let seed = mix_seed(decision_seed, decision_index as u64);
            match teacher {
                BattleTeacher::Deep(config) => {
                    legend_deep_search(campaign, &config, seed).map(|search| TeacherDecision {
                        action: search.action,
                        search: Some(search),
                        leader_scores: None,
                    })
                }
                BattleTeacher::Tactical => {
                    legend_tactical_action(campaign, seed).map(|action| TeacherDecision {
                        action,
                        search: None,
                        leader_scores: None,
                    })
                }
                BattleTeacher::OneStep => {
                    legend_one_step_action(campaign, seed).map(|action| TeacherDecision {
                        action,
                        search: None,
                        leader_scores: None,
                    })
                }
            }
        }
        LegendPhase::Draft => {
            let mut scores = campaign
                .legal_actions()
                .map(|action| {
                    let mut trial = campaign.clone();
                    trial.step(action).expect("legal leader choice");
                    (
                        action,
                        play_first_battle(&mut trial, decision_seed ^ 0x51ed_270b),
                    )
                })
                .collect::<Vec<_>>();
            scores.sort_unstable_by_key(|&(action, score)| (std::cmp::Reverse(score), action));
            let action = scores.first().map(|&(action, _)| action)?;
            Some(TeacherDecision {
                action,
                search: None,
                leader_scores: Some(scores),
            })
        }
        LegendPhase::Camp => legend_camp_action(campaign).map(|action| TeacherDecision {
            action,
            search: None,
            leader_scores: None,
        }),
        LegendPhase::Victory | LegendPhase::Defeat => None,
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CampaignStats {
    pub cleared: usize,
    pub decisions: usize,
    pub search_expansions: u64,
    pub truncated: bool,
    pub victory: bool,
    pub defeat: bool,
    pub truncated_battle: bool,
    pub elapsed_seconds: f64,
}

/// Play one preregistered campaign to its real end. `record` receives
/// `(decision_index, action, phase, search)` entries.
pub fn play_campaign(
    seed: u64,
    teacher: BattleTeacher,
    max_decisions: usize,
    mut record: Option<&mut Vec<DecisionTrace>>,
) -> (LegendCampaign, CampaignStats) {
    let start = std::time::Instant::now();
    let team_seed = mix_seed(seed, TEAM_SEED_SALT);
    let search_seed = mix_seed(seed, SEARCH_SEED_SALT);
    let mut campaign = LegendCampaign::full_unlock_random_roster(seed, team_seed);
    let mut stats = CampaignStats::default();
    let mut battle_actions = 0usize;
    let (_, fallback, one_step) = super::campaign::teacher_plan();
    let mut last_phase = campaign.phase();
    for decision_index in 0..max_decisions {
        if campaign.phase() != last_phase {
            last_phase = campaign.phase();
            if last_phase == LegendPhase::Battle {
                battle_actions = 0;
            }
        }
        if last_phase == LegendPhase::Battle {
            battle_actions += 1;
            if battle_actions > MAX_BATTLE_ACTIONS {
                stats.truncated = true;
                stats.truncated_battle = true;
                break;
            }
        }
        let effective = if battle_actions > fallback {
            if one_step {
                BattleTeacher::OneStep
            } else {
                BattleTeacher::Tactical
            }
        } else {
            teacher
        };
        let Some(decision) =
            legend_teacher_decision(&campaign, effective, search_seed, decision_index)
        else {
            break;
        };
        if let Some(record) = record.as_mut() {
            record.push((
                decision_index,
                decision.action,
                campaign.phase() as u8,
                decision.search.clone(),
            ));
        }
        if let Some(search) = &decision.search {
            stats.search_expansions += search.expansions as u64;
        }
        stats.decisions += 1;
        if campaign.step(decision.action).is_err() {
            stats.truncated = true;
            break;
        }
    }
    stats.victory = campaign.phase() == LegendPhase::Victory;
    stats.defeat = campaign.phase() == LegendPhase::Defeat;
    stats.truncated =
        stats.truncated || !matches!(campaign.phase(), LegendPhase::Victory | LegendPhase::Defeat);
    let (region, encounter) = campaign.location();
    stats.cleared = if stats.victory {
        12
    } else {
        (region * 3 + encounter).min(12)
    };
    stats.elapsed_seconds = start.elapsed().as_secs_f64();
    (campaign, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_roster_is_role_order_and_reproducible() {
        let seed = 1234;
        let a = LegendCampaign::full_unlock_random_roster(seed, mix_seed(seed, TEAM_SEED_SALT));
        let b = LegendCampaign::full_unlock_random_roster(seed, mix_seed(seed, TEAM_SEED_SALT));
        assert_eq!(a.drafted_roster(), b.drafted_roster());
        let roster = a.drafted_roster().unwrap();
        for (role, id) in roster.iter().enumerate() {
            let champion = super::super::legend_champions()
                .iter()
                .find(|champion| champion.id == *id)
                .unwrap();
            assert_eq!(champion.role, role);
        }
    }

    #[test]
    fn first_policy_action_is_a_leader_choice() {
        let seed = 77;
        let campaign =
            LegendCampaign::full_unlock_random_roster(seed, mix_seed(seed, TEAM_SEED_SALT));
        assert_eq!(campaign.phase(), LegendPhase::Draft);
        let action = legend_leader_action(&campaign, 9).unwrap();
        assert!(
            (super::super::LEGEND_PICK_LEADER..super::super::LEGEND_OPEN_SCROLL).contains(&action)
        );
    }

    #[test]
    fn cheap_teacher_plays_a_few_decisions() {
        let seed = 91;
        let config = SearchConfig {
            boundaries: 1,
            beam_width: 4,
            samples: 1,
            max_steps: 60,
            max_round_actions: 4,
        };
        let (_campaign, stats) = play_campaign(seed, BattleTeacher::Deep(config), 32, None);
        assert!(stats.decisions > 0);
        assert!(stats.search_expansions <= 60 * 32);
    }
}
