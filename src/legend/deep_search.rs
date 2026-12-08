//! Stochastic beam search teacher over complete battle rounds.
//!
//! A search root is one live campaign decision. The root is expanded along
//! legal battle actions (basic skills, scrolls, summons and end turn). Ending
//! the turn runs the real enemy response; the resulting state is a round
//! boundary and is scored after the response. The beam can keep searching the
//! next rounds, so a candidate can be compared over several enemy responses.
//! Every simulated action is charged against one explicit budget.

use super::{
    LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LegendBattle, LegendCampaign, LegendParty, LegendPhase,
};
use crate::{Outcome, TILE_COUNT};

/// Search profile from the offline-training handoff. Widths and probes are
/// starting points and are recorded with every decision that uses them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SearchConfig {
    pub boundaries: u8,
    pub beam_width: usize,
    pub samples: usize,
    pub max_steps: usize,
    /// Maximum atomic actions searched inside one round. Ending the turn is
    /// always proposed, so this is a safety valve rather than the horizon.
    pub max_round_actions: usize,
}

impl SearchConfig {
    pub const LIGHT: Self = Self {
        boundaries: 1,
        beam_width: 8,
        samples: 2,
        max_steps: 2_000,
        max_round_actions: 6,
    };
    pub const STANDARD: Self = Self {
        boundaries: 2,
        beam_width: 16,
        samples: 4,
        max_steps: 8_000,
        max_round_actions: 8,
    };
    pub const DEEP: Self = Self {
        boundaries: 3,
        beam_width: 24,
        samples: 8,
        max_steps: 24_000,
        max_round_actions: 10,
    };
    /// Wider/deeper extension used by the teacher-v2 sweep.
    pub const DEEP2: Self = Self {
        boundaries: 4,
        beam_width: 32,
        samples: 12,
        max_steps: 48_000,
        max_round_actions: 12,
    };
    /// Largest extension attempted; roughly 2x the work of DEEP2.
    pub const DEEP3: Self = Self {
        boundaries: 5,
        beam_width: 40,
        samples: 16,
        max_steps: 96_000,
        max_round_actions: 14,
    };
    /// Five boundaries with more independent future samples than DEEP3.
    pub const DEEP3X: Self = Self {
        boundaries: 5,
        beam_width: 40,
        samples: 24,
        max_steps: 128_000,
        max_round_actions: 14,
    };
    /// Four boundaries with a wider beam and more samples than DEEP2.
    pub const DEEP4: Self = Self {
        boundaries: 4,
        beam_width: 40,
        samples: 16,
        max_steps: 64_000,
        max_round_actions: 12,
    };

    pub fn named(name: &str) -> Option<Self> {
        match name {
            "light" => Some(Self::LIGHT),
            "standard" => Some(Self::STANDARD),
            "deep" => Some(Self::DEEP),
            "deep2" => Some(Self::DEEP2),
            "deep3" => Some(Self::DEEP3),
            "deep4" => Some(Self::DEEP4),
            "deep3x" => Some(Self::DEEP3X),
            _ => None,
        }
    }

    /// Root branching is kept wider than the running beam so that several
    /// action types and targets survive the first pruning step.
    fn root_width(&self) -> usize {
        (self.beam_width * 3).clamp(8, 96)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CandidateScore {
    pub action: u16,
    pub score: i32,
    pub samples: u16,
    pub boundaries: u8,
    pub expansions: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SearchResult {
    pub action: u16,
    pub candidates: Vec<CandidateScore>,
    pub expansions: usize,
    pub truncated: bool,
    pub depth: u8,
}

#[derive(Clone)]
struct Position {
    battle: LegendBattle,
    party: LegendParty,
}

impl Position {
    fn legal_actions(&self) -> Vec<u16> {
        let basic = self.battle.legal_actions();
        let mut actions = basic.iter().collect::<Vec<_>>();
        for (slot, spell) in self.party.scrolls().iter().enumerate() {
            if spell.is_some_and(|id| self.battle.can_cast_scroll(id)) {
                actions.push(LEGEND_CAST_SCROLL + slot as u16);
            }
        }
        actions.extend(self.battle.summon_actions(basic));
        actions
    }

    fn step(&mut self, action: u16) -> bool {
        if action >= LEGEND_CAST_SUMMON {
            self.party
                .cast_battle_summon(&mut self.battle, action)
                .is_ok()
        } else if let Some(slot) = action.checked_sub(LEGEND_CAST_SCROLL) {
            let Some(spell) = self
                .party
                .scrolls()
                .get(usize::from(slot))
                .copied()
                .flatten()
            else {
                return false;
            };
            if !self.battle.can_cast_scroll(spell) {
                return false;
            }
            self.party
                .cast_battle_scroll(&mut self.battle, usize::from(slot));
            true
        } else {
            self.battle.step(action).is_ok()
        }
    }

    fn outcome(&self) -> Outcome {
        self.battle.outcome()
    }

    /// Tactical leaf score. Survival, kills, unspent actions and scarce
    /// scrolls are valued in that order; a decided battle dominates.
    fn score(&self) -> i32 {
        match self.battle.outcome() {
            Outcome::Victory => return 1_000_000,
            Outcome::Defeat => return -1_000_000,
            Outcome::Ongoing => {}
        }
        let mut score = 0;
        let mut unspent = 0;
        for (index, unit) in self.battle.units().iter().enumerate() {
            if unit.health() == 0 {
                if index < 3 {
                    score -= 150;
                }
                continue;
            }
            let health = i32::from(unit.health());
            if index < 3 {
                score += 40
                    + health * 7
                    + i32::from(unit.has_protect()) * 10
                    + i32::from(unit.has_rebirth()) * 40
                    - i32::from(unit.has_fatigue()) * 3;
                if !unit.used() {
                    unspent += 1;
                }
            } else if unit.is_minion() {
                score -= 2 * health;
            } else {
                score -= 55 + 24 * health + 2 * i32::from(unit.revenge());
            }
        }
        // Ending a round early throws away hero actions.
        score -= 26 * unspent;
        score += 14 * self.party.scrolls().iter().flatten().count() as i32;
        score += 4 * self.party.equipped().len() as i32;
        score - 4 * self.battle.turn() as i32
    }

    fn nearest_enemy_distance(&self, tile: u8) -> u8 {
        let board = self.battle.board();
        self.battle
            .units()
            .iter()
            .skip(3)
            .filter(|unit| unit.health() != 0)
            .map(|unit| board.distance[usize::from(tile)][usize::from(unit.tile())])
            .min()
            .unwrap_or(u8::MAX)
    }

    /// Representative actions for one beam node. Basic-action destinations are
    /// compressed to the closest approaches plus one retreat tile per hero;
    /// scrolls and summon slots are kept separately so long-horizon resources
    /// are not pruned by a shallow positional score alone.
    fn proposed_actions(&self, root: bool, max_round_actions: usize) -> Vec<u16> {
        if root {
            return self.legal_actions();
        }
        let basic = self.battle.legal_actions();
        let mut actions = Vec::with_capacity(24);
        for actor in 0..3 {
            let mut destinations = Vec::new();
            for action in basic.iter() {
                if action != 0 && usize::from(action - 1) / TILE_COUNT == actor {
                    destinations.push(((action - 1) % TILE_COUNT as u16) as u8);
                }
            }
            if destinations.is_empty() {
                continue;
            }
            let current = self.battle.units()[actor].tile();
            let mut ranked = destinations
                .iter()
                .map(|&tile| {
                    (
                        self.nearest_enemy_distance(tile),
                        self.battle.board().distance[usize::from(current)][usize::from(tile)],
                        tile,
                    )
                })
                .collect::<Vec<_>>();
            ranked.sort_unstable();
            let mut kept = Vec::new();
            // Closest three distinct distances and the farthest retreat tile.
            let mut last = None;
            for &(distance, _, tile) in &ranked {
                if last != Some(distance) && kept.len() < 3 {
                    kept.push(tile);
                    last = Some(distance);
                }
            }
            if let Some(&(_, _, tile)) = ranked.last()
                && !kept.contains(&tile)
            {
                kept.push(tile);
            }
            actions.extend(
                kept.into_iter()
                    .map(|tile| 1 + actor as u16 * TILE_COUNT as u16 + u16::from(tile)),
            );
        }
        for (slot, spell) in self.party.scrolls().iter().enumerate() {
            if spell.is_some_and(|id| self.battle.can_cast_scroll(id)) {
                actions.push(LEGEND_CAST_SCROLL + slot as u16);
            }
        }
        // At most two summon destinations per equipped slot, nearest first.
        let mut summon_by_slot: [Vec<(u8, u16)>; 12] = std::array::from_fn(|_| Vec::new());
        for action in self.battle.summon_actions(basic) {
            let offset = usize::from(action - LEGEND_CAST_SUMMON);
            let (slot, tile) = (offset / TILE_COUNT, (offset % TILE_COUNT) as u8);
            if slot < summon_by_slot.len() {
                summon_by_slot[slot].push((self.nearest_enemy_distance(tile), action));
            }
        }
        for list in &mut summon_by_slot {
            list.sort_unstable();
            actions.extend(list.iter().take(2).map(|&(_, action)| action));
        }
        actions.push(0);
        actions.sort_unstable();
        actions.dedup();
        if actions.len() > max_round_actions * 6 {
            // Keep end turn plus the first representative actions.
            let end = actions.iter().position(|&a| a == 0);
            if let Some(end) = end {
                actions.remove(end);
                actions.truncate(max_round_actions * 6 - 1);
                actions.push(0);
            }
        }
        actions
    }
}

fn mix(a: u64, b: u64) -> u64 {
    let mut z = a.wrapping_add(b.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Default)]
struct RootStats {
    score_sum: i64,
    samples: u16,
    boundaries: u8,
    expansions: u32,
    wins: u16,
    losses: u16,
}

/// Bounded utility for one sampled leaf. Terminal outcomes dominate, but a
/// single lucky terminal sample does not overwhelm eight independent samples;
/// the positional term stays in a narrow band and is averaged over samples.
fn leaf_value(position: &Position) -> i32 {
    match position.outcome() {
        Outcome::Victory => 1_000,
        Outcome::Defeat => -1_000,
        Outcome::Ongoing => (position.score() / 10).clamp(-200, 200),
    }
}

fn record_sample(best: &mut std::collections::BTreeMap<u16, i32>, action: u16, value: i32) {
    let slot = best.entry(action).or_insert(value);
    if value > *slot {
        *slot = value;
    }
}

/// Run the stochastic beam search at one live battle decision.
pub fn legend_deep_search(
    campaign: &LegendCampaign,
    config: &SearchConfig,
    seed: u64,
) -> Option<SearchResult> {
    if campaign.phase() != LegendPhase::Battle {
        return None;
    }
    let root = Position {
        battle: campaign.battle().clone(),
        party: campaign.party().cloned()?,
    };
    let legal = root.legal_actions();
    let mut stats: std::collections::BTreeMap<u16, RootStats> = legal
        .iter()
        .map(|&action| (action, RootStats::default()))
        .collect();
    let mut expansions = 0usize;
    let mut truncated = false;
    let mut deepest = 0u8;

    for sample in 0..config.samples {
        let chance = mix(seed, sample as u64);
        let mut root_world = root.clone();
        root_world
            .battle
            .resample_tactical_rng(chance ^ 0x5bf0_3635_1a2f_9e11);
        let mut sample_best = std::collections::BTreeMap::new();
        let mut children = Vec::with_capacity(legal.len());
        let mut root_boundary = Vec::new();
        for &action in &legal {
            if expansions >= config.max_steps {
                truncated = true;
                break;
            }
            let mut child = root_world.clone();
            if !child.step(action) {
                continue;
            }
            expansions += 1;
            let value = leaf_value(&child);
            record_sample(&mut sample_best, action, value);
            stats.get_mut(&action).expect("root action").expansions += 1;
            if child.outcome() != Outcome::Ongoing {
                continue;
            }
            if action == 0 {
                let entry = stats.get_mut(&action).expect("root action");
                entry.boundaries = entry.boundaries.max(1);
                deepest = deepest.max(1);
                root_boundary.push((
                    value,
                    Node {
                        position: child,
                        root_action: 0,
                    },
                ));
                continue;
            }
            children.push((
                value,
                Node {
                    position: child,
                    root_action: action,
                },
            ));
        }
        children.sort_unstable_by_key(|&(value, _)| std::cmp::Reverse(value));
        let mut beam = children
            .into_iter()
            .take(config.root_width())
            .map(|(_, node)| node)
            .collect::<Vec<_>>();

        for boundary in 1..=config.boundaries {
            if truncated {
                break;
            }
            let mut round_boundary = if boundary == 1 {
                std::mem::take(&mut root_boundary)
            } else {
                Vec::new()
            };
            let mut layer = beam;
            for _ in 0..config.max_round_actions {
                let mut next = Vec::new();
                for node in &layer {
                    for action in node
                        .position
                        .proposed_actions(false, config.max_round_actions)
                    {
                        if expansions >= config.max_steps {
                            truncated = true;
                            break;
                        }
                        let is_end = action == 0;
                        let mut child = node.position.clone();
                        if !child.step(action) {
                            continue;
                        }
                        expansions += 1;
                        let value = leaf_value(&child);
                        record_sample(&mut sample_best, node.root_action, value);
                        let entry = stats
                            .get_mut(&node.root_action)
                            .expect("root action present");
                        entry.expansions += 1;
                        let next_node = Node {
                            position: child,
                            root_action: node.root_action,
                        };
                        if next_node.position.outcome() != Outcome::Ongoing {
                            continue;
                        }
                        if is_end {
                            deepest = deepest.max(boundary);
                            entry.boundaries = entry.boundaries.max(boundary);
                            round_boundary.push((value, next_node));
                        } else {
                            next.push((value, next_node));
                        }
                    }
                }
                if truncated || next.is_empty() {
                    break;
                }
                next.sort_unstable_by_key(|&(value, _)| std::cmp::Reverse(value));
                layer = next
                    .into_iter()
                    .take(config.beam_width)
                    .map(|(_, node)| node)
                    .collect();
            }
            if boundary == config.boundaries || truncated || round_boundary.is_empty() {
                break;
            }
            round_boundary.sort_unstable_by_key(|&(value, _)| std::cmp::Reverse(value));
            beam = round_boundary
                .into_iter()
                .take(config.beam_width)
                .map(|(_, node)| node)
                .collect();
        }

        for (action, value) in sample_best {
            let entry = stats.get_mut(&action).expect("root action");
            entry.score_sum += i64::from(value);
            entry.samples += 1;
            entry.wins += u16::from(value >= 1_000);
            entry.losses += u16::from(value <= -1_000);
        }
        if truncated {
            break;
        }
    }

    if expansions == 0 {
        return None;
    }
    let mut candidates = stats
        .into_iter()
        .map(|(action, entry)| CandidateScore {
            action,
            score: if entry.samples == 0 {
                -1_000
            } else {
                (entry.score_sum / i64::from(entry.samples)) as i32
            },
            samples: entry.samples,
            boundaries: entry.boundaries,
            expansions: entry.expansions,
        })
        .collect::<Vec<_>>();
    candidates
        .sort_unstable_by_key(|candidate| (std::cmp::Reverse(candidate.score), candidate.action));
    let action = candidates[0].action;
    Some(SearchResult {
        action,
        candidates,
        expansions,
        truncated,
        depth: deepest,
    })
}

#[derive(Clone)]
struct Node {
    position: Position,
    root_action: u16,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legend::legend_champions;

    fn draft_campaign(seed: u64, roster: [&str; 3], leader: usize) -> LegendCampaign {
        use crate::legend::{LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER};
        let mut campaign = LegendCampaign::full_unlock(seed);
        for id in roster {
            let index = legend_champions()
                .iter()
                .position(|champion| champion.id == id)
                .expect("catalog champion");
            campaign
                .step(LEGEND_PICK_CHAMPION + index as u16)
                .expect("legal draft");
        }
        campaign
            .step(LEGEND_PICK_LEADER + leader as u16)
            .expect("legal leader");
        campaign
    }

    #[test]
    fn light_search_returns_a_legal_root_action() {
        let campaign = draft_campaign(42, ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"], 1);
        let legal = campaign.legal_actions().collect::<Vec<_>>();
        let result = legend_deep_search(&campaign, &SearchConfig::LIGHT, 7).unwrap();
        assert!(legal.contains(&result.action));
        assert!(result.expansions > 0);
        assert!(!result.candidates.is_empty());
        assert!(result.expansions <= SearchConfig::LIGHT.max_steps);
    }

    #[test]
    fn deeper_search_never_exceeds_its_budget() {
        let campaign = draft_campaign(43, ["BASTION_JOB", "ORACLE_JOB", "HUNTER_JOB"], 0);
        let config = SearchConfig {
            boundaries: 1,
            beam_width: 6,
            samples: 2,
            max_steps: 300,
            max_round_actions: 5,
        };
        let result = legend_deep_search(&campaign, &config, 11).unwrap();
        assert!(result.expansions <= 300);
    }
}
