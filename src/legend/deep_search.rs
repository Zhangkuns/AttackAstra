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
use std::rc::Rc;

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
    /// DEEP4 horizon and width, with 50% more samples and work per decision.
    pub const DEEP4X: Self = Self {
        samples: 24,
        max_steps: 96_000,
        ..Self::DEEP4
    };

    pub fn named(name: &str) -> Option<Self> {
        match name {
            "light" => Some(Self::LIGHT),
            "standard" => Some(Self::STANDARD),
            "deep" => Some(Self::DEEP),
            "deep2" => Some(Self::DEEP2),
            "deep3" => Some(Self::DEEP3),
            "deep4" => Some(Self::DEEP4),
            "deep4x" => Some(Self::DEEP4X),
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
    party: Rc<LegendParty>,
    live: bool,
}

impl Position {
    // BattleState_Nothing enables the button only once every living
    // champion's basic is used. Offline training allows ending early.
    fn can_end_turn(&self) -> bool {
        !self.live || self.battle.units()[..3].iter().all(|u| u.health == 0 || u.used)
    }

    fn legal_actions(&self) -> Vec<u16> {
        let basic = self.battle.legal_actions();
        let mut actions = basic.iter().collect::<Vec<_>>();
        if !self.can_end_turn() {
            actions.retain(|&a| a != 0);
        }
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
            Rc::make_mut(&mut self.party)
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
            Rc::make_mut(&mut self.party)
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

    /// Representative actions for one beam node, written into `actions` with zero heap allocations.
    /// Basic-action destinations are compressed to the closest approaches plus one retreat tile
    /// per hero; scrolls and summon slots are kept separately so long-horizon resources are not
    /// pruned by a shallow positional score alone.
    fn proposed_actions_into(&self, max_round_actions: usize, actions: &mut Vec<u16>) {
        actions.clear();
        let board = self.battle.board();
        let units = self.battle.units();
        let mut enemy_tiles = [0u8; 32];
        let mut enemy_len = 0usize;
        for unit in units.iter().skip(3) {
            if unit.health() != 0 {
                enemy_tiles[enemy_len] = unit.tile();
                enemy_len += 1;
            }
        }
        let nearest_enemy = |tile: u8| -> u8 {
            let row = &board.distance[usize::from(tile)];
            let mut best = u8::MAX;
            for &et in &enemy_tiles[..enemy_len] {
                let d = row[usize::from(et)];
                if d < best {
                    best = d;
                }
            }
            best
        };

        let basic = self.battle.legal_actions();
        let mut ranked_by_actor: [[(u8, u8, u8); TILE_COUNT]; 3] = [[(0, 0, 0); TILE_COUNT]; 3];
        let mut ranked_len = [0usize; 3];
        let hero_tiles = [
            usize::from(units[0].tile()),
            usize::from(units[1].tile()),
            usize::from(units[2].tile()),
        ];
        for action in basic.iter() {
            if action != 0 {
                let off = usize::from(action - 1);
                let actor = off / TILE_COUNT;
                if actor < 3 {
                    let tile = (off % TILE_COUNT) as u8;
                    let idx = ranked_len[actor];
                    ranked_by_actor[actor][idx] = (
                        nearest_enemy(tile),
                        board.distance[hero_tiles[actor]][usize::from(tile)],
                        tile,
                    );
                    ranked_len[actor] = idx + 1;
                }
            }
        }
        for actor in 0..3 {
            let len = ranked_len[actor];
            if len == 0 {
                continue;
            }
            let ranked = &mut ranked_by_actor[actor][..len];
            ranked.sort_unstable();
            let mut kept = [0u8; 4];
            let mut kept_len = 0usize;
            let mut last = None;
            for &(distance, _, tile) in ranked.iter() {
                if last != Some(distance) && kept_len < 3 {
                    kept[kept_len] = tile;
                    kept_len += 1;
                    last = Some(distance);
                }
            }
            let retreat = ranked[len - 1].2;
            if !kept[..kept_len].contains(&retreat) {
                kept[kept_len] = retreat;
                kept_len += 1;
            }
            let base = 1 + actor as u16 * TILE_COUNT as u16;
            for &tile in &kept[..kept_len] {
                actions.push(base + u16::from(tile));
            }
        }
        for (slot, spell) in self.party.scrolls().iter().enumerate() {
            if spell.is_some_and(|id| self.battle.can_cast_scroll(id)) {
                actions.push(LEGEND_CAST_SCROLL + slot as u16);
            }
        }
        // At most two summon destinations per equipped slot, nearest first (exact top-2 without heap alloc).
        let mut best2: [[(u8, u16); 2]; 12] = [[(u8::MAX, u16::MAX); 2]; 12];
        let mut best_len: [u8; 12] = [0; 12];
        for action in self.battle.summon_actions(basic) {
            let offset = usize::from(action - LEGEND_CAST_SUMMON);
            let (slot, tile) = (offset / TILE_COUNT, (offset % TILE_COUNT) as u8);
            if slot < 12 {
                let item = (nearest_enemy(tile), action);
                let len = best_len[slot];
                if len == 0 {
                    best2[slot][0] = item;
                    best_len[slot] = 1;
                } else if len == 1 {
                    if item < best2[slot][0] {
                        best2[slot][1] = best2[slot][0];
                        best2[slot][0] = item;
                    } else {
                        best2[slot][1] = item;
                    }
                    best_len[slot] = 2;
                } else if item < best2[slot][1] {
                    if item < best2[slot][0] {
                        best2[slot][1] = best2[slot][0];
                        best2[slot][0] = item;
                    } else {
                        best2[slot][1] = item;
                    }
                }
            }
        }
        for slot in 0..12 {
            for k in 0..usize::from(best_len[slot]) {
                actions.push(best2[slot][k].1);
            }
        }
        if self.can_end_turn() {
            actions.push(0);
        }
        actions.sort_unstable();
        actions.dedup();
        if actions.len() > max_round_actions * 6 {
            let end = actions.iter().position(|&a| a == 0);
            if let Some(end) = end {
                actions.remove(end);
                actions.truncate(max_round_actions * 6 - 1);
                actions.push(0);
            } else {
                actions.truncate(max_round_actions * 6);
            }
        }
    }
}

fn mix(a: u64, b: u64) -> u64 {
    let mut z = a.wrapping_add(b.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Clone, Copy, Default)]
struct RootStats {
    score_sum: i64,
    xp_sum: u64,
    samples: u16,
    boundaries: u8,
    expansions: u32,
    wins: u16,
    losses: u16,
}

impl RootStats {
    // Compare rates, not totals: a step cap can give roots unequal sample counts.
    // u32 settlement * u16 samples * u16 denominator fits in u64.
    fn coach_cmp(&self, other: &Self) -> std::cmp::Ordering {
        let a = u64::from(self.samples);
        let b = u64::from(other.samples);
        (a != 0).cmp(&(b != 0))
            .then_with(|| (u64::from(self.wins) * b).cmp(&(u64::from(other.wins) * a)))
            .then_with(|| (u64::from(other.losses) * a).cmp(&(u64::from(self.losses) * b)))
            .then_with(|| (self.xp_sum * b).cmp(&(other.xp_sum * a)))
            .then_with(|| (self.score_sum * b as i64).cmp(&(other.score_sum * a as i64)))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Objective {
    Teacher,
    Coach,
}

// A sample keeps the best continuation, including later higher-XP wins.
// Keep settlement separate from the bounded tactical Q diagnostic: XP is
// neither a win probability nor a bonus that can outweigh a lost battle.
#[inline]
fn leaf_value(position: &Position, objective: Objective) -> (i32, u32) {
    match position.outcome() {
        Outcome::Victory if objective == Objective::Coach => {
            (1_000, position.battle.victory_xp().expect("victory").total())
        }
        Outcome::Victory => (1_000, 0),
        Outcome::Defeat => (-1_000, 0),
        Outcome::Ongoing => ((position.score() / 10).clamp(-200, 200), 0),
    }
}

/// Run the stochastic beam search at one live battle decision.
pub fn legend_deep_search(
    campaign: &LegendCampaign,
    config: &SearchConfig,
    seed: u64,
) -> Option<SearchResult> {
    search_root(campaign, config, seed, None, Objective::Teacher)
}

pub(super) fn search_root(
    campaign: &LegendCampaign,
    config: &SearchConfig,
    seed: u64,
    mask: Option<&[u8; 74]>,
    objective: Objective,
) -> Option<SearchResult> {
    if campaign.phase() != LegendPhase::Battle {
        return None;
    }
    let root = Position {
        battle: campaign.battle().clone(),
        party: Rc::new(campaign.party().cloned()?),
        live: mask.is_some(),
    };
    let mut legal = root.legal_actions();
    if let Some(bits) = mask {
        legal.retain(|&a| bits[usize::from(a) >> 3] & (0x80 >> (a & 7)) != 0);
    }
    let num_root = legal.len();
    let mut stats = vec![RootStats::default(); num_root];
    let mut sample_best = vec![(i32::MIN, 0); num_root];
    let mut expansions = 0usize;
    let mut truncated = false;
    let mut deepest = 0u8;

    let mut children: Vec<(i32, Node)> = Vec::with_capacity(num_root);
    let mut root_boundary: Vec<(i32, Node)> = Vec::with_capacity(8);
    let mut round_boundary: Vec<(i32, Node)> = Vec::with_capacity(config.beam_width * 4);
    let mut next: Vec<(i32, Node)> = Vec::with_capacity(config.beam_width * 16);
    let mut proposed: Vec<u16> = Vec::with_capacity(72);

    for sample in 0..config.samples {
        let chance = mix(seed, sample as u64);
        let mut root_world = root.clone();
        root_world
            .battle
            .resample_tactical_rng(chance ^ 0x5bf0_3635_1a2f_9e11);
        sample_best.fill((i32::MIN, 0));
        children.clear();
        root_boundary.clear();

        for (ridx, &action) in legal.iter().enumerate() {
            if expansions >= config.max_steps {
                truncated = true;
                break;
            }
            let mut child = root_world.clone();
            if !child.step(action) {
                continue;
            }
            expansions += 1;
            let leaf = leaf_value(&child, objective);
            sample_best[ridx] = sample_best[ridx].max(leaf);
            let value = leaf.0;
            stats[ridx].expansions += 1;
            if child.outcome() != Outcome::Ongoing {
                continue;
            }
            if action == 0 {
                stats[ridx].boundaries = stats[ridx].boundaries.max(1);
                deepest = deepest.max(1);
                root_boundary.push((
                    value,
                    Node {
                        position: child,
                        root_idx: ridx as u16,
                    },
                ));
                continue;
            }
            children.push((
                value,
                Node {
                    position: child,
                    root_idx: ridx as u16,
                },
            ));
        }
        children.sort_unstable_by_key(|&(value, _)| std::cmp::Reverse(value));
        let mut beam: Vec<Node> = children
            .drain(..)
            .take(config.root_width())
            .map(|(_, node)| node)
            .collect();

        for boundary in 1..=config.boundaries {
            if truncated {
                break;
            }
            round_boundary.clear();
            if boundary == 1 {
                round_boundary.append(&mut root_boundary);
            }
            let mut layer = beam;
            for _ in 0..config.max_round_actions {
                next.clear();
                for node in &layer {
                    node.position
                        .proposed_actions_into(config.max_round_actions, &mut proposed);
                    let ridx = usize::from(node.root_idx);
                    for &action in &proposed {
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
                        let leaf = leaf_value(&child, objective);
                        sample_best[ridx] = sample_best[ridx].max(leaf);
                        let value = leaf.0;
                        let entry = &mut stats[ridx];
                        entry.expansions += 1;
                        if child.outcome() != Outcome::Ongoing {
                            continue;
                        }
                        let next_node = Node {
                            position: child,
                            root_idx: node.root_idx,
                        };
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
                layer.clear();
                layer.extend(next.drain(..).take(config.beam_width).map(|(_, node)| node));
            }
            if boundary == config.boundaries || truncated || round_boundary.is_empty() {
                break;
            }
            round_boundary.sort_unstable_by_key(|&(value, _)| std::cmp::Reverse(value));
            beam = round_boundary
                .drain(..)
                .take(config.beam_width)
                .map(|(_, node)| node)
                .collect();
        }

        for (ridx, &(value, xp)) in sample_best.iter().enumerate() {
            if value != i32::MIN {
                let entry = &mut stats[ridx];
                entry.score_sum += i64::from(value);
                entry.xp_sum += u64::from(xp);
                entry.samples += 1;
                entry.wins += u16::from(value >= 1_000);
                entry.losses += u16::from(value <= -1_000);
            }
        }
        if truncated {
            break;
        }
    }

    if expansions == 0 {
        return None;
    }
    let mut roots = legal.into_iter().zip(stats).collect::<Vec<_>>();
    if objective == Objective::Coach {
        roots.sort_unstable_by(|(a, left), (b, right)| right.coach_cmp(left).then(a.cmp(b)));
    }
    let mut candidates = roots.into_iter()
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
    if objective == Objective::Teacher {
        candidates.sort_unstable_by_key(|candidate| (std::cmp::Reverse(candidate.score), candidate.action));
    }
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
    root_idx: u16,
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
    fn coach_compares_outcomes_then_exact_settlement_rates() {
        let stats = |samples, wins, losses, xp_sum| RootStats {
            samples, wins, losses, xp_sum, ..RootStats::default()
        };
        let two = stats(2, 2, 0, 201);
        assert!(two.coach_cmp(&stats(3, 3, 0, 301)).is_gt());
        assert!(two.coach_cmp(&stats(4, 4, 0, 402)).is_eq());
        assert!(two.coach_cmp(&stats(24, 23, 0, 9000)).is_gt());
        assert!(stats(2, 1, 0, 10).coach_cmp(&stats(2, 1, 1, 9000)).is_gt());
        assert!(stats(1, 0, 1, 0).coach_cmp(&RootStats::default()).is_gt());
    }

    #[test]
    fn coach_bloom_preserves_six_survivor_xp_before_regenerate() {
        use crate::legend::{LivePosition, LiveUnit, coach_search_line_filtered};
        // Reduced scenario 12: Bloom to (2,-1) displaces the 2-HP ally
        // onto the ray; stopping at (3,0) keeps them alive. Both can win.
        let unit = |job_id, tile, health, used| LiveUnit {
            job_id, tile, health, max_health: 10, used, revenge: 0,
        };
        let c = LegendCampaign::from_live(LivePosition {
            scenario_index: 12, encounter_index: 2, turn: 3, blocked: 0,
            units: &[
                unit("TEMPLAR_JOB", 15, 2, true),
                unit("DRUID_JOB", 20, 2, false),
                unit("GLADIATOR_JOB", 16, 4, true),
                unit("GIANT_JOB", 14, 3, false),
            ],
            party_jobs: ["TEMPLAR_JOB", "DRUID_JOB", "GLADIATOR_JOB"],
            leader: 0, seed: 3453296434, xp: 97,
            minion_job_code: None, minions_per_turn: 0,
            summon_codes: [[0; 4]; 3], equipped: &[],
            scroll_codes: [0, crate::legend::camp::scroll_code("SPELL_REGENERATE_2"), 0, 0],
        }).unwrap();
        let mut mask = [0u8; 74];
        let totals = [42u16, 47].map(|action| {
            let mut copy = c.clone();
            mask[usize::from(action / 8)] |= 0x80 >> (action % 8);
            copy.step(action).unwrap();
            copy.step(217).unwrap();
            let xp = copy.battle().victory_xp().unwrap();
            assert_eq!(copy.progress().xp(), 97 + xp.total());
            assert_eq!(xp.survivors, if action == 42 { 12 } else { 18 });
            xp.total()
        });
        assert_eq!(totals[1], totals[0] + 6);
        let result = coach_search_line_filtered(&c, SearchConfig::DEEP4X, 7, 3, Some(&mask)).unwrap();
        assert_eq!(result.action, 47);
        assert_eq!(result.candidates[0].action, 47);
        assert_eq!(result.candidates[1].action, 42);
        assert_eq!(result.line, [47, 217]);
        println!("scenario=12 XP for 42/47: {totals:?}; PV={:?}", result.line);
    }

    #[test]
    fn live_beam_and_pv_wait_for_all_living_basics() {
        let c = draft_campaign(42, ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"], 1);
        let mut p = Position {
            battle: c.battle().clone(), party: Rc::new(c.party().unwrap().clone()), live: true,
        };
        let mut proposals = Vec::new();
        for n in 0..=3 {
            p.proposed_actions_into(6, &mut proposals);
            assert_eq!(proposals.contains(&0), n == 3);
            assert_eq!(p.legal_actions().contains(&0), n == 3);
            if n < 3 {
                p.battle.units_mut()[n].used = true;
            }
        }
        assert!(p.step(0));
        assert!(!p.can_end_turn());
        p.live = false;
        assert!(p.can_end_turn());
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
