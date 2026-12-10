//! Search with candidate detail, for the Mod's Coach mode.
//!
//! `LegendBatch::search_actions` returns only the chosen action. Coach needs the
//! root candidates too: a visit count and a score per candidate, which is what the
//! overlay draws. This module exposes that without changing the existing entry
//! points, so the archive and training paths keep their current behaviour.

use super::campaign::{LegendBatch, LegendCampaign};
use super::deep_search::SearchConfig;
use super::teacher::{BattleTeacher, legend_teacher_decision};

/// One root candidate as the Coach contract needs it.
#[derive(Clone, Copy, Debug, Default)]
pub struct CoachCandidate {
    pub action: i32,
    /// Root sample count. The consumer divides by the slot total to get a share.
    pub visits: u32,
    /// Raw search score. Comparable only within one decision: it is a beam score,
    /// not a calibrated value, so the overlay must not present it as a win rate.
    pub score: i32,
}

/// Full result of one Coach search.
#[derive(Clone, Debug, Default)]
pub struct CoachSearch {
    pub action: i32,
    pub total_visits: u32,
    pub candidates: Vec<CoachCandidate>,
    pub expansions: u32,
    pub truncated: bool,
    pub depth: u8,
}

/// Fixed output width so the FFI can write into a caller buffer.
pub const COACH_WIDTH: usize = 4;

/// Search one slot and return the full result.
///
/// `None` means the slot is absent or not mid-battle, which the caller turns into
/// the contract's `coach_unavailable`.
pub fn coach_search_slot(
    envs: &[LegendCampaign],
    slot: usize,
    config: SearchConfig,
    decision_seed: u64,
) -> Option<CoachSearch> {
    let campaign = envs.get(slot)?;
    let decision = legend_teacher_decision(campaign, BattleTeacher::Deep(config), decision_seed, 0)?;
    let mut out = CoachSearch {
        action: i32::from(decision.action),
        ..CoachSearch::default()
    };
    // A non-search answer is a valid decision but carries no candidates; the caller
    // sees an empty candidate list and reports it rather than inventing values.
    let Some(search) = decision.search else {
        return Some(out);
    };
    out.expansions = search.expansions.min(u32::MAX as usize) as u32;
    out.truncated = search.truncated;
    out.depth = search.depth;
    out.total_visits = search.candidates.iter().map(|c| u32::from(c.samples)).sum();
    out.candidates = search
        .candidates
        .iter()
        .take(COACH_WIDTH)
        .map(|c| CoachCandidate {
            action: i32::from(c.action),
            visits: u32::from(c.samples),
            score: c.score,
        })
        .collect();
    Some(out)
}

impl LegendBatch {
    /// Coach search for the first `count` slots, written flat into caller buffers.
    ///
    /// Per slot, `COACH_WIDTH` entries each: `actions` (i32), `visits` (u32),
    /// `scores` (i32); plus `totals` (u32) and `chosen` (i32) per slot.
    ///
    /// Returns how many slots produced a result. A slot that was not mid-battle
    /// leaves `chosen[slot] == -1` and its candidate entries at -1/0.
    pub fn coach_search_into(
        &self,
        config: SearchConfig,
        decision_seed: u64,
        count: usize,
        chosen: &mut [i32],
        actions: &mut [i32],
        visits: &mut [u32],
        scores: &mut [i32],
        totals: &mut [u32],
    ) -> usize {
        let envs = self.environments();
        let slots = count.min(envs.len());
        for slot in 0..slots {
            let base = slot * COACH_WIDTH;
            for i in 0..COACH_WIDTH {
                actions[base + i] = -1;
                visits[base + i] = 0;
                scores[base + i] = 0;
            }
            totals[slot] = 0;
            chosen[slot] = -1;
            if let Some(result) = coach_search_slot(envs, slot, config, decision_seed) {
                chosen[slot] = result.action;
                totals[slot] = result.total_visits;
                for (i, candidate) in result.candidates.iter().enumerate().take(COACH_WIDTH) {
                    actions[base + i] = candidate.action;
                    visits[base + i] = candidate.visits;
                    scores[base + i] = candidate.score;
                }
            }
        }
        (0..slots).filter(|&slot| chosen[slot] >= 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn width_matches_the_contract_top_k() {
        // CONTRACT 2.2 reports Top-3; the buffer holds one spare candidate so the
        // caller can tell "there was a fourth" without a second query.
        assert_eq!(COACH_WIDTH, 4);
    }
}
