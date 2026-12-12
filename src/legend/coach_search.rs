//! Search with candidate detail, for the Mod's Coach mode.
//!
//! `LegendBatch::search_actions` returns only the chosen action. Coach needs the
//! root candidates too: a visit count and a score per candidate, which is what the
//! overlay draws. This module exposes that without changing the existing entry
//! points, so the archive and training paths keep their current behaviour.

use super::campaign::{LegendBatch, LegendCampaign};
use super::deep_search::{Objective, SearchConfig};
use super::teacher::mix_seed;
use super::LegendPhase;

/// One root candidate as the Coach contract needs it.
#[derive(Clone, Copy, Debug, Default)]
pub struct CoachCandidate {
    pub action: i32,
    /// Root sample count. The consumer divides by the slot total to get a share.
    pub visits: u32,
    /// Tactical Q diagnostic only. The ordered rows also account for outcomes
    /// and settlement XP; consumers must not re-sort on this field.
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
    /// The searched principal variation, starting with `action`.
    ///
    /// Each entry is itself the best searched action at that decision, produced by
    /// stepping a clone of the position and searching again. It is *not* a replay of the
    /// game's own future: the search resamples the tactical RNG at every root, so this is
    /// the line the search believes strongest over plausible futures. `coach_search_slot`
    /// leaves it empty, because a caller that asked for one decision should not pay for
    /// three.
    pub line: Vec<i32>,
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
    search_one(campaign, config, decision_seed, None)
}

fn search_one(
    campaign: &LegendCampaign,
    config: SearchConfig,
    decision_seed: u64,
    mask: Option<&[u8; 74]>,
) -> Option<CoachSearch> {
    // CONTRACT 1: Coach covers battle decisions only; draft and camp stay Intuition-only.
    //
    // This guard is load-bearing, not documentation. `legend_teacher_decision`'s draft arm
    // evaluates a pick by stepping a clone and playing the resulting battle, which is
    // correct for the *leader* pick (it reaches a battle) but not for the three champion
    // picks, which do not. Reaching that arm with a partial draft dereferences a battle
    // that does not exist yet. The old Coach entry point could not hit it because it
    // required a restored snapshot, and a restored snapshot is always mid-battle; a live
    // description can be any phase, so the phase is checked here.
    if campaign.phase() != super::LegendPhase::Battle {
        return None;
    }
    let search = super::deep_search::search_root(
        campaign, &config, mix_seed(decision_seed, 0), mask, Objective::Coach,
    )?;
    let mut out = CoachSearch {
        action: i32::from(search.action),
        ..CoachSearch::default()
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

/// Search one position and continue the line for up to `line_len` decisions.
///
/// Why a separate function rather than a flag on [`coach_search_slot`]: the line costs an
/// extra search per move (roughly 3x at `line_len = 3`), and the training and archive
/// paths call the slot form in a tight loop where that would be pure waste.
///
/// The line stops early -- rather than reporting a shorter one as if it were complete --
/// when a step is illegal, when the phase leaves the battle (victory, defeat, camp), or
/// when a later search produces no decision. `line.len() == 1` is a legitimate answer and
/// means "one move was all this position gave me".
pub fn coach_search_line(
    campaign: &LegendCampaign,
    config: SearchConfig,
    decision_seed: u64,
    line_len: usize,
) -> Option<CoachSearch> {
    coach_search_line_filtered(campaign, config, decision_seed, line_len, None)
}

pub(crate) fn coach_search_line_filtered(
    campaign: &LegendCampaign,
    config: SearchConfig,
    decision_seed: u64,
    line_len: usize,
    root_mask: Option<&[u8; 74]>,
) -> Option<CoachSearch> {
    let mut current = campaign.clone();
    if current.phase() != LegendPhase::Battle {
        return None;
    }
    let mut first: Option<CoachSearch> = None;
    let mut line: Vec<i32> = Vec::with_capacity(line_len.max(1));
    for step in 0..line_len.max(1) {
        // A distinct decision seed per ply: reusing one would make the second search a
        // rerun of the first search's sampled futures against a changed board, which is
        // biased rather than merely correlated.
        let seed = decision_seed ^ (step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        // Keep live turn rules, but never reuse past target restrictions.
        let mask = root_mask.map(|bits| if step == 0 { bits } else { &[0xff; 74] });
        let Some(searched) = search_one(&current, config, seed, mask)
        else {
            break;
        };
        if searched.action < 0 {
            break;
        }
        let action = searched.action;
        if first.is_none() {
            first = Some(searched);
        }
        line.push(action);
        let Ok(action) = u16::try_from(action) else {
            break;
        };
        if current.step(action).is_err() || current.phase() != LegendPhase::Battle {
            break;
        }
    }
    let mut out = first?;
    out.line = line;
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
