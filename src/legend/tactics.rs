use super::{
    LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LegendBattle, LegendCampaign, LegendParty, LegendPhase,
};
use crate::{ACTION_COUNT, Outcome, rng::Pcg32};

#[derive(Clone)]
struct Position {
    battle: LegendBattle,
    party: Option<LegendParty>,
}

impl Position {
    fn actions(&self) -> impl Iterator<Item = u16> + '_ {
        let basic = self.battle.legal_actions();
        let scrolls = self.party.iter().flat_map(|party| party.scrolls().iter());
        basic
            .iter()
            .chain(scrolls.enumerate().filter_map(|(slot, spell)| {
                spell
                    .filter(|id| self.battle.can_cast_scroll(id))
                    .map(|_| LEGEND_CAST_SCROLL + slot as u16)
            }))
            .chain(self.battle.summon_actions(basic))
    }

    fn step(&mut self, action: u16, chance: u64) {
        self.battle.resample_tactical_rng(chance);
        if action >= LEGEND_CAST_SUMMON {
            self.party
                .as_mut()
                .expect("legal tactical summon requires inventory")
                .cast_battle_summon(&mut self.battle, action)
                .expect("legal tactical summon");
        } else if let Some(slot) = action.checked_sub(LEGEND_CAST_SCROLL) {
            self.party
                .as_mut()
                .expect("legal scroll requires inventory")
                .cast_battle_scroll(&mut self.battle, usize::from(slot));
        } else {
            self.battle.step(action).expect("legal tactical action");
        }
    }

    fn score(&self) -> i32 {
        match self.battle.outcome() {
            Outcome::Victory => return 100_000,
            Outcome::Defeat => return -100_000,
            Outcome::Ongoing => {}
        }
        let mut score = 0;
        for (index, unit) in self.battle.units().iter().enumerate() {
            if unit.health() == 0 {
                continue;
            }
            let health = i32::from(unit.health());
            if index < 3 {
                score += 35
                    + health * 6
                    + i32::from(unit.has_protect()) * 8
                    + i32::from(unit.has_rebirth()) * 30
                    - i32::from(unit.has_fatigue()) * 2;
            } else if unit.is_minion() {
                score -= 2 * health;
            } else {
                score -= 55 + 24 * health + i32::from(unit.revenge()) * 2;
            }
        }
        if let Some(party) = &self.party {
            score += 12 * party.scrolls().iter().flatten().count() as i32;
        }
        score - 3 * self.battle.turn() as i32
    }
}

/// A tactical baseline at a live battle root. Chance streams are supplied by
/// the caller and replace the live battle streams before any simulated action.
/// One-step scores are averaged, then the best four actions receive one more
/// decision. That decision averages fresh chance outcomes before maximizing.
pub fn legend_tactical_action(campaign: &LegendCampaign, planner_seed: u64) -> Option<u16> {
    tactical_action(campaign, planner_seed, true)
}

/// One-decision ablation of the two-decision tactical policy.
pub fn legend_one_step_action(campaign: &LegendCampaign, planner_seed: u64) -> Option<u16> {
    tactical_action(campaign, planner_seed, false)
}

fn tactical_action(campaign: &LegendCampaign, planner_seed: u64, look_ahead: bool) -> Option<u16> {
    if campaign.phase() != LegendPhase::Battle {
        return None;
    }
    let root = Position {
        battle: campaign.battle().clone(),
        party: campaign.party().cloned(),
    };
    let mut rng = Pcg32::new(planner_seed);
    let worlds: [u64; 2] =
        std::array::from_fn(|_| (u64::from(rng.next()) << 32) | u64::from(rng.next()));
    let follow_up: [u64; 2] =
        std::array::from_fn(|_| (u64::from(rng.next()) << 32) | u64::from(rng.next()));
    let project = |position: &Position, action, chance| {
        let mut next = position.clone();
        next.step(action, chance);
        next
    };
    let mut ranked = root
        .actions()
        .map(|action| {
            let next = worlds.map(|chance| project(&root, action, chance));
            let score = next.iter().map(Position::score).sum::<i32>();
            (action, score, next)
        })
        .collect::<Vec<_>>();
    ranked.sort_unstable_by_key(|&(action, score, _)| (std::cmp::Reverse(score), action));
    if !look_ahead {
        return ranked.first().map(|(action, _, _)| *action);
    }
    ranked
        .iter()
        .take(4)
        .map(|(action, initial, worlds)| {
            let continuation = worlds
                .iter()
                .map(|next| {
                    next.actions()
                        .map(|candidate| {
                            follow_up
                                .iter()
                                .map(|&chance| project(next, candidate, chance).score())
                                .sum::<i32>()
                        })
                        .max()
                        .unwrap_or_else(|| next.score() * 2)
                })
                .sum::<i32>();
            // Prefer immediate progress when two lines have equal continuation.
            (
                *action,
                (
                    continuation * 4 + initial,
                    *action > 0 && usize::from(*action) < ACTION_COUNT,
                ),
            )
        })
        .max_by_key(|(_, quality)| *quality)
        .map(|(action, _)| action)
}
