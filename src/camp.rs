//! Two-battle training fixture, not the shipped campaign. The first win crosses
//! level two; only original draft offers with an implemented effect are selectable.
use crate::{ACTION_COUNT, ArenaUpgrade, Environment, Outcome, Step, StepError};
use crate::{settlement::Progress, upgrades::UpgradeDraft};

pub const ACTIONS: usize = ACTION_COUNT + 3;
pub const OBS: usize = 29;
pub const START_XP: u32 = 43;
pub const UPGRADES: [(ArenaUpgrade, &str); 3] = [
    (ArenaUpgrade::Pathos, "PATHOS"),
    (ArenaUpgrade::LastRites, "LAST_RITES"),
    (ArenaUpgrade::AxeBoomerang, "AXE_BOOMERANG"),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i16)]
pub enum Phase {
    First = 0,
    Draft = 1,
    Second = 2,
    Finished = 3,
}

pub struct Camp {
    battle: Environment,
    next_seed: u64,
    next_fire: bool,
    draft: UpgradeDraft,
    progress: Progress,
    offered: u8,
    equipped: ArenaUpgrade,
    phase: Phase,
}

impl Camp {
    /// Returns None for a reward seed with no implemented level-two choice.
    pub fn new(
        battle_seed: u64,
        reward_seed: u64,
        next_seed: u64,
        next_fire: bool,
    ) -> Option<Self> {
        Self::offered(reward_seed).map(|(draft, offered)| Self {
            battle: Environment::new(battle_seed),
            next_seed,
            next_fire,
            draft,
            progress: Progress::new(START_XP),
            offered,
            equipped: ArenaUpgrade::None,
            phase: Phase::First,
        })
    }

    fn offered(seed: u64) -> Option<(UpgradeDraft, u8)> {
        let mut draft = UpgradeDraft::new(seed);
        let offers = draft.offer(2).ok()?;
        let mask = UPGRADES.iter().enumerate().fold(0, |bits, (i, (_, id))| {
            bits | (u8::from(offers.iter().any(|offer| offer.id == *id)) << i)
        });
        (mask != 0).then_some((draft, mask))
    }

    pub fn offer_mask(reward_seed: u64) -> u8 {
        Self::offered(reward_seed).map_or(0, |(_, mask)| mask)
    }

    /// Curriculum: condition original level-two drafts on two supported choices.
    /// The battle seeds and the next encounter type are independent of that filter.
    pub fn curriculum(seed: u64) -> Self {
        fn mix(mut x: u64) -> u64 {
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        }
        let next = mix(seed ^ 0xa1e7be0b3d397850);
        let fire = mix(seed ^ 0x0bdf6583b34dc101) & 1 != 0;
        let mut cursor = seed ^ 0xf1d88c7112e6ca10;
        for _ in 0..256 {
            cursor = cursor.wrapping_add(0x9e3779b97f4a7c15);
            if let Some(camp) = Self::new(seed, mix(cursor), next, fire)
                && camp.offered.count_ones() == 2
            {
                return camp;
            }
        }
        Self::new(seed, if cursor & 1 == 0 { 57 } else { 58 }, next, fire).unwrap()
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn observation(&self) -> [i16; OBS] {
        let mut out = [0; OBS];
        let state = self.battle.observation();
        out[..4].copy_from_slice(&[
            state.0 as i16,
            state.1.into(),
            state.2 as i16,
            state.3 as i16,
        ]);
        for (dst, unit) in out[4..20].chunks_exact_mut(4).zip(state.4) {
            dst.copy_from_slice(&unit);
        }
        out[20..24].copy_from_slice(&[-1, 0, -1, 0]);
        for (out, (tile, hp)) in out[20..24].chunks_exact_mut(2).zip(self.battle.wisps()) {
            out.copy_from_slice(&[i16::from(tile), i16::from(hp)]);
        }
        out[24..].copy_from_slice(&[
            self.phase as i16,
            self.progress.xp() as i16,
            self.progress.level() as i16,
            self.equipped as i16,
            i16::from(self.next_fire),
        ]);
        out
    }

    pub fn legal_mask(&self) -> u128 {
        match self.phase {
            Phase::First | Phase::Second => {
                let [lo, hi] = self.battle.legal_actions().words();
                u128::from(lo) | (u128::from(hi) << 64)
            }
            Phase::Draft => u128::from(self.offered) << ACTION_COUNT,
            Phase::Finished => 0,
        }
    }

    pub fn step(&mut self, action: u16) -> Result<Step, StepError> {
        if self.phase == Phase::Finished {
            return Err(StepError::EpisodeOver);
        }
        if usize::from(action) >= ACTIONS || (self.legal_mask() >> action) & 1 == 0 {
            return Err(StepError::IllegalAction(action));
        }
        if self.phase == Phase::Draft {
            let (upgrade, id) = UPGRADES[usize::from(action) - ACTION_COUNT];
            self.draft.choose(id).expect("already validated offer");
            self.equipped = upgrade;
            self.battle = Environment::arena(self.next_seed, self.next_fire, upgrade);
            self.phase = Phase::Second;
            return Ok(Step {
                reward: 0,
                terminated: false,
                truncated: false,
            });
        }
        let mut step = self.battle.step(action)?;
        if self.battle.outcome() == Outcome::Victory {
            self.progress
                .stage(self.battle.victory_xp().unwrap())
                .unwrap();
            self.progress.claim().unwrap();
            if self.phase == Phase::First {
                debug_assert_eq!(self.progress.level(), 2);
                self.phase = Phase::Draft;
                step.reward = 0;
                step.terminated = false;
                return Ok(step);
            }
        }
        if step.terminated || step.truncated {
            self.phase = Phase::Finished;
        }
        Ok(step)
    }
}
