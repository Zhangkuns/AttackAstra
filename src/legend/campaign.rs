use super::camp::SCROLL_SLOTS;
use super::{LegendBattle, LegendParty, LegendReward, LegendSetup, legend_champions};
use crate::batch::LengthError;
use crate::rng::Pcg32;
use crate::settlement::Progress;
use crate::{ACTION_COUNT, Outcome, StepError, TILE_COUNT};
use rayon::prelude::*;

pub const LEGEND_CONTINUE: u16 = ACTION_COUNT as u16;
pub const LEGEND_PICK_CHAMPION: u16 = LEGEND_CONTINUE + 1;
pub const LEGEND_PICK_LEADER: u16 = LEGEND_PICK_CHAMPION + 12;
pub const LEGEND_OPEN_SCROLL: u16 = LEGEND_PICK_LEADER + 3;
pub const LEGEND_OPEN_SUMMON: u16 = LEGEND_OPEN_SCROLL + 1;
pub const LEGEND_OPEN_UPGRADE: u16 = LEGEND_OPEN_SUMMON + 1;
pub const LEGEND_SKIP_SCROLL: u16 = LEGEND_OPEN_UPGRADE + 1;
pub const LEGEND_PICK_SUMMON: u16 = LEGEND_SKIP_SCROLL + 1;
pub const LEGEND_PICK_UPGRADE: u16 = LEGEND_PICK_SUMMON + 3;
pub const LEGEND_PICK_SCROLL: u16 = LEGEND_PICK_UPGRADE + 3;
pub const LEGEND_CAST_SCROLL: u16 = LEGEND_PICK_SCROLL + 2 * 16 * 3;
pub const LEGEND_CAST_SUMMON: u16 = LEGEND_CAST_SCROLL + SCROLL_SLOTS as u16;
pub(super) const SUMMON_SLOTS_PER_CHAMPION: usize = 4;
pub(super) const SUMMON_SLOTS: usize = 3 * SUMMON_SLOTS_PER_CHAMPION;
pub const LEGEND_FULL_ACTIONS: usize = LEGEND_CAST_SUMMON as usize + SUMMON_SLOTS * TILE_COUNT;
const ENCOUNTER_COUNT: usize = 12;
pub(crate) const LEGEND_OBS: usize = 8 + TILE_COUNT * 7;
pub(crate) const LEGEND_V2_OBS: usize = LEGEND_OBS + 42;
// Three Haste values, three Lunge flags, and three recent living party slots.
pub(crate) const LEGEND_V3_OBS: usize = LEGEND_V2_OBS + 9;
// One spent flag per equipped summon slot, in champion/slot order.
pub const LEGEND_V4_OBS: usize = LEGEND_V3_OBS + SUMMON_SLOTS;
pub const LEGEND_TILE_MODIFIER_WIDTH: usize = 5;
pub(crate) const LEGEND_V5_OBS: usize = LEGEND_V4_OBS + TILE_COUNT * LEGEND_TILE_MODIFIER_WIDTH + 4;
pub const LEGEND_FULL_OBS: usize = LEGEND_V5_OBS + 1;

/// Each offer side has 16 replacement masks and three incoming discard choices.
pub fn legend_scroll_action(side: usize, replace: u8, drop: u8) -> Option<u16> {
    let discard = match drop {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => return None,
    };
    (side < 2 && replace < 16)
        .then(|| LEGEND_PICK_SCROLL + (side as u16 * 16 + u16::from(replace)) * 3 + discard)
}

fn decode_scroll_action(action: u16) -> (usize, u8, u8) {
    let offset = action - LEGEND_PICK_SCROLL;
    let drop = [0, 1, 2][usize::from(offset % 3)];
    (usize::from(offset / 48), (offset / 3 % 16) as u8, drop)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum LegendPhase {
    Battle,
    Camp,
    Victory,
    Defeat,
    Draft,
}

/// Shared state for the Legend route, encounter rules, and optional party draft.
#[derive(Clone)]
pub struct LegendCampaign {
    setup: LegendSetup,
    encounter_index: usize,
    battle: Option<LegendBattle>,
    draft: Option<[Option<usize>; 3]>,
    party: Option<LegendParty>,
    seed: u64,
    progress: Progress,
    phase: LegendPhase,
}

impl LegendCampaign {
    pub fn new(seed: u64) -> Self {
        let setup = LegendSetup::from_seed(seed);
        let battle = LegendBattle::from_setup(
            setup.encounter(0, 0).expect("first Legend encounter"),
            Pcg32::new(seed),
            Pcg32::new(seed),
        )
        .expect("supported Legend encounter");
        Self {
            setup,
            encounter_index: 0,
            battle: Some(battle),
            draft: None,
            party: None,
            seed,
            progress: Progress::default(),
            phase: LegendPhase::Battle,
        }
    }

    /// Starts with an empty roster under the fully unlocked profile.
    pub fn full_unlock(seed: u64) -> Self {
        Self {
            setup: LegendSetup::from_seed(seed),
            encounter_index: 0,
            battle: None,
            draft: Some([None; 3]),
            party: None,
            seed,
            progress: Progress::default(),
            phase: LegendPhase::Draft,
        }
    }

    pub fn reset(&mut self, seed: u64) {
        *self = if self.draft.is_some() || self.party.is_some() {
            Self::full_unlock(seed)
        } else {
            Self::new(seed)
        };
    }

    pub fn party(&self) -> Option<&LegendParty> {
        self.party.as_ref()
    }

    pub fn location(&self) -> (usize, usize) {
        (self.encounter_index / 3, self.encounter_index % 3)
    }

    pub fn battle(&self) -> &LegendBattle {
        self.battle
            .as_ref()
            .expect("battle requested before roster selection")
    }

    #[cfg(test)]
    pub(super) fn set_abattoir_fixture(&mut self) {
        self.battle.as_mut().unwrap().set_abattoir_fixture();
    }

    #[cfg(test)]
    pub(super) fn opening_fixture_parts(&mut self) -> (&mut LegendParty, &mut LegendBattle) {
        (self.party.as_mut().unwrap(), self.battle.as_mut().unwrap())
    }

    pub fn progress(&self) -> Progress {
        self.progress
    }

    pub fn phase(&self) -> LegendPhase {
        self.phase
    }

    #[inline]
    pub(crate) fn write_observation(&self, obs: &mut [i16]) {
        let Some(battle) = &self.battle else {
            obs.fill(0);
            obs[0] = i16::from(LegendPhase::Draft as u8);
            obs[3] = -1;
            obs[5] = 1;
            return;
        };
        let (region, encounter) = self.location();
        obs[..8].copy_from_slice(&[
            i16::from(self.phase as u8),
            region as i16,
            encounter as i16,
            self.setup.regions()[region].scenario_indices[encounter] as i16,
            self.progress.xp().min(i16::MAX as u32) as i16,
            self.progress.level() as i16,
            battle.turn().min(i16::MAX as u32) as i16,
            battle.actions().clamp(i16::MIN.into(), i16::MAX.into()) as i16,
        ]);
        let board = battle.board();
        obs[8..LEGEND_OBS].copy_from_slice(&board.base_obs);
        let blocked = battle.blocked_tiles();
        if blocked != board.blocked {
            let mut diff = blocked ^ board.blocked;
            while diff != 0 {
                let tile = diff.trailing_zeros() as usize;
                diff &= diff - 1;
                obs[8 + tile * 7 + 2] = ((blocked >> tile) & 1) as i16;
            }
        }
        for unit in battle.units() {
            if unit.health() != 0 {
                let start = 8 + usize::from(unit.tile()) * 7 + 3;
                obs[start..start + 4].copy_from_slice(&unit.tile_features());
            }
        }
    }

    pub fn write_full_observation(&self, obs: &mut [i16; LEGEND_FULL_OBS]) {
        if self.phase != LegendPhase::Battle {
            let (legacy, extension) = obs.split_at_mut(LEGEND_V4_OBS);
            self.write_v4_observation(legacy);
            extension.fill(0);
            return;
        }
        let (legacy, extension) = obs.split_at_mut(LEGEND_V4_OBS);
        self.write_v4_observation(legacy);
        extension.fill(0);
        let battle = self.battle();
        for unit in battle.units() {
            if unit.health() != 0 {
                let start = usize::from(unit.tile()) * LEGEND_TILE_MODIFIER_WIDTH;
                extension[start..start + LEGEND_TILE_MODIFIER_WIDTH]
                    .copy_from_slice(&unit.modifier_features());
            }
        }
        let tail = &mut extension[TILE_COUNT * LEGEND_TILE_MODIFIER_WIDTH..];
        tail[0] = battle.previous_skill_code();
        tail[1..4].copy_from_slice(&battle.observation_counters());
        tail[4] = battle.last_scroll_code();
    }

    pub(crate) fn write_v4_observation(&self, obs: &mut [i16]) {
        debug_assert_eq!(obs.len(), LEGEND_V4_OBS);
        self.write_observation(&mut obs[..LEGEND_OBS]);
        let extra = &mut obs[LEGEND_OBS..];
        extra.fill(0);
        if let Some(draft) = self.draft {
            for (slot, index) in extra.iter_mut().zip(draft) {
                *slot = index.map_or(0, |i| i as i16 + 1);
            }
        }
        let Some(party) = &self.party else { return };
        party.write_observation(&mut extra[..42]);
        if self.phase == LegendPhase::Battle {
            let battle = self.battle();
            battle.write_temporary_summons(&mut extra[8..20]);
            for (slot, unit) in battle.units()[..3].iter().enumerate() {
                if unit.health() != 0 {
                    extra[42 + slot] = unit.haste() as i16;
                    extra[45 + slot] = i16::from(unit.has_lunge());
                }
            }
            for (cell, actor) in extra[48..51].iter_mut().zip(battle.living_move_order()) {
                *cell = actor;
            }
            for (slot, cell) in obs[LEGEND_V3_OBS..].iter_mut().enumerate() {
                *cell = i16::from(battle.summon_spent(slot));
            }
        }
    }

    pub fn legal_actions(&self) -> impl Iterator<Item = u16> + '_ {
        match self.phase {
            LegendPhase::Battle => {
                let battle = self.battle();
                let basic = battle.legal_actions();
                let mut scroll_bits = 0u8;
                if let Some(party) = &self.party {
                    for (slot, scroll) in party.scrolls().iter().copied().enumerate() {
                        if let Some(id) = scroll
                            && battle.can_cast_scroll(id)
                        {
                            scroll_bits |= 1 << slot;
                        }
                    }
                }
                let (summon_tiles, summon_active) = battle.summon_action_masks(basic);
                LegendActionIter {
                    battle: basic.0,
                    camp: 0,
                    scroll_bits,
                    summon_tiles,
                    summon_active,
                }
            }
            LegendPhase::Camp => {
                let camp = self.party.as_ref().map_or_else(
                    || CampActions::one(LEGEND_CONTINUE).0,
                    |p| CampActions::from_party(p).0,
                );
                LegendActionIter {
                    battle: 0,
                    camp,
                    scroll_bits: 0,
                    summon_tiles: [0; SUMMON_SLOTS],
                    summon_active: 0,
                }
            }
            LegendPhase::Draft => {
                let draft = self.draft.expect("draft phase");
                let mut actions = CampActions::default();
                if let Some(role) = draft.iter().position(Option::is_none) {
                    for (index, champion) in legend_champions().iter().enumerate() {
                        if champion.role == role {
                            actions.add(LEGEND_PICK_CHAMPION + index as u16);
                        }
                    }
                } else {
                    for role in 0..3 {
                        actions.add(LEGEND_PICK_LEADER + role);
                    }
                }
                LegendActionIter {
                    battle: 0,
                    camp: actions.0,
                    scroll_bits: 0,
                    summon_tiles: [0; SUMMON_SLOTS],
                    summon_active: 0,
                }
            }
            LegendPhase::Victory | LegendPhase::Defeat => LegendActionIter {
                battle: 0,
                camp: 0,
                scroll_bits: 0,
                summon_tiles: [0; SUMMON_SLOTS],
                summon_active: 0,
            },
        }
    }

    pub(crate) fn write_obs_and_mask(&self, obs: &mut [i16], mask: &mut [u8], obs_width: usize) {
        match obs_width {
            LEGEND_FULL_OBS => {
                self.write_full_observation(obs.try_into().expect("full observation width"));
            }
            LEGEND_V5_OBS => {
                let mut full = [0; LEGEND_FULL_OBS];
                self.write_full_observation(&mut full);
                obs.copy_from_slice(&full[..LEGEND_V5_OBS]);
            }
            LEGEND_V4_OBS => self.write_v4_observation(obs),
            LEGEND_V2_OBS | LEGEND_V3_OBS => {
                let mut full = [0; LEGEND_V4_OBS];
                self.write_v4_observation(&mut full);
                obs.copy_from_slice(&full[..obs_width]);
            }
            _ => self.write_observation(obs),
        }
        mask.fill(0);
        for action in self.legal_actions() {
            if let Some(bit) = mask.get_mut(usize::from(action)) {
                *bit = 1;
            }
        }
    }

    pub fn step(&mut self, action: u16) -> Result<(), StepError> {
        match self.phase {
            LegendPhase::Battle => {
                let battle = self.battle.as_mut().expect("battle phase");
                if action >= LEGEND_CAST_SUMMON {
                    let party = self
                        .party
                        .as_mut()
                        .ok_or(StepError::IllegalAction(action))?;
                    party.cast_battle_summon(battle, action)?;
                } else if let Some(slot) = action.checked_sub(LEGEND_CAST_SCROLL) {
                    let slot = usize::from(slot);
                    let party = self
                        .party
                        .as_mut()
                        .ok_or(StepError::IllegalAction(action))?;
                    let spell = party
                        .scrolls()
                        .get(slot)
                        .copied()
                        .flatten()
                        .ok_or(StepError::IllegalAction(action))?;
                    if !battle.can_cast_scroll(spell) {
                        return Err(StepError::IllegalAction(action));
                    }
                    party.cast_battle_scroll(battle, slot);
                } else {
                    battle.step(action)?;
                }
                self.drain_battle_upgrade_scrolls();
                self.settle_battle_outcome();
            }
            LegendPhase::Camp => self.step_camp(action)?,
            LegendPhase::Draft => self.step_draft(action)?,
            LegendPhase::Victory | LegendPhase::Defeat => return Err(StepError::EpisodeOver),
        }
        Ok(())
    }

    fn step_draft(&mut self, action: u16) -> Result<(), StepError> {
        if !self.legal_actions().any(|legal| legal == action) {
            return Err(StepError::IllegalAction(action));
        }
        let draft = self.draft.as_mut().expect("draft phase");
        if action < LEGEND_PICK_LEADER {
            let index = usize::from(action - LEGEND_PICK_CHAMPION);
            draft[legend_champions()[index].role] = Some(index);
        } else {
            let roster = draft.map(|index| legend_champions()[index.unwrap()].id.as_str());
            let leader = usize::from(action - LEGEND_PICK_LEADER);
            self.party = Some(
                LegendParty::new(self.seed, roster, leader, true).expect("legal champion draft"),
            );
            self.draft = None;
            self.start_battle((Pcg32::new(self.seed), Pcg32::new(self.seed)));
        }
        Ok(())
    }

    /// Resolves scrolls/levels queued by camp-upgrade responses after a battle
    /// action. Scrolls gained by basic skills need this because those actions do
    /// not pass the party into the battle; random-scroll requests cover
    /// FORMATION/BATTLEFIELD_MEMORIAL-style "gain a random scroll" ids. The
    /// eight-iteration cap is a safety bound for gain cascades, not a game rule.
    fn drain_battle_upgrade_scrolls(&mut self) {
        for _ in 0..8 {
            let Some(battle) = self.battle.as_mut() else {
                return;
            };
            let casts = battle.take_scroll_cast_requests();
            let requests = battle.take_random_scroll_requests();
            let queued = battle.take_upgrade_scrolls();
            if casts.is_empty() && requests.is_empty() && queued.is_empty() {
                return;
            }
            let mut gained: Vec<&'static str> = Vec::new();
            let mut cast_gained: Vec<&'static str> = Vec::new();
            for slot in casts {
                let Some(party) = &mut self.party else {
                    break;
                };
                let Some(id) = party.take_scroll_slot(slot) else {
                    continue;
                };
                let power = crate::legend::camp::scroll_power_static(id).max(1) as u8;
                // REVISION: level 1 -> 3, level 3 -> 5, otherwise unchanged.
                let replacement_level = match power {
                    1 => 3,
                    3 => 5,
                    other => other,
                };
                battle.cast_scroll(id);
                if let Some(replacement) = party.draw_scroll_for_upgrade(replacement_level as usize)
                    && party.add_battle_scroll(replacement)
                {
                    cast_gained.push(replacement);
                }
            }
            if let Some(party) = &mut self.party {
                for level in requests {
                    if !party.scrolls().contains(&None) {
                        break;
                    }
                    if let Some(id) = party.draw_scroll_for_upgrade(level as usize)
                        && party.add_battle_scroll(id)
                    {
                        gained.push(id);
                    }
                }
                for id in queued {
                    if party.add_battle_scroll(id) {
                        gained.push(id);
                    }
                }
            }
            if gained.is_empty() && cast_gained.is_empty() {
                return;
            }
            for id in gained.into_iter().chain(cast_gained) {
                battle.on_scroll_gained(id);
            }
            if let Some(party) = &self.party {
                battle.sync_scroll_inventory(party);
            }
        }
    }

    fn step_camp(&mut self, action: u16) -> Result<(), StepError> {
        let illegal = StepError::IllegalAction(action);
        if let Some(party) = &mut self.party {
            match action {
                LEGEND_CONTINUE => party.leave(),
                LEGEND_OPEN_SCROLL => party.open_scrolls().map(|_| ()),
                LEGEND_OPEN_SUMMON => party.open_summons().map(|_| ()),
                LEGEND_OPEN_UPGRADE => party
                    .open_upgrades(
                        self.battle
                            .as_mut()
                            .expect("camp after battle")
                            .global_rng_mut(),
                    )
                    .map(|_| ()),
                LEGEND_SKIP_SCROLL => party.choose_scrolls(None, 0, 0),
                LEGEND_PICK_SUMMON..LEGEND_PICK_UPGRADE => {
                    party.choose_summon(usize::from(action - LEGEND_PICK_SUMMON))
                }
                LEGEND_PICK_UPGRADE..LEGEND_PICK_SCROLL => {
                    let Some(LegendReward::Upgrades(offers)) = party.reward() else {
                        return Err(illegal);
                    };
                    let id = offers
                        .get(usize::from(action - LEGEND_PICK_UPGRADE))
                        .ok_or(illegal)?
                        .id;
                    party.choose_upgrade(id)
                }
                LEGEND_PICK_SCROLL.. => {
                    if action >= LEGEND_CAST_SCROLL {
                        return Err(illegal);
                    }
                    let (side, replace, drop) = decode_scroll_action(action);
                    party.choose_scrolls(Some(side), replace, drop)
                }
                _ => return Err(illegal),
            }
            .map_err(|_| illegal)?;
        } else if action != LEGEND_CONTINUE {
            return Err(illegal);
        }
        if action == LEGEND_CONTINUE {
            let rng = self.battle().rng_states();
            self.encounter_index += 1;
            self.start_battle(rng);
        }
        Ok(())
    }

    fn start_battle(&mut self, (rng, global_rng): (Pcg32, Pcg32)) {
        let (region, encounter) = self.location();
        let setup = self
            .setup
            .encounter(region, encounter)
            .expect("Legend encounter");
        let battle = if let Some(party) = &mut self.party {
            LegendBattle::from_party(setup, rng, global_rng, party)
        } else {
            LegendBattle::from_setup(setup, rng, global_rng)
        };
        self.battle = Some(battle.expect("supported Legend encounter"));
        self.phase = LegendPhase::Battle;
        // REVISION can queue a cast during the TurnStart that `from_party` runs;
        // resolve it before the first action of this battle.
        self.drain_battle_upgrade_scrolls();
        self.settle_battle_outcome();
    }

    fn settle_battle_outcome(&mut self) {
        let outcome = self.battle().outcome();
        match outcome {
            Outcome::Ongoing => {}
            Outcome::Defeat => self.phase = LegendPhase::Defeat,
            Outcome::Victory => {
                let result = self.battle().victory_xp().expect("victory settlement");
                self.progress
                    .stage(result)
                    .expect("previous victory claimed");
                self.progress.claim();
                if self.encounter_index + 1 == ENCOUNTER_COUNT {
                    self.phase = LegendPhase::Victory;
                } else {
                    let region_cleared = self.location().1 == 2;
                    if let Some(party) = &mut self.party {
                        party
                            .enter_camp(self.progress.level() as u8, region_cleared)
                            .expect("camp starts after claiming victory XP");
                    }
                    self.phase = LegendPhase::Camp;
                }
            }
        }
    }
}

struct LegendActionIter {
    battle: u128,
    camp: u128,
    scroll_bits: u8,
    summon_tiles: [u32; SUMMON_SLOTS],
    summon_active: u16,
}

impl Iterator for LegendActionIter {
    type Item = u16;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.battle != 0 {
            let bit = self.battle.trailing_zeros() as u16;
            self.battle &= self.battle - 1;
            return Some(bit);
        }
        if self.camp != 0 {
            let bit = self.camp.trailing_zeros() as u16;
            self.camp &= self.camp - 1;
            return Some(LEGEND_CONTINUE + bit);
        }
        if self.scroll_bits != 0 {
            let slot = self.scroll_bits.trailing_zeros() as u16;
            self.scroll_bits &= self.scroll_bits - 1;
            return Some(LEGEND_CAST_SCROLL + slot);
        }
        while self.summon_active != 0 {
            let slot = self.summon_active.trailing_zeros() as usize;
            let mask = self.summon_tiles[slot];
            if mask != 0 {
                let tile = mask.trailing_zeros() as usize;
                let next_mask = mask & (mask - 1);
                self.summon_tiles[slot] = next_mask;
                if next_mask == 0 {
                    self.summon_active &= self.summon_active - 1;
                }
                return Some(LEGEND_CAST_SUMMON + (slot * TILE_COUNT + tile) as u16);
            }
            self.summon_active &= self.summon_active - 1;
        }
        None
    }
}

/// Compact iterator for non-battle actions. The highest ID is within 128
/// offsets of Continue, and invalid scroll combinations never enter the mask.
#[derive(Default)]
struct CampActions(u128);

impl CampActions {
    fn one(action: u16) -> Self {
        let mut actions = Self::default();
        actions.add(action);
        actions
    }

    fn add(&mut self, action: u16) {
        self.0 |= 1 << (action - LEGEND_CONTINUE);
    }

    fn from_party(party: &LegendParty) -> Self {
        let mut actions = Self::default();
        match party.reward() {
            None => {
                for (available, action) in party.available_rewards().into_iter().zip([
                    LEGEND_OPEN_SCROLL,
                    LEGEND_OPEN_SUMMON,
                    LEGEND_OPEN_UPGRADE,
                ]) {
                    if available {
                        actions.add(action);
                    }
                }
                if party.can_leave() {
                    actions.add(LEGEND_CONTINUE);
                }
            }
            Some(LegendReward::Scrolls(_)) => {
                actions.add(LEGEND_SKIP_SCROLL);
                for action in LEGEND_PICK_SCROLL..LEGEND_CAST_SCROLL {
                    let (side, replace, drop) = decode_scroll_action(action);
                    if party.scroll_choice_valid(side, replace, drop) {
                        actions.add(action);
                    }
                }
            }
            Some(LegendReward::Summons { offers, .. }) => {
                for index in 0..offers.len() {
                    actions.add(LEGEND_PICK_SUMMON + index as u16);
                }
            }
            Some(LegendReward::Upgrades(offers)) => {
                for index in 0..offers.len() {
                    actions.add(LEGEND_PICK_UPGRADE + index as u16);
                }
            }
        }
        actions
    }
}

impl Iterator for CampActions {
    type Item = u16;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0 == 0 {
            return None;
        }
        let action = self.0.trailing_zeros() as u16;
        self.0 &= self.0 - 1;
        Some(LEGEND_CONTINUE + action)
    }
}

/// Stable slot order, a persistent worker pool and no automatic resets.
pub struct LegendBatch {
    envs: Vec<LegendCampaign>,
    pool: Option<rayon::ThreadPool>,
}

impl LegendBatch {
    pub fn new(seeds: &[u64], workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::with_campaign(seeds, workers, LegendCampaign::new)
    }

    pub fn full_unlock(seeds: &[u64], workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::with_campaign(seeds, workers, LegendCampaign::full_unlock)
    }

    fn with_campaign(
        seeds: &[u64],
        workers: usize,
        create: fn(u64) -> LegendCampaign,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        let pool = if workers > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()?,
            )
        } else {
            None
        };
        Ok(Self {
            envs: seeds.iter().copied().map(create).collect(),
            pool,
        })
    }

    pub fn environments(&self) -> &[LegendCampaign] {
        &self.envs
    }

    pub fn reset_selected(&mut self, seeds: &[Option<u64>]) -> Result<(), LengthError> {
        self.check_len(seeds.len())?;
        if let Some(pool) = &self.pool {
            let chunk = self.envs.len().div_ceil(pool.current_num_threads()).max(8);
            pool.install(|| {
                self.envs
                    .par_chunks_mut(chunk)
                    .zip(seeds.par_chunks(chunk))
                    .for_each(|(envs, seeds)| {
                        for (env, seed) in envs.iter_mut().zip(seeds) {
                            if let Some(seed) = seed {
                                env.reset(*seed);
                            }
                        }
                    });
            });
        } else {
            for (env, seed) in self.envs.iter_mut().zip(seeds) {
                if let Some(seed) = seed {
                    env.reset(*seed);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn observe_into(
        &self,
        obs: &mut [i16],
        mask: &mut [u8],
        obs_width: usize,
        action_count: usize,
    ) {
        if let Some(pool) = &self.pool {
            let chunk = self.envs.len().div_ceil(pool.current_num_threads()).max(8);
            pool.install(|| {
                self.envs
                    .par_chunks(chunk)
                    .zip(obs.par_chunks_exact_mut(chunk * obs_width))
                    .zip(mask.par_chunks_exact_mut(chunk * action_count))
                    .for_each(|((envs, obs_c), mask_c)| {
                        for ((env, row), legal) in envs
                            .iter()
                            .zip(obs_c.chunks_exact_mut(obs_width))
                            .zip(mask_c.chunks_exact_mut(action_count))
                        {
                            env.write_obs_and_mask(row, legal, obs_width);
                        }
                    });
            });
            let rem = self.envs.len() % chunk;
            if rem != 0 {
                let start = self.envs.len() - rem;
                for ((env, row), legal) in self.envs[start..]
                    .iter()
                    .zip(obs[start * obs_width..].chunks_exact_mut(obs_width))
                    .zip(mask[start * action_count..].chunks_exact_mut(action_count))
                {
                    env.write_obs_and_mask(row, legal, obs_width);
                }
            }
        } else {
            for ((env, row), legal) in self
                .envs
                .iter()
                .zip(obs.chunks_exact_mut(obs_width))
                .zip(mask.chunks_exact_mut(action_count))
            {
                env.write_obs_and_mask(row, legal, obs_width);
            }
        }
    }

    pub(crate) fn step_and_observe(
        &mut self,
        actions: &[Option<u16>],
        out: &mut [Option<Result<(), StepError>>],
        obs: &mut [i16],
        mask: &mut [u8],
        obs_width: usize,
        action_count: usize,
    ) -> Result<(), LengthError> {
        self.check_len(actions.len())?;
        self.check_len(out.len())?;
        let run_slot = |env: &mut LegendCampaign,
                        action: &Option<u16>,
                        res: &mut Option<Result<(), StepError>>,
                        row: &mut [i16],
                        legal: &mut [u8]| {
            *res = action.map(|a| env.step(a));
            env.write_obs_and_mask(row, legal, obs_width);
        };
        if let Some(pool) = &self.pool {
            let chunk = self.envs.len().div_ceil(pool.current_num_threads()).max(8);
            let full = (self.envs.len() / chunk) * chunk;
            pool.install(|| {
                self.envs[..full]
                    .par_chunks_mut(chunk)
                    .zip(actions[..full].par_chunks(chunk))
                    .zip(out[..full].par_chunks_mut(chunk))
                    .zip(obs[..full * obs_width].par_chunks_exact_mut(chunk * obs_width))
                    .zip(mask[..full * action_count].par_chunks_exact_mut(chunk * action_count))
                    .for_each(|((((envs, acts), outs), obs_c), mask_c)| {
                        for ((((env, act), res), row), legal) in envs
                            .iter_mut()
                            .zip(acts)
                            .zip(outs)
                            .zip(obs_c.chunks_exact_mut(obs_width))
                            .zip(mask_c.chunks_exact_mut(action_count))
                        {
                            run_slot(env, act, res, row, legal);
                        }
                    });
            });
            if full < self.envs.len() {
                for ((((env, act), res), row), legal) in self.envs[full..]
                    .iter_mut()
                    .zip(&actions[full..])
                    .zip(&mut out[full..])
                    .zip(obs[full * obs_width..].chunks_exact_mut(obs_width))
                    .zip(mask[full * action_count..].chunks_exact_mut(action_count))
                {
                    run_slot(env, act, res, row, legal);
                }
            }
        } else {
            for ((((env, act), res), row), legal) in self
                .envs
                .iter_mut()
                .zip(actions)
                .zip(out)
                .zip(obs.chunks_exact_mut(obs_width))
                .zip(mask.chunks_exact_mut(action_count))
            {
                run_slot(env, act, res, row, legal);
            }
        }
        Ok(())
    }

    pub fn step(
        &mut self,
        actions: &[Option<u16>],
        out: &mut [Option<Result<(), StepError>>],
    ) -> Result<(), LengthError> {
        self.check_len(actions.len())?;
        self.check_len(out.len())?;
        let step = |((env, action), result): ((&mut LegendCampaign, &Option<u16>), &mut _)| {
            *result = action.map(|action| env.step(action));
        };
        if let Some(pool) = &self.pool {
            let chunk = self.envs.len().div_ceil(pool.current_num_threads()).max(8);
            pool.install(|| {
                self.envs
                    .par_chunks_mut(chunk)
                    .zip(actions.par_chunks(chunk))
                    .zip(out.par_chunks_mut(chunk))
                    .for_each(|((envs, acts), outs)| {
                        envs.iter_mut().zip(acts).zip(outs).for_each(step);
                    });
            });
        } else {
            self.envs.iter_mut().zip(actions).zip(out).for_each(step);
        }
        Ok(())
    }

    fn check_len(&self, actual: usize) -> Result<(), LengthError> {
        let expected = self.envs.len();
        if actual == expected {
            Ok(())
        } else {
            Err(LengthError {
                expected,
                received: actual,
            })
        }
    }
}
