//! Persistent inventory and reward decisions for a fully unlocked Legend profile.
use crate::rng::Pcg32;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::OnceLock,
};

const PARTY_SIZE: usize = 3;
pub(super) const SCROLL_SLOTS: usize = 4;
const SCROLL_MEMORY: [usize; 5] = [3, 1, 3, 1, 2];
const UPGRADE_MEMORY: usize = 9;

type Id = &'static str;

#[derive(Deserialize)]
struct Catalog {
    champions: Vec<LegendChampion>,
    spells: Vec<Scroll>,
    common: Vec<(String, u8)>,
    summons: Vec<Summon>,
    passives: BTreeMap<String, Passive>,
}

#[derive(Debug, Deserialize)]
pub struct LegendChampion {
    pub id: String,
    /// 0 = knight, 1 = mage, 2 = rogue.
    pub role: usize,
    pub health: u16,
    pub skill: String,
    starter: String,
    pool: Vec<String>,
    signature: String,
    leader: String,
    upgrades: Vec<String>,
}

#[derive(Deserialize)]
struct Scroll {
    id: String,
    power: usize,
    once: bool,
}

#[derive(Deserialize)]
struct Summon {
    id: String,
    unit: String,
    role: usize,
    draftable: bool,
}

#[derive(Deserialize)]
struct Passive {
    min: u8,
    max: u8,
    pair: Option<String>,
    requires: Vec<String>,
    remove: Vec<String>,
    add: Vec<String>,
    grant: bool,
    replace: Option<String>,
    replacement: Option<String>,
}

fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        serde_json::from_str(include_str!("../../data/legend-camp-catalog.json")).unwrap()
    })
}

fn scroll(id: &str) -> &'static Scroll {
    catalog()
        .spells
        .iter()
        .find(|s| s.id == id)
        .expect("catalog scroll")
}

pub(super) fn scroll_power_static(id: &str) -> u16 {
    catalog()
        .spells
        .iter()
        .find(|entry| entry.id == id)
        .map_or(0, |entry| entry.power as u16)
}

pub(super) fn scroll_power(id: Id) -> u16 {
    scroll(id).power as u16
}

pub(super) fn scroll_code(id: Id) -> i16 {
    1 + catalog()
        .spells
        .iter()
        .position(|entry| entry.id == id)
        .expect("catalog scroll") as i16
}

pub fn legend_champions() -> &'static [LegendChampion] {
    &catalog().champions
}

pub(super) fn summon_code(id: &str) -> i16 {
    1 + catalog()
        .summons
        .iter()
        .position(|entry| entry.id == id)
        .expect("catalog summon") as i16
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegendUpgrade {
    pub owner: Id,
    pub id: Id,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LegendReward {
    Scrolls([Vec<Id>; 2]),
    Summons { owner: usize, offers: Vec<Id> },
    Upgrades(Vec<LegendUpgrade>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LegendCampError {
    InvalidTeam,
    InvalidLevel,
    InvalidChoice,
    RewardPending,
    RewardUnavailable,
}

/// Carries the reward RNG and run inventory across encounters. A reward draws
/// only when opened, so its order relative to the other rewards matters.
#[derive(Clone)]
pub struct LegendParty {
    jobs: [Id; PARTY_SIZE],
    leader: usize,
    rng: Pcg32,
    scrolls: [Option<Id>; SCROLL_SLOTS],
    scroll_slot_generations: [u32; SCROLL_SLOTS],
    hidden: Vec<Id>,
    scroll_rotation: [VecDeque<Id>; 5],
    upgrade_rotation: VecDeque<Id>,
    summons: [Vec<Id>; PARTY_SIZE],
    equipped: Vec<LegendUpgrade>,
    reward: Option<LegendReward>,
    level: u8,
    drafted_level: u8,
    camp_open: bool,
    scroll_available: bool,
    summon_available: bool,
}

impl LegendParty {
    /// Takes one job for each role in knight, mage, rogue order. The supplied
    /// profile milestone controls starting scrolls independently of unlocks.
    pub fn new(
        seed: u64,
        jobs: [&str; PARTY_SIZE],
        leader: usize,
        has_biome_win: bool,
    ) -> Result<Self, LegendCampError> {
        if leader >= PARTY_SIZE {
            return Err(LegendCampError::InvalidTeam);
        }
        let mut roster = Vec::with_capacity(PARTY_SIZE);
        for (role, id) in jobs.into_iter().enumerate() {
            roster.push(
                legend_champions()
                    .iter()
                    .find(|job| job.role == role && job.id == id)
                    .ok_or(LegendCampError::InvalidTeam)?,
            );
        }
        let mut party = Self {
            jobs: std::array::from_fn(|i| roster[i].id.as_str()),
            leader,
            rng: Pcg32::new(seed),
            scrolls: [None; SCROLL_SLOTS],
            scroll_slot_generations: [0; SCROLL_SLOTS],
            hidden: Vec::new(),
            scroll_rotation: std::array::from_fn(|i| VecDeque::with_capacity(SCROLL_MEMORY[i])),
            upgrade_rotation: VecDeque::with_capacity(UPGRADE_MEMORY),
            summons: std::array::from_fn(|_| Vec::new()),
            equipped: Vec::new(),
            reward: None,
            level: 1,
            drafted_level: 1,
            camp_open: false,
            scroll_available: false,
            summon_available: false,
        };
        for (i, job) in roster.into_iter().enumerate() {
            if has_biome_win {
                let starter = scroll(&job.starter);
                party.add_scroll(starter);
                party.rotate_scroll(starter);
            }
            if i == leader {
                party.summons[i].push(&job.signature);
                party.equip(LegendUpgrade {
                    owner: &job.id,
                    id: &job.leader,
                });
            }
        }
        Ok(party)
    }

    /// Campaign level (1-based, as used by upgrade level gates).
    pub(super) fn level(&self) -> u8 {
        self.level
    }

    /// Adds a battle-gained scroll when a slot is free. Returns whether it fit.
    pub(super) fn add_battle_scroll(&mut self, id: Id) -> bool {
        if !self.scrolls.contains(&None) {
            return false;
        }
        let data = scroll(id);
        self.add_scroll(data);
        self.rotate_scroll(data);
        true
    }

    /// Original `Player.get_spell_at_level` for upgrade rewards: draws from the
    /// party pool with the reward RNG. The camp layer converts it to an
    /// inventory scroll and dispatches `SpellGain`.
    pub(super) fn draw_scroll_for_upgrade(&mut self, power: usize) -> Option<Id> {
        self.draw_scroll(power, &[]).map(|data| data.id.as_str())
    }

    pub fn jobs(&self) -> [Id; PARTY_SIZE] {
        self.jobs
    }
    pub fn leader(&self) -> usize {
        self.leader
    }
    pub fn scrolls(&self) -> &[Option<Id>; SCROLL_SLOTS] {
        &self.scrolls
    }
    pub(super) fn opening_summons(&self, rng: &mut Pcg32) -> Vec<(usize, usize, Id)> {
        let captain = self.jobs[self.leader];
        if !matches!(captain, "BASTION_JOB" | "ORACLE_JOB") {
            return Vec::new();
        }
        let summons = &catalog().summons;
        let equipped_units: Vec<_> = if captain == "ORACLE_JOB" {
            summons
                .iter()
                .filter(|s| {
                    self.summons
                        .iter()
                        .any(|slots| slots.contains(&s.id.as_str()))
                })
                .map(|s| s.unit.as_str())
                .collect()
        } else {
            Vec::new()
        };
        let mut gained = Vec::with_capacity(2);
        for owner in 0..PARTY_SIZE {
            let pool: Vec<_> = summons
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    s.draftable
                        && s.role == owner
                        && if captain == "BASTION_JOB" {
                            owner != self.leader && s.unit == "SUMMON_HONOR"
                        } else {
                            owner == self.leader && !equipped_units.contains(&s.unit.as_str())
                        }
                })
                .collect();
            if !pool.is_empty() {
                let (index, summon) = pool[pick(rng, pool.len())];
                gained.push((owner, index, summon.id.as_str()));
            }
        }
        gained
    }

    pub(super) fn discover_opening_scroll(&mut self, rng: &mut Pcg32) {
        if self.jobs[self.leader] == "ARCHITECT_JOB" {
            self.discover_outside_scroll(rng, true);
        }
    }

    pub(super) fn discover_outside_scroll(&mut self, rng: &mut Pcg32, rotate: bool) -> Option<Id> {
        if !self.scrolls.contains(&None) {
            return None;
        }
        let mut pool = legend_champions()
            .iter()
            .filter(|job| !self.jobs.contains(&job.id.as_str()))
            .flat_map(|job| &job.pool)
            .map(String::as_str)
            .filter(|id| scroll(id).power == 5 && !self.scrolls.contains(&Some(*id)))
            .collect::<Vec<_>>();
        self.apply_scroll_pool_upgrades(&mut pool);
        prefer(&mut pool, |id| {
            !self.scroll_rotation[scroll(id).power - 1].contains(id)
        });
        if !pool.is_empty() {
            let discovered = scroll(pool[pick(rng, pool.len())]);
            self.add_scroll(discovered);
            if rotate {
                self.rotate_scroll(discovered);
            }
            return Some(&discovered.id);
        }
        None
    }

    pub(super) fn copy_scroll(&mut self, id: Id) -> Option<usize> {
        let slot = self.scrolls.iter().position(Option::is_none)?;
        let data = scroll(id);
        self.add_scroll(data);
        self.rotate_scroll(data);
        Some(slot)
    }

    pub(super) fn sleight_of_hand(&mut self, battle: &mut super::LegendBattle) {
        let valid = self
            .scrolls
            .iter()
            .enumerate()
            .fold(0u32, |bits, (slot, id)| {
                bits | (u32::from(id.is_some_and(|id| battle.can_cast_scroll(id))) << slot)
            });
        if valid == 0 {
            return;
        }
        let selected = pick(battle.battle_rng_mut(), valid.count_ones() as usize);
        let slot = crate::BitIndexes(valid).nth(selected).unwrap();
        let spell = self.scrolls[slot].unwrap();
        self.cast_battle_scroll(battle, slot);
        self.copy_scroll(spell);
        battle.on_scroll_gained(spell);
    }

    pub(super) fn cast_battle_summon(
        &mut self,
        battle: &mut super::LegendBattle,
        action: u16,
    ) -> Result<(), crate::StepError> {
        let empty_slots = self.scrolls.iter().filter(|slot| slot.is_none()).count();
        battle.cast_summon_with_inventory(action, Some(self))?;
        let (count, power) = battle.take_skill_scrolls();
        let gains = empty_slots.min(usize::from(count));
        let mut acquired = [""; SCROLL_SLOTS];
        for index in 0..gains {
            let Some(drawn) = self.draw_scroll(power, &acquired[..index]) else {
                break;
            };
            self.add_scroll(drawn);
            self.rotate_scroll(drawn);
            acquired[index] = &drawn.id;
            battle.on_scroll_gained(&drawn.id);
        }
        self.drain_upgrade_scrolls(battle);
        Ok(())
    }

    /// Adds scrolls queued by camp-upgrade responses to the inventory and
    /// dispatches `SpellGain` for each, cascading until no responder queues.
    fn drain_upgrade_scrolls(&mut self, battle: &mut super::LegendBattle) {
        for _ in 0..8 {
            let queued = battle.take_upgrade_scrolls();
            if queued.is_empty() {
                return;
            }
            let mut added = Vec::new();
            for id in queued {
                if !self.scrolls.contains(&None) {
                    break;
                }
                let generated = scroll(id);
                self.add_scroll(generated);
                self.rotate_scroll(generated);
                added.push(id);
            }
            if added.is_empty() {
                return;
            }
            for id in added {
                battle.on_scroll_gained(id);
            }
        }
    }

    pub(super) fn cast_battle_scroll(&mut self, battle: &mut super::LegendBattle, slot: usize) {
        self.resolve_battle_scroll(battle, slot, false);
    }

    fn resolve_battle_scroll(
        &mut self,
        battle: &mut super::LegendBattle,
        slot: usize,
        chained: bool,
    ) {
        let spell = self.scrolls[slot].expect("present scroll slot");
        if chained && !battle.can_cast_scroll(spell) {
            return;
        }
        self.scrolls[slot] = None;
        let rewards = battle.cast_scroll(spell);
        let mut gained: Vec<Id> = Vec::new();
        match spell {
            "SPELL_EUREKA" => {
                let mut drawn_slots = [None; SCROLL_SLOTS];
                for (index, generation) in drawn_slots.iter_mut().enumerate() {
                    if self.scrolls[index].is_some() {
                        continue;
                    }
                    let Some(drawn) = self.draw_scroll(3, &[spell]) else {
                        break;
                    };
                    self.add_scroll(drawn);
                    self.rotate_scroll(drawn);
                    gained.push(&drawn.id);
                    *generation = Some(self.scroll_slot_generations[index]);
                }
                for (index, generation) in drawn_slots.into_iter().enumerate() {
                    if generation == Some(self.scroll_slot_generations[index])
                        && self.scrolls[index].is_some_and(|id| battle.can_cast_scroll(id))
                    {
                        self.resolve_battle_scroll(battle, index, true);
                    }
                }
            }
            "SPELL_INNER_FIRE" | "SPELL_HUNT" => {
                for index in 0..SCROLL_SLOTS {
                    if self.scrolls[index] == Some(spell) {
                        self.resolve_battle_scroll(battle, index, true);
                    }
                }
            }
            _ => {}
        }
        if let Some(id) = rewards.fixed_scroll {
            let generated = scroll(id);
            self.add_scroll(generated);
            self.rotate_scroll(generated);
            gained.push(id);
        }
        if let Some(power) = rewards.power
            && let Some(drawn) = self.draw_scroll(power, &[spell])
        {
            self.add_scroll(drawn);
            self.rotate_scroll(drawn);
            gained.push(&drawn.id);
        }
        for _ in 0..rewards.flow {
            if !self.scrolls.contains(&None) {
                break;
            }
            let Some(drawn) = self.draw_scroll(scroll(spell).power, &[]) else {
                break;
            };
            self.add_scroll(drawn);
            self.rotate_scroll(drawn);
            gained.push(&drawn.id);
        }
        for id in gained {
            battle.on_scroll_gained(id);
        }
        self.drain_upgrade_scrolls(battle);
    }

    /// Test/fixture helper: equips one camp upgrade on `owner` exactly as the
    /// camp would (including scroll-pool replacement metadata).
    #[cfg(test)]
    #[allow(dead_code)]
    pub(in crate::legend) fn equip_for_fixture(&mut self, owner: &'static str, id: &'static str) {
        self.equip(LegendUpgrade { owner, id });
    }

    /// Test/fixture helper: the probe scenarios do not draft the leader's
    /// signature summon, so a replay fixture must start with no summon skills.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(in crate::legend) fn clear_summons_for_fixture(&mut self) {
        for slots in &mut self.summons {
            slots.clear();
        }
    }

    /// Removes and returns the scroll in `slot` (REVISION cast request).
    pub(super) fn take_scroll_slot(&mut self, slot: usize) -> Option<Id> {
        let id = self.scrolls.get_mut(slot)?.take()?;
        self.scroll_slot_generations[slot] = self.scroll_slot_generations[slot].wrapping_add(1);
        Some(id)
    }

    #[cfg(test)]
    pub(super) fn set_scrolls_for_fixture(&mut self, slots: [Option<Id>; SCROLL_SLOTS]) {
        self.scrolls = slots;
    }
    #[cfg(test)]
    pub(super) fn add_summon_for_fixture(&mut self, owner: usize, id: Id) {
        self.summons[owner].push(id);
    }

    pub fn summons(&self) -> &[Vec<Id>; PARTY_SIZE] {
        &self.summons
    }
    pub fn equipped(&self) -> &[LegendUpgrade] {
        &self.equipped
    }
    pub fn reward(&self) -> Option<&LegendReward> {
        self.reward.as_ref()
    }

    /// Call after claiming encounter XP, except after the final victory.
    pub fn enter_camp(&mut self, level: u8, region_cleared: bool) -> Result<(), LegendCampError> {
        if self.camp_open {
            return Err(LegendCampError::RewardPending);
        }
        if !(self.level..=7).contains(&level) {
            return Err(LegendCampError::InvalidLevel);
        }
        self.level = level;
        for (id, hidden_at) in &catalog().common {
            if *hidden_at > 0 && level >= *hidden_at && !self.hidden.contains(&id.as_str()) {
                self.hidden.push(id);
            }
        }
        self.camp_open = true;
        self.scroll_available = true;
        self.summon_available = region_cleared;
        Ok(())
    }

    pub(super) fn write_observation(&self, obs: &mut [i16]) {
        let champion = |id: &str| catalog().champions.iter().position(|entry| entry.id == id);
        let spell = |id: &str| catalog().spells.iter().position(|entry| entry.id == id);
        let passive = |id: &str| catalog().passives.keys().position(|key| key == id);
        let code = |index: Option<usize>| index.map_or(0, |i| i as i16 + 1);
        for (slot, id) in obs[..3].iter_mut().zip(self.jobs) {
            *slot = code(champion(id));
        }
        obs[3] = self.leader as i16 + 1;
        for (slot, id) in obs[4..8].iter_mut().zip(self.scrolls) {
            *slot = code(id.and_then(spell));
        }
        for (slots, owned) in obs[8..20].chunks_exact_mut(4).zip(&self.summons) {
            for (slot, id) in slots.iter_mut().zip(owned) {
                *slot = summon_code(id);
            }
        }
        let write_upgrade = |row: &mut [i16], upgrade: &LegendUpgrade| {
            row[0] = code(champion(upgrade.owner));
            row[1] = code(passive(upgrade.id));
        };
        for (row, upgrade) in obs[20..34].chunks_exact_mut(2).zip(&self.equipped) {
            write_upgrade(row, upgrade);
        }
        let offer = &mut obs[34..42];
        match &self.reward {
            None => {}
            Some(LegendReward::Scrolls(sides)) => {
                offer[0] = 1;
                for (row, group) in offer[2..6].chunks_exact_mut(2).zip(sides) {
                    for (slot, id) in row.iter_mut().zip(group) {
                        *slot = code(spell(id));
                    }
                }
            }
            Some(LegendReward::Summons { owner, offers }) => {
                offer[0] = 2;
                offer[1] = *owner as i16 + 1;
                for (slot, id) in offer[2..].iter_mut().zip(offers) {
                    *slot = summon_code(id);
                }
            }
            Some(LegendReward::Upgrades(offers)) => {
                offer[0] = 3;
                for (row, upgrade) in offer[2..].chunks_exact_mut(2).zip(offers) {
                    write_upgrade(row, upgrade);
                }
            }
        }
    }

    pub(super) fn available_rewards(&self) -> [bool; 3] {
        let ready = self.camp_open && self.reward.is_none();
        [
            ready && self.scroll_available,
            ready && self.summon_available,
            ready && self.drafted_level < self.level,
        ]
    }

    pub(super) fn scroll_choice_valid(&self, side: usize, replace: u8, drop: u8) -> bool {
        let Some(LegendReward::Scrolls(offers)) = &self.reward else {
            return false;
        };
        let Some(group) = offers.get(side).filter(|group| !group.is_empty()) else {
            return false;
        };
        let occupied = self
            .scrolls
            .iter()
            .enumerate()
            .fold(0u8, |mask, (i, s)| mask | (u8::from(s.is_some()) << i));
        let excess = (group.len() + occupied.count_ones() as usize).saturating_sub(SCROLL_SLOTS);
        replace & !occupied == 0
            && drop >> group.len() == 0
            && drop.count_ones() <= 1
            && (replace.count_ones() + drop.count_ones()) as usize == excess
    }

    pub fn can_leave(&self) -> bool {
        self.camp_open
            && self.reward.is_none()
            && !self.scroll_available
            && !self.summon_available
            && self.drafted_level == self.level
    }

    pub fn leave(&mut self) -> Result<(), LegendCampError> {
        if !self.can_leave() {
            return Err(LegendCampError::RewardPending);
        }
        self.camp_open = false;
        Ok(())
    }

    pub fn open_scrolls(&mut self) -> Result<&LegendReward, LegendCampError> {
        self.check_open(self.scroll_available)?;
        let levels: [&[usize]; 2] = match self.level {
            1..=2 => [&[1], &[1]],
            3..=4 => [&[1, 1], &[3]],
            5..=6 => [&[3, 1], &[5]],
            _ => [&[3, 3], &[5, 1]],
        };
        let mut selected = Vec::with_capacity(4);
        let offers = levels.map(|powers| {
            powers
                .iter()
                .filter_map(|&power| {
                    let choice = self.draw_scroll(power, &selected)?;
                    selected.push(choice.id.as_str());
                    self.rotate_scroll(choice);
                    Some(choice.id.as_str())
                })
                .collect()
        });
        Ok(self.set_reward(LegendReward::Scrolls(offers)))
    }

    /// Slots and reward entries to discard are encoded as bit masks. The
    /// original replacement prompt burns exactly the excess over capacity.
    pub fn choose_scrolls(
        &mut self,
        side: Option<usize>,
        replace: u8,
        drop: u8,
    ) -> Result<(), LegendCampError> {
        let Some(LegendReward::Scrolls(offers)) = &self.reward else {
            return Err(LegendCampError::RewardUnavailable);
        };
        if let Some(side) = side {
            if !self.scroll_choice_valid(side, replace, drop) {
                return Err(LegendCampError::InvalidChoice);
            }
            let group = &offers[side];
            let retained: Vec<_> = group
                .iter()
                .enumerate()
                .filter_map(|(i, id)| (drop & (1 << i) == 0).then_some(*id))
                .collect();
            for (i, slot) in self.scrolls.iter_mut().enumerate() {
                if replace & (1 << i) != 0 {
                    *slot = None;
                }
            }
            for id in retained {
                self.add_scroll(scroll(id));
            }
        } else if replace | drop != 0 {
            return Err(LegendCampError::InvalidChoice);
        }
        self.reward = None;
        self.scroll_available = false;
        Ok(())
    }

    pub fn open_summons(&mut self) -> Result<&LegendReward, LegendCampError> {
        self.check_open(self.summon_available)?;
        let min = self.summons.iter().map(Vec::len).min().unwrap();
        let candidates: Vec<_> = (0..PARTY_SIZE)
            .filter(|&i| self.summons[i].len() == min)
            .collect();
        let owner = if candidates.len() == PARTY_SIZE {
            self.leader
        } else {
            candidates[pick(&mut self.rng, candidates.len())]
        };
        let seen: Vec<_> = catalog()
            .summons
            .iter()
            .filter(|s| {
                self.summons
                    .iter()
                    .any(|list| list.contains(&s.id.as_str()))
            })
            .map(|s| &s.unit)
            .collect();
        let mut pool: Vec<_> = catalog()
            .summons
            .iter()
            .filter(|s| s.role == owner && s.draftable)
            .collect();
        let distinct_unused = pool
            .iter()
            .map(|s| &s.unit)
            .filter(|id| !seen.contains(id))
            .collect::<std::collections::BTreeSet<_>>();
        if distinct_unused.len() >= PARTY_SIZE {
            pool.retain(|s| !seen.contains(&&s.unit));
        }
        let mut offers = Vec::with_capacity(PARTY_SIZE);
        for _ in 0..PARTY_SIZE {
            let index = pick(&mut self.rng, pool.len());
            let chosen = pool[index];
            offers.push(chosen.id.as_str());
            if pool.iter().any(|s| s.unit != chosen.unit) {
                pool.retain(|s| s.unit != chosen.unit);
            } else {
                pool.remove(index);
            }
        }
        Ok(self.set_reward(LegendReward::Summons { owner, offers }))
    }

    pub fn choose_summon(&mut self, index: usize) -> Result<(), LegendCampError> {
        let Some(LegendReward::Summons { owner, offers }) = &self.reward else {
            return Err(LegendCampError::RewardUnavailable);
        };
        self.summons[*owner].push(*offers.get(index).ok_or(LegendCampError::InvalidChoice)?);
        self.reward = None;
        self.summon_available = false;
        Ok(())
    }

    /// The caller supplies the separate global random stream used by the
    /// original for shuffling upgrade presentation.
    pub(crate) fn open_upgrades(
        &mut self,
        global_rng: &mut Pcg32,
    ) -> Result<&LegendReward, LegendCampError> {
        self.check_open(self.drafted_level < self.level)?;
        let level = self.drafted_level + 1;
        let mut pools = self.jobs.map(|id| {
            let job = legend_champions().iter().find(|j| j.id == id).unwrap();
            job.upgrades
                .iter()
                .map(String::as_str)
                .filter(|&u| self.eligible(u))
                .collect::<Vec<_>>()
        });
        let mut offers: Vec<LegendUpgrade> = Vec::with_capacity(PARTY_SIZE);
        let mut high_count = 0;
        let high_quota = match level {
            5 => 1,
            6..=7 => 2,
            _ => 0,
        };
        for _ in 0..PARTY_SIZE {
            let mut owners: Vec<_> = (0..PARTY_SIZE).filter(|&i| !pools[i].is_empty()).collect();
            let new_owner = |&i: &usize| offers.iter().all(|o| o.owner != self.jobs[i]);
            if owners.iter().any(new_owner) {
                owners.retain(new_owner);
            }
            if owners.is_empty() {
                break;
            }
            let owner = owners[pick(&mut self.rng, owners.len())];
            let mut choices = pools[owner].clone();
            prefer(&mut choices, |&id| {
                let p = &catalog().passives[id];
                (p.min == 0 || level >= p.min) && (p.max == 0 || level <= p.max)
            });
            prefer(&mut choices, |id| !self.upgrade_rotation.contains(id));
            if level >= 5 {
                prefer(&mut choices, |&id| {
                    (catalog().passives[id].min >= 5) == (high_count < high_quota)
                });
            }
            let id = choices[pick(&mut self.rng, choices.len())];
            pools[owner].retain(|&other| other != id);
            high_count += usize::from(catalog().passives[id].min >= 5);
            offers.push(LegendUpgrade {
                owner: self.jobs[owner],
                id,
            });
        }
        for i in (1..offers.len()).rev() {
            // Godot Array::shuffle uses raw global randi modulo the range.
            offers.swap(i, global_rng.next() as usize % (i + 1));
        }
        for offer in &offers {
            rotate(&mut self.upgrade_rotation, UPGRADE_MEMORY, offer.id);
        }
        Ok(self.set_reward(LegendReward::Upgrades(offers)))
    }

    pub fn choose_upgrade(&mut self, id: &str) -> Result<(), LegendCampError> {
        let Some(LegendReward::Upgrades(offers)) = &self.reward else {
            return Err(LegendCampError::RewardUnavailable);
        };
        let choice = *offers
            .iter()
            .find(|o| o.id == id)
            .ok_or(LegendCampError::InvalidChoice)?;
        self.equip(choice);
        let p = &catalog().passives[id];
        if p.grant
            && self.scrolls.contains(&None)
            && let Some(first) = p.add.first()
        {
            self.add_scroll(scroll(first));
        }
        self.reward = None;
        self.drafted_level += 1;
        Ok(())
    }

    fn check_open(&self, available: bool) -> Result<(), LegendCampError> {
        if self.reward.is_some() {
            Err(LegendCampError::RewardPending)
        } else if !self.camp_open || !available {
            Err(LegendCampError::RewardUnavailable)
        } else {
            Ok(())
        }
    }

    fn set_reward(&mut self, reward: LegendReward) -> &LegendReward {
        self.reward.insert(reward)
    }

    fn add_scroll(&mut self, data: &'static Scroll) {
        let index = self
            .scrolls
            .iter()
            .position(Option::is_none)
            .expect("scroll slot");
        self.scrolls[index] = Some(&data.id);
        self.scroll_slot_generations[index] = self.scroll_slot_generations[index].wrapping_add(1);
        if data.once {
            self.hidden.push(&data.id);
        }
    }

    fn rotate_scroll(&mut self, data: &'static Scroll) {
        let i = data.power - 1;
        rotate(&mut self.scroll_rotation[i], SCROLL_MEMORY[i], &data.id);
    }

    fn draw_scroll(&mut self, power: usize, excluded: &[Id]) -> Option<&'static Scroll> {
        let mut pool = Vec::new();
        for id in self.jobs {
            let job = legend_champions().iter().find(|j| j.id == id).unwrap();
            for s in &job.pool {
                if !pool.contains(&s.as_str()) {
                    pool.push(s.as_str());
                }
            }
        }
        for (s, _) in &catalog().common {
            if !pool.contains(&s.as_str()) {
                pool.push(s.as_str());
            }
        }
        let preferred = self.apply_scroll_pool_upgrades(&mut pool);
        pool.retain(|id| {
            scroll(id).power == power && !excluded.contains(id) && !self.hidden.contains(id)
        });
        prefer(&mut pool, |&id| !self.scrolls.contains(&Some(id)));
        prefer(&mut pool, |id| {
            !self.scroll_rotation[power - 1].contains(id)
        });
        let weights: Vec<_> = pool
            .iter()
            .map(|id| if preferred.contains(id) { 2.0 } else { 1.0 })
            .collect();
        self.rng
            .weighted_index(&weights)
            .map(|index| scroll(pool[index]))
    }

    fn apply_scroll_pool_upgrades(&self, pool: &mut Vec<Id>) -> Vec<Id> {
        let mut preferred = Vec::new();
        for upgrade in &self.equipped {
            let p = &catalog().passives[upgrade.id];
            pool.retain(|id| !p.remove.iter().any(|removed| id == removed));
            for id in &p.add {
                if !pool.contains(&id.as_str()) {
                    pool.push(id);
                }
            }
            if let Some(first) = p.add.first() {
                preferred.push(first.as_str());
            }
        }
        preferred
    }

    fn eligible(&self, id: &str) -> bool {
        let data = &catalog().passives[id];
        let has = |id: &str| self.equipped.iter().any(|p| p.id == id);
        !has(id)
            && data.requires.iter().all(|id| has(id))
            && data
                .pair
                .as_ref()
                .is_none_or(|pair| self.jobs.contains(&pair.as_str()))
            && self.equipped.iter().all(|p| {
                catalog().passives[p.id]
                    .remove
                    .iter()
                    .all(|id| !data.remove.contains(id))
            })
    }

    fn equip(&mut self, upgrade: LegendUpgrade) {
        let data = &catalog().passives[upgrade.id];
        self.equipped.push(upgrade);
        if !data.add.is_empty() {
            for id in self.scrolls.iter_mut().flatten() {
                if let Some(index) = data.remove.iter().position(|removed| removed == id) {
                    *id = &data.add[index % data.add.len()];
                }
            }
        }
        if let (Some(old), Some(new)) = (&data.replace, &data.replacement) {
            for existing in &mut self.equipped {
                if existing.id == old {
                    existing.id = new;
                }
            }
        }
    }
}

fn rotate(queue: &mut VecDeque<Id>, capacity: usize, value: Id) {
    if queue.len() == capacity {
        queue.pop_front();
    }
    queue.push_back(value);
}

fn prefer<T>(pool: &mut Vec<T>, keep: impl Fn(&T) -> bool) {
    if pool.iter().any(&keep) {
        pool.retain(keep);
    }
}

fn pick(rng: &mut Pcg32, len: usize) -> usize {
    if len == 1 {
        0
    } else {
        rng.bounded(len as u32) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn inventory(party: &LegendParty) -> Value {
        json!([
            party.scrolls,
            party
                .equipped
                .iter()
                .map(|u| [u.owner, u.id])
                .collect::<Vec<_>>(),
            party.summons,
        ])
    }

    #[test]
    fn godot_full_unlock_camp_replay() {
        let fixture = include_str!("../../tests/legend-camp-oracle.jsonl");
        let mut party: Option<LegendParty> = None;
        let mut global = Pcg32::new(0);
        let mut seed = 0;
        let mut level = 0;
        let mut rows = 0;
        for line in fixture.lines() {
            let row: Vec<Value> = serde_json::from_str(line).unwrap();
            let kind = row[0].as_str().unwrap();
            if kind == "start" {
                if let Some(party) = &mut party {
                    party.leave().unwrap();
                }
                seed = row[1].as_u64().unwrap();
                global = Pcg32::new(seed);
                level = 0;
                party = Some(
                    LegendParty::new(
                        seed,
                        std::array::from_fn(|i| row[2][i].as_str().unwrap()),
                        row[3].as_u64().unwrap() as usize,
                        row[4].as_u64().unwrap() > 0,
                    )
                    .unwrap(),
                );
            }
            let party = party.as_mut().unwrap();
            if matches!(kind, "scroll" | "upgrade") {
                let next = row[1].as_u64().unwrap() as u8;
                if next != level {
                    if level != 0 {
                        party.leave().unwrap();
                    }
                    level = next;
                    party.enter_camp(level, [2, 4, 6].contains(&level)).unwrap();
                }
            }
            let context = format!("seed {seed}, level {level}, {kind}");
            match kind {
                "start" => {}
                "scroll" => {
                    let offered = party.open_scrolls().unwrap();
                    let LegendReward::Scrolls(groups) = offered else {
                        unreachable!()
                    };
                    assert_eq!(json!(groups), row[2], "{context}");
                    party
                        .choose_scrolls(
                            usize::try_from(row[3].as_i64().unwrap()).ok(),
                            row[4].as_u64().unwrap() as u8,
                            row[5].as_u64().unwrap() as u8,
                        )
                        .unwrap();
                }
                "upgrade" => {
                    let offered = party.open_upgrades(&mut global).unwrap();
                    let LegendReward::Upgrades(offered) = offered else {
                        unreachable!()
                    };
                    assert_eq!(
                        json!(offered.iter().map(|u| [u.owner, u.id]).collect::<Vec<_>>()),
                        row[2],
                        "{context}"
                    );
                    party.choose_upgrade(row[3].as_str().unwrap()).unwrap();
                }
                "summon" => {
                    let LegendReward::Summons { owner, offers } = party.open_summons().unwrap()
                    else {
                        unreachable!()
                    };
                    assert_eq!(json!(*owner), row[1], "{context}");
                    assert_eq!(json!(offers), row[2], "{context}");
                    party
                        .choose_summon(row[3].as_u64().unwrap() as usize)
                        .unwrap();
                }
                _ => unreachable!(),
            }
            let mut expected = row.last().unwrap().clone();
            // A pre-victory save created with zero biome wins can still have
            // the un-sized original spell array. The training slots are fixed.
            expected[0]
                .as_array_mut()
                .unwrap()
                .resize(SCROLL_SLOTS, Value::Null);
            assert_eq!(inventory(party), expected, "{context}");
            rows += 1;
        }
        party.unwrap().leave().unwrap();
        assert_eq!(rows, 2125);
    }

    #[test]
    fn failed_reward_actions_preserve_state_and_draw_order() {
        let seed = 74;
        let jobs = ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"];
        let mut party = LegendParty::new(seed, jobs, 0, true).unwrap();
        assert_eq!(
            party.open_scrolls(),
            Err(LegendCampError::RewardUnavailable)
        );
        party.enter_camp(3, true).unwrap();
        assert_eq!(party.leave(), Err(LegendCampError::RewardPending));
        let mut control = party.clone();
        assert_eq!(party.open_scrolls(), control.open_scrolls());
        let state = inventory(&party);
        let reward = party.reward().cloned();
        assert_eq!(party.open_summons(), Err(LegendCampError::RewardPending));
        assert_eq!(
            party.choose_scrolls(Some(99), 0, 0),
            Err(LegendCampError::InvalidChoice)
        );
        assert_eq!(
            party.choose_scrolls(Some(0), 8, 0),
            Err(LegendCampError::InvalidChoice)
        );
        assert_eq!(inventory(&party), state);
        assert_eq!(party.reward(), reward.as_ref());
        party.choose_scrolls(None, 0, 0).unwrap();
        control.choose_scrolls(None, 0, 0).unwrap();
        assert_eq!(party.open_summons(), control.open_summons());
    }
}
