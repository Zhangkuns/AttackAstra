//! Persistent inventory and reward decisions for a fully unlocked Legend profile.
use crate::rng::Pcg32;
use serde::Deserialize;
use std::{collections::BTreeMap, sync::OnceLock};

const PARTY_SIZE: usize = 3;
pub(super) const SCROLL_SLOTS: usize = 4;
const SCROLL_MEMORY: [usize; 5] = [3, 1, 3, 1, 2];
const UPGRADE_MEMORY: usize = 9;
const MAX_EQUIPPED: usize = 24;

type Id = &'static str;

#[derive(Deserialize)]
struct RawCatalog {
    champions: Vec<LegendChampion>,
    spells: Vec<RawScroll>,
    common: Vec<(String, u8)>,
    summons: Vec<RawSummon>,
    passives: BTreeMap<String, RawPassive>,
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
struct RawScroll {
    id: String,
    power: usize,
    once: bool,
}

#[derive(Deserialize)]
struct RawSummon {
    id: String,
    unit: String,
    role: usize,
    draftable: bool,
}

#[derive(Deserialize)]
struct RawPassive {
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

struct ScrollMeta {
    id: Id,
    power: u8,
    once: bool,
    code: i16,
    cast_rule: u8,
}

fn scroll_cast_rule_for(id: &str) -> u8 {
    match id {
        "SPELL_SACRIFICE_1" | "SPELL_SMOKESCREEN" | "SPELL_COMMUNION" | "SPELL_SOUL_CLEAVE"
        | "SPELL_SMITE" | "SPELL_EUREKA" | "SPELL_CALM" | "SPELL_RUSH" | "SPELL_LUNGE"
        | "SPELL_ENFLAME" | "SPELL_WHITE_WIND" | "SPELL_SHELTER" | "SPELL_SNEAK"
        | "SPELL_MIASMA" | "SPELL_DISTORTION" | "SPELL_AEGIS" | "SPELL_FINAL_DRAFT"
        | "SPELL_SECOND_DRAFT" | "SPELL_INSANITY" | "SPELL_PANACEA" | "SPELL_WHIRLWIND"
        | "SPELL_INSPIRE" | "SPELL_REGENERATE" | "SPELL_REGENERATE_2" => 1, // living_champions != 0
        "SPELL_COUNT_FATES" | "SPELL_AGGREGATE" | "SPELL_AGGREGATE_2" | "SPELL_ECLIPSE" => 2, // always
        "SPELL_EQUINOX" | "SPELL_INNER_FIRE" | "SPELL_GUARD_2" | "SPELL_INTIMIDATE"
        | "SPELL_INTIMIDATE_2" | "SPELL_APPLAUSE" | "SPELL_PSYCHIC_WHIP" | "SPELL_FORESIGHT" => 3, // recent_living_mover
        "SPELL_GUARD" => 4,
        "SPELL_RECKONING" | "SPELL_EVOKE" | "SPELL_EVOKE_2" => 5, // living_soul || open_tiles
        "SPELL_SALVO" => 6,                                       // open_tiles
        "SPELL_ERUPTION" => 7,                                    // blocked != 0
        "SPELL_TERRIFY" => 8,                                     // any hp == 1
        "SPELL_PROLIFERATE" | "SPELL_SHADOW_WAVE" => 9,           // any living minion
        "SPELL_CALL_TO_ARMS" => 10,
        "SPELL_REFLECTION" => 11,
        "SPELL_BARRAGE" | "SPELL_EARTHQUAKE" | "SPELL_CHAOS_BOLT" | "SPELL_DOUBLE_SHOCK" => 12, // any living enemy
        "SPELL_EARTH_SPIKE" => 13,
        "SPELL_FREEZE" => 14,
        "SPELL_CRYSTALLIZE" => 15,
        "SPELL_HEROIZE" => 16,
        "SPELL_REPULSE_2" => 17,
        "SPELL_DETONATE" | "SPELL_DETONATE_2" => 18,
        "SPELL_CUBE" | "SPELL_CUBE_2" | "SPELL_SQUARE" | "SPELL_SQUARE_2" => 19,
        "SPELL_RAZE" => 20,
        "SPELL_PURIFY" => 21,
        "SPELL_QUELL" => 22,
        "SPELL_PENANCE" => 23,
        "SPELL_HUNT"
        | "SPELL_DEMOLISH"
        | "SPELL_INFERNO"
        | "SPELL_CHALLENGE_1"
        | "SPELL_CHALLENGE_2"
        | "SPELL_AIM"
        | "SPELL_CONSUME"
        | "SPELL_CONSUME_2"
        | "SPELL_CHILL"
        | "SPELL_REPULSE"
        | "SPELL_LIGHTNING_BOLT"
        | "SPELL_LIGHTNING_BOLT_2"
        | "SPELL_FISSURE"
        | "SPELL_TRAP"
        | "SPELL_INCINERATE"
        | "SPELL_DEADEYE"
        | "SPELL_LIGHTNING_BLAST"
        | "SPELL_LIGHTNING_BLAST_2" => 24, // astral_targets != 0
        _ => 0,
    }
}

struct SummonMeta {
    id: Id,
    unit_idx: u8,
    role: u8,
    draftable: bool,
    code: i16,
}

struct PassiveMeta {
    id: Id,
    code: i16,
    min: u8,
    max: u8,
    pair_champ: Option<u8>,
    requires: Box<[u8]>,
    remove: Box<[u8]>,
    remove_mask: u128,
    add: Box<[u8]>,
    grant: bool,
    replace: Option<u8>,
    replacement: Option<u8>,
}

struct ChampMeta {
    id: Id,
    code: i16,
    role: u8,
    starter: u8,
    pool: Box<[u8]>,
    signature: u8,
    leader: u8,
    upgrades: Box<[u8]>,
}

struct CampIndex {
    champions: Vec<LegendChampion>,
    champs: Box<[ChampMeta]>,
    champ_by_id: Vec<(Id, u8)>,
    spells: Box<[ScrollMeta]>,
    spell_by_id: Vec<(Id, u8)>,
    common: Box<[(u8, u8)]>,
    summons: Box<[SummonMeta]>,
    summon_by_id: Vec<(Id, u8)>,
    passives: Box<[PassiveMeta]>,
    passive_by_id: Vec<(Id, u8)>,
}

impl CampIndex {
    #[inline]
    fn find(sorted: &[(Id, u8)], id: &str) -> Option<u8> {
        sorted
            .binary_search_by_key(&id, |&(k, _)| k)
            .ok()
            .map(|p| sorted[p].1)
    }

    #[inline]
    fn spell_idx(&self, id: &str) -> Option<u8> {
        Self::find(&self.spell_by_id, id)
    }

    #[inline]
    fn summon_idx(&self, id: &str) -> Option<u8> {
        Self::find(&self.summon_by_id, id)
    }

    #[inline]
    fn passive_idx(&self, id: &str) -> Option<u8> {
        Self::find(&self.passive_by_id, id)
    }

    #[inline]
    fn champ_idx(&self, id: &str) -> Option<u8> {
        Self::find(&self.champ_by_id, id)
    }
}

fn leak(s: &str) -> Id {
    Box::leak(s.to_owned().into_boxed_str())
}

fn index() -> &'static CampIndex {
    static INDEX: OnceLock<CampIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        let raw: RawCatalog =
            serde_json::from_str(include_str!("../../data/legend-camp-catalog.json")).unwrap();
        let spells: Box<[ScrollMeta]> = raw
            .spells
            .iter()
            .enumerate()
            .map(|(i, s)| ScrollMeta {
                id: leak(&s.id),
                power: s.power as u8,
                once: s.once,
                code: i as i16 + 1,
                cast_rule: scroll_cast_rule_for(&s.id),
            })
            .collect();
        let mut spell_by_id: Vec<(Id, u8)> = spells
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id, i as u8))
            .collect();
        spell_by_id.sort_unstable_by_key(|&(k, _)| k);
        let find_spell = |id: &str| {
            spell_by_id
                .binary_search_by_key(&id, |&(k, _)| k)
                .map(|p| spell_by_id[p].1)
                .expect("catalog scroll")
        };

        let mut unit_names: Vec<String> = Vec::new();
        let summons: Box<[SummonMeta]> = raw
            .summons
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let unit_idx = match unit_names.iter().position(|u| u == &s.unit) {
                    Some(pos) => pos as u8,
                    None => {
                        unit_names.push(s.unit.clone());
                        (unit_names.len() - 1) as u8
                    }
                };
                SummonMeta {
                    id: leak(&s.id),
                    unit_idx,
                    role: s.role as u8,
                    draftable: s.draftable,
                    code: i as i16 + 1,
                }
            })
            .collect();
        let mut summon_by_id: Vec<(Id, u8)> = summons
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id, i as u8))
            .collect();
        summon_by_id.sort_unstable_by_key(|&(k, _)| k);
        let find_summon = |id: &str| {
            summon_by_id
                .binary_search_by_key(&id, |&(k, _)| k)
                .map(|p| summon_by_id[p].1)
                .expect("catalog summon")
        };

        // `raw.passives` is a BTreeMap, so keys are already in sorted order and
        // `code = i + 1` matches `passives.keys().position(|k| k == id) + 1`.
        let passive_ids: Vec<Id> = raw.passives.keys().map(|k| leak(k)).collect();
        let passive_by_id: Vec<(Id, u8)> = passive_ids
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, i as u8))
            .collect();
        let find_passive = |id: &str| {
            passive_by_id
                .binary_search_by_key(&id, |&(k, _)| k)
                .map(|p| passive_by_id[p].1)
                .expect("catalog passive")
        };

        let champ_ids: Vec<Id> = raw.champions.iter().map(|c| leak(&c.id)).collect();
        let mut champ_by_id: Vec<(Id, u8)> = champ_ids
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, i as u8))
            .collect();
        champ_by_id.sort_unstable_by_key(|&(k, _)| k);
        let find_champ = |id: &str| {
            champ_by_id
                .binary_search_by_key(&id, |&(k, _)| k)
                .map(|p| champ_by_id[p].1)
                .expect("catalog champion")
        };

        let passives: Box<[PassiveMeta]> = raw
            .passives
            .values()
            .enumerate()
            .map(|(i, p)| {
                let remove: Box<[u8]> = p.remove.iter().map(|s| find_spell(s)).collect();
                let remove_mask = remove.iter().fold(0u128, |m, &idx| m | (1u128 << idx));
                PassiveMeta {
                    id: passive_ids[i],
                    code: i as i16 + 1,
                    min: p.min,
                    max: p.max,
                    pair_champ: p.pair.as_deref().map(&find_champ),
                    requires: p.requires.iter().map(|s| find_passive(s)).collect(),
                    remove,
                    remove_mask,
                    add: p.add.iter().map(|s| find_spell(s)).collect(),
                    grant: p.grant,
                    replace: p.replace.as_deref().map(&find_passive),
                    replacement: p.replacement.as_deref().map(&find_passive),
                }
            })
            .collect();

        let champs: Box<[ChampMeta]> = raw
            .champions
            .iter()
            .enumerate()
            .map(|(i, c)| ChampMeta {
                id: champ_ids[i],
                code: i as i16 + 1,
                role: c.role as u8,
                starter: find_spell(&c.starter),
                pool: c.pool.iter().map(|s| find_spell(s)).collect(),
                signature: find_summon(&c.signature),
                leader: find_passive(&c.leader),
                upgrades: c.upgrades.iter().map(|u| find_passive(u)).collect(),
            })
            .collect();

        let common: Box<[(u8, u8)]> = raw
            .common
            .iter()
            .map(|(s, h)| (find_spell(s), *h))
            .collect();

        CampIndex {
            champions: raw.champions,
            champs,
            champ_by_id,
            spells,
            spell_by_id,
            common,
            summons,
            summon_by_id,
            passives,
            passive_by_id,
        }
    })
}

#[inline]
pub(super) fn scroll_power_static(id: &str) -> u16 {
    let cat = index();
    cat.spell_idx(id)
        .map_or(0, |i| u16::from(cat.spells[usize::from(i)].power))
}

#[inline]
pub(super) fn scroll_power(id: Id) -> u16 {
    scroll_power_static(id)
}

#[inline]
pub(super) fn scroll_cast_rule(idx: u8) -> (u8, Id) {
    let m = &index().spells[usize::from(idx)];
    (m.cast_rule, m.id)
}

#[inline]
pub(super) fn scroll_cast_rule_by_id(id: &str) -> Option<u8> {
    let cat = index();
    Some(cat.spells[usize::from(cat.spell_idx(id)?)].cast_rule)
}

#[inline]
pub(super) fn scroll_code(id: &str) -> i16 {
    let cat = index();
    cat.spells[usize::from(cat.spell_idx(id).expect("catalog scroll"))].code
}

#[inline]
pub fn legend_champions() -> &'static [LegendChampion] {
    &index().champions
}

#[inline]
pub(super) fn summon_code(id: &str) -> i16 {
    let cat = index();
    cat.summons[usize::from(cat.summon_idx(id).expect("catalog summon"))].code
}

#[inline]
pub(super) fn summon_unit_idx(id: &str) -> Option<u8> {
    let cat = index();
    Some(cat.summons[usize::from(cat.summon_idx(id)?)].unit_idx)
}

pub(super) fn draftable_summons_for_role(role: usize) -> impl Iterator<Item = &'static str> {
    index()
        .summons
        .iter()
        .filter(move |s| s.draftable && usize::from(s.role) == role)
        .map(|s| s.id)
}

#[derive(Clone, Copy, Debug)]
struct Ring<const CAP: usize> {
    buf: [u8; CAP],
    head: u8,
    len: u8,
}

impl<const CAP: usize> Default for Ring<CAP> {
    fn default() -> Self {
        Self {
            buf: [0; CAP],
            head: 0,
            len: 0,
        }
    }
}

impl<const CAP: usize> Ring<CAP> {
    #[inline]
    fn push(&mut self, limit: usize, val: u8) {
        let len = usize::from(self.len);
        if len == limit {
            self.buf[usize::from(self.head)] = val;
            self.head = ((usize::from(self.head) + 1) % limit) as u8;
        } else {
            let pos = (usize::from(self.head) + len) % limit;
            self.buf[pos] = val;
            self.len += 1;
        }
    }

    #[inline]
    fn contains(&self, val: u8) -> bool {
        self.buf[..usize::from(self.len)].contains(&val)
    }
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
    job_ids: [u8; PARTY_SIZE],
    leader: usize,
    rng: Pcg32,
    scrolls: [Option<Id>; SCROLL_SLOTS],
    scroll_ids: [Option<u8>; SCROLL_SLOTS],
    scroll_slot_generations: [u32; SCROLL_SLOTS],
    hidden: u128,
    scroll_rotation: [Ring<3>; 5],
    upgrade_rotation: Ring<UPGRADE_MEMORY>,
    summons: [Vec<Id>; PARTY_SIZE],
    summon_codes: [[i16; 4]; PARTY_SIZE],
    summon_unit_mask: u32,
    equipped: [LegendUpgrade; MAX_EQUIPPED],
    equipped_ids: [u8; MAX_EQUIPPED],
    equipped_owners: [u8; MAX_EQUIPPED],
    equipped_len: u8,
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
        let cat = index();
        let mut job_ids = [0u8; PARTY_SIZE];
        for (role, id) in jobs.into_iter().enumerate() {
            let idx = cat.champ_idx(id).ok_or(LegendCampError::InvalidTeam)?;
            if usize::from(cat.champs[usize::from(idx)].role) != role {
                return Err(LegendCampError::InvalidTeam);
            }
            job_ids[role] = idx;
        }
        let mut party = Self {
            jobs: std::array::from_fn(|i| cat.champs[usize::from(job_ids[i])].id),
            job_ids,
            leader,
            rng: Pcg32::new(seed),
            scrolls: [None; SCROLL_SLOTS],
            scroll_ids: [None; SCROLL_SLOTS],
            scroll_slot_generations: [0; SCROLL_SLOTS],
            hidden: 0,
            scroll_rotation: [Ring::default(); 5],
            upgrade_rotation: Ring::default(),
            summons: std::array::from_fn(|_| Vec::new()),
            summon_codes: [[0; 4]; PARTY_SIZE],
            summon_unit_mask: 0,
            equipped: [LegendUpgrade { owner: "", id: "" }; MAX_EQUIPPED],
            equipped_ids: [0; MAX_EQUIPPED],
            equipped_owners: [0; MAX_EQUIPPED],
            equipped_len: 0,
            reward: None,
            level: 1,
            drafted_level: 1,
            camp_open: false,
            scroll_available: false,
            summon_available: false,
        };
        for (i, &c_idx) in job_ids.iter().enumerate() {
            let champ = &cat.champs[usize::from(c_idx)];
            if has_biome_win {
                party.add_scroll_idx(champ.starter);
                party.rotate_scroll_idx(champ.starter);
            }
            if i == leader {
                party.push_summon_idx(i, champ.signature);
                party.equip_idx(c_idx, champ.leader);
            }
        }
        Ok(party)
    }

    #[inline]
    fn push_summon_idx(&mut self, owner: usize, s_idx: u8) {
        let meta = &index().summons[usize::from(s_idx)];
        let slot = self.summons[owner].len();
        self.summons[owner].push(meta.id);
        if slot < 4 {
            self.summon_codes[owner][slot] = meta.code;
        }
        self.summon_unit_mask |= 1u32 << meta.unit_idx;
    }

    #[inline]
    pub(super) fn level(&self) -> u8 {
        self.level
    }

    pub(super) fn add_battle_scroll(&mut self, id: Id) -> bool {
        if !self.scroll_ids.contains(&None) {
            return false;
        }
        let s_idx = index().spell_idx(id).expect("catalog scroll");
        self.add_scroll_idx(s_idx);
        self.rotate_scroll_idx(s_idx);
        true
    }

    pub(super) fn draw_scroll_for_upgrade(&mut self, power: usize) -> Option<Id> {
        self.draw_scroll_idx(power, 0)
            .map(|i| index().spells[usize::from(i)].id)
    }

    #[inline]
    pub fn jobs(&self) -> [Id; PARTY_SIZE] {
        self.jobs
    }
    #[inline]
    pub fn leader(&self) -> usize {
        self.leader
    }
    #[inline]
    pub fn scrolls(&self) -> &[Option<Id>; SCROLL_SLOTS] {
        &self.scrolls
    }
    #[inline]
    pub(super) fn scroll_ids(&self) -> &[Option<u8>; SCROLL_SLOTS] {
        &self.scroll_ids
    }

    pub(super) fn opening_summons(
        &self,
        rng: &mut Pcg32,
    ) -> ([(usize, usize, Id); PARTY_SIZE], usize) {
        let mut gained = [(0, 0, ""); PARTY_SIZE];
        let captain = self.jobs[self.leader];
        if !matches!(captain, "BASTION_JOB" | "ORACLE_JOB") {
            return (gained, 0);
        }
        let cat = index();
        let honor_unit = cat
            .summons
            .iter()
            .find(|s| s.id == "SKILL_RESCUE")
            .unwrap()
            .unit_idx;
        let mut gained_len = 0;
        let mut pool = [0usize; 32];
        for owner in 0..PARTY_SIZE {
            let mut len = 0;
            for (idx, s) in cat.summons.iter().enumerate() {
                if !s.draftable || usize::from(s.role) != owner {
                    continue;
                }
                let ok = if captain == "BASTION_JOB" {
                    owner != self.leader && s.unit_idx == honor_unit
                } else {
                    owner == self.leader && (self.summon_unit_mask & (1u32 << s.unit_idx)) == 0
                };
                if ok {
                    pool[len] = idx;
                    len += 1;
                }
            }
            if len != 0 {
                let idx = pool[pick(rng, len)];
                gained[gained_len] = (owner, idx, cat.summons[idx].id);
                gained_len += 1;
            }
        }
        (gained, gained_len)
    }

    pub(super) fn discover_opening_scroll(&mut self, rng: &mut Pcg32) {
        if self.jobs[self.leader] == "ARCHITECT_JOB" {
            self.discover_outside_scroll(rng, true);
        }
    }

    pub(super) fn discover_outside_scroll(&mut self, rng: &mut Pcg32, rotate: bool) -> Option<Id> {
        if !self.scroll_ids.contains(&None) {
            return None;
        }
        let cat = index();
        let mut pool = [0u8; 96];
        let mut len = 0usize;
        let held = self.held_scroll_mask();
        for (c_idx, champ) in cat.champs.iter().enumerate() {
            if self.job_ids.contains(&(c_idx as u8)) {
                continue;
            }
            for &s_idx in &champ.pool {
                if cat.spells[usize::from(s_idx)].power == 5 && (held & (1u128 << s_idx)) == 0 {
                    pool[len] = s_idx;
                    len += 1;
                }
            }
        }
        let _ = self.apply_scroll_pool_upgrades(&mut pool, &mut len);
        prefer_slice(&mut pool, &mut len, |&s_idx| {
            let p = usize::from(cat.spells[usize::from(s_idx)].power) - 1;
            !self.scroll_rotation[p].contains(s_idx)
        });
        if len != 0 {
            let chosen = pool[pick(rng, len)];
            self.add_scroll_idx(chosen);
            if rotate {
                self.rotate_scroll_idx(chosen);
            }
            return Some(cat.spells[usize::from(chosen)].id);
        }
        None
    }

    pub(super) fn copy_scroll(&mut self, id: Id) -> Option<usize> {
        let slot = self.scroll_ids.iter().position(Option::is_none)?;
        let s_idx = index().spell_idx(id).expect("catalog scroll");
        self.add_scroll_idx(s_idx);
        self.rotate_scroll_idx(s_idx);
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
        let empty_slots = self.scroll_ids.iter().filter(|s| s.is_none()).count();
        battle.cast_summon_with_inventory(action, Some(self))?;
        let (count, power) = battle.take_skill_scrolls();
        let gains = empty_slots.min(usize::from(count));
        let mut excluded = 0u128;
        let cat = index();
        for _ in 0..gains {
            let Some(drawn) = self.draw_scroll_idx(power, excluded) else {
                break;
            };
            self.add_scroll_idx(drawn);
            self.rotate_scroll_idx(drawn);
            excluded |= 1u128 << drawn;
            battle.on_scroll_gained(cat.spells[usize::from(drawn)].id);
        }
        self.drain_upgrade_scrolls(battle);
        Ok(())
    }

    fn drain_upgrade_scrolls(&mut self, battle: &mut super::LegendBattle) {
        for _ in 0..8 {
            let queued = battle.take_upgrade_scrolls();
            if queued.is_empty() {
                return;
            }
            let cat = index();
            let mut added = [""; 16];
            let mut added_len = 0;
            for id in queued {
                if !self.scroll_ids.contains(&None) {
                    break;
                }
                let s_idx = cat.spell_idx(id).expect("catalog scroll");
                self.add_scroll_idx(s_idx);
                self.rotate_scroll_idx(s_idx);
                if added_len < added.len() {
                    added[added_len] = id;
                    added_len += 1;
                }
            }
            if added_len == 0 {
                return;
            }
            for &id in &added[..added_len] {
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
        let spell_idx = self.scroll_ids[slot].expect("present scroll slot");
        if chained && !battle.can_cast_scroll(spell) {
            return;
        }
        self.scrolls[slot] = None;
        self.scroll_ids[slot] = None;
        let rewards = battle.cast_scroll(spell);
        let cat = index();
        let mut gained = [""; 16];
        let mut gained_len = 0usize;
        let mut push_gained = |id: Id| {
            if gained_len < gained.len() {
                gained[gained_len] = id;
                gained_len += 1;
            }
        };
        match spell {
            "SPELL_EUREKA" => {
                let mut drawn_slots = [None; SCROLL_SLOTS];
                for (slot_i, generation) in drawn_slots.iter_mut().enumerate() {
                    if self.scroll_ids[slot_i].is_some() {
                        continue;
                    }
                    let Some(drawn) = self.draw_scroll_idx(3, 1u128 << spell_idx) else {
                        break;
                    };
                    self.add_scroll_idx(drawn);
                    self.rotate_scroll_idx(drawn);
                    push_gained(cat.spells[usize::from(drawn)].id);
                    *generation = Some(self.scroll_slot_generations[slot_i]);
                }
                for (slot_i, generation) in drawn_slots.into_iter().enumerate() {
                    if generation == Some(self.scroll_slot_generations[slot_i])
                        && self.scrolls[slot_i].is_some_and(|id| battle.can_cast_scroll(id))
                    {
                        self.resolve_battle_scroll(battle, slot_i, true);
                    }
                }
            }
            "SPELL_INNER_FIRE" | "SPELL_HUNT" => {
                for slot_i in 0..SCROLL_SLOTS {
                    if self.scrolls[slot_i] == Some(spell) {
                        self.resolve_battle_scroll(battle, slot_i, true);
                    }
                }
            }
            _ => {}
        }
        if let Some(id) = rewards.fixed_scroll {
            let s_idx = cat.spell_idx(id).expect("catalog scroll");
            self.add_scroll_idx(s_idx);
            self.rotate_scroll_idx(s_idx);
            push_gained(id);
        }
        if let Some(power) = rewards.power
            && let Some(drawn) = self.draw_scroll_idx(power, 1u128 << spell_idx)
        {
            self.add_scroll_idx(drawn);
            self.rotate_scroll_idx(drawn);
            push_gained(cat.spells[usize::from(drawn)].id);
        }
        let spell_power = usize::from(cat.spells[usize::from(spell_idx)].power);
        for _ in 0..rewards.flow {
            if !self.scroll_ids.contains(&None) {
                break;
            }
            let Some(drawn) = self.draw_scroll_idx(spell_power, 0) else {
                break;
            };
            self.add_scroll_idx(drawn);
            self.rotate_scroll_idx(drawn);
            push_gained(cat.spells[usize::from(drawn)].id);
        }
        for &id in &gained[..gained_len] {
            battle.on_scroll_gained(id);
        }
        self.drain_upgrade_scrolls(battle);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(in crate::legend) fn equip_for_fixture(&mut self, owner: &'static str, id: &'static str) {
        let cat = index();
        let owner_idx = cat.champ_idx(owner).expect("fixture champion");
        let p_idx = cat.passive_idx(id).expect("fixture passive");
        self.equip_idx(owner_idx, p_idx);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(in crate::legend) fn clear_summons_for_fixture(&mut self) {
        for (slots, codes) in self.summons.iter_mut().zip(&mut self.summon_codes) {
            slots.clear();
            *codes = [0; 4];
        }
        self.summon_unit_mask = 0;
    }

    pub(super) fn take_scroll_slot(&mut self, slot: usize) -> Option<Id> {
        let id = self.scrolls.get_mut(slot)?.take()?;
        self.scroll_ids[slot] = None;
        self.scroll_slot_generations[slot] = self.scroll_slot_generations[slot].wrapping_add(1);
        Some(id)
    }

    #[cfg(test)]
    pub(super) fn set_scrolls_for_fixture(&mut self, slots: [Option<Id>; SCROLL_SLOTS]) {
        let cat = index();
        self.scrolls = slots;
        self.scroll_ids = slots.map(|opt| opt.map(|id| cat.spell_idx(id).expect("catalog scroll")));
    }

    #[cfg(test)]
    pub(super) fn add_summon_for_fixture(&mut self, owner: usize, id: Id) {
        let s_idx = index().summon_idx(id).expect("catalog summon");
        self.push_summon_idx(owner, s_idx);
    }

    #[inline]
    pub fn summons(&self) -> &[Vec<Id>; PARTY_SIZE] {
        &self.summons
    }
    #[inline]
    pub fn equipped(&self) -> &[LegendUpgrade] {
        &self.equipped[..usize::from(self.equipped_len)]
    }
    #[inline]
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
        for &(s_idx, hidden_at) in &index().common {
            if hidden_at > 0 && level >= hidden_at {
                self.hidden |= 1u128 << s_idx;
            }
        }
        self.camp_open = true;
        self.scroll_available = true;
        self.summon_available = region_cleared;
        Ok(())
    }

    #[inline]
    pub(super) fn write_observation(&self, obs: &mut [i16]) {
        let cat = index();
        for (slot, &id) in obs[..PARTY_SIZE].iter_mut().zip(&self.job_ids) {
            *slot = cat.champs[usize::from(id)].code;
        }
        obs[3] = self.leader as i16 + 1;
        for i in 0..SCROLL_SLOTS {
            obs[4 + i] = self.scroll_ids[i].map_or(0, |s| cat.spells[usize::from(s)].code);
        }
        for i in 0..PARTY_SIZE {
            obs[8 + i * 4..12 + i * 4].copy_from_slice(&self.summon_codes[i]);
        }
        let eq_len = usize::from(self.equipped_len).min(7);
        for i in 0..eq_len {
            obs[20 + i * 2] = cat.champs[usize::from(self.equipped_owners[i])].code;
            obs[21 + i * 2] = cat.passives[usize::from(self.equipped_ids[i])].code;
        }
        let offer = &mut obs[34..42];
        match &self.reward {
            None => {}
            Some(LegendReward::Scrolls(sides)) => {
                offer[0] = 1;
                for (row, group) in offer[2..6].chunks_exact_mut(2).zip(sides) {
                    for (slot, id) in row.iter_mut().zip(group) {
                        *slot = cat
                            .spell_idx(id)
                            .map_or(0, |s| cat.spells[usize::from(s)].code);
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
                    row[0] = cat
                        .champ_idx(upgrade.owner)
                        .map_or(0, |c| cat.champs[usize::from(c)].code);
                    row[1] = cat
                        .passive_idx(upgrade.id)
                        .map_or(0, |p| cat.passives[usize::from(p)].code);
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
            .scroll_ids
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
        let cat = index();
        let mut excluded = 0u128;
        let offers = levels.map(|powers| {
            powers
                .iter()
                .filter_map(|&power| {
                    let choice = self.draw_scroll_idx(power, excluded)?;
                    excluded |= 1u128 << choice;
                    self.rotate_scroll_idx(choice);
                    Some(cat.spells[usize::from(choice)].id)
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
            let cat = index();
            let group = &offers[side];
            let mut retained = [0u8; 4];
            let mut ret_len = 0;
            for (i, &id) in group.iter().enumerate() {
                if drop & (1 << i) == 0 {
                    retained[ret_len] = cat.spell_idx(id).expect("catalog scroll");
                    ret_len += 1;
                }
            }
            for i in 0..SCROLL_SLOTS {
                if replace & (1 << i) != 0 {
                    self.scrolls[i] = None;
                    self.scroll_ids[i] = None;
                }
            }
            for &s_idx in &retained[..ret_len] {
                self.add_scroll_idx(s_idx);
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
        let mut cand = [0usize; PARTY_SIZE];
        let mut cand_len = 0;
        for i in 0..PARTY_SIZE {
            if self.summons[i].len() == min {
                cand[cand_len] = i;
                cand_len += 1;
            }
        }
        let owner = if cand_len == PARTY_SIZE {
            self.leader
        } else {
            cand[pick(&mut self.rng, cand_len)]
        };
        let cat = index();
        let mut pool = [0u8; 40];
        let mut len = 0;
        let mut unused_units = 0u32;
        for (i, s) in cat.summons.iter().enumerate() {
            if usize::from(s.role) == owner && s.draftable {
                pool[len] = i as u8;
                len += 1;
                let ubit = 1u32 << s.unit_idx;
                if (self.summon_unit_mask & ubit) == 0 {
                    unused_units |= ubit;
                }
            }
        }
        if unused_units.count_ones() as usize >= PARTY_SIZE {
            let mut w = 0;
            for r in 0..len {
                let s = &cat.summons[usize::from(pool[r])];
                if (self.summon_unit_mask & (1u32 << s.unit_idx)) == 0 {
                    pool[w] = pool[r];
                    w += 1;
                }
            }
            len = w;
        }
        let mut offers = Vec::with_capacity(PARTY_SIZE);
        for _ in 0..PARTY_SIZE {
            let pos = pick(&mut self.rng, len);
            let chosen = &cat.summons[usize::from(pool[pos])];
            offers.push(chosen.id);
            let has_other_unit = pool[..len]
                .iter()
                .any(|&i| cat.summons[usize::from(i)].unit_idx != chosen.unit_idx);
            if has_other_unit {
                let mut w = 0;
                for r in 0..len {
                    if cat.summons[usize::from(pool[r])].unit_idx != chosen.unit_idx {
                        pool[w] = pool[r];
                        w += 1;
                    }
                }
                len = w;
            } else {
                pool.copy_within(pos + 1..len, pos);
                len -= 1;
            }
        }
        Ok(self.set_reward(LegendReward::Summons { owner, offers }))
    }

    pub fn choose_summon(&mut self, slot_idx: usize) -> Result<(), LegendCampError> {
        let Some(LegendReward::Summons { owner, offers }) = &self.reward else {
            return Err(LegendCampError::RewardUnavailable);
        };
        let owner = *owner;
        let id = *offers.get(slot_idx).ok_or(LegendCampError::InvalidChoice)?;
        let s_idx = index().summon_idx(id).expect("catalog summon");
        self.push_summon_idx(owner, s_idx);
        self.reward = None;
        self.summon_available = false;
        Ok(())
    }

    pub(crate) fn open_upgrades(
        &mut self,
        global_rng: &mut Pcg32,
    ) -> Result<&LegendReward, LegendCampError> {
        self.check_open(self.drafted_level < self.level)?;
        let cat = index();
        let level = self.drafted_level + 1;
        let eq_len = usize::from(self.equipped_len);
        let mut eq_remove_mask = 0u128;
        for &pid in &self.equipped_ids[..eq_len] {
            eq_remove_mask |= cat.passives[usize::from(pid)].remove_mask;
        }
        let mut pools = [[0u8; 20]; PARTY_SIZE];
        let mut pool_lens = [0usize; PARTY_SIZE];
        for role in 0..PARTY_SIZE {
            let champ = &cat.champs[usize::from(self.job_ids[role])];
            let mut w = 0;
            for &pid in &champ.upgrades {
                if self.eligible_idx(pid, eq_remove_mask) {
                    pools[role][w] = pid;
                    w += 1;
                }
            }
            pool_lens[role] = w;
        }
        let mut offers: Vec<LegendUpgrade> = Vec::with_capacity(PARTY_SIZE);
        let mut chosen_owner_mask = 0u8;
        let mut high_count = 0usize;
        let high_quota = match level {
            5 => 1,
            6..=7 => 2,
            _ => 0,
        };
        for _ in 0..PARTY_SIZE {
            let mut owners = [0usize; PARTY_SIZE];
            let mut olen = 0;
            for (i, &plen) in pool_lens.iter().enumerate() {
                if plen != 0 && (chosen_owner_mask & (1 << i)) == 0 {
                    owners[olen] = i;
                    olen += 1;
                }
            }
            if olen == 0 {
                for (i, &plen) in pool_lens.iter().enumerate() {
                    if plen != 0 {
                        owners[olen] = i;
                        olen += 1;
                    }
                }
            }
            if olen == 0 {
                break;
            }
            let owner = owners[pick(&mut self.rng, olen)];
            let mut choices = pools[owner];
            let mut clen = pool_lens[owner];
            prefer_slice(&mut choices, &mut clen, |&pid| {
                let p = &cat.passives[usize::from(pid)];
                (p.min == 0 || level >= p.min) && (p.max == 0 || level <= p.max)
            });
            prefer_slice(&mut choices, &mut clen, |&pid| {
                !self.upgrade_rotation.contains(pid)
            });
            if level >= 5 {
                prefer_slice(&mut choices, &mut clen, |&pid| {
                    (cat.passives[usize::from(pid)].min >= 5) == (high_count < high_quota)
                });
            }
            let pid = choices[pick(&mut self.rng, clen)];
            let plen = pool_lens[owner];
            if let Some(pos) = pools[owner][..plen].iter().position(|&x| x == pid) {
                pools[owner].copy_within(pos + 1..plen, pos);
                pool_lens[owner] -= 1;
            }
            high_count += usize::from(cat.passives[usize::from(pid)].min >= 5);
            chosen_owner_mask |= 1 << owner;
            offers.push(LegendUpgrade {
                owner: self.jobs[owner],
                id: cat.passives[usize::from(pid)].id,
            });
        }
        for i in (1..offers.len()).rev() {
            offers.swap(i, global_rng.next() as usize % (i + 1));
        }
        for offer in &offers {
            let pid = cat.passive_idx(offer.id).expect("catalog passive");
            self.upgrade_rotation.push(UPGRADE_MEMORY, pid);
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
        let cat = index();
        let owner_idx = cat.champ_idx(choice.owner).expect("catalog champion");
        let p_idx = cat.passive_idx(choice.id).expect("catalog passive");
        self.equip_idx(owner_idx, p_idx);
        let p = &cat.passives[usize::from(p_idx)];
        if p.grant
            && self.scroll_ids.contains(&None)
            && let Some(&first) = p.add.first()
        {
            self.add_scroll_idx(first);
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

    #[inline]
    fn held_scroll_mask(&self) -> u128 {
        let mut mask = 0u128;
        for s in self.scroll_ids.into_iter().flatten() {
            mask |= 1u128 << s;
        }
        mask
    }

    #[inline]
    fn add_scroll_idx(&mut self, s_idx: u8) {
        let slot = self
            .scroll_ids
            .iter()
            .position(Option::is_none)
            .expect("scroll slot");
        let meta = &index().spells[usize::from(s_idx)];
        self.scrolls[slot] = Some(meta.id);
        self.scroll_ids[slot] = Some(s_idx);
        self.scroll_slot_generations[slot] = self.scroll_slot_generations[slot].wrapping_add(1);
        if meta.once {
            self.hidden |= 1u128 << s_idx;
        }
    }

    #[inline]
    fn rotate_scroll_idx(&mut self, s_idx: u8) {
        let i = usize::from(index().spells[usize::from(s_idx)].power) - 1;
        self.scroll_rotation[i].push(SCROLL_MEMORY[i], s_idx);
    }

    fn draw_scroll_idx(&mut self, power: usize, excluded_mask: u128) -> Option<u8> {
        let cat = index();
        let mut pool = [0u8; 96];
        let mut len = 0usize;
        let mut seen = 0u128;
        for &c_idx in &self.job_ids {
            for &s_idx in &cat.champs[usize::from(c_idx)].pool {
                let bit = 1u128 << s_idx;
                if (seen & bit) == 0 {
                    seen |= bit;
                    pool[len] = s_idx;
                    len += 1;
                }
            }
        }
        for &(s_idx, _) in &cat.common {
            let bit = 1u128 << s_idx;
            if (seen & bit) == 0 {
                seen |= bit;
                pool[len] = s_idx;
                len += 1;
            }
        }
        let preferred_mask = self.apply_scroll_pool_upgrades(&mut pool, &mut len);
        let forbidden = excluded_mask | self.hidden;
        let target_power = power as u8;
        let mut w = 0;
        for r in 0..len {
            let s_idx = pool[r];
            if cat.spells[usize::from(s_idx)].power == target_power
                && (forbidden & (1u128 << s_idx)) == 0
            {
                pool[w] = s_idx;
                w += 1;
            }
        }
        len = w;
        let held = self.held_scroll_mask();
        prefer_slice(&mut pool, &mut len, |&s_idx| (held & (1u128 << s_idx)) == 0);
        prefer_slice(&mut pool, &mut len, |&s_idx| {
            !self.scroll_rotation[power - 1].contains(s_idx)
        });
        let mut weights = [1.0f32; 96];
        for i in 0..len {
            weights[i] = if (preferred_mask & (1u128 << pool[i])) != 0 {
                2.0
            } else {
                1.0
            };
        }
        self.rng
            .weighted_index(&weights[..len])
            .map(|pos| pool[pos])
    }

    fn apply_scroll_pool_upgrades(&self, pool: &mut [u8; 96], len: &mut usize) -> u128 {
        let cat = index();
        let mut preferred = 0u128;
        let eq_len = usize::from(self.equipped_len);
        let mut in_pool = 0u128;
        for &s_idx in &pool[..*len] {
            in_pool |= 1u128 << s_idx;
        }
        for &pid in &self.equipped_ids[..eq_len] {
            let p = &cat.passives[usize::from(pid)];
            if p.remove_mask != 0 {
                let mut w = 0;
                for r in 0..*len {
                    let s = pool[r];
                    if (p.remove_mask & (1u128 << s)) == 0 {
                        pool[w] = s;
                        w += 1;
                    }
                }
                *len = w;
                in_pool &= !p.remove_mask;
            }
            for &s_idx in &p.add {
                let bit = 1u128 << s_idx;
                if (in_pool & bit) == 0 {
                    in_pool |= bit;
                    pool[*len] = s_idx;
                    *len += 1;
                }
            }
            if let Some(&first) = p.add.first() {
                preferred |= 1u128 << first;
            }
        }
        preferred
    }

    #[inline]
    fn eligible_idx(&self, pid: u8, eq_remove_mask: u128) -> bool {
        let cat = index();
        let data = &cat.passives[usize::from(pid)];
        let eq = &self.equipped_ids[..usize::from(self.equipped_len)];
        if eq.contains(&pid) {
            return false;
        }
        if !data.requires.iter().all(|req| eq.contains(req)) {
            return false;
        }
        if let Some(pair) = data.pair_champ
            && !self.job_ids.contains(&pair)
        {
            return false;
        }
        (eq_remove_mask & data.remove_mask) == 0
    }

    fn equip_idx(&mut self, owner_idx: u8, pid: u8) {
        let cat = index();
        let data = &cat.passives[usize::from(pid)];
        let pos = usize::from(self.equipped_len);
        self.equipped[pos] = LegendUpgrade {
            owner: cat.champs[usize::from(owner_idx)].id,
            id: data.id,
        };
        self.equipped_ids[pos] = pid;
        self.equipped_owners[pos] = owner_idx;
        self.equipped_len += 1;
        if !data.add.is_empty() {
            for slot in 0..SCROLL_SLOTS {
                if let Some(s_idx) = self.scroll_ids[slot]
                    && let Some(rpos) = data.remove.iter().position(|&r| r == s_idx)
                {
                    let next = data.add[rpos % data.add.len()];
                    self.scroll_ids[slot] = Some(next);
                    self.scrolls[slot] = Some(cat.spells[usize::from(next)].id);
                }
            }
        }
        if let (Some(old), Some(new)) = (data.replace, data.replacement) {
            let new_id = cat.passives[usize::from(new)].id;
            for i in 0..usize::from(self.equipped_len) {
                if self.equipped_ids[i] == old {
                    self.equipped_ids[i] = new;
                    self.equipped[i].id = new_id;
                }
            }
        }
    }
}

#[inline]
fn prefer_slice<T: Copy>(buf: &mut [T], len: &mut usize, keep: impl Fn(&T) -> bool) {
    if buf[..*len].iter().any(&keep) {
        let mut w = 0;
        for r in 0..*len {
            if keep(&buf[r]) {
                buf[w] = buf[r];
                w += 1;
            }
        }
        *len = w;
    }
}

#[inline]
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
                .equipped()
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
