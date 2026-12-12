//! Persistent inventory and reward decisions for a fully unlocked Legend profile.
use crate::rng::Pcg32;
pub(in crate::legend) mod snap;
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

const CAST_RULES: &[(u8, &str)] = &[
    (
        1,
        "SPELL_SACRIFICE_1 SPELL_SMOKESCREEN SPELL_COMMUNION SPELL_SOUL_CLEAVE SPELL_SMITE SPELL_EUREKA SPELL_CALM SPELL_RUSH SPELL_LUNGE SPELL_ENFLAME SPELL_WHITE_WIND SPELL_SHELTER SPELL_SNEAK SPELL_MIASMA SPELL_DISTORTION SPELL_AEGIS SPELL_FINAL_DRAFT SPELL_SECOND_DRAFT SPELL_INSANITY SPELL_PANACEA SPELL_WHIRLWIND SPELL_INSPIRE SPELL_REGENERATE SPELL_REGENERATE_2",
    ),
    (
        2,
        "SPELL_COUNT_FATES SPELL_AGGREGATE SPELL_AGGREGATE_2 SPELL_ECLIPSE SPELL_PENANCE SPELL_INFERNO SPELL_AIM SPELL_LIGHTNING_BLAST SPELL_LIGHTNING_BLAST_2",
    ),
    (
        3,
        "SPELL_EQUINOX SPELL_INNER_FIRE SPELL_GUARD_2 SPELL_INTIMIDATE SPELL_INTIMIDATE_2 SPELL_APPLAUSE SPELL_PSYCHIC_WHIP SPELL_FORESIGHT",
    ),
    (4, "SPELL_GUARD"),
    (5, "SPELL_RECKONING SPELL_EVOKE SPELL_EVOKE_2"),
    (6, "SPELL_SALVO"),
    (7, "SPELL_ERUPTION"),
    (8, "SPELL_TERRIFY"),
    (9, "SPELL_PROLIFERATE SPELL_SHADOW_WAVE"),
    (10, "SPELL_CALL_TO_ARMS"),
    (11, "SPELL_REFLECTION"),
    (
        12,
        "SPELL_BARRAGE SPELL_EARTHQUAKE SPELL_CHAOS_BOLT SPELL_DOUBLE_SHOCK",
    ),
    (13, "SPELL_EARTH_SPIKE"),
    (14, "SPELL_FREEZE"),
    (15, "SPELL_CRYSTALLIZE"),
    (16, "SPELL_HEROIZE"),
    (17, "SPELL_REPULSE_2"),
    (18, "SPELL_DETONATE SPELL_DETONATE_2"),
    (19, "SPELL_CUBE SPELL_CUBE_2 SPELL_SQUARE SPELL_SQUARE_2"),
    (20, "SPELL_RAZE"),
    (21, "SPELL_PURIFY"),
    (22, "SPELL_QUELL"),
    (
        24,
        "SPELL_CHALLENGE_1 SPELL_CHALLENGE_2 SPELL_CONSUME SPELL_CONSUME_2 SPELL_REPULSE SPELL_LIGHTNING_BOLT SPELL_LIGHTNING_BOLT_2 SPELL_FISSURE SPELL_INCINERATE SPELL_CHILL SPELL_HUNT SPELL_DEMOLISH SPELL_TRAP SPELL_DEADEYE",
    ),
];

fn scroll_cast_rule_for(id: &str) -> u8 {
    CAST_RULES
        .iter()
        .find_map(|&(r, ids)| ids.split_ascii_whitespace().any(|s| s == id).then_some(r))
        .unwrap_or(0)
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
}

fn leak(s: &str) -> Id {
    Box::leak(s.to_owned().into_boxed_str())
}

fn build_lookup<T>(items: &[T], key: impl Fn(&T) -> Id) -> Vec<(Id, u8)> {
    let mut v: Vec<_> = items
        .iter()
        .enumerate()
        .map(|(i, x)| (key(x), i as u8))
        .collect();
    v.sort_unstable_by_key(|&(k, _)| k);
    v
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
        let spell_by_id = build_lookup(&spells, |s| s.id);
        let mut units = Vec::new();
        let summons: Box<[SummonMeta]> = raw
            .summons
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let unit_idx = units.iter().position(|u| u == &s.unit).unwrap_or_else(|| {
                    units.push(s.unit.clone());
                    units.len() - 1
                }) as u8;
                SummonMeta {
                    id: leak(&s.id),
                    unit_idx,
                    role: s.role as u8,
                    draftable: s.draftable,
                    code: i as i16 + 1,
                }
            })
            .collect();
        let summon_by_id = build_lookup(&summons, |s| s.id);
        let passive_ids: Vec<Id> = raw.passives.keys().map(|k| leak(k)).collect();
        let passive_by_id = build_lookup(&passive_ids, |&k| k);
        let champ_ids: Vec<Id> = raw.champions.iter().map(|c| leak(&c.id)).collect();
        let champ_by_id = build_lookup(&champ_ids, |&k| k);
        let find = |t: &[(Id, u8)], id: &str| CampIndex::find(t, id).expect("catalog id");
        let passives: Box<[PassiveMeta]> = raw
            .passives
            .values()
            .enumerate()
            .map(|(i, p)| {
                let remove: Box<[u8]> = p.remove.iter().map(|s| find(&spell_by_id, s)).collect();
                let remove_mask = remove.iter().fold(0u128, |m, &idx| m | (1u128 << idx));
                PassiveMeta {
                    id: passive_ids[i],
                    code: i as i16 + 1,
                    min: p.min,
                    max: p.max,
                    pair_champ: p.pair.as_deref().map(|s| find(&champ_by_id, s)),
                    requires: p.requires.iter().map(|s| find(&passive_by_id, s)).collect(),
                    remove,
                    remove_mask,
                    add: p.add.iter().map(|s| find(&spell_by_id, s)).collect(),
                    grant: p.grant,
                    replace: p.replace.as_deref().map(|s| find(&passive_by_id, s)),
                    replacement: p.replacement.as_deref().map(|s| find(&passive_by_id, s)),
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
                starter: find(&spell_by_id, &c.starter),
                pool: c.pool.iter().map(|s| find(&spell_by_id, s)).collect(),
                signature: find(&summon_by_id, &c.signature),
                leader: find(&passive_by_id, &c.leader),
                upgrades: c.upgrades.iter().map(|u| find(&passive_by_id, u)).collect(),
            })
            .collect();
        let common = raw
            .common
            .iter()
            .map(|(s, h)| (find(&spell_by_id, s), *h))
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
    CampIndex::find(&cat.spell_by_id, id).map_or(0, |i| u16::from(cat.spells[usize::from(i)].power))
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
    Some(cat.spells[usize::from(CampIndex::find(&cat.spell_by_id, id)?)].cast_rule)
}
#[inline]
pub(super) fn scroll_code(id: &str) -> i16 {
    let cat = index();
    cat.spells[usize::from(CampIndex::find(&cat.spell_by_id, id).expect("catalog scroll"))].code
}
#[inline]
pub fn legend_champions() -> &'static [LegendChampion] {
    &index().champions
}
#[inline]
pub(super) fn summon_code(id: &str) -> i16 {
    let cat = index();
    cat.summons[usize::from(CampIndex::find(&cat.summon_by_id, id).expect("catalog summon"))].code
}
#[inline]
pub(super) fn summon_unit_idx(id: &str) -> Option<u8> {
    let cat = index();
    Some(cat.summons[usize::from(CampIndex::find(&cat.summon_by_id, id)?)].unit_idx)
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
            self.buf[(usize::from(self.head) + len) % limit] = val;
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
    pub fn new(
        seed: u64,
        jobs: [&str; PARTY_SIZE],
        leader: usize,
        has_biome_win: bool,
    ) -> Result<Self, LegendCampError> {
        if leader >= PARTY_SIZE {
            return Err(LegendCampError::InvalidTeam);
        }
        let (cat, mut job_ids) = (index(), [0u8; PARTY_SIZE]);
        for (role, id) in jobs.into_iter().enumerate() {
            let idx = CampIndex::find(&cat.champ_by_id, id).ok_or(LegendCampError::InvalidTeam)?;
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
            let c = &cat.champs[usize::from(c_idx)];
            if has_biome_win {
                party.gain_scroll_idx(c.starter);
            }
            if i == leader {
                party.push_summon_idx(i, c.signature);
                party.equip_idx(c_idx, c.leader);
            }
        }
        Ok(party)
    }

    #[inline]
    fn push_summon_idx(&mut self, owner: usize, s_idx: u8) {
        let m = &index().summons[usize::from(s_idx)];
        let slot = self.summons[owner].len();
        self.summons[owner].push(m.id);
        if slot < 4 {
            self.summon_codes[owner][slot] = m.code;
        }
        self.summon_unit_mask |= 1u32 << m.unit_idx;
    }

    #[inline]
    fn gain_scroll_idx(&mut self, s_idx: u8) -> Id {
        self.add_scroll_idx(s_idx);
        self.rotate_scroll_idx(s_idx);
        index().spells[usize::from(s_idx)].id
    }

    #[inline]
    pub(super) fn level(&self) -> u8 {
        self.level
    }
    pub(super) fn add_battle_scroll(&mut self, id: Id) -> bool {
        self.scroll_ids.contains(&None) && {
            self.gain_scroll_idx(
                CampIndex::find(&index().spell_by_id, id).expect("catalog scroll"),
            );
            true
        }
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

    /// Branch evaluation replaces future party randomness without touching
    /// the already realized inventory or progress.
    pub(super) fn resample_rng(&mut self, seed: u64) {
        self.rng = Pcg32::new(seed);
    }
    #[inline]
    pub fn scrolls(&self) -> &[Option<Id>; SCROLL_SLOTS] {
        &self.scrolls
    }
    #[inline]
    pub(super) fn scroll_ids(&self) -> &[Option<u8>; SCROLL_SLOTS] {
        &self.scroll_ids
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

    pub(super) fn opening_summons(
        &self,
        rng: &mut Pcg32,
    ) -> ([(usize, usize, Id); PARTY_SIZE], usize) {
        let (mut gained, captain) = ([(0, 0, ""); PARTY_SIZE], self.jobs[self.leader]);
        if !matches!(captain, "BASTION_JOB" | "ORACLE_JOB") {
            return (gained, 0);
        }
        let cat = index();
        let honor = cat
            .summons
            .iter()
            .find(|s| s.id == "SKILL_RESCUE")
            .unwrap()
            .unit_idx;
        let (mut glen, mut pool) = (0, [0usize; 32]);
        for owner in 0..PARTY_SIZE {
            let mut len = 0;
            for (idx, s) in cat.summons.iter().enumerate() {
                let ok = s.draftable
                    && usize::from(s.role) == owner
                    && if captain == "BASTION_JOB" {
                        owner != self.leader && s.unit_idx == honor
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
                gained[glen] = (owner, idx, cat.summons[idx].id);
                glen += 1;
            }
        }
        (gained, glen)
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
        let (cat, mut pool, mut len, held) = (index(), [0u8; 96], 0, self.held_scroll_mask());
        for (c_idx, champ) in cat.champs.iter().enumerate() {
            if self.job_ids.contains(&(c_idx as u8)) {
                continue;
            }
            for &s in &champ.pool {
                if cat.spells[usize::from(s)].power == 5 && (held & (1u128 << s)) == 0 {
                    pool[len] = s;
                    len += 1;
                }
            }
        }
        let _ = self.apply_scroll_pool_upgrades(&mut pool, &mut len);
        prefer_slice(&mut pool, &mut len, |&s| {
            !self.scroll_rotation[usize::from(cat.spells[usize::from(s)].power) - 1].contains(s)
        });
        (len != 0).then(|| {
            let chosen = pool[pick(rng, len)];
            self.add_scroll_idx(chosen);
            if rotate {
                self.rotate_scroll_idx(chosen);
            }
            cat.spells[usize::from(chosen)].id
        })
    }

    pub(super) fn copy_scroll(&mut self, id: Id) -> Option<usize> {
        let slot = self.scroll_ids.iter().position(Option::is_none)?;
        self.gain_scroll_idx(CampIndex::find(&index().spell_by_id, id).expect("catalog scroll"));
        Some(slot)
    }

    pub(super) fn sleight_of_hand(&mut self, battle: &mut super::LegendBattle) {
        let valid = self.scrolls.iter().enumerate().fold(0u32, |m, (s, id)| {
            m | (u32::from(id.is_some_and(|id| battle.can_cast_scroll(id))) << s)
        });
        if valid == 0 {
            return;
        }
        let slot = crate::BitIndexes(valid)
            .nth(pick(battle.battle_rng_mut(), valid.count_ones() as usize))
            .unwrap();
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
        let empty = self.scroll_ids.iter().filter(|s| s.is_none()).count();
        battle.cast_summon_with_inventory(action, Some(self))?;
        let (count, power) = battle.take_skill_scrolls();
        let mut excluded = 0u128;
        for _ in 0..empty.min(usize::from(count)) {
            let Some(drawn) = self.draw_scroll_idx(power, excluded) else {
                break;
            };
            let id = self.gain_scroll_idx(drawn);
            excluded |= 1u128 << drawn;
            battle.on_scroll_gained(id);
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
            let (cat, mut added, mut len) = (index(), [""; 16], 0);
            for id in queued {
                if !self.scroll_ids.contains(&None) {
                    break;
                }
                self.gain_scroll_idx(
                    CampIndex::find(&cat.spell_by_id, id).expect("catalog scroll"),
                );
                if len < added.len() {
                    added[len] = id;
                    len += 1;
                }
            }
            if len == 0 {
                return;
            }
            for &id in &added[..len] {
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
        let (spell, spell_idx) = (
            self.scrolls[slot].expect("scroll"),
            self.scroll_ids[slot].expect("scroll"),
        );
        if chained && !battle.can_cast_scroll(spell) {
            return;
        }
        (self.scrolls[slot], self.scroll_ids[slot]) = (None, None);
        let rewards = battle.cast_scroll(spell);
        let (cat, mut gained, mut glen) = (index(), [""; 16], 0usize);
        let mut push = |id: Id| {
            if glen < gained.len() {
                gained[glen] = id;
                glen += 1;
            }
        };
        match spell {
            "SPELL_EUREKA" => {
                let mut drawn_slots = [None; SCROLL_SLOTS];
                for (i, g) in drawn_slots.iter_mut().enumerate() {
                    if self.scroll_ids[i].is_some() {
                        continue;
                    }
                    let Some(d) = self.draw_scroll_idx(3, 1u128 << spell_idx) else {
                        break;
                    };
                    push(self.gain_scroll_idx(d));
                    *g = Some(self.scroll_slot_generations[i]);
                }
                for (i, g) in drawn_slots.into_iter().enumerate() {
                    if g == Some(self.scroll_slot_generations[i])
                        && self.scrolls[i].is_some_and(|id| battle.can_cast_scroll(id))
                    {
                        self.resolve_battle_scroll(battle, i, true);
                    }
                }
            }
            "SPELL_INNER_FIRE" | "SPELL_HUNT" => {
                for i in 0..SCROLL_SLOTS {
                    if self.scrolls[i] == Some(spell) {
                        self.resolve_battle_scroll(battle, i, true);
                    }
                }
            }
            _ => {}
        }
        if let Some(id) = rewards.fixed_scroll {
            push(self.gain_scroll_idx(CampIndex::find(&cat.spell_by_id, id).expect("scroll")));
        }
        if let Some(pw) = rewards.power
            && let Some(d) = self.draw_scroll_idx(pw, 1u128 << spell_idx)
        {
            push(self.gain_scroll_idx(d));
        }
        let spw = usize::from(cat.spells[usize::from(spell_idx)].power);
        for _ in 0..rewards.flow {
            if !self.scroll_ids.contains(&None) {
                break;
            }
            let Some(d) = self.draw_scroll_idx(spw, 0) else {
                break;
            };
            push(self.gain_scroll_idx(d));
        }
        for &id in &gained[..glen] {
            battle.on_scroll_gained(id);
        }
        self.drain_upgrade_scrolls(battle);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(in crate::legend) fn equip_for_fixture(&mut self, owner: Id, id: Id) {
        let cat = index();
        self.equip_idx(
            CampIndex::find(&cat.champ_by_id, owner).expect("champ"),
            CampIndex::find(&cat.passive_by_id, id).expect("passive"),
        );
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
        self.scroll_ids =
            slots.map(|o| o.map(|id| CampIndex::find(&cat.spell_by_id, id).expect("scroll")));
    }
    #[cfg(test)]
    pub(super) fn add_summon_for_fixture(&mut self, owner: usize, id: Id) {
        self.push_summon_idx(
            owner,
            CampIndex::find(&index().summon_by_id, id).expect("summon"),
        );
    }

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
        (self.camp_open, self.scroll_available, self.summon_available) =
            (true, true, region_cleared);
        Ok(())
    }

    /// Replace the constructor's signature summon with the reported inventory.
    /// Battle slots can have gaps; keep their exact indices in the observation.
    pub(super) fn set_live_summons(
        &mut self,
        codes: [[i16; 4]; PARTY_SIZE],
        temporary: u16,
    ) -> Option<()> {
        self.summon_unit_mask = 0;
        for (role, slots) in codes.iter().enumerate() {
            self.summons[role].clear();
            for (slot, &code) in slots.iter().enumerate() {
                let transient = temporary & (1 << (role * 4 + slot)) != 0;
                self.summon_codes[role][slot] = if transient { 0 } else { code };
                if code != 0 && !transient {
                    let idx = usize::try_from(code).ok()?.checked_sub(1)?;
                    let skill = index().summons.get(idx)?;
                    self.summons[role].push(skill.id);
                    self.summon_unit_mask |= 1 << skill.unit_idx;
                }
            }
        }
        Some(())
    }

    pub(super) fn set_live_level(&mut self, level: u8) {
        self.level = level;
        self.drafted_level = level;
    }

    /// Install the summon codes and equipped pairs a live client reported.
    ///
    /// Both are taken as the **codes the observation itself carries**, not as catalog
    /// indices: that is what a client can read off the party card without a reverse
    /// lookup, and it removes a class of off-by-one where a client maps a code to an
    /// index with the wrong table (`party.jobs` uses champion catalog indices, while
    /// the observation's party block uses `champion_code` values, and the two are not
    /// the same numbering).
    ///
    /// The party block of the 448-field observation reads `summon_codes` at +8..20 and
    /// the `(owner code, passive code)` pairs at +20..34. Out-of-range pairs are
    /// dropped rather than written, and the count is the number installed.
    pub(in crate::legend) fn set_live_visible(
        &mut self,
        summon_codes: [[i16; 4]; PARTY_SIZE],
        equipped_codes: &[(i16, i16)],
        scroll_codes: [i16; SCROLL_SLOTS],
    ) -> Option<()> {
        self.set_live_summons(summon_codes, 0)?;
        // Scroll slots, addressed by the observation's own codes. `0` means "no
        // scroll", which is the fourth slot's normal state, so a zero is skipped
        // rather than looked up.
        for (slot, &code) in scroll_codes.iter().enumerate() {
            if code == 0 {
                self.scroll_ids[slot] = None;
                self.scrolls[slot] = None;
                self.scroll_slot_generations[slot] = 0;
                continue;
            }
            let cat = index();
            let Some(spell) = cat.spells.iter().position(|s| s.code == code) else {
                continue;
            };
            self.scroll_ids[slot] = Some(spell as u8);
            self.scrolls[slot] = Some(cat.spells[spell].id);
        }
        let capped = equipped_codes.len().min(MAX_EQUIPPED);
        // `write_observation` resolves each stored pair through the catalogs, so a code
        // that names no entry is skipped here instead of producing a 0 in the middle of
        // a valid pair.
        let (cat, mut written) = (index(), 0usize);
        for &(owner_code, passive_code) in equipped_codes.iter().take(capped) {
            let Some(owner) = cat.champs.iter().position(|c| c.code == owner_code) else {
                continue;
            };
            let Some(passive) = cat.passives.iter().position(|p| p.code == passive_code) else {
                continue;
            };
            // Do not call equip_idx: replacements and scroll conversions already
            // happened in the game before it captured this inventory.
            self.equipped[written] = LegendUpgrade {
                owner: cat.champs[owner].id,
                id: cat.passives[passive].id,
            };
            self.equipped_owners[written] = owner as u8;
            self.equipped_ids[written] = passive as u8;
            written += 1;
        }
        self.equipped_len = written as u8;
        Some(())
    }

    #[inline]
    pub(super) fn write_observation(&self, obs: &mut [i16]) {
        let cat = index();
        for (s, &id) in obs[..PARTY_SIZE].iter_mut().zip(&self.job_ids) {
            *s = cat.champs[usize::from(id)].code;
        }
        obs[3] = self.leader as i16 + 1;
        for i in 0..SCROLL_SLOTS {
            obs[4 + i] = self.scroll_ids[i].map_or(0, |s| cat.spells[usize::from(s)].code);
        }
        for i in 0..PARTY_SIZE {
            obs[8 + i * 4..12 + i * 4].copy_from_slice(&self.summon_codes[i]);
        }
        for i in 0..usize::from(self.equipped_len).min(7) {
            obs[20 + i * 2] = cat.champs[usize::from(self.equipped_owners[i])].code;
            obs[21 + i * 2] = cat.passives[usize::from(self.equipped_ids[i])].code;
        }
        let offer = &mut obs[34..42];
        match &self.reward {
            None => {}
            Some(LegendReward::Scrolls(sides)) => {
                offer[0] = 1;
                for (row, g) in offer[2..6].chunks_exact_mut(2).zip(sides) {
                    for (s, id) in row.iter_mut().zip(g) {
                        *s = CampIndex::find(&cat.spell_by_id, id)
                            .map_or(0, |i| cat.spells[usize::from(i)].code);
                    }
                }
            }
            Some(LegendReward::Summons { owner, offers }) => {
                (offer[0], offer[1]) = (2, *owner as i16 + 1);
                for (s, id) in offer[2..].iter_mut().zip(offers) {
                    *s = summon_code(id);
                }
            }
            Some(LegendReward::Upgrades(offers)) => {
                offer[0] = 3;
                for (row, u) in offer[2..].chunks_exact_mut(2).zip(offers) {
                    row[0] = CampIndex::find(&cat.champ_by_id, u.owner)
                        .map_or(0, |c| cat.champs[usize::from(c)].code);
                    row[1] = CampIndex::find(&cat.passive_by_id, u.id)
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
        let Some(group) = offers.get(side).filter(|g| !g.is_empty()) else {
            return false;
        };
        let occ = self
            .scroll_ids
            .iter()
            .enumerate()
            .fold(0u8, |m, (i, s)| m | (u8::from(s.is_some()) << i));
        let excess = (group.len() + occ.count_ones() as usize).saturating_sub(SCROLL_SLOTS);
        replace & !occ == 0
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
        let (cat, mut excluded) = (index(), 0u128);
        let offers = levels.map(|powers| {
            powers
                .iter()
                .filter_map(|&pw| {
                    let c = self.draw_scroll_idx(pw, excluded)?;
                    excluded |= 1u128 << c;
                    self.rotate_scroll_idx(c);
                    Some(cat.spells[usize::from(c)].id)
                })
                .collect()
        });
        Ok(self.reward.insert(LegendReward::Scrolls(offers)))
    }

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
            let (cat, mut ret, mut rlen) = (index(), [0u8; 4], 0);
            for (i, &id) in offers[side].iter().enumerate() {
                if drop & (1 << i) == 0 {
                    ret[rlen] = CampIndex::find(&cat.spell_by_id, id).expect("scroll");
                    rlen += 1;
                }
            }
            for i in 0..SCROLL_SLOTS {
                if replace & (1 << i) != 0 {
                    (self.scrolls[i], self.scroll_ids[i]) = (None, None);
                }
            }
            for &s in &ret[..rlen] {
                self.add_scroll_idx(s);
            }
        } else if replace | drop != 0 {
            return Err(LegendCampError::InvalidChoice);
        }
        (self.reward, self.scroll_available) = (None, false);
        Ok(())
    }

    pub fn open_summons(&mut self) -> Result<&LegendReward, LegendCampError> {
        self.check_open(self.summon_available)?;
        let min = self.summons.iter().map(Vec::len).min().unwrap();
        let (mut cand, mut clen) = ([0usize; PARTY_SIZE], 0);
        for i in (0..PARTY_SIZE).filter(|&i| self.summons[i].len() == min) {
            cand[clen] = i;
            clen += 1;
        }
        let owner = if clen == PARTY_SIZE {
            self.leader
        } else {
            cand[pick(&mut self.rng, clen)]
        };
        let (cat, mut pool, mut len, mut unused) = (index(), [0u8; 40], 0, 0u32);
        for (i, s) in cat.summons.iter().enumerate() {
            if usize::from(s.role) == owner && s.draftable {
                pool[len] = i as u8;
                len += 1;
                let bit = 1u32 << s.unit_idx;
                if (self.summon_unit_mask & bit) == 0 {
                    unused |= bit;
                }
            }
        }
        if unused.count_ones() as usize >= PARTY_SIZE {
            retain_slice(&mut pool, &mut len, |&i| {
                (self.summon_unit_mask & (1u32 << cat.summons[usize::from(i)].unit_idx)) == 0
            });
        }
        let mut offers = Vec::with_capacity(PARTY_SIZE);
        for _ in 0..PARTY_SIZE {
            let pos = pick(&mut self.rng, len);
            let chosen = &cat.summons[usize::from(pool[pos])];
            offers.push(chosen.id);
            let had = len;
            prefer_slice(&mut pool, &mut len, |&i| {
                cat.summons[usize::from(i)].unit_idx != chosen.unit_idx
            });
            if len == had {
                pool.copy_within(pos + 1..len, pos);
                len -= 1;
            }
        }
        Ok(self.reward.insert(LegendReward::Summons { owner, offers }))
    }

    pub fn choose_summon(&mut self, slot_idx: usize) -> Result<(), LegendCampError> {
        let Some(LegendReward::Summons { owner, offers }) = &self.reward else {
            return Err(LegendCampError::RewardUnavailable);
        };
        let (owner, id) = (
            *owner,
            *offers.get(slot_idx).ok_or(LegendCampError::InvalidChoice)?,
        );
        self.push_summon_idx(
            owner,
            CampIndex::find(&index().summon_by_id, id).expect("summon"),
        );
        (self.reward, self.summon_available) = (None, false);
        Ok(())
    }

    pub(crate) fn open_upgrades(
        &mut self,
        global_rng: &mut Pcg32,
    ) -> Result<&LegendReward, LegendCampError> {
        self.check_open(self.drafted_level < self.level)?;
        let (cat, level) = (index(), self.drafted_level + 1);
        let eq_rem = self.equipped_ids[..usize::from(self.equipped_len)]
            .iter()
            .fold(0u128, |m, &p| m | cat.passives[usize::from(p)].remove_mask);
        let (mut pools, mut plens) = ([[0u8; 20]; PARTY_SIZE], [0usize; PARTY_SIZE]);
        for role in 0..PARTY_SIZE {
            for &pid in &cat.champs[usize::from(self.job_ids[role])].upgrades {
                if self.eligible_idx(pid, eq_rem) {
                    pools[role][plens[role]] = pid;
                    plens[role] += 1;
                }
            }
        }
        let (mut offers, mut chosen_mask, mut high) = (Vec::with_capacity(PARTY_SIZE), 0u8, 0usize);
        let quota = match level {
            5 => 1,
            6..=7 => 2,
            _ => 0,
        };
        for _ in 0..PARTY_SIZE {
            let (mut owners, mut olen) = ([0usize; PARTY_SIZE], 0);
            for pass in 0..2 {
                for (i, &pl) in plens.iter().enumerate() {
                    if pl != 0 && (pass == 1 || (chosen_mask & (1 << i)) == 0) {
                        owners[olen] = i;
                        olen += 1;
                    }
                }
                if olen != 0 {
                    break;
                }
            }
            if olen == 0 {
                break;
            }
            let owner = owners[pick(&mut self.rng, olen)];
            let (mut choices, mut clen) = (pools[owner], plens[owner]);
            prefer_slice(&mut choices, &mut clen, |&pid| {
                let p = &cat.passives[usize::from(pid)];
                (p.min == 0 || level >= p.min) && (p.max == 0 || level <= p.max)
            });
            prefer_slice(&mut choices, &mut clen, |&pid| {
                !self.upgrade_rotation.contains(pid)
            });
            if level >= 5 {
                prefer_slice(&mut choices, &mut clen, |&pid| {
                    (cat.passives[usize::from(pid)].min >= 5) == (high < quota)
                });
            }
            let pid = choices[pick(&mut self.rng, clen)];
            let pl = plens[owner];
            if let Some(pos) = pools[owner][..pl].iter().position(|&x| x == pid) {
                pools[owner].copy_within(pos + 1..pl, pos);
                plens[owner] -= 1;
            }
            high += usize::from(cat.passives[usize::from(pid)].min >= 5);
            chosen_mask |= 1 << owner;
            offers.push(LegendUpgrade {
                owner: self.jobs[owner],
                id: cat.passives[usize::from(pid)].id,
            });
        }
        for i in (1..offers.len()).rev() {
            offers.swap(i, global_rng.next() as usize % (i + 1));
        }
        for o in &offers {
            self.upgrade_rotation.push(
                UPGRADE_MEMORY,
                CampIndex::find(&cat.passive_by_id, o.id).expect("passive"),
            );
        }
        Ok(self.reward.insert(LegendReward::Upgrades(offers)))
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
        let p_idx = CampIndex::find(&cat.passive_by_id, choice.id).expect("passive");
        self.equip_idx(
            CampIndex::find(&cat.champ_by_id, choice.owner).expect("champ"),
            p_idx,
        );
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

    #[inline]
    fn held_scroll_mask(&self) -> u128 {
        self.scroll_ids
            .into_iter()
            .flatten()
            .fold(0u128, |m, s| m | (1u128 << s))
    }

    #[inline]
    fn add_scroll_idx(&mut self, s_idx: u8) {
        let slot = self
            .scroll_ids
            .iter()
            .position(Option::is_none)
            .expect("scroll slot");
        let m = &index().spells[usize::from(s_idx)];
        (self.scrolls[slot], self.scroll_ids[slot]) = (Some(m.id), Some(s_idx));
        self.scroll_slot_generations[slot] = self.scroll_slot_generations[slot].wrapping_add(1);
        if m.once {
            self.hidden |= 1u128 << s_idx;
        }
    }

    #[inline]
    fn rotate_scroll_idx(&mut self, s_idx: u8) {
        let i = usize::from(index().spells[usize::from(s_idx)].power) - 1;
        self.scroll_rotation[i].push(SCROLL_MEMORY[i], s_idx);
    }

    fn draw_scroll_idx(&mut self, power: usize, excluded_mask: u128) -> Option<u8> {
        let (cat, mut pool, mut len, mut seen) = (index(), [0u8; 96], 0, 0u128);
        for s in self
            .job_ids
            .iter()
            .flat_map(|&c| cat.champs[usize::from(c)].pool.iter().copied())
            .chain(cat.common.iter().map(|&(s, _)| s))
        {
            let bit = 1u128 << s;
            if (seen & bit) == 0 {
                seen |= bit;
                pool[len] = s;
                len += 1;
            }
        }
        let pref = self.apply_scroll_pool_upgrades(&mut pool, &mut len);
        let (forbid, pw) = (excluded_mask | self.hidden, power as u8);
        retain_slice(&mut pool, &mut len, |&s| {
            cat.spells[usize::from(s)].power == pw && (forbid & (1u128 << s)) == 0
        });
        let held = self.held_scroll_mask();
        prefer_slice(&mut pool, &mut len, |&s| (held & (1u128 << s)) == 0);
        prefer_slice(&mut pool, &mut len, |&s| {
            !self.scroll_rotation[power - 1].contains(s)
        });
        let mut weights = [1.0f32; 96];
        for i in 0..len {
            if (pref & (1u128 << pool[i])) != 0 {
                weights[i] = 2.0;
            }
        }
        self.rng.weighted_index(&weights[..len]).map(|p| pool[p])
    }

    fn apply_scroll_pool_upgrades(&self, pool: &mut [u8; 96], len: &mut usize) -> u128 {
        let (cat, mut pref) = (index(), 0u128);
        let mut in_pool = pool[..*len].iter().fold(0u128, |m, &s| m | (1u128 << s));
        for &pid in &self.equipped_ids[..usize::from(self.equipped_len)] {
            let p = &cat.passives[usize::from(pid)];
            if p.remove_mask != 0 {
                retain_slice(pool, len, |&s| (p.remove_mask & (1u128 << s)) == 0);
                in_pool &= !p.remove_mask;
            }
            for &s in &p.add {
                if (in_pool & (1u128 << s)) == 0 {
                    in_pool |= 1u128 << s;
                    pool[*len] = s;
                    *len += 1;
                }
            }
            if let Some(&first) = p.add.first() {
                pref |= 1u128 << first;
            }
        }
        pref
    }

    #[inline]
    fn eligible_idx(&self, pid: u8, eq_remove_mask: u128) -> bool {
        let (d, eq) = (
            &index().passives[usize::from(pid)],
            &self.equipped_ids[..usize::from(self.equipped_len)],
        );
        !eq.contains(&pid)
            && d.requires.iter().all(|r| eq.contains(r))
            && d.pair_champ.is_none_or(|p| self.job_ids.contains(&p))
            && (eq_remove_mask & d.remove_mask) == 0
    }

    fn equip_idx(&mut self, owner_idx: u8, pid: u8) {
        let (cat, pos) = (index(), usize::from(self.equipped_len));
        let d = &cat.passives[usize::from(pid)];
        self.equipped[pos] = LegendUpgrade {
            owner: cat.champs[usize::from(owner_idx)].id,
            id: d.id,
        };
        (self.equipped_ids[pos], self.equipped_owners[pos]) = (pid, owner_idx);
        self.equipped_len += 1;
        if !d.add.is_empty() {
            for slot in 0..SCROLL_SLOTS {
                if let Some(s) = self.scroll_ids[slot]
                    && let Some(rp) = d.remove.iter().position(|&r| r == s)
                {
                    let next = d.add[rp % d.add.len()];
                    (self.scroll_ids[slot], self.scrolls[slot]) =
                        (Some(next), Some(cat.spells[usize::from(next)].id));
                }
            }
        }
        if let (Some(old), Some(new)) = (d.replace, d.replacement) {
            let new_id = cat.passives[usize::from(new)].id;
            for i in 0..usize::from(self.equipped_len) {
                if self.equipped_ids[i] == old {
                    (self.equipped_ids[i], self.equipped[i].id) = (new, new_id);
                }
            }
        }
    }
}

#[inline]
fn retain_slice<T: Copy>(buf: &mut [T], len: &mut usize, keep: impl Fn(&T) -> bool) {
    let mut w = 0;
    for r in 0..*len {
        if keep(&buf[r]) {
            buf[w] = buf[r];
            w += 1;
        }
    }
    *len = w;
}

#[inline]
fn prefer_slice<T: Copy>(buf: &mut [T], len: &mut usize, keep: impl Fn(&T) -> bool) {
    if buf[..*len].iter().any(&keep) {
        retain_slice(buf, len, keep);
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

    fn inventory(p: &LegendParty) -> Value {
        json!([
            p.scrolls,
            p.equipped()
                .iter()
                .map(|u| [u.owner, u.id])
                .collect::<Vec<_>>(),
            p.summons
        ])
    }

    #[test]
    fn godot_full_unlock_camp_replay() {
        let (mut party, mut global, mut seed, mut level, mut rows) =
            (None::<LegendParty>, Pcg32::new(0), 0, 0u8, 0);
        for line in include_str!("../../tests/legend-camp-oracle.jsonl").lines() {
            let row: Vec<Value> = serde_json::from_str(line).unwrap();
            let kind = row[0].as_str().unwrap();
            if kind == "start" {
                if let Some(p) = &mut party {
                    p.leave().unwrap();
                }
                (seed, level) = (row[1].as_u64().unwrap(), 0);
                global = Pcg32::new(seed);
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
            let p = party.as_mut().unwrap();
            if matches!(kind, "scroll" | "upgrade") {
                let next = row[1].as_u64().unwrap() as u8;
                if next != level {
                    if level != 0 {
                        p.leave().unwrap();
                    }
                    level = next;
                    p.enter_camp(level, [2, 4, 6].contains(&level)).unwrap();
                }
            }
            let ctx = format!("seed {seed}, level {level}, {kind}");
            match kind {
                "start" => {}
                "scroll" => {
                    let LegendReward::Scrolls(g) = p.open_scrolls().unwrap() else {
                        unreachable!()
                    };
                    assert_eq!(json!(g), row[2], "{ctx}");
                    p.choose_scrolls(
                        usize::try_from(row[3].as_i64().unwrap()).ok(),
                        row[4].as_u64().unwrap() as u8,
                        row[5].as_u64().unwrap() as u8,
                    )
                    .unwrap();
                }
                "upgrade" => {
                    let LegendReward::Upgrades(o) = p.open_upgrades(&mut global).unwrap() else {
                        unreachable!()
                    };
                    assert_eq!(
                        json!(o.iter().map(|u| [u.owner, u.id]).collect::<Vec<_>>()),
                        row[2],
                        "{ctx}"
                    );
                    p.choose_upgrade(row[3].as_str().unwrap()).unwrap();
                }
                "summon" => {
                    let LegendReward::Summons { owner, offers } = p.open_summons().unwrap() else {
                        unreachable!()
                    };
                    assert_eq!(
                        (json!(*owner), json!(offers)),
                        (row[1].clone(), row[2].clone()),
                        "{ctx}"
                    );
                    p.choose_summon(row[3].as_u64().unwrap() as usize).unwrap();
                }
                _ => unreachable!(),
            }
            let mut exp = row.last().unwrap().clone();
            exp[0]
                .as_array_mut()
                .unwrap()
                .resize(SCROLL_SLOTS, Value::Null);
            assert_eq!(inventory(p), exp, "{ctx}");
            rows += 1;
        }
        party.unwrap().leave().unwrap();
        assert_eq!(rows, 2125);
    }

    #[test]
    fn failed_reward_actions_preserve_state_and_draw_order() {
        let mut p =
            LegendParty::new(74, ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"], 0, true).unwrap();
        assert_eq!(p.open_scrolls(), Err(LegendCampError::RewardUnavailable));
        p.enter_camp(3, true).unwrap();
        assert_eq!(p.leave(), Err(LegendCampError::RewardPending));
        let mut ctrl = p.clone();
        assert_eq!(p.open_scrolls(), ctrl.open_scrolls());
        let (state, reward) = (inventory(&p), p.reward().cloned());
        assert_eq!(p.open_summons(), Err(LegendCampError::RewardPending));
        assert_eq!(
            p.choose_scrolls(Some(99), 0, 0),
            Err(LegendCampError::InvalidChoice)
        );
        assert_eq!(
            p.choose_scrolls(Some(0), 8, 0),
            Err(LegendCampError::InvalidChoice)
        );
        assert_eq!((inventory(&p), p.reward()), (state, reward.as_ref()));
        p.choose_scrolls(None, 0, 0).unwrap();
        ctrl.choose_scrolls(None, 0, 0).unwrap();
        assert_eq!(p.open_summons(), ctrl.open_summons());
    }
}
