//! Framework for the 216 selectable camp upgrades.
mod knight_bombard_tyrant;
mod knight_templar_bastion;
mod mage_acolyte_druid;
mod mage_oracle_sorcerer;
#[cfg(test)]
mod p1;
mod rogue_butcher_hunter;
mod rogue_gladiator_architect;

use super::LegendBattle;
use super::battle::Job;
pub(super) use super::camp;
use crate::TILE_COUNT;
use serde::Deserialize;
use std::sync::OnceLock;

const PARTY_SIZE: usize = 3;
pub(in crate::legend) const MAX_EQUIPPED_UPGRADES: usize = 16;
const MAX_EVENT_DEPTH: u8 = 8;

pub(in crate::legend) const EVT_BATTLE_START: u32 = 1 << 0;
pub(in crate::legend) const EVT_TURN_START: u32 = 1 << 1;
pub(in crate::legend) const EVT_TURN_END: u32 = 1 << 2;
pub(in crate::legend) const EVT_PRE_MINION_SPAWN: u32 = 1 << 3;
pub(in crate::legend) const EVT_MINION_WAVE: u32 = 1 << 4;
pub(in crate::legend) const EVT_SPELL_CAST: u32 = 1 << 5;
pub(in crate::legend) const EVT_SPELL_GAIN: u32 = 1 << 6;
pub(in crate::legend) const EVT_SKILL_EXECUTION: u32 = 1 << 7;
pub(in crate::legend) const EVT_DAMAGE: u32 = 1 << 8;
pub(in crate::legend) const EVT_DEATH: u32 = 1 << 9;
pub(in crate::legend) const EVT_MINION_AGGREGATE: u32 = 1 << 10;
pub(in crate::legend) const EVT_HEAL_BATCH: u32 = 1 << 11;
pub(in crate::legend) const EVT_MODIFIER_BATCH: u32 = 1 << 12;
pub(in crate::legend) const EVT_BATTLE_END: u32 = 1 << 13;
pub(in crate::legend) const EVT_ENEMY_SPAWN: u32 = 1 << 14;
pub(in crate::legend) const EVT_UNIT_EXECUTION: u32 = 1 << 15;
pub(in crate::legend) const EVT_HEAL: u32 = 1 << 16;
pub(in crate::legend) const EVT_MODIFIER_CHANGE: u32 = 1 << 17;
pub(in crate::legend) const EVT_OBSTACLE_DESTRUCTION: u32 = 1 << 18;
pub(in crate::legend) const EVT_REVIVAL: u32 = 1 << 19;
const EVT_ALL: u32 = (1 << 20) - 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct UpgradeEntry {
    pub(super) owner: u8,
    pub(super) meta_idx: u8,
}

impl UpgradeEntry {
    #[inline(always)]
    pub(super) fn id(self) -> &'static str {
        catalog().entries[usize::from(self.meta_idx)].id
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct UpgradeSet {
    entries: [UpgradeEntry; MAX_EQUIPPED_UPGRADES],
    len: u8,
    event_mask: u32,
    has_intercept: bool,
    has_stats: bool,
    has_abilities: bool,
    basic_skill_override: [Option<(&'static str, &'static str)>; PARTY_SIZE],
}

impl Default for UpgradeSet {
    fn default() -> Self {
        Self {
            entries: [UpgradeEntry::default(); MAX_EQUIPPED_UPGRADES],
            len: 0,
            event_mask: 0,
            has_intercept: false,
            has_stats: false,
            has_abilities: false,
            basic_skill_override: [None; PARTY_SIZE],
        }
    }
}

impl UpgradeSet {
    pub(super) fn from_party(party: &super::LegendParty) -> Self {
        let jobs = party.jobs();
        let cat = catalog();
        let mut set = Self::default();
        for upgrade in party.equipped() {
            let Some(meta_idx) = cat.index_of(upgrade.id) else {
                continue;
            };
            let Some(owner) = jobs.iter().position(|job| *job == upgrade.owner) else {
                continue;
            };
            let len = usize::from(set.len);
            if len >= MAX_EQUIPPED_UPGRADES {
                break;
            }
            let meta = &cat.entries[usize::from(meta_idx)];
            set.entries[len] = UpgradeEntry {
                owner: owner as u8,
                meta_idx,
            };
            set.len += 1;
            set.event_mask |= meta.event_mask;
            set.has_intercept |= meta.has_intercept;
            set.has_stats |= meta.has_stats;
            set.has_abilities |= meta.has_abilities;
            if set.basic_skill_override[owner].is_none()
                && let Some(skill_id) = meta.skill_replacement
            {
                set.basic_skill_override[owner] = Some((meta.id, skill_id));
            }
        }
        set
    }

    #[inline(always)]
    pub(super) fn entries(&self) -> &[UpgradeEntry] {
        &self.entries[..usize::from(self.len)]
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(in crate::legend) fn wants(&self, event_bit: u32) -> bool {
        (self.event_mask & event_bit) != 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::legend) struct UpgradeMemory {
    pub(in crate::legend) scratch: i32,
    pub(in crate::legend) turn_flags: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ModifierTemplate {
    pub(super) modifier: Option<String>,
    pub(super) value: i16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResourceTemplate {
    pub(super) resource: Option<String>,
    pub(super) value: i16,
}

#[derive(Deserialize)]
struct RawNamedVal {
    #[serde(default, alias = "modifier", alias = "resource")]
    kind: Option<String>,
    #[serde(default)]
    value: i16,
}

#[derive(Deserialize)]
struct RawTemplates {
    damage_template_1: Option<u16>,
    damage_template_2: Option<u16>,
    health_template_1: Option<u16>,
    health_template_2: Option<u16>,
    modifier_template_1: Option<RawNamedVal>,
    modifier_template_2: Option<RawNamedVal>,
    resource_template_1: Option<RawNamedVal>,
    resource_template_2: Option<RawNamedVal>,
}

#[allow(dead_code)]
#[derive(Deserialize)]
pub(super) struct UpgradeData {
    pub(super) id: String,
    pub(super) owner: String,
    pub(super) skill_replacement: Option<String>,
    pub(super) spell_1: Option<String>,
    templates: RawTemplates,
}

impl UpgradeData {
    fn damage(&self, slot: usize) -> Option<u16> {
        match slot {
            1 => self.templates.damage_template_1,
            2 => self.templates.damage_template_2,
            _ => None,
        }
    }

    fn health(&self, slot: usize) -> Option<u16> {
        match slot {
            1 => self.templates.health_template_1,
            2 => self.templates.health_template_2,
            _ => None,
        }
    }

    fn modifier(&self, slot: usize) -> Option<ModifierTemplate> {
        let raw = match slot {
            1 => self.templates.modifier_template_1.as_ref(),
            2 => self.templates.modifier_template_2.as_ref(),
            _ => None,
        }?;
        Some(ModifierTemplate {
            modifier: raw.kind.clone(),
            value: raw.value,
        })
    }

    fn resource(&self, slot: usize) -> Option<ResourceTemplate> {
        let raw = match slot {
            1 => self.templates.resource_template_1.as_ref(),
            2 => self.templates.resource_template_2.as_ref(),
            _ => None,
        }?;
        Some(ResourceTemplate {
            resource: raw.kind.clone(),
            value: raw.value,
        })
    }
}

struct UpgradeCatalog {
    entries: Box<[UpgradeMeta]>,
    by_id: Vec<(&'static str, u8)>,
}

impl UpgradeCatalog {
    #[inline]
    fn index_of(&self, id: &str) -> Option<u8> {
        self.by_id
            .binary_search_by_key(&id, |&(k, _)| k)
            .ok()
            .map(|pos| self.by_id[pos].1)
    }

    #[cfg(test)]
    fn values(&self) -> impl Iterator<Item = &UpgradeData> {
        self.entries.iter().map(|m| &m.data)
    }
}

struct UpgradeMeta {
    id: &'static str,
    route: Route,
    skill_replacement: Option<&'static str>,
    parsed_mod: [Option<(Modifier, i16)>; 2],
    event_mask: u32,
    has_intercept: bool,
    has_stats: bool,
    has_abilities: bool,
    data: UpgradeData,
}

fn static_event_mask(id: &str) -> u32 {
    match id {
        "AXE_BOOMERANG"
        | "LAST_RITES"
        | "CONQUEST"
        | "PATHOS"
        | "ICONOCLAST"
        | "BIFOCALS"
        | "CHANT"
        | "COLD_SNAP"
        | "COVER"
        | "EIDETIC_MEMORY"
        | "GALE"
        | "MEDKIT"
        | "NATURES_REBUKE"
        | "ONE_TWO_PUNCH"
        | "STORM_CALL"
        | "TITANIC_STRENGTH"
        | "SPEAKER_OF_THE_FLAME"
        | "DRYAD"
        | "RABBIT_FOOT"
        | "FORGOTTEN_CIPHER"
        | "ABOMINATION"
        | "STYGIAN_SHACKLE"
        | "CARRION_FEEDER"
        | "GLOOM"
        | "OBSIDIAN"
        | "PERFECT_BLACK"
        | "CRUMPLE"
        | "FLAMETONGUE"
        | "SHIELDMASTER"
        | "PROPHECY"
        | "OPTIMIZE"
        | "USURPER"
        | "ENLIGHTENMENT"
        | "DYNAMITE"
        | "DARK_AURA"
        | "SALTED_EARTH"
        | "TOTAL_WAR"
        | "SCRIMSHAW"
        | "FOLK_HERO" => 0,
        "PEARLESCENT_ARMOR" => EVT_TURN_START,
        _ => EVT_ALL,
    }
}

fn static_has_intercept(id: &str) -> bool {
    matches!(
        id,
        "PERFECT_BLACK"
            | "CRUMPLE"
            | "COUNTERSPELL"
            | "FLICKER"
            | "OVERWATCH"
            | "STATIC_DISCHARGE"
            | "SCRIMSHAW"
            | "CONSTITUTION"
    )
}

fn static_has_stats(id: &str) -> bool {
    matches!(
        id,
        "HEAVYWEIGHT"
            | "BRAND"
            | "DRYAD"
            | "RABBIT_FOOT"
            | "DREAMCATCHER"
            | "FORGOTTEN_CIPHER"
            | "TITANIC_STRENGTH"
            | "ABOMINATION"
            | "STYGIAN_SHACKLE"
            | "RELENTLESS"
    )
}

fn static_has_abilities(id: &str) -> bool {
    matches!(
        id,
        "HEAVYWEIGHT"
            | "MUNITIONS_CACHE"
            | "SABOTAGE"
            | "SHORT_FUSE"
            | "DRYAD"
            | "REFORESTATION"
            | "DREAMCATCHER"
            | "FORGOTTEN_CIPHER"
            | "ABOMINATION"
            | "CAMOUFLAGE"
            | "GLOOM"
            | "STYGIAN_SHACKLE"
            | "FIST_WRAPS"
            | "FOLK_HERO"
    )
}

fn compute_route(owner: &str) -> Route {
    match owner {
        "TEMPLAR_JOB" | "BASTION_JOB" => Route::KnightTemplarBastion,
        "BOMBARD_JOB" | "TYRANT_JOB" => Route::KnightBombardTyrant,
        "ACOLYTE_JOB" | "DRUID_JOB" => Route::MageAcolyteDruid,
        "ORACLE_JOB" | "SORCERER_JOB" => Route::MageOracleSorcerer,
        "GLADIATOR_JOB" | "ARCHITECT_JOB" => Route::RogueGladiatorArchitect,
        "BUTCHER_JOB" | "HUNTER_JOB" => Route::RogueButcherHunter,
        _ => Route::KnightTemplarBastion,
    }
}

fn catalog() -> &'static UpgradeCatalog {
    static CATALOG: OnceLock<UpgradeCatalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let raw: Vec<UpgradeData> = serde_json::from_str(include_str!(
            "../../../data/legend-upgrade-catalog-dump.json"
        ))
        .expect("valid embedded upgrade catalogue");
        assert_eq!(raw.len(), 216, "216 selectable camp upgrades");
        let entries: Box<[UpgradeMeta]> = raw
            .into_iter()
            .map(|data| {
                let id: &'static str = Box::leak(data.id.clone().into_boxed_str());
                let skill_replacement = data
                    .skill_replacement
                    .as_deref()
                    .map(|s| Box::leak(s.to_string().into_boxed_str()) as &'static str);
                let parse_m = |raw: Option<&RawNamedVal>| {
                    raw.and_then(|r| Some((Modifier::from_id(r.kind.as_deref()?)?, r.value)))
                };
                let parsed_mod = [
                    parse_m(data.templates.modifier_template_1.as_ref()),
                    parse_m(data.templates.modifier_template_2.as_ref()),
                ];
                let route = compute_route(&data.owner);
                UpgradeMeta {
                    id,
                    route,
                    skill_replacement,
                    parsed_mod,
                    event_mask: static_event_mask(id),
                    has_intercept: static_has_intercept(id),
                    has_stats: static_has_stats(id),
                    has_abilities: static_has_abilities(id),
                    data,
                }
            })
            .collect();
        let mut by_id: Vec<(&'static str, u8)> = entries
            .iter()
            .enumerate()
            .map(|(i, m)| (m.id, i as u8))
            .collect();
        by_id.sort_unstable_by_key(|&(k, _)| k);
        UpgradeCatalog { entries, by_id }
    })
}

pub(super) fn catalog_entry(id: &str) -> Option<&'static UpgradeData> {
    let cat = catalog();
    cat.index_of(id)
        .map(|idx| &cat.entries[usize::from(idx)].data)
}

#[cfg(test)]
fn catalog_ids() -> impl Iterator<Item = &'static str> {
    catalog().entries.iter().map(|m| m.id)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DamageSource {
    Other,
    Scroll(&'static str),
    Bomb,
    Basic(usize),
    Summon(usize),
    Astral(usize),
    Upgrade,
    Modifier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum UpgradeEvent {
    BattleStart,
    TurnStart,
    TurnEnd,
    PreMinionSpawn,
    MinionWave {
        spawned: Vec<usize>,
    },
    SpellCast {
        spell: &'static str,
        power: u16,
        dealt_damage: bool,
        deaths: u16,
        damaged: Vec<usize>,
        astral_hits: u16,
        empty_scroll_slot: bool,
    },
    SpellGain {
        spell: &'static str,
    },
    SkillExecution {
        actor: usize,
        skill: SkillKind,
        from_tile: u8,
        destination: u8,
        path_len: u8,
        dealt_damage: bool,
        deaths: u16,
        dead_units: Vec<usize>,
        moved: Vec<usize>,
        damaged: Vec<usize>,
        astral_deaths: u16,
        minion_deaths: u16,
        friendly_fire: Vec<usize>,
        destroyed_obstacles: u32,
    },
    Damage {
        target: usize,
        raw_amount: u16,
        amount: u16,
        overkill: u16,
        piercing: bool,
        source: Option<usize>,
        cause: DamageSource,
    },
    Death {
        unit: usize,
        cause: DamageSource,
        overkill: u16,
        removed_mark: u16,
    },
    MinionActionAggregate {
        actor: usize,
        deaths: Vec<usize>,
    },
    HealBatch {
        heals: Vec<(usize, u16)>,
    },
    ModifierChangeBatch {
        units: Vec<(usize, Modifier, i16)>,
        source: Option<usize>,
    },
    BattleEnd {
        victory: bool,
    },
    EnemySpawn {
        unit: usize,
    },
    UnitExecution {
        unit: usize,
    },
    Heal {
        target: usize,
        amount: u16,
    },
    ModifierChange {
        unit: usize,
        modifier: Modifier,
        value: i16,
        source: Option<usize>,
    },
    ObstacleDestruction {
        tiles: u32,
    },
    Revival {
        unit: usize,
    },
}

impl UpgradeEvent {
    #[inline(always)]
    pub(super) fn bit(&self) -> u32 {
        match self {
            Self::BattleStart => EVT_BATTLE_START,
            Self::TurnStart => EVT_TURN_START,
            Self::TurnEnd => EVT_TURN_END,
            Self::PreMinionSpawn => EVT_PRE_MINION_SPAWN,
            Self::MinionWave { .. } => EVT_MINION_WAVE,
            Self::SpellCast { .. } => EVT_SPELL_CAST,
            Self::SpellGain { .. } => EVT_SPELL_GAIN,
            Self::SkillExecution { .. } => EVT_SKILL_EXECUTION,
            Self::Damage { .. } => EVT_DAMAGE,
            Self::Death { .. } => EVT_DEATH,
            Self::MinionActionAggregate { .. } => EVT_MINION_AGGREGATE,
            Self::HealBatch { .. } => EVT_HEAL_BATCH,
            Self::ModifierChangeBatch { .. } => EVT_MODIFIER_BATCH,
            Self::BattleEnd { .. } => EVT_BATTLE_END,
            Self::EnemySpawn { .. } => EVT_ENEMY_SPAWN,
            Self::UnitExecution { .. } => EVT_UNIT_EXECUTION,
            Self::Heal { .. } => EVT_HEAL,
            Self::ModifierChange { .. } => EVT_MODIFIER_CHANGE,
            Self::ObstacleDestruction { .. } => EVT_OBSTACLE_DESTRUCTION,
            Self::Revival { .. } => EVT_REVIVAL,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SkillKind {
    Basic(BasicSkill),
    Summon(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BasicSkill {
    pub(super) job: Job,
    pub(super) upgrade: Option<&'static str>,
    pub(super) skill_id: Option<&'static str>,
}

impl BasicSkill {
    pub(super) fn base(job: Job) -> Self {
        Self {
            job,
            upgrade: None,
            skill_id: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Modifier {
    Revenge,
    Mark,
    Protect,
    Haste,
    SpeedUp,
    Fatigue,
    Poison,
    Curse,
    Confuse,
    Rebirth,
    DamageUp,
    DamageDown,
    Activated,
    Lunge,
}

impl Modifier {
    pub(super) fn from_id(id: &str) -> Option<Self> {
        Some(match id {
            "REVENGE" => Self::Revenge,
            "MARK" => Self::Mark,
            "PROTECT" => Self::Protect,
            "HASTE" => Self::Haste,
            "SPEED_UP" => Self::SpeedUp,
            "FATIGUE" => Self::Fatigue,
            "POISON" => Self::Poison,
            "CURSE" => Self::Curse,
            "CONFUSE" => Self::Confuse,
            "REBIRTH" => Self::Rebirth,
            "DAMAGE_UP" => Self::DamageUp,
            "DAMAGE_DOWN" => Self::DamageDown,
            "ACTIVATED" => Self::Activated,
            "LUNGE" => Self::Lunge,
            _ => return None,
        })
    }

    #[allow(dead_code)]
    pub(super) fn is_buff(self) -> bool {
        matches!(
            self,
            Self::Protect
                | Self::Haste
                | Self::SpeedUp
                | Self::Revenge
                | Self::Rebirth
                | Self::DamageUp
        )
    }
}

pub(super) struct UpgradeCtx<'a> {
    battle: &'a mut LegendBattle,
    pub(super) owner: usize,
    id: &'static str,
    meta: &'static UpgradeMeta,
    depth: u8,
    slot: usize,
}

#[allow(dead_code)]
impl<'a> UpgradeCtx<'a> {
    #[inline]
    fn new(battle: &'a mut LegendBattle, entry: UpgradeEntry, depth: u8, slot: usize) -> Self {
        let meta = &catalog().entries[usize::from(entry.meta_idx)];
        Self {
            battle,
            owner: usize::from(entry.owner),
            id: meta.id,
            meta,
            depth,
            slot,
        }
    }

    pub(super) fn id(&self) -> &'static str {
        self.id
    }
    pub(super) fn depth(&self) -> u8 {
        self.depth
    }
    pub(super) fn battle(&self) -> &LegendBattle {
        self.battle
    }
    pub(super) fn battle_mut(&mut self) -> &mut LegendBattle {
        self.battle
    }
    pub(super) fn units(&self) -> &[super::LegendUnit] {
        self.battle.units()
    }
    pub(super) fn unit(&self, index: usize) -> &super::LegendUnit {
        &self.battle.units()[index]
    }
    pub(super) fn unit_mut(&mut self, index: usize) -> &mut super::LegendUnit {
        self.battle.units_mut().get_mut(index).expect("unit index")
    }
    pub(super) fn turn(&self) -> u32 {
        self.battle.turn()
    }
    pub(super) fn action_count(&self) -> i32 {
        self.battle.actions()
    }
    pub(super) fn rng_next(&mut self) -> u32 {
        self.battle.battle_rng_mut().next()
    }
    pub(super) fn rng_bounded(&mut self, len: usize) -> usize {
        if len <= 1 {
            0
        } else {
            self.battle.battle_rng_mut().bounded(len as u32) as usize
        }
    }
    pub(super) fn scratch(&self) -> i32 {
        self.battle.upgrade_memory()[self.slot].scratch
    }
    pub(super) fn set_scratch(&mut self, value: i32) {
        self.battle.upgrade_memory_mut()[self.slot].scratch = value;
    }
    pub(super) fn add_scratch(&mut self, delta: i32) {
        let value = self.scratch().saturating_add(delta);
        self.set_scratch(value);
    }
    pub(super) fn turn_flag(&self, bit: u8) -> bool {
        self.battle.upgrade_memory()[self.slot].turn_flags & (1 << bit) != 0
    }
    pub(super) fn set_turn_flag(&mut self, bit: u8) {
        self.battle.upgrade_memory_mut()[self.slot].turn_flags |= 1 << bit;
    }
    pub(super) fn once_this_turn(&mut self, bit: u8) -> bool {
        if self.turn_flag(bit) {
            false
        } else {
            self.set_turn_flag(bit);
            true
        }
    }
    pub(super) fn has_any_scroll(&self) -> bool {
        self.battle.scroll_inventory().iter().any(Option::is_some)
    }
    pub(super) fn scroll_slots_free(&self) -> usize {
        self.battle
            .scroll_inventory()
            .iter()
            .filter(|slot| slot.is_none())
            .count()
    }
    pub(super) fn gain_scroll_if_room(&mut self, id: &'static str) -> bool {
        if self.battle.scroll_space_available() {
            self.battle.upgrade_queue_scroll(id);
            true
        } else {
            false
        }
    }
    pub(super) fn blocked(&self) -> u32 {
        self.battle.blocked_tiles()
    }
    pub(super) fn occupancy(&self) -> u32 {
        self.units()
            .iter()
            .filter(|u| u.health() != 0)
            .fold(0u32, |m, u| m | (1 << u.tile()))
    }
    pub(super) fn empty_tiles(&self) -> Vec<u8> {
        crate::BitIndexes(((1 << TILE_COUNT) - 1) & !(self.occupancy() | self.blocked()))
            .map(|tile| tile as u8)
            .collect()
    }
    pub(super) fn destroy_obstacles(&mut self, tiles: u32) -> u32 {
        self.battle.upgrade_destroy_obstacles(tiles)
    }
    pub(super) fn add_obstacles(&mut self, tiles: u32) {
        self.battle.upgrade_add_obstacles(tiles);
    }
    pub(super) fn steal_health(&mut self, target: usize, amount: u16) -> u16 {
        self.battle.upgrade_steal_health(target, amount, self.owner)
    }
    pub(super) fn add_bomb_damage(&mut self, amount: u16) {
        self.battle.upgrade_add_bomb_damage(amount);
    }
    pub(super) fn request_piercing(&mut self, piercing: bool) {
        self.battle.upgrade_set_intercept_piercing(piercing);
    }
    pub(super) fn add_execute_threshold(&mut self, index: usize, delta: i16) {
        let bonus = &mut self.unit_mut(index).execute_threshold_bonus;
        *bonus = bonus.saturating_add(delta);
    }
    pub(super) fn cast_scroll_now(&mut self, id: &'static str) {
        self.battle.upgrade_cast_scroll_now(id);
    }
    pub(super) fn channel_soul(&mut self, health: u16) {
        self.battle.upgrade_channel_soul(health);
    }
    pub(super) fn allow_move_again(&mut self, index: usize) -> bool {
        self.battle.upgrade_refresh_skill(index)
    }
    pub(super) fn gain_random_scroll(&mut self, level: u8) {
        self.battle.upgrade_request_random_scroll(level);
    }
    pub(super) fn spell_power(&self, id: &str) -> u16 {
        camp::scroll_power_static(id)
    }
    pub(super) fn level(&self) -> u8 {
        self.battle.upgrade_party_level()
    }
    pub(super) fn summons_for(&self, owner: usize) -> Vec<&'static str> {
        self.battle.upgrade_summons_for(owner)
    }
    pub(super) fn replace_summon_skill(
        &mut self,
        owner: usize,
        used: &'static str,
        new: &'static str,
    ) -> bool {
        self.battle.upgrade_replace_summon(owner, used, new)
    }
    pub(super) fn remove_summon_skill(&mut self, owner: usize, used: &'static str) -> bool {
        self.battle.upgrade_remove_summon(owner, used)
    }
    pub(super) fn enable_execute_death_responses(&mut self) {
        self.battle.upgrade_enable_execute_death_responses();
    }
    pub(super) fn spawn_minion_wave(&mut self) -> Vec<usize> {
        self.battle.spawn_minion_wave()
    }
    pub(super) fn add_player_template_bonus(&mut self, amount: i16) {
        self.battle.upgrade_add_player_template_bonus(amount);
    }
    pub(super) fn cast_party_scroll(&mut self, slot: usize) -> bool {
        self.battle.upgrade_request_scroll_cast(slot)
    }
    pub(super) fn add_level3_scroll_damage(&mut self, amount: u16) {
        self.battle.upgrade_add_level3_scroll_damage(amount);
    }
    pub(super) fn allow_summon_again(&mut self, owner: usize) {
        self.battle.upgrade_refresh_summons(owner);
    }
    pub(super) fn grant_summon_skill(&mut self, owner: usize, id: &'static str) -> bool {
        self.battle.upgrade_add_summon(owner, id)
    }
    pub(super) fn damage_template(&self, slot: usize) -> Option<u16> {
        self.meta.data.damage(slot)
    }
    pub(super) fn health_template(&self, slot: usize) -> Option<u16> {
        self.meta.data.health(slot)
    }
    pub(super) fn mod_template(&self, slot: usize) -> Option<(Modifier, i16)> {
        self.meta.parsed_mod.get(slot.wrapping_sub(1)).copied()?
    }
    pub(super) fn modifier_template(&self, slot: usize) -> Option<ModifierTemplate> {
        self.meta.data.modifier(slot)
    }
    pub(super) fn resource_template(&self, slot: usize) -> Option<ResourceTemplate> {
        self.meta.data.resource(slot)
    }
    pub(super) fn add_max_health(&mut self, index: usize, delta: i16) {
        let unit = self.unit_mut(index);
        let was_full = unit.health == unit.max_health;
        unit.max_health =
            (i16::try_from(unit.max_health).unwrap_or(i16::MAX) + delta).clamp(1, i16::MAX) as u16;
        if was_full || unit.health > unit.max_health {
            unit.health = unit.max_health;
        }
    }
    pub(super) fn add_move_range(&mut self, index: usize, delta: i16) {
        self.unit_mut(index).move_range_bonus += delta;
    }
    pub(super) fn set_ignore_obstacles(&mut self, index: usize, value: bool) {
        self.unit_mut(index).ignore_obstacles = value;
    }
    pub(super) fn add_skill_damage(&mut self, index: usize, slot: usize, delta: u16) {
        let unit = self.unit_mut(index);
        match slot {
            1 => unit.skill_damage_1_bonus = unit.skill_damage_1_bonus.saturating_add(delta),
            2 => unit.skill_damage_2_bonus = unit.skill_damage_2_bonus.saturating_add(delta),
            _ => unreachable!("basic skills carry damage templates 1 and 2"),
        }
    }
    pub(super) fn set_summons_repeatable(&mut self, index: usize, value: bool) {
        self.unit_mut(index).summons_repeatable = value;
    }
    pub(super) fn damage(&mut self, index: usize, amount: u16) -> u16 {
        self.battle.upgrade_damage(index, amount, false)
    }
    pub(super) fn damage_piercing(&mut self, index: usize, amount: u16) -> u16 {
        self.battle.upgrade_damage(index, amount, true)
    }
    pub(super) fn execute(&mut self, index: usize) {
        self.battle.upgrade_execute(index);
    }
    pub(super) fn damage_event(&mut self, targets: Vec<(usize, u16)>, piercing: bool) -> u16 {
        self.battle.upgrade_apply_event_damage(targets, piercing)
    }
    pub(super) fn heal(&mut self, index: usize, amount: u16) -> u16 {
        self.battle.upgrade_heal(index, amount)
    }
    pub(super) fn add_modifier_batch(&mut self, units: &[(usize, Modifier, i16)]) {
        self.battle.upgrade_add_modifier_batch(units, self.depth);
    }
    pub(super) fn add_modifier(&mut self, index: usize, modifier: Modifier, value: i16) {
        self.battle
            .upgrade_add_modifier(index, modifier, value, self.depth);
    }
    pub(super) fn add_extra_xp(&mut self, amount: u32) {
        self.battle.upgrade_add_extra_xp(amount);
    }
    pub(super) fn gain_scroll(&mut self, id: &'static str) {
        self.battle.upgrade_queue_scroll(id);
    }
    pub(super) fn spawn_minion(&mut self, job: Job, tile: u8, health: u16) -> usize {
        self.battle.upgrade_spawn(job, tile, health)
    }
    pub(super) fn living_job(&self, job: Job) -> Option<usize> {
        self.units()
            .iter()
            .position(|unit| unit.health() != 0 && unit.job() == job)
    }
    pub(super) fn living_champions(&self) -> impl Iterator<Item = usize> + '_ {
        (0..PARTY_SIZE).filter(|&i| self.unit(i).health() != 0)
    }
    pub(super) fn has_upgrade(&self, id: &str) -> bool {
        self.battle
            .upgrade_set()
            .entries()
            .iter()
            .any(|e| e.id() == id)
    }
    pub(super) fn grant_mod(&mut self, target: usize, slot: usize) -> bool {
        let Some((m, v)) = self.mod_template(slot) else {
            return false;
        };
        self.add_modifier(target, m, v);
        true
    }
    pub(super) fn adjacent_mask(&self, index: usize) -> u32 {
        self.battle.board().neighbors[usize::from(self.unit(index).tile())]
    }
    pub(super) fn adjacent_units(&self, index: usize) -> Vec<usize> {
        let area = self.adjacent_mask(index);
        (0..self.units().len())
            .filter(|&o| {
                o != index && self.unit(o).health() != 0 && area & (1 << self.unit(o).tile()) != 0
            })
            .collect()
    }
    pub(super) fn living_astrals(&self) -> Vec<usize> {
        (PARTY_SIZE..self.units().len())
            .filter(|&i| self.unit(i).health() != 0 && self.unit(i).job().is_astral())
            .collect()
    }
    pub(super) fn living_enemies(&self) -> Vec<usize> {
        (PARTY_SIZE..self.units().len())
            .filter(|&i| self.unit(i).health() != 0)
            .collect()
    }
}

pub(super) struct BasicDamageCtx<'a> {
    pub(super) battle: &'a mut LegendBattle,
    pub(super) actor: usize,
    #[allow(dead_code)]
    pub(super) job: Job,
    pub(super) upgrade: Option<&'static str>,
    pub(super) area: u32,
    #[allow(dead_code)]
    pub(super) from_tile: u8,
    pub(super) destination: Option<usize>,
    pub(super) path_len: u8,
    pub(super) moved: Vec<usize>,
    pub(super) piercing: bool,
    pub(super) damage: &'a mut [u16; TILE_COUNT],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    KnightTemplarBastion,
    KnightBombardTyrant,
    MageAcolyteDruid,
    MageOracleSorcerer,
    RogueGladiatorArchitect,
    RogueButcherHunter,
}

fn route_by_id(id: &str) -> Route {
    let cat = catalog();
    cat.index_of(id).map_or(Route::KnightTemplarBastion, |idx| {
        cat.entries[usize::from(idx)].route
    })
}

#[inline]
pub(super) fn basic_skill(battle: &LegendBattle, actor: usize) -> BasicSkill {
    let job = battle.units()[actor].job();
    if let Some((upgrade, skill_id)) = battle.upgrade_set().basic_skill_override[actor] {
        return BasicSkill {
            job,
            upgrade: Some(upgrade),
            skill_id: Some(skill_id),
        };
    }
    BasicSkill::base(job)
}

pub(super) fn apply_stats(battle: &mut LegendBattle) {
    if !battle.upgrade_set().has_stats {
        return;
    }
    let set = *battle.upgrade_set();
    for (slot, &entry) in set.entries().iter().enumerate() {
        if !catalog().entries[usize::from(entry.meta_idx)].has_stats {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, 0, slot);
        match ctx.meta.route {
            Route::KnightTemplarBastion => knight_templar_bastion::apply_stats(&mut ctx),
            Route::KnightBombardTyrant => knight_bombard_tyrant::apply_stats(&mut ctx),
            Route::MageAcolyteDruid => mage_acolyte_druid::apply_stats(&mut ctx),
            Route::MageOracleSorcerer => mage_oracle_sorcerer::apply_stats(&mut ctx),
            Route::RogueGladiatorArchitect => rogue_gladiator_architect::apply_stats(&mut ctx),
            Route::RogueButcherHunter => rogue_butcher_hunter::apply_stats(&mut ctx),
        }
    }
}

pub(super) fn apply_abilities(battle: &mut LegendBattle) {
    if !battle.upgrade_set().has_abilities {
        return;
    }
    let set = *battle.upgrade_set();
    for (slot, &entry) in set.entries().iter().enumerate() {
        if !catalog().entries[usize::from(entry.meta_idx)].has_abilities {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, 0, slot);
        match ctx.meta.route {
            Route::KnightTemplarBastion => knight_templar_bastion::apply_abilities(&mut ctx),
            Route::KnightBombardTyrant => knight_bombard_tyrant::apply_abilities(&mut ctx),
            Route::MageAcolyteDruid => mage_acolyte_druid::apply_abilities(&mut ctx),
            Route::MageOracleSorcerer => mage_oracle_sorcerer::apply_abilities(&mut ctx),
            Route::RogueGladiatorArchitect => rogue_gladiator_architect::apply_abilities(&mut ctx),
            Route::RogueButcherHunter => rogue_butcher_hunter::apply_abilities(&mut ctx),
        }
    }
}

#[inline(always)]
pub(super) fn dispatch(battle: &mut LegendBattle, event: &UpgradeEvent) -> bool {
    let bit = event.bit();
    if (battle.upgrade_set().event_mask & bit) == 0
        || battle.upgrade_event_depth() >= MAX_EVENT_DEPTH
    {
        return false;
    }
    dispatch_slow(battle, event, bit)
}

#[cold]
fn dispatch_slow(battle: &mut LegendBattle, event: &UpgradeEvent, bit: u32) -> bool {
    let len = usize::from(battle.upgrade_set().len);
    let entries = battle.upgrade_set().entries;
    let depth = battle.upgrade_event_depth() + 1;
    battle.set_upgrade_event_depth(depth);
    let mut handled = false;
    let cat = catalog();
    for (slot, &entry) in entries[..len].iter().enumerate() {
        if (cat.entries[usize::from(entry.meta_idx)].event_mask & bit) == 0 {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, depth, slot);
        handled |= match ctx.meta.route {
            Route::KnightTemplarBastion => knight_templar_bastion::respond(&mut ctx, event),
            Route::KnightBombardTyrant => knight_bombard_tyrant::respond(&mut ctx, event),
            Route::MageAcolyteDruid => mage_acolyte_druid::respond(&mut ctx, event),
            Route::MageOracleSorcerer => mage_oracle_sorcerer::respond(&mut ctx, event),
            Route::RogueGladiatorArchitect => rogue_gladiator_architect::respond(&mut ctx, event),
            Route::RogueButcherHunter => rogue_butcher_hunter::respond(&mut ctx, event),
        };
    }
    battle.set_upgrade_event_depth(depth - 1);
    handled
}

#[inline(always)]
pub(super) fn intercept(battle: &mut LegendBattle, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if !battle.upgrade_set().has_intercept || battle.upgrade_event_depth() >= MAX_EVENT_DEPTH {
        return false;
    }
    intercept_slow(battle, event, amount)
}

#[cold]
fn intercept_slow(battle: &mut LegendBattle, event: &UpgradeEvent, amount: &mut u16) -> bool {
    let len = usize::from(battle.upgrade_set().len);
    let entries = battle.upgrade_set().entries;
    let depth = battle.upgrade_event_depth() + 1;
    battle.set_upgrade_event_depth(depth);
    let mut consumed = false;
    let cat = catalog();
    for (slot, &entry) in entries[..len].iter().enumerate() {
        if !cat.entries[usize::from(entry.meta_idx)].has_intercept {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, depth, slot);
        consumed |= match ctx.meta.route {
            Route::KnightTemplarBastion => {
                knight_templar_bastion::intercept(&mut ctx, event, amount)
            }
            Route::KnightBombardTyrant => knight_bombard_tyrant::intercept(&mut ctx, event, amount),
            Route::MageAcolyteDruid => mage_acolyte_druid::intercept(&mut ctx, event, amount),
            Route::MageOracleSorcerer => mage_oracle_sorcerer::intercept(&mut ctx, event, amount),
            Route::RogueGladiatorArchitect => {
                rogue_gladiator_architect::intercept(&mut ctx, event, amount)
            }
            Route::RogueButcherHunter => rogue_butcher_hunter::intercept(&mut ctx, event, amount),
        };
        if consumed {
            break;
        }
    }
    battle.set_upgrade_event_depth(depth - 1);
    consumed
}

#[inline]
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    let Some(upgrade) = ctx.upgrade else {
        return;
    };
    match route_by_id(upgrade) {
        Route::KnightTemplarBastion => knight_templar_bastion::adjust_basic_damage(ctx),
        Route::KnightBombardTyrant => knight_bombard_tyrant::adjust_basic_damage(ctx),
        Route::MageAcolyteDruid => mage_acolyte_druid::adjust_basic_damage(ctx),
        Route::MageOracleSorcerer => mage_oracle_sorcerer::adjust_basic_damage(ctx),
        Route::RogueGladiatorArchitect => rogue_gladiator_architect::adjust_basic_damage(ctx),
        Route::RogueButcherHunter => rogue_butcher_hunter::adjust_basic_damage(ctx),
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(super) mod test_util {
    use super::*;
    use crate::legend::{LegendBattle, LegendEncounter, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    pub(super) fn leak(s: &str) -> &'static str {
        Box::leak(s.to_owned().into_boxed_str())
    }

    pub(super) fn static_job(id: &str) -> &'static str {
        Job::champion_for_id(id)
            .unwrap_or_else(|| panic!("unknown champion job {id}"))
            .id()
    }

    pub(super) fn static_upgrade(id: &str) -> &'static str {
        catalog_entry(id)
            .unwrap_or_else(|| panic!("unknown upgrade {id}"))
            .id
            .as_str()
    }

    pub(super) fn find_record(raw: &str, case: &str, variant: &str) -> Value {
        raw.lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .find(|r| r["case"] == case && r["variant"] == variant)
            .unwrap_or_else(|| panic!("missing oracle record {case}/{variant}"))
    }

    pub(super) fn setup_for(record: &Value) -> LegendEncounter {
        let seed = record["seed"].as_u64().unwrap();
        let setup = LegendSetup::from_seed(seed)
            .encounter(
                record["region"].as_u64().unwrap() as usize,
                record["encounter"].as_u64().unwrap() as usize,
            )
            .unwrap();
        assert_eq!(setup.biome_id, record["biome"].as_str().unwrap());
        assert_eq!(
            setup.scenario_index,
            record["scenario_index"].as_u64().unwrap() as u16
        );
        assert_eq!(
            setup.enemies.len(),
            record["enemy_count"].as_u64().unwrap() as usize
        );
        setup
    }

    pub(super) fn champion_index(battle: &LegendBattle, job: &str) -> usize {
        battle.units()[..PARTY_SIZE]
            .iter()
            .position(|u| u.job_id() == job)
            .unwrap_or_else(|| panic!("champion {job} in roster"))
    }

    pub(super) fn frame_modifiers(u: &crate::legend::LegendUnit) -> Vec<Value> {
        let mut out = Vec::new();
        for (name, v) in [
            ("ACTIVATED", u16::from(u.activated())),
            ("CONFUSE", u16::from(u.confuse())),
            ("CURSE", u16::from(u.curse())),
            ("DAMAGE_DOWN", u.damage_down()),
            ("DAMAGE_UP", u.damage_up()),
            ("FATIGUE", u16::from(u.has_fatigue())),
            ("HASTE", u.haste()),
            ("LUNGE", u16::from(u.has_lunge())),
            ("MARK", u.mark()),
            ("POISON", u16::from(u.poison())),
            ("PROTECT", u16::from(u.has_protect())),
            ("REBIRTH", u16::from(u.has_rebirth())),
            ("REVENGE", u.revenge()),
            ("SPEED_UP", u.speed_up()),
        ] {
            if v != 0 {
                out.push(json!([name, v]));
            }
        }
        out
    }

    pub(super) fn party_for_p0(record: &Value) -> (LegendEncounter, LegendParty) {
        let setup = setup_for(record);
        let seed = record["seed"].as_u64().unwrap();
        let leader = record["leader"].as_u64().unwrap() as usize;
        let jobs: [&'static str; 3] =
            std::array::from_fn(|i| static_job(record["roster"][i].as_str().unwrap()));
        let mut party = LegendParty::new(seed, jobs, leader, true).unwrap();
        for pair in record["equip"].as_array().unwrap() {
            party.equip_for_fixture(
                static_job(pair[0].as_str().unwrap()),
                static_upgrade(pair[1].as_str().unwrap()),
            );
        }
        party.clear_summons_for_fixture();
        (setup, party)
    }

    pub(super) fn battle_for_p0(record: &Value) -> LegendBattle {
        let (setup, mut party) = party_for_p0(record);
        let seed = record["seed"].as_u64().unwrap();
        LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party).unwrap()
    }

    pub(super) fn assert_p0_state(battle: &LegendBattle, frame: &Value) {
        let state = frame["state"].as_array().unwrap();
        assert_eq!(battle.turn(), state[0].as_u64().unwrap() as u32);
        assert_eq!(battle.actions(), state[2].as_i64().unwrap() as i32);
        for (i, row) in state[4].as_array().unwrap().iter().enumerate() {
            let u = battle.units()[i];
            let [x, y] = battle.board().coords[usize::from(u.tile())];
            assert_eq!(json!([x, y, u.health(), u8::from(u.used())]), *row);
        }
    }

    pub(super) fn assert_p0_action(record: &Value, battle: &mut LegendBattle, frame: &Value) {
        let expected: Vec<u16> = frame["legal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u16)
            .collect();
        if !expected.is_empty() {
            let mut legal: Vec<u16> = battle.legal_actions().iter().collect();
            legal.sort_unstable();
            assert_eq!(legal, expected, "{} legal", record["case"]);
        }
        battle
            .step(frame["action"].as_u64().unwrap() as u16)
            .unwrap();
        assert_p0_state(battle, frame);
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::*;
    use super::*;
    use crate::Outcome;
    use crate::legend::{LegendParty, LegendSetup, legend_champions};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, BTreeSet};

    const BATCH_FRAGMENTS: [(&str, &str); 6] = [
        (
            "knight_templar_bastion",
            "data/upgrade-coverage-knight_templar_bastion.json",
        ),
        (
            "knight_bombard_tyrant",
            "data/upgrade-coverage-knight_bombard_tyrant.json",
        ),
        (
            "mage_acolyte_druid",
            "data/upgrade-coverage-mage_acolyte_druid.json",
        ),
        (
            "mage_oracle_sorcerer",
            "data/upgrade-coverage-mage_oracle_sorcerer.json",
        ),
        (
            "rogue_gladiator_architect",
            "data/upgrade-coverage-rogue_gladiator_architect.json",
        ),
        (
            "rogue_butcher_hunter",
            "data/upgrade-coverage-rogue_butcher_hunter.json",
        ),
    ];
    const P0_FIXTURE: &str = include_str!("../../../tests/legend-upgrade-p0-oracle.jsonl");

    #[test]
    fn catalog_matches_camp_catalog_and_batches() {
        assert_eq!(catalog().entries.len(), 216);
        let camp_ids: BTreeSet<String> = legend_champions()
            .iter()
            .flat_map(|c| {
                let raw: Value =
                    serde_json::from_str(include_str!("../../../data/legend-camp-catalog.json"))
                        .unwrap();
                raw["champions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|row| row["id"] == c.id)
                    .unwrap()["upgrades"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|u| u.as_str().unwrap().to_owned())
                    .collect::<Vec<_>>()
            })
            .collect();
        let dump_ids: BTreeSet<String> = catalog_ids().map(str::to_owned).collect();
        assert_eq!(dump_ids, camp_ids);

        let mut seen: BTreeMap<String, &'static str> = BTreeMap::new();
        for (batch, path) in BATCH_FRAGMENTS {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let rows = v
                .get("upgrades")
                .and_then(Value::as_array)
                .unwrap_or_else(|| v.as_array().unwrap());
            assert_eq!(rows.len(), 36, "{batch}");
            for row in rows {
                let id = row["id"].as_str().unwrap().to_owned();
                assert!(seen.insert(id.clone(), batch).is_none(), "dup {id}");
            }
        }
        assert_eq!(seen.keys().cloned().collect::<BTreeSet<_>>(), dump_ids);

        let mut by_owner: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for d in catalog().values() {
            if d.skill_replacement.is_some() {
                by_owner.entry(&d.owner).or_default().push(&d.id);
            }
        }
        assert_eq!(by_owner.values().map(Vec::len).sum::<usize>(), 10);
        for ids in by_owner.values() {
            assert_eq!(ids.len(), 1);
        }
    }

    #[test]
    fn titanic_strength_equip_changes_starting_stats_in_the_next_battle() {
        for variant in ["equipped", "control"] {
            let r = find_record(P0_FIXTURE, "titanic_strength", variant);
            let mut b = battle_for_p0(&r);
            let frames = r["frames"].as_array().unwrap();
            assert_p0_state(&b, &frames[0]);
            for f in &frames[1..] {
                assert_p0_action(&r, &mut b, f);
            }
            let bastion = champion_index(&b, "BASTION_JOB");
            assert_eq!(
                b.units()[bastion].max_health(),
                if variant == "equipped" { 14 } else { 10 }
            );
        }
    }

    #[test]
    fn pearlescent_armor_heals_revenge_champions_at_turn_start() {
        for variant in ["mixed", "boundary", "no-revenge", "control"] {
            let r = find_record(P0_FIXTURE, "pearlescent_armor", variant);
            let (setup, mut party) = party_for_p0(&r);
            let seed = r["seed"].as_u64().unwrap();
            let mut b = LegendBattle::from_party_deferred(
                setup,
                Pcg32::new(seed),
                Pcg32::new(seed),
                &mut party,
            )
            .unwrap();
            for row in r["prestart"]["units"].as_array().unwrap() {
                let Some(idx) = b.units()[..3]
                    .iter()
                    .position(|u| u.job_id() == row["job"].as_str().unwrap())
                else {
                    continue;
                };
                let u = &mut b.units_mut()[idx];
                u.health = row["hp"].as_u64().unwrap() as u16;
                u.max_health = row["max"].as_u64().unwrap() as u16;
                u.revenge = row["modifiers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|p| p[0] == "REVENGE")
                    .map_or(0, |p| p[1].as_u64().unwrap() as u16);
            }
            b.start_turn_for_fixture();
            for row in r["turn_start"]["after"].as_array().unwrap() {
                let idx = champion_index(&b, row[0].as_str().unwrap());
                assert_eq!(b.units()[idx].health(), row[1].as_u64().unwrap() as u16);
                assert_eq!(b.units()[idx].max_health(), row[2].as_u64().unwrap() as u16);
            }
        }
    }

    #[test]
    fn speaker_of_the_flame_camp_equip_replaces_the_acolyte_skill_in_the_next_battle() {
        let cast = find_record(P0_FIXTURE, "speaker_of_the_flame", "cast");
        let ctrl = find_record(P0_FIXTURE, "speaker_of_the_flame", "control");
        let (mut cb, mut kb) = (battle_for_p0(&cast), battle_for_p0(&ctrl));
        let ac = champion_index(&cb, "ACOLYTE_JOB");
        assert_eq!(
            cb.basic_skill(ac).skill_id,
            Some("SKILL_ACOLYTE_SKILL_SPEAKER_OF_THE_FLAME")
        );
        assert_eq!(kb.basic_skill(ac).skill_id, None);
        for (r, b) in [(&cast, &mut cb), (&ctrl, &mut kb)] {
            let frames = r["frames"].as_array().unwrap();
            assert_p0_state(b, &frames[0]);
            assert_p0_action(r, b, &frames[1]);
        }
        let uni = |b: &LegendBattle| {
            b.units()
                .iter()
                .find(|u| u.job_id() == "UNICORN_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(
            (
                uni(&cb),
                uni(&kb),
                cb.units()[ac].health(),
                kb.units()[ac].health()
            ),
            (11, 12, 7, 8)
        );
        assert_eq!(cast["camp"]["chosen"], json!(["SPEAKER_OF_THE_FLAME"]));
    }

    #[test]
    fn speaker_of_the_flame_ally_in_line_takes_five_and_self_one() {
        let cast = find_record(P0_FIXTURE, "speaker_of_the_flame", "ally-cast");
        let ctrl = find_record(P0_FIXTURE, "speaker_of_the_flame", "ally-control");
        let (mut cb, mut kb) = (battle_for_p0(&cast), battle_for_p0(&ctrl));
        for (r, b) in [(&cast, &mut cb), (&ctrl, &mut kb)] {
            let frames = r["frames"].as_array().unwrap();
            assert_p0_state(b, &frames[0]);
            for f in &frames[1..] {
                assert_p0_action(r, b, f);
            }
        }
        let hp = |b: &LegendBattle, job| {
            b.units()
                .iter()
                .find(|u| u.job_id() == job)
                .unwrap()
                .health()
        };
        assert_eq!(
            (
                hp(&cb, "UNICORN_JOB"),
                hp(&kb, "UNICORN_JOB"),
                hp(&cb, "ACOLYTE_JOB"),
                hp(&kb, "ACOLYTE_JOB")
            ),
            (10, 11, 7, 8)
        );
    }

    #[test]
    fn framework_primitives_work_end_to_end() {
        let setup = LegendSetup::from_seed(46).encounter(0, 0).unwrap();
        let mut battle =
            LegendBattle::from_setup(setup.clone(), Pcg32::new(46), Pcg32::new(46)).unwrap();
        let mk = |id| UpgradeEntry {
            owner: 0,
            meta_idx: catalog().index_of(id).unwrap(),
        };
        {
            let mut ctx = UpgradeCtx::new(&mut battle, mk("PERFECT_BLACK"), 1, 0);
            ctx.request_piercing(true);
        }
        assert_eq!(battle.intercept_piercing_for_test(), Some(true));
        {
            let mut ctx = UpgradeCtx::new(&mut battle, mk("POLYMATH"), 0, 0);
            ctx.add_modifier_batch(&[
                (0, Modifier::Haste, 2),
                (1, Modifier::Haste, 1),
                (2, Modifier::Haste, 3),
            ]);
        }
        assert_eq!(
            (
                battle.units()[0].haste,
                battle.units()[1].haste,
                battle.units()[2].haste
            ),
            (2, 1, 3)
        );
        {
            let mut ctx = UpgradeCtx::new(&mut battle, mk("FOLK_HERO"), 0, 0);
            ctx.add_player_template_bonus(1);
        }
        battle.cast_scroll("SPELL_RUSH");
        assert_eq!(
            (battle.units()[0].haste, battle.units()[0].speed_up()),
            (4, 0)
        );

        let mut party = LegendParty::new(
            46,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            0,
            false,
        )
        .unwrap();
        assert!(party.add_battle_scroll("SPELL_RUSH"));
        let mut b2 =
            LegendBattle::from_party(setup, Pcg32::new(46), Pcg32::new(46), &mut party).unwrap();
        {
            let mut ctx = UpgradeCtx::new(&mut b2, mk("REVISION"), 0, 0);
            assert!(ctx.cast_party_scroll(0) && !ctx.cast_party_scroll(3));
        }
        assert_eq!(b2.take_scroll_cast_requests(), vec![0]);
    }

    #[test]
    fn all_216_upgrades_preserve_battle_invariants_under_random_rollouts() {
        let champs = legend_champions();
        let mut state = 0x5EED_CAFE_BABE_1234u64;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        for (idx, meta) in catalog().entries.iter().enumerate() {
            let owner_champ = champs.iter().find(|c| c.id == meta.data.owner).unwrap();
            let mut roster = ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"];
            roster[owner_champ.role] = owner_champ.id.as_str();
            let seed = 42 + idx as u64;
            let setup = LegendSetup::from_seed(seed).encounter(0, 0).unwrap();
            let mut party = LegendParty::new(seed, roster, owner_champ.role, true).unwrap();
            party.equip_for_fixture(owner_champ.id.as_str(), meta.id);
            let mut battle =
                LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party)
                    .unwrap();
            for step in 0..24 {
                let blocked = battle.blocked_tiles();
                let mut occupied = 0u32;
                let (mut champs_alive, mut astrals_alive) = (0, 0);
                for (u_idx, u) in battle.units().iter().enumerate() {
                    assert!(
                        usize::from(u.tile()) < TILE_COUNT
                            && u.max_health() >= 1
                            && u.health() <= u.max_health()
                    );
                    if u.health() != 0 {
                        let bit = 1u32 << u.tile();
                        assert_eq!(occupied & bit, 0, "{} step {step}", meta.id);
                        assert_eq!(blocked & bit, 0, "{} step {step}", meta.id);
                        occupied |= bit;
                        if u_idx < PARTY_SIZE {
                            champs_alive += 1;
                        } else if !u.is_minion() {
                            astrals_alive += 1;
                        }
                    }
                }
                assert_eq!(battle.upgrade_event_depth(), 0);
                if battle.outcome() != Outcome::Ongoing {
                    break;
                }
                assert!(
                    champs_alive > 0 && astrals_alive > 0,
                    "{} step {step}",
                    meta.id
                );
                let legal: Vec<u16> = battle.legal_actions().iter().collect();
                battle
                    .step(legal[(next_u64() as usize) % legal.len()])
                    .unwrap();
            }
        }
    }
}
