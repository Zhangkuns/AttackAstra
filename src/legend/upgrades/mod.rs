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

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct UpgradeSet {
    entries: [UpgradeEntry; MAX_EQUIPPED_UPGRADES],
    len: u8,
    event_mask: u32,
    has_intercept: bool,
    has_stats: bool,
    has_abilities: bool,
    basic_skill_override: [Option<(&'static str, &'static str)>; PARTY_SIZE],
}

impl UpgradeSet {
    pub(super) fn from_party(party: &super::LegendParty) -> Self {
        let (jobs, cat, mut set) = (party.jobs(), catalog(), Self::default());
        for upgrade in party.equipped() {
            let (Some(meta_idx), Some(owner)) = (
                cat.index_of(upgrade.id),
                jobs.iter().position(|j| *j == upgrade.owner),
            ) else {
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
    pub(super) fn damage(&self, slot: usize) -> Option<u16> {
        [
            self.templates.damage_template_1,
            self.templates.damage_template_2,
        ]
        .get(slot.wrapping_sub(1))
        .copied()
        .flatten()
    }
    pub(super) fn health(&self, slot: usize) -> Option<u16> {
        [
            self.templates.health_template_1,
            self.templates.health_template_2,
        ]
        .get(slot.wrapping_sub(1))
        .copied()
        .flatten()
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
}

struct UpgradeMeta {
    id: &'static str,
    route: Route,
    skill_replacement: Option<&'static str>,
    parsed_mod: [Option<(Modifier, i16)>; 2],
    mod_val: [Option<i16>; 2],
    res_val: [Option<i16>; 2],
    event_mask: u32,
    has_intercept: bool,
    has_stats: bool,
    has_abilities: bool,
    data: UpgradeData,
}

fn static_event_mask(id: &str) -> u32 {
    match id {
        "BRAND" | "HEAVYWEIGHT" | "NIGHT_WATCH" | "SCARECROW" => EVT_BATTLE_START,
        "AGAINST_THE_ODDS" | "BERSERKER_ROOT" | "BATTLE_BOOTS" | "CELESTIAL_BEACON" | "COUNTER"
        | "DEUS_EX_MACHINA" | "DRAFTING_KIT" | "FASTING" | "LEY_LINE" | "MAUSOLEUM_TORCH"
        | "MITHRIL_MAIL" | "MUNITIONS_CACHE" | "NOCTURNAL" | "PEARLESCENT_ARMOR" | "RELENTLESS"
        | "REVISION" | "TIMELESS_TOTEM" | "VOLATILE" => EVT_TURN_START,
        "ASH_KEY" | "CLAUSTROPHOBIA" | "CONGREGATION" | "CONQUERORS_HELM" | "DIPLOMACY"
        | "FORMATION" | "HELPING_HAND" | "SERVITUDE" | "SHADOWCLOAK" | "SIEGE_WAGON"
        | "VOLCANICS" | "VOLLEY" => EVT_TURN_END,
        "SABOTAGE" => EVT_MINION_WAVE,
        "ATMOS" | "BLIZZARD" | "CENSOR" | "DISRUPTOR" | "DOUBLECAST" | "FIRESTARTER"
        | "LIBRARY_OBELISK" | "NECRONOMICON" | "RECALL" | "RUNE_OF_RESONANCE" | "SPELLBLADE"
        | "TAX" | "WARHORN" | "WEATHERVANE" => EVT_SPELL_CAST,
        "ABACUS" | "KINETICS" | "RUNIC_HAMMER" | "SKEPTICISM" | "WINDUP_GEARBOX" => EVT_SPELL_GAIN,
        "ACROBATICS" | "ADRENALINE" | "ASTRONOMY" | "AURORA" | "AVALANCHE" | "BATON_PASS"
        | "BRAIN_SCREWS" | "BUTTERFLY_WING" | "CALISTHENICS" | "CAMOUFLAGE" | "CANONIZE"
        | "CHAIN_LIGHTNING" | "CONFLUENCE" | "DANCE_OF_DEATH" | "DEMAGOGUE" | "DREAMCATCHER"
        | "EN_GARDE" | "ESPERS_MARK" | "FIST_WRAPS" | "FLOAT" | "FRENZY" | "HUNGER"
        | "ICE_WITCH" | "ICICLES" | "IMMOLATE" | "IMPALE" | "INDIGNATION" | "LANDMINES"
        | "NOMAD" | "OASIS_CRYSTAL" | "PEST_CONTROL" | "POLLINATION" | "POWER_SURGE" | "PUPPET"
        | "QUAKE_BOOTS" | "ROOT_OF_THE_FIRST" | "RUBY_VINTAGE" | "SCHISM" | "SCRAPPY"
        | "SHOCKWAVE" | "SILVER_COMPASS" | "SILVER_TONGUE" | "SINGING_BOWL" | "SPARROW_SONG"
        | "SPHERECRAFT" | "TOAD_SKIN" | "TOXIC" | "WITHER" | "WRECKING_BALL" => EVT_SKILL_EXECUTION,
        "BLOODHOUND" | "BREAK" | "EXORCISE" | "GRUDGE" | "PACK_TACTICS" | "REVERB"
        | "THROWING_DAGGERS" | "TRACER" | "VENGEANCE" => EVT_DAMAGE,
        "APOTROPAIC_WARD"
        | "BATTLEFIELD_MEMORIAL"
        | "BLASPHEMY"
        | "BOUNTY"
        | "DODGE"
        | "FERTILIZER"
        | "FIRECRACKERS"
        | "IMPACT_CRATER"
        | "JADE_TOMAHAWK"
        | "MASK_OF_RAGE"
        | "ONYX"
        | "PILLAGE"
        | "SAINTHOOD"
        | "SCAVENGE"
        | "SELF_DESTRUCT"
        | "SHATTER"
        | "VAMPIRISM"
        | "WARLORD_BANNER"
        | "WINDWOLF" => EVT_DEATH,
        "GREEN_THUMB" | "SPRING_FORTH" => EVT_HEAL_BATCH,
        "OATHBOUND" | "PYROKINESIS" | "SHORT_FUSE" | "SUPERSTITION" => EVT_ENEMY_SPAWN,
        "ABSORB_ELEMENTS" | "OFFERING" | "RECYCLE" | "SADISM" => EVT_UNIT_EXECUTION,
        "BAIT" | "BARRIER_BURST" | "CONSTITUTION" | "CORNUCOPIA" | "DAWN_MIRROR" | "DISPEL"
        | "GLEAM" | "NOXSTEEL_PLATE" | "STATIC_SHIELD" => EVT_MODIFIER_CHANGE,
        "SANDSTORM" | "TINKER_TOOLS" => EVT_OBSTACLE_DESTRUCTION,
        // Multi-event upgrades:
        "THAW" | "SHIELD_TOSS" => EVT_BATTLE_START | EVT_MODIFIER_CHANGE,
        "SNIPER" => EVT_BATTLE_START | EVT_DEATH,
        "BLACK_MAGIC" => EVT_BATTLE_START | EVT_SPELL_CAST | EVT_BATTLE_END,
        "QUIETUS" | "SOUL_ORB" => {
            EVT_BATTLE_START
                | EVT_TURN_START
                | EVT_SKILL_EXECUTION
                | EVT_SPELL_CAST
                | EVT_DEATH
                | EVT_MINION_AGGREGATE
        }
        "ANCIENT_CONDUIT" => EVT_BATTLE_START | EVT_TURN_START | EVT_DAMAGE | EVT_SKILL_EXECUTION,
        "MEDITATION" | "ZEAL" | "UNLEASH" => EVT_TURN_START | EVT_SKILL_EXECUTION | EVT_SPELL_CAST,
        "NIMBUS" => EVT_TURN_START | EVT_SPELL_CAST,
        "TRAVELERS_LOG" => EVT_TURN_START | EVT_DEATH,
        "SNARE" => EVT_SKILL_EXECUTION | EVT_SPELL_CAST,
        "CONSULTATION" | "REALM_MAP" => EVT_MINION_AGGREGATE | EVT_SPELL_CAST,
        "POLYMATH" => EVT_MODIFIER_CHANGE | EVT_MODIFIER_BATCH,
        "REFORESTATION" => {
            EVT_BATTLE_START
                | EVT_TURN_START
                | EVT_TURN_END
                | EVT_OBSTACLE_DESTRUCTION
                | EVT_SKILL_EXECUTION
                | EVT_SPELL_CAST
        }
        "CORTEGE" => {
            EVT_BATTLE_START
                | EVT_TURN_START
                | EVT_TURN_END
                | EVT_DEATH
                | EVT_SKILL_EXECUTION
                | EVT_SPELL_CAST
        }
        "VIPER_BITE" | "PORCUPINE_QUILL" | "BLACK_ROSE" => {
            EVT_BATTLE_START
                | EVT_TURN_START
                | EVT_TURN_END
                | EVT_HEAL
                | EVT_SKILL_EXECUTION
                | EVT_SPELL_CAST
        }
        _ => 0,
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
                let mod_val = [
                    data.templates.modifier_template_1.as_ref().map(|r| r.value),
                    data.templates.modifier_template_2.as_ref().map(|r| r.value),
                ];
                let res_val = [
                    data.templates.resource_template_1.as_ref().map(|r| r.value),
                    data.templates.resource_template_2.as_ref().map(|r| r.value),
                ];
                let route = compute_route(&data.owner);
                UpgradeMeta {
                    id,
                    route,
                    skill_replacement,
                    parsed_mod,
                    mod_val,
                    res_val,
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
        &mut self.battle.units_mut()[index]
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
    pub(super) fn random_of<T: Copy>(&mut self, list: &[T]) -> Option<T> {
        (!list.is_empty()).then(|| list[self.rng_bounded(list.len())])
    }
    pub(super) fn scratch(&self) -> i32 {
        self.battle.upgrade_memory[self.slot].scratch
    }
    pub(super) fn set_scratch(&mut self, value: i32) {
        self.battle.upgrade_memory[self.slot].scratch = value;
    }
    pub(super) fn add_scratch(&mut self, delta: i32) {
        let v = self.scratch().saturating_add(delta);
        self.set_scratch(v);
    }
    pub(super) fn turn_flag(&self, bit: u8) -> bool {
        self.battle.upgrade_memory[self.slot].turn_flags & (1 << bit) != 0
    }
    pub(super) fn set_turn_flag(&mut self, bit: u8) {
        self.battle.upgrade_memory[self.slot].turn_flags |= 1 << bit;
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
        self.battle.scroll_inventory.iter().any(Option::is_some)
    }
    pub(super) fn scroll_slots_free(&self) -> usize {
        self.battle
            .scroll_inventory
            .iter()
            .filter(|s| s.is_none())
            .count()
    }
    pub(super) fn gain_scroll_if_room(&mut self, id: &'static str) -> bool {
        if self.battle.scroll_space_available() {
            self.battle.upgrade_scrolls.push(id);
            true
        } else {
            false
        }
    }
    pub(super) fn blocked(&self) -> u32 {
        self.battle.blocked
    }
    pub(super) fn occupancy(&self) -> u32 {
        self.battle.occupancy()
    }
    pub(super) fn tile_is_free(&self, tile: usize) -> bool {
        (self.occupancy() | self.blocked()) & (1 << tile) == 0
    }
    pub(super) fn center_tile(&self) -> usize {
        self.battle
            .board
            .coords
            .iter()
            .position(|&c| c == [3, 0])
            .expect("board centre")
    }
    pub(super) fn empty_tiles(&self) -> Vec<u8> {
        crate::BitIndexes(((1 << TILE_COUNT) - 1) & !(self.occupancy() | self.blocked()))
            .map(|t| t as u8)
            .collect()
    }
    pub(super) fn destroy_obstacles(&mut self, tiles: u32) -> u32 {
        self.battle.destroy_obstacles(tiles);
        tiles.count_ones()
    }
    pub(super) fn add_obstacles(&mut self, tiles: u32) {
        let free = tiles & !(self.battle.blocked | self.battle.occupancy());
        self.battle.blocked |= free;
    }
    pub(super) fn steal_health(&mut self, target: usize, amount: u16) -> u16 {
        self.battle.upgrade_steal_health(target, amount, self.owner)
    }
    pub(super) fn add_bomb_damage(&mut self, amount: u16) {
        self.battle.bomb_damage_bonus = self.battle.bomb_damage_bonus.saturating_add(amount);
    }
    pub(super) fn request_piercing(&mut self, piercing: bool) {
        self.battle.intercept_piercing = Some(piercing);
    }
    pub(super) fn add_execute_threshold(&mut self, index: usize, delta: i16) {
        let b = &mut self.unit_mut(index).execute_threshold_bonus;
        *b = b.saturating_add(delta);
    }
    pub(super) fn cast_scroll_now(&mut self, id: &'static str) {
        self.battle.cast_scroll(id);
    }
    pub(super) fn channel_soul(&mut self, health: u16) {
        self.battle.channel_soul(health);
    }
    pub(super) fn allow_move_again(&mut self, index: usize) -> bool {
        self.battle.upgrade_refresh_skill(index)
    }
    pub(super) fn gain_random_scroll(&mut self, level: u8) {
        self.battle.upgrade_scroll_levels.push(level);
    }
    pub(super) fn spell_power(&self, id: &str) -> u16 {
        camp::scroll_power_static(id)
    }
    pub(super) fn level(&self) -> u8 {
        self.battle.party_level
    }
    pub(super) fn summons_for(&self, owner: usize) -> Vec<&'static str> {
        self.battle.summons.skill_ids(owner)
    }
    pub(super) fn replace_summon_skill(
        &mut self,
        owner: usize,
        used: &'static str,
        new: &'static str,
    ) -> bool {
        self.battle.summons.replace_for_upgrade(owner, used, new)
    }
    pub(super) fn enable_execute_death_responses(&mut self) {
        self.battle.execute_death_responses = true;
    }
    pub(super) fn spawn_minion_wave(&mut self) -> Vec<usize> {
        self.battle.spawn_minion_wave()
    }
    pub(super) fn add_player_template_bonus(&mut self, amount: i16) {
        self.battle.player_template_bonus =
            self.battle.player_template_bonus.saturating_add(amount);
    }
    pub(super) fn cast_party_scroll(&mut self, slot: usize) -> bool {
        if self.battle.scroll_inventory[slot].is_none() {
            return false;
        }
        self.battle.scroll_cast_requests.push(slot);
        true
    }
    pub(super) fn add_level3_scroll_damage(&mut self, amount: u16) {
        self.battle.level3_scroll_damage_bonus = self
            .battle
            .level3_scroll_damage_bonus
            .saturating_add(amount);
    }
    pub(super) fn allow_summon_again(&mut self, owner: usize) {
        self.battle.summons.refresh_summons(owner);
    }
    pub(super) fn grant_summon_skill(&mut self, owner: usize, id: &'static str) -> bool {
        self.battle.summons.add_for_upgrade(owner, id)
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
    pub(super) fn mod_or(&self, slot: usize, default: Modifier) -> (Modifier, i16) {
        self.mod_template(slot)
            .unwrap_or((default, self.mod_val(slot, 1)))
    }
    pub(super) fn mod_val(&self, slot: usize, default: i16) -> i16 {
        self.meta
            .mod_val
            .get(slot.wrapping_sub(1))
            .copied()
            .flatten()
            .unwrap_or(default)
    }
    pub(super) fn res_val(&self, slot: usize, default: i16) -> i16 {
        self.meta
            .res_val
            .get(slot.wrapping_sub(1))
            .copied()
            .flatten()
            .unwrap_or(default)
    }
    pub(super) fn add_max_health(&mut self, index: usize, delta: i16) {
        let u = self.unit_mut(index);
        let full = u.health == u.max_health;
        u.max_health =
            (i16::try_from(u.max_health).unwrap_or(i16::MAX) + delta).clamp(1, i16::MAX) as u16;
        if full || u.health > u.max_health {
            u.health = u.max_health;
        }
    }
    pub(super) fn add_move_range(&mut self, index: usize, delta: i16) {
        self.unit_mut(index).move_range_bonus += delta;
    }
    pub(super) fn set_ignore_obstacles(&mut self, index: usize, value: bool) {
        self.unit_mut(index).ignore_obstacles = value;
    }
    pub(super) fn add_skill_damage(&mut self, index: usize, slot: usize, delta: u16) {
        let u = self.unit_mut(index);
        match slot {
            1 => u.skill_damage_1_bonus = u.skill_damage_1_bonus.saturating_add(delta),
            2 => u.skill_damage_2_bonus = u.skill_damage_2_bonus.saturating_add(delta),
            _ => unreachable!(),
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
        self.battle.heal_living(index, amount)
    }
    pub(super) fn add_modifier_batch(&mut self, units: &[(usize, Modifier, i16)]) {
        self.battle.upgrade_add_modifier_batch(units, self.depth);
    }
    pub(super) fn add_modifier(&mut self, index: usize, modifier: Modifier, value: i16) {
        self.battle
            .upgrade_add_modifier(index, modifier, value, self.depth);
    }
    pub(super) fn grant_mod(&mut self, target: usize, slot: usize) -> bool {
        let Some((m, v)) = self.mod_template(slot) else {
            return false;
        };
        self.add_modifier(target, m, v);
        true
    }
    pub(super) fn add_extra_xp(&mut self, amount: u32) {
        self.battle.extra_xp = self.battle.extra_xp.saturating_add(amount);
    }
    pub(super) fn gain_scroll(&mut self, id: &'static str) {
        self.battle.upgrade_scrolls.push(id);
    }
    pub(super) fn spawn_minion(&mut self, job: Job, tile: u8, health: u16) -> usize {
        self.battle.spawn(job, tile, health)
    }
    pub(super) fn living_job(&self, job: Job) -> Option<usize> {
        self.units()
            .iter()
            .position(|u| u.health != 0 && u.job == job)
    }
    pub(super) fn living_champions(&self) -> impl Iterator<Item = usize> + '_ {
        (0..PARTY_SIZE).filter(|&i| self.unit(i).health != 0)
    }
    pub(super) fn has_upgrade(&self, id: &str) -> bool {
        self.battle.upgrades.entries().iter().any(|e| e.id() == id)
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
    pub(super) fn adjacent_enemies(&self, index: usize) -> Vec<usize> {
        self.adjacent_units(index)
            .into_iter()
            .filter(|&i| i >= PARTY_SIZE)
            .collect()
    }
    pub(super) fn adjacent_astrals(&self, index: usize) -> Vec<usize> {
        self.adjacent_units(index)
            .into_iter()
            .filter(|&i| i >= PARTY_SIZE && self.unit(i).job().is_astral())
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
    pub(super) fn living_minions(&self) -> Vec<usize> {
        (PARTY_SIZE..self.units().len())
            .filter(|&i| self.unit(i).health() != 0 && self.unit(i).job().is_minion())
            .collect()
    }
    pub(super) fn highest_health_astrals(&self) -> Vec<usize> {
        let (mut best, mut out) = (0u16, Vec::new());
        for i in PARTY_SIZE..self.units().len() {
            let u = self.unit(i);
            if u.health() == 0 || !u.job().is_astral() {
                continue;
            }
            if u.health() > best {
                best = u.health();
                out.clear();
            }
            if u.health() == best {
                out.push(i);
            }
        }
        out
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

macro_rules! route_call {
    ($route:expr, $fn:ident $(, $arg:expr)*) => {
        match $route {
            Route::KnightTemplarBastion => knight_templar_bastion::$fn($($arg),*),
            Route::KnightBombardTyrant => knight_bombard_tyrant::$fn($($arg),*),
            Route::MageAcolyteDruid => mage_acolyte_druid::$fn($($arg),*),
            Route::MageOracleSorcerer => mage_oracle_sorcerer::$fn($($arg),*),
            Route::RogueGladiatorArchitect => rogue_gladiator_architect::$fn($($arg),*),
            Route::RogueButcherHunter => rogue_butcher_hunter::$fn($($arg),*),
        }
    };
}

#[inline]
pub(super) fn basic_skill(battle: &LegendBattle, actor: usize) -> BasicSkill {
    let job = battle.units[actor].job;
    match battle.upgrades.basic_skill_override[actor] {
        Some((upgrade, skill_id)) => BasicSkill {
            job,
            upgrade: Some(upgrade),
            skill_id: Some(skill_id),
        },
        None => BasicSkill::base(job),
    }
}

pub(super) fn apply_stats(battle: &mut LegendBattle) {
    if !battle.upgrades.has_stats {
        return;
    }
    let set = battle.upgrades;
    for (slot, &entry) in set.entries().iter().enumerate() {
        if catalog().entries[usize::from(entry.meta_idx)].has_stats {
            let mut ctx = UpgradeCtx::new(battle, entry, 0, slot);
            route_call!(ctx.meta.route, apply_stats, &mut ctx);
        }
    }
}

pub(super) fn apply_abilities(battle: &mut LegendBattle) {
    if !battle.upgrades.has_abilities {
        return;
    }
    let set = battle.upgrades;
    for (slot, &entry) in set.entries().iter().enumerate() {
        if catalog().entries[usize::from(entry.meta_idx)].has_abilities {
            let mut ctx = UpgradeCtx::new(battle, entry, 0, slot);
            route_call!(ctx.meta.route, apply_abilities, &mut ctx);
        }
    }
}

#[inline(always)]
pub(super) fn dispatch(battle: &mut LegendBattle, event: &UpgradeEvent) -> bool {
    let bit = event.bit();
    if (battle.upgrades.event_mask & bit) == 0 || battle.upgrade_event_depth >= MAX_EVENT_DEPTH {
        return false;
    }
    dispatch_slow(battle, event, bit)
}

#[cold]
fn dispatch_slow(battle: &mut LegendBattle, event: &UpgradeEvent, bit: u32) -> bool {
    let (len, entries) = (usize::from(battle.upgrades.len), battle.upgrades.entries);
    let depth = battle.upgrade_event_depth + 1;
    battle.upgrade_event_depth = depth;
    let (mut handled, cat) = (false, catalog());
    for (slot, &entry) in entries[..len].iter().enumerate() {
        if (cat.entries[usize::from(entry.meta_idx)].event_mask & bit) == 0 {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, depth, slot);
        handled |= route_call!(ctx.meta.route, respond, &mut ctx, event);
    }
    battle.upgrade_event_depth = depth - 1;
    handled
}

#[inline(always)]
pub(super) fn intercept(battle: &mut LegendBattle, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if !battle.upgrades.has_intercept || battle.upgrade_event_depth >= MAX_EVENT_DEPTH {
        return false;
    }
    intercept_slow(battle, event, amount)
}

#[cold]
fn intercept_slow(battle: &mut LegendBattle, event: &UpgradeEvent, amount: &mut u16) -> bool {
    let (len, entries) = (usize::from(battle.upgrades.len), battle.upgrades.entries);
    let depth = battle.upgrade_event_depth + 1;
    battle.upgrade_event_depth = depth;
    let (mut consumed, cat) = (false, catalog());
    for (slot, &entry) in entries[..len].iter().enumerate() {
        if !cat.entries[usize::from(entry.meta_idx)].has_intercept {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, depth, slot);
        consumed |= route_call!(ctx.meta.route, intercept, &mut ctx, event, amount);
        if consumed {
            break;
        }
    }
    battle.upgrade_event_depth = depth - 1;
    consumed
}

#[inline]
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    let Some(upgrade) = ctx.upgrade else { return };
    let cat = catalog();
    let route = cat
        .index_of(upgrade)
        .map_or(Route::KnightTemplarBastion, |i| {
            cat.entries[usize::from(i)].route
        });
    route_call!(route, adjust_basic_damage, ctx);
}

#[cfg(test)]
#[allow(dead_code)]
pub(super) mod test_util {
    use super::*;
    use crate::legend::{LegendBattle, LegendEncounter, LegendParty, LegendSetup, LegendUnit};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    pub(super) fn leak(s: &str) -> &'static str {
        Box::leak(s.to_owned().into_boxed_str())
    }
    pub(super) fn static_job(id: &str) -> &'static str {
        let up = if id.ends_with("_JOB") {
            id.to_ascii_uppercase()
        } else {
            format!("{}_JOB", id.to_ascii_uppercase())
        };
        Job::champion_for_id(&up)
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
        if let Some(b) = record.get("biome").and_then(Value::as_str) {
            assert_eq!(setup.biome_id, b);
        }
        if let Some(s) = record.get("scenario_index").and_then(Value::as_u64) {
            assert_eq!(setup.scenario_index, s as u16);
        }
        if let Some(n) = record.get("enemy_count").and_then(Value::as_u64) {
            assert_eq!(setup.enemies.len(), n as usize);
        }
        setup
    }
    pub(super) fn champion_index(battle: &LegendBattle, job: &str) -> usize {
        battle.units()[..PARTY_SIZE]
            .iter()
            .position(|u| u.job_id() == job)
            .unwrap_or_else(|| panic!("champion {job} in roster"))
    }
    pub(super) fn unit_hp(battle: &LegendBattle, job: &str) -> u16 {
        battle
            .units()
            .iter()
            .find(|u| u.job_id() == job)
            .unwrap_or_else(|| panic!("unit {job}"))
            .health()
    }
    pub(super) fn base_skill_id(job: &str) -> &'static str {
        leak(&format!(
            "SKILL_{}_SKILL",
            job.strip_suffix("_JOB").unwrap_or(job)
        ))
    }
    pub(super) fn preset_targets(battle: &LegendBattle, target: &str) -> Vec<usize> {
        let live = |i: usize| battle.units()[i].health() != 0;
        if let Some(r) = target.strip_prefix("champion:") {
            return vec![r.parse().unwrap()];
        }
        if let Some(r) = target.strip_prefix("enemy:") {
            let n: usize = r.parse().unwrap();
            return (PARTY_SIZE..battle.units().len())
                .filter(|&i| live(i) && battle.units()[i].job().is_astral())
                .nth(n)
                .into_iter()
                .collect();
        }
        if let Some(r) = target.strip_prefix("minion:") {
            let n: usize = r.parse().unwrap();
            return (PARTY_SIZE..battle.units().len())
                .filter(|&i| live(i) && battle.units()[i].job().is_minion())
                .nth(n)
                .into_iter()
                .collect();
        }
        match target {
            "all_champions" => (0..PARTY_SIZE).filter(|&i| live(i)).collect(),
            "all_astrals" => (PARTY_SIZE..battle.units().len())
                .filter(|&i| live(i) && battle.units()[i].job().is_astral())
                .collect(),
            "all_units" => (0..battle.units().len()).filter(|&i| live(i)).collect(),
            job => (0..battle.units().len())
                .filter(|&i| live(i) && battle.units()[i].job_id() == job)
                .collect(),
        }
    }
    pub(super) fn apply_presets(battle: &mut LegendBattle, presets: &Value, minions: Option<bool>) {
        for p in presets.as_array().into_iter().flatten() {
            let target = p["target"].as_str().unwrap();
            if minions.is_some_and(|m| target.starts_with("minion:") != m) {
                continue;
            }
            for i in preset_targets(battle, target) {
                let u = &mut battle.units_mut()[i];
                if p.get("dead").and_then(Value::as_bool) == Some(true) {
                    u.health = 0;
                    continue;
                }
                if let Some(hp) = p.get("hp").and_then(Value::as_u64) {
                    u.health = if hp == 0 {
                        0
                    } else {
                        (hp as u16).min(u.max_health())
                    };
                }
                if let Some(mods) = p.get("modifiers").and_then(Value::as_object) {
                    for (id, v) in mods {
                        let v = v.as_i64().unwrap_or(0) as i16;
                        match id.as_str() {
                            "REVENGE" => u.revenge = v.max(0) as u16,
                            "MARK" => u.mark = v.max(0) as u16,
                            "PROTECT" => u.protect = v > 0,
                            "HASTE" => u.haste = v.max(0) as u16,
                            "SPEED_UP" => u.speed_up = v.max(0) as u16,
                            "FATIGUE" => u.fatigue = v > 0,
                            "POISON" => u.poison = v > 0,
                            "CURSE" => u.curse = v > 0,
                            "CONFUSE" => u.confuse = v > 0,
                            "REBIRTH" => u.rebirth = v > 0,
                            "DAMAGE_UP" => u.damage_up = v.max(0) as u16,
                            "DAMAGE_DOWN" => u.damage_down = v.max(0) as u16,
                            other => panic!("unhandled preset modifier {other}"),
                        }
                    }
                }
            }
        }
    }
    pub(super) fn unit_modifiers(u: &LegendUnit, dmg_down_name: &str) -> Vec<Value> {
        let mut out: Vec<Value> = [
            ("CONFUSE", u16::from(u.confuse())),
            ("CURSE", u16::from(u.curse())),
            (dmg_down_name, u.damage_down()),
            ("DAMAGE_UP", u.damage_up()),
            ("FATIGUE", u16::from(u.has_fatigue())),
            ("HASTE", u.haste()),
            ("LUNGE_MODIFIER", u16::from(u.has_lunge())),
            ("MARK", u.mark()),
            ("POISON", u16::from(u.poison())),
            ("PROTECT", u16::from(u.has_protect())),
            ("REBIRTH", u16::from(u.has_rebirth())),
            ("REVENGE", u.revenge()),
            ("SPEED_UP", u.speed_up()),
        ]
        .into_iter()
        .filter(|&(_, v)| v != 0)
        .map(|(k, v)| json!([k, v]))
        .collect();
        out.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
        out
    }
    pub(super) fn frame_extras(battle: &LegendBattle, start: usize, tag_bomb: bool) -> Vec<Value> {
        let mut xs: Vec<&LegendUnit> = battle.units()[start..]
            .iter()
            .filter(|u| u.health() != 0)
            .collect();
        xs.sort_unstable_by_key(|u| u.tile());
        xs.into_iter()
            .map(|u| {
                if !u.is_minion() {
                    json!([u.tile(), u.health(), u.job_id()])
                } else if tag_bomb && u.job() == Job::BombMinion {
                    json!([u.tile(), u.health(), "BOMB"])
                } else {
                    json!([u.tile(), u.health()])
                }
            })
            .collect()
    }
    pub(super) fn drain_scrolls(battle: &mut LegendBattle, party: &mut LegendParty) {
        for _ in 0..8 {
            let (reqs, queued) = (
                battle.take_random_scroll_requests(),
                battle.take_upgrade_scrolls(),
            );
            if reqs.is_empty() && queued.is_empty() {
                return;
            }
            let mut gained = Vec::new();
            for lv in reqs {
                if let Some(id) = party.draw_scroll_for_upgrade(lv as usize)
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
            if gained.is_empty() {
                return;
            }
            for id in gained {
                battle.on_scroll_gained(id);
            }
            battle.sync_scroll_inventory(party);
        }
    }
    pub(super) fn party_for_fixture(
        r: &Value,
        full_unlock: bool,
        clear_summons_when_absent: bool,
    ) -> LegendParty {
        let seed = r["seed"].as_u64().unwrap();
        let leader = r["leader"].as_u64().unwrap() as usize;
        let jobs: [&'static str; PARTY_SIZE] =
            std::array::from_fn(|i| static_job(r["roster"][i].as_str().unwrap()));
        let mut party = LegendParty::new(seed, jobs, leader, full_unlock).unwrap();
        for pair in r["equip"].as_array().into_iter().flatten() {
            let id = pair[1].as_str().unwrap();
            if catalog_entry(id).is_some() {
                party.equip_for_fixture(static_job(pair[0].as_str().unwrap()), static_upgrade(id));
            }
        }
        if let Some(inv) = r
            .get("initial_scrolls")
            .or_else(|| r.get("inventory"))
            .and_then(Value::as_array)
        {
            party.set_scrolls_for_fixture(std::array::from_fn(|i| {
                inv.get(i).and_then(Value::as_str).map(leak)
            }));
        } else if let Some(spells) = r.get("spells").and_then(Value::as_array) {
            let mut slots = *party.scrolls();
            for (i, s) in spells.iter().enumerate().take(4) {
                if let Some(id) = s.as_str() {
                    slots[i] = Some(leak(id));
                }
            }
            party.set_scrolls_for_fixture(slots);
        }
        match r.get("summons").and_then(Value::as_array) {
            Some(list) => {
                for s in list {
                    let owner = match &s[0] {
                        Value::Number(n) => n.as_u64().unwrap() as usize,
                        v => {
                            let j = static_job(v.as_str().unwrap());
                            jobs.iter().position(|x| *x == j).unwrap()
                        }
                    };
                    party.add_summon_for_fixture(owner, leak(s[1].as_str().unwrap()));
                }
            }
            None if clear_summons_when_absent => party.clear_summons_for_fixture(),
            None => {}
        }
        party
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sk_evt(
        actor: usize,
        skill: SkillKind,
        moved: Vec<usize>,
        damaged: Vec<usize>,
        ad: u16,
        path_len: u8,
        dealt_damage: bool,
        obs: u32,
    ) -> UpgradeEvent {
        UpgradeEvent::SkillExecution {
            actor,
            skill,
            from_tile: 0,
            destination: 0,
            path_len,
            dealt_damage,
            deaths: ad,
            dead_units: vec![],
            moved,
            damaged,
            astral_deaths: ad,
            minion_deaths: 0,
            friendly_fire: vec![],
            destroyed_obstacles: obs,
        }
    }
    pub(super) fn cast_evt(
        spell: &'static str,
        power: u16,
        deaths: u16,
        damaged: Vec<usize>,
    ) -> UpgradeEvent {
        UpgradeEvent::SpellCast {
            spell,
            power,
            dealt_damage: true,
            deaths,
            damaged,
            astral_hits: deaths,
            empty_scroll_slot: true,
        }
    }
    pub(super) fn dmg_evt(
        target: usize,
        amount: u16,
        cause: DamageSource,
        source: Option<usize>,
    ) -> UpgradeEvent {
        UpgradeEvent::Damage {
            target,
            raw_amount: amount,
            amount,
            overkill: 0,
            piercing: false,
            source,
            cause,
        }
    }
    pub(super) fn death_evt(
        unit: usize,
        cause: DamageSource,
        overkill: u16,
        removed_mark: u16,
    ) -> UpgradeEvent {
        UpgradeEvent::Death {
            unit,
            cause,
            overkill,
            removed_mark,
        }
    }
    pub(super) fn build_deferred(
        r: &Value,
        full_unlock: bool,
        clear_summons: bool,
    ) -> (LegendBattle, LegendParty) {
        let mut p = party_for_fixture(r, full_unlock, clear_summons);
        let s = r["seed"].as_u64().unwrap();
        let mut b =
            LegendBattle::from_party_deferred(setup_for(r), Pcg32::new(s), Pcg32::new(s), &mut p)
                .unwrap();
        apply_presets(&mut b, &r["presets"], Some(false));
        b.start_turn_for_fixture();
        apply_presets(&mut b, &r["presets"], Some(true));
        (b, p)
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum OracleStyle {
        Templar,
        Bombard,
        Gladiator,
    }
    pub(super) fn assert_oracle_frame(r: &Value, b: &LegendBattle, f: &Value, style: OracleStyle) {
        let lbl = format!("{}/{} f{}", r["case"], r["variant"], f["index"]);
        let st = &f["state"];
        let head = json!([b.turn(), b.outcome() as u8, b.actions(), b.overkill()]);
        let exp_head = if style == OracleStyle::Gladiator {
            st.clone()
        } else {
            json!([st[0], st[1], st[2], st[3]])
        };
        assert_eq!(head, exp_head, "{lbl}");
        let n = PARTY_SIZE + r["enemy_count"].as_u64().unwrap() as usize;
        let cmp_hp = r["compare_health"].as_bool().unwrap_or(true);
        if style != OracleStyle::Gladiator
            && r["compare_roster"].as_bool().unwrap_or(true)
            && cmp_hp
        {
            let roster: Vec<Value> = b.units()[..n]
                .iter()
                .map(|u| {
                    let [x, y] = b.board().coords[usize::from(u.tile())];
                    json!([x, y, u.health(), u8::from(u.used())])
                })
                .collect();
            assert_eq!(json!(roster), st[4], "{lbl} roster");
        }
        if style == OracleStyle::Gladiator {
            for (i, e) in f["units"].as_array().unwrap().iter().enumerate() {
                let u = &b.units()[i];
                let [x, y] = b.board().coords[usize::from(u.tile())];
                assert_eq!(u.job_id(), e[0].as_str().unwrap(), "{lbl} u{i}");
                assert_eq!(
                    json!([x, y, u.health(), u.max_health(), u8::from(u.used())]),
                    json!([e[1], e[2], e[3], e[4], e[6]]),
                    "{lbl} u{i}"
                );
                assert_eq!(
                    json!(unit_modifiers(u, "DAMAGE_DOWN_THIS_TURN")),
                    e[7],
                    "{lbl} u{i} mods"
                );
            }
        } else {
            for row in f["units"].as_array().unwrap() {
                let (job, xy) = (
                    row["job"].as_str().unwrap(),
                    [row["x"].as_i64().unwrap(), row["y"].as_i64().unwrap()],
                );
                let Some(u) = b.units().iter().find(|u| {
                    u.job_id() == job
                        && b.board()
                            .coords
                            .get(usize::from(u.tile()))
                            .is_some_and(|&[x, y]| [i64::from(x), i64::from(y)] == xy)
                }) else {
                    assert_eq!(style, OracleStyle::Templar, "{lbl} missing {job}");
                    continue;
                };
                if cmp_hp {
                    assert_eq!(
                        json!([u.health(), u.max_health(), u8::from(u.used())]),
                        json!([row["hp"], row["max"], row["used"]]),
                        "{lbl} {job}"
                    );
                }
                if r["compare_modifiers"].as_bool().unwrap_or(true) {
                    let mut em: Vec<Value> = row["modifiers"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| json!([p[0], p[1]]))
                        .collect();
                    em.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
                    let mut am = unit_modifiers(u, "DAMAGE_DOWN");
                    if style == OracleStyle::Bombard {
                        am.retain(|m| m[0] != "LUNGE_MODIFIER");
                    }
                    assert_eq!(am, em, "{lbl} {job} mods");
                }
                if let Some(es) = row["skill"].as_str()
                    && let Some(c) = b.units()[..PARTY_SIZE]
                        .iter()
                        .position(|u| u.job_id() == job)
                {
                    assert_eq!(
                        b.basic_skill(c)
                            .skill_id
                            .unwrap_or_else(|| base_skill_id(job)),
                        es,
                        "{lbl} {job} skill"
                    );
                    if style == OracleStyle::Templar {
                        let mut eu: Vec<_> = row["passives"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter_map(Value::as_str)
                            .filter(|id| catalog_entry(id).is_some())
                            .collect();
                        let mut au: Vec<_> = b
                            .upgrades
                            .entries()
                            .iter()
                            .filter(|e| usize::from(e.owner) == c)
                            .map(|e| e.id())
                            .collect();
                        eu.sort_unstable();
                        au.sort_unstable();
                        assert_eq!(au, eu, "{lbl} {job} upgrades");
                    }
                }
            }
        }
        let ex = frame_extras(b, n, style == OracleStyle::Bombard);
        if r["strict_minions"].as_bool().unwrap_or(true) {
            assert_eq!(json!(ex), f["minions"], "{lbl} minions");
        } else {
            assert_eq!(
                ex.len(),
                f["minions"].as_array().unwrap().len(),
                "{lbl} minion count"
            );
        }
        if r["strict_blocked"].as_bool().unwrap_or(true) {
            assert_eq!(json!(b.blocked_tiles()), f["blocked"], "{lbl} blocked");
        }
    }
    pub(super) fn battle_for_p0(r: &Value) -> LegendBattle {
        let (setup, mut party) = (setup_for(r), party_for_fixture(r, true, true));
        let seed = r["seed"].as_u64().unwrap();
        LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party).unwrap()
    }
    pub(super) fn assert_p0_frame(r: &Value, b: &mut LegendBattle, f: &Value, step: bool) {
        if step {
            let exp: Vec<u16> = f["legal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u16)
                .collect();
            if !exp.is_empty() {
                let mut got: Vec<u16> = b.legal_actions().iter().collect();
                got.sort_unstable();
                assert_eq!(got, exp, "{} legal", r["case"]);
            }
            b.step(f["action"].as_u64().unwrap() as u16).unwrap();
        }
        let s = f["state"].as_array().unwrap();
        assert_eq!(b.turn(), s[0].as_u64().unwrap() as u32);
        assert_eq!(b.actions(), s[2].as_i64().unwrap() as i32);
        for (i, row) in s[4].as_array().unwrap().iter().enumerate() {
            let u = b.units()[i];
            let [x, y] = b.board().coords[usize::from(u.tile())];
            assert_eq!(json!([x, y, u.health(), u8::from(u.used())]), *row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::*;
    use super::*;
    use crate::Outcome;
    use crate::legend::{LegendParty, LegendSetup, legend_champions};
    use crate::rng::Pcg32;
    use serde_json::Value;
    use std::collections::{BTreeMap, BTreeSet};

    const P0_FIXTURE: &str = include_str!("../../../tests/legend-upgrade-p0-oracle.jsonl");

    #[test]
    fn catalog_matches_camp_catalog_and_batches() {
        assert_eq!(catalog().entries.len(), 216);
        let raw: Value =
            serde_json::from_str(include_str!("../../../data/legend-camp-catalog.json")).unwrap();
        let camp_ids: BTreeSet<String> = raw["champions"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|c| {
                c["upgrades"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|u| u.as_str().unwrap().to_owned())
            })
            .collect();
        let dump_ids: BTreeSet<String> =
            catalog().entries.iter().map(|m| m.id.to_owned()).collect();
        assert_eq!(dump_ids, camp_ids);

        let mut seen: BTreeMap<String, &'static str> = BTreeMap::new();
        for batch in [
            "knight_templar_bastion",
            "knight_bombard_tyrant",
            "mage_acolyte_druid",
            "mage_oracle_sorcerer",
            "rogue_gladiator_architect",
            "rogue_butcher_hunter",
        ] {
            let path = format!("data/upgrade-coverage-{batch}.json");
            let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let rows = v
                .get("upgrades")
                .and_then(Value::as_array)
                .unwrap_or_else(|| v.as_array().unwrap());
            assert_eq!(rows.len(), 36, "{batch}");
            for row in rows {
                assert!(
                    seen.insert(row["id"].as_str().unwrap().to_owned(), batch)
                        .is_none()
                );
            }
        }
        assert_eq!(seen.keys().cloned().collect::<BTreeSet<_>>(), dump_ids);
        let mut by_owner: BTreeMap<&str, usize> = BTreeMap::new();
        for m in catalog().entries.iter() {
            if m.skill_replacement.is_some() {
                *by_owner.entry(&m.data.owner).or_default() += 1;
            }
        }
        assert_eq!(by_owner.values().sum::<usize>(), 10);
        assert!(by_owner.values().all(|&n| n == 1));
    }

    #[test]
    fn p0_upgrades_match_godot_oracle() {
        for variant in ["equipped", "control"] {
            let r = find_record(P0_FIXTURE, "titanic_strength", variant);
            let mut b = battle_for_p0(&r);
            let fs = r["frames"].as_array().unwrap();
            assert_p0_frame(&r, &mut b, &fs[0], false);
            for f in &fs[1..] {
                assert_p0_frame(&r, &mut b, f, true);
            }
            assert_eq!(
                b.units()[champion_index(&b, "BASTION_JOB")].max_health(),
                if variant == "equipped" { 14 } else { 10 }
            );
        }
        for variant in ["mixed", "boundary", "no-revenge", "control"] {
            let r = find_record(P0_FIXTURE, "pearlescent_armor", variant);
            let (setup, mut party) = (setup_for(&r), party_for_fixture(&r, true, true));
            let seed = r["seed"].as_u64().unwrap();
            let mut b = LegendBattle::from_party_deferred(
                setup,
                Pcg32::new(seed),
                Pcg32::new(seed),
                &mut party,
            )
            .unwrap();
            for row in r["prestart"]["units"].as_array().unwrap() {
                if let Some(i) = b.units()[..3]
                    .iter()
                    .position(|u| u.job_id() == row["job"].as_str().unwrap())
                {
                    let u = &mut b.units_mut()[i];
                    u.health = row["hp"].as_u64().unwrap() as u16;
                    u.max_health = row["max"].as_u64().unwrap() as u16;
                    u.revenge = row["modifiers"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|p| p[0] == "REVENGE")
                        .map_or(0, |p| p[1].as_u64().unwrap() as u16);
                }
            }
            b.start_turn_for_fixture();
            for row in r["turn_start"]["after"].as_array().unwrap() {
                let u = b.units()[champion_index(&b, row[0].as_str().unwrap())];
                assert_eq!(
                    (u.health(), u.max_health()),
                    (
                        row[1].as_u64().unwrap() as u16,
                        row[2].as_u64().unwrap() as u16
                    )
                );
            }
        }
        for (v1, v2, expected) in [
            ("cast", "control", (11, 12, 7, 8)),
            ("ally-cast", "ally-control", (10, 11, 7, 8)),
        ] {
            let (r1, r2) = (
                find_record(P0_FIXTURE, "speaker_of_the_flame", v1),
                find_record(P0_FIXTURE, "speaker_of_the_flame", v2),
            );
            let (mut b1, mut b2) = (battle_for_p0(&r1), battle_for_p0(&r2));
            for (r, b) in [(&r1, &mut b1), (&r2, &mut b2)] {
                let fs = r["frames"].as_array().unwrap();
                assert_p0_frame(r, b, &fs[0], false);
                for f in &fs[1..] {
                    assert_p0_frame(r, b, f, true);
                }
            }
            assert_eq!(
                (
                    unit_hp(&b1, "UNICORN_JOB"),
                    unit_hp(&b2, "UNICORN_JOB"),
                    unit_hp(&b1, "ACOLYTE_JOB"),
                    unit_hp(&b2, "ACOLYTE_JOB")
                ),
                expected
            );
        }
    }

    #[test]
    fn framework_primitives_work_end_to_end() {
        let setup = LegendSetup::from_seed(46).encounter(0, 0).unwrap();
        let mut b =
            LegendBattle::from_setup(setup.clone(), Pcg32::new(46), Pcg32::new(46)).unwrap();
        let mk = |id| UpgradeEntry {
            owner: 0,
            meta_idx: catalog().index_of(id).unwrap(),
        };
        UpgradeCtx::new(&mut b, mk("PERFECT_BLACK"), 1, 0).request_piercing(true);
        assert_eq!(b.intercept_piercing, Some(true));
        UpgradeCtx::new(&mut b, mk("POLYMATH"), 0, 0).add_modifier_batch(&[
            (0, Modifier::Haste, 2),
            (1, Modifier::Haste, 1),
            (2, Modifier::Haste, 3),
        ]);
        assert_eq!(
            (b.units()[0].haste, b.units()[1].haste, b.units()[2].haste),
            (2, 1, 3)
        );
        UpgradeCtx::new(&mut b, mk("FOLK_HERO"), 0, 0).add_player_template_bonus(1);
        b.cast_scroll("SPELL_RUSH");
        assert_eq!((b.units()[0].haste, b.units()[0].speed_up()), (4, 0));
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
        let mut ctx = UpgradeCtx::new(&mut b2, mk("REVISION"), 0, 0);
        assert!(ctx.cast_party_scroll(0) && !ctx.cast_party_scroll(3));
        assert_eq!(b2.take_scroll_cast_requests(), vec![0]);
    }

    #[test]
    fn all_216_upgrades_preserve_battle_invariants_under_random_rollouts() {
        let champs = legend_champions();
        let mut s = 0x5EED_CAFE_BABE_1234u64;
        let mut next = || {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        for (idx, meta) in catalog().entries.iter().enumerate() {
            let owner = champs.iter().find(|c| c.id == meta.data.owner).unwrap();
            let mut roster = ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"];
            roster[owner.role] = owner.id.as_str();
            let seed = 42 + idx as u64;
            let setup = LegendSetup::from_seed(seed).encounter(0, 0).unwrap();
            let mut party = LegendParty::new(seed, roster, owner.role, true).unwrap();
            party.equip_for_fixture(owner.id.as_str(), meta.id);
            let mut b =
                LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party)
                    .unwrap();
            for step in 0..24 {
                let (blocked, mut occ, mut ca, mut aa) = (b.blocked_tiles(), 0u32, 0, 0);
                for (i, u) in b.units().iter().enumerate() {
                    assert!(
                        usize::from(u.tile()) < TILE_COUNT
                            && u.max_health() >= 1
                            && u.health() <= u.max_health()
                    );
                    if u.health() != 0 {
                        let bit = 1u32 << u.tile();
                        assert_eq!((occ | blocked) & bit, 0, "{} step {step}", meta.id);
                        occ |= bit;
                        if i < PARTY_SIZE {
                            ca += 1;
                        } else if !u.is_minion() {
                            aa += 1;
                        }
                    }
                }
                assert_eq!(b.upgrade_event_depth, 0);
                if b.outcome() != Outcome::Ongoing {
                    break;
                }
                assert!(ca > 0 && aa > 0, "{} step {step}", meta.id);
                let legal: Vec<u16> = b.legal_actions().iter().collect();
                b.step(legal[(next() as usize) % legal.len()]).unwrap();
            }
        }
    }
}
