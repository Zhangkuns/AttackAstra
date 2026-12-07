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
use crate::{BitIndexes, TILE_COUNT};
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
const BIT_INTERCEPT: u32 = 1 << 29;
const BIT_STATS: u32 = 1 << 30;
const BIT_ABILITIES: u32 = 1 << 31;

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
            .map(|p| self.by_id[p].1)
    }
}

struct UpgradeMeta {
    id: &'static str,
    batch: u8,
    skill_replacement: Option<&'static str>,
    parsed_mod: [Option<(Modifier, i16)>; 2],
    mod_val: [Option<i16>; 2],
    res_val: [Option<i16>; 2],
    event_mask: u32,
    data: UpgradeData,
}

fn static_mask(id: &str) -> u32 {
    const FLUSH: u32 =
        EVT_BATTLE_START | EVT_TURN_START | EVT_TURN_END | EVT_SKILL_EXECUTION | EVT_SPELL_CAST;
    const GROUPS: &[(u32, &str)] = &[
        (
            EVT_BATTLE_START,
            "BRAND HEAVYWEIGHT NIGHT_WATCH SCARECROW THAW SHIELD_TOSS SNIPER BLACK_MAGIC QUIETUS SOUL_ORB ANCIENT_CONDUIT",
        ),
        (
            EVT_TURN_START,
            "AGAINST_THE_ODDS BERSERKER_ROOT BATTLE_BOOTS CELESTIAL_BEACON COUNTER DEUS_EX_MACHINA DRAFTING_KIT FASTING LEY_LINE MAUSOLEUM_TORCH MITHRIL_MAIL MUNITIONS_CACHE NOCTURNAL PEARLESCENT_ARMOR RELENTLESS REVISION TIMELESS_TOTEM VOLATILE QUIETUS SOUL_ORB ANCIENT_CONDUIT MEDITATION ZEAL UNLEASH NIMBUS TRAVELERS_LOG",
        ),
        (
            EVT_TURN_END,
            "ASH_KEY CLAUSTROPHOBIA CONGREGATION CONQUERORS_HELM DIPLOMACY FORMATION HELPING_HAND SERVITUDE SHADOWCLOAK SIEGE_WAGON VOLCANICS VOLLEY",
        ),
        (EVT_MINION_WAVE, "SABOTAGE"),
        (
            EVT_SPELL_CAST,
            "ATMOS BLIZZARD CENSOR DISRUPTOR DOUBLECAST FIRESTARTER LIBRARY_OBELISK NECRONOMICON RECALL RUNE_OF_RESONANCE SPELLBLADE TAX WARHORN WEATHERVANE BLACK_MAGIC QUIETUS SOUL_ORB MEDITATION ZEAL UNLEASH NIMBUS SNARE CONSULTATION REALM_MAP",
        ),
        (
            EVT_SPELL_GAIN,
            "ABACUS KINETICS RUNIC_HAMMER SKEPTICISM WINDUP_GEARBOX",
        ),
        (
            EVT_SKILL_EXECUTION,
            "ACROBATICS ADRENALINE ASTRONOMY AURORA AVALANCHE BATON_PASS BRAIN_SCREWS BUTTERFLY_WING CALISTHENICS CAMOUFLAGE CANONIZE CHAIN_LIGHTNING CONFLUENCE DANCE_OF_DEATH DEMAGOGUE DREAMCATCHER EN_GARDE ESPERS_MARK FIST_WRAPS FLOAT FRENZY HUNGER ICE_WITCH ICICLES IMMOLATE IMPALE INDIGNATION LANDMINES NOMAD OASIS_CRYSTAL PEST_CONTROL POLLINATION POWER_SURGE PUPPET QUAKE_BOOTS ROOT_OF_THE_FIRST RUBY_VINTAGE SCHISM SCRAPPY SHOCKWAVE SILVER_COMPASS SILVER_TONGUE SINGING_BOWL SPARROW_SONG SPHERECRAFT TOAD_SKIN TOXIC WITHER WRECKING_BALL QUIETUS SOUL_ORB ANCIENT_CONDUIT MEDITATION ZEAL UNLEASH SNARE",
        ),
        (
            EVT_DAMAGE,
            "BLOODHOUND BREAK EXORCISE GRUDGE PACK_TACTICS REVERB THROWING_DAGGERS TRACER VENGEANCE ANCIENT_CONDUIT",
        ),
        (
            EVT_DEATH,
            "APOTROPAIC_WARD BATTLEFIELD_MEMORIAL BLASPHEMY BOUNTY DODGE FERTILIZER FIRECRACKERS IMPACT_CRATER JADE_TOMAHAWK MASK_OF_RAGE ONYX PILLAGE SAINTHOOD SCAVENGE SELF_DESTRUCT SHATTER VAMPIRISM WARLORD_BANNER WINDWOLF SNIPER QUIETUS SOUL_ORB TRAVELERS_LOG CORTEGE",
        ),
        (
            EVT_MINION_AGGREGATE,
            "QUIETUS SOUL_ORB CONSULTATION REALM_MAP",
        ),
        (EVT_HEAL_BATCH, "GREEN_THUMB SPRING_FORTH"),
        (EVT_MODIFIER_BATCH, "POLYMATH"),
        (EVT_BATTLE_END, "BLACK_MAGIC"),
        (
            EVT_ENEMY_SPAWN,
            "OATHBOUND PYROKINESIS SHORT_FUSE SUPERSTITION",
        ),
        (
            EVT_UNIT_EXECUTION,
            "ABSORB_ELEMENTS OFFERING RECYCLE SADISM",
        ),
        (EVT_HEAL, "VIPER_BITE PORCUPINE_QUILL BLACK_ROSE"),
        (
            EVT_MODIFIER_CHANGE,
            "BAIT BARRIER_BURST CONSTITUTION CORNUCOPIA DAWN_MIRROR DISPEL GLEAM NOXSTEEL_PLATE STATIC_SHIELD THAW SHIELD_TOSS POLYMATH",
        ),
        (
            EVT_OBSTACLE_DESTRUCTION,
            "SANDSTORM TINKER_TOOLS REFORESTATION",
        ),
        (
            FLUSH,
            "REFORESTATION CORTEGE VIPER_BITE PORCUPINE_QUILL BLACK_ROSE",
        ),
        (
            BIT_INTERCEPT,
            "PERFECT_BLACK CRUMPLE COUNTERSPELL FLICKER OVERWATCH STATIC_DISCHARGE SCRIMSHAW CONSTITUTION",
        ),
        (
            BIT_STATS,
            "HEAVYWEIGHT BRAND DRYAD RABBIT_FOOT TITANIC_STRENGTH ABOMINATION STYGIAN_SHACKLE RELENTLESS",
        ),
        (
            BIT_ABILITIES,
            "HEAVYWEIGHT MUNITIONS_CACHE SABOTAGE SHORT_FUSE DRYAD REFORESTATION DREAMCATCHER FORGOTTEN_CIPHER ABOMINATION CAMOUFLAGE GLOOM STYGIAN_SHACKLE FIST_WRAPS FOLK_HERO",
        ),
    ];
    GROUPS
        .iter()
        .filter(|(_, ids)| ids.split_ascii_whitespace().any(|s| s == id))
        .fold(0, |m, &(b, _)| m | b)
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
                let t = &data.templates;
                let parsed_mod = [
                    parse_m(t.modifier_template_1.as_ref()),
                    parse_m(t.modifier_template_2.as_ref()),
                ];
                let mod_val = [
                    t.modifier_template_1.as_ref().map(|r| r.value),
                    t.modifier_template_2.as_ref().map(|r| r.value),
                ];
                let res_val = [
                    t.resource_template_1.as_ref().map(|r| r.value),
                    t.resource_template_2.as_ref().map(|r| r.value),
                ];
                let batch = match data.owner.as_str() {
                    "BOMBARD_JOB" | "TYRANT_JOB" => 1,
                    "ACOLYTE_JOB" | "DRUID_JOB" => 2,
                    "ORACLE_JOB" | "SORCERER_JOB" => 3,
                    "GLADIATOR_JOB" | "ARCHITECT_JOB" => 4,
                    "BUTCHER_JOB" | "HUNTER_JOB" => 5,
                    _ => 0,
                };
                UpgradeMeta {
                    id,
                    batch,
                    skill_replacement,
                    parsed_mod,
                    mod_val,
                    res_val,
                    event_mask: static_mask(id),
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
    cat.index_of(id).map(|i| &cat.entries[usize::from(i)].data)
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
    pub(super) b: &'a mut LegendBattle,
    pub(super) owner: usize,
    pub(super) id: &'static str,
    meta: &'static UpgradeMeta,
    pub(super) depth: u8,
    pub(super) slot: usize,
}

#[allow(dead_code)]
impl<'a> UpgradeCtx<'a> {
    #[inline]
    fn new(b: &'a mut LegendBattle, entry: UpgradeEntry, depth: u8, slot: usize) -> Self {
        let meta = &catalog().entries[usize::from(entry.meta_idx)];
        Self {
            b,
            owner: usize::from(entry.owner),
            id: meta.id,
            meta,
            depth,
            slot,
        }
    }

    pub(super) fn unit(&self, i: usize) -> &super::LegendUnit {
        &self.b.units[i]
    }
    pub(super) fn rng_bounded(&mut self, len: usize) -> usize {
        if len <= 1 {
            0
        } else {
            self.b.rng.bounded(len as u32) as usize
        }
    }
    pub(super) fn random_of<T: Copy>(&mut self, list: &[T]) -> Option<T> {
        (!list.is_empty()).then(|| list[self.rng_bounded(list.len())])
    }
    pub(super) fn scratch(&self) -> i32 {
        self.b.upgrade_memory[self.slot].scratch
    }
    pub(super) fn set_scratch(&mut self, v: i32) {
        self.b.upgrade_memory[self.slot].scratch = v;
    }
    pub(super) fn add_scratch(&mut self, d: i32) {
        self.set_scratch(self.scratch().saturating_add(d));
    }
    pub(super) fn once_this_turn(&mut self, bit: u8) -> bool {
        let f = &mut self.b.upgrade_memory[self.slot].turn_flags;
        let hit = *f & (1 << bit) == 0;
        *f |= 1 << bit;
        hit
    }
    pub(super) fn scroll_slots_free(&self) -> usize {
        self.b
            .scroll_inventory
            .iter()
            .filter(|s| s.is_none())
            .count()
    }
    pub(super) fn gain_scroll_if_room(&mut self, id: &'static str) -> bool {
        self.b.scroll_space_available() && {
            self.b.upgrade_scrolls.push(id);
            true
        }
    }
    pub(super) fn gain_scroll_lvl(&mut self, lv: u8) -> bool {
        self.scroll_slots_free() != 0 && {
            self.b.upgrade_scroll_levels.push(lv);
            true
        }
    }
    pub(super) fn center_tile(&self) -> usize {
        self.b
            .board
            .coords
            .iter()
            .position(|&c| c == [3, 0])
            .expect("board centre")
    }
    pub(super) fn empty_tiles(&self) -> Vec<u8> {
        BitIndexes(((1 << TILE_COUNT) - 1) & !(self.b.occupancy() | self.b.blocked))
            .map(|t| t as u8)
            .collect()
    }
    pub(super) fn add_obstacles(&mut self, tiles: u32) {
        self.b.blocked |= tiles & !(self.b.blocked | self.b.occupancy());
    }
    pub(super) fn allow_move_again(&mut self, i: usize) -> bool {
        self.b.upgrade_refresh_skill(i)
    }
    pub(super) fn dmg_t(&self, s: usize) -> u16 {
        self.meta.data.damage(s).unwrap_or(0)
    }
    pub(super) fn dmg_or(&self, s: usize, d: u16) -> u16 {
        self.meta.data.damage(s).unwrap_or(d)
    }
    pub(super) fn hp_t(&self, s: usize) -> u16 {
        self.meta.data.health(s).unwrap_or(0)
    }
    pub(super) fn hp_or(&self, s: usize, d: u16) -> u16 {
        self.meta.data.health(s).unwrap_or(d)
    }
    pub(super) fn mod_template(&self, s: usize) -> Option<(Modifier, i16)> {
        self.meta.parsed_mod.get(s.wrapping_sub(1)).copied()?
    }
    pub(super) fn mod_or(&self, s: usize, d: Modifier) -> (Modifier, i16) {
        self.mod_template(s).unwrap_or((d, self.mod_val(s, 1)))
    }
    pub(super) fn mod_val(&self, s: usize, d: i16) -> i16 {
        self.meta
            .mod_val
            .get(s.wrapping_sub(1))
            .copied()
            .flatten()
            .unwrap_or(d)
    }
    pub(super) fn res_val(&self, s: usize, d: i16) -> i16 {
        self.meta
            .res_val
            .get(s.wrapping_sub(1))
            .copied()
            .flatten()
            .unwrap_or(d)
    }
    pub(super) fn add_max_health(&mut self, i: usize, delta: i16) {
        let u = &mut self.b.units[i];
        let full = u.health == u.max_health;
        u.max_health =
            (i16::try_from(u.max_health).unwrap_or(i16::MAX) + delta).clamp(1, i16::MAX) as u16;
        if full || u.health > u.max_health {
            u.health = u.max_health;
        }
    }
    pub(super) fn damage(&mut self, i: usize, amt: u16) -> u16 {
        self.b.upgrade_damage(i, amt, false)
    }
    pub(super) fn execute(&mut self, i: usize) {
        self.b.upgrade_execute(i);
    }
    pub(super) fn damage_event(&mut self, ts: Vec<(usize, u16)>, piercing: bool) -> u16 {
        self.b.upgrade_apply_event_damage(ts, piercing)
    }
    pub(super) fn dmg_each(
        &mut self,
        ts: impl IntoIterator<Item = usize>,
        amt: u16,
        p: bool,
    ) -> bool {
        let v: Vec<_> = ts.into_iter().map(|i| (i, amt)).collect();
        !v.is_empty() && {
            self.b.upgrade_apply_event_damage(v, p);
            true
        }
    }
    pub(super) fn mod_each(
        &mut self,
        ts: impl IntoIterator<Item = usize>,
        m: Modifier,
        v: i16,
    ) -> bool {
        let list: Vec<_> = ts.into_iter().collect();
        for &i in &list {
            self.add_modifier(i, m, v);
        }
        !list.is_empty()
    }
    pub(super) fn heal_each(&mut self, ts: impl IntoIterator<Item = usize>, amt: u16) -> bool {
        let list: Vec<_> = ts.into_iter().collect();
        for &i in &list {
            self.b.heal_living(i, amt);
        }
        !list.is_empty()
    }
    pub(super) fn exec_each(&mut self, ts: impl IntoIterator<Item = usize>) -> bool {
        let list: Vec<_> = ts.into_iter().collect();
        for &i in &list {
            self.b.upgrade_execute(i);
        }
        !list.is_empty()
    }
    pub(super) fn add_modifier(&mut self, i: usize, m: Modifier, v: i16) {
        self.b.upgrade_add_modifier(i, m, v, self.depth);
    }
    pub(super) fn grant_mod(&mut self, i: usize, slot: usize) -> bool {
        self.mod_template(slot).is_some_and(|(m, v)| {
            self.add_modifier(i, m, v);
            true
        })
    }
    pub(super) fn living_job(&self, job: Job) -> Option<usize> {
        self.b
            .units
            .iter()
            .position(|u| u.health != 0 && u.job == job)
    }
    pub(super) fn living_champions(&self) -> impl Iterator<Item = usize> + '_ {
        (0..PARTY_SIZE).filter(|&i| self.b.units[i].health != 0)
    }
    pub(super) fn has_upgrade(&self, id: &str) -> bool {
        self.b.upgrades.entries().iter().any(|e| e.id() == id)
    }
    pub(super) fn adjacent_mask(&self, i: usize) -> u32 {
        self.b.board.neighbors[usize::from(self.b.units[i].tile)]
    }
    pub(super) fn adj_pair(&self, a: usize, b: usize) -> bool {
        self.adjacent_mask(a) & (1 << self.b.units[b].tile) != 0
    }
    pub(super) fn adjacent_units(&self, i: usize) -> Vec<usize> {
        let area = self.adjacent_mask(i);
        (0..self.b.units.len())
            .filter(|&o| {
                o != i && self.b.units[o].health != 0 && area & (1 << self.b.units[o].tile) != 0
            })
            .collect()
    }
    pub(super) fn adjacent_enemies(&self, i: usize) -> Vec<usize> {
        self.adjacent_units(i)
            .into_iter()
            .filter(|&o| o >= PARTY_SIZE)
            .collect()
    }
    pub(super) fn adjacent_astrals(&self, i: usize) -> Vec<usize> {
        self.adjacent_units(i)
            .into_iter()
            .filter(|&o| o >= PARTY_SIZE && self.b.units[o].job.is_astral())
            .collect()
    }
    pub(super) fn living_astrals(&self) -> Vec<usize> {
        (PARTY_SIZE..self.b.units.len())
            .filter(|&i| self.b.units[i].health != 0 && self.b.units[i].job.is_astral())
            .collect()
    }
    pub(super) fn living_minions(&self) -> Vec<usize> {
        (PARTY_SIZE..self.b.units.len())
            .filter(|&i| self.b.units[i].health != 0 && self.b.units[i].job.is_minion())
            .collect()
    }
    pub(super) fn highest_health_astrals(&self) -> Vec<usize> {
        let asts = self.living_astrals();
        let best = asts
            .iter()
            .map(|&i| self.b.units[i].health)
            .max()
            .unwrap_or(0);
        asts.into_iter()
            .filter(|&i| self.b.units[i].health == best)
            .collect()
    }
    pub(super) fn rand_minion_and_astral(&mut self, dmg: u16) -> bool {
        let (mins, asts) = (self.living_minions(), self.living_astrals());
        let ts: Vec<_> = self
            .random_of(&mins)
            .into_iter()
            .chain(self.random_of(&asts))
            .collect();
        self.dmg_each(ts, dmg, false)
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
    if !battle.upgrades.wants(BIT_STATS) {
        return;
    }
    let set = battle.upgrades;
    for (slot, &entry) in set.entries().iter().enumerate() {
        if catalog().entries[usize::from(entry.meta_idx)].event_mask & BIT_STATS == 0 {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, 0, slot);
        match ctx.id {
            "BRAND" => {
                let loss = -(ctx.hp_t(1) as i16);
                for i in 0..PARTY_SIZE {
                    ctx.add_max_health(i, loss);
                }
            }
            "TITANIC_STRENGTH" | "HEAVYWEIGHT" => ctx.add_max_health(ctx.owner, ctx.hp_t(1) as i16),
            "RELENTLESS" | "ABOMINATION" => ctx.add_max_health(ctx.owner, -(ctx.hp_t(1) as i16)),
            "RABBIT_FOOT" => ctx.b.units[ctx.owner].move_range_bonus += ctx.res_val(1, 1).max(0),
            "DRYAD" => ctx.b.units[ctx.owner].move_range_bonus -= ctx.res_val(1, 1).max(0),
            "STYGIAN_SHACKLE" => ctx.b.units[ctx.owner].move_range_bonus -= 1,
            _ => {}
        }
    }
}

pub(super) fn apply_abilities(battle: &mut LegendBattle) {
    if !battle.upgrades.wants(BIT_ABILITIES) {
        return;
    }
    let set = battle.upgrades;
    for (slot, &entry) in set.entries().iter().enumerate() {
        if catalog().entries[usize::from(entry.meta_idx)].event_mask & BIT_ABILITIES == 0 {
            continue;
        }
        let ctx = UpgradeCtx::new(battle, entry, 0, slot);
        match ctx.id {
            "HEAVYWEIGHT" | "REFORESTATION" | "FIST_WRAPS" | "CAMOUFLAGE" => {
                ctx.b.units[ctx.owner].ignore_obstacles = true;
            }
            "MUNITIONS_CACHE" | "SHORT_FUSE" => {
                ctx.b.bomb_damage_bonus = ctx.b.bomb_damage_bonus.saturating_add(ctx.dmg_t(1));
                ctx.b.execute_death_responses |= ctx.id == "SHORT_FUSE";
            }
            "SABOTAGE" => ctx.b.execute_death_responses = true,
            "DRYAD" => {
                let d = ctx.dmg_or(1, 2);
                ctx.b.units[ctx.owner].skill_damage_1_bonus = ctx.b.units[ctx.owner]
                    .skill_damage_1_bonus
                    .saturating_add(d);
            }
            "FORGOTTEN_CIPHER" => {
                let d = ctx.dmg_t(1);
                ctx.b.level3_scroll_damage_bonus =
                    ctx.b.level3_scroll_damage_bonus.saturating_add(d);
            }
            "DREAMCATCHER" => {
                for i in ctx.living_champions().collect::<Vec<_>>() {
                    ctx.b.units[i].summons_repeatable = true;
                }
            }
            "FOLK_HERO" => {
                ctx.b.player_template_bonus = ctx.b.player_template_bonus.saturating_add(1)
            }
            "ABOMINATION" | "STYGIAN_SHACKLE" => {
                let d = ctx.dmg_t(1);
                ctx.b.units[ctx.owner].skill_damage_2_bonus = ctx.b.units[ctx.owner]
                    .skill_damage_2_bonus
                    .saturating_add(d);
            }
            "GLOOM" => {
                let amt = ctx.hp_t(1) as i16;
                for i in 0..PARTY_SIZE {
                    ctx.b.units[i].execute_threshold_bonus =
                        ctx.b.units[i].execute_threshold_bonus.saturating_add(amt);
                }
            }
            _ => {}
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
        let meta = &cat.entries[usize::from(entry.meta_idx)];
        if (meta.event_mask & bit) == 0 {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, depth, slot);
        handled |= match meta.batch {
            0 => knight_templar_bastion::respond(&mut ctx, event),
            1 => knight_bombard_tyrant::respond(&mut ctx, event),
            2 => mage_acolyte_druid::respond(&mut ctx, event),
            3 => mage_oracle_sorcerer::respond(&mut ctx, event),
            4 => rogue_gladiator_architect::respond(&mut ctx, event),
            _ => rogue_butcher_hunter::respond(&mut ctx, event),
        };
    }
    battle.upgrade_event_depth = depth - 1;
    handled
}

#[inline(always)]
pub(super) fn intercept(battle: &mut LegendBattle, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if !battle.upgrades.wants(BIT_INTERCEPT) || battle.upgrade_event_depth >= MAX_EVENT_DEPTH {
        return false;
    }
    intercept_slow(battle, event, amount)
}

#[cold]
fn intercept_slow(battle: &mut LegendBattle, event: &UpgradeEvent, amount: &mut u16) -> bool {
    let UpgradeEvent::Damage {
        target,
        amount: ev_amt,
        piercing,
        source,
        cause,
        ..
    } = event
    else {
        return false;
    };
    let (len, entries) = (usize::from(battle.upgrades.len), battle.upgrades.entries);
    let depth = battle.upgrade_event_depth + 1;
    battle.upgrade_event_depth = depth;
    let (mut consumed, cat) = (false, catalog());
    for (slot, &entry) in entries[..len].iter().enumerate() {
        if cat.entries[usize::from(entry.meta_idx)].event_mask & BIT_INTERCEPT == 0 {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, depth, slot);
        consumed |= match ctx.id {
            "CRUMPLE" if *source == Some(ctx.owner) && *cause == DamageSource::Basic(ctx.owner) => {
                *amount = amount.saturating_add(ctx.unit(*target).mark);
                false
            }
            "SCRIMSHAW" if matches!(cause, DamageSource::Scroll(_)) => {
                *amount = amount.saturating_add(ctx.unit(*target).mark);
                false
            }
            "PERFECT_BLACK" if matches!(cause, DamageSource::Scroll(_)) => {
                ctx.b.intercept_piercing = Some(true);
                false
            }
            "CONSTITUTION"
                if *target < PARTY_SIZE && *amount > 0 && *cause == DamageSource::Modifier =>
            {
                *amount = ctx.dmg_or(1, 1);
                false
            }
            "COUNTERSPELL"
                if *target < PARTY_SIZE
                    && *amount > 0
                    && !*piercing
                    && matches!(cause, DamageSource::Scroll(_)) =>
            {
                *amount = 0;
                true
            }
            "FLICKER"
                if *target == ctx.owner
                    && *amount > 0
                    && matches!(cause, DamageSource::Basic(a) | DamageSource::Summon(a) if *a < PARTY_SIZE && *a != ctx.owner) =>
            {
                *amount = 0;
                true
            }
            "OVERWATCH" if *target >= PARTY_SIZE && *ev_amt > 0 => {
                let u = *ctx.unit(*target);
                let dealt = if !*piercing && matches!(u.job, Job::Gargoyle | Job::Lich) {
                    *ev_amt / 2
                } else {
                    *ev_amt
                };
                if u.health != 0
                    && !u.job.is_minion()
                    && (!u.protect || *piercing)
                    && dealt >= u.health
                    && u.mark >= 1
                {
                    let ts: Vec<_> = ctx
                        .living_astrals()
                        .into_iter()
                        .filter(|&i| i != *target)
                        .collect();
                    ctx.mod_each(ts, Modifier::Mark, u.mark as i16);
                }
                false
            }
            "STATIC_DISCHARGE" if *target < PARTY_SIZE && *ev_amt > 0 && !*piercing => {
                let (u, dmg) = (*ctx.unit(*target), ctx.dmg_t(1));
                if u.health != 0 && u.protect && dmg != 0 {
                    ctx.rand_minion_and_astral(dmg);
                }
                false
            }
            _ => false,
        };
        if consumed {
            break;
        }
    }
    battle.upgrade_event_depth = depth - 1;
    consumed
}

#[inline]
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    let Some(upg) = ctx.upgrade else { return };
    match upg {
        "FLAMETONGUE" => {
            let u = ctx.battle.units[ctx.actor];
            let moved = ctx
                .moved
                .iter()
                .fold(0u32, |m, &i| m | (1 << ctx.battle.units[i].tile));
            let mv_dmg =
                3 + u.skill_damage_1_bonus + u16::from(ctx.path_len) + u.skill_damage_2_bonus;
            for (t, d) in ctx.damage.iter_mut().enumerate().filter(|(_, d)| **d != 0) {
                *d = if moved & (1 << t) != 0 {
                    mv_dmg
                } else {
                    d.saturating_add(1)
                };
            }
        }
        "SHIELDMASTER"
            if ctx.battle.units[..PARTY_SIZE]
                .iter()
                .any(|u| u.health != 0 && u.protect) =>
        {
            for d in ctx.damage.iter_mut().filter(|d| **d != 0) {
                *d = d.saturating_add(2);
            }
        }
        "CALISTHENICS" => {
            for d in ctx.damage.iter_mut().filter(|d| **d != 0) {
                *d = d.saturating_add(1);
            }
        }
        "OPTIMIZE" => {
            for (t, d) in ctx.damage.iter_mut().enumerate().filter(|(_, d)| **d != 0) {
                *d = d.saturating_add(
                    (ctx.battle.blocked & ctx.battle.board.neighbors[t]).count_ones() as u16,
                );
            }
        }
        "USURPER" => {
            ctx.piercing = true;
            let ah = ctx.battle.units[ctx.actor].health;
            for u in ctx.battle.units.iter() {
                if u.health > ah && ctx.damage[usize::from(u.tile)] != 0 {
                    ctx.damage[usize::from(u.tile)] =
                        ctx.damage[usize::from(u.tile)].saturating_add(2);
                }
            }
        }
        "POLLINATION" => {
            for u in &ctx.battle.units[..PARTY_SIZE] {
                if u.health != 0 && ctx.area & (1 << u.tile) != 0 {
                    ctx.damage[usize::from(u.tile)] = 0;
                }
            }
        }
        "SPEAKER_OF_THE_FLAME" => {
            for u in &ctx.battle.units[PARTY_SIZE..] {
                if u.health != 0 && ctx.area & (1 << u.tile) != 0 {
                    ctx.damage[usize::from(u.tile)] =
                        ctx.damage[usize::from(u.tile)].saturating_add(1);
                }
            }
            let at = usize::from(ctx.battle.units[ctx.actor].tile);
            ctx.damage[at] = ctx.damage[at].saturating_add(1);
        }
        "ENLIGHTENMENT" => {
            let targets = ctx.damage.iter().filter(|&&d| d != 0).count() as u16;
            if targets == 0 {
                return;
            }
            let u = &ctx.battle.units[ctx.actor];
            let buffs = u16::from(u.protect)
                + u16::from(u.haste != 0)
                + u16::from(u.speed_up != 0)
                + u16::from(u.revenge != 0)
                + u16::from(u.rebirth)
                + u16::from(u.damage_up != 0)
                + u16::from(u.health_up != 0);
            for d in ctx.damage.iter_mut().filter(|d| **d == 1 + targets) {
                *d = 1 + 2 * buffs;
            }
        }
        "PROPHECY" => {
            let Some(dest) = ctx.destination else { return };
            let (occ, board) = (ctx.battle.occupancy(), ctx.battle.board);
            let (mut rays, mut singles) = (0u32, 0u32);
            for ray in board.directional_rays[dest] {
                let hits = ray & occ;
                if hits != 0 {
                    rays += 1;
                    if hits.is_power_of_two() {
                        singles |= hits;
                    }
                }
            }
            let mult = if rays == 1 { 2 } else { 1 };
            for (t, d) in ctx.damage.iter_mut().enumerate().filter(|(_, d)| **d != 0) {
                *d = (if singles & (1 << t) != 0 { 2 } else { 3 }) * mult;
            }
        }
        "NIMBUS" => {
            let Some(dest) = ctx.destination else { return };
            let Some(slot) = ctx
                .battle
                .upgrades
                .entries()
                .iter()
                .position(|e| usize::from(e.owner) == ctx.actor && e.id() == "NIMBUS")
            else {
                return;
            };
            let delta = 2
                * (ctx
                    .battle
                    .upgrade_memory
                    .get(slot)
                    .map_or(0, |m| m.scratch.max(0))
                    - 1);
            if delta == 0 {
                return;
            }
            let (occ, board) = (ctx.battle.occupancy(), ctx.battle.board);
            for ray in board.directional_rays[dest] {
                if let Some(t) = BitIndexes(ray & occ).min_by_key(|&t| board.distance[dest][t]) {
                    ctx.damage[t] = (i32::from(ctx.damage[t]) + delta).max(0) as u16;
                }
            }
        }
        _ => {}
    }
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
    pub(super) fn setup_for(r: &Value) -> LegendEncounter {
        let s = LegendSetup::from_seed(r["seed"].as_u64().unwrap())
            .encounter(
                r["region"].as_u64().unwrap() as usize,
                r["encounter"].as_u64().unwrap() as usize,
            )
            .unwrap();
        if let Some(b) = r.get("biome").and_then(Value::as_str) {
            assert_eq!(s.biome_id, b);
        }
        if let Some(i) = r.get("scenario_index").and_then(Value::as_u64) {
            assert_eq!(s.scenario_index, i as u16);
        }
        if let Some(n) = r.get("enemy_count").and_then(Value::as_u64) {
            assert_eq!(s.enemies.len(), n as usize);
        }
        s
    }
    pub(super) fn champion_index(b: &LegendBattle, job: &str) -> usize {
        b.units()[..PARTY_SIZE]
            .iter()
            .position(|u| u.job_id() == job)
            .unwrap()
    }
    pub(super) fn unit_hp(b: &LegendBattle, job: &str) -> u16 {
        b.units()
            .iter()
            .find(|u| u.job_id() == job)
            .unwrap()
            .health()
    }
    pub(super) fn base_skill_id(job: &str) -> &'static str {
        leak(&format!(
            "SKILL_{}_SKILL",
            job.strip_suffix("_JOB").unwrap_or(job)
        ))
    }
    pub(super) fn preset_targets(b: &LegendBattle, target: &str) -> Vec<usize> {
        let live = |i: usize| b.units()[i].health() != 0;
        if let Some(r) = target.strip_prefix("champion:") {
            return vec![r.parse().unwrap()];
        }
        if let Some(r) = target.strip_prefix("enemy:") {
            return (PARTY_SIZE..b.units().len())
                .filter(|&i| live(i) && b.units()[i].job.is_astral())
                .nth(r.parse().unwrap())
                .into_iter()
                .collect();
        }
        if let Some(r) = target.strip_prefix("minion:") {
            return (PARTY_SIZE..b.units().len())
                .filter(|&i| live(i) && b.units()[i].job.is_minion())
                .nth(r.parse().unwrap())
                .into_iter()
                .collect();
        }
        match target {
            "all_champions" => (0..PARTY_SIZE).filter(|&i| live(i)).collect(),
            "all_astrals" => (PARTY_SIZE..b.units().len())
                .filter(|&i| live(i) && b.units()[i].job.is_astral())
                .collect(),
            "all_units" => (0..b.units().len()).filter(|&i| live(i)).collect(),
            job => (0..b.units().len())
                .filter(|&i| live(i) && b.units()[i].job_id() == job)
                .collect(),
        }
    }
    pub(super) fn apply_presets(b: &mut LegendBattle, presets: &Value, minions: Option<bool>) {
        for p in presets.as_array().into_iter().flatten() {
            let target = p["target"].as_str().unwrap();
            if minions.is_some_and(|m| target.starts_with("minion:") != m) {
                continue;
            }
            for i in preset_targets(b, target) {
                let u = &mut b.units_mut()[i];
                if p.get("dead").and_then(Value::as_bool) == Some(true) {
                    u.health = 0;
                    continue;
                }
                if let Some(hp) = p.get("hp").and_then(Value::as_u64) {
                    u.health = (hp as u16).min(u.max_health());
                }
                for (id, v) in p
                    .get("modifiers")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                {
                    let v = v.as_i64().unwrap_or(0) as i16;
                    match Modifier::from_id(id).unwrap_or_else(|| panic!("mod {id}")) {
                        Modifier::Revenge => u.revenge = v.max(0) as u16,
                        Modifier::Mark => u.mark = v.max(0) as u16,
                        Modifier::Protect => u.protect = v > 0,
                        Modifier::Haste => u.haste = v.max(0) as u16,
                        Modifier::SpeedUp => u.speed_up = v.max(0) as u16,
                        Modifier::Fatigue => u.fatigue = v > 0,
                        Modifier::Poison => u.poison = v > 0,
                        Modifier::Curse => u.curse = v > 0,
                        Modifier::Confuse => u.confuse = v > 0,
                        Modifier::Rebirth => u.rebirth = v > 0,
                        Modifier::DamageUp => u.damage_up = v.max(0) as u16,
                        Modifier::DamageDown => u.damage_down = v.max(0) as u16,
                        _ => panic!("unhandled preset modifier {id}"),
                    }
                }
            }
        }
    }
    pub(super) fn unit_modifiers(u: &LegendUnit, dmg_down_name: &str) -> Vec<Value> {
        let mut out: Vec<Value> = [
            ("CONFUSE", u16::from(u.confuse)),
            ("CURSE", u16::from(u.curse)),
            (dmg_down_name, u.damage_down),
            ("DAMAGE_UP", u.damage_up),
            ("FATIGUE", u16::from(u.fatigue)),
            ("HASTE", u.haste),
            ("LUNGE_MODIFIER", u16::from(u.lunge)),
            ("MARK", u.mark),
            ("POISON", u16::from(u.poison)),
            ("PROTECT", u16::from(u.protect)),
            ("REBIRTH", u16::from(u.rebirth)),
            ("REVENGE", u.revenge),
            ("SPEED_UP", u.speed_up),
        ]
        .into_iter()
        .filter(|&(_, v)| v != 0)
        .map(|(k, v)| json!([k, v]))
        .collect();
        out.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
        out
    }
    pub(super) fn drain_scrolls(b: &mut LegendBattle, p: &mut LegendParty) {
        for _ in 0..8 {
            let (reqs, queued) = (b.take_random_scroll_requests(), b.take_upgrade_scrolls());
            if reqs.is_empty() && queued.is_empty() {
                return;
            }
            let mut gained = Vec::new();
            for lv in reqs {
                if let Some(id) = p.draw_scroll_for_upgrade(lv as usize)
                    && p.add_battle_scroll(id)
                {
                    gained.push(id);
                }
            }
            for id in queued {
                if p.add_battle_scroll(id) {
                    gained.push(id);
                }
            }
            if gained.is_empty() {
                return;
            }
            for id in gained {
                b.on_scroll_gained(id);
            }
            b.sync_scroll_inventory(p);
        }
    }
    pub(super) fn party_for_fixture(r: &Value, full: bool, clear_sum: bool) -> LegendParty {
        let jobs: [&'static str; PARTY_SIZE] =
            std::array::from_fn(|i| static_job(r["roster"][i].as_str().unwrap()));
        let mut p = LegendParty::new(
            r["seed"].as_u64().unwrap(),
            jobs,
            r["leader"].as_u64().unwrap() as usize,
            full,
        )
        .unwrap();
        for pair in r["equip"].as_array().into_iter().flatten() {
            let id = pair[1].as_str().unwrap();
            if catalog_entry(id).is_some() {
                p.equip_for_fixture(static_job(pair[0].as_str().unwrap()), static_upgrade(id));
            }
        }
        if let Some(inv) = r
            .get("initial_scrolls")
            .or_else(|| r.get("inventory"))
            .and_then(Value::as_array)
        {
            p.set_scrolls_for_fixture(std::array::from_fn(|i| {
                inv.get(i).and_then(Value::as_str).map(leak)
            }));
        } else if let Some(sp) = r.get("spells").and_then(Value::as_array) {
            let mut slots = *p.scrolls();
            for (i, s) in sp.iter().enumerate().take(4) {
                if let Some(id) = s.as_str() {
                    slots[i] = Some(leak(id));
                }
            }
            p.set_scrolls_for_fixture(slots);
        }
        match r.get("summons").and_then(Value::as_array) {
            Some(list) => {
                for s in list {
                    let owner = match &s[0] {
                        Value::Number(n) => n.as_u64().unwrap() as usize,
                        v => jobs
                            .iter()
                            .position(|x| *x == static_job(v.as_str().unwrap()))
                            .unwrap(),
                    };
                    p.add_summon_for_fixture(owner, leak(s[1].as_str().unwrap()));
                }
            }
            None if clear_sum => p.clear_summons_for_fixture(),
            None => {}
        }
        p
    }
    pub(super) fn sk0(actor: usize, skill: SkillKind) -> UpgradeEvent {
        sk_evt(actor, skill, vec![], vec![], 0, 0, false, 0)
    }
    pub(super) fn sk_ad(actor: usize, skill: SkillKind, ad: u16) -> UpgradeEvent {
        sk_evt(actor, skill, vec![], vec![], ad, 0, true, 0)
    }
    pub(super) fn sk_mv(
        actor: usize,
        skill: SkillKind,
        moved: Vec<usize>,
        obs: u32,
    ) -> UpgradeEvent {
        sk_evt(actor, skill, moved, vec![], 0, 0, true, obs)
    }
    pub(super) fn sk_dm(actor: usize, skill: SkillKind, damaged: Vec<usize>) -> UpgradeEvent {
        sk_evt(actor, skill, vec![], damaged, 0, 0, true, 0)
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
        destroyed_obstacles: u32,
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
            destroyed_obstacles,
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
        full: bool,
        clear_sum: bool,
    ) -> (LegendBattle, LegendParty) {
        let (mut p, s) = (
            party_for_fixture(r, full, clear_sum),
            r["seed"].as_u64().unwrap(),
        );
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
        assert_eq!(
            head,
            if style == OracleStyle::Gladiator {
                st.clone()
            } else {
                json!([st[0], st[1], st[2], st[3]])
            },
            "{lbl}"
        );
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
                let (u, [x, y]) = (
                    &b.units()[i],
                    b.board().coords[usize::from(b.units()[i].tile())],
                );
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
        let mut xs: Vec<&LegendUnit> = b.units()[n..].iter().filter(|u| u.health() != 0).collect();
        xs.sort_unstable_by_key(|u| u.tile());
        let ex: Vec<Value> = xs
            .into_iter()
            .map(|u| {
                if !u.is_minion() {
                    json!([u.tile(), u.health(), u.job_id()])
                } else if style == OracleStyle::Bombard && u.job == Job::BombMinion {
                    json!([u.tile(), u.health(), "BOMB"])
                } else {
                    json!([u.tile(), u.health()])
                }
            })
            .collect();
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
    pub(super) fn replay_oracle(r: &Value, style: OracleStyle) -> (LegendBattle, LegendParty) {
        let s = r["seed"].as_u64().unwrap();
        let (mut b, mut p) = match style {
            OracleStyle::Templar if r["presets"].as_array().unwrap().is_empty() => {
                let mut p = party_for_fixture(r, true, true);
                (
                    LegendBattle::from_party(setup_for(r), Pcg32::new(s), Pcg32::new(s), &mut p)
                        .unwrap(),
                    p,
                )
            }
            OracleStyle::Templar => build_deferred(r, true, true),
            OracleStyle::Bombard => {
                let mut p = party_for_fixture(r, false, false);
                let mut b =
                    LegendBattle::from_party(setup_for(r), Pcg32::new(s), Pcg32::new(s), &mut p)
                        .unwrap();
                apply_presets(&mut b, &r["presets"], None);
                (b, p)
            }
            OracleStyle::Gladiator => build_deferred(r, true, false),
        };
        let chk_scrolls = |p: &LegendParty, frame: i64| {
            if let Some(row) = r
                .get("scrolls")
                .and_then(Value::as_array)
                .and_then(|a| a.iter().find(|x| x[1].as_i64() == Some(frame)))
            {
                assert_eq!(json!(p.scrolls()), row[2]);
            }
        };
        if let Some(ts) = r.get("turn_start") {
            let mut ch: Vec<Value> = (0..PARTY_SIZE)
                .map(|i| {
                    let u = b.units()[i];
                    json!([u.job_id(), u.health, u.max_health])
                })
                .collect();
            ch.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
            assert_eq!(Value::Array(ch), ts["after"]);
        }
        let fs = r["frames"].as_array().unwrap();
        assert_oracle_frame(r, &b, &fs[0], style);
        if style == OracleStyle::Templar {
            chk_scrolls(&p, -1);
        } else if style == OracleStyle::Gladiator
            && let Some(sc) = fs[0].get("scrolls").and_then(Value::as_array)
        {
            let (reqs, queued) = (b.take_random_scroll_requests(), b.take_upgrade_scrolls());
            let mut extra = 0;
            for (slot, exp) in sc.iter().enumerate() {
                match (b.scroll_inventory[slot], exp.as_str()) {
                    (Some(a), Some(e)) => assert_eq!(a, e),
                    (None, Some(_)) => extra += 1,
                    (None, None) => {}
                    (Some(a), None) => panic!("unexpected {a}"),
                }
            }
            assert_eq!(extra, queued.len() + reqs.len());
        }
        for f in &fs[1..] {
            let lbl = format!("{}/{} f{}", r["case"], r["variant"], f["index"]);
            let mut exp: Vec<u16> = f["legal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u16)
                .collect();
            let mut got: Vec<u16> = b.legal_actions().iter().collect();
            match style {
                OracleStyle::Templar => {
                    if r["scroll_actions"].as_bool() == Some(true) {
                        for slot in 0..4 {
                            if r["initial_scrolls"][slot]
                                .as_str()
                                .is_some_and(|id| b.can_cast_scroll(id))
                            {
                                got.push(216 + slot as u16);
                            }
                        }
                    }
                    if r.get("summons").is_some() {
                        got.extend(b.summon_actions(b.legal_actions()));
                    }
                    exp.sort_unstable();
                    got.sort_unstable();
                }
                OracleStyle::Bombard => exp.retain(|&a| a < 216),
                OracleStyle::Gladiator => {
                    got.retain(|&a| a < 94);
                    exp.retain(|&a| a < 94);
                }
            }
            assert_eq!(got, exp, "{lbl} legal");
            let a = f["action"].as_u64().unwrap() as u16;
            match style {
                OracleStyle::Templar => {
                    match a {
                        0..=215 => b.step(a).unwrap(),
                        216..=219 => {
                            let slot = usize::from(a - 216);
                            let id = leak(r["initial_scrolls"][slot].as_str().unwrap());
                            let mut sl = *p.scrolls();
                            sl[slot] = None;
                            p.set_scrolls_for_fixture(sl);
                            b.sync_scroll_inventory(&p);
                            let rw = b.cast_scroll(id);
                            for s in rw
                                .fixed_scroll
                                .into_iter()
                                .chain(rw.power.and_then(|pw| p.draw_scroll_for_upgrade(pw)))
                            {
                                if p.add_battle_scroll(s) {
                                    b.on_scroll_gained(s);
                                }
                            }
                        }
                        _ => b.cast_summon(a).unwrap(),
                    }
                    drain_scrolls(&mut b, &mut p);
                    chk_scrolls(&p, f["index"].as_i64().unwrap());
                }
                OracleStyle::Bombard => match a {
                    216..=219 => {
                        b.cast_scroll(leak(r["inventory"][usize::from(a - 216)].as_str().unwrap()));
                    }
                    220.. => p.cast_battle_summon(&mut b, a).unwrap(),
                    _ => b.step(a).unwrap(),
                },
                OracleStyle::Gladiator => {
                    if a >= 220 {
                        p.cast_battle_summon(&mut b, a).unwrap();
                    } else if let Some(sp) = f.get("cast").and_then(Value::as_str) {
                        b.cast_scroll(leak(sp));
                        if let Some(g) = f.get("gained").and_then(Value::as_array) {
                            if sp == "SPELL_AGGREGATE" {
                                for id in g {
                                    b.on_scroll_gained(leak(id.as_str().unwrap()));
                                }
                            } else {
                                assert_eq!(
                                    b.take_random_scroll_requests().len()
                                        + b.take_upgrade_scrolls().len(),
                                    g.len()
                                );
                            }
                        }
                    } else {
                        b.step(a).unwrap();
                        if let Some(g) = f.get("gained").and_then(Value::as_array) {
                            let (q, rq) =
                                (b.take_upgrade_scrolls(), b.take_random_scroll_requests());
                            if q.is_empty() {
                                assert_eq!(rq.len(), g.len());
                            } else {
                                assert_eq!(q.into_iter().map(|s| json!(s)).collect::<Vec<_>>(), *g);
                            }
                        }
                    }
                    if let Some(sc) = f.get("scrolls").and_then(Value::as_array) {
                        p.set_scrolls_for_fixture(std::array::from_fn(|i| {
                            sc.get(i).and_then(Value::as_str).map(leak)
                        }));
                        b.sync_scroll_inventory(&p);
                    }
                }
            }
            assert_oracle_frame(r, &b, f, style);
        }
        (b, p)
    }
    pub(super) fn battle_for_p0(r: &Value) -> LegendBattle {
        let (setup, mut p, s) = (
            setup_for(r),
            party_for_fixture(r, true, true),
            r["seed"].as_u64().unwrap(),
        );
        LegendBattle::from_party(setup, Pcg32::new(s), Pcg32::new(s), &mut p).unwrap()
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
        assert_eq!(
            (b.turn(), b.actions()),
            (s[0].as_u64().unwrap() as u32, s[2].as_i64().unwrap() as i32)
        );
        for (i, row) in s[4].as_array().unwrap().iter().enumerate() {
            let (u, [x, y]) = (
                b.units()[i],
                b.board().coords[usize::from(b.units()[i].tile())],
            );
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
        let mut seen = BTreeSet::new();
        for batch in "knight_templar_bastion knight_bombard_tyrant mage_acolyte_druid mage_oracle_sorcerer rogue_gladiator_architect rogue_butcher_hunter".split_ascii_whitespace() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(format!("data/upgrade-coverage-{batch}.json")).unwrap()).unwrap();
            let rows = v.get("upgrades").and_then(Value::as_array).unwrap_or_else(|| v.as_array().unwrap());
            assert_eq!(rows.len(), 36, "{batch}");
            for row in rows {
                assert!(seen.insert(row["id"].as_str().unwrap().to_owned()));
            }
        }
        assert_eq!(seen, dump_ids);
        let mut by_owner: BTreeMap<&str, usize> = BTreeMap::new();
        for m in catalog()
            .entries
            .iter()
            .filter(|m| m.skill_replacement.is_some())
        {
            *by_owner.entry(&m.data.owner).or_default() += 1;
        }
        assert_eq!(by_owner.values().sum::<usize>(), 10);
        assert!(by_owner.values().all(|&n| n == 1));
    }

    #[test]
    fn p0_upgrades_match_godot_oracle() {
        for v in ["equipped", "control"] {
            let (r, mut b) = (
                find_record(P0_FIXTURE, "titanic_strength", v),
                battle_for_p0(&find_record(P0_FIXTURE, "titanic_strength", v)),
            );
            for (i, f) in r["frames"].as_array().unwrap().iter().enumerate() {
                assert_p0_frame(&r, &mut b, f, i != 0);
            }
            assert_eq!(
                b.units()[champion_index(&b, "BASTION_JOB")].max_health(),
                if v == "equipped" { 14 } else { 10 }
            );
        }
        for v in ["mixed", "boundary", "no-revenge", "control"] {
            let r = find_record(P0_FIXTURE, "pearlescent_armor", v);
            let (setup, mut p, s) = (
                setup_for(&r),
                party_for_fixture(&r, true, true),
                r["seed"].as_u64().unwrap(),
            );
            let mut b =
                LegendBattle::from_party_deferred(setup, Pcg32::new(s), Pcg32::new(s), &mut p)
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
                for (i, f) in r["frames"].as_array().unwrap().iter().enumerate() {
                    assert_p0_frame(r, b, f, i != 0);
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
        b.intercept_piercing = Some(true);
        assert_eq!(b.intercept_piercing, Some(true));
        b.upgrade_add_modifier_batch(
            &[
                (0, Modifier::Haste, 2),
                (1, Modifier::Haste, 1),
                (2, Modifier::Haste, 3),
            ],
            0,
        );
        assert_eq!(
            (b.units()[0].haste, b.units()[1].haste, b.units()[2].haste),
            (2, 1, 3)
        );
        b.player_template_bonus = 1;
        b.cast_scroll("SPELL_RUSH");
        assert_eq!((b.units()[0].haste, b.units()[0].speed_up()), (4, 0));
        let mut p = LegendParty::new(
            46,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            0,
            false,
        )
        .unwrap();
        assert!(p.add_battle_scroll("SPELL_RUSH"));
        let mut b2 =
            LegendBattle::from_party(setup, Pcg32::new(46), Pcg32::new(46), &mut p).unwrap();
        b2.scroll_cast_requests.push(0);
        assert_eq!(b2.take_scroll_cast_requests(), vec![0]);
    }

    #[test]
    fn all_216_upgrades_preserve_battle_invariants_under_random_rollouts() {
        let (champs, mut s) = (legend_champions(), 0x5EED_CAFE_BABE_1234u64);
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
            let mut p = LegendParty::new(seed, roster, owner.role, true).unwrap();
            p.equip_for_fixture(owner.id.as_str(), meta.id);
            let mut b = LegendBattle::from_party(
                LegendSetup::from_seed(seed).encounter(0, 0).unwrap(),
                Pcg32::new(seed),
                Pcg32::new(seed),
                &mut p,
            )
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
