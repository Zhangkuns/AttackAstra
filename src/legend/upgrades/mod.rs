//! Framework for the 216 selectable camp upgrades.
//!
//! The original attaches every upgrade to a `GameChampionPassive` and runs it
//! through three hooks (`Ability.gd`):
//!
//! * `_alter_unit_stats` — recomputed from base stats on every stat pass.
//! * `_alter_abilities`  — recomputed after the stat pass (skill damage, pathing).
//! * `_respond_to_event` / `_intercept_event` — event-bus responses.
//!
//! The simulation has no event tree, so responses are dispatched from the
//! battle points that already implement the equivalent engine behaviour:
//! `BattleStart`, `TurnStart`, `TurnEnd`, `SpellCast`, `SpellGain`,
//! `SkillExecution`, `Damage`, `Death`, `Heal`, `EnemySpawn`,
//! `MinionActionAggregate`, `ObstacleDestruction`, `UnitExecution`, `Revival`.
//! Payloads are intentionally small; a responder reads the live battle through
//! [`UpgradeCtx`] and mutates it with the helpers there.
//!
//! Batch ownership (strict; one file per batch):
//!
//! | file | champions | ids |
//! |---|---|---|
//! | `knight_templar_bastion.rs` | TEMPLAR, BASTION | 36 |
//! | `knight_bombard_tyrant.rs` | BOMBARD, TYRANT | 36 |
//! | `mage_acolyte_druid.rs` | ACOLYTE, DRUID | 36 |
//! | `mage_oracle_sorcerer.rs` | ORACLE, SORCERER | 36 |
//! | `rogue_gladiator_architect.rs` | GLADIATOR, ARCHITECT | 36 |
//! | `rogue_butcher_hunter.rs` | BUTCHER, HUNTER | 36 |
//!
//! The three P0 exemplars live in [`p0`] so they survive the batch edits.
//!
//! The catalogue is `data/legend-upgrade-catalog-dump.json`, dumped from the
//! original `.tres` files by the oracle (`legend-upgrade-catalog-dump` mode).
//! Template values are the original effective values; an absent template is
//! `null`, a present template without an explicit `value` is the original
//! default of `1`.
//!

mod knight_bombard_tyrant;
mod knight_templar_bastion;
mod mage_acolyte_druid;
mod mage_oracle_sorcerer;
mod p0;
#[cfg(test)]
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

/// Party size. Champion role slots are knight/mage/rogue in that order.
const PARTY_SIZE: usize = 3;

/// Maximum equipped selectable upgrades tracked inline per battle (max level 7 -> <= 6 in play;
/// 16 leaves plenty of headroom for fixtures and multi-upgrade tests).
pub(in crate::legend) const MAX_EQUIPPED_UPGRADES: usize = 16;

/// Guards against a responder re-entering its own event chain forever.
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
    /// Party slot of the owning champion (0 = knight, 1 = mage, 2 = rogue).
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
    /// Keeps every equipped upgrade that is one of the 216 selectable camp
    /// upgrades, in equipment order. Leader/signature upgrades are tracked by
    /// [`super::battle::passives::BattlePassives`] and are not part of this set.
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

/// Per-equipped-upgrade persistent scratch state, reset when the battle is
/// built. `turn_flags` is cleared at the start of every turn. `scratch` is a
/// single i32 a responder may use for counters (original `_last_known_*`).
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
struct RawModifierTemplate {
    #[serde(default)]
    modifier: Option<String>,
    #[serde(default)]
    value: i16,
}

#[derive(Deserialize)]
struct RawResourceTemplate {
    #[serde(default)]
    resource: Option<String>,
    #[serde(default)]
    value: i16,
}

#[derive(Deserialize)]
struct RawTemplates {
    damage_template_1: Option<u16>,
    damage_template_2: Option<u16>,
    health_template_1: Option<u16>,
    health_template_2: Option<u16>,
    modifier_template_1: Option<RawModifierTemplate>,
    modifier_template_2: Option<RawModifierTemplate>,
    resource_template_1: Option<RawResourceTemplate>,
    resource_template_2: Option<RawResourceTemplate>,
}

/// One row of `data/legend-upgrade-catalog-dump.json`.
///
/// This mirrors the oracle's complete row schema. Each of the six batch files
/// reads a different subset (and some rows are only exercised by P1), so a
/// per-build dead-code analysis cannot see every reader; the full row is kept
/// deliberately rather than re-parsing the dump per batch.
#[allow(dead_code)]
#[derive(Deserialize)]
pub(super) struct UpgradeData {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) description: String,
    pub(super) owner: String,
    /// `solo` or `pair` (the original `pair_champion_job` grouping).
    pub(super) kind: String,
    pub(super) level_min: u8,
    pub(super) level_max: u8,
    pub(super) pair_champion_job: Option<String>,
    pub(super) prerequisites: Vec<String>,
    pub(super) spells_to_add_to_pool: Vec<String>,
    pub(super) spells_to_remove_from_pool: Vec<String>,
    pub(super) grants_added_spell: bool,
    pub(super) passive_to_replace: Option<String>,
    pub(super) passive_replacement: Option<String>,
    pub(super) skill_replacement: Option<String>,
    pub(super) spell_1: Option<String>,
    pub(super) spell_2: Option<String>,
    pub(super) spell_3: Option<String>,
    pub(super) referenced_skill_1: Option<String>,
    pub(super) referenced_upgrade_1: Option<String>,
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
            modifier: raw.modifier.clone(),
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
            resource: raw.resource.clone(),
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
    event_mask: u32,
    has_intercept: bool,
    has_stats: bool,
    has_abilities: bool,
    data: UpgradeData,
}

fn static_event_mask(id: &str) -> u32 {
    match id {
        // Pure non-event upgrades (passives.rs / pool-only / stat-only / skill-replace-only / intercept-only).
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

fn compute_route(id: &str, owner: &str) -> Route {
    if p0::owns(id) {
        return Route::P0;
    }
    match owner {
        "TEMPLAR_JOB" | "BASTION_JOB" => Route::KnightTemplarBastion,
        "BOMBARD_JOB" | "TYRANT_JOB" => Route::KnightBombardTyrant,
        "ACOLYTE_JOB" | "DRUID_JOB" => Route::MageAcolyteDruid,
        "ORACLE_JOB" | "SORCERER_JOB" => Route::MageOracleSorcerer,
        "GLADIATOR_JOB" | "ARCHITECT_JOB" => Route::RogueGladiatorArchitect,
        "BUTCHER_JOB" | "HUNTER_JOB" => Route::RogueButcherHunter,
        _ => Route::P0,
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
                let route = compute_route(id, &data.owner);
                UpgradeMeta {
                    id,
                    route,
                    skill_replacement,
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

/// Where a damage event came from. The engine tags the current action/cast so
/// responders can distinguish scroll/basic/summon/bomb/astral damage without a
/// full event tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DamageSource {
    Other,
    Scroll(&'static str),
    Bomb,
    Basic(usize),
    Summon(usize),
    Astral(usize),
    Upgrade,
    /// A modifier passive tick (poison/fatigue/curse/confuse).
    Modifier,
}

/// Events a camp upgrade can respond to. Keep payloads small and copyable
/// where possible; responders read the live board for detail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum UpgradeEvent {
    /// Once per battle, before the first `TurnStart`.
    BattleStart,
    /// After the leader TurnStart passives, before `turn_start_health` snapshot.
    TurnStart,
    /// Start of the player's end-turn step.
    TurnEnd,
    /// Before the minion wave of a turn spawns.
    PreMinionSpawn,
    /// A minion wave finished spawning; indices are unit indices.
    MinionWave { spawned: Vec<usize> },
    /// A player scroll was cast (after all damage and chain deaths).
    SpellCast {
        spell: &'static str,
        /// Original spell power level (1..=5).
        power: u16,
        dealt_damage: bool,
        deaths: u16,
        /// Units whose health dropped during the cast, in unit-index order.
        damaged: Vec<usize>,
        /// Original `impacted` astral (non-minion enemy) hit count.
        astral_hits: u16,
        /// Party inventory had an empty scroll slot when the cast finished.
        empty_scroll_slot: bool,
    },
    /// A scroll entered the party inventory during battle.
    SpellGain { spell: &'static str },
    /// A player basic skill or summon finished resolving.
    SkillExecution {
        actor: usize,
        skill: SkillKind,
        from_tile: u8,
        destination: u8,
        path_len: u8,
        dealt_damage: bool,
        /// Number of units that died during the action.
        deaths: u16,
        /// Identities of the dead units in unit-index order.
        dead_units: Vec<usize>,
        /// Units displaced by the action (swaps/teleports), unit indices.
        moved: Vec<usize>,
        /// Units that lost health to this action, in hit order.
        damaged: Vec<usize>,
        /// Enemy non-minion deaths (Astrals) in this action.
        astral_deaths: u16,
        /// Minion deaths in this action.
        minion_deaths: u16,
        /// Party champions damaged by the actor's own action (friendly fire).
        friendly_fire: Vec<usize>,
        destroyed_obstacles: u32,
    },
    /// One damage event was applied. `amount` is the health actually lost.
    Damage {
        target: usize,
        /// Post-modifier, pre-clamp damage (original `Event.Damage.amount`).
        raw_amount: u16,
        /// Health actually lost.
        amount: u16,
        overkill: u16,
        piercing: bool,
        /// Unit that dealt the damage when the engine knows it (basic/summon/
        /// astral action); `None` for scrolls and passive damage.
        source: Option<usize>,
        cause: DamageSource,
    },
    /// A unit reached 0 health (before Rebirth resolves).
    Death {
        unit: usize,
        cause: DamageSource,
        /// Overkill dealt on the killing blow (0 for a normal hit).
        overkill: u16,
        /// MARK value carried by the unit at death (original removed-modifier map).
        removed_mark: u16,
    },
    /// The minion-action aggregate after a damage batch. Approximate: it lists
    /// units that died during the enclosing action, and may include champions.
    MinionActionAggregate { actor: usize, deaths: Vec<usize> },
    /// All heals applied during the enclosing player action, in order.
    HealBatch { heals: Vec<(usize, u16)> },
    /// One aggregated ModifierChange for several units in the same parent
    /// action (POLYMATH). Applied before dispatch; per-unit events are not
    /// emitted for this batch.
    ModifierChangeBatch {
        units: Vec<(usize, Modifier, i16)>,
        source: Option<usize>,
    },
    /// The battle just ended (dispatched once, before settlement). Responders
    /// may grant post-victory scrolls and `extra_xp`.
    BattleEnd { victory: bool },
    /// An enemy astral entered the board (battle setup).
    EnemySpawn { unit: usize },
    /// A unit was executed (health set to 0 without a damage event).
    UnitExecution { unit: usize },
    /// Health was restored.
    Heal { target: usize, amount: u16 },
    /// A modifier was added or removed by another upgrade.
    ModifierChange {
        unit: usize,
        modifier: Modifier,
        value: i16,
        /// Acting source when known (e.g. the Astral that consumed Protect).
        source: Option<usize>,
    },
    /// Obstacles were destroyed. `tiles` is the tile mask.
    ObstacleDestruction { tiles: u32 },
    /// A champion (or minion) was revived by Rebirth.
    Revival { unit: usize },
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

/// The effective basic skill of a champion: its job skill, optionally replaced
/// by an equipped `skill_replacement` upgrade. The legal-action mask and the
/// real cast both resolve through this value, so they cannot disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BasicSkill {
    pub(super) job: Job,
    /// Equipped upgrade whose `skill_replacement` applies, if any.
    pub(super) upgrade: Option<&'static str>,
    /// The replacement skill id (e.g. `SKILL_ACOLYTE_SKILL_SPEAKER_OF_THE_FLAME`).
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

/// Modifiers a responder may add or remove. `Amount` is clamped by the caller.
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
}

/// Mutable view over the battle handed to one equipped upgrade.
///
/// Batch modules receive one context per equipped upgrade and should dispatch
/// on [`UpgradeCtx::id`]. The same context is used by the stat pass, the
/// ability pass and every event response.
pub(super) struct UpgradeCtx<'a> {
    battle: &'a mut LegendBattle,
    /// Party slot of the owning champion.
    pub(super) owner: usize,
    id: &'static str,
    meta: &'static UpgradeMeta,
    depth: u8,
    /// Position in `LegendBattle::upgrade_set`, used for upgrade memory.
    slot: usize,
}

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

    /// Event nesting depth: 0 for the engine event that started the dispatch.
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

    // ---- per-upgrade memory -------------------------------------------------

    fn memory(&self) -> &UpgradeMemory {
        &self.battle.upgrade_memory()[self.slot]
    }

    fn memory_mut(&mut self) -> &mut UpgradeMemory {
        &mut self.battle.upgrade_memory_mut()[self.slot]
    }

    /// Persistent per-battle counter for this equipped upgrade.
    pub(super) fn scratch(&self) -> i32 {
        self.memory().scratch
    }

    pub(super) fn set_scratch(&mut self, value: i32) {
        self.memory_mut().scratch = value;
    }

    pub(super) fn add_scratch(&mut self, delta: i32) {
        let value = self.memory().scratch.saturating_add(delta);
        self.memory_mut().scratch = value;
    }

    /// Per-turn flag bit (`0..=31`), cleared at every `TurnStart`.
    pub(super) fn turn_flag(&self, bit: u8) -> bool {
        debug_assert!(bit < 32);
        self.memory().turn_flags & (1 << bit) != 0
    }

    pub(super) fn set_turn_flag(&mut self, bit: u8) {
        debug_assert!(bit < 32);
        self.memory_mut().turn_flags |= 1 << bit;
    }

    /// Returns true the first time this bit is tested in a turn.
    pub(super) fn once_this_turn(&mut self, bit: u8) -> bool {
        if self.turn_flag(bit) {
            false
        } else {
            self.set_turn_flag(bit);
            true
        }
    }

    // ---- battle scroll inventory mirror ------------------------------------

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

    /// Queues a scroll only when the mirrored party inventory has room for it
    /// (counting scrolls already queued by this action).
    pub(super) fn gain_scroll_if_room(&mut self, id: &'static str) -> bool {
        if self.battle.scroll_space_available() {
            self.battle.upgrade_queue_scroll(id);
            true
        } else {
            false
        }
    }

    // ---- board / health primitives -----------------------------------------

    pub(super) fn blocked(&self) -> u32 {
        self.battle.blocked_tiles()
    }

    pub(super) fn empty_tiles(&self) -> Vec<u8> {
        let occupied = self
            .units()
            .iter()
            .filter(|unit| unit.health() != 0)
            .fold(0u32, |mask, unit| mask | (1 << unit.tile()));
        crate::BitIndexes(((1 << TILE_COUNT) - 1) & !(occupied | self.blocked()))
            .map(|tile| tile as u8)
            .collect()
    }

    pub(super) fn destroy_obstacles(&mut self, tiles: u32) -> u32 {
        self.battle.upgrade_destroy_obstacles(tiles)
    }

    pub(super) fn add_obstacles(&mut self, tiles: u32) {
        self.battle.upgrade_add_obstacles(tiles);
    }

    /// Original `Command_StealHealth`: clamp to the target's current health,
    /// bypass Protect/halving, no Damage event and no overkill, then heal the
    /// owner by the amount actually taken.
    pub(super) fn steal_health(&mut self, target: usize, amount: u16) -> u16 {
        self.battle.upgrade_steal_health(target, amount, self.owner)
    }

    /// Bombard's Bomb minions add this to their blast damage.
    pub(super) fn add_bomb_damage(&mut self, amount: u16) {
        self.battle.upgrade_add_bomb_damage(amount);
    }

    /// Sets the `piercing` flag of the Damage event currently being
    /// intercepted (`PERFECT_BLACK`); ignored outside an interception.
    #[allow(dead_code)] // Round-2 batch API; owners wire it in their files.
    pub(super) fn request_piercing(&mut self, piercing: bool) {
        self.battle.upgrade_set_intercept_piercing(piercing);
    }

    /// Original execute-threshold bonus (`GLOOM`): added to every execute check.
    pub(super) fn add_execute_threshold(&mut self, index: usize, delta: i16) {
        let bonus = &mut self.unit_mut(index).execute_threshold_bonus;
        *bonus = bonus.saturating_add(delta);
    }

    /// Gains and immediately casts a scroll (`VOLATILE`); does not need the
    /// party inventory because `cast_scroll` builds the effect directly.
    pub(super) fn cast_scroll_now(&mut self, id: &'static str) {
        self.battle.upgrade_cast_scroll_now(id);
    }

    // ---- more engine wrappers (batch requests) -----------------------------

    /// Original `channel_the_soul`: extend/spawn THE_SOUL's max/current health.
    pub(super) fn channel_soul(&mut self, health: u16) {
        self.battle.upgrade_channel_soul(health);
    }

    /// Original `CommandExecutor.allow_to_move_again`: clears `used` and
    /// refunds the action count so the champion may act again this turn.
    pub(super) fn allow_move_again(&mut self, index: usize) -> bool {
        self.battle.upgrade_refresh_skill(index)
    }

    /// Original `Player.get_spell_at_level` request. The camp layer resolves it
    /// with the party pool/reward RNG after the enclosing action and dispatches
    /// `SpellGain`; the responder does not need the inventory.
    pub(super) fn gain_random_scroll(&mut self, level: u8) {
        self.battle.upgrade_request_random_scroll(level);
    }

    /// Original `Spell.data.power_level` (1..=5).
    pub(super) fn spell_power(&self, id: &str) -> u16 {
        camp::scroll_power_static(id)
    }

    /// Campaign level (1-based, as used by `GameData` level checks).
    pub(super) fn level(&self) -> u8 {
        self.battle.upgrade_party_level()
    }

    /// Summon skill ids currently equipped by one party champion.
    pub(super) fn summons_for(&self, owner: usize) -> Vec<&'static str> {
        self.battle.upgrade_summons_for(owner)
    }

    /// Appends a summon skill to one champion's battle summon slots.
    /// Replaces the owner's equipped summon `used` with `new` in place
    /// (ASTRONOMY); returns false when `used` is not equipped.
    #[allow(dead_code)] // Round-2 batch API; owners wire it in their files.
    pub(super) fn replace_summon_skill(
        &mut self,
        owner: usize,
        used: &'static str,
        new: &'static str,
    ) -> bool {
        self.battle.upgrade_replace_summon(owner, used, new)
    }

    /// Removes the owner's equipped `used` summon.
    #[allow(dead_code)] // Round-2 batch API; owners wire it in their files.
    pub(super) fn remove_summon_skill(&mut self, owner: usize, used: &'static str) -> bool {
        self.battle.upgrade_remove_summon(owner, used)
    }

    /// Opts this battle into execute-kill death passives
    /// (`SHORT_FUSE`/`SABOTAGE`); captured plain executions leave them off.
    #[allow(dead_code)] // Round-2 batch API; owners wire it in their files.
    pub(super) fn enable_execute_death_responses(&mut self) {
        self.battle.upgrade_enable_execute_death_responses();
    }

    /// `BattleActions.spawn_minion_wave` (TIMELESS_TOTEM): spawns the same
    /// wave `start_turn` uses, returns the new unit indices and dispatches
    /// `MinionWave`.
    #[allow(dead_code)]
    pub(super) fn spawn_minion_wave(&mut self) -> Vec<usize> {
        self.battle.spawn_minion_wave()
    }

    /// FOLK_HERO: +1 to HASTE/SPEED values granted by player skills/spells.
    #[allow(dead_code)]
    pub(super) fn add_player_template_bonus(&mut self, amount: i16) {
        self.battle.upgrade_add_player_template_bonus(amount);
    }

    /// REVISION: ask the campaign to cast party inventory slot `slot`.
    /// The request is drained after the action (consume -> replacement).
    #[allow(dead_code)]
    pub(super) fn cast_party_scroll(&mut self, slot: usize) -> bool {
        self.battle.upgrade_request_scroll_cast(slot)
    }

    /// FORGOTTEN_CIPHER approximation: `_alter_spell` adds damage to level-3
    /// scroll damage templates. Every level-3 scroll damage application gains
    /// `amount` (constant templates are not distinguished).
    #[allow(dead_code)] // Round-2 batch API; owners wire it in their files.
    pub(super) fn add_level3_scroll_damage(&mut self, amount: u16) {
        self.battle.upgrade_add_level3_scroll_damage(amount);
    }

    /// DREAMCATCHER: clears the owner's spent/used summon bits so the same
    /// summon can be cast again this turn.
    #[allow(dead_code)] // Round-2 batch API; owners wire it in their files.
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

    pub(super) fn modifier_template(&self, slot: usize) -> Option<ModifierTemplate> {
        self.meta.data.modifier(slot)
    }

    pub(super) fn resource_template(&self, slot: usize) -> Option<ResourceTemplate> {
        self.meta.data.resource(slot)
    }

    /// Original `unit.max_health += delta` (TITANIC_STRENGTH, HEAVYWEIGHT, ...).
    /// Current health is not increased; it is clamped to the new maximum.
    pub(super) fn add_max_health(&mut self, index: usize, delta: i16) {
        let unit = self.unit_mut(index);
        let was_full = unit.health == unit.max_health;
        unit.max_health =
            (i16::try_from(unit.max_health).unwrap_or(i16::MAX) + delta).clamp(1, i16::MAX) as u16;
        if was_full {
            // The original applies `_alter_unit_stats` while creating the unit,
            // before `_finish_unit_creation` fills current health to the max.
            unit.health = unit.max_health;
        } else if unit.health > unit.max_health {
            unit.health = unit.max_health;
        }
    }

    /// Original `unit.move_range += delta` (RABBIT_FOOT, DRYAD, ...).
    pub(super) fn add_move_range(&mut self, index: usize, delta: i16) {
        self.unit_mut(index).move_range_bonus += delta;
    }

    /// Original `skill.can_path_through_obstacles = true` (HEAVYWEIGHT, ...).
    pub(super) fn set_ignore_obstacles(&mut self, index: usize, value: bool) {
        self.unit_mut(index).ignore_obstacles = value;
    }

    /// Original `unit.skill.damage_template_N.value += delta` edits.
    pub(super) fn add_skill_damage(&mut self, index: usize, slot: usize, delta: u16) {
        let unit = self.unit_mut(index);
        match slot {
            1 => unit.skill_damage_1_bonus = unit.skill_damage_1_bonus.saturating_add(delta),
            2 => unit.skill_damage_2_bonus = unit.skill_damage_2_bonus.saturating_add(delta),
            _ => unreachable!("basic skills carry damage templates 1 and 2"),
        }
    }

    /// Original `summon_skill.is_repeatable = true` (DREAMCATCHER).
    pub(super) fn set_summons_repeatable(&mut self, index: usize, value: bool) {
        self.unit_mut(index).summons_repeatable = value;
    }

    /// Damage through the normal (non-piercing) channel. Returns dealt damage.
    pub(super) fn damage(&mut self, index: usize, amount: u16) -> u16 {
        self.battle.upgrade_damage(index, amount, false)
    }

    pub(super) fn damage_piercing(&mut self, index: usize, amount: u16) -> u16 {
        self.battle.upgrade_damage(index, amount, true)
    }

    pub(super) fn execute(&mut self, index: usize) {
        self.battle.upgrade_execute(index);
    }

    /// Damage one or more units through the event path (overkill and death
    /// bookkeeping included). Returns the number of killed Astrals.
    pub(super) fn damage_event(&mut self, targets: Vec<(usize, u16)>, piercing: bool) -> u16 {
        self.battle.upgrade_apply_event_damage(targets, piercing)
    }

    /// Heal through the normal channel (clamped to max health).
    pub(super) fn heal(&mut self, index: usize, amount: u16) -> u16 {
        self.battle.upgrade_heal(index, amount)
    }

    /// Applies several modifiers and emits one aggregated
    /// `ModifierChangeBatch` (POLYMATH), instead of one event per unit.
    #[allow(dead_code)] // Round-2 batch API; owners wire it in their files.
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

    /// Queue a scroll for the party inventory; the campaign layer drains this
    /// after the enclosing cast so the battle never needs a `LegendParty`.
    pub(super) fn gain_scroll(&mut self, id: &'static str) {
        self.battle.upgrade_queue_scroll(id);
    }

    pub(super) fn spawn_minion(&mut self, job: Job, tile: u8, health: u16) -> usize {
        self.battle.upgrade_spawn(job, tile, health)
    }

    /// Index of the first living minion of `job`, if any.
    pub(super) fn living_job(&self, job: Job) -> Option<usize> {
        self.units()
            .iter()
            .position(|unit| unit.health() != 0 && unit.job() == job)
    }

    pub(super) fn living_champions(&self) -> impl Iterator<Item = usize> + '_ {
        (0..PARTY_SIZE).filter(|&i| self.unit(i).health() != 0)
    }
}

/// Damage/edit context for a replacement basic skill. The base damage array was
/// produced by the champion's ordinary formula; an override adjusts it.
pub(super) struct BasicDamageCtx<'a> {
    pub(super) battle: &'a mut LegendBattle,
    pub(super) actor: usize,
    /// Actor's job (kept for batch modules that key on the base job even when
    /// the skill was replaced).
    #[allow(dead_code)]
    pub(super) job: Job,
    pub(super) upgrade: Option<&'static str>,
    /// Impacted tiles of the base skill (`neighbors` for knights, lines for mages).
    pub(super) area: u32,
    /// Actor's tile before the move.
    #[allow(dead_code)]
    pub(super) from_tile: u8,
    /// Destination tile of the move (`None` if the skill does not move).
    pub(super) destination: Option<usize>,
    /// Movement path length (number of tiles shifted).
    pub(super) path_len: u8,
    /// Units displaced by the move (unit indices).
    pub(super) moved: Vec<usize>,
    /// Set true to make the whole basic-skill damage wave piercing (USURPER).
    pub(super) piercing: bool,
    pub(super) damage: &'a mut [u16; TILE_COUNT],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    P0,
    KnightTemplarBastion,
    KnightBombardTyrant,
    MageAcolyteDruid,
    MageOracleSorcerer,
    RogueGladiatorArchitect,
    RogueButcherHunter,
}

fn route_by_id(id: &str) -> Route {
    let cat = catalog();
    cat.index_of(id)
        .map_or(Route::P0, |idx| cat.entries[usize::from(idx)].route)
}

/// Resolves the effective basic skill for a champion from the equipped set.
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

/// Stat pass (`_alter_unit_stats`), all upgrades first, in equipment order.
pub(super) fn apply_stats(battle: &mut LegendBattle) {
    if !battle.upgrade_set().has_stats {
        return;
    }
    let set = *battle.upgrade_set();
    for (slot, &entry) in set.entries().iter().enumerate() {
        let meta = &catalog().entries[usize::from(entry.meta_idx)];
        if !meta.has_stats {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, 0, slot);
        dispatch_stats(&mut ctx);
    }
}

/// Ability pass (`_alter_abilities`), after every stat pass entry, matching
/// `EventBus.recalculate_unit_stats_and_abilities`.
pub(super) fn apply_abilities(battle: &mut LegendBattle) {
    if !battle.upgrade_set().has_abilities {
        return;
    }
    let set = *battle.upgrade_set();
    for (slot, &entry) in set.entries().iter().enumerate() {
        let meta = &catalog().entries[usize::from(entry.meta_idx)];
        if !meta.has_abilities {
            continue;
        }
        let mut ctx = UpgradeCtx::new(battle, entry, 0, slot);
        dispatch_abilities(&mut ctx);
    }
}

fn dispatch_stats(ctx: &mut UpgradeCtx<'_>) {
    match ctx.meta.route {
        Route::P0 => p0::apply_stats(ctx),
        Route::KnightTemplarBastion => knight_templar_bastion::apply_stats(ctx),
        Route::KnightBombardTyrant => knight_bombard_tyrant::apply_stats(ctx),
        Route::MageAcolyteDruid => mage_acolyte_druid::apply_stats(ctx),
        Route::MageOracleSorcerer => mage_oracle_sorcerer::apply_stats(ctx),
        Route::RogueGladiatorArchitect => rogue_gladiator_architect::apply_stats(ctx),
        Route::RogueButcherHunter => rogue_butcher_hunter::apply_stats(ctx),
    }
}

fn dispatch_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.meta.route {
        Route::P0 => p0::apply_abilities(ctx),
        Route::KnightTemplarBastion => knight_templar_bastion::apply_abilities(ctx),
        Route::KnightBombardTyrant => knight_bombard_tyrant::apply_abilities(ctx),
        Route::MageAcolyteDruid => mage_acolyte_druid::apply_abilities(ctx),
        Route::MageOracleSorcerer => mage_oracle_sorcerer::apply_abilities(ctx),
        Route::RogueGladiatorArchitect => rogue_gladiator_architect::apply_abilities(ctx),
        Route::RogueButcherHunter => rogue_butcher_hunter::apply_abilities(ctx),
    }
}

/// Dispatches one event to every equipped upgrade. Returns true when at least
/// one responder claimed the event (informational; the engine does not prune).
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
        handled |= dispatch_response(&mut ctx, event);
    }
    battle.set_upgrade_event_depth(depth - 1);
    handled
}

/// Interception pass. Returns true when the event must be cancelled. Callers
/// are the damage/heal primitives; no interception is wired for events that the
/// engine resolves imperatively.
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
        consumed |= dispatch_intercept(&mut ctx, event, amount);
        if consumed {
            break;
        }
    }
    battle.set_upgrade_event_depth(depth - 1);
    consumed
}

fn dispatch_response(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match ctx.meta.route {
        Route::P0 => p0::respond(ctx, event),
        Route::KnightTemplarBastion => knight_templar_bastion::respond(ctx, event),
        Route::KnightBombardTyrant => knight_bombard_tyrant::respond(ctx, event),
        Route::MageAcolyteDruid => mage_acolyte_druid::respond(ctx, event),
        Route::MageOracleSorcerer => mage_oracle_sorcerer::respond(ctx, event),
        Route::RogueGladiatorArchitect => rogue_gladiator_architect::respond(ctx, event),
        Route::RogueButcherHunter => rogue_butcher_hunter::respond(ctx, event),
    }
}

fn dispatch_intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    match ctx.meta.route {
        Route::P0 => p0::intercept(ctx, event, amount),
        Route::KnightTemplarBastion => knight_templar_bastion::intercept(ctx, event, amount),
        Route::KnightBombardTyrant => knight_bombard_tyrant::intercept(ctx, event, amount),
        Route::MageAcolyteDruid => mage_acolyte_druid::intercept(ctx, event, amount),
        Route::MageOracleSorcerer => mage_oracle_sorcerer::intercept(ctx, event, amount),
        Route::RogueGladiatorArchitect => rogue_gladiator_architect::intercept(ctx, event, amount),
        Route::RogueButcherHunter => rogue_butcher_hunter::intercept(ctx, event, amount),
    }
}

/// Applies a replacement skill's effect to the base damage array. Called from
/// `LegendBattle::basic_skill_damage` after the ordinary champion formula.
#[inline]
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    let Some(upgrade) = ctx.upgrade else {
        return;
    };
    match route_by_id(upgrade) {
        Route::P0 => p0::adjust_basic_damage(ctx),
        Route::KnightTemplarBastion => knight_templar_bastion::adjust_basic_damage(ctx),
        Route::KnightBombardTyrant => knight_bombard_tyrant::adjust_basic_damage(ctx),
        Route::MageAcolyteDruid => mage_acolyte_druid::adjust_basic_damage(ctx),
        Route::MageOracleSorcerer => mage_oracle_sorcerer::adjust_basic_damage(ctx),
        Route::RogueGladiatorArchitect => rogue_gladiator_architect::adjust_basic_damage(ctx),
        Route::RogueButcherHunter => rogue_butcher_hunter::adjust_basic_damage(ctx),
    }
}

/// Ids implemented before the parallel batches started: the four passive flags
/// already in `passives.rs` plus the three P0 exemplars. Coverage fragments may
/// still claim them (they belong to a batch file's 36 ids); this list only
/// keeps the accounting test meaningful while the batches are landing.
#[cfg(test)]
const FRAMEWORK_IMPLEMENTED: [&str; 7] = [
    "PATHOS",
    "LAST_RITES",
    "AXE_BOOMERANG",
    "CONQUEST",
    "TITANIC_STRENGTH",
    "PEARLESCENT_ARMOR",
    "SPEAKER_OF_THE_FLAME",
];

#[cfg(test)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    fn fragment_ids() -> BTreeMap<&'static str, BTreeSet<String>> {
        let mut found = BTreeMap::new();
        for (batch, path) in BATCH_FRAGMENTS {
            if !Path::new(path).exists() {
                continue;
            }
            let text = std::fs::read_to_string(path).unwrap();
            let value: serde_json::Value = serde_json::from_str(&text)
                .unwrap_or_else(|error| panic!("{path} is not valid JSON: {error}"));
            assert_eq!(
                value["batch"].as_str(),
                Some(batch),
                "{path} names its batch"
            );
            let rows = value["upgrades"]
                .as_array()
                .unwrap_or_else(|| panic!("{path} has an upgrades array"));
            let mut ids = BTreeSet::new();
            for row in rows {
                let id = row["id"].as_str().expect("coverage row id");
                assert!(
                    catalog_ids().any(|known| known == id),
                    "{path} covers unknown id {id}"
                );
                let status = row["status"].as_str().expect("coverage row status");
                assert!(
                    ["implemented", "partial", "gap", "unreachable"].contains(&status),
                    "{path} row {id} has status {status}"
                );
                assert!(ids.insert(id.to_string()), "{path} lists {id} twice");
            }
            found.insert(batch, ids);
        }
        found
    }

    #[test]
    fn coverage_fragments_are_disjoint_and_cover_every_catalogue_id() {
        let fragments = fragment_ids();
        let mut seen: BTreeMap<String, &'static str> = BTreeMap::new();
        for (batch, ids) in &fragments {
            for id in ids {
                if let Some(previous) = seen.insert(id.clone(), batch) {
                    panic!("{id} appears in both {previous} and {batch}");
                }
            }
        }
        let complete = fragments.len() == BATCH_FRAGMENTS.len();
        if complete {
            let missing: Vec<_> = catalog_ids().filter(|id| !seen.contains_key(*id)).collect();
            assert!(
                missing.is_empty(),
                "all six fragments exist but these ids are missing: {missing:?}"
            );
        }
        // Every framework implementation must be present in the catalogue, and
        // while no fragment exists the P0 ids stand in for themselves.
        for id in FRAMEWORK_IMPLEMENTED {
            assert!(
                catalog_ids().any(|known| known == id),
                "{id} is not a camp upgrade"
            );
            if complete {
                assert!(seen.contains_key(id), "{id} is not claimed by a fragment");
            }
        }
        assert_eq!(catalog_ids().count(), 216);
    }

    #[test]
    fn every_catalogue_row_has_an_owner_and_consistent_kind() {
        for data in catalog().values() {
            assert!(
                [
                    "TEMPLAR_JOB",
                    "BASTION_JOB",
                    "BOMBARD_JOB",
                    "TYRANT_JOB",
                    "ACOLYTE_JOB",
                    "DRUID_JOB",
                    "ORACLE_JOB",
                    "SORCERER_JOB",
                    "GLADIATOR_JOB",
                    "ARCHITECT_JOB",
                    "BUTCHER_JOB",
                    "HUNTER_JOB"
                ]
                .contains(&data.owner.as_str()),
                "{} has owner {}",
                data.id,
                data.owner
            );
            assert_eq!(
                data.pair_champion_job.is_some(),
                data.kind == "pair",
                "{} pair field disagrees with kind",
                data.id
            );
            if let Some(skill) = &data.skill_replacement {
                assert!(
                    skill.starts_with("SKILL_"),
                    "{} replacement {skill}",
                    data.id
                );
            }
        }
    }

    #[test]
    fn skill_replacements_are_unique_per_champion() {
        let mut by_owner: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for data in catalog().values() {
            if data.skill_replacement.is_some() {
                by_owner
                    .entry(data.owner.as_str())
                    .or_default()
                    .push(data.id.as_str());
            }
        }
        // Ten of the twelve champion jobs carry exactly one replacement.
        assert_eq!(
            by_owner.len(),
            10,
            "one replacement per replaced champion job"
        );
        for (owner, ids) in by_owner {
            assert_eq!(ids.len(), 1, "{owner} has replacements {ids:?}");
        }
    }
    #[test]
    fn request_piercing_sets_the_intercept_override() {
        use crate::legend::LegendSetup;
        use crate::rng::Pcg32;
        let setup = LegendSetup::from_seed(46).encounter(0, 0).unwrap();
        let mut battle = LegendBattle::from_setup(setup, Pcg32::new(46), Pcg32::new(46)).unwrap();
        {
            let entry = UpgradeEntry {
                owner: 0,
                meta_idx: catalog().index_of("PERFECT_BLACK").unwrap(),
            };
            let mut ctx = UpgradeCtx::new(&mut battle, entry, 1, 0);
            ctx.request_piercing(true);
        }
        assert_eq!(battle.intercept_piercing_for_test(), Some(true));
    }
    #[test]
    fn batched_modifier_applies_every_unit_and_emits_one_event() {
        use crate::legend::LegendSetup;
        use crate::rng::Pcg32;
        let setup = LegendSetup::from_seed(46).encounter(0, 0).unwrap();
        let mut battle = LegendBattle::from_setup(setup, Pcg32::new(46), Pcg32::new(46)).unwrap();
        {
            let entry = UpgradeEntry {
                owner: 0,
                meta_idx: catalog().index_of("POLYMATH").unwrap(),
            };
            let mut ctx = UpgradeCtx::new(&mut battle, entry, 0, 0);
            ctx.add_modifier_batch(&[
                (0, Modifier::Haste, 2),
                (1, Modifier::Haste, 1),
                (2, Modifier::Haste, 3),
            ]);
        }
        assert_eq!(battle.units()[0].haste, 2);
        assert_eq!(battle.units()[1].haste, 1);
        assert_eq!(battle.units()[2].haste, 3);
    }
    #[test]
    fn folk_hero_template_bonus_raises_skill_and_spell_haste() {
        use crate::legend::LegendSetup;
        use crate::rng::Pcg32;
        let setup = LegendSetup::from_seed(46).encounter(0, 0).unwrap();
        let mut battle = LegendBattle::from_setup(setup, Pcg32::new(46), Pcg32::new(46)).unwrap();
        {
            let entry = UpgradeEntry {
                owner: 0,
                meta_idx: catalog().index_of("FOLK_HERO").unwrap(),
            };
            let mut ctx = UpgradeCtx::new(&mut battle, entry, 0, 0);
            ctx.add_player_template_bonus(1);
        }
        battle.cast_scroll("SPELL_RUSH");
        assert_eq!(battle.units()[0].haste, 2);
        assert_eq!(battle.units()[0].speed_up(), 0);
    }

    #[test]
    fn revision_scroll_cast_request_is_queued_for_the_campaign() {
        use crate::legend::{LegendParty, LegendSetup};
        use crate::rng::Pcg32;
        let setup = LegendSetup::from_seed(46).encounter(0, 0).unwrap();
        let mut party = LegendParty::new(
            46,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            0,
            false,
        )
        .unwrap();
        assert!(party.add_battle_scroll("SPELL_RUSH"));
        let mut battle =
            LegendBattle::from_party(setup, Pcg32::new(46), Pcg32::new(46), &mut party).unwrap();
        {
            let entry = UpgradeEntry {
                owner: 0,
                meta_idx: catalog().index_of("REVISION").unwrap(),
            };
            let mut ctx = UpgradeCtx::new(&mut battle, entry, 0, 0);
            assert!(ctx.cast_party_scroll(0));
            assert!(!ctx.cast_party_scroll(3));
        }
        assert_eq!(battle.take_scroll_cast_requests(), vec![0]);
    }

    #[test]
    fn all_216_upgrades_preserve_battle_invariants_under_random_rollouts() {
        use crate::Outcome;
        use crate::legend::{LegendParty, LegendSetup, legend_champions};
        use crate::rng::Pcg32;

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
            let id = meta.id;
            let data = &meta.data;
            let owner_champ = champs.iter().find(|c| c.id == data.owner).unwrap();
            let mut roster = ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"];
            roster[owner_champ.role] = owner_champ.id.as_str();
            if let Some(pair_id) = data.pair_champion_job.as_deref()
                && let Some(pair_champ) = champs.iter().find(|c| c.id == pair_id)
            {
                roster[pair_champ.role] = pair_champ.id.as_str();
            }
            let seed = 42 + idx as u64;
            let setup = LegendSetup::from_seed(seed).encounter(0, 0).unwrap();
            let mut party = LegendParty::new(seed, roster, owner_champ.role, true).unwrap();
            party.equip_for_fixture(owner_champ.id.as_str(), id);
            let mut battle =
                LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party)
                    .unwrap();

            for step in 0..24 {
                // Check core battle invariants after every step
                let blocked = battle.blocked_tiles();
                let mut occupied = 0u32;
                let mut living_champs = 0;
                let mut living_astrals = 0;
                for (u_idx, u) in battle.units().iter().enumerate() {
                    assert!(usize::from(u.tile()) < TILE_COUNT, "{id} step {step}");
                    assert!(u.max_health() >= 1, "{id} step {step} unit {u_idx}");
                    assert!(
                        u.health() <= u.max_health(),
                        "{id} step {step} unit {u_idx} hp {} > max {}",
                        u.health(),
                        u.max_health()
                    );
                    if u.health() != 0 {
                        let bit = 1u32 << u.tile();
                        assert_eq!(
                            occupied & bit,
                            0,
                            "{id} step {step} overlap tile {}",
                            u.tile()
                        );
                        assert_eq!(
                            blocked & bit,
                            0,
                            "{id} step {step} unit on blocked tile {}",
                            u.tile()
                        );
                        occupied |= bit;
                        if u_idx < PARTY_SIZE {
                            living_champs += 1;
                        } else if !u.is_minion() {
                            living_astrals += 1;
                        }
                    }
                }
                assert_eq!(
                    battle.upgrade_event_depth(),
                    0,
                    "{id} step {step} leaked depth"
                );
                if battle.outcome() == Outcome::Ongoing {
                    assert!(living_champs > 0, "{id} step {step}: Ongoing with 0 champs");
                    assert!(
                        living_astrals > 0,
                        "{id} step {step}: Ongoing with 0 astrals"
                    );
                } else {
                    break;
                }
                let legal: Vec<u16> = battle.legal_actions().iter().collect();
                assert!(!legal.is_empty(), "{id} step {step}: empty legal actions");
                let act = legal[(next_u64() as usize) % legal.len()];
                battle
                    .step(act)
                    .unwrap_or_else(|e| panic!("{id} step {step} act {act}: {e:?}"));
            }
        }
    }
}
