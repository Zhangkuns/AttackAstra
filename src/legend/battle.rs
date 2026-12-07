use super::upgrades::{
    self, BasicSkill, DamageSource, EVT_HEAL_BATCH, EVT_MINION_AGGREGATE, EVT_MINION_WAVE,
    EVT_MODIFIER_CHANGE, EVT_SKILL_EXECUTION, MAX_EQUIPPED_UPGRADES, UpgradeEvent, UpgradeMemory,
    UpgradeSet,
};
use super::{LegendParty, LegendSetup, legend_board};
use crate::{
    BitIndexes, Board, LegalActions, MAX_MOVE_RANGE, Outcome, Path, StepError, TILE_COUNT,
    rng::Pcg32,
};

use crate::settlement::{VictoryXp, efficiency_xp};

mod champion;
#[cfg(test)]
mod growth;
mod passives;
mod pathing;
mod scroll;
mod summon;

use passives::BattlePassives;
use summon::{BattleSummons, ShiftSkill};

const PARTY_SIZE: usize = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub(in crate::legend) enum Job {
    Templar,
    Acolyte,
    Gladiator,
    Troll,
    Siren,
    Zombie,
    Basilisk,
    Unicorn,
    Manticore,
    Dwarf,
    Elf,
    Cockatrice,
    Giant,
    Imp,
    Fairy,
    Gargoyle,
    Ooze,
    Angel,
    Devil,
    Goblin,
    Cerberus,
    Lich,
    Skeleton,
    Ogre,
    Banshee,
    Treant,
    Behemoth,
    Golem,
    Wurm,
    Slime,
    FireMinion,
    IceMinion,
    EarthMinion,
    DarkMinion,
    LightMinion,
    AirMinion,
    Bastion,
    Bombard,
    Tyrant,
    Druid,
    Oracle,
    Sorcerer,
    Architect,
    Butcher,
    Hunter,
    SoulMinion,
    BombMinion,
}

impl Job {
    pub(in crate::legend) fn id(self) -> &'static str {
        match self {
            Self::Templar => "TEMPLAR_JOB",
            Self::Acolyte => "ACOLYTE_JOB",
            Self::Gladiator => "GLADIATOR_JOB",
            Self::Troll => "TROLL_JOB",
            Self::Siren => "SIREN_JOB",
            Self::Zombie => "ZOMBIE_JOB",
            Self::Basilisk => "BASILISK_JOB",
            Self::Unicorn => "UNICORN_JOB",
            Self::Manticore => "MANTICORE_JOB",
            Self::Dwarf => "DWARF_JOB",
            Self::Elf => "ELF_JOB",
            Self::Cockatrice => "COCKATRICE_JOB",
            Self::Giant => "GIANT_JOB",
            Self::Imp => "IMP_JOB",
            Self::Fairy => "FAIRY_JOB",
            Self::Gargoyle => "GARGOYLE_JOB",
            Self::Ooze => "OOZE_JOB",
            Self::Golem => "GOLEM_JOB",
            Self::Wurm => "WURM_JOB",
            Self::Behemoth => "BEHEMOTH_JOB",
            Self::Treant => "TREANT_JOB",
            Self::Banshee => "BANSHEE_JOB",
            Self::Angel => "ANGEL_JOB",
            Self::Devil => "DEVIL_JOB",
            Self::Goblin => "GOBLIN_JOB",
            Self::Cerberus => "CERBERUS_JOB",
            Self::Lich => "LICH_JOB",
            Self::Skeleton => "SKELETON",
            Self::Ogre => "OGRE_JOB",
            Self::Slime => "SLIME",
            Self::FireMinion => "FIRE_MINION_JOB",
            Self::IceMinion => "ICE_MINION_JOB",
            Self::EarthMinion => "EARTH_MINION_JOB",
            Self::DarkMinion => "DARK_MINION_JOB",
            Self::LightMinion => "LIGHT_MINION_JOB",
            Self::AirMinion => "AIR_MINION_JOB",
            Self::Bastion => "BASTION_JOB",
            Self::Bombard => "BOMBARD_JOB",
            Self::Tyrant => "TYRANT_JOB",
            Self::Druid => "DRUID_JOB",
            Self::Oracle => "ORACLE_JOB",
            Self::Sorcerer => "SORCERER_JOB",
            Self::Architect => "ARCHITECT_JOB",
            Self::Butcher => "BUTCHER_JOB",
            Self::Hunter => "HUNTER_JOB",
            Self::SoulMinion => "THE_SOUL",
            Self::BombMinion => "BOMB",
        }
    }

    pub(in crate::legend) fn enemy_for_id(id: &str) -> Option<Self> {
        Some(match id {
            "TROLL_JOB" => Self::Troll,
            "SIREN_JOB" => Self::Siren,
            "ZOMBIE_JOB" => Self::Zombie,
            "BASILISK_JOB" => Self::Basilisk,
            "UNICORN_JOB" => Self::Unicorn,
            "MANTICORE_JOB" => Self::Manticore,
            "DWARF_JOB" => Self::Dwarf,
            "ELF_JOB" => Self::Elf,
            "COCKATRICE_JOB" => Self::Cockatrice,
            "GIANT_JOB" => Self::Giant,
            "IMP_JOB" => Self::Imp,
            "FAIRY_JOB" => Self::Fairy,
            "GARGOYLE_JOB" => Self::Gargoyle,
            "OOZE_JOB" => Self::Ooze,
            "GOLEM_JOB" => Self::Golem,
            "WURM_JOB" => Self::Wurm,
            "BEHEMOTH_JOB" => Self::Behemoth,
            "TREANT_JOB" => Self::Treant,
            "BANSHEE_JOB" => Self::Banshee,
            "ANGEL_JOB" => Self::Angel,
            "DEVIL_JOB" => Self::Devil,
            "GOBLIN_JOB" => Self::Goblin,
            "CERBERUS_JOB" => Self::Cerberus,
            "LICH_JOB" => Self::Lich,
            "OGRE_JOB" => Self::Ogre,
            _ => return None,
        })
    }

    pub(in crate::legend) fn is_astral(self) -> bool {
        !self.is_minion() && self.champion_role().is_none()
    }

    pub(in crate::legend) fn is_minion(self) -> bool {
        matches!(
            self,
            Self::FireMinion
                | Self::IceMinion
                | Self::EarthMinion
                | Self::DarkMinion
                | Self::LightMinion
                | Self::AirMinion
                | Self::SoulMinion
                | Self::BombMinion
        )
    }

    pub(in crate::legend) fn astral_par(self) -> u16 {
        match self {
            Self::Slime | Self::Skeleton => 0,
            Self::Angel | Self::Devil => 5,
            Self::Lich => 11,
            Self::Cerberus => 4,
            _ => 3,
        }
    }

    pub(in crate::legend) fn attack_order(self) -> u8 {
        match self {
            Self::Basilisk => 3,
            Self::Troll => 4,
            Self::Zombie => 5,
            Self::Unicorn => 6,
            Self::Manticore => 7,
            Self::Dwarf => 12,
            Self::Elf => 13,
            Self::Cockatrice => 14,
            Self::Giant => 15,
            Self::Angel => 0,
            Self::Cerberus => 2,
            Self::Goblin => 11,
            Self::Lich => 17,
            Self::Skeleton => 16,
            Self::Ogre => 18,
            Self::Banshee => 19,
            Self::Treant => 20,
            Self::Behemoth => 21,
            Self::Golem => 22,
            Self::Wurm => 23,
            Self::Fairy => 24,
            Self::Gargoyle => 25,
            Self::Ooze => 26,
            Self::Slime => 254,
            _ => u8::MAX,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegendUnit {
    pub(in crate::legend) job: Job,
    pub(in crate::legend) tile: u8,
    pub(in crate::legend) health: u16,
    pub(in crate::legend) max_health: u16,
    pub(in crate::legend) used: bool,
    pub(in crate::legend) revenge: u16,
    pub(in crate::legend) mark: u16,
    pub(in crate::legend) protect: bool,
    pub(in crate::legend) fatigue: bool,
    pub(in crate::legend) curse: bool,
    pub(in crate::legend) poison: bool,
    pub(in crate::legend) confuse: bool,
    pub(in crate::legend) damage_down: u16,
    pub(in crate::legend) activated: bool,
    pub(in crate::legend) rebirth: bool,
    pub(in crate::legend) damage_up: u16,
    pub(in crate::legend) earth_health: u16,
    pub(in crate::legend) health_up: u16,
    pub(in crate::legend) haste: u16,
    pub(in crate::legend) speed_up: u16,
    pub(in crate::legend) lunge: bool,
    /// `_alter_unit_stats` move-range changes (RABBIT_FOOT, DRYAD, ...).
    pub(in crate::legend) move_range_bonus: i16,
    /// `_alter_abilities` `can_path_through_obstacles` (HEAVYWEIGHT, ...).
    pub(in crate::legend) ignore_obstacles: bool,
    /// `_alter_abilities` edits to the basic skill damage templates.
    pub(in crate::legend) skill_damage_1_bonus: u16,
    pub(in crate::legend) skill_damage_2_bonus: u16,
    /// DREAMCATCHER: all of the champion's summons become repeatable.
    pub(in crate::legend) summons_repeatable: bool,
    /// GLOOM: bonus added to execute thresholds against this unit.
    pub(in crate::legend) execute_threshold_bonus: i16,
}

#[allow(dead_code)]
impl LegendUnit {
    fn new(job: Job, tile: u8, health: u16) -> Self {
        Self {
            job,
            tile,
            health,
            max_health: health,
            used: false,
            revenge: 0,
            mark: 0,
            protect: false,
            fatigue: false,
            curse: false,
            poison: false,
            confuse: false,
            damage_down: 0,
            activated: false,
            rebirth: false,
            damage_up: 0,
            earth_health: 0,
            health_up: 0,
            haste: 0,
            speed_up: 0,
            lunge: false,
            move_range_bonus: 0,
            ignore_obstacles: false,
            skill_damage_1_bonus: 0,
            skill_damage_2_bonus: 0,
            summons_repeatable: false,
            execute_threshold_bonus: 0,
        }
    }

    fn clear_death_modifiers(&mut self) {
        self.mark = 0;
        self.protect = false;
        self.fatigue = false;
        self.curse = false;
        self.poison = false;
        self.confuse = false;
        self.haste = 0;
        self.lunge = false;
    }

    pub fn job_id(self) -> &'static str {
        self.job.id()
    }
    pub fn tile(self) -> u8 {
        self.tile
    }
    pub fn health(self) -> u16 {
        self.health
    }
    pub fn max_health(self) -> u16 {
        self.max_health.saturating_add(self.earth_health)
    }
    pub fn used(self) -> bool {
        self.used
    }
    pub fn is_minion(self) -> bool {
        self.job.is_minion()
    }
    pub(in crate::legend) fn job(self) -> Job {
        self.job
    }
    pub(in crate::legend) fn mark(self) -> u16 {
        self.mark
    }
    pub(in crate::legend) fn poison(self) -> bool {
        self.poison
    }
    pub(in crate::legend) fn curse(self) -> bool {
        self.curse
    }
    pub(in crate::legend) fn confuse(self) -> bool {
        self.confuse
    }
    pub(in crate::legend) fn damage_up(self) -> u16 {
        self.damage_up
    }
    pub(in crate::legend) fn damage_down(self) -> u16 {
        self.damage_down
    }
    pub(in crate::legend) fn activated(self) -> bool {
        self.activated
    }
    pub(in crate::legend) fn move_range_bonus(self) -> i16 {
        self.move_range_bonus
    }
    pub(in crate::legend) fn ignores_obstacles(self) -> bool {
        self.ignore_obstacles
    }
    pub(in crate::legend) fn skill_damage_bonus(self, slot: usize) -> u16 {
        match slot {
            1 => self.skill_damage_1_bonus,
            2 => self.skill_damage_2_bonus,
            _ => 0,
        }
    }
    pub(in crate::legend) fn summons_repeatable(self) -> bool {
        self.summons_repeatable
    }
    pub(super) fn tile_features(self) -> [i16; 4] {
        let flags = i16::from(self.used)
            | (i16::from(self.protect) << 1)
            | (i16::from(self.fatigue) << 2)
            | (i16::from(self.curse) << 3)
            | (i16::from(self.poison) << 4)
            | (i16::from(self.confuse) << 5)
            | (i16::from(self.rebirth) << 6)
            | (i16::from(self.has_speed_up()) << 7)
            | ((self.speed_up.min(127) as i16) << 8);
        [
            i16::from(self.job as u8) + 1,
            self.health.min(i16::MAX as u16) as i16,
            self.max_health
                .saturating_add(self.earth_health)
                .min(i16::MAX as u16) as i16,
            flags,
        ]
    }
    pub(super) fn modifier_features(self) -> [i16; 5] {
        [
            self.mark.min(i16::MAX as u16) as i16,
            self.revenge.min(i16::MAX as u16) as i16,
            self.damage_up.min(i16::MAX as u16) as i16,
            self.damage_down.min(i16::MAX as u16) as i16,
            i16::from(self.activated),
        ]
    }

    pub fn has_rebirth(self) -> bool {
        self.rebirth
    }
    pub fn has_protect(self) -> bool {
        self.protect
    }
    pub fn haste(self) -> u16 {
        self.haste
    }
    pub fn has_speed_up(self) -> bool {
        self.speed_up != 0
    }
    pub fn speed_up(self) -> u16 {
        self.speed_up
    }
    pub fn has_lunge(self) -> bool {
        self.lunge
    }
    pub fn has_fatigue(self) -> bool {
        self.fatigue
    }
    pub fn revenge(self) -> u16 {
        self.revenge
    }
}

/// Legend combat for supported encounters, with basic champion skills.
#[derive(Clone)]
pub struct LegendBattle {
    board: &'static Board,
    blocked: u32,
    units: Vec<LegendUnit>,
    rng: Pcg32,
    global_rng: Pcg32,
    minion_job: Option<Job>,
    minions_per_turn: u8,
    turn: u32,
    actions: i32,
    overkill: u32,
    minions_killed: u16,
    extra_xp: u32,
    last_scroll: Option<&'static str>,
    last_scroll_code: i16,
    pending_skill_scrolls: (u16, usize),
    equipped_upgrades: u16,
    outcome: Outcome,
    recent_movers: [Option<(usize, Option<usize>)>; PARTY_SIZE],
    turn_start_health: [u16; PARTY_SIZE],
    passives: BattlePassives,
    summons: BattleSummons,
    /// The 216 selectable camp upgrades equipped on this party.
    upgrades: UpgradeSet,
    /// Re-entrancy guard for response dispatch (the original prunes nested
    /// `PassiveResponse` events for an outer listener; a flat dispatcher cannot).
    upgrade_event_depth: u8,
    /// Scrolls a responder gained during the battle; the campaign layer drains
    /// this after the enclosing cast.
    upgrade_scrolls: Vec<&'static str>,
    /// Persistent scratch state, one entry per equipped upgrade (inline, zero alloc).
    upgrade_memory: [UpgradeMemory; MAX_EQUIPPED_UPGRADES],
    /// Mirrored party scroll inventory (kept in sync by the camp layer).
    scroll_inventory: [Option<&'static str>; 4],
    /// Bombard bomb blast bonus from MUNITIONS_CACHE / SHORT_FUSE.
    bomb_damage_bonus: u16,
    /// Cause tag attached to Damage/Death events for the current phase.
    damage_cause: DamageSource,
    /// Party level (1-based) mirrored for level-gated upgrades.
    party_level: u8,
    /// Random-scroll requests queued by upgrades; the camp layer resolves them.
    upgrade_scroll_levels: Vec<u8>,
    /// Heals applied during the current player action.
    upgrade_heal_log: Vec<(usize, u16)>,
    /// Protect losses already reported by a synchronous path (damage
    /// consumption), so the phase-level mask diff does not double-dispatch.
    protect_loss_dispatched: u128,
    /// Interceptor override for the current Damage event's `piercing` flag.
    intercept_piercing: Option<bool>,
    /// The victory BattleEnd event fires once per battle.
    battle_end_dispatched: bool,
    /// FORGOTTEN_CIPHER: added to every level-3 scroll damage application.
    level3_scroll_damage_bonus: u16,
    /// Opt-in execute death responses (SHORT_FUSE/SABOTAGE); the captured
    /// scroll/skill executions do not run them unless such an upgrade asks.
    execute_death_responses: bool,
    /// FOLK_HERO: added to HASTE/SPEED values granted by player skills/spells.
    player_template_bonus: i16,
    /// REVISION: party scroll slots a responder asked the campaign to cast.
    scroll_cast_requests: Vec<usize>,
    /// Debuff ModifierChange events already emitted synchronously this phase
    /// (indexed by debuff 0..4, bit = unit index), so the phase diff does not double-dispatch.
    engine_modifier_dispatched: [u128; 4],
}

#[allow(dead_code)]
impl LegendBattle {
    /// Start the Legend encounter if its biome and enemy jobs are implemented.
    /// Uses the oracle's fixed Templar, Acolyte and Gladiator deployments.
    pub fn first_encounter(seed: u64) -> Option<Self> {
        Self::for_encounter(seed, 0, 0)
    }

    /// Starts an independent encounter with the battle RNG initialized from the seed.
    /// Returns `None` for an out-of-range index or a roster with unsupported jobs.
    pub fn for_encounter(seed: u64, region: usize, encounter: usize) -> Option<Self> {
        let setup = LegendSetup::from_seed(seed).encounter(region, encounter)?;
        Self::from_setup(setup, Pcg32::new(seed), Pcg32::new(seed))
    }

    /// Independent Legend encounter with a custom roster's basic skills.
    pub fn for_basic_roster(
        seed: u64,
        region: usize,
        encounter: usize,
        roster: [&str; 3],
    ) -> Option<Self> {
        let setup = LegendSetup::from_seed(seed).encounter(region, encounter)?;
        Self::from_setup_with_roster(setup, Pcg32::new(seed), Pcg32::new(seed), roster)
    }

    pub(super) fn from_setup(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
    ) -> Option<Self> {
        Self::from_setup_with_roster(
            setup,
            rng,
            global_rng,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
        )
    }

    pub(super) fn from_setup_with_roster(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        roster: [&str; 3],
    ) -> Option<Self> {
        Self::build(setup, rng, global_rng, roster, BattlePassives::default())
    }

    pub(super) fn from_party_inline(
        setup: super::InlineEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        party: &mut LegendParty,
    ) -> Option<Self> {
        let mut rng = rng;
        if setup.encounter == 0 {
            party.discover_opening_scroll(&mut rng);
        }
        let summons = BattleSummons::from_party(party, &mut rng);
        let mut battle = Self::construct_inline(
            setup,
            rng,
            global_rng,
            party.jobs(),
            BattlePassives::from_party(party),
        )?;
        battle.summons = summons;
        battle.equipped_upgrades = party.equipped().len() as u16;
        battle.upgrades = UpgradeSet::from_party(party);
        battle.reset_upgrade_memory();
        battle.sync_scroll_inventory(party);
        battle.party_level = party.level();
        upgrades::apply_stats(&mut battle);
        upgrades::apply_abilities(&mut battle);
        battle.start_turn();
        Some(battle)
    }

    pub(super) fn from_setup_inline(
        setup: super::InlineEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
    ) -> Option<Self> {
        let mut battle = Self::construct_inline(
            setup,
            rng,
            global_rng,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            BattlePassives::default(),
        )?;
        battle.start_turn();
        Some(battle)
    }

    fn construct_inline(
        setup: super::InlineEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        roster: [&str; 3],
        passives: BattlePassives,
    ) -> Option<Self> {
        let minion_job = match setup.biome_id {
            "RUINS_BIOME" => Some(Job::FireMinion),
            "HARBOR_BIOME" => Some(Job::IceMinion),
            "MOUNTAIN_BIOME" => Some(Job::EarthMinion),
            "SWAMP_BIOME" => Some(Job::DarkMinion),
            "FOREST_BIOME" => Some(Job::LightMinion),
            "DESERT_BIOME" => Some(Job::AirMinion),
            "BOSS_BIOME" => None,
            _ => return None,
        };
        let board = legend_board(setup.scenario_index)?;
        let mut units = Vec::with_capacity(TILE_COUNT);
        for (role, id) in roster.into_iter().enumerate() {
            let job = Job::champion_for_id(id)?;
            if job.champion_role() != Some(role) {
                return None;
            }
            let mut champion =
                LegendUnit::new(job, board.initial_pos[role], board.max_hp[role].into());
            champion.rebirth = passives.shibboleth;
            units.push(champion);
        }
        for &(job, tile, health) in &setup.enemies[..setup.enemy_len] {
            units.push(LegendUnit::new(job, tile, health));
        }
        Some(Self {
            board,
            blocked: board.blocked,
            units,
            rng,
            global_rng,
            minion_job,
            minions_per_turn: setup.minions_per_turn,
            turn: 0,
            actions: 0,
            overkill: 0,
            minions_killed: 0,
            extra_xp: 0,
            last_scroll: None,
            last_scroll_code: 0,
            pending_skill_scrolls: (0, 1),
            equipped_upgrades: 0,
            outcome: Outcome::Ongoing,
            recent_movers: [None; PARTY_SIZE],
            turn_start_health: [0; PARTY_SIZE],
            passives,
            summons: BattleSummons::default(),
            upgrades: UpgradeSet::default(),
            upgrade_event_depth: 0,
            upgrade_scrolls: Vec::new(),
            upgrade_memory: [UpgradeMemory::default(); MAX_EQUIPPED_UPGRADES],
            scroll_inventory: [None; 4],
            bomb_damage_bonus: 0,
            damage_cause: DamageSource::Other,
            party_level: 1,
            upgrade_scroll_levels: Vec::new(),
            upgrade_heal_log: Vec::new(),
            protect_loss_dispatched: 0,
            intercept_piercing: None,
            battle_end_dispatched: false,
            level3_scroll_damage_bonus: 0,
            execute_death_responses: false,
            player_template_bonus: 0,
            scroll_cast_requests: Vec::new(),
            engine_modifier_dispatched: [0; 4],
        })
    }

    pub(super) fn from_party(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        party: &mut LegendParty,
    ) -> Option<Self> {
        let mut rng = rng;
        if setup.encounter == 0 {
            party.discover_opening_scroll(&mut rng);
        }
        let summons = BattleSummons::from_party(party, &mut rng);
        let mut battle = Self::construct(
            setup,
            rng,
            global_rng,
            party.jobs(),
            BattlePassives::from_party(party),
        )?;
        battle.summons = summons;
        battle.equipped_upgrades = party.equipped().len() as u16;
        // The original applies `_alter_unit_stats` / `_alter_abilities` when
        // each champion is created, i.e. before the first TurnStart event.
        battle.upgrades = UpgradeSet::from_party(party);
        battle.reset_upgrade_memory();
        battle.sync_scroll_inventory(party);
        battle.party_level = party.level();
        upgrades::apply_stats(&mut battle);
        upgrades::apply_abilities(&mut battle);
        battle.start_turn();
        Some(battle)
    }

    /// Test/fixture constructor: builds the battle but does not start turn 1,
    /// so a fixture can inject health and modifiers before the first TurnStart.
    #[cfg(test)]
    pub(super) fn from_party_deferred(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        party: &mut LegendParty,
    ) -> Option<Self> {
        let mut rng = rng;
        if setup.encounter == 0 {
            party.discover_opening_scroll(&mut rng);
        }
        let summons = BattleSummons::from_party(party, &mut rng);
        let mut battle = Self::construct(
            setup,
            rng,
            global_rng,
            party.jobs(),
            BattlePassives::from_party(party),
        )?;
        battle.summons = summons;
        battle.equipped_upgrades = party.equipped().len() as u16;
        battle.upgrades = UpgradeSet::from_party(party);
        battle.reset_upgrade_memory();
        battle.sync_scroll_inventory(party);
        battle.party_level = party.level();
        upgrades::apply_stats(&mut battle);
        upgrades::apply_abilities(&mut battle);
        Some(battle)
    }

    fn build(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        roster: [&str; 3],
        passives: BattlePassives,
    ) -> Option<Self> {
        let mut battle = Self::construct(setup, rng, global_rng, roster, passives)?;
        battle.start_turn();
        Some(battle)
    }

    fn construct(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        roster: [&str; 3],
        passives: BattlePassives,
    ) -> Option<Self> {
        let minion_job = match setup.biome_id {
            "RUINS_BIOME" => Some(Job::FireMinion),
            "HARBOR_BIOME" => Some(Job::IceMinion),
            "MOUNTAIN_BIOME" => Some(Job::EarthMinion),
            "SWAMP_BIOME" => Some(Job::DarkMinion),
            "FOREST_BIOME" => Some(Job::LightMinion),
            "DESERT_BIOME" => Some(Job::AirMinion),
            "BOSS_BIOME" => None,
            _ => return None,
        };
        let board = legend_board(setup.scenario_index)?;
        let mut units = Vec::with_capacity(TILE_COUNT);
        for (role, id) in roster.into_iter().enumerate() {
            let job = Job::champion_for_id(id)?;
            if job.champion_role() != Some(role) {
                return None;
            }
            let mut champion =
                LegendUnit::new(job, board.initial_pos[role], board.max_hp[role].into());
            champion.rebirth = passives.shibboleth;
            units.push(champion);
        }
        for enemy in setup.enemies {
            let job = match enemy.job_id {
                "TROLL_JOB" => Job::Troll,
                "SIREN_JOB" => Job::Siren,
                "ZOMBIE_JOB" => Job::Zombie,
                "BASILISK_JOB" => Job::Basilisk,
                "UNICORN_JOB" => Job::Unicorn,
                "MANTICORE_JOB" => Job::Manticore,
                "DWARF_JOB" => Job::Dwarf,
                "ELF_JOB" => Job::Elf,
                "COCKATRICE_JOB" => Job::Cockatrice,
                "GIANT_JOB" => Job::Giant,
                "IMP_JOB" => Job::Imp,
                "FAIRY_JOB" => Job::Fairy,
                "GARGOYLE_JOB" => Job::Gargoyle,
                "OOZE_JOB" => Job::Ooze,
                "GOLEM_JOB" => Job::Golem,
                "WURM_JOB" => Job::Wurm,
                "BEHEMOTH_JOB" => Job::Behemoth,
                "TREANT_JOB" => Job::Treant,
                "BANSHEE_JOB" => Job::Banshee,
                "ANGEL_JOB" => Job::Angel,
                "DEVIL_JOB" => Job::Devil,
                "GOBLIN_JOB" => Job::Goblin,
                "CERBERUS_JOB" => Job::Cerberus,
                "LICH_JOB" => Job::Lich,
                "OGRE_JOB" => Job::Ogre,
                _ => return None,
            };
            let tile = board
                .coords
                .iter()
                .position(|p| p.map(i16::from) == enemy.coordinates)? as u8;
            units.push(LegendUnit::new(job, tile, enemy.health));
        }
        let battle = Self {
            board,
            blocked: board.blocked,
            units,
            rng,
            global_rng,
            minion_job,
            minions_per_turn: setup.minions_per_turn,
            turn: 0,
            actions: 0,
            overkill: 0,
            minions_killed: 0,
            extra_xp: 0,
            last_scroll: None,
            last_scroll_code: 0,
            pending_skill_scrolls: (0, 1),
            equipped_upgrades: 0,
            outcome: Outcome::Ongoing,
            recent_movers: [None; PARTY_SIZE],
            turn_start_health: [0; PARTY_SIZE],
            passives,
            summons: BattleSummons::default(),
            upgrades: UpgradeSet::default(),
            upgrade_event_depth: 0,
            upgrade_scrolls: Vec::new(),
            upgrade_memory: [UpgradeMemory::default(); MAX_EQUIPPED_UPGRADES],
            scroll_inventory: [None; 4],
            bomb_damage_bonus: 0,
            damage_cause: DamageSource::Other,
            party_level: 1,
            upgrade_scroll_levels: Vec::new(),
            upgrade_heal_log: Vec::new(),
            protect_loss_dispatched: 0,
            intercept_piercing: None,
            battle_end_dispatched: false,
            level3_scroll_damage_bonus: 0,
            execute_death_responses: false,
            player_template_bonus: 0,
            scroll_cast_requests: Vec::new(),
            engine_modifier_dispatched: [0; 4],
        };
        Some(battle)
    }

    pub(super) fn resample_tactical_rng(&mut self, seed: u64) {
        self.rng = Pcg32::new(seed);
        self.global_rng = Pcg32::new(seed ^ 0x9e3779b97f4a7c15);
    }

    pub(super) fn rng_states(&self) -> (Pcg32, Pcg32) {
        (self.rng, self.global_rng)
    }

    pub(super) fn battle_rng_mut(&mut self) -> &mut Pcg32 {
        &mut self.rng
    }

    pub(super) fn global_rng_mut(&mut self) -> &mut Pcg32 {
        &mut self.global_rng
    }

    pub fn board(&self) -> &'static Board {
        self.board
    }
    pub fn blocked_tiles(&self) -> u32 {
        self.blocked
    }
    // Most recent first, with 1-based party slots and zero for missing entries.
    pub(super) fn living_move_order(&self) -> impl Iterator<Item = i16> + '_ {
        self.recent_movers
            .iter()
            .flatten()
            .copied()
            .filter(|&(index, _)| self.units[index].health != 0)
            .take_while(|&(_, slot)| slot.is_none_or(|slot| self.summons.used_this_turn(slot)))
            .map(|(index, _)| index as i16 + 1)
    }

    pub fn units(&self) -> &[LegendUnit] {
        &self.units
    }
    pub fn turn(&self) -> u32 {
        self.turn
    }
    pub fn actions(&self) -> i32 {
        self.actions
    }
    // ---- additional camp-upgrade framework surface -------------------------

    pub(in crate::legend) fn upgrade_memory(&self) -> &[UpgradeMemory] {
        &self.upgrade_memory
    }

    pub(in crate::legend) fn upgrade_memory_mut(&mut self) -> &mut [UpgradeMemory] {
        &mut self.upgrade_memory
    }

    pub(in crate::legend) fn reset_upgrade_memory(&mut self) {
        self.upgrade_memory = [UpgradeMemory::default(); MAX_EQUIPPED_UPGRADES];
    }

    pub(in crate::legend) fn scroll_inventory(&self) -> &[Option<&'static str>; 4] {
        &self.scroll_inventory
    }

    pub(in crate::legend) fn sync_scroll_inventory(&mut self, party: &LegendParty) {
        self.scroll_inventory = *party.scrolls();
    }

    /// True when the mirrored inventory has a free slot beyond scrolls already
    /// queued by this action.
    pub(in crate::legend) fn scroll_space_available(&self) -> bool {
        let free = self
            .scroll_inventory
            .iter()
            .filter(|slot| slot.is_none())
            .count();
        free > self.upgrade_scrolls.len()
    }

    pub(in crate::legend) fn upgrade_destroy_obstacles(&mut self, tiles: u32) -> u32 {
        self.destroy_obstacles(tiles);
        tiles.count_ones()
    }

    pub(in crate::legend) fn upgrade_add_obstacles(&mut self, tiles: u32) {
        let free = tiles & !(self.blocked | self.occupancy());
        self.blocked |= free;
    }

    /// `Command_StealHealth`: clamp, bypass Protect/halving, no Damage event or
    /// overkill, then heal the stealer by what was taken.
    pub(in crate::legend) fn upgrade_steal_health(
        &mut self,
        target: usize,
        amount: u16,
        stealer: usize,
    ) -> u16 {
        if target >= self.units.len() || amount == 0 {
            return 0;
        }
        let unit = &mut self.units[target];
        if unit.health == 0 {
            return 0;
        }
        let stolen = amount.min(unit.health);
        unit.health -= stolen;
        if unit.health == 0 {
            unit.clear_death_modifiers();
            if unit.job.is_minion() && !unit.rebirth {
                self.minions_killed = self.minions_killed.saturating_add(1);
            }
        }
        if stolen != 0 && stealer < self.units.len() {
            self.heal_living(stealer, stolen);
        }
        if self.units[target].health == 0 {
            self.resolve_champion_rebirth(false);
            self.check_outcome();
        }
        stolen
    }

    pub(in crate::legend) fn upgrade_replace_summon(
        &mut self,
        owner: usize,
        used: &'static str,
        new: &'static str,
    ) -> bool {
        self.summons.replace_for_upgrade(owner, used, new)
    }

    pub(in crate::legend) fn upgrade_remove_summon(
        &mut self,
        owner: usize,
        used: &'static str,
    ) -> bool {
        self.summons.remove_for_upgrade(owner, used)
    }

    pub(in crate::legend) fn upgrade_refresh_summons(&mut self, owner: usize) {
        self.summons.refresh_summons(owner);
    }

    pub(in crate::legend) fn upgrade_add_bomb_damage(&mut self, amount: u16) {
        self.bomb_damage_bonus = self.bomb_damage_bonus.saturating_add(amount);
    }

    pub(in crate::legend) fn upgrade_channel_soul(&mut self, health: u16) {
        self.channel_soul(health);
    }

    /// `CommandExecutor.allow_to_move_again`: clears `used` and refunds one
    /// action when the champion had already acted.
    pub(in crate::legend) fn upgrade_refresh_skill(&mut self, index: usize) -> bool {
        if self.units[index].health == 0 {
            return false;
        }
        let used = self.units[index].used;
        self.units[index].used = false;
        if used && index < PARTY_SIZE {
            self.actions -= 1;
        }
        true
    }

    pub(in crate::legend) fn upgrade_request_random_scroll(&mut self, level: u8) {
        self.upgrade_scroll_levels.push(level);
    }

    pub(in crate::legend) fn take_random_scroll_requests(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.upgrade_scroll_levels)
    }

    pub(in crate::legend) fn upgrade_party_level(&self) -> u8 {
        self.party_level
    }

    pub(in crate::legend) fn upgrade_summons_for(&self, owner: usize) -> Vec<&'static str> {
        self.summons.skill_ids(owner)
    }

    pub(in crate::legend) fn upgrade_add_summon(&mut self, owner: usize, id: &'static str) -> bool {
        self.summons.add_for_upgrade(owner, id)
    }

    /// Sets Protect through the upgrade framework so engine paths and event
    /// responders observe a `ModifierChange` (BARRIER_BURST/DAWN_MIRROR/...).
    pub(in crate::legend) fn upgrade_set_protect(&mut self, index: usize, value: bool) {
        let changed = {
            let unit = &mut self.units[index];
            let previous = unit.protect;
            unit.protect = value;
            previous != value
        };
        if value && index < 128 {
            // A new Protect instance: a future loss is a fresh event.
            self.protect_loss_dispatched &= !(1u128 << index);
        }
        if changed && !self.upgrades.is_empty() && self.upgrade_event_depth < 7 {
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChange {
                    unit: index,
                    modifier: upgrades::Modifier::Protect,
                    value: if value { 1 } else { -1 },
                    source: None,
                },
            );
        }
    }

    fn engine_debuff_mask(&self) -> [u128; 4] {
        if !self.upgrades.wants(EVT_MODIFIER_CHANGE) {
            return [0; 4];
        }
        let mut masks = [0u128; 4];
        for (index, unit) in self.units.iter().enumerate().take(128) {
            if unit.health == 0 {
                continue;
            }
            let bit = 1u128 << index;
            if unit.fatigue {
                masks[0] |= bit;
            }
            if unit.poison {
                masks[1] |= bit;
            }
            if unit.curse {
                masks[2] |= bit;
            }
            if unit.confuse {
                masks[3] |= bit;
            }
        }
        masks
    }

    /// Dispatches the engine's direct debuff writes (fatigue/poison/curse/
    /// confuse) as `ModifierChange` events, once per change in the enclosing
    /// phase. `GLEAM` reads these with the original value/source timing.
    fn emit_engine_modifier_changes(&mut self, before: [u128; 4]) {
        if !self.upgrades.wants(EVT_MODIFIER_CHANGE) {
            return;
        }
        let after = self.engine_debuff_mask();
        let mods = [
            upgrades::Modifier::Fatigue,
            upgrades::Modifier::Poison,
            upgrades::Modifier::Curse,
            upgrades::Modifier::Confuse,
        ];
        for (flag, modifier) in mods.into_iter().enumerate() {
            let mut changed = (before[flag] ^ after[flag]) & !self.engine_modifier_dispatched[flag];
            while changed != 0 {
                let index = changed.trailing_zeros() as usize;
                changed &= changed - 1;
                let value = if after[flag] & (1u128 << index) != 0 {
                    1
                } else {
                    -1
                };
                upgrades::dispatch(
                    self,
                    &UpgradeEvent::ModifierChange {
                        unit: index,
                        modifier,
                        value,
                        source: None,
                    },
                );
            }
        }
        self.engine_modifier_dispatched = [0; 4];
    }

    fn upgrade_protect_mask(&self) -> u128 {
        if !self.upgrades.wants(EVT_MODIFIER_CHANGE) {
            return 0;
        }
        let mut mask = 0u128;
        for (index, unit) in self.units.iter().enumerate().take(128) {
            if unit.health != 0 && unit.protect {
                mask |= 1u128 << index;
            }
        }
        mask
    }

    /// Emits Protect gain/remove events for every change between two masks.
    fn emit_protect_changes(&mut self, before: u128) {
        if !self.upgrades.wants(EVT_MODIFIER_CHANGE) {
            return;
        }
        let after = self.upgrade_protect_mask();
        let mut gained = after & !before;
        while gained != 0 {
            let index = gained.trailing_zeros() as usize;
            gained &= gained - 1;
            self.protect_loss_dispatched &= !(1u128 << index);
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChange {
                    unit: index,
                    modifier: upgrades::Modifier::Protect,
                    value: 1,
                    source: None,
                },
            );
        }
        let mut lost = (before & !after) & !self.protect_loss_dispatched;
        while lost != 0 {
            let index = lost.trailing_zeros() as usize;
            lost &= lost - 1;
            self.protect_loss_dispatched |= 1u128 << index;
            if index < self.units.len() && self.units[index].protect {
                self.units[index].protect = false;
            }
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChange {
                    unit: index,
                    modifier: upgrades::Modifier::Protect,
                    value: -1,
                    source: match self.damage_cause {
                        DamageSource::Basic(actor)
                        | DamageSource::Summon(actor)
                        | DamageSource::Astral(actor) => Some(actor),
                        _ => None,
                    },
                },
            );
        }
    }

    pub(in crate::legend) fn upgrade_cast_scroll_now(&mut self, id: &'static str) {
        self.cast_scroll(id);
        self.sync_scroll_inventory_after_upgrade();
    }

    fn sync_scroll_inventory_after_upgrade(&mut self) {}

    /// Most recent actor this turn (`(unit index, summon slot)`), if any.
    pub(in crate::legend) fn recent_mover(&self) -> Option<(usize, Option<usize>)> {
        self.recent_movers[0]
    }

    pub(in crate::legend) fn upgrade_heals(&self) -> &[(usize, u16)] {
        &self.upgrade_heal_log
    }

    pub(in crate::legend) fn clear_upgrade_heals(&mut self) {
        self.upgrade_heal_log.clear();
    }

    /// Starts turn 1 for a fixture built with [`Self::from_party_deferred`].
    #[cfg(test)]
    pub(super) fn start_turn_for_fixture(&mut self) {
        self.start_turn();
    }

    #[cfg(test)]
    pub(super) fn set_abattoir_fixture(&mut self) {
        self.units[PARTY_SIZE].health = 1;
        self.units[PARTY_SIZE].protect = true;
    }

    pub(super) fn observation_counters(&self) -> [i16; 3] {
        [
            self.overkill.min(i16::MAX as u32) as i16,
            self.extra_xp.min(i16::MAX as u32) as i16,
            self.minions_killed.min(i16::MAX as u16) as i16,
        ]
    }

    #[inline(always)]
    pub(super) fn last_scroll_code(&self) -> i16 {
        self.last_scroll_code
    }

    pub fn overkill(&self) -> u32 {
        self.overkill
    }
    /// Settlement for the verified basic-skill roster. Rebirth does not award kill XP.
    pub fn victory_xp(&self) -> Option<VictoryXp> {
        if self.outcome != Outcome::Victory {
            return None;
        }
        let mut astrals = 0;
        let mut par = 0;
        for unit in self.units[PARTY_SIZE..]
            .iter()
            .filter(|unit| unit.job.is_astral())
        {
            let job_par = unit.job.astral_par();
            astrals += 6 * u16::from(job_par != 0);
            par += job_par;
        }
        let survivors = self.units[..PARTY_SIZE]
            .iter()
            .filter(|unit| unit.health > 0)
            .count();
        Some(VictoryXp {
            astrals,
            minions: self.minions_killed,
            overkill: self.overkill.try_into().unwrap_or(u16::MAX),
            survivors: 6 * survivors as u16,
            efficiency: efficiency_xp(i64::from(self.actions) - i64::from(par)),
            extra: self.extra_xp,
        })
    }

    pub fn outcome(&self) -> Outcome {
        self.outcome
    }

    // ---- camp-upgrade framework surface -------------------------------------
    // These are `pub(in crate::legend)` so `legend::upgrades` can drive the
    // 216 camp upgrades without editing this file.

    pub(in crate::legend) fn basic_skill(&self, actor: usize) -> BasicSkill {
        upgrades::basic_skill(self, actor)
    }

    pub(in crate::legend) fn upgrade_set(&self) -> &UpgradeSet {
        &self.upgrades
    }

    pub(in crate::legend) fn upgrade_event_depth(&self) -> u8 {
        self.upgrade_event_depth
    }

    pub(in crate::legend) fn set_upgrade_event_depth(&mut self, depth: u8) {
        self.upgrade_event_depth = depth;
    }

    pub(in crate::legend) fn units_mut(&mut self) -> &mut Vec<LegendUnit> {
        &mut self.units
    }

    pub(in crate::legend) fn upgrade_damage(
        &mut self,
        index: usize,
        amount: u16,
        piercing: bool,
    ) -> u16 {
        let previous = self.damage_cause;
        self.damage_cause = DamageSource::Upgrade;
        let dealt = self.apply_damage(index, amount, piercing);
        self.damage_cause = previous;
        if dealt != 0 && self.units[index].health == 0 {
            self.resolve_champion_rebirth(false);
            self.check_outcome();
        }
        dealt
    }

    pub(in crate::legend) fn upgrade_execute(&mut self, index: usize) {
        self.execute_unit(index);
        self.resolve_champion_rebirth(false);
        self.check_outcome();
    }

    pub(in crate::legend) fn upgrade_heal(&mut self, index: usize, amount: u16) -> u16 {
        self.heal_living(index, amount)
    }

    pub(in crate::legend) fn upgrade_apply_event_damage(
        &mut self,
        targets: Vec<(usize, u16)>,
        piercing: bool,
    ) -> u16 {
        let previous = self.damage_cause;
        self.damage_cause = DamageSource::Upgrade;
        let deaths = self.apply_event_damage(targets, piercing).0.astral_deaths;
        self.damage_cause = previous;
        deaths
    }

    pub(in crate::legend) fn upgrade_apply_modifier(
        &mut self,
        index: usize,
        modifier: upgrades::Modifier,
        value: i16,
    ) {
        let flag = match modifier {
            upgrades::Modifier::Fatigue => Some(0),
            upgrades::Modifier::Poison => Some(1),
            upgrades::Modifier::Curse => Some(2),
            upgrades::Modifier::Confuse => Some(3),
            _ => None,
        };
        if let Some(flag) = flag
            && index < 128
        {
            self.engine_modifier_dispatched[flag] |= 1u128 << index;
        }
        let unit = &mut self.units[index];
        let positive = value > 0;
        let amount = value.unsigned_abs();
        match modifier {
            upgrades::Modifier::Revenge => {
                if positive {
                    unit.revenge = unit.revenge.saturating_add(amount).min(999);
                } else {
                    unit.revenge = unit.revenge.saturating_sub(amount);
                }
            }
            upgrades::Modifier::Mark => {
                if positive {
                    unit.mark = unit.mark.saturating_add(amount).min(999);
                } else {
                    unit.mark = unit.mark.saturating_sub(amount);
                }
            }
            upgrades::Modifier::Protect => unit.protect = positive,
            upgrades::Modifier::Haste => {
                if positive {
                    unit.haste = unit.haste.saturating_add(amount).min(999);
                } else {
                    unit.haste = unit.haste.saturating_sub(amount);
                }
            }
            upgrades::Modifier::SpeedUp => {
                if positive {
                    unit.speed_up = unit.speed_up.saturating_add(amount).min(999);
                } else {
                    unit.speed_up = unit.speed_up.saturating_sub(amount);
                }
            }
            upgrades::Modifier::Fatigue => unit.fatigue = positive,
            upgrades::Modifier::Poison => unit.poison = positive,
            upgrades::Modifier::Curse => unit.curse = positive,
            upgrades::Modifier::Confuse => unit.confuse = positive,
            upgrades::Modifier::Rebirth => unit.rebirth = positive,
            upgrades::Modifier::DamageUp => {
                if positive {
                    unit.damage_up = unit.damage_up.saturating_add(amount).min(999);
                } else {
                    unit.damage_up = unit.damage_up.saturating_sub(amount);
                }
            }
            upgrades::Modifier::DamageDown => {
                if positive {
                    unit.damage_down = unit.damage_down.saturating_add(amount).min(999);
                } else {
                    unit.damage_down = unit.damage_down.saturating_sub(amount);
                }
            }
            upgrades::Modifier::Activated => unit.activated = positive,
            upgrades::Modifier::Lunge => unit.lunge = positive,
        }
    }

    pub(in crate::legend) fn upgrade_add_modifier(
        &mut self,
        index: usize,
        modifier: upgrades::Modifier,
        value: i16,
        depth: u8,
    ) {
        self.upgrade_apply_modifier(index, modifier, value);
        if depth < 7 {
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChange {
                    unit: index,
                    modifier,
                    value,
                    source: Some(index),
                },
            );
        }
    }

    pub(in crate::legend) fn upgrade_add_modifier_batch(
        &mut self,
        units: &[(usize, upgrades::Modifier, i16)],
        depth: u8,
    ) {
        for &(index, modifier, value) in units {
            self.upgrade_apply_modifier(index, modifier, value);
        }
        if depth < 7 && !units.is_empty() {
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChangeBatch {
                    units: units.to_vec(),
                    source: None,
                },
            );
        }
    }

    pub(in crate::legend) fn upgrade_add_player_template_bonus(&mut self, amount: i16) {
        self.player_template_bonus = self.player_template_bonus.saturating_add(amount);
    }

    pub(in crate::legend) fn upgrade_template_gain(&self, base: u16) -> u16 {
        if base == 0 {
            // The scroll/skill call sites use 0 to mean "this template does not
            // exist"; FOLK_HERO must not invent a SPEED_UP on RUSH/LUNGE.
            0
        } else {
            (i32::from(base) + i32::from(self.player_template_bonus)).max(0) as u16
        }
    }

    pub(in crate::legend) fn upgrade_request_scroll_cast(&mut self, slot: usize) -> bool {
        if self.scroll_inventory[slot].is_none() {
            return false;
        }
        self.scroll_cast_requests.push(slot);
        true
    }

    pub(in crate::legend) fn take_scroll_cast_requests(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.scroll_cast_requests)
    }

    pub(in crate::legend) fn upgrade_enable_execute_death_responses(&mut self) {
        self.execute_death_responses = true;
    }

    pub(in crate::legend) fn upgrade_add_level3_scroll_damage(&mut self, amount: u16) {
        self.level3_scroll_damage_bonus = self.level3_scroll_damage_bonus.saturating_add(amount);
    }

    #[cfg(test)]
    pub(in crate::legend) fn intercept_piercing_for_test(&self) -> Option<bool> {
        self.intercept_piercing
    }

    pub(in crate::legend) fn upgrade_set_intercept_piercing(&mut self, piercing: bool) {
        self.intercept_piercing = Some(piercing);
    }

    pub(in crate::legend) fn upgrade_add_extra_xp(&mut self, amount: u32) {
        self.extra_xp = self.extra_xp.saturating_add(amount);
    }

    pub(in crate::legend) fn upgrade_queue_scroll(&mut self, id: &'static str) {
        self.upgrade_scrolls.push(id);
    }

    pub(in crate::legend) fn take_upgrade_scrolls(&mut self) -> Vec<&'static str> {
        std::mem::take(&mut self.upgrade_scrolls)
    }

    pub(in crate::legend) fn upgrade_spawn(&mut self, job: Job, tile: u8, health: u16) -> usize {
        self.spawn(job, tile, health)
    }

    /// Queue/response entry point for events emitted outside this file.
    pub(in crate::legend) fn dispatch_upgrade_event(&mut self, event: UpgradeEvent) -> bool {
        upgrades::dispatch(self, &event)
    }

    pub(in crate::legend) fn on_scroll_gained(&mut self, id: &'static str) {
        upgrades::dispatch(self, &UpgradeEvent::SpellGain { spell: id });
    }

    fn champion_move_range(&self, index: usize) -> u8 {
        let unit = self.units[index];
        let base = i32::from(self.board.move_range[index]);
        let total = base + i32::from(unit.haste) + i32::from(unit.speed_up)
            - i32::from(unit.fatigue)
            + i32::from(unit.move_range_bonus);
        total.clamp(1, MAX_MOVE_RANGE as i32) as u8
    }

    /// Movement tiles for one champion, including `_alter_abilities` pathing
    /// (`can_path_through_obstacles`).
    #[inline]
    fn movement_tiles(&self, index: usize) -> u32 {
        let unit = self.units[index];
        let range = self.champion_move_range(index);
        let from = usize::from(unit.tile);
        if unit.ignore_obstacles {
            self.board.unblocked_reach_within[from][usize::from(range)]
        } else if self.blocked == self.board.blocked {
            self.board.reach_within[from][usize::from(range)]
        } else {
            pathing::reachable_tiles(self.board, self.blocked, from, range)
        }
    }

    #[inline]
    pub fn legal_actions(&self) -> LegalActions {
        if self.outcome != Outcome::Ongoing {
            return LegalActions(0);
        }
        let mut mask = 1;
        for (i, unit) in self.units[..PARTY_SIZE].iter().enumerate() {
            if unit.health != 0 && !unit.used {
                let tiles = self.movement_tiles(i);
                mask |= u128::from(tiles) << (1 + TILE_COUNT * i);
            }
        }
        LegalActions(mask)
    }

    pub fn step(&mut self, action: u16) -> Result<(), StepError> {
        if self.outcome != Outcome::Ongoing {
            return Err(StepError::EpisodeOver);
        }
        if action == 0 {
            self.end_turn();
            return Ok(());
        }
        let offset = usize::from(action - 1);
        let actor = offset / TILE_COUNT;
        let dest = offset % TILE_COUNT;
        if actor >= PARTY_SIZE {
            return Err(StepError::IllegalAction(action));
        }
        let unit = self.units[actor];
        if unit.health == 0 || unit.used || (self.movement_tiles(actor) & (1u32 << dest)) == 0 {
            return Err(StepError::IllegalAction(action));
        }
        self.use_skill(
            actor,
            dest,
            ShiftSkill::Basic(self.basic_skill(actor)),
            None,
            None,
        );
        Ok(())
    }

    fn damage(&mut self, index: usize, amount: u16) -> u16 {
        self.apply_damage(index, amount, false)
    }

    fn apply_damage(&mut self, index: usize, mut amount: u16, mut piercing: bool) -> u16 {
        if amount == 0 || self.units[index].health == 0 {
            return 0;
        }
        // `_intercept_event` runs before the original Damage event is applied;
        // an interceptor may also rewrite the amount (CRUMPLE).
        let cause = self.damage_cause;
        let source = match cause {
            DamageSource::Basic(actor)
            | DamageSource::Summon(actor)
            | DamageSource::Astral(actor) => Some(actor),
            DamageSource::Scroll(_)
            | DamageSource::Bomb
            | DamageSource::Upgrade
            | DamageSource::Modifier
            | DamageSource::Other => None,
        };
        if self.level3_scroll_damage_bonus != 0
            && let DamageSource::Scroll(id) = cause
            && super::camp::scroll_power_static(id) == 3
        {
            amount = amount.saturating_add(self.level3_scroll_damage_bonus);
        }
        self.intercept_piercing = None;
        let mut intercepted = amount;
        if upgrades::intercept(
            self,
            &UpgradeEvent::Damage {
                target: index,
                raw_amount: amount,
                amount,
                overkill: 0,
                piercing,
                source,
                cause,
            },
            &mut intercepted,
        ) {
            return 0;
        }
        amount = intercepted;
        if let Some(override_piercing) = self.intercept_piercing.take() {
            piercing = override_piercing;
        }
        let unit = &mut self.units[index];
        if unit.protect && !piercing {
            unit.protect = false;
            if index < 128 {
                self.protect_loss_dispatched |= 1u128 << index;
            }
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChange {
                    unit: index,
                    modifier: upgrades::Modifier::Protect,
                    value: -1,
                    source: match self.damage_cause {
                        DamageSource::Basic(actor)
                        | DamageSource::Summon(actor)
                        | DamageSource::Astral(actor) => Some(actor),
                        _ => None,
                    },
                },
            );
            return 0;
        }
        if !piercing && matches!(unit.job, Job::Gargoyle | Job::Lich) {
            amount /= 2;
        }
        let health_before = unit.health;
        let raw_amount = amount;
        let removed_mark = unit.mark;
        let had_protect = unit.protect;
        let overkill = if index >= PARTY_SIZE && !unit.rebirth {
            amount.saturating_sub(health_before)
        } else {
            0
        };
        self.overkill += u32::from(overkill);
        let dealt = amount.min(health_before);
        unit.health -= dealt;
        let lethal = unit.health == 0;
        if lethal {
            unit.clear_death_modifiers();
            if unit.job.is_minion() && !unit.rebirth {
                self.minions_killed = self.minions_killed.saturating_add(1);
            }
        }
        if dealt != 0 {
            upgrades::dispatch(
                self,
                &UpgradeEvent::Damage {
                    target: index,
                    raw_amount,
                    amount: dealt,
                    overkill,
                    piercing,
                    source,
                    cause,
                },
            );
        }
        if lethal {
            let death_overkill = raw_amount.saturating_sub(health_before);
            let _ = had_protect;
            upgrades::dispatch(
                self,
                &UpgradeEvent::Death {
                    unit: index,
                    cause,
                    overkill: death_overkill,
                    removed_mark,
                },
            );
        }
        dealt
    }

    fn execute_unit(&mut self, index: usize) {
        let unit = &mut self.units[index];
        let job = unit.job;
        let tile = unit.tile;
        let max_health = unit.max_health;
        let overkill = std::mem::take(&mut unit.health);
        if overkill == 0 {
            return;
        }
        unit.clear_death_modifiers();
        if index >= PARTY_SIZE && !unit.rebirth {
            self.overkill += u32::from(overkill);
            if unit.job.is_minion() {
                self.minions_killed = self.minions_killed.saturating_add(1);
            }
        }
        let cause = self.damage_cause;
        let removed_mark = self.units[index].mark;
        upgrades::dispatch(self, &UpgradeEvent::UnitExecution { unit: index });
        upgrades::dispatch(
            self,
            &UpgradeEvent::Death {
                unit: index,
                cause,
                overkill,
                removed_mark,
            },
        );
        if self.execute_death_responses && index >= PARTY_SIZE && self.outcome == Outcome::Ongoing {
            self.run_executed_minion_death_responses(job, tile, max_health);
        }
    }

    /// Executions run the same minion death passives as a normal death
    /// (`Command_KillUnits` dispatches the death response after the kill).
    fn run_executed_minion_death_responses(&mut self, job: Job, tile: u8, max_health: u16) {
        match job {
            Job::AirMinion => self.explode_air_minions(1 << tile),
            Job::BombMinion => {
                self.explode_bombs(1 << tile);
            }
            Job::SoulMinion => {
                self.soul_death_damage(max_health);
            }
            Job::EarthMinion => {
                self.update_earth_health();
            }
            Job::Ooze => self.spawn_slimes(usize::from(tile)),
            _ => return,
        }
        self.resolve_champion_rebirth(true);
        self.check_outcome();
    }

    fn resolve_champion_rebirth(&mut self, from_player_skill: bool) -> usize {
        let mut revived = 0;
        let mut revived_units = [0usize; PARTY_SIZE];
        for (index, champion) in self.units[..PARTY_SIZE].iter_mut().enumerate() {
            if champion.health != 0 || !champion.rebirth {
                continue;
            }
            champion.health = champion.max_health;
            champion.rebirth = false;
            if std::mem::take(&mut champion.used) && from_player_skill {
                self.actions -= 1;
            }
            revived_units[revived] = index;
            revived += 1;
        }
        for &unit in &revived_units[..revived] {
            upgrades::dispatch(self, &UpgradeEvent::Revival { unit });
        }
        revived
    }

    fn settle_shibboleth(&mut self, revived: usize) {
        if revived > 0 && self.passives.shibboleth && self.units[1].health != 0 {
            for champion in &mut self.units[..PARTY_SIZE] {
                champion.rebirth = false;
            }
        }
    }

    pub(in crate::legend) fn check_outcome(&mut self) {
        if self.units[..PARTY_SIZE].iter().all(|u| u.health == 0) {
            self.outcome = Outcome::Defeat;
        } else if !self
            .units
            .iter()
            .any(|u| u.health != 0 && u.job.is_astral())
        {
            self.outcome = Outcome::Victory;
            if !self.battle_end_dispatched {
                self.battle_end_dispatched = true;
                upgrades::dispatch(self, &UpgradeEvent::BattleEnd { victory: true });
            }
        }
    }

    fn occupancy(&self) -> u32 {
        self.units
            .iter()
            .filter(|unit| unit.health != 0)
            .fold(0, |mask, unit| mask | (1 << unit.tile))
    }

    fn shift_path(&self, from: usize, to: usize) -> Option<Path> {
        let path = self.board.paths[from][to];
        if self.blocked == self.board.blocked {
            return (path.len != 0).then_some(path);
        }
        // A shortest original path stays canonical if newly blocked cells do
        // not affect any paths through the search frontier. Re-run the original
        // priority-queue traversal to preserve its tie order on modified boards.
        pathing::shift_path(self.board, self.blocked, from, to)
    }

    pub(super) fn take_skill_scrolls(&mut self) -> (u16, usize) {
        std::mem::replace(&mut self.pending_skill_scrolls, (0, 1))
    }

    fn use_skill(
        &mut self,
        actor: usize,
        destination: usize,
        selected: ShiftSkill,
        summon_slot: Option<usize>,
        party: Option<&mut LegendParty>,
    ) {
        self.upgrade_heal_log.clear();
        let rank = self
            .recent_movers
            .iter()
            .position(|entry| entry.is_some_and(|(index, _)| index == actor))
            .unwrap_or(PARTY_SIZE - 1);
        self.recent_movers[..=rank].rotate_right(1);
        self.recent_movers[0] = Some((actor, summon_slot));
        let skill = self.summons.effective_skill(selected);
        self.summons.record_skill(selected);
        let rebirth_before = self.champion_rebirth_count();
        self.execute_skill(actor, destination, (skill, selected, summon_slot), party);
        self.settle_shibboleth(rebirth_before.saturating_sub(self.champion_rebirth_count()));
    }

    fn gain_skill_speed(&mut self, actor: usize) {
        let gain = self.upgrade_template_gain(1);
        let unit = &mut self.units[actor];
        if unit.health != 0 {
            unit.speed_up = (unit.speed_up + gain).min(999);
        }
    }

    fn champion_rebirth_count(&self) -> usize {
        self.units[..PARTY_SIZE]
            .iter()
            .filter(|u| u.rebirth)
            .count()
    }

    fn execute_skill(
        &mut self,
        actor: usize,
        destination: usize,
        selection: (ShiftSkill, ShiftSkill, Option<usize>),
        mut party: Option<&mut LegendParty>,
    ) {
        let (skill, selected, summon_slot) = selection;
        self.damage_cause = match skill {
            ShiftSkill::Basic(_) => DamageSource::Basic(actor),
            _ => DamageSource::Summon(actor),
        };
        let last_scroll = self.last_scroll;
        let start = self.units[actor].tile;
        let mut swaps = [(usize::MAX, 0u16); MAX_MOVE_RANGE];
        let mut destroyed_obstacles = 0u16;
        let ignores_obstacles =
            matches!(skill, ShiftSkill::Basic(_)) && self.units[actor].ignore_obstacles;
        let path = if skill.swaps_on_teleport() {
            let (index, target) = self
                .units
                .iter_mut()
                .enumerate()
                .find(|(_, unit)| unit.health != 0 && usize::from(unit.tile) == destination)
                .expect("legal teleport target");
            target.tile = start;
            swaps[0] = (index, 1);
            // It counts as movement of both units, but has no shift steps.
            Path::default()
        } else if skill.teleports_to_empty() {
            Path::default()
        } else {
            let path = if skill.crosses_obstacles() || ignores_obstacles {
                let path = pathing::shift_path(self.board, 0, usize::from(start), destination)
                    .unwrap_or_default();
                let mut destroyed = 0u32;
                for &tile in &path.steps[..usize::from(path.len)] {
                    if self.blocked & (1 << tile) != 0 {
                        destroyed |= 1 << tile;
                    }
                }
                destroyed_obstacles = destroyed.count_ones() as u16;
                self.destroy_obstacles(destroyed);
                path
            } else {
                // A legal action's destination can lose its blocked-aware path
                // after the skill's own pre-move board changes (destroyed or
                // displaced obstacles). Treat that as a zero-length shift
                // instead of panicking; the skill still resolves at the
                // destination.
                self.shift_path(usize::from(start), destination)
                    .unwrap_or_default()
            };
            let mut previous = start;
            for (step, &tile) in path.steps[..path.len as usize].iter().enumerate() {
                if let Some((i, unit)) = self
                    .units
                    .iter_mut()
                    .enumerate()
                    .find(|(_, u)| u.health != 0 && u.tile == tile)
                {
                    unit.tile = previous;
                    swaps[step] = (i, step as u16 + 1);
                }
                previous = tile;
            }
            path
        };
        self.units[actor].tile = destination as u8;
        let mut judgement_revenge = 0;
        let mut blinding_allies = 0;
        let mut study_power = 1;
        let shifted_tiles = || {
            swaps
                .iter()
                .filter_map(|&(index, _)| self.units.get(index))
                .fold(0, |tiles, unit| tiles | (1 << unit.tile))
        };
        let protect_before = self.upgrade_protect_mask();
        let debuffs_before = self.engine_debuff_mask();
        let want_skill_events = self
            .upgrades
            .wants(EVT_SKILL_EXECUTION | EVT_MINION_AGGREGATE);
        let mut health_before_buf = [0u16; 64];
        let health_before_len = if want_skill_events {
            let n = self.units.len().min(health_before_buf.len());
            for (dst, u) in health_before_buf[..n].iter_mut().zip(&self.units[..n]) {
                *dst = u.health;
            }
            n
        } else {
            0
        };
        let mut execution_area = 0;
        let mut secondary_damage = [0; TILE_COUNT];
        let mut followup_wave = false;
        let mut steal_targets = 0;
        let mut stealer = actor;
        let mut stolen_health = 0;
        let mut sanctuary_allies = 0;
        let mut soul_channel_after_execution = 0;
        let mut damage_piercing = false;
        let damage = match skill {
            ShiftSkill::Basic(basic) => {
                let (damage, piercing) =
                    self.basic_skill_damage(basic, actor, start, destination, path, &swaps);
                damage_piercing = piercing;
                damage
            }
            ShiftSkill::Duplicate => {
                let rays = self.board.rays[destination];
                for i in 0..self.units.len() {
                    if rays & (1 << self.units[i].tile) != 0 {
                        self.heal_living(i, 2);
                    }
                }
                [0; TILE_COUNT]
            }
            ShiftSkill::Esoterica
            | ShiftSkill::ManaRift
            | ShiftSkill::Reincarnate
            | ShiftSkill::SleightOfHand => {
                let (tiles, amount) = match skill {
                    ShiftSkill::Esoterica => (self.board.rays[destination], 2),
                    ShiftSkill::ManaRift => (
                        self.board.neighbors[destination],
                        last_scroll.map_or(0, super::camp::scroll_power),
                    ),
                    ShiftSkill::Reincarnate => (shifted_tiles(), 1),
                    _ => (shifted_tiles(), 2),
                };
                let mut damage = [0; TILE_COUNT];
                for tile in BitIndexes(tiles & self.occupancy()) {
                    damage[tile] = amount;
                }
                damage
            }
            ShiftSkill::TimeLoop
            | ShiftSkill::StutterStep
            | ShiftSkill::TemporalShunt
            | ShiftSkill::Doppelganger
            | ShiftSkill::PhaseLeap
            | ShiftSkill::Glide
            | ShiftSkill::PerfectForm
            | ShiftSkill::SilentCall
            | ShiftSkill::Capitalize
            | ShiftSkill::Osmosis
            | ShiftSkill::Gambit
            | ShiftSkill::Martyrdom
            | ShiftSkill::Geomancy
            | ShiftSkill::VoidLink => [0; TILE_COUNT],
            ShiftSkill::Equalize => {
                let mut targets = swaps
                    .iter()
                    .filter_map(|&(index, _)| self.units.get(index).map(|_| index));
                if let Some(donor) = targets.next() {
                    steal_targets = 1 << self.units[donor].tile;
                    stealer = targets.next_back().unwrap_or(actor);
                }
                [0; TILE_COUNT]
            }
            ShiftSkill::Totality => {
                for unit in self.units.iter().filter(|u| u.health != 0) {
                    let tile = usize::from(unit.tile);
                    if self.board.rays[destination] & (1 << tile) == 0 {
                        continue;
                    }
                    if unit.health >= self.units[actor].health {
                        steal_targets |= 1 << tile;
                    } else {
                        secondary_damage[tile] = 3;
                    }
                }
                followup_wave = true;
                [0; TILE_COUNT]
            }
            ShiftSkill::Sanctuary | ShiftSkill::IronBody => {
                let area = self.board.neighbors[destination];
                let mut damage = [0; TILE_COUNT];
                for (index, unit) in self.units.iter().enumerate().filter(|(_, u)| u.health != 0) {
                    if area & (1 << unit.tile) != 0 {
                        if skill == ShiftSkill::IronBody {
                            damage[usize::from(unit.tile)] = 2;
                        } else if index < PARTY_SIZE {
                            sanctuary_allies |= 1 << index;
                        } else {
                            damage[usize::from(unit.tile)] = 3;
                        }
                    }
                    if skill == ShiftSkill::IronBody
                        && unit.job.is_astral()
                        && destroyed_obstacles != 0
                    {
                        secondary_damage[usize::from(unit.tile)] = 2 * destroyed_obstacles;
                    }
                }
                if skill == ShiftSkill::IronBody {
                    followup_wave = secondary_damage.iter().any(|&amount| amount != 0);
                    if followup_wave || damage.iter().any(|&amount| amount != 0) {
                        self.units[actor].protect = true;
                    }
                }
                damage
            }
            ShiftSkill::Motherlode | ShiftSkill::Terraform | ShiftSkill::Nothingness => {
                let area = self.board.rays[destination];
                if skill == ShiftSkill::Terraform {
                    let free = !(self.occupancy() | self.blocked);
                    for tile in std::iter::once(start)
                        .chain(path.steps[..usize::from(path.len)].iter().copied())
                    {
                        if free & (1 << tile) != 0 {
                            self.spawn(Job::BombMinion, tile, 2);
                        }
                    }
                } else if skill == ShiftSkill::Nothingness {
                    soul_channel_after_execution =
                        (self.board.neighbors[destination] & !self.occupancy()).count_ones() as u16;
                }
                for unit in self.units.iter().filter(|u| u.health != 0) {
                    let execute = match skill {
                        ShiftSkill::Motherlode => {
                            unit.job.is_minion()
                                && unit.job != Job::BombMinion
                                && area & (1 << unit.tile) != 0
                        }
                        ShiftSkill::Terraform => unit.job == Job::BombMinion,
                        _ => unit.job == Job::SoulMinion,
                    };
                    if execute {
                        execution_area |= 1 << unit.tile;
                    }
                }
                [0; TILE_COUNT]
            }
            ShiftSkill::InvitationBeyond | ShiftSkill::CircleOfLife => {
                let (area, amount) = if skill == ShiftSkill::InvitationBeyond {
                    (shifted_tiles(), 2)
                } else {
                    (self.board.rays[destination] & self.occupancy(), 3)
                };
                let mut damage = [0; TILE_COUNT];
                for tile in BitIndexes(area) {
                    damage[tile] = amount;
                }
                damage
            }
            ShiftSkill::CullTheWeak | ShiftSkill::DeathsEcho | ShiftSkill::Gauntlet => {
                let damage = [0; TILE_COUNT];
                if skill == ShiftSkill::Gauntlet {
                    let area = self.board.neighbors[destination];
                    let health: u32 = self
                        .units
                        .iter()
                        .filter(|u| u.health != 0 && area & (1 << u.tile) != 0)
                        .map(|u| u32::from(u.health))
                        .sum();
                    if health != 0 && health < u32::from(self.units[actor].health) {
                        execution_area = area;
                        secondary_damage[destination] = self.units[actor].health / 2;
                    }
                } else {
                    let area = if skill == ShiftSkill::CullTheWeak {
                        self.board.rays[destination]
                    } else {
                        shifted_tiles()
                    };
                    execution_area = self
                        .units
                        .iter()
                        .filter(|u| u.job.is_minion() && u.health != 0)
                        .fold(0, |tiles, u| tiles | (area & (1 << u.tile)));
                    if skill == ShiftSkill::DeathsEcho && execution_area != 0 {
                        for unit in self
                            .units
                            .iter()
                            .filter(|u| u.job.is_astral() && u.health != 0)
                        {
                            secondary_damage[usize::from(unit.tile)] =
                                execution_area.count_ones() as u16;
                        }
                    }
                }
                followup_wave = secondary_damage.iter().any(|&amount| amount != 0);
                damage
            }
            ShiftSkill::AberrantGrowth => {
                let targets = self.board.neighbors[destination] & self.occupancy();
                let mut damage = [0; TILE_COUNT];
                if targets != 0 {
                    let unit = self.units[actor];
                    let amount = 5.min(unit.max_health() - unit.health);
                    self.heal_living(actor, 5);
                    for tile in BitIndexes(targets) {
                        damage[tile] = amount;
                    }
                }
                damage
            }
            ShiftSkill::CombatStudy | ShiftSkill::Breakthrough => {
                let targets = self.board.neighbors[destination] & self.occupancy();
                let mut damage = [0; TILE_COUNT];
                if skill == ShiftSkill::CombatStudy {
                    let astral_targets = self.units.iter().filter(|unit| {
                        unit.health != 0 && unit.job.is_astral() && targets & (1 << unit.tile) != 0
                    });
                    if astral_targets.count() >= 2 {
                        study_power = 3;
                    }
                }
                let amount = if skill == ShiftSkill::CombatStudy {
                    2
                } else {
                    party
                        .as_deref()
                        .into_iter()
                        .flat_map(|party| party.scrolls().iter().flatten())
                        .map(|&id| super::camp::scroll_power(id))
                        .max()
                        .unwrap_or(0)
                };
                for tile in BitIndexes(targets) {
                    damage[tile] = amount;
                }
                damage
            }
            ShiftSkill::Stalk | ShiftSkill::FlashOfTalons => {
                let mut damage = [0; TILE_COUNT];
                let amount = if skill == ShiftSkill::Stalk { 2 } else { 1 };
                for tile in BitIndexes(self.board.neighbors[destination] & self.occupancy()) {
                    damage[tile] = amount;
                }
                damage
            }
            ShiftSkill::ConsecrateSelf | ShiftSkill::PredatorRush => {
                let mut damage = [0; TILE_COUNT];
                for &(index, _) in &swaps {
                    if let Some(unit) = self.units.get_mut(index) {
                        if skill == ShiftSkill::PredatorRush && index >= PARTY_SIZE {
                            unit.mark = (unit.mark + 2).min(999);
                        }
                        damage[usize::from(unit.tile)] = 1;
                    }
                }
                damage
            }
            ShiftSkill::Flagellation | ShiftSkill::RazorWing | ShiftSkill::Transfigure => {
                let mut damage = [0; TILE_COUNT];
                let amount = if skill == ShiftSkill::Flagellation {
                    2
                } else {
                    3
                };
                for tile in BitIndexes(self.board.rays[destination] & self.occupancy()) {
                    damage[tile] = amount;
                }
                damage
            }
            ShiftSkill::Bloodlust => {
                let mut damage = [0; TILE_COUNT];
                for &(index, _) in &swaps {
                    if index != usize::MAX {
                        damage[usize::from(self.units[index].tile)] = 2;
                    }
                }
                damage
            }
            ShiftSkill::Sharpen => {
                let rays = self.board.rays[destination];
                for unit in &mut self.units[PARTY_SIZE..] {
                    if unit.health != 0 && rays & (1 << unit.tile) != 0 {
                        unit.mark = (unit.mark + 2).min(999);
                    }
                }
                [0; TILE_COUNT]
            }
            ShiftSkill::BurningDevotion | ShiftSkill::SolarBlade => {
                let mut damage = [0; TILE_COUNT];
                let burning = skill == ShiftSkill::BurningDevotion;
                let tiles = if burning {
                    self.board.rays[destination] | (1 << destination)
                } else {
                    self.board.neighbors[destination]
                };
                for tile in BitIndexes(tiles) {
                    damage[tile] = if burning { 3 } else { self.equipped_upgrades };
                }
                damage
            }
            ShiftSkill::Lightspeed => {
                let mut damage = [0; TILE_COUNT];
                for tile in BitIndexes(self.board.neighbors[destination]) {
                    damage[tile] = u16::from(path.len);
                }
                damage
            }
            ShiftSkill::Intercession
            | ShiftSkill::SkySplitter
            | ShiftSkill::TempestCoil
            | ShiftSkill::Twister
            | ShiftSkill::BlinkStrike
            | ShiftSkill::VortexPoint
            | ShiftSkill::Overgrowth
            | ShiftSkill::Overwhelm
            | ShiftSkill::Stampede
            | ShiftSkill::VerdantBlitz => self.contextual_summon_damage(skill, destination, &swaps),
            ShiftSkill::Epiphany => {
                let mut damage = [0; TILE_COUNT];
                for &(index, _) in &swaps {
                    if index != usize::MAX {
                        damage[usize::from(self.units[index].tile)] =
                            party.as_deref().map_or(0, |party| {
                                party.scrolls().iter().filter(|slot| slot.is_none()).count() as u16
                            });
                    }
                }
                damage
            }
            ShiftSkill::Siphon => {
                let mut damage = [0; TILE_COUNT];
                for tile in BitIndexes(self.board.neighbors[destination]) {
                    damage[tile] = 2;
                }
                damage
            }
            ShiftSkill::OpenTheGate | ShiftSkill::BloodRite => {
                let mut damage = [0; TILE_COUNT];
                for tile in BitIndexes(self.board.rays[destination]) {
                    damage[tile] = 2;
                }
                damage
            }
            ShiftSkill::Judgement => {
                let mut damage = [0; TILE_COUNT];
                let targets = self.board.neighbors[destination] & self.occupancy();
                judgement_revenge = targets.count_ones() as u16;
                for tile in BitIndexes(targets) {
                    damage[tile] = 2;
                }
                damage
            }
            ShiftSkill::BlindingLight => {
                let mut damage = [0; TILE_COUNT];
                let adjacent = self.board.neighbors[destination];
                for unit in &self.units[..PARTY_SIZE] {
                    if unit.health != 0 {
                        blinding_allies |= adjacent & (1 << unit.tile);
                    }
                }
                for tile in BitIndexes(adjacent & !blinding_allies) {
                    damage[tile] = 3 + blinding_allies.count_ones() as u16;
                }
                damage
            }
            ShiftSkill::HeavensSpear => {
                let mut damage = [0; TILE_COUNT];
                let rays = self.board.rays[destination];
                let targets = || {
                    self.units
                        .iter()
                        .filter(|unit| unit.health != 0 && rays & (1 << unit.tile) != 0)
                };
                let max_hp = targets().map(|unit| unit.health).max().unwrap_or(0);
                for unit in targets() {
                    damage[usize::from(unit.tile)] = 1 + 5 * u16::from(unit.health == max_hp);
                }
                damage
            }
            ShiftSkill::PlaneShift => {
                let mut damage = [0; TILE_COUNT];
                // Targeting previews this modifier on the board after teleportation.
                let neighbors = self.board.neighbors[destination] & self.occupancy();
                let amount = 4u16.saturating_sub(neighbors.count_ones() as u16);
                for tile in BitIndexes(self.board.rays[destination]) {
                    damage[tile] = amount;
                }
                damage
            }
            ShiftSkill::BornAgain | ShiftSkill::MomentOfPeace | ShiftSkill::ValiantDive => {
                [0; TILE_COUNT]
            }
            ShiftSkill::HopesReturn => {
                let mut damage = [0; TILE_COUNT];
                let amount = if self.units[actor].health <= 4 { 6 } else { 3 };
                for unit in &self.units[PARTY_SIZE..] {
                    let tile = usize::from(unit.tile);
                    if self.board.rays[destination] & (1 << tile) != 0 {
                        damage[tile] = amount;
                    }
                }
                damage
            }
            ShiftSkill::MercyAndFury | ShiftSkill::WonderGuard => {
                let mut damage = [0; TILE_COUNT];
                for &(index, _) in &swaps {
                    if index != usize::MAX && index >= PARTY_SIZE {
                        damage[usize::from(self.units[index].tile)] = 3;
                    }
                }
                damage
            }
            ShiftSkill::ReversePolarity => {
                let mut damage = [0; TILE_COUNT];
                let distance = self.board.distance[usize::from(start)][destination];
                for tile in BitIndexes(self.board.neighbors[destination]) {
                    damage[tile] = u16::from(distance);
                }
                damage
            }
            ShiftSkill::DestinyChain | ShiftSkill::Doom => [0; TILE_COUNT],
            ShiftSkill::Pursuit => {
                if let Some(&(index, _)) = swaps
                    .iter()
                    .find(|&&(i, _)| i != usize::MAX && i >= PARTY_SIZE)
                {
                    self.units[index].mark = (self.units[index].mark + 2).min(999);
                }
                [0; TILE_COUNT]
            }
            ShiftSkill::ClusterBomb => {
                let free = self.board.neighbors[destination] & !(self.occupancy() | self.blocked);
                for tile in BitIndexes(free) {
                    self.spawn(Job::BombMinion, tile as u8, 2);
                }
                [0; TILE_COUNT]
            }
            ShiftSkill::Rescue => {
                let adjacent = self.board.neighbors[destination];
                for unit in &mut self.units[..PARTY_SIZE] {
                    if unit.health != 0 && adjacent & (1 << unit.tile) != 0 {
                        unit.protect = true;
                    }
                }
                [0; TILE_COUNT]
            }
            ShiftSkill::SacredFlame => {
                let occupied_steps = swaps
                    .iter()
                    .filter(|(index, _)| *index != usize::MAX)
                    .count();
                let unit = &mut self.units[actor];
                unit.revenge =
                    (unit.revenge + u16::from(path.len) - occupied_steps as u16).min(999);
                [0; TILE_COUNT]
            }
            ShiftSkill::Earthshaker => {
                let mut damage = [0; TILE_COUNT];
                for &(index, _) in swaps.iter().filter(|&&(index, _)| index != usize::MAX) {
                    damage[usize::from(self.units[index].tile)] = u16::from(path.len);
                }
                damage
            }
        };
        let mut revenge_targets = [0u8; 32];
        let mut revenge_len = 0usize;
        let mut revenge_mask = 0u128;
        let mut friendly_fire = false;
        let mut champion_deaths = 0;
        let mut dead_ooze = 0u32;
        let mut astral_hits = 0u128;
        let mut damaged_tiles = 0u32;
        let mut dealt_damage = false;
        let mut killed_ice_minions = 0;
        let mut killed_earth_minion = false;
        let mut reborn = 0u128;
        let mut astral_deaths = 0;
        let mut dead_air_tiles = 0;
        let mut dead_bomb_tiles = 0;
        let mut killed_minions = 0;
        let mut soul_death_damage = 0;
        let mut channel_health = 0;
        let mut execution_area = match skill {
            ShiftSkill::DestinyChain => swaps.iter().fold(0, |mask, &(index, _)| {
                if index == usize::MAX {
                    mask
                } else {
                    mask | (1 << self.units[index].tile)
                }
            }),
            ShiftSkill::Doom => self.board.rays[destination],
            ShiftSkill::SilentCall => self.board.neighbors[destination],
            ShiftSkill::Doppelganger => {
                let target = self.units[swaps[0].0];
                if target.health == self.units[actor].health {
                    1 << target.tile
                } else {
                    0
                }
            }
            _ => execution_area,
        };
        let execution_threshold = match skill {
            ShiftSkill::DestinyChain => {
                3 + self
                    .units
                    .iter()
                    .filter(|unit| unit.health == 0 && !unit.job.is_minion())
                    .count()
            }
            ShiftSkill::Doom => 1 + (execution_area & self.occupancy()).count_ones() as usize,
            ShiftSkill::SilentCall => 5,
            ShiftSkill::Doppelganger => usize::from(self.units[actor].health),
            ShiftSkill::CullTheWeak
            | ShiftSkill::DeathsEcho
            | ShiftSkill::Gauntlet
            | ShiftSkill::Motherlode
            | ShiftSkill::Terraform
            | ShiftSkill::Nothingness => usize::MAX,
            _ => 0,
        };
        let executed_target_count = execution_area.count_ones() as u16;
        let initial_unit_count = self.units.len();
        let mut remaining_waves = match skill {
            ShiftSkill::Flagellation => self.turn.saturating_sub(1),
            ShiftSkill::FlashOfTalons => 1,
            _ => 0,
        };
        let mut skill_damage = 0u16;
        let mut direct_deaths = 0u16;
        let mut repeat_targets = matches!(
            skill,
            ShiftSkill::BloodRite
                | ShiftSkill::Flagellation
                | ShiftSkill::FlashOfTalons
                | ShiftSkill::CircleOfLife
        )
        .then(|| {
            self.units
                .iter()
                .enumerate()
                .filter_map(|(index, unit)| {
                    (unit.health != 0 && damage[usize::from(unit.tile)] != 0).then_some(index)
                })
                .collect::<Vec<_>>()
        });
        let mut circle_damage = 3;
        let mut wave_damage = &damage;
        loop {
            let mut death_this_wave = false;
            for i in 0..initial_unit_count {
                let unit = self.units[i];
                if unit.health == 0 {
                    continue;
                }
                let execute = usize::from(unit.health) <= execution_threshold
                    && execution_area & (1 << unit.tile) != 0;
                let steal = steal_targets & (1 << unit.tile) != 0;
                let amount = match (skill, &repeat_targets) {
                    (ShiftSkill::CircleOfLife, _) => circle_damage,
                    (ShiftSkill::BloodRite | ShiftSkill::Flagellation, Some(_)) => 2,
                    (ShiftSkill::FlashOfTalons, Some(_)) => 1,
                    _ => wave_damage[usize::from(unit.tile)],
                };
                if amount == 0 && !execute && !steal {
                    continue;
                }
                if let Some(targets) = &repeat_targets
                    && !targets.contains(&i)
                {
                    continue;
                }
                if matches!(skill, ShiftSkill::OpenTheGate) {
                    channel_health += 1;
                }
                let dealt = if execute {
                    self.execute_unit(i);
                    0
                } else if steal {
                    let amount = unit
                        .health
                        .min(if skill == ShiftSkill::Equalize { 4 } else { 3 });
                    stolen_health += amount;
                    self.units[i].health -= amount;
                    if self.units[i].health == 0 {
                        self.units[i].clear_death_modifiers();
                        if unit.job.is_minion() && !unit.rebirth {
                            self.minions_killed = self.minions_killed.saturating_add(1);
                        }
                    }
                    0
                } else {
                    // Mark is an interception of opposing SkillExecution damage.
                    self.apply_damage(
                        i,
                        amount + if i >= PARTY_SIZE { unit.mark } else { 0 },
                        damage_piercing
                            || matches!(skill, ShiftSkill::Transfigure | ShiftSkill::Totality),
                    )
                };
                if i < PARTY_SIZE {
                    friendly_fire |= !execute && !steal;
                    champion_deaths += usize::from(self.units[i].health == 0);
                }
                if skill == ShiftSkill::ConsecrateSelf {
                    skill_damage = skill_damage.saturating_add(dealt);
                }
                if dealt > 0 {
                    dealt_damage = true;
                    if i != actor {
                        damaged_tiles |= 1 << unit.tile;
                    }
                }
                if !execute
                    && !steal
                    && unit.revenge != 0
                    && (PARTY_SIZE..128).contains(&i)
                    && (revenge_mask & (1u128 << i)) == 0
                    && revenge_len < revenge_targets.len()
                {
                    revenge_mask |= 1u128 << i;
                    revenge_targets[revenge_len] = i as u8;
                    revenge_len += 1;
                }
                // Rebirth responds to the death event without removing it from the aggregate.
                if self.units[i].health == 0 {
                    if matches!(skill, ShiftSkill::Epiphany) {
                        self.pending_skill_scrolls.0 += 1;
                    }
                    death_this_wave = true;
                    direct_deaths += 1;
                    killed_minions += u16::from(unit.job.is_minion());
                    astral_deaths += u16::from(unit.job.is_astral());
                }
                if self.units[i].health == 0 && unit.rebirth && (PARTY_SIZE..128).contains(&i) {
                    reborn |= 1u128 << i;
                }
                killed_ice_minions +=
                    u16::from(unit.job == Job::IceMinion && self.units[i].health == 0);
                if dealt > 0 && matches!(unit.job, Job::Fairy | Job::Wurm) && i < 128 {
                    astral_hits |= 1u128 << i;
                }
                if self.units[i].health == 0 {
                    if unit.job == Job::SoulMinion {
                        soul_death_damage = unit.max_health;
                    }
                    if unit.job == Job::AirMinion {
                        dead_air_tiles |= 1 << unit.tile;
                    }
                    if unit.job == Job::BombMinion {
                        dead_bomb_tiles |= 1 << unit.tile;
                    }
                    killed_earth_minion |= unit.job == Job::EarthMinion;
                }
                if unit.job == Job::Ooze && self.units[i].health == 0 {
                    dead_ooze |= 1 << unit.tile;
                }
            }
            if stolen_health != 0 {
                self.heal_living(stealer, std::mem::take(&mut stolen_health));
            }
            self.resolve_champion_rebirth(true);
            while reborn != 0 {
                let i = reborn.trailing_zeros() as usize;
                reborn &= reborn - 1;
                self.revive(i);
            }
            // Ooze intercepts its death before the battle checks for victory.
            for from in BitIndexes(std::mem::take(&mut dead_ooze)) {
                self.spawn_slimes(from);
            }
            self.check_outcome();
            if followup_wave {
                followup_wave = false;
                execution_area = 0;
                steal_targets = 0;
                wave_damage = &secondary_damage;
                continue;
            }
            if let Some(targets) = &mut repeat_targets {
                match skill {
                    ShiftSkill::CircleOfLife => {
                        let before = targets.len();
                        targets.retain(|&i| self.units[i].health != 0);
                        circle_damage -= 1;
                        if circle_damage != 0 && !targets.is_empty() && targets.len() < before {
                            continue;
                        }
                        break;
                    }
                    ShiftSkill::Flagellation if self.units[actor].health != 0 => {
                        let unit = &mut self.units[actor];
                        unit.revenge = (unit.revenge + 2).min(999);
                    }
                    ShiftSkill::FlashOfTalons => {
                        for &i in targets.iter().filter(|&&i| i >= PARTY_SIZE) {
                            let unit = &mut self.units[i];
                            if unit.health != 0 {
                                unit.mark = (unit.mark + 1).min(999);
                            }
                        }
                    }
                    _ => {}
                }
                if skill != ShiftSkill::BloodRite {
                    if remaining_waves > 0 && targets.iter().any(|&i| self.units[i].health != 0) {
                        remaining_waves -= 1;
                        continue;
                    }
                    break;
                }
            }
            if !death_this_wave || repeat_targets.is_none() {
                break;
            }
            let unit = &mut self.units[actor];
            if unit.health != 0 {
                unit.health = (unit.health + 2).min(unit.max_health());
            }
            if self.outcome != Outcome::Ongoing {
                break;
            }
        }
        if matches!(skill, ShiftSkill::Siphon) {
            let adjacency = self.board.neighbors[destination];
            let mut stolen = 0;
            let mut slimes = 0;
            for index in PARTY_SIZE..initial_unit_count {
                let unit = self.units[index];
                if unit.health == 0 || !unit.job.is_astral() || adjacency & (1 << unit.tile) == 0 {
                    continue;
                }
                let amount = unit.health.min(2);
                stolen += amount;
                // Health steal bypasses damage interception and produces no damage event.
                let victim = &mut self.units[index];
                victim.health -= amount;
                if victim.health == 0 {
                    astral_deaths += 1;
                    victim.clear_death_modifiers();
                    if unit.rebirth {
                        self.revive(index);
                    } else if unit.job == Job::Ooze {
                        slimes |= 1 << unit.tile;
                    }
                }
            }
            let caster = &mut self.units[actor];
            if caster.health != 0 {
                caster.health = (caster.health + stolen).min(caster.max_health());
            }
            for from in BitIndexes(slimes) {
                self.spawn_slimes(from);
            }
            self.check_outcome();
        }
        if self.units[actor].health != 0 && judgement_revenge != 0 {
            let unit = &mut self.units[actor];
            unit.revenge = (unit.revenge + judgement_revenge).min(999);
        }
        if blinding_allies != 0 {
            for unit in &mut self.units[..PARTY_SIZE] {
                if unit.health != 0 && blinding_allies & (1 << unit.tile) != 0 {
                    unit.protect = true;
                }
            }
        }
        match skill {
            ShiftSkill::BornAgain => {
                let rays = self.board.rays[destination];
                for champion in &mut self.units[..PARTY_SIZE] {
                    if champion.health != 0 && rays & (1 << champion.tile) != 0 {
                        champion.rebirth = true;
                        champion.health = 0;
                        champion_deaths += 1;
                    }
                }
                self.resolve_champion_rebirth(true);
                for champion in &mut self.units[..PARTY_SIZE] {
                    if champion.health != 0 && rays & (1 << champion.tile) != 0 {
                        champion.clear_death_modifiers();
                        champion.health = 1;
                        champion.protect = true;
                    }
                }
            }
            ShiftSkill::HopesReturn if astral_deaths != 0 => {
                for champion in &mut self.units[..PARTY_SIZE] {
                    if champion.health != 0 {
                        champion.protect = true;
                    }
                }
            }
            ShiftSkill::MomentOfPeace => self.units[actor].protect = true,
            ShiftSkill::Bloodlust => {
                self.heal_living(actor, u16::from(path.len));
                self.gain_skill_speed(actor);
            }
            ShiftSkill::Sharpen => self.gain_skill_speed(actor),
            ShiftSkill::Stalk | ShiftSkill::RazorWing => {
                for (i, unit) in self.units.iter_mut().enumerate().skip(PARTY_SIZE) {
                    if unit.health != 0 && damage[usize::from(unit.tile)] != 0 {
                        let added = if skill == ShiftSkill::Stalk {
                            1 + 2 * u16::from(swaps.iter().any(|&(index, _)| index == i))
                        } else {
                            direct_deaths
                        };
                        unit.mark = (unit.mark + added).min(999);
                    }
                }
            }
            ShiftSkill::Martyrdom => {
                let unit = &mut self.units[actor];
                unit.rebirth = true;
                unit.revenge = (unit.revenge + unit.max_health() - unit.health).min(999);
            }
            ShiftSkill::ConsecrateSelf if self.units[actor].health != 0 => {
                let unit = &mut self.units[actor];
                unit.revenge = (unit.revenge + skill_damage).min(999);
            }
            ShiftSkill::Geomancy => {
                self.destroy_obstacles(self.board.rays[destination] & self.blocked);
            }
            ShiftSkill::BurningDevotion if self.units[actor].health != 0 => {
                let actor = &mut self.units[actor];
                actor.protect = true;
                actor.revenge = (actor.revenge + 3).min(999);
            }
            ShiftSkill::Capitalize => {
                self.heal_living(actor, destroyed_obstacles);
            }
            ShiftSkill::Osmosis => {
                self.apply_damage(actor, 3, true);
                self.resolve_champion_rebirth(true);
                self.check_outcome();
                channel_health = 3;
            }
            ShiftSkill::Gambit => {
                self.pending_skill_scrolls = (1, if self.turn >= 3 { 5 } else { 1 });
            }
            ShiftSkill::CombatStudy => self.pending_skill_scrolls = (1, study_power),
            ShiftSkill::Breakthrough if astral_deaths != 0 => self.pending_skill_scrolls = (1, 3),
            ShiftSkill::Transfigure => channel_health = direct_deaths,
            ShiftSkill::InvitationBeyond => {
                let swaps = swaps
                    .iter()
                    .filter(|&&(index, _)| index != usize::MAX)
                    .count();
                channel_health = u16::from(path.len) - swaps as u16;
            }
            ShiftSkill::VoidLink => {
                let caster = self.units[actor];
                channel_health = caster.max_health() - caster.health;
            }
            ShiftSkill::Motherlode => {
                let free = self.board.rays[destination] & !(self.occupancy() | self.blocked);
                for tile in BitIndexes(free) {
                    self.spawn(Job::BombMinion, tile as u8, 2);
                }
            }
            ShiftSkill::Nothingness => channel_health = soul_channel_after_execution,
            ShiftSkill::Sanctuary if sanctuary_allies != 0 => {
                self.units[actor].protect = true;
                let caster = self.units[actor];
                for index in BitIndexes(sanctuary_allies) {
                    let ally = &mut self.units[index];
                    if ally.health == 0 {
                        continue;
                    }
                    ally.protect = true;
                    ally.rebirth |= caster.rebirth;
                    ally.revenge = (ally.revenge + caster.revenge).min(999);
                    ally.haste = (ally.haste + caster.haste).min(999);
                    ally.speed_up = (ally.speed_up + caster.speed_up).min(999);
                    ally.damage_up = (ally.damage_up + caster.damage_up).min(999);
                    let gain = caster.health_up.min(999 - ally.health_up);
                    ally.health_up += gain;
                    ally.max_health += gain;
                    ally.health += gain;
                }
            }
            ShiftSkill::CullTheWeak => {
                for index in 0..PARTY_SIZE {
                    self.heal_living(index, executed_target_count);
                }
                self.extra_xp += 5 * u32::from(executed_target_count);
            }
            ShiftSkill::Glide if self.units[actor].health != 0 => {
                let gain = self.upgrade_template_gain(1);
                let actor = &mut self.units[actor];
                actor.haste = (actor.haste + gain).min(999);
            }
            ShiftSkill::PerfectForm | ShiftSkill::Lightspeed if self.units[actor].health != 0 => {
                let gain = self.upgrade_template_gain(1);
                let actor = &mut self.units[actor];
                actor.speed_up = (actor.speed_up + gain).min(999);
            }
            ShiftSkill::MercyAndFury => {
                self.units[actor].protect = true;
                for &(index, _) in &swaps {
                    if index < PARTY_SIZE && self.units[index].health != 0 {
                        self.units[index].protect = true;
                    }
                }
            }
            ShiftSkill::ValiantDive => {
                let targets = || {
                    swaps
                        .iter()
                        .map(|&(index, _)| index)
                        .filter(|&index| index < PARTY_SIZE)
                };
                let minimum = targets().map(|index| self.units[index].health).min();
                for index in targets() {
                    if Some(self.units[index].health) == minimum && self.units[index].health != 0 {
                        self.units[index].protect = true;
                    }
                }
            }
            ShiftSkill::WonderGuard => {
                if self.units[actor].health != 0 {
                    self.units[actor].protect = true;
                }
                let gain = self.upgrade_template_gain(1);
                for champion in &mut self.units[..PARTY_SIZE] {
                    if champion.health != 0 {
                        champion.haste = (champion.haste + gain).min(999);
                    }
                }
            }
            _ => {}
        }
        if self.outcome == Outcome::Ongoing && channel_health != 0 {
            self.channel_soul(channel_health);
            if skill == ShiftSkill::Transfigure
                && let Some(soul) = self.living_soul()
            {
                let unit = &mut self.units[soul];
                unit.mark = (unit.mark + channel_health).min(999);
            }
        }
        let mut gained_scroll = None;
        if let Some(party) = &mut party {
            match skill {
                ShiftSkill::Duplicate | ShiftSkill::ManaRift | ShiftSkill::Reincarnate => {
                    if let Some(id) = last_scroll
                        && (skill != ShiftSkill::ManaRift || astral_deaths != 0)
                        && let Some(slot) = party.copy_scroll(id)
                    {
                        gained_scroll = Some(id);
                        if skill == ShiftSkill::Reincarnate && self.can_cast_scroll(id) {
                            party.cast_battle_scroll(self, slot);
                        }
                    }
                }
                ShiftSkill::Esoterica => {
                    gained_scroll = party.discover_outside_scroll(&mut self.rng, false);
                }
                ShiftSkill::SleightOfHand => party.sleight_of_hand(self),
                _ => {}
            }
        }
        if let Some(id) = gained_scroll {
            self.on_scroll_gained(id);
        }
        match selected {
            ShiftSkill::StutterStep if self.units[actor].health != 0 => {
                self.units[actor].fatigue = true;
            }
            ShiftSkill::TemporalShunt if self.units[actor].health != 0 => {
                dealt_damage |= self.damage(actor, 2) > 0;
                champion_deaths += usize::from(self.units[actor].health == 0);
                self.resolve_champion_rebirth(true);
                self.check_outcome();
            }
            _ => {}
        }
        if let Some(slot) = summon_slot {
            self.summons.mark_used(slot, selected);
        }
        if !skill.is_free() {
            self.units[actor].used = true;
            self.actions += 1;
        }
        if self.outcome != Outcome::Ongoing {
            return;
        }
        if self.units[actor].health != 0 && revenge_len != 0 {
            let mut counter = 0u16;
            for &idx in &revenge_targets[..revenge_len] {
                let unit = &mut self.units[usize::from(idx)];
                counter = counter.saturating_add(unit.revenge);
                unit.revenge = if unit.health == 0 {
                    0
                } else {
                    unit.revenge - 1
                };
            }
            self.damage(actor, counter);
            self.resolve_champion_rebirth(true);
            self.check_outcome();
        }

        if self.outcome != Outcome::Ongoing {
            return;
        }
        // Same responder order as the scroll path: bomb, then soul.
        let mut minion_damage = self.explode_bombs(dead_bomb_tiles);
        if self.outcome == Outcome::Ongoing {
            minion_damage.merge(self.soul_death_damage(soul_death_damage));
        }
        astral_deaths += minion_damage.astral_deaths;
        astral_hits |= minion_damage.hits;
        if self.outcome != Outcome::Ongoing {
            return;
        }
        // Movement-triggered responses run on the minion action aggregate.
        let mut dark_counter = 0;
        for &(i, _) in swaps.iter().filter(|&&(i, _)| i != usize::MAX) {
            if self.units[i].job == Job::DarkMinion {
                dark_counter += 1;
            }
            if self.units[i].job == Job::Giant && self.units[i].health != 0 {
                self.damage(i, 2);
                if self.units[i].health != 0 {
                    self.units[i].damage_down += 1;
                } else {
                    astral_deaths += 1;
                }
            }
        }
        if killed_earth_minion && self.outcome == Outcome::Ongoing {
            astral_deaths += u16::from(self.update_earth_health());
        }
        self.check_outcome();
        if self.outcome != Outcome::Ongoing {
            return;
        }
        let shatter_damage = dark_counter + 2 * killed_ice_minions;
        let shatter_dealt = self.damage(actor, shatter_damage);
        // Shatter and the air-minion blast are chain responses: their champion
        // deaths still feed Last Rites even when Rebirth interrupts them. Only a
        // newly dealt fatal hit is a death event; an actor that was already dead
        // (for example from Temporal Shunt) must not be counted twice.
        champion_deaths += usize::from(shatter_dealt != 0 && self.units[actor].health == 0);
        self.resolve_champion_rebirth(true);
        let alive_before_air = self.living_champions();
        self.explode_air_minions(dead_air_tiles);
        champion_deaths += (alive_before_air & !self.living_champions()).count_ones() as usize;
        self.resolve_champion_rebirth(true);
        self.check_outcome();
        if self.outcome != Outcome::Ongoing {
            return;
        }
        // The root skill resolves Curse, Confuse and Poison in that order.
        // Rebirth can interrupt any of their deaths. Shibboleth responds later.
        if self.units[actor].curse && self.units[actor].health != 0 {
            if astral_deaths != 0 {
                self.units[actor].curse = false;
            } else {
                self.units[actor].health = 0;
                self.units[actor].clear_death_modifiers();
                champion_deaths += 1;
                self.resolve_champion_rebirth(true);
                self.check_outcome();
            }
        }
        if self.units[actor].health != 0 && std::mem::take(&mut self.units[actor].confuse) {
            dealt_damage |= self.damage(actor, damaged_tiles.count_ones() as u16) > 0;
            champion_deaths += usize::from(self.units[actor].health == 0);
            self.resolve_champion_rebirth(true);
            self.check_outcome();
        }
        if self.units[actor].health != 0 && std::mem::take(&mut self.units[actor].poison) {
            let previous_cause = self.damage_cause;
            self.damage_cause = upgrades::DamageSource::Modifier;
            dealt_damage |= self.damage(actor, path.len.into()) > 0;
            self.damage_cause = previous_cause;
            champion_deaths += usize::from(self.units[actor].health == 0);
            self.resolve_champion_rebirth(true);
            self.check_outcome();
        }
        self.units[actor].fatigue = false;
        self.resolve_lunge(actor);
        if self.outcome != Outcome::Ongoing {
            return;
        }
        // Fairy, Wurm and Cerberus inspect the entire player skill event chain.
        // Unicorn reads the root skill's own minion kills.
        self.apply_inquisition(actor, &swaps);
        let mut passive_damage = self.last_rites(champion_deaths);
        passive_damage.merge(self.skill_passive_damage(actor, &swaps, friendly_fire));
        passive_damage.merge(self.react_to_captain_action(dealt_damage, killed_minions));
        astral_deaths += passive_damage.astral_deaths;
        astral_hits |= passive_damage.hits;
        if self.outcome != Outcome::Ongoing {
            return;
        }
        self.astral_hit_responses(astral_hits);
        self.apply_war_cry(astral_deaths);
        self.apply_basilisk_poison();
        let actor_tile = self.units[actor].tile;
        for i in PARTY_SIZE..self.units.len() {
            let alive = self.units[actor].health != 0;
            let unit = &mut self.units[i];
            if unit.health == 0 {
                continue;
            }
            match unit.job {
                Job::Elf
                    if alive
                        && self.board.neighbors[unit.tile as usize] & (1 << actor_tile) != 0 =>
                {
                    self.units[actor].fatigue = true;
                }
                Job::Cerberus => unit.damage_up = (unit.damage_up + 2 * astral_deaths).min(999),
                Job::Devil if alive => {
                    if self.rng.next().is_multiple_of(2) {
                        self.units[actor].confuse = true;
                    } else {
                        self.units[actor].poison = true;
                    }
                }
                Job::Behemoth if alive && swaps.iter().any(|&(index, _)| index == i) => {
                    self.units[actor].poison = true;
                }
                Job::Unicorn => unit.revenge = (unit.revenge + killed_minions).min(999),
                Job::Cockatrice if !unit.activated => {
                    unit.activated = true;
                    if alive {
                        self.units[actor].curse = true;
                    }
                }
                _ => {}
            }
        }
        self.emit_protect_changes(protect_before);
        self.emit_engine_modifier_changes(debuffs_before);
        if self.upgrades.wants(EVT_HEAL_BATCH) && !self.upgrade_heal_log.is_empty() {
            let heals = std::mem::take(&mut self.upgrade_heal_log);
            upgrades::dispatch(self, &UpgradeEvent::HealBatch { heals });
        } else {
            self.upgrade_heal_log.clear();
        }
        if want_skill_events {
            let dead_units: Vec<usize> = self
                .units
                .iter()
                .enumerate()
                .filter(|&(index, unit)| {
                    unit.health == 0
                        && (index >= health_before_len || health_before_buf[index] != 0)
                })
                .map(|(index, _)| index)
                .collect();
            if self.upgrades.wants(EVT_SKILL_EXECUTION) {
                let damaged: Vec<usize> = (0..health_before_len)
                    .filter(|&index| self.units[index].health < health_before_buf[index])
                    .collect();
                let friendly_fire: Vec<usize> = damaged
                    .iter()
                    .copied()
                    .filter(|&index| index < PARTY_SIZE)
                    .collect();
                let astral_deaths = dead_units
                    .iter()
                    .filter(|&&index| self.units[index].job.is_astral())
                    .count() as u16;
                let minion_deaths = dead_units
                    .iter()
                    .filter(|&&index| self.units[index].job.is_minion())
                    .count() as u16;
                let moved: Vec<usize> = swaps
                    .iter()
                    .filter(|&&(index, _)| index != usize::MAX)
                    .map(|&(index, _)| index)
                    .collect();
                let skill_kind = match skill {
                    ShiftSkill::Basic(basic) => upgrades::SkillKind::Basic(basic),
                    other => upgrades::SkillKind::Summon(other.summon_id().unwrap_or("")),
                };
                upgrades::dispatch(
                    self,
                    &UpgradeEvent::SkillExecution {
                        actor,
                        skill: skill_kind,
                        from_tile: start,
                        destination: destination as u8,
                        path_len: path.len,
                        dealt_damage,
                        deaths: dead_units.len() as u16,
                        dead_units: dead_units.clone(),
                        moved,
                        damaged,
                        astral_deaths,
                        minion_deaths,
                        friendly_fire,
                        destroyed_obstacles: destroyed_obstacles as u32,
                    },
                );
            }
            if !dead_units.is_empty() && self.upgrades.wants(EVT_MINION_AGGREGATE) {
                upgrades::dispatch(
                    self,
                    &UpgradeEvent::MinionActionAggregate {
                        actor,
                        deaths: dead_units,
                    },
                );
            }
            self.check_outcome();
        }
    }

    fn wurm_obstacles(&mut self, actor_tile: u8) {
        let obstacle_templates = self.board.blocked.count_ones();
        if obstacle_templates == 0 {
            return;
        }
        let occupied = self.occupancy();
        let free = ((1 << TILE_COUNT) - 1) & !(occupied | self.blocked);
        let mut single = 0u32;
        let mut double = Vec::new();
        let mut triple = Vec::new();
        for tile in BitIndexes(free) {
            let neighbors = self.board.neighbors[tile];
            let free_neighbors = (neighbors & free).count_ones();
            match (neighbors & !self.blocked).count_ones() {
                1 => single |= 1 << tile,
                2 => double.push((tile, free_neighbors)),
                3 => triple.push((tile, free_neighbors)),
                _ => {}
            }
        }
        double.sort_by_key(|&(_, free_neighbors)| std::cmp::Reverse(free_neighbors));
        triple.sort_by_key(|&(_, free_neighbors)| std::cmp::Reverse(free_neighbors));
        let mut two_or_three = double.into_iter().chain(triple);
        let mut accepted = 0u32;
        while accepted.count_ones() < 2 {
            let tile = if single != 0 {
                let i = self.rng.next() % single.count_ones();
                let tile = BitIndexes(single).nth(i as usize).unwrap();
                single &= !(1 << tile);
                tile
            } else if let Some((tile, _)) = two_or_three.next() {
                tile
            } else {
                break;
            };
            let proposed = accepted | (1 << tile);
            if pathing::connected(self.board, self.blocked | proposed, occupied) {
                accepted = proposed;
            }
        }
        if accepted != 0 {
            self.blocked &= !(1 << actor_tile);
            self.blocked |= accepted;
            if obstacle_templates > 1 {
                for _ in BitIndexes(accepted) {
                    self.rng.bounded(obstacle_templates);
                }
            }
        }
    }

    fn apply_basilisk_poison(&mut self) {
        let mut ready = self.units[..PARTY_SIZE]
            .iter()
            .enumerate()
            .filter(|(_, u)| u.health != 0 && !u.used);
        let Some((target, _)) = ready.next() else {
            return;
        };
        if ready.next().is_some() {
            return;
        }
        for unit in &mut self.units[PARTY_SIZE..] {
            if unit.job == Job::Basilisk && unit.health != 0 && !unit.activated {
                unit.activated = true;
                self.units[target].poison = true;
                break;
            }
        }
    }

    fn explode_air_minions(&mut self, tiles: u32) {
        for target in 0..PARTY_SIZE {
            let blasts =
                (tiles & self.board.neighbors[self.units[target].tile as usize]).count_ones();
            self.damage(target, 2 * blasts as u16);
        }
    }

    fn spawn(&mut self, job: Job, tile: u8, hp: u16) -> usize {
        let unit = LegendUnit::new(job, tile, hp);
        // Keep initial roster slots and active Astrals in creation order.
        if job.is_minion()
            && let Some(index) = self
                .units
                .iter()
                .position(|u| u.job == job && u.health == 0)
        {
            self.units[index] = unit;
            if index < 128 {
                self.protect_loss_dispatched &= !(1u128 << index);
            }
            if !self.upgrades.is_empty() {
                upgrades::dispatch(self, &UpgradeEvent::EnemySpawn { unit: index });
            }
            return index;
        }
        self.units.push(unit);
        let index = self.units.len() - 1;
        if index < 128 {
            self.protect_loss_dispatched &= !(1u128 << index);
        }
        if !self.upgrades.is_empty() {
            upgrades::dispatch(self, &UpgradeEvent::EnemySpawn { unit: index });
        }
        index
    }

    /// `BattleActions.spawn_minion_wave`: spawns the same wave `start_turn`
    /// uses and returns the new unit indices (also dispatches MinionWave).
    pub(in crate::legend) fn spawn_minion_wave(&mut self) -> Vec<usize> {
        let (wave, len) = self.spawn_minion_wave_inline();
        wave[..len].to_vec()
    }

    fn spawn_minion_wave_inline(&mut self) -> ([usize; TILE_COUNT], usize) {
        let mut wave = [0usize; TILE_COUNT];
        let Some(minion_job) = self.minion_job else {
            self.lich_wave();
            return (wave, 0);
        };
        let mut occupied = self.occupancy();
        let all_tiles = (1u32 << TILE_COUNT) - 1;
        let free_init = all_tiles & !(occupied | self.blocked);
        let mut dist_sum = [0u16; TILE_COUNT];
        let mut occ_tiles = [0usize; TILE_COUNT];
        let mut occ_len = 0;
        for other in BitIndexes(occupied) {
            occ_tiles[occ_len] = other;
            occ_len += 1;
        }
        for tile in BitIndexes(free_init) {
            let row = &self.board.distance[tile];
            let mut sum = 0u16;
            for &other in &occ_tiles[..occ_len] {
                sum += u16::from(row[other]);
            }
            dist_sum[tile] = sum;
        }
        let mut wave_len = 0;
        for _ in 0..self.minions_per_turn {
            let free = all_tiles & !(occupied | self.blocked);
            let mut best_deg = 0u32;
            let mut best_dist = u16::MAX;
            let mut ties = 0u32;
            for tile in BitIndexes(free) {
                let degree = (self.board.neighbors[tile] & free).count_ones();
                let d = dist_sum[tile];
                if ties == 0 || degree > best_deg || (degree == best_deg && d < best_dist) {
                    best_deg = degree;
                    best_dist = d;
                    ties = 1 << tile;
                } else if degree == best_deg && d == best_dist {
                    ties |= 1 << tile;
                }
            }
            let Some(tile) = self.pick_tile(ties) else {
                break;
            };
            let hp = if minion_job == Job::EarthMinion { 3 } else { 2 };
            wave[wave_len] = self.spawn(minion_job, tile, hp);
            wave_len += 1;
            occupied |= 1 << tile;
            let new_tile = usize::from(tile);
            for t in BitIndexes(all_tiles & !(occupied | self.blocked)) {
                dist_sum[t] += u16::from(self.board.distance[t][new_tile]);
            }
        }
        if minion_job == Job::EarthMinion {
            self.update_earth_health();
        }
        if wave_len != 0 {
            for i in PARTY_SIZE..self.units.len() {
                let unit = self.units[i];
                if unit.health == 0 || !matches!(unit.job, Job::Golem | Job::Treant) {
                    continue;
                }
                let selected = if wave_len == 1 {
                    0
                } else {
                    self.rng.bounded(wave_len as u32) as usize
                };
                let minion = &mut self.units[wave[selected]];
                match unit.job {
                    Job::Golem => minion.protect = true,
                    Job::Treant => minion.rebirth = true,
                    _ => unreachable!(),
                }
            }
            if self.upgrades.wants(EVT_MINION_WAVE) {
                upgrades::dispatch(
                    self,
                    &UpgradeEvent::MinionWave {
                        spawned: wave[..wave_len].to_vec(),
                    },
                );
            }
        }
        (wave, wave_len)
    }

    fn start_turn(&mut self) {
        self.turn += 1;
        for memory in &mut self.upgrade_memory {
            memory.turn_flags = 0;
        }
        let protect_before = self.upgrade_protect_mask();
        let debuffs_before = self.engine_debuff_mask();
        self.recent_movers.fill(None);
        self.summons.reset_turn_usage();
        // Godot's start-of-turn snapshot creates an RNG copy. Its constructor
        // consumes one global draw before restoring the saved stream states.
        self.global_rng.next();
        let champion_count = self.units[..PARTY_SIZE]
            .iter()
            .filter(|u| u.health != 0)
            .count();
        let mut pre_spawn_response = false;
        for unit in self.units.iter_mut().filter(|unit| unit.health != 0) {
            unit.activated = false;
            unit.damage_down = 0;
            match unit.job {
                Job::Imp => {
                    unit.revenge = (unit.revenge + 2).min(999);
                    pre_spawn_response = true;
                }
                Job::Zombie if self.turn == 1 => unit.rebirth = true,
                Job::Dwarf if champion_count > 1 => {
                    unit.protect = true;
                    pre_spawn_response = true;
                }
                _ => {}
            }
        }
        if self
            .units
            .iter()
            .any(|unit| unit.job == Job::Siren && unit.health != 0)
        {
            let highest = self.units[..PARTY_SIZE]
                .iter()
                .map(|unit| unit.health)
                .max()
                .unwrap();
            let targets = self.units[..PARTY_SIZE]
                .iter()
                .enumerate()
                .fold(0, |mask, (i, unit)| {
                    mask | (u32::from(unit.health == highest) << i)
                });
            let target = self.pick_tile(targets).unwrap();
            self.units[target as usize].confuse = true;
            pre_spawn_response = true;
        }
        // These passive responses occur before champion skills refresh.
        if pre_spawn_response {
            self.apply_basilisk_poison();
        }
        if self.turn == 1 {
            upgrades::dispatch(self, &UpgradeEvent::BattleStart);
            if self.outcome != Outcome::Ongoing {
                return;
            }
        }
        upgrades::dispatch(self, &UpgradeEvent::PreMinionSpawn);
        if self.outcome != Outcome::Ongoing {
            return;
        }
        for unit in self.units.iter_mut().filter(|unit| unit.health != 0) {
            unit.used = false;
        }
        if self.minion_job.is_none() {
            self.lich_wave();
        } else {
            self.spawn_minion_wave_inline();
        }
        self.emit_protect_changes(protect_before);
        self.emit_engine_modifier_changes(debuffs_before);
        self.finish_turn_start();
    }

    fn finish_turn_start(&mut self) {
        // Leader passives are equipped before camp upgrades in the original
        // party, so their TurnStart responses run first.
        self.apply_turn_start_champion_passives();
        upgrades::dispatch(self, &UpgradeEvent::TurnStart);
        self.check_outcome();
        if self.outcome != Outcome::Ongoing {
            return;
        }
        self.apply_basilisk_poison();
        self.turn_start_health = std::array::from_fn(|i| self.units[i].health);
    }

    fn lich_wave(&mut self) {
        let Some(lich) = self
            .units
            .iter()
            .find(|unit| unit.job == Job::Lich && unit.health != 0)
        else {
            return;
        };
        let Some(target) = self.pick_tile(self.nearest_champions(lich.tile)) else {
            return;
        };
        self.units[target as usize].curse = true;
        for _ in 0..3 {
            let Some(tile) = self.pick_spawn_nearest_champions() else {
                break;
            };
            self.spawn(Job::Skeleton, tile, 6);
        }
    }

    // Spawn searches expand from the center and put the center last in a tie.
    fn pick_spawn_nearest_champions(&mut self) -> Option<u8> {
        let center = self.board.coords.iter().position(|&pos| pos == [3, 0])?;
        let free = ((1 << TILE_COUNT) - 1) & !(self.occupancy() | self.blocked);
        let mut tied = [0u8; TILE_COUNT];
        for radius in 2..=4 {
            let mut best_score = None;
            let mut count = 0;
            for tile in BitIndexes(free & !(1 << center)).chain(BitIndexes(free & (1 << center))) {
                if self.board.distance[center][tile] > radius {
                    continue;
                }
                let score: u32 = self.units[..PARTY_SIZE]
                    .iter()
                    .filter(|unit| unit.health != 0)
                    .map(|unit| u32::from(self.board.distance[tile][unit.tile as usize]))
                    .sum();
                if best_score.is_none_or(|best| score < best) {
                    best_score = Some(score);
                    count = 0;
                }
                if best_score == Some(score) {
                    tied[count] = tile as u8;
                    count += 1;
                }
            }
            match count {
                0 => {}
                1 => return Some(tied[0]),
                _ => return Some(tied[self.rng.bounded(count as u32) as usize]),
            }
        }
        None
    }

    fn revive(&mut self, i: usize) {
        let unit = &mut self.units[i];
        unit.health = unit.max_health + unit.earth_health;
        unit.rebirth = false;
        if unit.job == Job::Zombie {
            unit.damage_up = 3;
        }
        upgrades::dispatch(self, &UpgradeEvent::Revival { unit: i });
    }

    fn update_earth_health(&mut self) -> bool {
        let count = self
            .units
            .iter()
            .filter(|u| u.health != 0 && u.job == Job::EarthMinion)
            .count() as u16;
        let mut killed_ooze = 0u32;
        let mut killed_astral = false;
        for i in PARTY_SIZE..self.units.len() {
            let unit = &mut self.units[i];
            if !unit.job.is_astral() || unit.health == 0 {
                continue;
            }
            unit.health = (unit.health + count).saturating_sub(unit.earth_health);
            unit.earth_health = count;
            if unit.health == 0 {
                killed_astral = true;
                if unit.job == Job::Ooze {
                    killed_ooze |= 1 << unit.tile;
                }
                if unit.rebirth {
                    self.revive(i);
                }
            }
        }
        for from in BitIndexes(killed_ooze) {
            self.spawn_slimes(from);
        }
        killed_astral
    }

    fn spawn_slimes(&mut self, from: usize) {
        let free = self.board.neighbors[from] & !(self.occupancy() | self.blocked);
        for tile in BitIndexes(free) {
            let i = self.units.len();
            self.spawn(Job::Slime, tile as u8, 2);
            let earth_health = self
                .units
                .iter()
                .filter(|u| u.health != 0 && u.job == Job::EarthMinion)
                .count() as u16;
            self.units[i].earth_health = earth_health;
            self.units[i].health += earth_health;
        }
    }

    fn pick_tile(&mut self, tiles: u32) -> Option<u8> {
        match tiles.count_ones() {
            0 => None,
            1 => Some(tiles.trailing_zeros() as u8),
            count => BitIndexes(tiles)
                .nth(self.rng.bounded(count) as usize)
                .map(|tile| tile as u8),
        }
    }

    fn pre_astral_attack(&mut self) {
        match self.minion_job {
            Some(Job::DarkMinion) => {
                let mut responded = false;
                for unit in &mut self.units {
                    if unit.job == Job::DarkMinion && unit.health != 0 {
                        unit.max_health += 1;
                        unit.health_up += 1;
                        unit.health += 1;
                        responded = true;
                    }
                }
                if responded {
                    self.apply_basilisk_poison();
                }
            }
            Some(Job::AirMinion) => {
                let champions = self.units[..PARTY_SIZE]
                    .iter()
                    .filter(|u| u.health != 0)
                    .fold(0, |mask, u| mask | (1 << u.tile));
                let mut blasts = 0;
                for unit in &mut self.units {
                    if unit.job == Job::AirMinion
                        && unit.health != 0
                        && self.board.neighbors[unit.tile as usize] & champions != 0
                    {
                        self.overkill += u32::from(unit.health);
                        self.minions_killed = self.minions_killed.saturating_add(1);
                        unit.health = 0;
                        blasts |= 1 << unit.tile;
                    }
                }
                self.explode_air_minions(blasts);
            }
            Some(Job::LightMinion) => {
                let heals = self
                    .units
                    .iter()
                    .filter(|u| u.health != 0 && u.job == Job::LightMinion)
                    .count();
                let mut healed_once = 0;
                let mut healed_twice = 0;
                for _ in 0..heals {
                    // Preserve the oracle's creation order for RNG selection.
                    let eligible = |unit: &&LegendUnit| {
                        unit.health != 0
                            && unit.job.is_astral()
                            && unit.health < unit.max_health
                            && healed_twice & (1 << unit.tile) == 0
                    };
                    let count = self.units.iter().filter(eligible).count();
                    let choice = match count {
                        0 => break,
                        1 => 0,
                        _ => self.rng.bounded(count as u32) as usize,
                    };
                    let unit = self
                        .units
                        .iter_mut()
                        .filter(|unit| eligible(&&**unit))
                        .nth(choice)
                        .unwrap();
                    unit.health += 1;
                    let tile = 1 << unit.tile;
                    healed_twice |= healed_once & tile;
                    healed_once |= tile;
                }
            }
            _ => {}
        }
    }

    fn end_turn(&mut self) {
        upgrades::dispatch(self, &UpgradeEvent::TurnEnd);
        self.check_outcome();
        if self.outcome != Outcome::Ongoing {
            return;
        }
        for champion in &mut self.units[..PARTY_SIZE] {
            champion.haste = 0;
        }
        for unit in &mut self.units[PARTY_SIZE..] {
            unit.mark = unit.mark.saturating_sub(1);
        }
        self.apply_conquest();
        self.apply_abattoir();
        if self.outcome != Outcome::Ongoing {
            return;
        }
        self.pre_astral_attack();
        self.check_outcome();
        if self.outcome != Outcome::Ongoing {
            return;
        }
        let mut attackers = [(0u8, 0u8); 64];
        let mut attacker_len = 0usize;
        for (i, unit) in self.units.iter().enumerate() {
            if unit.health != 0 {
                let ord = unit.job.attack_order();
                if ord != u8::MAX && attacker_len < attackers.len() {
                    // Insertion sort preserves stable creation order on ties (exact match to sort_by_key).
                    let mut pos = attacker_len;
                    while pos > 0 && attackers[pos - 1].0 > ord {
                        attackers[pos] = attackers[pos - 1];
                        pos -= 1;
                    }
                    attackers[pos] = (ord, i as u8);
                    attacker_len += 1;
                }
            }
        }
        let fire_buff = u16::from(
            self.units
                .iter()
                .any(|u| u.health != 0 && u.job == Job::FireMinion),
        );
        for &(_, idx) in &attackers[..attacker_len] {
            let i = usize::from(idx);
            self.damage_cause = DamageSource::Astral(i);
            let previous_health = self.living_champions();
            let mut revived = 0;
            let unit = self.units[i];
            if unit.health == 0 {
                continue;
            }
            let mut skill_targets = 0;
            match unit.job {
                Job::Troll
                | Job::Basilisk
                | Job::Unicorn
                | Job::Manticore
                | Job::Dwarf
                | Job::Elf
                | Job::Cockatrice
                | Job::Giant
                | Job::Slime
                | Job::Skeleton
                | Job::Angel
                | Job::Cerberus
                | Job::Goblin
                | Job::Zombie => {
                    let target = self.pick_nearest_champion(unit.tile);
                    let base: u16 = match unit.job {
                        Job::Troll | Job::Cockatrice | Job::Basilisk | Job::Unicorn => 1,
                        Job::Manticore => {
                            2 + (self.board.neighbors[unit.tile as usize] & self.occupancy())
                                .count_ones() as u16
                        }
                        Job::Giant => 4,
                        _ => 2,
                    };
                    let damage =
                        (base + fire_buff + unit.damage_up).saturating_sub(unit.damage_down);
                    if damage != 0 {
                        skill_targets = 1 << target;
                    }
                    self.damage(target, damage);
                    revived += self.resolve_champion_rebirth(false);
                    match unit.job {
                        Job::Troll if self.units[target].health != 0 => {
                            self.damage(target, damage);
                        }
                        Job::Angel => self.units[i].health = (unit.health + 2).min(unit.max_health),
                        Job::Cerberus => {
                            if self.rng.randf_gt_half() {
                                self.units[i].protect = true;
                            } else if self.units[target].health != 0 {
                                self.units[target].fatigue = true;
                            }
                        }
                        Job::Skeleton => self.units[i].health = unit.max_health,
                        _ => {}
                    }
                }
                Job::Ogre
                | Job::Banshee
                | Job::Treant
                | Job::Behemoth
                | Job::Golem
                | Job::Wurm
                | Job::Lich => {
                    if unit.job == Job::Wurm {
                        self.blocked &= !(1 << unit.tile);
                    }
                    let damage = (1 + fire_buff + unit.damage_up).saturating_sub(unit.damage_down);
                    if damage != 0 {
                        skill_targets = previous_health;
                    }
                    for target in 0..PARTY_SIZE {
                        self.damage(target, damage);
                    }
                    revived += self.resolve_champion_rebirth(false);
                    if unit.job == Job::Ogre {
                        let highest = self.units[..PARTY_SIZE]
                            .iter()
                            .map(|u| u.health)
                            .max()
                            .unwrap();
                        if highest != 0 {
                            let targets = self.units[..PARTY_SIZE]
                                .iter()
                                .enumerate()
                                .fold(0, |mask, (i, u)| {
                                    mask | (u32::from(u.health == highest) << i)
                                });
                            let target = self.pick_tile(targets).unwrap();
                            self.damage(target.into(), damage);
                        }
                    } else if unit.job == Job::Banshee {
                        let nearest = self.nearest_champions(unit.tile);
                        if nearest != 0 {
                            // The shipped skill uses Godot's global RNG for this tie.
                            let choice = self.global_rng.next() % nearest.count_ones();
                            let target = BitIndexes(nearest).nth(choice as usize).unwrap();
                            self.units[target].confuse = true;
                        }
                    }
                }
                Job::Fairy | Job::Gargoyle => {
                    if unit.job == Job::Fairy {
                        for ally in self
                            .units
                            .iter_mut()
                            .filter(|u| u.health != 0 && u.job.is_astral())
                        {
                            ally.health =
                                (ally.health + 1).min(ally.max_health + ally.earth_health);
                        }
                    }
                    skill_targets = previous_health;
                    for target in 0..PARTY_SIZE {
                        self.damage(target, 1 + fire_buff);
                    }
                }
                Job::Ooze => {
                    let mut stolen = 0;
                    for champion in &mut self.units[..PARTY_SIZE] {
                        if champion.health != 0 {
                            champion.health -= 1;
                            if champion.health == 0 {
                                champion.clear_death_modifiers();
                            }
                            stolen += 1;
                        }
                    }
                    self.units[i].health =
                        (unit.health + stolen).min(unit.max_health + unit.earth_health);
                }
                _ => unreachable!(),
            }
            let champion_deaths =
                revived + (previous_health & !self.living_champions()).count_ones() as usize;
            revived += self.resolve_champion_rebirth(false);
            self.check_outcome();
            if self.outcome == Outcome::Ongoing {
                self.resolve_champion_revenge(i, skill_targets);
            }
            if champion_deaths != 0 {
                let damage = self.last_rites(champion_deaths);
                self.respond_to_astral_damage(damage);
            }
            self.settle_shibboleth(revived);
            if self.outcome != Outcome::Ongoing {
                break;
            }
            self.apply_basilisk_poison();
        }
        self.teleport_astrals();
        if self.outcome == Outcome::Ongoing {
            self.start_turn();
        }
    }

    fn resolve_champion_revenge(&mut self, attacker: usize, targets: u8) {
        let mut counter = 0;
        for target in BitIndexes(u32::from(targets)) {
            let unit = &mut self.units[target];
            if unit.revenge != 0 {
                counter += unit.revenge;
                unit.revenge = if unit.health != 0 {
                    unit.revenge - 1
                } else {
                    0
                };
            }
        }
        if counter != 0 {
            let damage = self.apply_event_damage([(attacker, counter)], false).0;
            self.respond_to_astral_damage(damage);
        }
    }

    fn nearest_champions(&self, from: u8) -> u32 {
        let mut distance = u8::MAX;
        let mut candidates = 0u32;
        for (i, unit) in self.units[..PARTY_SIZE]
            .iter()
            .enumerate()
            .filter(|(_, u)| u.health != 0)
        {
            let candidate = self.board.distance[from as usize][unit.tile as usize];
            if candidate < distance {
                distance = candidate;
                candidates = 0;
            }
            if candidate == distance {
                candidates |= 1 << i;
            }
        }
        candidates
    }

    fn pick_nearest_champion(&mut self, from: u8) -> usize {
        let candidates = self.nearest_champions(from);
        let target = self.rng.next() % candidates.count_ones();
        self.rng.next(); // The enemy skill samples its single selected target again.
        BitIndexes(candidates).nth(target as usize).unwrap()
    }

    fn best_teleport_tiles(&self, available: u32) -> u32 {
        let mut champ_tiles = [0usize; PARTY_SIZE];
        let mut count = 0usize;
        for champion in &self.units[..PARTY_SIZE] {
            if champion.health != 0 {
                champ_tiles[count] = usize::from(champion.tile);
                count += 1;
            }
        }
        let default_blocked = self.blocked == self.board.blocked;
        let mut best = u32::MAX;
        let mut ties = 0;
        for tile in BitIndexes(available) {
            let row = &self.board.distance[tile];
            let average = match count {
                0 => 0,
                1 => u32::from(row[champ_tiles[0]]),
                2 => (u32::from(row[champ_tiles[0]]) + u32::from(row[champ_tiles[1]]) + 1) >> 1,
                _ => {
                    let d = u32::from(row[champ_tiles[0]])
                        + u32::from(row[champ_tiles[1]])
                        + u32::from(row[champ_tiles[2]]);
                    ((d + 2) * 0x5556) >> 16
                }
            };
            let degree = if default_blocked {
                u32::from(self.board.free_degree[tile])
            } else {
                (self.board.neighbors[tile] & !self.blocked).count_ones()
            };
            let score = average + 4u32.saturating_sub(degree);
            if score < best {
                best = score;
                ties = 0;
            }
            if score == best {
                ties |= 1 << tile;
            }
        }
        ties
    }

    fn teleport_astrals(&mut self) {
        let occupied = self.occupancy();
        let free_init = !(occupied | self.blocked);
        let mut pending = [(0u8, 0u8); 32];
        let mut pend_len = 0usize;
        for (i, u) in self.units.iter().enumerate() {
            if u.health != 0 && u.job.is_astral() && pend_len < pending.len() {
                let deg =
                    (self.board.neighbors[usize::from(u.tile)] & free_init).count_ones() as u8;
                let mut pos = pend_len;
                while pos > 0 && pending[pos - 1].0 > deg {
                    pending[pos] = pending[pos - 1];
                    pos -= 1;
                }
                pending[pos] = (deg, i as u8);
                pend_len += 1;
            }
        }
        let mut claimed = 0u32;
        let mut freed = 0u32;
        while pend_len != 0 {
            let previous_count = pend_len;
            let mut cursor = 0;
            while cursor < pend_len {
                let i = usize::from(pending[cursor].1);
                let from = self.units[i].tile;
                let available =
                    self.board.neighbors[usize::from(from)] & (freed | free_init) & !claimed;
                let ties = self.best_teleport_tiles(available);
                if let Some(to) = self.pick_tile(ties) {
                    self.units[i].tile = to;
                    claimed |= 1 << to;
                    freed |= 1 << from;
                    pending.copy_within(cursor + 1..pend_len, cursor);
                    pend_len -= 1;
                }
                cursor += 1;
            }
            if pend_len == previous_count {
                break;
            }
        }
    }
}

#[cfg(test)]
mod primitive_tests {
    use super::*;
    use crate::legend::LegendSetup;
    use crate::rng::Pcg32;

    fn battle_with_gargoyle() -> LegendBattle {
        let setup = LegendSetup::from_seed(46).encounter(0, 0).unwrap();
        LegendBattle::from_setup(setup, Pcg32::new(46), Pcg32::new(46)).unwrap()
    }

    #[test]
    fn gargoyle_halves_non_piercing_damage_baseline() {
        let mut plain = battle_with_gargoyle();
        let index = plain
            .units()
            .iter()
            .position(|unit| unit.job() == Job::Gargoyle)
            .unwrap();
        let hp = plain.units()[index].health;
        plain.apply_damage(index, 2, false);
        assert_eq!(hp - plain.units()[index].health, 1);
        assert!(plain.intercept_piercing.is_none());
    }

    #[test]
    fn battle_end_event_fires_once_before_settlement() {
        let mut battle = battle_with_gargoyle();
        for unit in battle.units_mut().iter_mut() {
            if unit.job().is_astral() {
                unit.health = 0;
            }
        }
        battle.check_outcome();
        assert_eq!(battle.outcome(), Outcome::Victory);
        assert!(battle.battle_end_dispatched);
    }
    #[test]
    fn use_skill_falls_back_when_the_blocked_aware_path_disappears() {
        let mut battle = battle_with_gargoyle();
        let start = battle.units()[0].tile;
        let destination = battle
            .units()
            .iter()
            .map(|unit| unit.tile())
            .find(|&tile| tile != start)
            .unwrap();
        // Block the destination after legality was computed: `shift_path`
        // returns None instead of the previous `unwrap()` panic.
        battle.blocked |= 1 << destination;
        let skill = ShiftSkill::Basic(battle.basic_skill(0));
        battle.use_skill(0, usize::from(destination), skill, None, None);
        // The guard keeps the skill resolution (destination) without panicking.
        assert_eq!(battle.units()[0].tile(), destination);
    }
}
