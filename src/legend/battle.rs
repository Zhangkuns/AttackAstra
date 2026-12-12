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
mod live;
mod passives;
pub(super) mod pathing;
mod scroll;
pub(in crate::legend) mod snap;
mod summon;

use passives::{BattlePassives, P_SHIBBOLETH};
use summon::{BattleSummons, ShiftSkill};

const PARTY_SIZE: usize = 3;
const INLINE_UNITS: usize = 16;
const EF_BASILISK: u8 = 1 << 0;
const EF_SKILL_ENEMY: u8 = 1 << 1;
const EF_GOLEM_TREANT: u8 = 1 << 2;
const EF_SIREN: u8 = 1 << 3;

#[derive(Clone)]
pub(in crate::legend) struct InlineUnits {
    buf: [LegendUnit; INLINE_UNITS],
    len: u8,
    spill: Vec<LegendUnit>,
    // Future arrivals belong to the live roster only. New and snapshot-restored
    // rosters retain the ordinary single-biome behavior.
    live_wave: Option<LiveWave>,
}

#[derive(Clone, Copy)]
struct LiveWave {
    jobs: [Job; 8],
    count: u8,
    rotation: u32,
}

impl LiveWave {
    fn job(self, slot: u8, turn: u32) -> Job {
        if slot < self.count {
            return self.jobs[usize::from(slot)];
        }
        // DifficultyScriptExtraMinionInAstra: node index + turn - 1.
        let offset = u64::from(self.rotation - 1) + u64::from(turn.saturating_sub(1));
        self.jobs[(offset % u64::from(self.count)) as usize]
    }
}

impl InlineUnits {
    fn new() -> Self {
        Self {
            buf: [LegendUnit::new(Job::Templar, 0, 0); INLINE_UNITS],
            len: 0,
            spill: Vec::new(),
            live_wave: None,
        }
    }
    #[inline]
    pub(in crate::legend) fn push(&mut self, unit: LegendUnit) {
        if !self.spill.is_empty() {
            self.spill.push(unit);
            return;
        }
        let n = usize::from(self.len);
        if n < INLINE_UNITS {
            self.buf[n] = unit;
            self.len = (n + 1) as u8;
        } else {
            self.spill.reserve(INLINE_UNITS * 2);
            self.spill.extend_from_slice(&self.buf);
            self.spill.push(unit);
        }
    }
    #[cfg(test)]
    pub(in crate::legend) fn retain<F: FnMut(&LegendUnit) -> bool>(&mut self, mut f: F) {
        if !self.spill.is_empty() {
            self.spill.retain(f);
            return;
        }
        let mut w = 0usize;
        for r in 0..usize::from(self.len) {
            if f(&self.buf[r]) {
                self.buf[w] = self.buf[r];
                w += 1;
            }
        }
        self.len = w as u8;
    }
}

impl std::ops::Deref for InlineUnits {
    type Target = [LegendUnit];
    #[inline(always)]
    fn deref(&self) -> &[LegendUnit] {
        if self.spill.is_empty() {
            &self.buf[..usize::from(self.len)]
        } else {
            &self.spill
        }
    }
}

impl std::ops::DerefMut for InlineUnits {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [LegendUnit] {
        if self.spill.is_empty() {
            &mut self.buf[..usize::from(self.len)]
        } else {
            &mut self.spill
        }
    }
}

impl<'a> IntoIterator for &'a InlineUnits {
    type Item = &'a LegendUnit;
    type IntoIter = std::slice::Iter<'a, LegendUnit>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut InlineUnits {
    type Item = &'a mut LegendUnit;
    type IntoIter = std::slice::IterMut<'a, LegendUnit>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

#[inline(always)]
pub(super) fn add_cap(v: &mut u16, d: u16) {
    *v = v.saturating_add(d).min(999);
}

macro_rules! define_jobs {
    (
        champions: [$($cv:ident => $cid:literal),+ $(,)?],
        enemies: [$($ev:ident => ($eid:literal, $eord:expr)),+ $(,)?],
        spawned: [$($sv:ident => ($sid:literal, $sord:expr)),+ $(,)?],
        minions: [$($mv:ident => $mid:literal),+ $(,)?],
    ) => {
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        #[repr(u8)]
        pub(in crate::legend) enum Job {
            #[default]
            $($cv,)+ $($ev,)+ $($sv,)+ $($mv,)+
        }
        impl Job {
            pub(in crate::legend) fn id(self) -> &'static str {
                match self {
                    $(Self::$cv => $cid,)+
                    $(Self::$ev => $eid,)+
                    $(Self::$sv => $sid,)+
                    $(Self::$mv => $mid,)+
                }
            }
            pub(in crate::legend) fn enemy_for_id(id: &str) -> Option<Self> {
                Some(match id {
                    $($eid => Self::$ev,)+
                    _ => return None,
                })
            }
            pub(in crate::legend) fn is_minion(self) -> bool {
                matches!(self, $(Self::$mv)|+)
            }
            pub(in crate::legend) fn attack_order(self) -> u8 {
                match self {
                    $(Self::$ev => $eord,)+
                    $(Self::$sv => $sord,)+
                    _ => u8::MAX,
                }
            }
        }
    };
}

define_jobs! {
    champions: [
        Templar => "TEMPLAR_JOB", Acolyte => "ACOLYTE_JOB", Gladiator => "GLADIATOR_JOB",
        Bastion => "BASTION_JOB", Bombard => "BOMBARD_JOB", Tyrant => "TYRANT_JOB",
        Druid => "DRUID_JOB", Oracle => "ORACLE_JOB", Sorcerer => "SORCERER_JOB",
        Architect => "ARCHITECT_JOB", Butcher => "BUTCHER_JOB", Hunter => "HUNTER_JOB",
    ],
    enemies: [
        Troll => ("TROLL_JOB", 4), Siren => ("SIREN_JOB", u8::MAX),
        Zombie => ("ZOMBIE_JOB", 5), Basilisk => ("BASILISK_JOB", 3),
        Unicorn => ("UNICORN_JOB", 6), Manticore => ("MANTICORE_JOB", 7),
        Dwarf => ("DWARF_JOB", 12), Elf => ("ELF_JOB", 13),
        Cockatrice => ("COCKATRICE_JOB", 14), Giant => ("GIANT_JOB", 15),
        Imp => ("IMP_JOB", u8::MAX), Fairy => ("FAIRY_JOB", 24),
        Gargoyle => ("GARGOYLE_JOB", 25), Ooze => ("OOZE_JOB", 26),
        Angel => ("ANGEL_JOB", 0), Devil => ("DEVIL_JOB", u8::MAX),
        Goblin => ("GOBLIN_JOB", 11), Cerberus => ("CERBERUS_JOB", 2),
        Lich => ("LICH_JOB", 17), Ogre => ("OGRE_JOB", 18),
        Banshee => ("BANSHEE_JOB", 19), Treant => ("TREANT_JOB", 20),
        Behemoth => ("BEHEMOTH_JOB", 21), Golem => ("GOLEM_JOB", 22),
        Wurm => ("WURM_JOB", 23),
    ],
    spawned: [
        Skeleton => ("SKELETON", 16), Slime => ("SLIME", 254),
    ],
    minions: [
        FireMinion => "FIRE_MINION_JOB", IceMinion => "ICE_MINION_JOB",
        EarthMinion => "EARTH_MINION_JOB", DarkMinion => "DARK_MINION_JOB",
        LightMinion => "LIGHT_MINION_JOB", AirMinion => "AIR_MINION_JOB",
        SoulMinion => "THE_SOUL", BombMinion => "BOMB",
    ],
}

impl Job {
    pub(in crate::legend) fn is_astral(self) -> bool {
        !self.is_minion() && self.champion_role().is_none()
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

    pub(in crate::legend) fn enemy_flag(self) -> u8 {
        match self {
            Self::Basilisk => EF_BASILISK,
            Self::Elf
            | Self::Cerberus
            | Self::Devil
            | Self::Behemoth
            | Self::Unicorn
            | Self::Cockatrice => EF_SKILL_ENEMY,
            Self::Golem | Self::Treant => EF_GOLEM_TREANT,
            Self::Siren => EF_SIREN,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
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
    pub(in crate::legend) move_range_bonus: i16,
    pub(in crate::legend) ignore_obstacles: bool,
    pub(in crate::legend) skill_damage_1_bonus: u16,
    pub(in crate::legend) skill_damage_2_bonus: u16,
    pub(in crate::legend) summons_repeatable: bool,
    pub(in crate::legend) execute_threshold_bonus: i16,
}

macro_rules! copy_getters {
    ($($name:ident => $field:ident : $ty:ty),+ $(,)?) => {
        $(pub fn $name(self) -> $ty { self.$field })+
    };
}

#[allow(dead_code)]
impl LegendUnit {
    fn new(job: Job, tile: u8, health: u16) -> Self {
        Self {
            job,
            tile,
            health,
            max_health: health,
            ..Self::default()
        }
    }
    pub(super) fn clear_death_modifiers(&mut self) {
        (
            self.mark,
            self.protect,
            self.fatigue,
            self.curse,
            self.poison,
            self.confuse,
            self.haste,
            self.lunge,
        ) = (0, false, false, false, false, false, 0, false);
    }
    copy_getters!(
        tile => tile: u8, health => health: u16, used => used: bool,
        has_rebirth => rebirth: bool, has_protect => protect: bool, haste => haste: u16,
        speed_up => speed_up: u16, has_lunge => lunge: bool, has_fatigue => fatigue: bool,
        revenge => revenge: u16,
    );
    pub fn job_id(self) -> &'static str {
        self.job.id()
    }
    pub fn max_health(self) -> u16 {
        self.max_health.saturating_add(self.earth_health)
    }
    pub fn is_minion(self) -> bool {
        self.job.is_minion()
    }
    pub fn has_speed_up(self) -> bool {
        self.speed_up != 0
    }
    pub(super) fn tile_features(self) -> [i16; 4] {
        let flags = i16::from(self.used)
            | (i16::from(self.protect) << 1)
            | (i16::from(self.fatigue) << 2)
            | (i16::from(self.curse) << 3)
            | (i16::from(self.poison) << 4)
            | (i16::from(self.confuse) << 5)
            | (i16::from(self.rebirth) << 6)
            | (i16::from(self.speed_up != 0) << 7)
            | ((self.speed_up.min(127) as i16) << 8);
        [
            i16::from(self.job as u8) + 1,
            self.health.min(i16::MAX as u16) as i16,
            self.max_health().min(i16::MAX as u16) as i16,
            flags,
        ]
    }
    pub(super) fn modifier_features(self) -> [i16; 5] {
        [
            self.mark,
            self.revenge,
            self.damage_up,
            self.damage_down,
            u16::from(self.activated),
        ]
        .map(|v| v.min(i16::MAX as u16) as i16)
    }
}

#[derive(Clone)]
pub struct LegendBattle {
    pub(in crate::legend) board: &'static Board,
    pub(in crate::legend) blocked: u32,
    pub(in crate::legend) units: InlineUnits,
    enemy_flags: u8,
    pub(in crate::legend) rng: Pcg32,
    global_rng: Pcg32,
    minion_job: Option<Job>,
    minions_per_turn: u8,
    pub(in crate::legend) turn: u32,
    pub(in crate::legend) actions: i32,
    overkill: u32,
    minions_killed: u16,
    pub(in crate::legend) extra_xp: u32,
    last_scroll: Option<&'static str>,
    last_scroll_code: i16,
    pending_skill_scrolls: (u16, usize),
    equipped_upgrades: u16,
    outcome: Outcome,
    recent_movers: [Option<(usize, Option<usize>)>; PARTY_SIZE],
    turn_start_health: [u16; PARTY_SIZE],
    passives: BattlePassives,
    pub(in crate::legend) summons: BattleSummons,
    pub(in crate::legend) upgrades: UpgradeSet,
    pub(in crate::legend) upgrade_event_depth: u8,
    pub(in crate::legend) upgrade_scrolls: Vec<&'static str>,
    pub(in crate::legend) upgrade_memory: [UpgradeMemory; MAX_EQUIPPED_UPGRADES],
    pub(in crate::legend) scroll_inventory: [Option<&'static str>; 4],
    pub(in crate::legend) bomb_damage_bonus: u16,
    damage_cause: DamageSource,
    pub(in crate::legend) party_level: u8,
    pub(in crate::legend) upgrade_scroll_levels: Vec<u8>,
    upgrade_heal_log: Vec<(usize, u16)>,
    pub(in crate::legend) intercept_piercing: Option<bool>,
    battle_end_dispatched: bool,
    pub(in crate::legend) level3_scroll_damage_bonus: u16,
    pub(in crate::legend) execute_death_responses: bool,
    pub(in crate::legend) player_template_bonus: i16,
    pub(in crate::legend) scroll_cast_requests: Vec<usize>,
    engine_modifier_dispatched: [u128; 5],
}

#[allow(dead_code)]
/// Resolve any catalog job id (champion, enemy, spawned or minion) to its enum.
///
/// `champion_for_id` and `enemy_for_id` cover the two draft/enemy catalogs; the
/// spawned and minion families are reachable only by scanning the discriminator
/// space, which is dense and 47 wide.
pub(in crate::legend) fn job_for_id(id: &str) -> Option<Job> {
    Job::champion_for_id(id)
        .or_else(|| Job::enemy_for_id(id))
        .or_else(|| (0..JOB_CODE_COUNT).filter_map(job_from_code).find(|job| job.id() == id))
}

#[cfg(test)]
/// The on-wire `Job` discriminator, shared with the snapshot format.
pub(in crate::legend) fn job_code_of(job: Job) -> u8 {
    snap::job_code(job)
}

/// Inverse of [`job_code_of`].
pub(in crate::legend) fn job_from_code(code: u8) -> Option<Job> {
    snap::job_from_code(code)
}

/// Number of `Job` variants; `job_for_id` scans this range.
pub(in crate::legend) const JOB_CODE_COUNT: u8 = 47;

/// Capacity of a live unit roster, so the live constructor validates against the
/// same bound the snapshot format allocates.
pub(in crate::legend) const UNIT_CAP_LIVE: usize = snap::UNIT_CAP;

/// An empty unit list for the live constructor.
pub(in crate::legend) fn inline_units_new() -> InlineUnits {
    InlineUnits::new()
}

/// Append to a live unit list.
pub(in crate::legend) fn inline_units_push(units: &mut InlineUnits, unit: LegendUnit) {
    units.push(unit);
}

/// A unit from an external description: job, tile, health and the acted flag.
///
/// These are the four fields the 448-field observation reads. Everything else
/// (marks, revenge, haste, ...) stays at its default, which is what "the game did
/// not report it" honestly means: `tile_features`/`modifier_features` encode 0 for
/// a default unit, and inventing a value would move the policy off-distribution.
pub(in crate::legend) fn legend_unit_live(
    job: Job,
    tile: u8,
    health: u16,
    max_health: u16,
    used: bool,
    revenge: u16,
) -> LegendUnit {
    LegendUnit { job, tile, health, max_health, used, revenge, ..LegendUnit::default() }
}

impl LegendBattle {
    pub fn first_encounter(seed: u64) -> Option<Self> {
        Self::for_encounter(seed, 0, 0)
    }
    pub fn for_encounter(seed: u64, region: usize, encounter: usize) -> Option<Self> {
        Self::for_basic_roster(
            seed,
            region,
            encounter,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
        )
    }
    pub fn for_basic_roster(
        seed: u64,
        region: usize,
        encounter: usize,
        roster: [&str; 3],
    ) -> Option<Self> {
        Self::from_setup_with_roster(
            LegendSetup::from_seed(seed).encounter(region, encounter)?,
            Pcg32::new(seed),
            Pcg32::new(seed),
            roster,
        )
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
        let mut b = Self::construct_inline(
            Self::inline_from_encounter(setup)?,
            rng,
            global_rng,
            roster,
            BattlePassives::default(),
        )?;
        b.start_turn();
        Some(b)
    }
    pub(super) fn from_party_inline(
        setup: super::InlineEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        party: &mut LegendParty,
    ) -> Option<Self> {
        Self::init_party(setup, rng, global_rng, party, true)
    }
    pub(super) fn from_setup_inline(
        setup: super::InlineEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
    ) -> Option<Self> {
        let mut b = Self::construct_inline(
            setup,
            rng,
            global_rng,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            BattlePassives::default(),
        )?;
        b.start_turn();
        Some(b)
    }
    pub(super) fn from_party(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        party: &mut LegendParty,
    ) -> Option<Self> {
        Self::init_party(
            Self::inline_from_encounter(setup)?,
            rng,
            global_rng,
            party,
            true,
        )
    }
    #[cfg(test)]
    pub(super) fn from_party_deferred(
        setup: super::LegendEncounter,
        rng: Pcg32,
        global_rng: Pcg32,
        party: &mut LegendParty,
    ) -> Option<Self> {
        Self::init_party(
            Self::inline_from_encounter(setup)?,
            rng,
            global_rng,
            party,
            false,
        )
    }

    fn inline_from_encounter(setup: super::LegendEncounter) -> Option<super::InlineEncounter> {
        let board = legend_board(setup.scenario_index)?;
        let (mut enemies, enemy_len) = ([(Job::Troll, 0u8, 0u16); 3], setup.enemies.len());
        if enemy_len > enemies.len() {
            return None;
        }
        for (i, e) in setup.enemies.into_iter().enumerate() {
            let tile = board
                .coords
                .iter()
                .position(|p| p.map(i16::from) == e.coordinates)? as u8;
            enemies[i] = (Job::enemy_for_id(e.job_id)?, tile, e.health);
        }
        Some(super::InlineEncounter {
            encounter: setup.encounter,
            biome_id: setup.biome_id,
            scenario_index: setup.scenario_index,
            minions_per_turn: setup.minions_per_turn,
            enemies,
            enemy_len,
        })
    }

    fn init_party(
        setup: super::InlineEncounter,
        mut rng: Pcg32,
        global_rng: Pcg32,
        party: &mut LegendParty,
        start: bool,
    ) -> Option<Self> {
        if setup.encounter == 0 {
            party.discover_opening_scroll(&mut rng);
        }
        let summons = BattleSummons::from_party(party, &mut rng);
        let mut b = Self::construct_inline(
            setup,
            rng,
            global_rng,
            party.jobs(),
            BattlePassives::from_party(party),
        )?;
        b.summons = summons;
        b.install_upgrades(party);
        if start {
            b.start_turn();
        }
        Some(b)
    }

    fn install_upgrades(&mut self, party: &LegendParty) {
        self.equipped_upgrades = party.equipped().len() as u16;
        self.upgrades = UpgradeSet::from_party(party);
        self.sync_scroll_inventory(party);
        self.party_level = party.level();
        upgrades::apply_stats(self);
        upgrades::apply_abilities(self);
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
        let (board, mut units, mut enemy_flags) =
            (legend_board(setup.scenario_index)?, InlineUnits::new(), 0u8);
        for (role, id) in roster.into_iter().enumerate() {
            let job = Job::champion_for_id(id)?;
            if job.champion_role() != Some(role) {
                return None;
            }
            let mut c = LegendUnit::new(job, board.initial_pos[role], board.max_hp[role].into());
            c.rebirth = passives.has(P_SHIBBOLETH);
            units.push(c);
        }
        for &(job, tile, health) in &setup.enemies[..setup.enemy_len] {
            enemy_flags |= job.enemy_flag();
            units.push(LegendUnit::new(job, tile, health));
        }
        Some(Self {
            board,
            blocked: board.blocked,
            units,
            enemy_flags,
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
            intercept_piercing: None,
            battle_end_dispatched: false,
            level3_scroll_damage_bonus: 0,
            execute_death_responses: false,
            player_template_bonus: 0,
            scroll_cast_requests: Vec::new(),
            engine_modifier_dispatched: [0; 5],
        })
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
    pub(super) fn set_live_recent_mover(&mut self, actor: usize) {
        self.recent_movers[0] = Some((actor, None));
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

    /// Assemble a battle from a position an external client described.
    ///
    /// Separate from `from_setup_inline` because that one *derives* the units from a
    /// generated encounter, which is exactly what a live game cannot provide. This
    /// takes the units as given. Search can simulate successors; its RNG streams
    /// start from the supplied seeds, not the game's current RNG states.
    ///
    /// `blocked` must already be masked to `TILE_COUNT` bits by the caller; the units
    /// must already be validated and in the simulator's order (champions 0..2 first,
    /// then enemies). `minion_job_code` is `None` when the caller cannot identify it.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::legend) fn from_live_parts(
        board: &'static Board,
        units: InlineUnits,
        blocked: u32,
        enemy_flags: u8,
        rng: Pcg32,
        global_rng: Pcg32,
        turn: u32,
        minion_job_code: Option<u8>,
        minions_per_turn: u8,
    ) -> Self {
        let minion_job = minion_job_code.and_then(job_from_code);
        Self {
            board,
            blocked,
            units,
            enemy_flags,
            rng,
            global_rng,
            minion_job,
            minions_per_turn,
            turn,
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
            passives: BattlePassives::default(),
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
            intercept_piercing: None,
            battle_end_dispatched: false,
            level3_scroll_damage_bonus: 0,
            execute_death_responses: false,
            player_template_bonus: 0,
            scroll_cast_requests: Vec::new(),
            engine_modifier_dispatched: [0; 5],
        }
    }

    pub fn actions(&self) -> i32 {
        self.actions
    }
    pub(in crate::legend) fn sync_scroll_inventory(&mut self, party: &LegendParty) {
        self.scroll_inventory = *party.scrolls();
    }

    pub(in crate::legend) fn scroll_space_available(&self) -> bool {
        self.scroll_inventory.iter().filter(|s| s.is_none()).count() > self.upgrade_scrolls.len()
    }

    pub(super) fn apply_steal(&mut self, target: usize, amount: u16) -> u16 {
        let u = &mut self.units[target];
        let stolen = amount.min(u.health);
        if stolen == 0 {
            return 0;
        }
        u.health -= stolen;
        if u.health == 0 {
            u.clear_death_modifiers();
            if u.job.is_minion() && !u.rebirth {
                self.minions_killed = self.minions_killed.saturating_add(1);
            }
        }
        stolen
    }

    pub(in crate::legend) fn upgrade_steal_health(
        &mut self,
        target: usize,
        amount: u16,
        stealer: usize,
    ) -> u16 {
        if target >= self.units.len() || amount == 0 || self.units[target].health == 0 {
            return 0;
        }
        let stolen = self.apply_steal(target, amount);
        if stolen != 0 && stealer < self.units.len() {
            self.heal_living(stealer, stolen);
        }
        if self.units[target].health == 0 {
            self.resolve_champion_rebirth(false);
            self.check_outcome();
        }
        stolen
    }

    pub(in crate::legend) fn upgrade_refresh_skill(&mut self, index: usize) -> bool {
        if self.units[index].health == 0 {
            return false;
        }
        if std::mem::take(&mut self.units[index].used) && index < PARTY_SIZE {
            self.actions -= 1;
        }
        true
    }

    pub(in crate::legend) fn take_random_scroll_requests(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.upgrade_scroll_levels)
    }

    fn damage_source_actor(cause: DamageSource) -> Option<usize> {
        match cause {
            DamageSource::Basic(a) | DamageSource::Summon(a) | DamageSource::Astral(a) => Some(a),
            _ => None,
        }
    }

    pub(super) fn snapshot_health(&self, want: bool, buf: &mut [u16; 64]) -> usize {
        if !want {
            return 0;
        }
        let n = self.units.len().min(buf.len());
        for (dst, u) in buf[..n].iter_mut().zip(&self.units[..n]) {
            *dst = u.health;
        }
        n
    }

    pub(super) fn flush_heal_batch(&mut self) {
        if self.upgrades.wants(EVT_HEAL_BATCH) && !self.upgrade_heal_log.is_empty() {
            let heals = std::mem::take(&mut self.upgrade_heal_log);
            upgrades::dispatch(self, &UpgradeEvent::HealBatch { heals });
        } else {
            self.upgrade_heal_log.clear();
        }
    }

    fn drain_minion_deaths(
        &mut self,
        bomb_first: bool,
        dead_bombs: u32,
        soul_hp: u16,
        dead_earth: bool,
        dead_air: u32,
        result: &mut passives::PassiveDamage,
    ) -> usize {
        if bomb_first {
            if self.outcome == Outcome::Ongoing {
                result.merge(self.explode_bombs(dead_bombs));
            }
            if self.outcome == Outcome::Ongoing {
                result.merge(self.soul_death_damage(soul_hp));
            }
        } else {
            result.merge(self.soul_death_damage(soul_hp));
            if self.outcome == Outcome::Ongoing {
                result.merge(self.explode_bombs(dead_bombs));
            }
        }
        if self.outcome == Outcome::Ongoing && dead_earth {
            result.astral_deaths += u16::from(self.update_earth_health());
        }
        self.check_outcome();
        if self.outcome == Outcome::Ongoing && dead_air != 0 {
            let before = self.living_champions();
            self.explode_air_minions(dead_air);
            let deaths = (before & !self.living_champions()).count_ones() as usize;
            self.resolve_champion_rebirth(true);
            self.check_outcome();
            deaths
        } else {
            0
        }
    }

    pub(super) fn engine_modifier_mask(&self) -> [u128; 5] {
        if !self.upgrades.wants(EVT_MODIFIER_CHANGE) {
            return [0; 5];
        }
        let mut masks = [0u128; 5];
        for (i, u) in self.units.iter().enumerate().take(128) {
            if u.health == 0 {
                continue;
            }
            let bit = 1u128 << i;
            for (slot, flag) in [u.fatigue, u.poison, u.curse, u.confuse, u.protect]
                .into_iter()
                .enumerate()
            {
                if flag {
                    masks[slot] |= bit;
                }
            }
        }
        masks
    }

    pub(super) fn emit_modifier_changes(&mut self, before: [u128; 5]) {
        if !self.upgrades.wants(EVT_MODIFIER_CHANGE) {
            return;
        }
        let after = self.engine_modifier_mask();
        let mods = [
            upgrades::Modifier::Fatigue,
            upgrades::Modifier::Poison,
            upgrades::Modifier::Curse,
            upgrades::Modifier::Confuse,
            upgrades::Modifier::Protect,
        ];
        let emit = |this: &mut Self,
                    mut mask: u128,
                    m: upgrades::Modifier,
                    v: i16,
                    src: Option<usize>,
                    mark_slot: Option<usize>| {
            while mask != 0 {
                let unit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(s) = mark_slot {
                    if v > 0 {
                        this.engine_modifier_dispatched[s] &= !(1u128 << unit);
                    } else {
                        this.engine_modifier_dispatched[s] |= 1u128 << unit;
                        if unit < this.units.len() {
                            this.units[unit].protect = false;
                        }
                    }
                }
                upgrades::dispatch(
                    this,
                    &UpgradeEvent::ModifierChange {
                        unit,
                        modifier: m,
                        value: v,
                        source: src,
                    },
                );
            }
        };
        emit(self, after[4] & !before[4], mods[4], 1, None, Some(4));
        let src = Self::damage_source_actor(self.damage_cause);
        emit(
            self,
            (before[4] & !after[4]) & !self.engine_modifier_dispatched[4],
            mods[4],
            -1,
            src,
            Some(4),
        );
        for (f, m) in mods[..4].iter().copied().enumerate() {
            let ch = (before[f] ^ after[f]) & !self.engine_modifier_dispatched[f];
            emit(self, ch & after[f], m, 1, None, None);
            emit(self, ch & !after[f], m, -1, None, None);
            self.engine_modifier_dispatched[f] = 0;
        }
    }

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
        let (mut astrals, mut par) = (0, 0);
        for unit in self.units[PARTY_SIZE..]
            .iter()
            .filter(|u| u.job.is_astral())
        {
            let job_par = unit.job.astral_par();
            astrals += 6 * u16::from(job_par != 0);
            par += job_par;
        }
        let survivors = self.units[..PARTY_SIZE]
            .iter()
            .filter(|u| u.health > 0)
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

    pub(in crate::legend) fn basic_skill(&self, actor: usize) -> BasicSkill {
        upgrades::basic_skill(self, actor)
    }

    pub(in crate::legend) fn units_mut(&mut self) -> &mut InlineUnits {
        &mut self.units
    }

    pub(in crate::legend) fn upgrade_damage(
        &mut self,
        index: usize,
        amount: u16,
        piercing: bool,
    ) -> u16 {
        let prev = std::mem::replace(&mut self.damage_cause, DamageSource::Upgrade);
        let dealt = self.apply_damage(index, amount, piercing);
        self.damage_cause = prev;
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

    pub(in crate::legend) fn upgrade_apply_event_damage(
        &mut self,
        targets: Vec<(usize, u16)>,
        piercing: bool,
    ) -> u16 {
        let prev = std::mem::replace(&mut self.damage_cause, DamageSource::Upgrade);
        let deaths = self.apply_event_damage(targets, piercing).0.astral_deaths;
        self.damage_cause = prev;
        deaths
    }

    pub(in crate::legend) fn upgrade_apply_modifier(
        &mut self,
        index: usize,
        modifier: upgrades::Modifier,
        value: i16,
    ) {
        use upgrades::Modifier as M;
        if let Some(flag) = match modifier {
            M::Fatigue => Some(0),
            M::Poison => Some(1),
            M::Curse => Some(2),
            M::Confuse => Some(3),
            _ => None,
        } && index < 128
        {
            self.engine_modifier_dispatched[flag] |= 1u128 << index;
        }
        let unit = &mut self.units[index];
        let pos = value > 0;
        let adj = |field: &mut u16| {
            *field = if pos {
                field.saturating_add(value as u16).min(999)
            } else {
                field.saturating_sub(value.unsigned_abs())
            };
        };
        match modifier {
            M::Revenge => adj(&mut unit.revenge),
            M::Mark => adj(&mut unit.mark),
            M::Haste => adj(&mut unit.haste),
            M::SpeedUp => adj(&mut unit.speed_up),
            M::DamageUp => adj(&mut unit.damage_up),
            M::DamageDown => adj(&mut unit.damage_down),
            M::Protect => unit.protect = pos,
            M::Fatigue => unit.fatigue = pos,
            M::Poison => unit.poison = pos,
            M::Curse => unit.curse = pos,
            M::Confuse => unit.confuse = pos,
            M::Rebirth => unit.rebirth = pos,
            M::Activated => unit.activated = pos,
            M::Lunge => unit.lunge = pos,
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
        if depth < 7 && !units.is_empty() && self.upgrades.wants(upgrades::EVT_MODIFIER_BATCH) {
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChangeBatch {
                    units: units.to_vec(),
                    source: None,
                },
            );
        }
    }

    pub(in crate::legend) fn upgrade_template_gain(&self, base: u16) -> u16 {
        if base == 0 {
            0
        } else {
            (i32::from(base) + i32::from(self.player_template_bonus)).max(0) as u16
        }
    }

    pub(in crate::legend) fn take_scroll_cast_requests(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.scroll_cast_requests)
    }

    pub(in crate::legend) fn take_upgrade_scrolls(&mut self) -> Vec<&'static str> {
        std::mem::take(&mut self.upgrade_scrolls)
    }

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
        let cause = self.damage_cause;
        let source = Self::damage_source_actor(cause);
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
                self.engine_modifier_dispatched[4] |= 1u128 << index;
            }
            upgrades::dispatch(
                self,
                &UpgradeEvent::ModifierChange {
                    unit: index,
                    modifier: upgrades::Modifier::Protect,
                    value: -1,
                    source: Self::damage_source_actor(self.damage_cause),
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
        if revived > 0 && self.passives.has(P_SHIBBOLETH) && self.units[1].health != 0 {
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

    pub(in crate::legend) fn occupancy(&self) -> u32 {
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
        let shifted = swaps
            .iter()
            .filter_map(|&(i, _)| self.units.get(i))
            .fold(0u32, |m, u| m | (1 << u.tile));
        let mods_before = self.engine_modifier_mask();
        let want_skill_events = self
            .upgrades
            .wants(EVT_SKILL_EXECUTION | EVT_MINION_AGGREGATE);
        let mut health_before_buf = [0u16; 64];
        let health_before_len = self.snapshot_health(want_skill_events, &mut health_before_buf);
        let mut execution_area = 0;
        let mut secondary_damage = [0; TILE_COUNT];
        let mut followup_wave = false;
        let mut steal_targets = 0;
        let mut stealer = actor;
        let mut stolen_health = 0;
        let mut sanctuary_allies = 0;
        let mut soul_channel_after_execution = 0;
        let mut damage_piercing = false;
        let mut damage = [0u16; TILE_COUNT];
        let (neighbors, rays, occ) = (
            self.board.neighbors[destination],
            self.board.rays[destination],
            self.occupancy(),
        );
        let simple = match skill {
            ShiftSkill::Esoterica
            | ShiftSkill::OpenTheGate
            | ShiftSkill::BloodRite
            | ShiftSkill::Flagellation => Some((rays, 2)),
            ShiftSkill::RazorWing | ShiftSkill::Transfigure | ShiftSkill::CircleOfLife => {
                Some((rays & occ, 3))
            }
            ShiftSkill::Siphon | ShiftSkill::Stalk => Some((neighbors, 2)),
            ShiftSkill::FlashOfTalons => Some((neighbors & occ, 1)),
            ShiftSkill::ManaRift => Some((
                neighbors & occ,
                last_scroll.map_or(0, super::camp::scroll_power),
            )),
            ShiftSkill::Reincarnate => Some((shifted & occ, 1)),
            ShiftSkill::SleightOfHand | ShiftSkill::InvitationBeyond | ShiftSkill::Bloodlust => {
                Some((shifted, 2))
            }
            ShiftSkill::Lightspeed => Some((neighbors, u16::from(path.len))),
            ShiftSkill::ReversePolarity => Some((
                neighbors,
                u16::from(self.board.distance[usize::from(start)][destination]),
            )),
            ShiftSkill::Earthshaker => Some((shifted, u16::from(path.len))),
            ShiftSkill::Epiphany => Some((
                shifted,
                party.as_deref().map_or(0, |p| {
                    p.scrolls().iter().filter(|s| s.is_none()).count() as u16
                }),
            )),
            ShiftSkill::BurningDevotion => Some((rays | (1 << destination), 3)),
            ShiftSkill::SolarBlade => Some((neighbors, self.equipped_upgrades)),
            ShiftSkill::PlaneShift => Some((
                rays,
                4u16.saturating_sub((neighbors & occ).count_ones() as u16),
            )),
            ShiftSkill::Judgement => {
                let targets = neighbors & occ;
                judgement_revenge = targets.count_ones() as u16;
                Some((targets, 2))
            }
            ShiftSkill::AberrantGrowth => {
                let targets = neighbors & occ;
                if targets != 0 {
                    let u = self.units[actor];
                    let amt = 5.min(u.max_health() - u.health);
                    self.heal_living(actor, 5);
                    Some((targets, amt))
                } else {
                    None
                }
            }
            ShiftSkill::CombatStudy | ShiftSkill::Breakthrough => {
                let targets = neighbors & occ;
                if skill == ShiftSkill::CombatStudy
                    && self
                        .units
                        .iter()
                        .filter(|u| {
                            u.health != 0 && u.job.is_astral() && targets & (1 << u.tile) != 0
                        })
                        .count()
                        >= 2
                {
                    study_power = 3;
                }
                let amt = if skill == ShiftSkill::CombatStudy {
                    2
                } else {
                    party
                        .as_deref()
                        .into_iter()
                        .flat_map(|p| p.scrolls().iter().flatten())
                        .map(|&id| super::camp::scroll_power(id))
                        .max()
                        .unwrap_or(0)
                };
                Some((targets, amt))
            }
            ShiftSkill::BlindingLight => {
                for u in &self.units[..PARTY_SIZE] {
                    if u.health != 0 {
                        blinding_allies |= neighbors & (1 << u.tile);
                    }
                }
                Some((
                    neighbors & !blinding_allies,
                    3 + blinding_allies.count_ones() as u16,
                ))
            }
            _ => None,
        };
        if let Some((mask, amt)) = simple {
            for tile in BitIndexes(mask) {
                damage[tile] = amt;
            }
        } else {
            match skill {
                ShiftSkill::Basic(basic) => {
                    let (d, piercing) =
                        self.basic_skill_damage(basic, actor, start, destination, path, &swaps);
                    damage_piercing = piercing;
                    damage = d;
                }
                ShiftSkill::Duplicate => {
                    for i in 0..self.units.len() {
                        if rays & (1 << self.units[i].tile) != 0 {
                            self.heal_living(i, 2);
                        }
                    }
                }
                ShiftSkill::Equalize => {
                    let mut targets = swaps
                        .iter()
                        .filter_map(|&(i, _)| (i < self.units.len()).then_some(i));
                    if let Some(donor) = targets.next() {
                        steal_targets = 1 << self.units[donor].tile;
                        stealer = targets.next_back().unwrap_or(actor);
                    }
                }
                ShiftSkill::Totality => {
                    for u in self
                        .units
                        .iter()
                        .filter(|u| u.health != 0 && rays & (1 << u.tile) != 0)
                    {
                        if u.health >= self.units[actor].health {
                            steal_targets |= 1 << u.tile;
                        } else {
                            secondary_damage[usize::from(u.tile)] = 3;
                        }
                    }
                    followup_wave = true;
                }
                ShiftSkill::Sanctuary | ShiftSkill::IronBody => {
                    for (index, u) in self.units.iter().enumerate().filter(|(_, u)| u.health != 0) {
                        if neighbors & (1 << u.tile) != 0 {
                            if skill == ShiftSkill::IronBody {
                                damage[usize::from(u.tile)] = 2;
                            } else if index < PARTY_SIZE {
                                sanctuary_allies |= 1 << index;
                            } else {
                                damage[usize::from(u.tile)] = 3;
                            }
                        }
                        if skill == ShiftSkill::IronBody
                            && u.job.is_astral()
                            && destroyed_obstacles != 0
                        {
                            secondary_damage[usize::from(u.tile)] = 2 * destroyed_obstacles;
                        }
                    }
                    if skill == ShiftSkill::IronBody {
                        followup_wave = secondary_damage.iter().any(|&a| a != 0);
                        if followup_wave || damage.iter().any(|&a| a != 0) {
                            self.units[actor].protect = true;
                        }
                    }
                }
                ShiftSkill::Motherlode | ShiftSkill::Terraform | ShiftSkill::Nothingness => {
                    if skill == ShiftSkill::Terraform {
                        let free = !(occ | self.blocked);
                        for tile in std::iter::once(start)
                            .chain(path.steps[..usize::from(path.len)].iter().copied())
                        {
                            if free & (1 << tile) != 0 {
                                self.spawn(Job::BombMinion, tile, 2);
                            }
                        }
                    } else if skill == ShiftSkill::Nothingness {
                        soul_channel_after_execution = (neighbors & !occ).count_ones() as u16;
                    }
                    for u in self.units.iter().filter(|u| u.health != 0) {
                        let exec = match skill {
                            ShiftSkill::Motherlode => {
                                u.job.is_minion()
                                    && u.job != Job::BombMinion
                                    && rays & (1 << u.tile) != 0
                            }
                            ShiftSkill::Terraform => u.job == Job::BombMinion,
                            _ => u.job == Job::SoulMinion,
                        };
                        if exec {
                            execution_area |= 1 << u.tile;
                        }
                    }
                }
                ShiftSkill::CullTheWeak | ShiftSkill::DeathsEcho | ShiftSkill::Gauntlet => {
                    if skill == ShiftSkill::Gauntlet {
                        let hp: u32 = self
                            .units
                            .iter()
                            .filter(|u| u.health != 0 && neighbors & (1 << u.tile) != 0)
                            .map(|u| u32::from(u.health))
                            .sum();
                        if hp != 0 && hp < u32::from(self.units[actor].health) {
                            execution_area = neighbors;
                            secondary_damage[destination] = self.units[actor].health / 2;
                        }
                    } else {
                        let area = if skill == ShiftSkill::CullTheWeak {
                            rays
                        } else {
                            shifted
                        };
                        execution_area = self
                            .units
                            .iter()
                            .filter(|u| u.job.is_minion() && u.health != 0)
                            .fold(0, |t, u| t | (area & (1 << u.tile)));
                        if skill == ShiftSkill::DeathsEcho && execution_area != 0 {
                            let amt = execution_area.count_ones() as u16;
                            for u in self
                                .units
                                .iter()
                                .filter(|u| u.job.is_astral() && u.health != 0)
                            {
                                secondary_damage[usize::from(u.tile)] = amt;
                            }
                        }
                    }
                    followup_wave = secondary_damage.iter().any(|&a| a != 0);
                }
                ShiftSkill::ConsecrateSelf | ShiftSkill::PredatorRush => {
                    for &(i, _) in &swaps {
                        if let Some(u) = self.units.get_mut(i) {
                            if skill == ShiftSkill::PredatorRush && i >= PARTY_SIZE {
                                add_cap(&mut u.mark, 2);
                            }
                            damage[usize::from(u.tile)] = 1;
                        }
                    }
                }
                ShiftSkill::Sharpen => {
                    for u in &mut self.units[PARTY_SIZE..] {
                        if u.health != 0 && rays & (1 << u.tile) != 0 {
                            add_cap(&mut u.mark, 2);
                        }
                    }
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
                | ShiftSkill::VerdantBlitz => {
                    damage = self.contextual_summon_damage(skill, destination, &swaps);
                }
                ShiftSkill::HeavensSpear => {
                    let max_hp = self
                        .units
                        .iter()
                        .filter(|u| u.health != 0 && rays & (1 << u.tile) != 0)
                        .map(|u| u.health)
                        .max()
                        .unwrap_or(0);
                    for u in self
                        .units
                        .iter()
                        .filter(|u| u.health != 0 && rays & (1 << u.tile) != 0)
                    {
                        damage[usize::from(u.tile)] = 1 + 5 * u16::from(u.health == max_hp);
                    }
                }
                ShiftSkill::HopesReturn => {
                    let amt = if self.units[actor].health <= 4 { 6 } else { 3 };
                    for u in &self.units[PARTY_SIZE..] {
                        if rays & (1 << u.tile) != 0 {
                            damage[usize::from(u.tile)] = amt;
                        }
                    }
                }
                ShiftSkill::MercyAndFury | ShiftSkill::WonderGuard => {
                    for &(i, _) in &swaps {
                        if i != usize::MAX && i >= PARTY_SIZE {
                            damage[usize::from(self.units[i].tile)] = 3;
                        }
                    }
                }
                ShiftSkill::Pursuit => {
                    if let Some(&(i, _)) = swaps
                        .iter()
                        .find(|&&(i, _)| i != usize::MAX && i >= PARTY_SIZE)
                    {
                        add_cap(&mut self.units[i].mark, 2);
                    }
                }
                ShiftSkill::ClusterBomb => {
                    for t in BitIndexes(neighbors & !(occ | self.blocked)) {
                        self.spawn(Job::BombMinion, t as u8, 2);
                    }
                }
                ShiftSkill::Rescue => {
                    for u in &mut self.units[..PARTY_SIZE] {
                        if u.health != 0 && neighbors & (1 << u.tile) != 0 {
                            u.protect = true;
                        }
                    }
                }
                ShiftSkill::SacredFlame => {
                    let occ_steps = swaps.iter().filter(|(i, _)| *i != usize::MAX).count() as u16;
                    add_cap(
                        &mut self.units[actor].revenge,
                        u16::from(path.len) - occ_steps,
                    );
                }
                _ => {}
            }
        }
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
                    stolen_health +=
                        self.apply_steal(i, if skill == ShiftSkill::Equalize { 4 } else { 3 });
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
            let (adj, mut stolen, mut slimes) = (self.board.neighbors[destination], 0, 0);
            for i in PARTY_SIZE..initial_unit_count {
                let u = self.units[i];
                if u.health == 0 || !u.job.is_astral() || adj & (1 << u.tile) == 0 {
                    continue;
                }
                stolen += self.apply_steal(i, 2);
                if self.units[i].health == 0 {
                    astral_deaths += 1;
                    if u.rebirth {
                        self.revive(i);
                    } else if u.job == Job::Ooze {
                        slimes |= 1 << u.tile;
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
            add_cap(&mut self.units[actor].revenge, judgement_revenge);
        }
        if blinding_allies != 0 {
            for u in &mut self.units[..PARTY_SIZE] {
                if u.health != 0 && blinding_allies & (1 << u.tile) != 0 {
                    u.protect = true;
                }
            }
        }
        match skill {
            ShiftSkill::BornAgain => {
                for c in &mut self.units[..PARTY_SIZE] {
                    if c.health != 0 && rays & (1 << c.tile) != 0 {
                        c.rebirth = true;
                        c.health = 0;
                        champion_deaths += 1;
                    }
                }
                self.resolve_champion_rebirth(true);
                for c in &mut self.units[..PARTY_SIZE] {
                    if c.health != 0 && rays & (1 << c.tile) != 0 {
                        c.clear_death_modifiers();
                        c.health = 1;
                        c.protect = true;
                    }
                }
            }
            ShiftSkill::HopesReturn if astral_deaths != 0 => {
                for c in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    c.protect = true;
                }
            }
            ShiftSkill::MomentOfPeace => self.units[actor].protect = true,
            ShiftSkill::Bloodlust => {
                self.heal_living(actor, u16::from(path.len));
                self.gain_skill_speed(actor);
            }
            ShiftSkill::Sharpen => self.gain_skill_speed(actor),
            ShiftSkill::Stalk | ShiftSkill::RazorWing => {
                for (i, u) in self.units.iter_mut().enumerate().skip(PARTY_SIZE) {
                    if u.health != 0 && damage[usize::from(u.tile)] != 0 {
                        let added = if skill == ShiftSkill::Stalk {
                            1 + 2 * u16::from(swaps.iter().any(|&(idx, _)| idx == i))
                        } else {
                            direct_deaths
                        };
                        add_cap(&mut u.mark, added);
                    }
                }
            }
            ShiftSkill::Martyrdom => {
                let u = &mut self.units[actor];
                u.rebirth = true;
                let missing = u.max_health() - u.health;
                add_cap(&mut u.revenge, missing);
            }
            ShiftSkill::ConsecrateSelf if self.units[actor].health != 0 => {
                add_cap(&mut self.units[actor].revenge, skill_damage);
            }
            ShiftSkill::Geomancy => self.destroy_obstacles(rays & self.blocked),
            ShiftSkill::BurningDevotion if self.units[actor].health != 0 => {
                let u = &mut self.units[actor];
                u.protect = true;
                add_cap(&mut u.revenge, 3);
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
                self.pending_skill_scrolls = (1, if self.turn >= 3 { 5 } else { 1 })
            }
            ShiftSkill::CombatStudy => self.pending_skill_scrolls = (1, study_power),
            ShiftSkill::Breakthrough if astral_deaths != 0 => self.pending_skill_scrolls = (1, 3),
            ShiftSkill::Transfigure => channel_health = direct_deaths,
            ShiftSkill::InvitationBeyond => {
                channel_health = u16::from(path.len)
                    - swaps.iter().filter(|&&(i, _)| i != usize::MAX).count() as u16;
            }
            ShiftSkill::VoidLink => {
                let c = self.units[actor];
                channel_health = c.max_health() - c.health;
            }
            ShiftSkill::Motherlode => {
                for tile in BitIndexes(rays & !(self.occupancy() | self.blocked)) {
                    self.spawn(Job::BombMinion, tile as u8, 2);
                }
            }
            ShiftSkill::Nothingness => channel_health = soul_channel_after_execution,
            ShiftSkill::Sanctuary if sanctuary_allies != 0 => {
                self.units[actor].protect = true;
                let c = self.units[actor];
                for i in BitIndexes(sanctuary_allies) {
                    let a = &mut self.units[i];
                    if a.health == 0 {
                        continue;
                    }
                    a.protect = true;
                    a.rebirth |= c.rebirth;
                    add_cap(&mut a.revenge, c.revenge);
                    add_cap(&mut a.haste, c.haste);
                    add_cap(&mut a.speed_up, c.speed_up);
                    add_cap(&mut a.damage_up, c.damage_up);
                    let gain = c.health_up.min(999 - a.health_up);
                    a.health_up += gain;
                    a.max_health += gain;
                    a.health += gain;
                }
            }
            ShiftSkill::CullTheWeak => {
                for i in 0..PARTY_SIZE {
                    self.heal_living(i, executed_target_count);
                }
                self.extra_xp += 5 * u32::from(executed_target_count);
            }
            ShiftSkill::Glide if self.units[actor].health != 0 => {
                let gain = self.upgrade_template_gain(1);
                add_cap(&mut self.units[actor].haste, gain);
            }
            ShiftSkill::PerfectForm | ShiftSkill::Lightspeed if self.units[actor].health != 0 => {
                let gain = self.upgrade_template_gain(1);
                add_cap(&mut self.units[actor].speed_up, gain);
            }
            ShiftSkill::MercyAndFury => {
                self.units[actor].protect = true;
                for &(i, _) in &swaps {
                    if i < PARTY_SIZE && self.units[i].health != 0 {
                        self.units[i].protect = true;
                    }
                }
            }
            ShiftSkill::ValiantDive => {
                let ts = || swaps.iter().map(|&(i, _)| i).filter(|&i| i < PARTY_SIZE);
                let lo = ts().map(|i| self.units[i].health).min();
                for i in ts() {
                    if Some(self.units[i].health) == lo && self.units[i].health != 0 {
                        self.units[i].protect = true;
                    }
                }
            }
            ShiftSkill::WonderGuard => {
                if self.units[actor].health != 0 {
                    self.units[actor].protect = true;
                }
                let gain = self.upgrade_template_gain(1);
                for c in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    add_cap(&mut c.haste, gain);
                }
            }
            _ => {}
        }
        if self.outcome == Outcome::Ongoing && channel_health != 0 {
            self.channel_soul(channel_health);
            if skill == ShiftSkill::Transfigure
                && let Some(soul) = self.living_soul()
            {
                add_cap(&mut self.units[soul].mark, channel_health);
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
            self.summons
                .mark_used(slot, selected, self.units[actor].summons_repeatable);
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
        for is_poison in [false, true] {
            let active = self.units[actor].health != 0
                && std::mem::take(if is_poison {
                    &mut self.units[actor].poison
                } else {
                    &mut self.units[actor].confuse
                });
            if active {
                let prev = self.damage_cause;
                if is_poison {
                    self.damage_cause = DamageSource::Modifier;
                }
                let amt = if is_poison {
                    u16::from(path.len)
                } else {
                    damaged_tiles.count_ones() as u16
                };
                dealt_damage |= self.damage(actor, amt) > 0;
                self.damage_cause = prev;
                champion_deaths += usize::from(self.units[actor].health == 0);
                self.resolve_champion_rebirth(true);
                self.check_outcome();
            }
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
        if (self.enemy_flags & EF_SKILL_ENEMY) != 0 {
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
                            && self.board.neighbors[unit.tile as usize] & (1 << actor_tile)
                                != 0 =>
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
        }
        self.emit_modifier_changes(mods_before);
        self.flush_heal_batch();
        if want_skill_events {
            let dead_units: Vec<usize> = self
                .units
                .iter()
                .enumerate()
                .filter(|&(i, u)| {
                    u.health == 0 && (i >= health_before_len || health_before_buf[i] != 0)
                })
                .map(|(i, _)| i)
                .collect();
            if self.upgrades.wants(EVT_SKILL_EXECUTION) {
                let damaged: Vec<usize> = (0..health_before_len)
                    .filter(|&i| self.units[i].health < health_before_buf[i])
                    .collect();
                let friendly_fire = damaged
                    .iter()
                    .copied()
                    .filter(|&i| i < PARTY_SIZE)
                    .collect();
                let astral_deaths = dead_units
                    .iter()
                    .filter(|&&i| self.units[i].job.is_astral())
                    .count() as u16;
                let minion_deaths = dead_units
                    .iter()
                    .filter(|&&i| self.units[i].job.is_minion())
                    .count() as u16;
                let moved = swaps
                    .iter()
                    .filter_map(|&(i, _)| (i != usize::MAX).then_some(i))
                    .collect();
                let skill_kind = match skill {
                    ShiftSkill::Basic(b) => upgrades::SkillKind::Basic(b),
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
        // Dreamcatcher resets the selected summon, even when it copied another skill.
        if let Some(slot) = summon_slot
            && self.units[actor].health != 0
            && self.units[actor].summons_repeatable
            && !selected.is_free()
        {
            self.summons.clear_turn_usage_slot(slot);
        }
    }

    fn wurm_obstacles(&mut self, actor_tile: u8) {
        let templates = self.board.blocked.count_ones();
        if templates == 0 {
            return;
        }
        let occupied = self.occupancy();
        let free = ((1 << TILE_COUNT) - 1) & !(occupied | self.blocked);
        let mut single = 0u32;
        let mut buckets = [[(0usize, 0u32); TILE_COUNT]; 2];
        let mut lens = [0usize; 2];
        for tile in BitIndexes(free) {
            let n = self.board.neighbors[tile];
            let deg = (n & !self.blocked).count_ones();
            if deg == 1 {
                single |= 1 << tile;
            } else if deg == 2 || deg == 3 {
                let b = (deg - 2) as usize;
                buckets[b][lens[b]] = (tile, (n & free).count_ones());
                lens[b] += 1;
            }
        }
        for b in 0..2 {
            buckets[b][..lens[b]].sort_by_key(|&(_, f)| std::cmp::Reverse(f));
        }
        let mut two_or_three = buckets[0][..lens[0]]
            .iter()
            .chain(&buckets[1][..lens[1]])
            .map(|&(t, _)| t);
        let mut accepted = 0u32;
        while accepted.count_ones() < 2 {
            let tile = if single != 0 {
                let i = self.rng.next() % single.count_ones();
                let tile = BitIndexes(single).nth(i as usize).unwrap();
                single &= !(1 << tile);
                tile
            } else if let Some(tile) = two_or_three.next() {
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
            self.blocked = (self.blocked & !(1 << actor_tile)) | accepted;
            if templates > 1 {
                for _ in BitIndexes(accepted) {
                    self.rng.bounded(templates);
                }
            }
        }
    }

    #[inline]
    fn apply_basilisk_poison(&mut self) {
        if (self.enemy_flags & EF_BASILISK) == 0 {
            return;
        }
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

    pub(in crate::legend) fn spawn(&mut self, job: Job, tile: u8, hp: u16) -> usize {
        self.enemy_flags |= job.enemy_flag();
        let unit = LegendUnit::new(job, tile, hp);
        let index = if job.is_minion()
            && let Some(i) = self
                .units
                .iter()
                .position(|u| u.job == job && u.health == 0)
        {
            self.units[i] = unit;
            i
        } else {
            self.units.push(unit);
            self.units.len() - 1
        };
        if index < 128 {
            self.engine_modifier_dispatched[4] &= !(1u128 << index);
        }
        if !self.upgrades.is_empty() {
            upgrades::dispatch(self, &UpgradeEvent::EnemySpawn { unit: index });
        }
        index
    }

    pub(super) fn set_live_waves(&mut self, row: &[i32]) -> bool {
        if row.len() != 10 || !(0..=8).contains(&row[0]) || row[1] < 0 {
            return false;
        }
        let (count, rotation, codes) = (row[0], row[1], &row[2..]);
        let n = count as usize;
        if codes[n..].iter().any(|&code| code != 0) || (rotation != 0 && n != 3) {
            return false;
        }
        if n == 0 {
            return true; // Absent extension; keep the legacy header.
        }
        let mut jobs = [Job::FireMinion; 8];
        for (dst, &code) in jobs.iter_mut().zip(&codes[..n]) {
            let Some(job) = u8::try_from(code).ok().and_then(job_from_code) else {
                return false;
            };
            if !job.is_minion() || matches!(job, Job::SoulMinion | Job::BombMinion) {
                return false;
            }
            *dst = job;
        }
        self.minion_job = Some(jobs[0]);
        self.minions_per_turn = count as u8 + u8::from(rotation != 0);
        self.units.live_wave = Some(LiveWave {
            jobs,
            count: count as u8,
            rotation: rotation as u32,
        });
        true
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
        let mut earth = minion_job == Job::EarthMinion;
        for slot in 0..self.minions_per_turn {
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
            let minion_job = self.units.live_wave.map_or(minion_job, |w| w.job(slot, self.turn));
            earth |= minion_job == Job::EarthMinion;
            let hp = if minion_job == Job::EarthMinion { 3 } else { 2 };
            wave[wave_len] = self.spawn(minion_job, tile, hp);
            wave_len += 1;
            occupied |= 1 << tile;
            let new_tile = usize::from(tile);
            for t in BitIndexes(all_tiles & !(occupied | self.blocked)) {
                dist_sum[t] += u16::from(self.board.distance[t][new_tile]);
            }
        }
        if earth {
            self.update_earth_health();
        }
        if wave_len != 0 {
            if (self.enemy_flags & EF_GOLEM_TREANT) != 0 {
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

    fn pick_highest_champion(&mut self) -> Option<usize> {
        let hi = self.units[..PARTY_SIZE].iter().map(|u| u.health).max()?;
        if hi == 0 {
            return None;
        }
        let targets = self.units[..PARTY_SIZE]
            .iter()
            .enumerate()
            .fold(0, |m, (i, u)| m | (u32::from(u.health == hi) << i));
        self.pick_tile(targets).map(usize::from)
    }

    fn start_turn(&mut self) {
        self.turn += 1;
        for memory in &mut self.upgrade_memory {
            memory.turn_flags = 0;
        }
        let mods_before = self.engine_modifier_mask();
        self.recent_movers.fill(None);
        self.summons.reset_turn_usage();
        self.global_rng.next();
        let champion_count = self.units[..PARTY_SIZE]
            .iter()
            .filter(|u| u.health != 0)
            .count();
        let mut pre_spawn = false;
        for u in self.units.iter_mut().filter(|u| u.health != 0) {
            u.activated = false;
            u.damage_down = 0;
            match u.job {
                Job::Imp => {
                    add_cap(&mut u.revenge, 2);
                    pre_spawn = true;
                }
                Job::Zombie if self.turn == 1 => u.rebirth = true,
                Job::Dwarf if champion_count > 1 => {
                    u.protect = true;
                    pre_spawn = true;
                }
                _ => {}
            }
        }
        if (self.enemy_flags & EF_SIREN) != 0
            && self
                .units
                .iter()
                .any(|u| u.job == Job::Siren && u.health != 0)
            && let Some(t) = self.pick_highest_champion()
        {
            self.units[t].confuse = true;
            pre_spawn = true;
        }
        if pre_spawn {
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
        for u in self.units.iter_mut().filter(|u| u.health != 0) {
            u.used = false;
        }
        if self.minion_job.is_none() {
            self.lich_wave();
        } else {
            self.spawn_minion_wave_inline();
        }
        self.emit_modifier_changes(mods_before);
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
        if let Some(wave) = self.units.live_wave {
            for i in 0..usize::from(wave.count) {
                if !wave.jobs[..i].contains(&wave.jobs[i]) {
                    self.pre_astral_minions(wave.jobs[i]);
                }
            }
        } else if let Some(job) = self.minion_job {
            self.pre_astral_minions(job);
        }
    }

    fn pre_astral_minions(&mut self, job: Job) {
        match job {
            Job::DarkMinion => {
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
            Job::AirMinion => {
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
            Job::LightMinion => {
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
                    if unit.job == Job::Ogre
                        && let Some(target) = self.pick_highest_champion()
                    {
                        self.damage(target, damage);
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
pub(super) mod frame_check {
    use super::*;
    use crate::legend::{
        LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LegendCampaign, legend_champions,
    };
    use serde_json::{Value, json};

    #[derive(Clone, Copy)]
    pub(super) enum ExtraFmt {
        Plain,
        Bomb,
        NonMinion,
        Full,
    }

    pub(in crate::legend) fn draft_campaign(
        seed: u64,
        roster: [&str; 3],
        leader: u16,
    ) -> LegendCampaign {
        let mut game = LegendCampaign::full_unlock(seed);
        for id in roster {
            let idx = legend_champions().iter().position(|c| c.id == id).unwrap();
            game.step(LEGEND_PICK_CHAMPION + idx as u16).unwrap();
        }
        game.step(LEGEND_PICK_LEADER + leader).unwrap();
        game
    }

    pub(super) fn frame_parts(
        battle: &LegendBattle,
        roster_len: usize,
        fmt: ExtraFmt,
    ) -> (Value, Value) {
        let roster: Vec<_> = battle.units[..roster_len]
            .iter()
            .map(|u| {
                let [x, y] = battle.board.coords[usize::from(u.tile)];
                json!([x, y, u.health, u8::from(u.used)])
            })
            .collect();
        let mut extras: Vec<_> = battle.units[roster_len..]
            .iter()
            .filter(|u| u.health != 0)
            .map(|u| {
                let row = match fmt {
                    ExtraFmt::Plain => json!([u.tile, u.health]),
                    ExtraFmt::Bomb if u.job == Job::BombMinion => {
                        json!([u.tile, u.health, u.job.id()])
                    }
                    ExtraFmt::Bomb => json!([u.tile, u.health]),
                    ExtraFmt::NonMinion if u.job.is_minion() => json!([u.tile, u.health]),
                    ExtraFmt::NonMinion => json!([u.tile, u.health, u.job.id()]),
                    ExtraFmt::Full if u.job == Job::SoulMinion => {
                        json!([u.tile, u.health, u.job.id(), u.max_health()])
                    }
                    ExtraFmt::Full if u.job == Job::BombMinion || !u.job.is_minion() => {
                        json!([u.tile, u.health, u.job.id()])
                    }
                    ExtraFmt::Full => json!([u.tile, u.health]),
                };
                (u.tile, row)
            })
            .collect();
        extras.sort_unstable_by_key(|(tile, _)| *tile);
        let state = json!([
            battle.turn,
            battle.outcome as u8,
            battle.actions,
            battle.overkill,
            roster
        ]);
        (
            state,
            json!(extras.into_iter().map(|(_, r)| r).collect::<Vec<_>>()),
        )
    }

    pub(super) fn assert_frame(battle: &LegendBattle, frame: &Value, fmt: ExtraFmt, label: &str) {
        let roster_len = frame[4][4].as_array().unwrap().len();
        let (state, extras) = frame_parts(battle, roster_len, fmt);
        assert_eq!(state, frame[4], "state {label}");
        assert_eq!(extras, frame[5], "minions {label}");
        assert_eq!(json!(battle.blocked), frame[6], "obstacles {label}");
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
    fn live_wave_rotates_only_the_extra_and_preserves_order() {
        let mut b = battle_with_gargoyle();
        assert!(b.set_live_waves(&[3, 2, 39, 41, 40, 0, 0, 0, 0, 0]));
        for (turn, extra) in [(1, Job::EarthMinion), (2, Job::IceMinion), (3, Job::FireMinion)] {
            let mut copy = b.clone();
            copy.turn = turn;
            let wave = copy.spawn_minion_wave();
            let jobs: Vec<_> = wave.iter().map(|&i| copy.units[i].job).collect();
            assert_eq!(jobs, [Job::FireMinion, Job::EarthMinion, Job::IceMinion, extra]);
            assert_eq!(copy.units[wave[1]].health, 3);
            let earth = copy.units.iter().filter(|u| u.job == Job::EarthMinion && u.health > 0).count();
            assert!(copy.units.iter().filter(|u| u.job.is_astral() && u.health > 0)
                .all(|u| usize::from(u.earth_health) == earth));
        }
    }

    #[test]
    fn live_wave_validates_before_replacing_and_reacts_once_per_type() {
        let mut b = battle_with_gargoyle();
        assert!(b.set_live_waves(&[0; 10]));
        assert!(b.units.live_wave.is_none());
        assert!(b.set_live_waves(&[3, 0, 39, 42, 42, 0, 0, 0, 0, 0]));
        assert!(!b.set_live_waves(&[0; 9]));
        assert!(!b.set_live_waves(&[2, 1, 39, 40, 0, 0, 0, 0, 0, 0]));
        assert!(!b.set_live_waves(&[1, 0, 39, 40, 0, 0, 0, 0, 0, 0]));
        assert!(!b.set_live_waves(&[1, 0, 45, 0, 0, 0, 0, 0, 0, 0]));
        let wave = b.spawn_minion_wave();
        assert_eq!(wave.len(), 3);
        b.pre_astral_attack();
        for &i in &wave[1..] {
            assert_eq!((b.units[i].job, b.units[i].health), (Job::DarkMinion, 3));
        }
    }

    #[test]
    fn gargoyle_halves_non_piercing_damage_baseline() {
        let mut plain = battle_with_gargoyle();
        let i = plain
            .units()
            .iter()
            .position(|u| u.job == Job::Gargoyle)
            .unwrap();
        let hp = plain.units()[i].health;
        plain.apply_damage(i, 2, false);
        assert!(hp - plain.units()[i].health == 1 && plain.intercept_piercing.is_none());
    }

    #[test]
    fn battle_end_event_fires_once_before_settlement() {
        let mut b = battle_with_gargoyle();
        for u in b.units_mut().iter_mut().filter(|u| u.job.is_astral()) {
            u.health = 0;
        }
        b.check_outcome();
        assert!(b.outcome() == Outcome::Victory && b.battle_end_dispatched);
    }
    #[test]
    fn use_skill_falls_back_when_the_blocked_aware_path_disappears() {
        let mut b = battle_with_gargoyle();
        let start = b.units()[0].tile;
        let dest = b
            .units()
            .iter()
            .map(|u| u.tile)
            .find(|&t| t != start)
            .unwrap();
        b.blocked |= 1 << dest;
        let skill = ShiftSkill::Basic(b.basic_skill(0));
        b.use_skill(0, usize::from(dest), skill, None, None);
        assert_eq!(b.units()[0].tile, dest);
    }
}
