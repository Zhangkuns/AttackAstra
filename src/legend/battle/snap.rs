//! Fixed-layout snapshot of `LegendBattle` (Track A).
//!
//! Everything that can change a future decision is written: every `LegendUnit`
//! field, the turn/action counters, the blocked-tile mask, both PCG streams, the
//! result accumulation used by settlement, the passive bits, the summon slot
//! bookkeeping and the upgrade set. Byte offsets are constants so the Godot side
//! can write the same bytes (see `docs/mod-tutor/SNAPSHOT.md`).

use super::summon::snap as summons;
use super::upgrades::snap as upgrades;
use super::summon::ShiftSkill;
use super::{BattlePassives, InlineUnits, Job, LegendBattle, LegendUnit, PARTY_SIZE};
use crate::legend::snapshot::{
    IdTable, Interner, SnapshotError, get_i16, get_i32, get_option_tag, get_u16, get_u32, get_u64,
    get_u8, put_i16, put_i32, put_option_tag, put_u128, put_u16, put_u32, put_u64, put_u8,
};
use crate::legend::upgrades::{DamageSource, MAX_EQUIPPED_UPGRADES, UpgradeMemory};
use crate::rng::Pcg32;
use crate::{Outcome, TILE_COUNT};

/// Maximum units one battle can hold, and therefore the capacity this format
/// allocates.
///
/// **Live** units are bounded by the board: they occupy distinct tiles, so at
/// most `TILE_COUNT == 31` can be alive. The vector is longer than that, though:
/// a dead non-minion unit is never reused, so a battle that keeps spawning
/// Skeletons (the Lich boss) or Slimes (Ooze) grows the roster even as units die.
/// The engine's own modifier masks are 128 bits wide and `spawn` guards on
/// `index < 128`, so 128 is the bound the rest of the simulator already assumes.
/// `tests/legend_snapshot.rs` includes a regression test that walks the Lich boss
/// encounter and asserts its unit count stays well inside this capacity.
pub(in crate::legend) const UNIT_CAP: usize = 128;
/// Bytes per unit record; see [`unit_rows`] for the field map.
pub(in crate::legend) const UNIT_LEN: usize = 41;
/// Transient queued scrolls. The campaign drains these after every step, so a
/// snapshot taken between decisions always sees an empty queue.
pub(in crate::legend) const QUEUED_SCROLL_CAP: usize = 16;
/// Transient scroll-cast requests, likewise always empty between decisions.
pub(in crate::legend) const CAST_REQUEST_CAP: usize = 8;
/// Heal log entries pending dispatch, likewise always empty between decisions.
pub(in crate::legend) const HEAL_LOG_CAP: usize = 64;

mod off {
    use super::super::summon::snap as summons;
    use super::super::upgrades::snap as upgrades;
    use super::{CAST_REQUEST_CAP, HEAL_LOG_CAP, QUEUED_SCROLL_CAP, UNIT_CAP, UNIT_LEN};
    use crate::legend::upgrades::MAX_EQUIPPED_UPGRADES;

    pub(super) const SCENARIO: usize = 0;
    pub(super) const BLOCKED: usize = SCENARIO + 2;
    pub(super) const UNIT_COUNT: usize = BLOCKED + 4;
    pub(super) const UNITS: usize = UNIT_COUNT + 1;
    pub(super) const RNG: usize = UNITS + UNIT_CAP * UNIT_LEN;
    pub(super) const GLOBAL_RNG: usize = RNG + 8;
    pub(super) const MINION_JOB_TAG: usize = GLOBAL_RNG + 8;
    pub(super) const MINION_JOB: usize = MINION_JOB_TAG + 1;
    pub(super) const MINIONS_PER_TURN: usize = MINION_JOB + 1;
    pub(super) const TURN: usize = MINIONS_PER_TURN + 1;
    pub(super) const ACTIONS: usize = TURN + 4;
    pub(super) const OVERKILL: usize = ACTIONS + 4;
    pub(super) const MINIONS_KILLED: usize = OVERKILL + 4;
    pub(super) const EXTRA_XP: usize = MINIONS_KILLED + 2;
    pub(super) const LAST_SCROLL: usize = EXTRA_XP + 4;
    pub(super) const LAST_SCROLL_CODE: usize = LAST_SCROLL + 2;
    pub(super) const PENDING_SCROLLS: usize = LAST_SCROLL_CODE + 2;
    pub(super) const PENDING_SCROLL_POWER: usize = PENDING_SCROLLS + 2;
    pub(super) const EQUIPPED_UPGRADES: usize = PENDING_SCROLL_POWER + 4;
    pub(super) const OUTCOME: usize = EQUIPPED_UPGRADES + 2;
    pub(super) const ENEMY_FLAGS: usize = OUTCOME + 1;
    pub(super) const RECENT_MOVERS: usize = ENEMY_FLAGS + 1;
    pub(super) const MOVER_LEN: usize = 4;
    pub(super) const TURN_START_HEALTH: usize = RECENT_MOVERS + 3 * MOVER_LEN;
    pub(super) const PASSIVES: usize = TURN_START_HEALTH + 3 * 2;
    pub(super) const SUMMONS: usize = PASSIVES + 2;
    pub(super) const UPGRADES: usize = SUMMONS + summons::LEN;
    pub(super) const UPGRADE_EVENT_DEPTH: usize = UPGRADES + upgrades::LEN;
    pub(super) const UPGRADE_SCROLLS: usize = UPGRADE_EVENT_DEPTH + 1;
    pub(super) const UPGRADE_MEMORY: usize = UPGRADE_SCROLLS + 1 + QUEUED_SCROLL_CAP * 2;
    pub(super) const SCROLL_INVENTORY: usize = UPGRADE_MEMORY + MAX_EQUIPPED_UPGRADES * 8;
    pub(super) const BOMB_DAMAGE_BONUS: usize = SCROLL_INVENTORY + 4 * 2;
    pub(super) const DAMAGE_CAUSE: usize = BOMB_DAMAGE_BONUS + 2;
    pub(super) const DAMAGE_CAUSE_PAYLOAD: usize = DAMAGE_CAUSE + 1;
    pub(super) const PARTY_LEVEL: usize = DAMAGE_CAUSE_PAYLOAD + 2;
    pub(super) const UPGRADE_SCROLL_LEVELS: usize = PARTY_LEVEL + 1;
    pub(super) const UPGRADE_HEAL_LOG: usize = UPGRADE_SCROLL_LEVELS + 1 + QUEUED_SCROLL_CAP;
    pub(super) const INTERCEPT_TAG: usize = UPGRADE_HEAL_LOG + 1 + HEAL_LOG_CAP * 4;
    pub(super) const INTERCEPT_VALUE: usize = INTERCEPT_TAG + 1;
    pub(super) const BATTLE_END_DISPATCHED: usize = INTERCEPT_VALUE + 1;
    pub(super) const LEVEL3_SCROLL_BONUS: usize = BATTLE_END_DISPATCHED + 1;
    pub(super) const EXECUTE_DEATH_RESPONSES: usize = LEVEL3_SCROLL_BONUS + 2;
    pub(super) const PLAYER_TEMPLATE_BONUS: usize = EXECUTE_DEATH_RESPONSES + 1;
    pub(super) const CAST_REQUESTS: usize = PLAYER_TEMPLATE_BONUS + 2;
    pub(super) const ENGINE_MODIFIERS: usize = CAST_REQUESTS + 1 + CAST_REQUEST_CAP * 2;
}

pub(in crate::legend) const LEN: usize = off::ENGINE_MODIFIERS + 5 * 16;

/// Offset of the first unit record inside the battle section.
pub(in crate::legend) const UNITS: usize = off::UNITS;
/// Offset of the `BattleSummons` block inside the battle section.
pub(in crate::legend) const SUMMONS: usize = off::SUMMONS;
/// Offset of the `UpgradeSet` block inside the battle section.
pub(in crate::legend) const UPGRADES: usize = off::UPGRADES;

/// Field map of the nested `BattleSummons` block.
pub(in crate::legend) fn summons_rows() -> Vec<(&'static str, usize, usize)> {
    summons::rows()
}

/// Field map of the nested `UpgradeSet` block.
pub(in crate::legend) fn upgrades_rows() -> Vec<(&'static str, usize, usize)> {
    upgrades::rows()
}

/// Field map for one 41-byte unit record, relative to the record start.
///
/// Written out explicitly so the documentation table lists every field the
/// snapshot stores, and so the layout test can prove the record is dense.
pub(in crate::legend) fn unit_rows() -> Vec<(&'static str, usize, usize)> {
    vec![
        ("battle.units[].job", 0, 1),
        ("battle.units[].tile", 1, 1),
        ("battle.units[].health", 2, 2),
        ("battle.units[].max_health", 4, 2),
        ("battle.units[].used", 6, 1),
        ("battle.units[].revenge", 7, 2),
        ("battle.units[].mark", 9, 2),
        ("battle.units[].protect", 11, 1),
        ("battle.units[].fatigue", 12, 1),
        ("battle.units[].curse", 13, 1),
        ("battle.units[].poison", 14, 1),
        ("battle.units[].confuse", 15, 1),
        ("battle.units[].damage_down", 16, 2),
        ("battle.units[].activated", 18, 1),
        ("battle.units[].rebirth", 19, 1),
        ("battle.units[].damage_up", 20, 2),
        ("battle.units[].earth_health", 22, 2),
        ("battle.units[].health_up", 24, 2),
        ("battle.units[].haste", 26, 2),
        ("battle.units[].speed_up", 28, 2),
        ("battle.units[].lunge", 30, 1),
        ("battle.units[].move_range_bonus", 31, 2),
        ("battle.units[].ignore_obstacles", 33, 1),
        ("battle.units[].skill_damage_1_bonus", 34, 2),
        ("battle.units[].skill_damage_2_bonus", 36, 2),
        ("battle.units[].summons_repeatable", 38, 1),
        ("battle.units[].execute_threshold_bonus", 39, 2),
    ]
}

/// Section field map, used for the documentation table and layout tests.
pub(in crate::legend) fn rows() -> Vec<(&'static str, usize, usize)> {
    vec![
        ("battle.scenario_index", off::SCENARIO, 2),
        ("battle.blocked", off::BLOCKED, 4),
        ("battle.unit_count", off::UNIT_COUNT, 1),
        ("battle.units", off::UNITS, UNIT_CAP * UNIT_LEN),
        ("battle.rng", off::RNG, 8),
        ("battle.global_rng", off::GLOBAL_RNG, 8),
        ("battle.minion_job_present", off::MINION_JOB_TAG, 1),
        ("battle.minion_job", off::MINION_JOB, 1),
        ("battle.minions_per_turn", off::MINIONS_PER_TURN, 1),
        ("battle.turn", off::TURN, 4),
        ("battle.actions", off::ACTIONS, 4),
        ("battle.overkill", off::OVERKILL, 4),
        ("battle.minions_killed", off::MINIONS_KILLED, 2),
        ("battle.extra_xp", off::EXTRA_XP, 4),
        ("battle.last_scroll_id", off::LAST_SCROLL, 2),
        ("battle.last_scroll_code", off::LAST_SCROLL_CODE, 2),
        ("battle.pending_skill_scrolls", off::PENDING_SCROLLS, 2),
        ("battle.pending_skill_power", off::PENDING_SCROLL_POWER, 4),
        (
            "battle.equipped_upgrades",
            off::EQUIPPED_UPGRADES,
            2,
        ),
        ("battle.outcome", off::OUTCOME, 1),
        ("battle.enemy_flags", off::ENEMY_FLAGS, 1),
        (
            "battle.recent_movers",
            off::RECENT_MOVERS,
            3 * off::MOVER_LEN,
        ),
        ("battle.turn_start_health", off::TURN_START_HEALTH, 6),
        ("battle.passives", off::PASSIVES, 2),
        ("battle.summons", off::SUMMONS, summons::LEN),
        ("battle.upgrades", off::UPGRADES, upgrades::LEN),
        ("battle.upgrade_event_depth", off::UPGRADE_EVENT_DEPTH, 1),
        (
            "battle.upgrade_scrolls",
            off::UPGRADE_SCROLLS,
            1 + QUEUED_SCROLL_CAP * 2,
        ),
        (
            "battle.upgrade_memory",
            off::UPGRADE_MEMORY,
            MAX_EQUIPPED_UPGRADES * 8,
        ),
        ("battle.scroll_inventory", off::SCROLL_INVENTORY, 8),
        ("battle.bomb_damage_bonus", off::BOMB_DAMAGE_BONUS, 2),
        ("battle.damage_cause", off::DAMAGE_CAUSE, 3),
        ("battle.party_level", off::PARTY_LEVEL, 1),
        (
            "battle.upgrade_scroll_levels",
            off::UPGRADE_SCROLL_LEVELS,
            1 + QUEUED_SCROLL_CAP,
        ),
        (
            "battle.upgrade_heal_log",
            off::UPGRADE_HEAL_LOG,
            1 + HEAL_LOG_CAP * 4,
        ),
        ("battle.intercept_piercing", off::INTERCEPT_TAG, 2),
        (
            "battle.battle_end_dispatched",
            off::BATTLE_END_DISPATCHED,
            1,
        ),
        (
            "battle.level3_scroll_damage_bonus",
            off::LEVEL3_SCROLL_BONUS,
            2,
        ),
        (
            "battle.execute_death_responses",
            off::EXECUTE_DEATH_RESPONSES,
            1,
        ),
        (
            "battle.player_template_bonus",
            off::PLAYER_TEMPLATE_BONUS,
            2,
        ),
        (
            "battle.scroll_cast_requests",
            off::CAST_REQUESTS,
            1 + CAST_REQUEST_CAP * 2,
        ),
        (
            "battle.engine_modifier_dispatched",
            off::ENGINE_MODIFIERS,
            5 * 16,
        ),
    ]
}

// ---------------------------------------------------------------------------
// Job encoding
// ---------------------------------------------------------------------------

/// Exhaustive `Job` -> code map. The match is written out in full so adding a
/// job variant is a compile error instead of a silently truncated snapshot.
pub(in crate::legend) const fn job_code(job: Job) -> u8 {
    match job {
        Job::Templar => 0,
        Job::Acolyte => 1,
        Job::Gladiator => 2,
        Job::Bastion => 3,
        Job::Bombard => 4,
        Job::Tyrant => 5,
        Job::Druid => 6,
        Job::Oracle => 7,
        Job::Sorcerer => 8,
        Job::Architect => 9,
        Job::Butcher => 10,
        Job::Hunter => 11,
        Job::Troll => 12,
        Job::Siren => 13,
        Job::Zombie => 14,
        Job::Basilisk => 15,
        Job::Unicorn => 16,
        Job::Manticore => 17,
        Job::Dwarf => 18,
        Job::Elf => 19,
        Job::Cockatrice => 20,
        Job::Giant => 21,
        Job::Imp => 22,
        Job::Fairy => 23,
        Job::Gargoyle => 24,
        Job::Ooze => 25,
        Job::Angel => 26,
        Job::Devil => 27,
        Job::Goblin => 28,
        Job::Cerberus => 29,
        Job::Lich => 30,
        Job::Ogre => 31,
        Job::Banshee => 32,
        Job::Treant => 33,
        Job::Behemoth => 34,
        Job::Golem => 35,
        Job::Wurm => 36,
        Job::Skeleton => 37,
        Job::Slime => 38,
        Job::FireMinion => 39,
        Job::IceMinion => 40,
        Job::EarthMinion => 41,
        Job::DarkMinion => 42,
        Job::LightMinion => 43,
        Job::AirMinion => 44,
        Job::SoulMinion => 45,
        Job::BombMinion => 46,
    }
}

/// Number of `Job` variants; see [`job_code`].
pub(in crate::legend) const JOB_COUNT: u8 = 47;

/// Compile-time proof that the code map is dense and ends exactly at
/// `JOB_COUNT - 1`: adding a variant without extending the map fails to build.
const _: () = assert!(job_code(Job::Templar) == 0);
const _: () = assert!(job_code(Job::BombMinion) == JOB_COUNT - 1);

pub(in crate::legend) fn job_from_code(code: u8) -> Option<Job> {
    Some(match code {
        0 => Job::Templar,
        1 => Job::Acolyte,
        2 => Job::Gladiator,
        3 => Job::Bastion,
        4 => Job::Bombard,
        5 => Job::Tyrant,
        6 => Job::Druid,
        7 => Job::Oracle,
        8 => Job::Sorcerer,
        9 => Job::Architect,
        10 => Job::Butcher,
        11 => Job::Hunter,
        12 => Job::Troll,
        13 => Job::Siren,
        14 => Job::Zombie,
        15 => Job::Basilisk,
        16 => Job::Unicorn,
        17 => Job::Manticore,
        18 => Job::Dwarf,
        19 => Job::Elf,
        20 => Job::Cockatrice,
        21 => Job::Giant,
        22 => Job::Imp,
        23 => Job::Fairy,
        24 => Job::Gargoyle,
        25 => Job::Ooze,
        26 => Job::Angel,
        27 => Job::Devil,
        28 => Job::Goblin,
        29 => Job::Cerberus,
        30 => Job::Lich,
        31 => Job::Ogre,
        32 => Job::Banshee,
        33 => Job::Treant,
        34 => Job::Behemoth,
        35 => Job::Golem,
        36 => Job::Wurm,
        37 => Job::Skeleton,
        38 => Job::Slime,
        39 => Job::FireMinion,
        40 => Job::IceMinion,
        41 => Job::EarthMinion,
        42 => Job::DarkMinion,
        43 => Job::LightMinion,
        44 => Job::AirMinion,
        45 => Job::SoulMinion,
        46 => Job::BombMinion,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Unit records
// ---------------------------------------------------------------------------

fn write_unit(unit: &LegendUnit, buf: &mut [u8], base: usize) {
    put_u8(buf, base, job_code(unit.job));
    put_u8(buf, base + 1, unit.tile);
    put_u16(buf, base + 2, unit.health);
    put_u16(buf, base + 4, unit.max_health);
    put_option_tag(buf, base + 6, unit.used);
    put_u16(buf, base + 7, unit.revenge);
    put_u16(buf, base + 9, unit.mark);
    put_option_tag(buf, base + 11, unit.protect);
    put_option_tag(buf, base + 12, unit.fatigue);
    put_option_tag(buf, base + 13, unit.curse);
    put_option_tag(buf, base + 14, unit.poison);
    put_option_tag(buf, base + 15, unit.confuse);
    put_u16(buf, base + 16, unit.damage_down);
    put_option_tag(buf, base + 18, unit.activated);
    put_option_tag(buf, base + 19, unit.rebirth);
    put_u16(buf, base + 20, unit.damage_up);
    put_u16(buf, base + 22, unit.earth_health);
    put_u16(buf, base + 24, unit.health_up);
    put_u16(buf, base + 26, unit.haste);
    put_u16(buf, base + 28, unit.speed_up);
    put_option_tag(buf, base + 30, unit.lunge);
    put_i16(buf, base + 31, unit.move_range_bonus);
    put_option_tag(buf, base + 33, unit.ignore_obstacles);
    put_u16(buf, base + 34, unit.skill_damage_1_bonus);
    put_u16(buf, base + 36, unit.skill_damage_2_bonus);
    put_option_tag(buf, base + 38, unit.summons_repeatable);
    put_i16(buf, base + 39, unit.execute_threshold_bonus);
}

fn restore_unit(buf: &[u8], base: usize) -> Result<LegendUnit, SnapshotError> {
    let code = get_u8(buf, base)?;
    let job = job_from_code(code).ok_or(SnapshotError::BadTag {
        field: "unit.job",
        tag: code,
    })?;
    let tile = get_u8(buf, base + 1)?;
    if usize::from(tile) >= TILE_COUNT {
        return Err(SnapshotError::BadTag {
            field: "unit.tile",
            tag: tile,
        });
    }
    Ok(LegendUnit {
        job,
        tile,
        health: get_u16(buf, base + 2)?,
        max_health: get_u16(buf, base + 4)?,
        used: get_option_tag(buf, base + 6, "unit.used")?,
        revenge: get_u16(buf, base + 7)?,
        mark: get_u16(buf, base + 9)?,
        protect: get_option_tag(buf, base + 11, "unit.protect")?,
        fatigue: get_option_tag(buf, base + 12, "unit.fatigue")?,
        curse: get_option_tag(buf, base + 13, "unit.curse")?,
        poison: get_option_tag(buf, base + 14, "unit.poison")?,
        confuse: get_option_tag(buf, base + 15, "unit.confuse")?,
        damage_down: get_u16(buf, base + 16)?,
        activated: get_option_tag(buf, base + 18, "unit.activated")?,
        rebirth: get_option_tag(buf, base + 19, "unit.rebirth")?,
        damage_up: get_u16(buf, base + 20)?,
        earth_health: get_u16(buf, base + 22)?,
        health_up: get_u16(buf, base + 24)?,
        haste: get_u16(buf, base + 26)?,
        speed_up: get_u16(buf, base + 28)?,
        lunge: get_option_tag(buf, base + 30, "unit.lunge")?,
        move_range_bonus: get_i16(buf, base + 31)?,
        ignore_obstacles: get_option_tag(buf, base + 33, "unit.ignore_obstacles")?,
        skill_damage_1_bonus: get_u16(buf, base + 34)?,
        skill_damage_2_bonus: get_u16(buf, base + 36)?,
        summons_repeatable: get_option_tag(buf, base + 38, "unit.summons_repeatable")?,
        execute_threshold_bonus: get_i16(buf, base + 39)?,
    })
}

// ---------------------------------------------------------------------------
// Damage source
// ---------------------------------------------------------------------------

const DAMAGE_SCROLL: u8 = 1;
const DAMAGE_BOMB: u8 = 2;
const DAMAGE_BASIC: u8 = 3;
const DAMAGE_SUMMON: u8 = 4;
const DAMAGE_ASTRAL: u8 = 5;
const DAMAGE_UPGRADE: u8 = 6;
const DAMAGE_MODIFIER: u8 = 7;

fn damage_source_code(source: DamageSource) -> (u8, u16) {
    match source {
        DamageSource::Other => (0, 0),
        DamageSource::Scroll(_) => (DAMAGE_SCROLL, 0),
        DamageSource::Bomb => (DAMAGE_BOMB, 0),
        DamageSource::Basic(actor) => (DAMAGE_BASIC, actor as u16),
        DamageSource::Summon(actor) => (DAMAGE_SUMMON, actor as u16),
        DamageSource::Astral(actor) => (DAMAGE_ASTRAL, actor as u16),
        DamageSource::Upgrade => (DAMAGE_UPGRADE, 0),
        DamageSource::Modifier => (DAMAGE_MODIFIER, 0),
    }
}

// ---------------------------------------------------------------------------
// Write
// ---------------------------------------------------------------------------

/// Write a battle section at `base`, which the caller has size-checked.
///
/// `scenario` is the board's scenario index, which the owning campaign derives
/// from its own setup, so restore never has to guess the static board.
pub(in crate::legend) fn write(
    battle: &LegendBattle,
    scenario: u16,
    buf: &mut [u8],
    base: usize,
    ids: &mut Interner,
) -> Result<(), SnapshotError> {
    let units = &battle.units;
    if units.len() > UNIT_CAP {
        return Err(SnapshotError::Capacity {
            field: "battle units",
            cap: UNIT_CAP,
        });
    }
    put_u16(buf, base + off::SCENARIO, scenario);
    put_u32(buf, base + off::BLOCKED, battle.blocked);
    put_u8(buf, base + off::UNIT_COUNT, units.len() as u8);
    for (i, unit) in units.iter().enumerate() {
        write_unit(unit, buf, base + off::UNITS + i * UNIT_LEN);
    }
    put_u64(buf, base + off::RNG, battle.rng.state());
    put_u64(buf, base + off::GLOBAL_RNG, battle.global_rng.state());
    put_option_tag(buf, base + off::MINION_JOB_TAG, battle.minion_job.is_some());
    put_u8(
        buf,
        base + off::MINION_JOB,
        battle.minion_job.map_or(u8::MAX, job_code),
    );
    put_u8(buf, base + off::MINIONS_PER_TURN, battle.minions_per_turn);
    put_u32(buf, base + off::TURN, battle.turn);
    put_i32(buf, base + off::ACTIONS, battle.actions);
    put_u32(buf, base + off::OVERKILL, battle.overkill);
    put_u16(buf, base + off::MINIONS_KILLED, battle.minions_killed);
    put_u32(buf, base + off::EXTRA_XP, battle.extra_xp);
    put_u16(
        buf,
        base + off::LAST_SCROLL,
        match battle.last_scroll {
            Some(id) => ids.intern(id)?,
            None => u16::MAX,
        },
    );
    put_i16(buf, base + off::LAST_SCROLL_CODE, battle.last_scroll_code);
    put_u16(
        buf,
        base + off::PENDING_SCROLLS,
        battle.pending_skill_scrolls.0,
    );
    put_u32(
        buf,
        base + off::PENDING_SCROLL_POWER,
        u32::try_from(battle.pending_skill_scrolls.1).unwrap_or(u32::MAX),
    );
    put_u16(buf, base + off::EQUIPPED_UPGRADES, battle.equipped_upgrades);
    put_u8(buf, base + off::OUTCOME, battle.outcome as u8);
    put_u8(buf, base + off::ENEMY_FLAGS, battle.enemy_flags);
    for (i, entry) in battle.recent_movers.iter().enumerate() {
        let slot = base + off::RECENT_MOVERS + i * off::MOVER_LEN;
        match entry {
            Some((unit, summon_slot)) => {
                put_option_tag(buf, slot, true);
                put_u8(buf, slot + 1, *unit as u8);
                put_option_tag(buf, slot + 2, summon_slot.is_some());
                put_u8(buf, slot + 3, summon_slot.map_or(u8::MAX, |s| s as u8));
            }
            None => {
                put_option_tag(buf, slot, false);
                put_u8(buf, slot + 1, 0);
                put_option_tag(buf, slot + 2, false);
                put_u8(buf, slot + 3, u8::MAX);
            }
        }
    }
    for (i, &health) in battle.turn_start_health.iter().enumerate() {
        put_u16(buf, base + off::TURN_START_HEALTH + i * 2, health);
    }
    put_u16(buf, base + off::PASSIVES, battle.passives.0);
    summons::write(&battle.summons, buf, base + off::SUMMONS)?;
    upgrades::write(&battle.upgrades, buf, base + off::UPGRADES, ids)?;
    put_u8(buf, base + off::UPGRADE_EVENT_DEPTH, battle.upgrade_event_depth);
    if battle.upgrade_scrolls.len() > QUEUED_SCROLL_CAP {
        return Err(SnapshotError::Capacity {
            field: "battle.upgrade_scrolls",
            cap: QUEUED_SCROLL_CAP,
        });
    }
    put_u8(
        buf,
        base + off::UPGRADE_SCROLLS,
        battle.upgrade_scrolls.len() as u8,
    );
    for (i, &id) in battle.upgrade_scrolls.iter().enumerate() {
        put_u16(buf, base + off::UPGRADE_SCROLLS + 1 + i * 2, ids.intern(id)?);
    }
    for (i, memory) in battle.upgrade_memory.iter().enumerate() {
        let slot = base + off::UPGRADE_MEMORY + i * 8;
        put_i32(buf, slot, memory.scratch);
        put_u32(buf, slot + 4, memory.turn_flags);
    }
    for (i, entry) in battle.scroll_inventory.iter().enumerate() {
        put_u16(
            buf,
            base + off::SCROLL_INVENTORY + i * 2,
            match entry {
                Some(id) => ids.intern(id)?,
                None => u16::MAX,
            },
        );
    }
    put_u16(buf, base + off::BOMB_DAMAGE_BONUS, battle.bomb_damage_bonus);
    let (tag, value) = damage_source_code(battle.damage_cause);
    let payload = match battle.damage_cause {
        DamageSource::Scroll(id) => ids.intern(id)?,
        _ => value,
    };
    put_u8(buf, base + off::DAMAGE_CAUSE, tag);
    put_u16(buf, base + off::DAMAGE_CAUSE_PAYLOAD, payload);
    put_u8(buf, base + off::PARTY_LEVEL, battle.party_level);
    if battle.upgrade_scroll_levels.len() > QUEUED_SCROLL_CAP {
        return Err(SnapshotError::Capacity {
            field: "battle.upgrade_scroll_levels",
            cap: QUEUED_SCROLL_CAP,
        });
    }
    put_u8(
        buf,
        base + off::UPGRADE_SCROLL_LEVELS,
        battle.upgrade_scroll_levels.len() as u8,
    );
    for (i, &level) in battle.upgrade_scroll_levels.iter().enumerate() {
        put_u8(buf, base + off::UPGRADE_SCROLL_LEVELS + 1 + i, level);
    }
    if battle.upgrade_heal_log.len() > HEAL_LOG_CAP {
        return Err(SnapshotError::Capacity {
            field: "battle.upgrade_heal_log",
            cap: HEAL_LOG_CAP,
        });
    }
    put_u8(
        buf,
        base + off::UPGRADE_HEAL_LOG,
        battle.upgrade_heal_log.len() as u8,
    );
    for (i, &(unit, amount)) in battle.upgrade_heal_log.iter().enumerate() {
        let slot = base + off::UPGRADE_HEAL_LOG + 1 + i * 4;
        put_u16(buf, slot, u16::try_from(unit).unwrap_or(u16::MAX));
        put_u16(buf, slot + 2, amount);
    }
    put_option_tag(
        buf,
        base + off::INTERCEPT_TAG,
        battle.intercept_piercing.is_some(),
    );
    put_option_tag(
        buf,
        base + off::INTERCEPT_VALUE,
        battle.intercept_piercing.unwrap_or(false),
    );
    put_option_tag(
        buf,
        base + off::BATTLE_END_DISPATCHED,
        battle.battle_end_dispatched,
    );
    put_u16(
        buf,
        base + off::LEVEL3_SCROLL_BONUS,
        battle.level3_scroll_damage_bonus,
    );
    put_option_tag(
        buf,
        base + off::EXECUTE_DEATH_RESPONSES,
        battle.execute_death_responses,
    );
    put_i16(
        buf,
        base + off::PLAYER_TEMPLATE_BONUS,
        battle.player_template_bonus,
    );
    if battle.scroll_cast_requests.len() > CAST_REQUEST_CAP {
        return Err(SnapshotError::Capacity {
            field: "battle.scroll_cast_requests",
            cap: CAST_REQUEST_CAP,
        });
    }
    put_u8(
        buf,
        base + off::CAST_REQUESTS,
        battle.scroll_cast_requests.len() as u8,
    );
    for (i, &slot_id) in battle.scroll_cast_requests.iter().enumerate() {
        put_u16(
            buf,
            base + off::CAST_REQUESTS + 1 + i * 2,
            u16::try_from(slot_id).unwrap_or(u16::MAX),
        );
    }
    for (i, &mask) in battle.engine_modifier_dispatched.iter().enumerate() {
        put_u128(buf, base + off::ENGINE_MODIFIERS + i * 16, mask);
    }
    Ok(())
}

/// Scenario index of a battle's static board, resolved against the catalog.
///
/// The board is `&'static`, so identity comparison is exact: exactly one
/// scenario index must own it, otherwise the battle is not a catalog board.
pub(in crate::legend) fn scenario_of(battle: &LegendBattle) -> Option<u16> {
    (0..64u16).find(|&scenario| {
        crate::legend::legend_board(scenario).is_some_and(|board| std::ptr::eq(board, battle.board))
    })
}

// ---------------------------------------------------------------------------
// Restore
// ---------------------------------------------------------------------------

/// Restore a battle section. `base` must already have been bounds-checked by
/// the caller against [`LEN`].
pub(in crate::legend) fn restore(
    buf: &[u8],
    base: usize,
    ids: &IdTable<'_>,
) -> Result<LegendBattle, SnapshotError> {
    let scenario = get_u16(buf, base + off::SCENARIO)?;
    let board = crate::legend::legend_board(scenario).ok_or(SnapshotError::Inconsistent {
        field: "battle.scenario_index",
    })?;
    let blocked = get_u32(buf, base + off::BLOCKED)?;
    if blocked & !((1u32 << TILE_COUNT) - 1) != 0 {
        return Err(SnapshotError::Inconsistent {
            field: "battle.blocked",
        });
    }
    let count = usize::from(get_u8(buf, base + off::UNIT_COUNT)?);
    if count > UNIT_CAP {
        return Err(SnapshotError::BadLength {
            field: "battle.unit_count",
            expected: UNIT_CAP,
            found: count,
        });
    }
    let mut units = InlineUnits::new();
    let mut seen_tiles = 0u32;
    for i in 0..count {
        let unit = restore_unit(buf, base + off::UNITS + i * UNIT_LEN)?;
        // Two *living* units can never share a tile. Dead units keep the tile
        // they died on, which a later spawn may legitimately reuse, so they are
        // excluded from the check.
        if unit.health != 0 {
            let bit = 1u32 << unit.tile;
            if seen_tiles & bit != 0 {
                return Err(SnapshotError::Inconsistent {
                    field: "battle.units.tile",
                });
            }
            seen_tiles |= bit;
        }
        units.push(unit);
    }
    let minion_job = if get_option_tag(buf, base + off::MINION_JOB_TAG, "battle.minion_job")? {
        let code = get_u8(buf, base + off::MINION_JOB)?;
        Some(job_from_code(code).ok_or(SnapshotError::BadTag {
            field: "battle.minion_job",
            tag: code,
        })?)
    } else {
        None
    };
    let outcome = match get_u8(buf, base + off::OUTCOME)? {
        0 => Outcome::Ongoing,
        1 => Outcome::Victory,
        2 => Outcome::Defeat,
        tag => {
            return Err(SnapshotError::BadTag {
                field: "battle.outcome",
                tag,
            });
        }
    };
    let mut recent_movers = [None; 3];
    for (i, entry) in recent_movers.iter_mut().enumerate() {
        let slot = base + off::RECENT_MOVERS + i * off::MOVER_LEN;
        if get_option_tag(buf, slot, "battle.recent_movers")? {
            let unit = usize::from(get_u8(buf, slot + 1)?);
            // A move-list entry must name a real unit slot.
            if unit >= count {
                return Err(SnapshotError::Inconsistent {
                    field: "battle.recent_movers",
                });
            }
            let summon_slot = if get_option_tag(buf, slot + 2, "battle.recent_movers.slot")? {
                Some(usize::from(get_u8(buf, slot + 3)?))
            } else {
                None
            };
            *entry = Some((unit, summon_slot));
        }
    }
    let mut turn_start_health = [0u16; 3];
    for (i, health) in turn_start_health.iter_mut().enumerate() {
        *health = get_u16(buf, base + off::TURN_START_HEALTH + i * 2)?;
    }
    let mut upgrade_memory = [UpgradeMemory::default(); MAX_EQUIPPED_UPGRADES];
    for (i, memory) in upgrade_memory.iter_mut().enumerate() {
        let slot = base + off::UPGRADE_MEMORY + i * 8;
        *memory = UpgradeMemory {
            scratch: get_i32(buf, slot)?,
            turn_flags: get_u32(buf, slot + 4)?,
        };
    }
    let mut scroll_inventory = [None; 4];
    for (i, entry) in scroll_inventory.iter_mut().enumerate() {
        *entry = match ids.optional(
            get_u16(buf, base + off::SCROLL_INVENTORY + i * 2)?,
            "battle.scroll_inventory",
        )? {
            Some(id) => Some(
                crate::legend::camp::snap::scroll_static(id).ok_or(SnapshotError::UnknownId {
                    field: "battle.scroll_inventory",
                })?,
            ),
            None => None,
        };
    }
    let queued_len = usize::from(get_u8(buf, base + off::UPGRADE_SCROLLS)?);
    if queued_len > QUEUED_SCROLL_CAP {
        return Err(SnapshotError::BadLength {
            field: "battle.upgrade_scrolls",
            expected: QUEUED_SCROLL_CAP,
            found: queued_len,
        });
    }
    let mut upgrade_scrolls = Vec::with_capacity(queued_len);
    for i in 0..queued_len {
        upgrade_scrolls.push(crate::legend::camp::snap::scroll_static(
            ids.get(
                get_u16(buf, base + off::UPGRADE_SCROLLS + 1 + i * 2)?,
                "battle.upgrade_scrolls",
            )?,
        )
        .ok_or(SnapshotError::UnknownId {
            field: "battle.upgrade_scrolls",
        })?);
    }
    let level_len = usize::from(get_u8(buf, base + off::UPGRADE_SCROLL_LEVELS)?);
    if level_len > QUEUED_SCROLL_CAP {
        return Err(SnapshotError::BadLength {
            field: "battle.upgrade_scroll_levels",
            expected: QUEUED_SCROLL_CAP,
            found: level_len,
        });
    }
    let mut upgrade_scroll_levels = Vec::with_capacity(level_len);
    for i in 0..level_len {
        upgrade_scroll_levels.push(get_u8(buf, base + off::UPGRADE_SCROLL_LEVELS + 1 + i)?);
    }
    let heal_len = usize::from(get_u8(buf, base + off::UPGRADE_HEAL_LOG)?);
    if heal_len > HEAL_LOG_CAP {
        return Err(SnapshotError::BadLength {
            field: "battle.upgrade_heal_log",
            expected: HEAL_LOG_CAP,
            found: heal_len,
        });
    }
    let mut upgrade_heal_log = Vec::with_capacity(heal_len);
    for i in 0..heal_len {
        let slot = base + off::UPGRADE_HEAL_LOG + 1 + i * 4;
        let unit = usize::from(get_u16(buf, slot)?);
        if unit >= count {
            return Err(SnapshotError::Inconsistent {
                field: "battle.upgrade_heal_log",
            });
        }
        upgrade_heal_log.push((unit, get_u16(buf, slot + 2)?));
    }
    let cast_len = usize::from(get_u8(buf, base + off::CAST_REQUESTS)?);
    if cast_len > CAST_REQUEST_CAP {
        return Err(SnapshotError::BadLength {
            field: "battle.scroll_cast_requests",
            expected: CAST_REQUEST_CAP,
            found: cast_len,
        });
    }
    let mut scroll_cast_requests = Vec::with_capacity(cast_len);
    for i in 0..cast_len {
        scroll_cast_requests.push(usize::from(get_u16(
            buf,
            base + off::CAST_REQUESTS + 1 + i * 2,
        )?));
    }
    let mut engine_modifier_dispatched = [0u128; 5];
    for (i, mask) in engine_modifier_dispatched.iter_mut().enumerate() {
        *mask = crate::legend::snapshot::get_u128(buf, base + off::ENGINE_MODIFIERS + i * 16)?;
    }
    let cause_tag = get_u8(buf, base + off::DAMAGE_CAUSE)?;
    let cause_payload = get_u16(buf, base + off::DAMAGE_CAUSE_PAYLOAD)?;
    let damage_cause = match cause_tag {
        0 => DamageSource::Other,
        DAMAGE_SCROLL => DamageSource::Scroll(
            crate::legend::camp::snap::scroll_static(ids.get(
                cause_payload,
                "battle.damage_cause",
            )?)
            .ok_or(SnapshotError::UnknownId {
                field: "battle.damage_cause",
            })?,
        ),
        DAMAGE_BOMB => DamageSource::Bomb,
        DAMAGE_BASIC => DamageSource::Basic(usize::from(cause_payload)),
        DAMAGE_SUMMON => DamageSource::Summon(usize::from(cause_payload)),
        DAMAGE_ASTRAL => DamageSource::Astral(usize::from(cause_payload)),
        DAMAGE_UPGRADE => DamageSource::Upgrade,
        DAMAGE_MODIFIER => DamageSource::Modifier,
        tag => {
            return Err(SnapshotError::BadTag {
                field: "battle.damage_cause",
                tag,
            });
        }
    };
    let last_scroll = match ids.optional(
        get_u16(buf, base + off::LAST_SCROLL)?,
        "battle.last_scroll",
    )? {
        Some(id) => Some(
            crate::legend::camp::snap::scroll_static(id).ok_or(SnapshotError::UnknownId {
                field: "battle.last_scroll",
            })?,
        ),
        None => None,
    };
    let pending_power = get_u32(buf, base + off::PENDING_SCROLL_POWER)?;
    let pending_power = usize::try_from(pending_power).map_err(|_| SnapshotError::Inconsistent {
        field: "battle.pending_skill_power",
    })?;
    let upgrade_set = upgrades::restore(buf, base + off::UPGRADES, ids)?;
    let (summons, basic_actor) = summons::restore(buf, base + off::SUMMONS)?;
    let mut battle = LegendBattle {
        board,
        blocked,
        units,
        enemy_flags: get_u8(buf, base + off::ENEMY_FLAGS)?,
        rng: Pcg32::from_state(get_u64(buf, base + off::RNG)?),
        global_rng: Pcg32::from_state(get_u64(buf, base + off::GLOBAL_RNG)?),
        minion_job,
        minions_per_turn: get_u8(buf, base + off::MINIONS_PER_TURN)?,
        turn: get_u32(buf, base + off::TURN)?,
        actions: get_i32(buf, base + off::ACTIONS)?,
        overkill: get_u32(buf, base + off::OVERKILL)?,
        minions_killed: get_u16(buf, base + off::MINIONS_KILLED)?,
        extra_xp: get_u32(buf, base + off::EXTRA_XP)?,
        last_scroll,
        last_scroll_code: get_i16(buf, base + off::LAST_SCROLL_CODE)?,
        pending_skill_scrolls: (get_u16(buf, base + off::PENDING_SCROLLS)?, pending_power),
        equipped_upgrades: get_u16(buf, base + off::EQUIPPED_UPGRADES)?,
        outcome,
        recent_movers,
        turn_start_health,
        passives: BattlePassives(get_u16(buf, base + off::PASSIVES)?),
        summons,
        upgrades: upgrade_set,
        upgrade_event_depth: get_u8(buf, base + off::UPGRADE_EVENT_DEPTH)?,
        upgrade_scrolls,
        upgrade_memory,
        scroll_inventory,
        bomb_damage_bonus: get_u16(buf, base + off::BOMB_DAMAGE_BONUS)?,
        damage_cause,
        party_level: get_u8(buf, base + off::PARTY_LEVEL)?,
        upgrade_scroll_levels,
        upgrade_heal_log,
        intercept_piercing: match get_option_tag(
            buf,
            base + off::INTERCEPT_TAG,
            "battle.intercept_piercing",
        )? {
            true => Some(get_option_tag(
                buf,
                base + off::INTERCEPT_VALUE,
                "battle.intercept_piercing",
            )?),
            false => None,
        },
        battle_end_dispatched: get_option_tag(
            buf,
            base + off::BATTLE_END_DISPATCHED,
            "battle.battle_end_dispatched",
        )?,
        level3_scroll_damage_bonus: get_u16(buf, base + off::LEVEL3_SCROLL_BONUS)?,
        execute_death_responses: get_option_tag(
            buf,
            base + off::EXECUTE_DEATH_RESPONSES,
            "battle.execute_death_responses",
        )?,
        player_template_bonus: get_i16(buf, base + off::PLAYER_TEMPLATE_BONUS)?,
        scroll_cast_requests,
        engine_modifier_dispatched,
    };
    // A recorded basic skill is rebuilt from the acting unit and the upgrade
    // set, exactly how it was produced live. It cannot be built earlier because
    // it reads the unit roster and the override table restored above.
    if let Some(actor) = basic_actor {
        let actor = usize::from(actor);
        if actor >= PARTY_SIZE {
            return Err(SnapshotError::Inconsistent {
                field: "battle.summons.last_skill_actor",
            });
        }
        let skill = crate::legend::upgrades::basic_skill(&battle, actor);
        summons::set_last_skill(&mut battle.summons, ShiftSkill::Basic(skill));
    }
    Ok(battle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_codes_are_dense_and_round_trip() {
        for code in 0..JOB_COUNT {
            let job = job_from_code(code).expect("dense job code");
            assert_eq!(job_code(job), code, "job code {code} must round-trip");
        }
        assert!(job_from_code(JOB_COUNT).is_none());
        assert_eq!(job_code(Job::Templar) as usize, 0);
        assert_eq!(
            job_code(Job::BombMinion) as usize,
            usize::from(JOB_COUNT - 1)
        );
    }

    #[test]
    fn unit_record_layout_is_dense() {
        let mut cursor = 0;
        for (name, offset, len) in unit_rows() {
            assert_eq!(offset, cursor, "{name} is not contiguous");
            cursor += len;
        }
        assert_eq!(cursor, UNIT_LEN);
    }

    #[test]
    fn unit_record_round_trips_every_field() {
        let unit = LegendUnit {
            job: Job::Oracle,
            tile: 17,
            health: 4,
            max_health: 9,
            used: true,
            revenge: 1,
            mark: 600,
            protect: true,
            fatigue: false,
            curse: true,
            poison: false,
            confuse: true,
            damage_down: 3,
            activated: true,
            rebirth: true,
            damage_up: 7,
            earth_health: 11,
            health_up: 2,
            haste: 5,
            speed_up: 1,
            lunge: true,
            move_range_bonus: -3,
            ignore_obstacles: true,
            skill_damage_1_bonus: 2,
            skill_damage_2_bonus: 13,
            summons_repeatable: true,
            execute_threshold_bonus: -7,
        };
        let mut buf = vec![0u8; UNIT_LEN];
        write_unit(&unit, &mut buf, 0);
        assert_eq!(restore_unit(&buf, 0).unwrap(), unit);
    }

    #[test]
    fn battle_row_offsets_are_contiguous() {
        let mut cursor = 0;
        for (name, offset, len) in rows() {
            assert_eq!(offset, cursor, "{name} is not contiguous");
            cursor += len;
        }
        assert_eq!(cursor, LEN);
    }
}
