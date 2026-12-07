//! Camp upgrades owned by MAGE ORACLE SORCERER (36 ids).
//!
//! Original scripts:
//! `.local/recovered/content/champions/{oracle,sorcerer}/upgrades/<dir>/*.gd`
//! plus `.local/recovered/src/unit/UnitPassive.gd` for the shared helpers
//! (`_get_astral_deaths_unsafe`, `_get_lowest_health_targets`, ...).
//!
//! The catalogue (`data/legend-upgrade-catalog-dump.json`) carries every
//! template value; this file only mirrors the spell ids the `.tres` grants and
//! the replacement-skill damage values the catalogue cannot express.
//!
//! Remaining framework approximations (see the coverage fragment):
//!
//! * FORGOTTEN_CIPHER raises every power-3 `DamageSource::Scroll` by one; the
//!   Rust scroll model has no `is_constant` template flag, so constant level-3
//!   damage templates are also raised (capture: Barrage 1 -> 2, contextual 1).
//! * OVERWATCH/STATIC_DISCHARGE predict from the Damage intercept because the
//!   Rust engine clears MARK/PROTECT before Death; the original reads them in
//!   the death response.
//! * POWER_SURGE uses `damaged.len()` as the impacted-unit proxy; `impacted`
//!   also counts protected/zero-damage units in the original.

use super::{
    BasicDamageCtx, DamageSource, Modifier, ModifierTemplate, PARTY_SIZE, SkillKind, UpgradeCtx,
    UpgradeEvent,
};
use crate::BitIndexes;
use crate::TILE_COUNT;
use crate::legend::battle::Job;
use serde::Deserialize;
use std::sync::OnceLock;

/// Spell ids granted by the original `.tres` (`spell_1` / `spell_2`). The hooks
/// take `&'static str`, so they are mirrored here.
const SPELL_BARRAGE: &str = "SPELL_BARRAGE"; // ABSORB_ELEMENTS
const SPELL_CHILL: &str = "SPELL_CHILL"; // AURORA
const SPELL_FORESIGHT: &str = "SPELL_FORESIGHT"; // CONSULTATION
const SPELL_LIGHTNING_BOLT: &str = "SPELL_LIGHTNING_BOLT"; // ESPERS_MARK
const SPELL_CRYSTALLIZE: &str = "SPELL_CRYSTALLIZE"; // TIMELESS_TOTEM
const SPELL_CHAOS_BOLT: &str = "SPELL_CHAOS_BOLT"; // SCHISM

/// `oracle_skill_prophecy.tres`: `damage_template_1 = 3`, `damage_template_2 = 2`
/// (`SKILL_ORACLE_SKILL_PROPHECY`). The base `SKILL_ORACLE_SKILL` uses 2/3.
const PROPHECY_MULTI: u16 = 3;
const PROPHECY_SINGLE: u16 = 2;

/// `sorcerer_skill_nimbus.tres`: `damage_template_1 = 2`, `damage_template_2 = 2`
/// (same as the base `SKILL_SORCERER_SKILL`; the replacement scales template 2
/// by the scrolls cast this turn).
const NIMBUS_TEMPLATE_2: u16 = 2;

/// One row of the camp catalogue's summon table. `role` is the champion role
/// restriction (0 knight, 1 mage, 2 rogue); `unit` is the `GameSummon` family
/// the skill belongs to.
struct CampSummon {
    id: &'static str,
    role: u8,
}

#[derive(Deserialize)]
struct RawCampSummon {
    id: String,
    role: u8,
    draftable: bool,
}

#[derive(Deserialize)]
struct RawCampSummons {
    summons: Vec<RawCampSummon>,
}

fn all_summon_skills() -> &'static [CampSummon] {
    static SUMMONS: OnceLock<Vec<CampSummon>> = OnceLock::new();
    SUMMONS
        .get_or_init(|| {
            let catalog: RawCampSummons =
                serde_json::from_str(include_str!("../../../data/legend-camp-catalog.json"))
                    .expect("valid embedded camp catalogue");
            catalog
                .summons
                .into_iter()
                .filter(|summon| summon.draftable)
                .map(|summon| CampSummon {
                    id: Box::leak(summon.id.into_boxed_str()),
                    role: summon.role,
                })
                .collect()
        })
        .as_slice()
}

// ---------------------------------------------------------------------------
// Board helpers (the original map_controller/units helpers)
// ---------------------------------------------------------------------------

fn living_enemy_astrals(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (PARTY_SIZE..ctx.units().len())
        .filter(|&index| ctx.unit(index).health != 0 && ctx.unit(index).job().is_astral())
        .collect()
}

fn living_enemies(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (PARTY_SIZE..ctx.units().len())
        .filter(|&index| ctx.unit(index).health != 0)
        .collect()
}

/// Astrals that died to the enclosing scroll cast. `SpellCast` carries the
/// units whose health dropped, so a dead enemy non-minion among them is an
/// Astral kill (the original `_get_astral_deaths_unsafe` identity count).
fn astral_kills(ctx: &UpgradeCtx<'_>, damaged: &[usize]) -> u16 {
    damaged
        .iter()
        .filter(|&&index| {
            index >= PARTY_SIZE && ctx.unit(index).health == 0 && ctx.unit(index).job().is_astral()
        })
        .count() as u16
}

/// `units.get_minions()` restricted to the enemy team: Sandstorm / Static
/// Discharge target a random enemy Astral and Minion.
fn living_enemy_minions(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (PARTY_SIZE..ctx.units().len())
        .filter(|&index| ctx.unit(index).health != 0 && ctx.unit(index).job().is_minion())
        .collect()
}

/// `rng.pick_random(list, rng.battle)`.
fn random_of(ctx: &mut UpgradeCtx<'_>, list: &[usize]) -> Option<usize> {
    if list.is_empty() {
        return None;
    }
    let choice = ctx.rng_bounded(list.len());
    Some(list[choice])
}

fn center_tile(battle: &super::LegendBattle) -> usize {
    battle
        .board()
        .coords
        .iter()
        .position(|&coords| coords == [3, 0])
        .expect("board centre")
}

/// `map_controller.get_empty_center_tiles(rng, count, pathing)` from
/// `scroll.rs::draw_central_tiles`: expand the radius, shuffle with the battle
/// RNG (`randi() % choices.size()`), keep the centre last in a tie.
fn empty_center_tiles(ctx: &mut UpgradeCtx<'_>, count: usize) -> Vec<usize> {
    let center = center_tile(ctx.battle());
    let occupied = ctx
        .units()
        .iter()
        .filter(|unit| unit.health != 0)
        .fold(0u32, |mask, unit| mask | (1 << unit.tile));
    let free = ((1u32 << TILE_COUNT) - 1) & !(occupied | ctx.battle().blocked_tiles());
    let board = ctx.battle().board();
    let mut selected = 0u32;
    let mut tiles = Vec::new();
    for radius in 1..5u8 {
        let mut choices: Vec<usize> = (0..TILE_COUNT)
            .filter(|&tile| tile != center && board.distance[center][tile] <= radius)
            .chain([center])
            .filter(|&tile| (free & !selected) & (1 << tile) != 0)
            .collect();
        while tiles.len() < count && !choices.is_empty() {
            let choice = ctx.rng_next() as usize % choices.len();
            let tile = choices.remove(choice);
            selected |= 1 << tile;
            tiles.push(tile);
        }
        if tiles.len() == count {
            break;
        }
    }
    tiles
}

fn modifier_value(template: Option<ModifierTemplate>, default: i16) -> i16 {
    template.map_or(default, |template| template.value)
}

// ---------------------------------------------------------------------------
// _alter_unit_stats / _alter_abilities
// ---------------------------------------------------------------------------

/// None of the 36 has a permanent `_alter_unit_stats` entry.
pub(super) fn apply_stats(_ctx: &mut UpgradeCtx<'_>) {}

/// `ChampionPassive_Dreamcatcher.gd` edits every player champion (it has no
/// `unit != actor` guard) and skips summons that are free to cast. The Rust
/// field is per champion and does not yet distinguish free-to-cast summons.
pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    // ChampionPassive_ForgottenCipher.gd::_alter_spell: power-3 scroll damage
    // templates gain damage_template_1 (1). The framework applies this to every
    // DamageSource::Scroll(power 3) application. Constant templates are also
    // raised because the Rust scroll model has no is_constant flag (documented).
    if ctx.id() == "FORGOTTEN_CIPHER" {
        ctx.add_level3_scroll_damage(ctx.damage_template(1).unwrap_or(0));
    }
    if ctx.id() == "DREAMCATCHER" {
        for index in 0..PARTY_SIZE {
            if ctx.unit(index).health != 0 {
                ctx.set_summons_repeatable(index, true);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// _respond_to_event
// ---------------------------------------------------------------------------

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id(), event) {
        // ChampionPassive_AbsorbElements.gd: generic interruption, count
        // `Event.UnitExecution` on enemy non-minions, gain spell_1 each.
        ("ABSORB_ELEMENTS", UpgradeEvent::UnitExecution { unit }) => absorb_elements(ctx, *unit),
        // ChampionPassive_Atmos.gd: on any SpellCast deal damage_template_1 to
        // up to three random enemies (sampled without replacement).
        ("ATMOS", UpgradeEvent::SpellCast { .. }) => atmos(ctx),
        // ChampionPassive_Aurora.gd: a summon that killed Astrals grants
        // spell_1 per Astral death.
        (
            "AURORA",
            UpgradeEvent::SkillExecution {
                actor,
                skill,
                astral_deaths,
                ..
            },
        ) => aurora(ctx, *actor, *skill, *astral_deaths),
        // ChampionPassive_Blizzard.gd: for each Astral killed by a scroll,
        // MARK every Astral, then damage each Astral by its MARK.
        ("BLIZZARD", UpgradeEvent::SpellCast { damaged, .. }) => {
            blizzard(ctx, astral_kills(ctx, damaged))
        }
        // ChampionPassive_CelestialBeacon.gd: exactly one non-boss Astral at
        // turn start -> spawn a 10-health Goblin, then execute that Astral.
        ("CELESTIAL_BEACON", UpgradeEvent::TurnStart) => celestial_beacon(ctx),
        // ChampionPassive_Consultation.gd: two or more Astrals killed at once
        // grant spell_1 (once per interruption). The original generic
        // interruption covers both SkillExecution and SpellCast chains.
        ("CONSULTATION", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            consultation(ctx, deaths)
        }
        ("CONSULTATION", UpgradeEvent::SpellCast { damaged, .. }) => {
            consultation_scroll(ctx, damaged)
        }
        // ChampionPassive_EspersMark.gd: Sorcerer kills one or more Astrals with
        // its own action -> gain spell_1 per Astral death.
        (
            "ESPERS_MARK",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) => espers_mark(ctx, *actor, *astral_deaths),
        // ChampionPassive_Icicles.gd: a champion with >= template_1 REVENGE
        // moves -> FATIGUE template_2, remove template_1 REVENGE, move again.
        ("ICICLES", UpgradeEvent::SkillExecution { actor, .. }) => icicles(ctx, *actor),
        // ChampionPassive_Impale.gd: after a summon damages enemies, execute
        // every living enemy left at or below health_template_1.
        (
            "IMPALE",
            UpgradeEvent::SkillExecution {
                actor,
                skill,
                dealt_damage,
                damaged,
                ..
            },
        ) => impale(ctx, *actor, *skill, *dealt_damage, damaged),
        // ChampionPassive_Sandstorm.gd: once per destroyed obstacle, deal
        // damage_template_1 to a random enemy Astral and a random enemy Minion.
        ("SANDSTORM", UpgradeEvent::ObstacleDestruction { tiles }) => sandstorm(ctx, *tiles),
        // ChampionPassive_SingingBowl.gd: after a summon, damage the lowest
        // health Astrals for damage_template_1 (piercing), doubled against a
        // single Astral.
        ("SINGING_BOWL", UpgradeEvent::SkillExecution { actor, skill, .. }) => {
            singing_bowl(ctx, *actor, *skill)
        }
        // ChampionPassive_Thaw.gd, BattleStart: FATIGUE a random champion.
        ("THAW", UpgradeEvent::BattleStart) => thaw_battle_start(ctx),
        // ChampionPassive_Thaw.gd, generic interruption: a player champion that
        // lost FATIGUE gains resource_template_1 (SPEED_UP).
        (
            "THAW",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Fatigue,
                value,
                ..
            },
        ) => thaw_fatigue_loss(ctx, *unit, *value),
        // ChampionPassive_TimelessTotem.gd: turn 3 -> extra minion wave (no
        // framework hook yet) and gain spell_1.
        ("TIMELESS_TOTEM", UpgradeEvent::TurnStart) => timeless_totem(ctx),
        // ChampionPassive_LeyLine.gd: teleport to the centre tile at turn start,
        // swapping with the blocking unit or destroying the obstacle.
        ("LEY_LINE", UpgradeEvent::TurnStart) => ley_line(ctx),
        // ChampionPassive_Doublecast.gd: a level-1 scroll that killed an Astral
        // is cast again while it has a valid target.
        (
            "DOUBLECAST",
            UpgradeEvent::SpellCast {
                power,
                spell,
                deaths,
                ..
            },
        ) => doublecast(ctx, *power, spell, *deaths),
        // ChampionPassive_ChainLightning.gd: a move displaces Sorcerer -> deal
        // damage_template_1 to each displaced living enemy.
        ("CHAIN_LIGHTNING", UpgradeEvent::SkillExecution { actor, moved, .. }) => {
            chain_lightning(ctx, *actor, moved)
        }
        // ChampionPassive_Float.gd: Sorcerer travels resource_template_1 tiles
        // with a move -> gain a level-1 scroll.
        (
            "FLOAT",
            UpgradeEvent::SkillExecution {
                actor, path_len, ..
            },
        ) => float(ctx, *actor, *path_len),
        // ChampionPassive_PowerSurge.gd: a move that impacts at least
        // resource_template_1 (-1 per turn) targets lets Sorcerer move again.
        ("POWER_SURGE", UpgradeEvent::SkillExecution { actor, damaged, .. }) => {
            power_surge(ctx, *actor, damaged.len())
        }
        // ChampionPassive_LibraryObelisk.gd: the first scroll each turn damages
        // the nearest Astral for the scroll's power level.
        ("LIBRARY_OBELISK", UpgradeEvent::SpellCast { power, .. }) => library_obelisk(ctx, *power),
        // ChampionPassive_Recall.gd: the first level-1 scroll each battle grants
        // a copy (when there is room), then FATIGUEs Oracle.
        (
            "RECALL",
            UpgradeEvent::SpellCast {
                spell,
                power,
                empty_scroll_slot,
                ..
            },
        ) => recall(ctx, spell, *power, *empty_scroll_slot),
        // ChampionPassive_Schism.gd: a champion displaces 3+ units -> gain and
        // immediately cast spell_2 when possible.
        ("SCHISM", UpgradeEvent::SkillExecution { actor, moved, .. }) => {
            schism(ctx, *actor, moved.len())
        }
        // ChampionPassive_Confluence.gd: another champion's summon Oracle does
        // not have -> Oracle gains a copy of it.
        ("CONFLUENCE", UpgradeEvent::SkillExecution { actor, skill, .. }) => {
            confluence(ctx, *actor, *skill)
        }
        // ChampionPassive_Astronomy.gd: a champion's summon is replaced by a
        // random summon of the same role that is not equipped yet.
        ("ASTRONOMY", UpgradeEvent::SkillExecution { actor, skill, .. }) => {
            astronomy(ctx, *actor, *skill)
        }
        // ChampionPassive_Dreamcatcher.gd: the same summon may be used again in
        // a later turn (the original clears the per-battle "spent" bit through
        // `is_repeatable`; the framework hook clears spent + used-this-turn).
        ("DREAMCATCHER", UpgradeEvent::SkillExecution { actor, skill, .. }) => {
            dreamcatcher(ctx, *actor, *skill)
        }
        // ChampionPassive_Avalanche.gd: a player summon spawns an obstacle and a
        // Bomb on random central tiles.
        ("AVALANCHE", UpgradeEvent::SkillExecution { actor, skill, .. }) => {
            avalanche(ctx, *actor, *skill)
        }
        // ChampionPassive_IceWitch.gd: the first champion to move adjacent to
        // Oracle each turn has its health set to health_template_1 and may
        // move again.
        ("ICE_WITCH", UpgradeEvent::SkillExecution { actor, .. }) => ice_witch(ctx, *actor),
        // Skill_Sorcerer_Nimbus: scroll count for the current turn.
        ("NIMBUS", UpgradeEvent::TurnStart) => {
            ctx.set_scratch(0);
            false
        }
        ("NIMBUS", UpgradeEvent::SpellCast { .. }) => {
            ctx.add_scratch(1);
            false
        }
        _ => false,
    }
}

fn absorb_elements(ctx: &mut UpgradeCtx<'_>, unit: usize) -> bool {
    if unit < PARTY_SIZE
        || unit >= ctx.units().len()
        || ctx.unit(unit).health == 0
        || !ctx.unit(unit).job().is_astral()
    {
        return false;
    }
    ctx.gain_scroll(SPELL_BARRAGE);
    true
}

fn atmos(ctx: &mut UpgradeCtx<'_>) -> bool {
    let amount = ctx.damage_template(1).unwrap_or(0);
    if amount == 0 {
        return false;
    }
    let mut pool = living_enemies(ctx);
    let mut targets = Vec::new();
    while targets.len() < 3 && !pool.is_empty() {
        let choice = ctx.rng_bounded(pool.len());
        targets.push((pool.remove(choice), amount));
    }
    if targets.is_empty() {
        return false;
    }
    ctx.damage_event(targets, false);
    true
}

fn aurora(ctx: &mut UpgradeCtx<'_>, actor: usize, skill: SkillKind, astral_deaths: u16) -> bool {
    if actor >= PARTY_SIZE || astral_deaths == 0 || !matches!(skill, SkillKind::Summon(_)) {
        return false;
    }
    for _ in 0..astral_deaths {
        ctx.gain_scroll(SPELL_CHILL);
    }
    true
}

fn blizzard(ctx: &mut UpgradeCtx<'_>, deaths: u16) -> bool {
    let mark = modifier_value(ctx.modifier_template(1), 1).max(0);
    let mut handled = false;
    for _ in 0..deaths {
        let astrals = living_enemy_astrals(ctx);
        if astrals.is_empty() {
            break;
        }
        for &index in &astrals {
            ctx.add_modifier(index, Modifier::Mark, mark);
        }
        let targets: Vec<(usize, u16)> = astrals
            .iter()
            .map(|&index| (index, ctx.unit(index).mark()))
            .collect();
        ctx.damage_event(targets, false);
        handled = true;
    }
    handled
}

fn celestial_beacon(ctx: &mut UpgradeCtx<'_>) -> bool {
    let astrals = living_enemy_astrals(ctx);
    // The original also excludes bosses and Astrals spawned after setup; the
    // Rust battle retains neither fact.
    if astrals.len() != 1 {
        return false;
    }
    let tile = empty_center_tiles(ctx, 1).pop().or_else(|| {
        // `get_unoccupied_tile_nearest_champions` searches the whole board, not
        // just the centre; fall back to any free tile nearest a champion.
        nearest_free_tile(ctx)
    });
    let Some(tile) = tile else {
        return false;
    };
    let health = ctx.health_template(1).unwrap_or(0);
    // Capture `CELESTIAL_BEACON`: Goblin current health = health_template_1
    // (10), max health = the job's own 16; `spawn` would set both.
    const GOBLIN_MAX_HEALTH: u16 = 16;
    let goblin = ctx.spawn_minion(Job::Goblin, tile as u8, GOBLIN_MAX_HEALTH);
    ctx.unit_mut(goblin).health = health;
    ctx.execute(astrals[0]);
    true
}

fn nearest_free_tile(ctx: &mut UpgradeCtx<'_>) -> Option<usize> {
    let occupied = ctx
        .units()
        .iter()
        .filter(|unit| unit.health != 0)
        .fold(0u32, |mask, unit| mask | (1 << unit.tile));
    let free = ((1u32 << TILE_COUNT) - 1) & !(occupied | ctx.battle().blocked_tiles());
    if free == 0 {
        return None;
    }
    let board = ctx.battle().board();
    let champions: Vec<usize> = ctx.living_champions().collect();
    if champions.is_empty() {
        return None;
    }
    let nearest = |tile: usize| {
        champions
            .iter()
            .map(|&index| board.distance[tile][usize::from(ctx.unit(index).tile)])
            .min()
            .unwrap_or(u8::MAX)
    };
    let best = (0..TILE_COUNT)
        .filter(|&tile| free & (1 << tile) != 0)
        .map(nearest)
        .min()?;
    let ties: Vec<usize> = (0..TILE_COUNT)
        .filter(|&tile| free & (1 << tile) != 0 && nearest(tile) == best)
        .collect();
    let choice = ctx.rng_bounded(ties.len());
    ties.get(choice).copied()
}

fn consultation(ctx: &mut UpgradeCtx<'_>, deaths: &[usize]) -> bool {
    let count = deaths
        .iter()
        .filter(|&&index| index >= PARTY_SIZE && ctx.unit(index).job().is_astral())
        .count();
    if count < 2 {
        return false;
    }
    ctx.gain_scroll(SPELL_FORESIGHT);
    true
}

fn consultation_scroll(ctx: &mut UpgradeCtx<'_>, damaged: &[usize]) -> bool {
    if astral_kills(ctx, damaged) < 2 {
        return false;
    }
    ctx.gain_scroll(SPELL_FORESIGHT);
    true
}

fn espers_mark(ctx: &mut UpgradeCtx<'_>, actor: usize, astral_deaths: u16) -> bool {
    if actor != ctx.owner || astral_deaths == 0 {
        return false;
    }
    for _ in 0..astral_deaths {
        ctx.gain_scroll(SPELL_LIGHTNING_BOLT);
    }
    true
}

fn icicles(ctx: &mut UpgradeCtx<'_>, actor: usize) -> bool {
    if actor >= PARTY_SIZE || ctx.unit(actor).health == 0 {
        return false;
    }
    let threshold = modifier_value(ctx.modifier_template(1), 0).max(0) as u16;
    if threshold == 0 || ctx.unit(actor).revenge() < threshold {
        return false;
    }
    let fatigue = modifier_value(ctx.modifier_template(2), 1).max(0);
    ctx.add_modifier(actor, Modifier::Fatigue, fatigue);
    ctx.add_modifier(actor, Modifier::Revenge, -(threshold as i16));
    // `command.allow_to_move_again(champion)`.
    ctx.allow_move_again(actor);
    true
}

fn impale(
    ctx: &mut UpgradeCtx<'_>,
    actor: usize,
    skill: SkillKind,
    dealt_damage: bool,
    damaged: &[usize],
) -> bool {
    if actor >= PARTY_SIZE || !dealt_damage || !matches!(skill, SkillKind::Summon(_)) {
        return false;
    }
    let threshold = ctx.health_template(1).unwrap_or(0);
    let mut targets = Vec::new();
    for &index in damaged {
        if index < PARTY_SIZE || targets.contains(&index) {
            continue;
        }
        let unit = ctx.unit(index);
        if unit.health != 0 && unit.health <= threshold {
            targets.push(index);
        }
    }
    if targets.is_empty() {
        return false;
    }
    for index in targets {
        ctx.execute(index);
    }
    true
}

fn sandstorm(ctx: &mut UpgradeCtx<'_>, tiles: u32) -> bool {
    let amount = ctx.damage_template(1).unwrap_or(0);
    if amount == 0 || tiles == 0 {
        return false;
    }
    // The original builds one `Event.ObstacleDestruction` per tile, so the
    // responder fires once per destroyed tile.
    let mut handled = false;
    for _ in 0..tiles.count_ones() {
        let mut targets = Vec::new();
        let minions = living_enemy_minions(ctx);
        if let Some(index) = random_of(ctx, &minions) {
            targets.push((index, amount));
        }
        let astrals = living_enemy_astrals(ctx);
        if let Some(index) = random_of(ctx, &astrals) {
            targets.push((index, amount));
        }
        if targets.is_empty() {
            break;
        }
        ctx.damage_event(targets, false);
        handled = true;
    }
    handled
}

fn singing_bowl(ctx: &mut UpgradeCtx<'_>, actor: usize, skill: SkillKind) -> bool {
    if actor >= PARTY_SIZE || !matches!(skill, SkillKind::Summon(_)) {
        return false;
    }
    let astrals = living_enemy_astrals(ctx);
    let Some(lowest) = astrals.iter().map(|&index| ctx.unit(index).health).min() else {
        return false;
    };
    let mut amount = ctx.damage_template(1).unwrap_or(0);
    if astrals.len() == 1 {
        amount = amount.saturating_mul(2);
    }
    let targets: Vec<(usize, u16)> = astrals
        .iter()
        .filter(|&&index| ctx.unit(index).health == lowest)
        .map(|&index| (index, amount))
        .collect();
    if targets.is_empty() {
        return false;
    }
    // `builder.damage_events_pierce`.
    ctx.damage_event(targets, true);
    true
}

fn thaw_battle_start(ctx: &mut UpgradeCtx<'_>) -> bool {
    let champions: Vec<usize> = ctx.living_champions().collect();
    let Some(target) = random_of(ctx, &champions) else {
        return false;
    };
    let fatigue = modifier_value(ctx.modifier_template(1), 1).max(0);
    ctx.add_modifier(target, Modifier::Fatigue, fatigue);
    true
}

fn thaw_fatigue_loss(ctx: &mut UpgradeCtx<'_>, unit: usize, value: i16) -> bool {
    if unit >= PARTY_SIZE || value >= 0 || ctx.unit(unit).health == 0 {
        return false;
    }
    let speed_up = ctx
        .resource_template(1)
        .map_or(1, |template| template.value);
    ctx.add_modifier(unit, Modifier::SpeedUp, speed_up);
    true
}

fn timeless_totem(ctx: &mut UpgradeCtx<'_>) -> bool {
    if ctx.turn() != 3 {
        return false;
    }
    // ChampionPassive_TimelessTotem.gd: spawn_minion_wave, then grant
    // SPELL_CRYSTALLIZE when an inventory slot is free.
    ctx.spawn_minion_wave();
    ctx.gain_scroll_if_room(SPELL_CRYSTALLIZE);
    true
}

fn ley_line(ctx: &mut UpgradeCtx<'_>) -> bool {
    let center = center_tile(ctx.battle());
    let owner = ctx.owner;
    if usize::from(ctx.unit(owner).tile) == center {
        return false;
    }
    let from = ctx.unit(owner).tile;
    let occupant = ctx
        .units()
        .iter()
        .position(|unit| unit.health != 0 && usize::from(unit.tile) == center);
    if ctx.battle().blocked_tiles() & (1 << center) != 0 {
        ctx.destroy_obstacles(1 << center);
    }
    ctx.unit_mut(owner).tile = center as u8;
    if let Some(other) = occupant {
        ctx.unit_mut(other).tile = from;
    }
    true
}

fn doublecast(ctx: &mut UpgradeCtx<'_>, power: u16, spell: &'static str, deaths: u16) -> bool {
    if power != 1 || deaths == 0 {
        return false;
    }
    let mut cast = false;
    for _ in 0..deaths {
        if !ctx.battle().can_cast_scroll(spell) {
            break;
        }
        ctx.battle_mut().cast_scroll(spell);
        cast = true;
    }
    cast
}

fn chain_lightning(ctx: &mut UpgradeCtx<'_>, actor: usize, moved: &[usize]) -> bool {
    if actor >= PARTY_SIZE || !moved.contains(&ctx.owner) {
        return false;
    }
    let amount = ctx.damage_template(1).unwrap_or(0);
    let mut targets = Vec::new();
    for &index in moved {
        if index >= PARTY_SIZE && ctx.unit(index).health != 0 && !targets.contains(&index) {
            targets.push(index);
        }
    }
    if targets.is_empty() || amount == 0 {
        return false;
    }
    ctx.damage_event(
        targets.into_iter().map(|index| (index, amount)).collect(),
        false,
    );
    true
}

fn float(ctx: &mut UpgradeCtx<'_>, actor: usize, path_len: u8) -> bool {
    if actor != ctx.owner {
        return false;
    }
    let needed = ctx
        .resource_template(1)
        .map_or(0, |template| template.value);
    if needed < 0 || i32::from(path_len) < i32::from(needed) {
        return false;
    }
    if !ctx.battle().scroll_space_available() {
        return false;
    }
    // `Player.get_spell_at_level(1, [], battle.inventory)`.
    ctx.gain_random_scroll(1);
    // The original responder returns false after the acquisition.
    false
}

fn power_surge(ctx: &mut UpgradeCtx<'_>, actor: usize, impacted: usize) -> bool {
    if actor != ctx.owner {
        return false;
    }
    let base = ctx
        .resource_template(1)
        .map_or(0, |template| template.value.max(0));
    let threshold = base.saturating_sub(ctx.turn().saturating_sub(1) as i16);
    if (impacted as i16) < threshold {
        return false;
    }
    let owner = ctx.owner;
    ctx.allow_move_again(owner)
}

fn library_obelisk(ctx: &mut UpgradeCtx<'_>, power: u16) -> bool {
    if ctx.turn_flag(0) {
        return false;
    }
    let owner = ctx.owner;
    let from = usize::from(ctx.unit(owner).tile);
    let astrals = living_enemy_astrals(ctx);
    if astrals.is_empty() {
        return false;
    }
    let board = ctx.battle().board();
    let nearest = astrals
        .iter()
        .map(|&index| board.distance[from][usize::from(ctx.unit(index).tile)])
        .min()
        .unwrap_or(u8::MAX);
    let ties: Vec<usize> = astrals
        .into_iter()
        .filter(|&index| board.distance[from][usize::from(ctx.unit(index).tile)] == nearest)
        .collect();
    let Some(&target) = ties.get(ctx.rng_bounded(ties.len())) else {
        return false;
    };
    ctx.set_turn_flag(0);
    ctx.damage_event(vec![(target, power)], false);
    true
}

fn recall(
    ctx: &mut UpgradeCtx<'_>,
    spell: &'static str,
    power: u16,
    empty_scroll_slot: bool,
) -> bool {
    if power > 1 || !empty_scroll_slot || ctx.scratch() != 0 {
        return false;
    }
    ctx.set_scratch(1);
    ctx.gain_scroll_if_room(spell);
    let fatigue = modifier_value(ctx.modifier_template(1), 1).max(0);
    ctx.add_modifier(ctx.owner, Modifier::Fatigue, fatigue);
    true
}

fn schism(ctx: &mut UpgradeCtx<'_>, actor: usize, moved: usize) -> bool {
    if actor >= PARTY_SIZE || moved < 3 {
        return false;
    }
    if !ctx.battle().scroll_space_available() {
        return false;
    }
    ctx.gain_scroll_if_room(SPELL_CHAOS_BOLT);
    if ctx.battle().can_cast_scroll(SPELL_CHAOS_BOLT) {
        ctx.battle_mut().cast_scroll(SPELL_CHAOS_BOLT);
    }
    true
}

fn confluence(ctx: &mut UpgradeCtx<'_>, actor: usize, skill: SkillKind) -> bool {
    let SkillKind::Summon(id) = skill else {
        return false;
    };
    if actor >= PARTY_SIZE || actor == ctx.owner {
        return false;
    }
    let owner = ctx.owner;
    if ctx.summons_for(owner).contains(&id) {
        return false;
    }
    ctx.grant_summon_skill(owner, id)
}

fn astronomy(ctx: &mut UpgradeCtx<'_>, actor: usize, skill: SkillKind) -> bool {
    let SkillKind::Summon(used) = skill else {
        return false;
    };
    if actor >= PARTY_SIZE || ctx.unit(actor).health == 0 {
        return false;
    }
    let equipped = ctx.summons_for(actor);
    let Some(role) = ctx.unit(actor).job().champion_role() else {
        return false;
    };
    let candidates: Vec<&'static str> = all_summon_skills()
        .iter()
        .filter(|summon| usize::from(summon.role) == role && !equipped.contains(&summon.id))
        .map(|summon| summon.id)
        .collect();
    if candidates.is_empty() {
        return false;
    }
    // `available_skills.pop_at(rng.battle.randi() % available_skills.size())`
    // consumes one draw even for a single candidate.
    let choice = ctx.rng_next() as usize % candidates.len();
    ctx.replace_summon_skill(actor, used, candidates[choice])
}

fn dreamcatcher(ctx: &mut UpgradeCtx<'_>, actor: usize, skill: SkillKind) -> bool {
    if actor >= PARTY_SIZE
        || !matches!(skill, SkillKind::Summon(_))
        || ctx.unit(actor).health == 0
        || !ctx.unit(actor).summons_repeatable()
    {
        return false;
    }
    ctx.allow_summon_again(actor);
    true
}

fn avalanche(ctx: &mut UpgradeCtx<'_>, actor: usize, skill: SkillKind) -> bool {
    if actor >= PARTY_SIZE || !matches!(skill, SkillKind::Summon(_)) {
        return false;
    }
    let obstacles = empty_center_tiles(ctx, 1);
    let mut spawns = empty_center_tiles(ctx, 1);
    if obstacles.is_empty() && spawns.is_empty() {
        return true;
    }
    if let Some(&tile) = obstacles.first() {
        ctx.add_obstacles(1 << tile);
        spawns = empty_center_tiles(ctx, 1);
    }
    if let Some(&tile) = spawns.first() {
        // `enemy_spawn_events(GameData.BOMB_MINION_JOB, ...)`; scroll-spawned
        // bombs use health 2.
        ctx.spawn_minion(Job::BombMinion, tile as u8, 2);
    }
    true
}

fn ice_witch(ctx: &mut UpgradeCtx<'_>, actor: usize) -> bool {
    let owner = ctx.owner;
    if actor >= PARTY_SIZE || actor == owner || ctx.unit(actor).health == 0 {
        return false;
    }
    let distance = ctx.battle().board().distance[usize::from(ctx.unit(owner).tile)]
        [usize::from(ctx.unit(actor).tile)];
    if distance > 1 {
        return false;
    }
    if !ctx.once_this_turn(0) {
        return false;
    }
    // `target.current_health = health_template_1.value`, emitted as a status
    // change (no damage event, no overkill).
    let health = ctx.health_template(1).unwrap_or(0);
    ctx.unit_mut(actor).health = health;
    ctx.allow_move_again(actor);
    true
}

// ---------------------------------------------------------------------------
// _intercept_event
// ---------------------------------------------------------------------------

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    match (ctx.id(), event) {
        // ChampionPassive_Counterspell.gd: non-piercing scroll damage to a
        // player champion is reduced to 0.
        (
            "COUNTERSPELL",
            UpgradeEvent::Damage {
                target,
                piercing,
                cause,
                ..
            },
        ) => {
            if *target < PARTY_SIZE
                && *amount > 0
                && !*piercing
                && matches!(cause, DamageSource::Scroll(_))
            {
                *amount = 0;
                true
            } else {
                false
            }
        }
        // ChampionPassive_Flicker.gd: Sorcerer blocks damage from the moves of
        // other champions.
        (
            "FLICKER",
            UpgradeEvent::Damage {
                target,
                piercing: _,
                cause,
                ..
            },
        ) => {
            let other_champion = match cause {
                DamageSource::Basic(actor) | DamageSource::Summon(actor) => {
                    *actor < PARTY_SIZE && *actor != ctx.owner
                }
                _ => false,
            };
            if *target == ctx.owner && *amount > 0 && other_champion {
                *amount = 0;
                true
            } else {
                false
            }
        }
        // ChampionPassive_Overwatch.gd: the death of a MARKed enemy Astral
        // copies that MARK to the surviving Astrals.
        (
            "OVERWATCH",
            UpgradeEvent::Damage {
                target,
                amount,
                piercing,
                ..
            },
        ) => {
            overwatch(ctx, *target, *amount, *piercing);
            false
        }
        // ChampionPassive_StaticDischarge.gd: a player champion losing PROTECT
        // deals damage_template_1 to a random enemy Astral and Minion.
        (
            "STATIC_DISCHARGE",
            UpgradeEvent::Damage {
                target,
                amount,
                piercing,
                ..
            },
        ) => {
            static_discharge(ctx, *target, *amount, *piercing);
            false
        }
        _ => false,
    }
}

fn overwatch(ctx: &mut UpgradeCtx<'_>, target: usize, amount: u16, piercing: bool) {
    if target < PARTY_SIZE || amount == 0 {
        return;
    }
    let unit = ctx.unit(target);
    // The original reacts to the Death event, where MARK is still attached; the
    // Rust lethal path clears death modifiers before dispatching, so this
    // predicts the lethal hit on the pre-hit state instead.
    if unit.health == 0 || unit.job().is_minion() || unit.protect && !piercing {
        return;
    }
    let dealt = if !piercing && matches!(unit.job(), Job::Gargoyle | Job::Lich) {
        amount / 2
    } else {
        amount
    };
    if dealt < unit.health {
        return;
    }
    let mark = unit.mark();
    if mark < 1 {
        return;
    }
    let targets: Vec<usize> = living_enemy_astrals(ctx)
        .into_iter()
        .filter(|&index| index != target)
        .collect();
    if targets.is_empty() {
        return;
    }
    for index in targets {
        ctx.add_modifier(index, Modifier::Mark, mark as i16);
    }
}

fn static_discharge(ctx: &mut UpgradeCtx<'_>, target: usize, amount: u16, piercing: bool) {
    if target >= PARTY_SIZE || amount == 0 || piercing {
        return;
    }
    let unit = ctx.unit(target);
    // PROTECT absorbs a non-piercing hit and is then cleared by the engine.
    if unit.health == 0 || !unit.protect {
        return;
    }
    let damage = ctx.damage_template(1).unwrap_or(0);
    if damage == 0 {
        return;
    }
    let mut targets = Vec::new();
    let minions = living_enemy_minions(ctx);
    if let Some(index) = random_of(ctx, &minions) {
        targets.push((index, damage));
    }
    let astrals = living_enemy_astrals(ctx);
    if let Some(index) = random_of(ctx, &astrals) {
        targets.push((index, damage));
    }
    if targets.is_empty() {
        return;
    }
    ctx.damage_event(targets, false);
}

// ---------------------------------------------------------------------------
// Replacement basic skills
// ---------------------------------------------------------------------------

pub(super) fn basic_tiles(
    _battle: &super::LegendBattle,
    _actor: usize,
    _upgrade: &'static str,
    tiles: u32,
) -> u32 {
    // Both replacements extend their base `Skill_*` movement targeting.
    tiles
}

/// `SKILL_ORACLE_SKILL_PROPHECY` (`oracle_skill_prophecy.tres`): damage 2 in
/// single-target directions and 3 in directions with more than one target (the
/// base `SKILL_ORACLE_SKILL` is 3/2), doubled when only one direction has a
/// target. `area`/`destination` are the base skill's impacted area and landing
/// tile, so the ray scan is the same one `champion.rs` performed.
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("PROPHECY") => prophecy(ctx),
        Some("NIMBUS") => nimbus(ctx),
        _ => {}
    }
}

fn prophecy(ctx: &mut BasicDamageCtx<'_>) {
    let Some(destination) = ctx.destination else {
        return;
    };
    let occupied = ctx
        .battle
        .units()
        .iter()
        .filter(|unit| unit.health != 0)
        .fold(0u32, |mask, unit| mask | (1 << unit.tile));
    let board = ctx.battle.board();
    let mut total_rays = 0u32;
    let mut single_targets = 0u32;
    for ray in board.directional_rays[destination] {
        let hits = ray & occupied;
        if hits == 0 {
            continue;
        }
        total_rays += 1;
        if hits.is_power_of_two() {
            single_targets |= hits;
        }
    }
    let multiplier = if total_rays == 1 { 2 } else { 1 };
    for tile in 0..TILE_COUNT {
        if ctx.damage[tile] == 0 {
            continue;
        }
        let single = single_targets & (1 << tile) != 0;
        ctx.damage[tile] = if single {
            PROPHECY_SINGLE
        } else {
            PROPHECY_MULTI
        } * multiplier;
    }
}

/// `Skill_Sorcerer_Nimbus._get_damage_value_for_target`: the nearest target in
/// each direction takes `damage_template_1 + damage_template_2 * scrolls` (the
/// base skill already added `damage_template_2` once), everything else takes
/// `damage_template_1`.
fn nimbus(ctx: &mut BasicDamageCtx<'_>) {
    let Some(destination) = ctx.destination else {
        return;
    };
    let entries = ctx.battle.upgrade_set().entries();
    let Some(slot) = entries
        .iter()
        .position(|entry| entry.owner == ctx.actor && entry.id == "NIMBUS")
    else {
        return;
    };
    let scrolls = ctx
        .battle
        .upgrade_memory()
        .get(slot)
        .map_or(0, |memory| memory.scratch.max(0) as u16);
    // The base array already adds `damage_template_2` once to the closest
    // target; Nimbus scales that bonus by the scroll count, so the delta is
    // `damage_template_2 * (scrolls - 1)`.
    let delta = i32::from(NIMBUS_TEMPLATE_2) * (i32::from(scrolls) - 1);
    if delta == 0 {
        return;
    }
    let occupied = ctx
        .battle
        .units()
        .iter()
        .filter(|unit| unit.health != 0)
        .fold(0u32, |mask, unit| mask | (1 << unit.tile));
    let board = ctx.battle.board();
    for ray in board.directional_rays[destination] {
        let hits = ray & occupied;
        if hits == 0 {
            continue;
        }
        let tile = BitIndexes(hits)
            .min_by_key(|&tile| board.distance[destination][tile])
            .unwrap();
        let value = i32::from(ctx.damage[tile]) + delta;
        ctx.damage[tile] = value.max(0) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legend::{LegendBattle, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::Value;

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-mage_oracle_sorcerer-oracle.jsonl");
    const SORC: [&str; 3] = ["TEMPLAR_JOB", "SORCERER_JOB", "GLADIATOR_JOB"];
    const ORACLE: [&str; 3] = ["TEMPLAR_JOB", "ORACLE_JOB", "GLADIATOR_JOB"];

    fn row(id: &str) -> Value {
        FIXTURE
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).expect("fixture row"))
            .find(|row| row["id"].as_str() == Some(id))
            .unwrap_or_else(|| panic!("fixture row {id}"))
    }

    fn obs(id: &str) -> Value {
        row(id)["observations"].clone()
    }

    fn leak(text: &str) -> &'static str {
        Box::leak(text.to_string().into_boxed_str())
    }

    /// Deferred battle: no `start_turn`, so a test can inject HP/modifiers and
    /// dispatch exactly the original event it captured.
    fn new_battle(
        roster: [&'static str; 3],
        upgrade: Option<(&'static str, &'static str)>,
    ) -> (LegendBattle, LegendParty) {
        let setup = LegendSetup::from_seed(42)
            .encounter(0, 0)
            .expect("legend encounter");
        let mut party = LegendParty::new(42, roster, 0, false).expect("party");
        // The probe scenario fixtures do not draft the leader signature summon.
        party.clear_summons_for_fixture();
        if let Some((owner, id)) = upgrade {
            party.equip_for_fixture(owner, id);
        }
        let battle =
            LegendBattle::from_party_deferred(setup, Pcg32::new(42), Pcg32::new(42), &mut party)
                .expect("battle");
        (battle, party)
    }

    fn started(
        roster: [&'static str; 3],
        upgrade: Option<(&'static str, &'static str)>,
    ) -> (LegendBattle, LegendParty) {
        let (mut battle, party) = new_battle(roster, upgrade);
        battle.start_turn_for_fixture();
        (battle, party)
    }

    fn spell_cast(spell: &'static str, power: u16, deaths: u16) -> UpgradeEvent {
        spell_cast_damaged(spell, power, deaths, Vec::new())
    }

    fn spell_cast_damaged(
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

    #[allow(clippy::too_many_arguments)]
    fn skill_exec(
        actor: usize,
        skill: SkillKind,
        astral_deaths: u16,
        damaged: Vec<usize>,
        moved: Vec<usize>,
        path_len: u8,
        dealt_damage: bool,
    ) -> UpgradeEvent {
        UpgradeEvent::SkillExecution {
            actor,
            skill,
            from_tile: 0,
            destination: 0,
            path_len,
            dealt_damage,
            deaths: astral_deaths,
            dead_units: Vec::new(),
            moved,
            damaged,
            astral_deaths,
            minion_deaths: 0,
            friendly_fire: Vec::new(),
            destroyed_obstacles: 0,
        }
    }

    fn summon(id: &'static str) -> SkillKind {
        SkillKind::Summon(id)
    }

    fn enemy_healths(battle: &LegendBattle) -> Vec<u16> {
        battle.units()[PARTY_SIZE..]
            .iter()
            .map(|unit| unit.health)
            .collect()
    }

    #[test]
    fn fixture_rows_are_unique_and_well_formed() {
        let mut seen = std::collections::BTreeSet::new();
        for line in FIXTURE.lines() {
            let row: Value = serde_json::from_str(line).expect("valid fixture json");
            let id = row["id"].as_str().expect("fixture id");
            assert!(seen.insert(id.to_string()), "{id} is duplicated");
            assert_eq!(row["seed"].as_u64(), Some(42), "{id} seed");
            assert!(row["observations"].is_object(), "{id} observations");
        }
        assert!(seen.len() >= 20, "capture coverage");
    }

    #[test]
    fn absorb_elements_grants_barrage_on_enemy_astral_execution() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "ABSORB_ELEMENTS")));
        let observations = obs("ABSORB_ELEMENTS");
        let unit = PARTY_SIZE; // Manticore
        assert!(battle.dispatch_upgrade_event(UpgradeEvent::UnitExecution { unit }));
        assert_eq!(
            battle.take_upgrade_scrolls().len() as u64,
            observations["executions"].as_u64().unwrap()
        );
        assert_eq!(
            battle.take_upgrade_scrolls(),
            Vec::<&'static str>::new(),
            "queue drained"
        );
        // Dead Astrals do not trigger the upgrade.
        battle.units_mut()[PARTY_SIZE].health = 0;
        assert!(!battle.dispatch_upgrade_event(UpgradeEvent::UnitExecution { unit: PARTY_SIZE }));
    }

    #[test]
    fn atmos_hits_three_random_enemies_for_one() {
        let (mut battle, _) = started(SORC, Some(("SORCERER_JOB", "ATMOS")));
        let observations = obs("ATMOS");
        // The Gargoyle halves non-piercing damage to 0; the capture's three
        // sampled enemies were all regular, so exclude it from the sample.
        battle.units_mut()[PARTY_SIZE + 2].health = 0;
        let before = enemy_healths(&battle);
        assert!(battle.dispatch_upgrade_event(spell_cast("SPELL_BARRAGE", 3, 0)));
        let after = enemy_healths(&battle);
        let hits = before
            .iter()
            .zip(&after)
            .filter(|(before, after)| *before > *after)
            .count() as u64;
        assert_eq!(hits, observations["hits"].as_u64().unwrap());
        for (before, after) in before.iter().zip(&after) {
            if before > after {
                assert_eq!(
                    before - after,
                    observations["amount"].as_u64().unwrap() as u16
                );
            }
        }
    }

    #[test]
    fn aurora_grants_chill_per_astral_death_from_a_summon() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "AURORA")));
        let observations = obs("AURORA");
        let deaths = observations["astral_deaths"].as_u64().unwrap() as u16;
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            deaths,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
        let queued = battle.take_upgrade_scrolls();
        assert_eq!(queued.len(), usize::from(deaths));
        assert!(
            queued
                .iter()
                .all(|id| *id == observations["spell"].as_str().unwrap())
        );
        // The summon must be the trigger.
        assert!(!battle.dispatch_upgrade_event(skill_exec(
            1,
            SkillKind::Basic(battle.basic_skill(1)),
            1,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
    }

    #[test]
    fn avalanche_spawns_obstacle_and_bomb_on_a_player_summon() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "AVALANCHE")));
        let observations = obs("AVALANCHE");
        let blocked_before = battle.blocked_tiles();
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
        let obstacles = battle.blocked_tiles().count_ones() - blocked_before.count_ones();
        assert_eq!(
            obstacles as u64,
            observations["obstacles"].as_u64().unwrap()
        );
        let bombs: Vec<u16> = battle
            .units()
            .iter()
            .filter(|unit| unit.job() == Job::BombMinion)
            .map(|unit| unit.health)
            .collect();
        assert_eq!(bombs.len() as u64, observations["bombs"].as_u64().unwrap());
        assert_eq!(
            bombs[0],
            observations["bomb_health"].as_u64().unwrap() as u16
        );
    }

    #[test]
    fn blizzard_marks_then_damages_every_astral_per_scroll_kill() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "BLIZZARD")));
        let observations = obs("BLIZZARD");
        let iterations = observations["iterations"].as_u64().unwrap() as u16;
        {
            let units = battle.units_mut();
            units[PARTY_SIZE].health = 5; // Manticore
            units[PARTY_SIZE + 1].health = 5; // Giant
            units[PARTY_SIZE + 2].health = 0; // Gargoyle died to the scroll
        }
        assert!(battle.dispatch_upgrade_event(spell_cast_damaged(
            "SPELL_CHILL",
            1,
            iterations,
            vec![PARTY_SIZE + 2]
        )));
        for index in PARTY_SIZE..PARTY_SIZE + 2 {
            let unit = battle.units()[index];
            assert_eq!(
                unit.mark,
                observations["mark_added"].as_u64().unwrap() as u16
            );
            assert_eq!(
                unit.health,
                5 - observations["damage_each"].as_u64().unwrap() as u16
            );
        }
    }

    #[test]
    fn chain_lightning_damages_enemies_displaced_with_sorcerer() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "CHAIN_LIGHTNING")));
        let observations = obs("CHAIN_LIGHTNING");
        let sorcerer = 1;
        let gargoyle = PARTY_SIZE + 2;
        assert!(battle.dispatch_upgrade_event(skill_exec(
            0,
            SkillKind::Basic(battle.basic_skill(0)),
            0,
            Vec::new(),
            vec![sorcerer, gargoyle],
            0,
            true
        )));
        assert_eq!(
            battle.units()[gargoyle].health,
            6 - observations["dealt"].as_u64().unwrap() as u16
        );
        // No damage without the Sorcerer among the displaced units.
        let (mut control, _) = new_battle(SORC, Some(("SORCERER_JOB", "CHAIN_LIGHTNING")));
        assert!(!control.dispatch_upgrade_event(skill_exec(
            0,
            SkillKind::Basic(control.basic_skill(0)),
            0,
            Vec::new(),
            vec![gargoyle],
            0,
            true
        )));
    }

    #[test]
    fn confluence_copies_another_champions_summon_to_oracle() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "CONFLUENCE")));
        let observations = obs("CONFLUENCE");
        let skill = observations["skill"].as_str().unwrap();
        assert!(battle.dispatch_upgrade_event(skill_exec(
            0,
            summon(Box::leak(skill.to_string().into_boxed_str())),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
        assert!(
            battle
                .upgrade_summons_for(1)
                .contains(&observations["skill"].as_str().unwrap())
        );
        // Oracle's own summon does not trigger it.
        assert!(!battle.dispatch_upgrade_event(skill_exec(
            1,
            summon(Box::leak(skill.to_string().into_boxed_str())),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
    }

    #[test]
    fn counterspell_blocks_scroll_damage_to_champions() {
        let observations = obs("COUNTERSPELL");
        let (mut battle, mut party) = new_battle(SORC, Some(("SORCERER_JOB", "COUNTERSPELL")));
        party.set_scrolls_for_fixture([Some("SPELL_SACRIFICE_1"), None, None, None]);
        battle.sync_scroll_inventory(&party);
        let before: Vec<u16> = battle.units()[..PARTY_SIZE]
            .iter()
            .map(|u| u.health)
            .collect();
        party.cast_battle_scroll(&mut battle, 0);
        let after: Vec<u16> = battle.units()[..PARTY_SIZE]
            .iter()
            .map(|u| u.health)
            .collect();
        assert_eq!(
            before.iter().zip(&after).map(|(b, a)| b - a).sum::<u16>() as u64,
            observations["champion_damage"].as_u64().unwrap()
        );

        let (mut control, mut control_party) = new_battle(SORC, None);
        control_party.set_scrolls_for_fixture([Some("SPELL_SACRIFICE_1"), None, None, None]);
        control.sync_scroll_inventory(&control_party);
        let before: Vec<u16> = control.units()[..PARTY_SIZE]
            .iter()
            .map(|u| u.health)
            .collect();
        control_party.cast_battle_scroll(&mut control, 0);
        let after: Vec<u16> = control.units()[..PARTY_SIZE]
            .iter()
            .map(|u| u.health)
            .collect();
        assert!(before.iter().zip(&after).all(|(before, after)| {
            before - after == observations["control_champion_damage"].as_u64().unwrap() as u16
        }));
    }

    #[test]
    fn doublecast_recasts_a_level_one_scroll_that_killed_an_astral() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "DOUBLECAST")));
        let observations = obs("DOUBLECAST");
        battle.units_mut()[PARTY_SIZE + 2].health = 0;
        let before = enemy_healths(&battle);
        assert!(battle.dispatch_upgrade_event(spell_cast_damaged(
            "SPELL_CHILL",
            1,
            observations["recasts"].as_u64().unwrap() as u16,
            vec![PARTY_SIZE + 2]
        )));
        let after = enemy_healths(&battle);
        let total: u16 = before.iter().zip(&after).map(|(b, a)| b - a).sum();
        assert_eq!(total, observations["damage"].as_u64().unwrap() as u16);
        // A level-2+ scroll is not recast.
        assert!(!battle.dispatch_upgrade_event(spell_cast("SPELL_BARRAGE", 2, 1)));
    }

    #[test]
    fn espers_mark_grants_lightning_bolt_when_sorcerer_kills_an_astral() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "ESPERS_MARK")));
        let observations = obs("ESPERS_MARK");
        let deaths = observations["astral_deaths"].as_u64().unwrap() as u16;
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            deaths,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
        let queued = battle.take_upgrade_scrolls();
        assert_eq!(queued.len(), usize::from(deaths));
        assert_eq!(queued[0], observations["spell"].as_str().unwrap());
        // Another champion's kill does not trigger Sorcerer's passive.
        assert!(!battle.dispatch_upgrade_event(skill_exec(
            0,
            SkillKind::Basic(battle.basic_skill(0)),
            1,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
    }

    #[test]
    fn flicker_blocks_other_champions_move_damage() {
        let observations = obs("FLICKER");
        let (mut battle, _) = game_with_action(Some(("SORCERER_JOB", "FLICKER")), 12);
        let sorcerer_health = battle.units()[1].health;
        battle.step(12).expect("legal action");
        assert_eq!(
            8 - battle.units()[1].health,
            observations["sorcerer_damage"].as_u64().unwrap() as u16
        );
        assert_eq!(battle.units()[1].health, sorcerer_health);

        let (mut control, _) = game_with_action(None, 12);
        control.step(12).expect("legal action");
        assert_eq!(
            8 - control.units()[1].health,
            observations["control_sorcerer_damage"].as_u64().unwrap() as u16
        );
    }

    fn game_with_action(
        upgrade: Option<(&'static str, &'static str)>,
        _action: u16,
    ) -> (LegendBattle, LegendParty) {
        // `from_party` starts turn 1 exactly like the captured scenario.
        let setup = LegendSetup::from_seed(42)
            .encounter(0, 0)
            .expect("legend encounter");
        let mut party = LegendParty::new(42, SORC, 0, false).expect("party");
        party.clear_summons_for_fixture();
        if let Some((owner, id)) = upgrade {
            party.equip_for_fixture(owner, id);
        }
        let battle = LegendBattle::from_party(setup, Pcg32::new(42), Pcg32::new(42), &mut party)
            .expect("battle");
        (battle, party)
    }

    #[test]
    fn icicles_fatigues_and_refunds_the_move() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "ICICLES")));
        let observations = obs("ICICLES");
        {
            let units = battle.units_mut();
            units[0].revenge = observations["threshold"].as_u64().unwrap() as u16;
            units[0].used = true;
        }
        assert!(battle.dispatch_upgrade_event(skill_exec(
            0,
            SkillKind::Basic(battle.basic_skill(0)),
            0,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
        let templar = battle.units()[0];
        assert!(templar.fatigue);
        assert_eq!(
            templar.revenge,
            observations["revenge_after"].as_u64().unwrap() as u16
        );
        assert_eq!(
            u8::from(templar.used),
            observations["used_after"].as_u64().unwrap() as u8
        );
        // Below the threshold nothing happens.
        let (mut control, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "ICICLES")));
        control.units_mut()[0].revenge = 3;
        assert!(!control.dispatch_upgrade_event(skill_exec(
            0,
            SkillKind::Basic(control.basic_skill(0)),
            0,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
    }

    #[test]
    fn impale_executes_damaged_enemies_at_or_below_threshold() {
        let (mut battle, _) = started(ORACLE, Some(("ORACLE_JOB", "IMPALE")));
        let observations = obs("IMPALE");
        let minion = PARTY_SIZE + 3; // the first spawned minion
        let giant = PARTY_SIZE + 1;
        battle.units_mut()[minion].health = 1;
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            0,
            vec![minion],
            Vec::new(),
            0,
            true
        )));
        assert_eq!(battle.units()[minion].health, 0);
        assert_eq!(
            battle.units()[giant].health,
            battle.units()[giant].max_health(),
            "undamaged enemy above the threshold survives"
        );
        assert_eq!(observations["executed"].as_u64(), Some(1));
        assert_eq!(observations["threshold"].as_u64(), Some(2));
    }

    #[test]
    fn ley_line_teleports_sorcerer_to_the_centre() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "LEY_LINE")));
        let observations = obs("LEY_LINE");
        let centre = battle
            .board()
            .coords
            .iter()
            .position(|coords| coords == &[3, 0])
            .unwrap();
        let before = battle.units()[1].tile as u32;
        assert_ne!(before, centre as u32);
        battle.start_turn_for_fixture();
        assert_eq!(battle.units()[1].tile as usize, centre);
        assert_eq!(observations["to"], serde_json::json!([3, 0]));
    }

    #[test]
    fn library_obelisk_damages_the_nearest_astral_once_per_turn() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "LIBRARY_OBELISK")));
        let observations = obs("LIBRARY_OBELISK");
        let power = observations["power"].as_u64().unwrap() as u16;
        let before = enemy_healths(&battle);
        assert!(battle.dispatch_upgrade_event(spell_cast("SPELL_BARRAGE", power, 0)));
        let after = enemy_healths(&battle);
        let damaged: Vec<usize> = before
            .iter()
            .zip(&after)
            .enumerate()
            .filter(|(_, (before, after))| *before > *after)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(damaged.len(), 1);
        assert_eq!(
            before[damaged[0]] - after[damaged[0]],
            observations["damage"].as_u64().unwrap() as u16
        );
        // Same turn: no second obelisk hit.
        assert!(!battle.dispatch_upgrade_event(spell_cast("SPELL_BARRAGE", power, 0)));
        // Next turn the flag clears.
        battle.start_turn_for_fixture();
        let before = enemy_healths(&battle);
        assert!(battle.dispatch_upgrade_event(spell_cast("SPELL_BARRAGE", power, 0)));
        let after = enemy_healths(&battle);
        assert_eq!(
            before.iter().zip(&after).map(|(b, a)| b - a).sum::<u16>(),
            power
        );
    }

    #[test]
    fn nimbus_scales_the_closest_target_bonus_by_scrolls() {
        let (mut battle, _) = started(SORC, Some(("SORCERER_JOB", "NIMBUS")));
        let observations = obs("NIMBUS");
        let target_tile = 24usize;
        let base = nimbus_damage(&mut battle, target_tile);
        assert_eq!(base, observations["base_damage"].as_u64().unwrap() as u16);
        for _ in 0..observations["scrolls"].as_u64().unwrap() {
            battle.dispatch_upgrade_event(spell_cast("SPELL_BARRAGE", 3, 0));
        }
        let scaled = nimbus_damage(&mut battle, target_tile);
        assert_eq!(scaled, observations["damage"].as_u64().unwrap() as u16);
        let skill = battle.basic_skill(1);
        assert_eq!(skill.upgrade, Some("NIMBUS"));
        assert_eq!(skill.skill_id, Some("SKILL_SORCERER_SKILL_NIMBUS"));
    }

    /// Runs `adjust_basic_damage` on the base value the capture's control run
    /// produced for the impacted Air Minion (tile 24 through destination 12).
    fn nimbus_damage(battle: &mut LegendBattle, target_tile: usize) -> u16 {
        let skill = battle.basic_skill(1);
        let mut damage = [0u16; TILE_COUNT];
        damage[target_tile] = 4; // base Skill_Sorcerer closest-target value
        let mut ctx = BasicDamageCtx {
            battle,
            actor: 1,
            job: Job::Sorcerer,
            upgrade: skill.upgrade,
            area: 0,
            from_tile: 16,
            destination: Some(12),
            path_len: 0,
            piercing: false,
            moved: Vec::new(),
            damage: &mut damage,
        };
        adjust_basic_damage(&mut ctx);
        damage[target_tile]
    }

    #[test]
    fn overwatch_copies_mark_from_a_dying_astral() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "OVERWATCH")));
        let observations = obs("OVERWATCH");
        let mark = observations["mark"].as_u64().unwrap() as u16;
        let dying = PARTY_SIZE + 2; // Gargoyle
        {
            let units = battle.units_mut();
            units[dying].health = 1;
            units[dying].mark = mark;
        }
        battle.upgrade_damage(dying, 2, true);
        assert_eq!(battle.units()[dying].health, 0);
        let copied = (PARTY_SIZE..PARTY_SIZE + 2)
            .filter(|&index| battle.units()[index].mark == mark)
            .count();
        assert_eq!(copied as u64, observations["copied_to"].as_u64().unwrap());
    }

    #[test]
    fn prophecy_swaps_single_and_multi_target_damage() {
        let observations = obs("PROPHECY");
        let (mut battle, _) = started(ORACLE, Some(("ORACLE_JOB", "PROPHECY")));
        assert_eq!(
            prophecy_damage(&mut battle),
            observations["damage"].as_u64().unwrap() as u16
        );
        let (mut control, _) = started(ORACLE, None);
        assert_eq!(
            prophecy_damage(&mut control),
            observations["control_damage"].as_u64().unwrap() as u16
        );
        assert_eq!(
            battle.basic_skill(1).skill_id,
            Some("SKILL_ORACLE_SKILL_PROPHECY")
        );
    }

    /// Base Skill_Oracle value 6 (single-target direction, doubled) is the
    /// control capture; the replacement's 3/2 templates produce 4.
    fn prophecy_damage(battle: &mut LegendBattle) -> u16 {
        let skill = battle.basic_skill(1);
        let mut damage = [0u16; TILE_COUNT];
        damage[24] = 6;
        let mut ctx = BasicDamageCtx {
            battle,
            actor: 1,
            job: Job::Oracle,
            upgrade: skill.upgrade,
            area: 0,
            from_tile: 16,
            destination: Some(12),
            path_len: 0,
            piercing: false,
            moved: Vec::new(),
            damage: &mut damage,
        };
        adjust_basic_damage(&mut ctx);
        damage[24]
    }

    #[test]
    fn recall_copies_the_first_level_one_scroll_and_fatigues_oracle() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "RECALL")));
        let observations = obs("RECALL");
        let spell = leak(observations["spell"].as_str().unwrap());
        assert!(battle.dispatch_upgrade_event(spell_cast(
            spell,
            observations["power"].as_u64().unwrap() as u16,
            0
        )));
        assert_eq!(
            battle.take_upgrade_scrolls(),
            vec![observations["spell"].as_str().unwrap()]
        );
        assert!(battle.units()[1].fatigue);
        // Only the first level-1 scroll of the battle.
        assert!(!battle.dispatch_upgrade_event(spell_cast(
            spell,
            observations["power"].as_u64().unwrap() as u16,
            0
        )));
        assert!(battle.take_upgrade_scrolls().is_empty());
    }

    #[test]
    fn sandstorm_hits_an_astral_and_minion_per_destroyed_obstacle() {
        let (mut battle, _) = started(SORC, Some(("SORCERER_JOB", "SANDSTORM")));
        let observations = obs("SANDSTORM");
        // Gargoyle halving would zero a hit; the capture's rule is per tile.
        battle.units_mut()[PARTY_SIZE + 2].health = 0;
        let minion_before: Vec<u16> = battle.units()[PARTY_SIZE + 3..]
            .iter()
            .map(|unit| unit.health)
            .collect();
        let astral_before: Vec<u16> = battle.units()[PARTY_SIZE..PARTY_SIZE + 2]
            .iter()
            .map(|unit| unit.health)
            .collect();
        let tiles = (1 << 14) | (1 << 24);
        assert!(battle.dispatch_upgrade_event(UpgradeEvent::ObstacleDestruction { tiles }));
        let minion_damage: u16 = minion_before
            .iter()
            .zip(&battle.units()[PARTY_SIZE + 3..])
            .map(|(before, unit)| before - unit.health)
            .sum();
        let astral_damage: u16 = astral_before
            .iter()
            .zip(&battle.units()[PARTY_SIZE..PARTY_SIZE + 2])
            .map(|(before, unit)| before - unit.health)
            .sum();
        assert_eq!(
            minion_damage,
            observations["minion_damage"].as_u64().unwrap() as u16
        );
        assert_eq!(
            astral_damage,
            observations["astral_damage"].as_u64().unwrap() as u16
        );
    }

    #[test]
    fn singing_bowl_damages_the_lowest_health_astral() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "SINGING_BOWL")));
        let observations = obs("SINGING_BOWL");
        {
            let units = battle.units_mut();
            units[PARTY_SIZE].health = 10;
            units[PARTY_SIZE + 1].health = 8;
            units[PARTY_SIZE + 2].health = observations["lowest_health"].as_u64().unwrap() as u16;
        }
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            0,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
        assert_eq!(
            battle.units()[PARTY_SIZE].health,
            10,
            "non-lowest astrals are untouched"
        );
        assert_eq!(
            battle.units()[PARTY_SIZE + 1].health,
            8,
            "non-lowest astrals are untouched"
        );
        assert_eq!(
            battle.units()[PARTY_SIZE + 2].health,
            observations["lowest_health"].as_u64().unwrap() as u16
                - observations["damage"].as_u64().unwrap() as u16
        );
        // A single living Astral takes double damage.
        battle.units_mut()[PARTY_SIZE].health = 0;
        battle.units_mut()[PARTY_SIZE + 1].health = 0;
        let before = battle.units()[PARTY_SIZE + 2].health;
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            0,
            Vec::new(),
            Vec::new(),
            0,
            true
        )));
        assert_eq!(
            before - battle.units()[PARTY_SIZE + 2].health,
            observations["single_astral_damage"].as_u64().unwrap() as u16
        );
    }

    #[test]
    fn static_discharge_fires_when_protect_breaks() {
        let (mut battle, _) = started(SORC, Some(("SORCERER_JOB", "STATIC_DISCHARGE")));
        let observations = obs("STATIC_DISCHARGE");
        battle.units_mut()[0].protect = true;
        let minion_before: Vec<u16> = battle.units()[PARTY_SIZE + 3..]
            .iter()
            .map(|unit| unit.health)
            .collect();
        battle.upgrade_damage(0, 1, false);
        assert!(!battle.units()[0].protect);
        let minion_damage: u16 = minion_before
            .iter()
            .zip(&battle.units()[PARTY_SIZE + 3..])
            .map(|(before, unit)| before - unit.health)
            .sum();
        assert_eq!(
            minion_damage,
            observations["minion_damage"].as_u64().unwrap() as u16
        );
        // Without PROTECT there is no discharge.
        let (mut control, _) = started(SORC, Some(("SORCERER_JOB", "STATIC_DISCHARGE")));
        let before = enemy_healths(&control);
        control.upgrade_damage(0, 1, false);
        assert_eq!(before, enemy_healths(&control));
    }

    #[test]
    fn thaw_fatigues_a_champion_and_converts_fatigue_loss_to_speed() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "THAW")));
        let observations = obs("THAW");
        battle.start_turn_for_fixture();
        let fatigued: Vec<usize> = (0..PARTY_SIZE)
            .filter(|&index| battle.units()[index].fatigue)
            .collect();
        assert_eq!(
            fatigued.len() as u64,
            observations["fatigued_champions"].as_u64().unwrap()
        );
        let champion = fatigued[0];
        assert!(battle.dispatch_upgrade_event(UpgradeEvent::ModifierChange {
            unit: champion,
            modifier: Modifier::Fatigue,
            value: -observations["fatigue"].as_i64().unwrap() as i16,
            source: None,
        }));
        assert_eq!(
            battle.units()[champion].speed_up,
            observations["speed_up"].as_u64().unwrap() as u16
        );
    }

    #[test]
    fn celestial_beacon_spawns_a_goblin_and_executes_the_last_astral() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "CELESTIAL_BEACON")));
        let observations = obs("CELESTIAL_BEACON");
        // Leave only the original GIANT alive before the next TurnStart.
        battle.units_mut()[PARTY_SIZE].health = 0; // Manticore
        battle.units_mut()[PARTY_SIZE + 2].health = 0; // Gargoyle
        battle.start_turn_for_fixture();
        let goblin = battle
            .units()
            .iter()
            .position(|unit| unit.job() == Job::Goblin)
            .expect("Goblin spawned");
        assert_eq!(
            battle.units()[goblin].health,
            observations["goblin_health"].as_u64().unwrap() as u16
        );
        assert_eq!(
            battle.units()[goblin].max_health,
            observations["goblin_max_health"].as_u64().unwrap() as u16
        );
        assert_eq!(battle.units()[PARTY_SIZE + 1].health, 0, "GIANT executed");
    }

    #[test]
    fn ice_witch_sets_an_adjacent_movers_health_and_refunds_the_move() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "ICE_WITCH")));
        let observations = obs("ICE_WITCH");
        // Oracle at [4,0]; [3,-1] is its adjacent neighbour in the capture.
        let oracle_tile = usize::from(battle.units()[1].tile);
        let adjacent = 11usize;
        assert_eq!(battle.board().distance[oracle_tile][adjacent], 1);
        battle.units_mut()[0].tile = adjacent as u8;
        battle.units_mut()[0].health = 10;
        let skill = battle.basic_skill(0);
        assert!(battle.dispatch_upgrade_event(skill_exec(
            0,
            SkillKind::Basic(skill),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
        assert_eq!(
            battle.units()[0].health,
            observations["health"].as_u64().unwrap() as u16
        );
        assert!(!battle.units()[0].used);
        // Once per turn: a second adjacent move keeps the current health.
        battle.units_mut()[0].health = 5;
        assert!(!battle.dispatch_upgrade_event(skill_exec(
            0,
            SkillKind::Basic(skill),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
        assert_eq!(battle.units()[0].health, 5);
    }

    #[test]
    fn float_requests_a_level_one_scroll_after_three_tiles_of_travel() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "FLOAT")));
        let observations = obs("FLOAT");
        let path_len = observations["path_len"].as_u64().unwrap() as u8;
        let skill = battle.basic_skill(1);
        battle.dispatch_upgrade_event(skill_exec(
            1,
            SkillKind::Basic(skill),
            0,
            Vec::new(),
            Vec::new(),
            path_len,
            false,
        ));
        assert_eq!(
            battle.take_random_scroll_requests(),
            vec![observations["scroll_level"].as_u64().unwrap() as u8]
        );
        let (mut control, _) = new_battle(SORC, Some(("SORCERER_JOB", "FLOAT")));
        control.dispatch_upgrade_event(skill_exec(
            1,
            SkillKind::Basic(control.basic_skill(1)),
            0,
            Vec::new(),
            Vec::new(),
            path_len - 1,
            false,
        ));
        assert!(control.take_random_scroll_requests().is_empty());
    }

    #[test]
    fn consultation_grants_foresight_for_two_astral_deaths_at_once() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "CONSULTATION")));
        let observations = obs("CONSULTATION");
        battle.units_mut()[PARTY_SIZE].health = 0;
        battle.units_mut()[PARTY_SIZE + 1].health = 0;
        assert!(battle.dispatch_upgrade_event(spell_cast_damaged(
            "SPELL_BARRAGE",
            3,
            observations["astral_deaths"].as_u64().unwrap() as u16,
            vec![PARTY_SIZE, PARTY_SIZE + 1]
        )));
        assert_eq!(
            battle.take_upgrade_scrolls(),
            vec![observations["spell"].as_str().unwrap()]
        );
        // The same identities arriving through a skill action also trigger.
        let (mut skill_battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "CONSULTATION")));
        skill_battle.units_mut()[PARTY_SIZE].health = 0;
        skill_battle.units_mut()[PARTY_SIZE + 1].health = 0;
        assert!(
            skill_battle.dispatch_upgrade_event(UpgradeEvent::MinionActionAggregate {
                actor: 1,
                deaths: vec![PARTY_SIZE, PARTY_SIZE + 1],
            })
        );
        assert_eq!(skill_battle.take_upgrade_scrolls().len(), 1);
        // A single Astral death does not.
        let (mut control, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "CONSULTATION")));
        control.units_mut()[PARTY_SIZE].health = 0;
        assert!(!control.dispatch_upgrade_event(spell_cast_damaged(
            "SPELL_BARRAGE",
            3,
            1,
            vec![PARTY_SIZE]
        )));
    }

    #[test]
    fn astronomy_replaces_the_used_summon_in_place() {
        let setup = LegendSetup::from_seed(42)
            .encounter(0, 0)
            .expect("legend encounter");
        let mut party = LegendParty::new(42, ORACLE, 0, false).expect("party");
        party.clear_summons_for_fixture();
        party.add_summon_for_fixture(1, "SKILL_HEAVENS_SPEAR");
        party.equip_for_fixture("ORACLE_JOB", "ASTRONOMY");
        let mut battle =
            LegendBattle::from_party_deferred(setup, Pcg32::new(42), Pcg32::new(42), &mut party)
                .expect("battle");
        assert_eq!(battle.upgrade_summons_for(1), vec!["SKILL_HEAVENS_SPEAR"]);
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
        let replaced = battle.upgrade_summons_for(1);
        assert_eq!(replaced.len(), 1, "replaced in place, not appended");
        assert_ne!(replaced[0], "SKILL_HEAVENS_SPEAR");
    }

    #[test]
    fn dreamcatcher_rearms_a_repeatable_summon() {
        let (mut battle, _) = new_battle(ORACLE, Some(("ORACLE_JOB", "DREAMCATCHER")));
        assert!(battle.units()[1].summons_repeatable());
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
        let (mut control, _) = new_battle(ORACLE, None);
        assert!(!control.units()[1].summons_repeatable());
        assert!(!control.dispatch_upgrade_event(skill_exec(
            1,
            summon("SKILL_HEAVENS_SPEAR"),
            0,
            Vec::new(),
            Vec::new(),
            0,
            false
        )));
    }

    #[test]
    fn forgotten_cipher_adds_one_to_level_three_scroll_damage() {
        let observations = obs("FORGOTTEN_CIPHER");
        // Two Barrage waves hit the single surviving Astral once each, so the
        // total is two hits; the capture's per-hit amounts are 1 vs 2.
        let hits = 2u16;
        let control = barrage_damage(None);
        assert_eq!(
            control,
            hits * observations["damage_control"].as_u64().unwrap() as u16
        );
        let equipped = barrage_damage(Some(("SORCERER_JOB", "FORGOTTEN_CIPHER")));
        assert_eq!(
            equipped,
            hits * observations["damage_equipped"].as_u64().unwrap() as u16
        );
    }

    fn barrage_damage(upgrade: Option<(&'static str, &'static str)>) -> u16 {
        let (mut battle, mut party) = new_battle(SORC, upgrade);
        // Leave one regular Astral: two Barrage waves hit it once each, and the
        // Gargoyle's halving cannot skew the comparison.
        battle.units_mut()[PARTY_SIZE + 1].health = 0;
        battle.units_mut()[PARTY_SIZE + 2].health = 0;
        party.set_scrolls_for_fixture([Some("SPELL_BARRAGE"), None, None, None]);
        battle.sync_scroll_inventory(&party);
        let before: Vec<u16> = battle.units()[PARTY_SIZE..]
            .iter()
            .map(|unit| unit.health)
            .collect();
        party.cast_battle_scroll(&mut battle, 0);
        before
            .iter()
            .zip(&battle.units()[PARTY_SIZE..])
            .map(|(before, unit)| before - unit.health)
            .sum()
    }

    #[test]
    fn timeless_totem_spawns_an_extra_wave_and_grants_crystallize() {
        fn build(upgrade: bool) -> LegendBattle {
            let setup = LegendSetup::from_seed(42)
                .encounter(0, 0)
                .expect("legend encounter");
            let mut party = LegendParty::new(42, ORACLE, 0, false).expect("party");
            party.clear_summons_for_fixture();
            party.set_scrolls_for_fixture([None; 4]);
            if upgrade {
                party.equip_for_fixture("ORACLE_JOB", "TIMELESS_TOTEM");
            }
            LegendBattle::from_party_deferred(setup, Pcg32::new(42), Pcg32::new(42), &mut party)
                .expect("battle")
        }
        fn minions(battle: &LegendBattle) -> usize {
            battle.units()[PARTY_SIZE..]
                .iter()
                .filter(|unit| unit.job().is_minion())
                .count()
        }
        let mut battle = build(true);
        battle.start_turn_for_fixture(); // turn 1
        battle.start_turn_for_fixture(); // turn 2: no extra wave
        let before = minions(&battle);
        battle.start_turn_for_fixture(); // turn 3: extra wave + CRYSTALLIZE
        let after = minions(&battle);
        assert!(after > before, "extra wave: {before} -> {after}");
        assert!(battle.take_upgrade_scrolls().contains(&"SPELL_CRYSTALLIZE"));
        let mut control = build(false);
        control.start_turn_for_fixture();
        control.start_turn_for_fixture();
        let control_before = minions(&control);
        control.start_turn_for_fixture();
        let control_delta = minions(&control) - control_before;
        assert!(
            after - before > control_delta,
            "upgrade wave {} vs control {control_delta}",
            after - before
        );
    }

    #[test]
    fn schism_grants_and_casts_chaos_bolt_after_three_displacements() {
        let (mut battle, mut party) = new_battle(SORC, Some(("SORCERER_JOB", "SCHISM")));
        party.set_scrolls_for_fixture([None; 4]);
        battle.sync_scroll_inventory(&party);
        let before: u16 = battle.units()[PARTY_SIZE..]
            .iter()
            .map(|unit| unit.health)
            .sum();
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            SkillKind::Basic(battle.basic_skill(1)),
            0,
            Vec::new(),
            vec![PARTY_SIZE, PARTY_SIZE + 1, PARTY_SIZE + 2],
            0,
            false
        )));
        assert!(battle.take_upgrade_scrolls().contains(&"SPELL_CHAOS_BOLT"));
        let after: u16 = battle.units()[PARTY_SIZE..]
            .iter()
            .map(|unit| unit.health)
            .sum();
        assert!(after < before, "CHAOS_BOLT was cast immediately");
        // Two displaced units do not trigger.
        let (mut control, mut control_party) = new_battle(SORC, Some(("SORCERER_JOB", "SCHISM")));
        control_party.set_scrolls_for_fixture([None; 4]);
        control.sync_scroll_inventory(&control_party);
        assert!(!control.dispatch_upgrade_event(skill_exec(
            1,
            SkillKind::Basic(control.basic_skill(1)),
            0,
            Vec::new(),
            vec![PARTY_SIZE, PARTY_SIZE + 1],
            0,
            false
        )));
    }

    #[test]
    fn power_surge_refunds_the_move_at_six_impacted_units() {
        let (mut battle, _) = new_battle(SORC, Some(("SORCERER_JOB", "POWER_SURGE")));
        battle.units_mut()[1].used = true;
        let damaged: Vec<usize> = (0..6).map(|i| PARTY_SIZE + i).collect();
        assert!(battle.dispatch_upgrade_event(skill_exec(
            1,
            SkillKind::Basic(battle.basic_skill(1)),
            0,
            damaged,
            Vec::new(),
            0,
            false
        )));
        assert!(!battle.units()[1].used, "move again");
        // Five is below the turn-1 threshold of six.
        let (mut control, _) = new_battle(SORC, Some(("SORCERER_JOB", "POWER_SURGE")));
        control.units_mut()[1].used = true;
        let damaged: Vec<usize> = (0..5).map(|i| PARTY_SIZE + i).collect();
        assert!(!control.dispatch_upgrade_event(skill_exec(
            1,
            SkillKind::Basic(control.basic_skill(1)),
            0,
            damaged,
            Vec::new(),
            0,
            false
        )));
        assert!(control.units()[1].used);
    }

    #[test]
    fn scroll_merges_replace_inventory_slots_in_the_camp_layer() {
        // COLD_SNAP / GALE / STORM_CALL are pure camp-layer pool replacements
        // (`grants_added_spell` + add/remove in data/legend-camp-catalog.json`).
        let mut party = LegendParty::new(42, ORACLE, 0, false).expect("party");
        party.set_scrolls_for_fixture([Some("SPELL_CHILL"), None, None, None]);
        party.equip_for_fixture("ORACLE_JOB", "COLD_SNAP");
        assert_eq!(party.scrolls()[0], Some("SPELL_FREEZE"));

        let mut party = LegendParty::new(42, ORACLE, 0, false).expect("party");
        party.set_scrolls_for_fixture([Some("SPELL_CHILL"), None, None, None]);
        party.equip_for_fixture("ORACLE_JOB", "GALE");
        assert_eq!(party.scrolls()[0], Some("SPELL_WHITE_WIND"));

        let mut party = LegendParty::new(42, SORC, 0, false).expect("party");
        party.set_scrolls_for_fixture([Some("SPELL_LIGHTNING_BOLT"), None, None, None]);
        party.equip_for_fixture("SORCERER_JOB", "STORM_CALL");
        assert_eq!(party.scrolls()[0], Some("SPELL_LIGHTNING_BOLT_2"));
    }
}
