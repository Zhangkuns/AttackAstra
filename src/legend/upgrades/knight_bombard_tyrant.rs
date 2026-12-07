//! Camp upgrades owned by BOMBARD and TYRANT (36 ids).
//!
//! Every effect is transcribed from
//! `.local/recovered/content/champions/{bombard,tyrant}/upgrades/**/*.gd` and
//! the original `.tres` values embedded in the oracle catalogue dump. Original
//! evidence for the replay tests is captured with the oracle's JSON scenario
//! mode (`flock .local/oracle.lock bash tools/run-oracle.sh
//! legend-upgrade-scenario <scenario.json>`) and distilled into
//! `tests/legend-upgrade-knight_bombard_tyrant-oracle.jsonl`.
//!
//! Owned ids:
//! ```text
//!     "ANCIENT_CONDUIT", "BLACK_MAGIC", "BLASPHEMY", "CONQUERORS_HELM", "DARK_AURA", "DYNAMITE",
//!     "FIRECRACKERS", "FIRESTARTER", "HEAVYWEIGHT", "IMPACT_CRATER", "LANDMINES", "MUNITIONS_CACHE",
//!     "NOXSTEEL_PLATE", "OPTIMIZE", "PERFECT_BLACK", "PILLAGE", "QUAKE_BOOTS", "QUIETUS",
//!     "RECYCLE", "REVERB", "SABOTAGE", "SALTED_EARTH", "SELF_DESTRUCT", "SHADOWCLOAK",
//!     "SHORT_FUSE", "SIEGE_WAGON", "SOUL_ORB", "TAX", "TINKER_TOOLS", "TOTAL_WAR",
//!     "TRACER", "USURPER", "VOLCANICS", "WARHORN", "WARLORD_BANNER", "WRECKING_BALL",
//! ```
//!
//! Every id in this batch has an original capture and a Rust replay test; see
//! `data/upgrade-coverage-knight_bombard_tyrant.json`.

use super::{
    BasicDamageCtx, DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent,
};
use crate::legend::battle::Job;

/// First enemy index: the three party slots come first.
const ENEMY: usize = PARTY_SIZE;

/// Per-turn flag bits used by `UpgradeCtx::turn_flag` / `once_this_turn`.
const FLAG_WARHORN: u8 = 0;
const FLAG_TINKER: u8 = 1;

// ---------------------------------------------------------------------------
// Small board helpers. `Board` lives at the crate root, so its private fields
// are visible to this descendant module.
// ---------------------------------------------------------------------------

fn has_upgrade(ctx: &UpgradeCtx<'_>, id: &str) -> bool {
    ctx.battle()
        .upgrade_set()
        .entries()
        .iter()
        .any(|entry| entry.id == id)
}

/// `ChampionPassive_SpellReplacement.gd`: an upgrade that acquires a scroll
/// through one of its `spell_*` slots gets the pool-upgraded version when the
/// matching replacement upgrade is equipped.
fn replaced_spell(ctx: &UpgradeCtx<'_>, spell: &'static str) -> &'static str {
    let mut spell = spell;
    loop {
        let next = match spell {
            "SPELL_DETONATE" if has_upgrade(ctx, "DYNAMITE") => Some("SPELL_DETONATE_2"),
            "SPELL_REPULSE" if has_upgrade(ctx, "DARK_AURA") => Some("SPELL_REPULSE_2"),
            "SPELL_MIASMA" if has_upgrade(ctx, "BLACK_MAGIC") => Some("SPELL_DISTORTION"),
            "SPELL_QUELL" if has_upgrade(ctx, "SALTED_EARTH") => Some("SPELL_RAZE"),
            _ => None,
        };
        match next {
            Some(replacement) => spell = replacement,
            None => return spell,
        }
    }
}

/// TOTAL_WAR (`_alter_abilities`) adds `health_template_1` to every equipped
/// health-steal template. This covers the camp-upgrade steals implemented here;
/// scroll/skill health steals live in the engine and are tracked as a coverage
/// limitation.
fn steal_amount(ctx: &UpgradeCtx<'_>, slot: usize) -> u16 {
    let base = ctx.health_template(slot).unwrap_or(0);
    let bonus = if has_upgrade(ctx, "TOTAL_WAR") {
        super::catalog_entry("TOTAL_WAR").map_or(0, |data| data.health(slot).unwrap_or(0))
    } else {
        0
    };
    base.saturating_add(bonus)
}

fn living_units(battle: &super::LegendBattle) -> impl Iterator<Item = usize> + '_ {
    (0..battle.units().len()).filter(|&index| battle.units()[index].health != 0)
}

fn occupancy(battle: &super::LegendBattle) -> u32 {
    living_units(battle).fold(0, |mask, index| mask | (1 << battle.units()[index].tile))
}

fn tile_is_free(battle: &super::LegendBattle, tile: usize) -> bool {
    occupancy(battle) & (1 << tile) == 0 && battle.blocked_tiles() & (1 << tile) == 0
}

/// All living units adjacent to `index` (the original
/// `get_units_adjacent_to_unit` includes allies and enemies).
fn adjacent_units(ctx: &UpgradeCtx<'_>, index: usize) -> Vec<usize> {
    let battle = ctx.battle();
    let tile = usize::from(battle.units()[index].tile);
    let neighbors = battle.board().neighbors[tile];
    living_units(battle)
        .filter(|&other| other != index && neighbors & (1 << battle.units()[other].tile) != 0)
        .collect()
}

fn living_astrals(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    living_units(ctx.battle())
        .filter(|&index| ctx.unit(index).job().is_astral())
        .collect()
}

fn is_move(from: u8, destination: u8) -> bool {
    from != destination
}

/// Distance from the board centre, used to order candidate spawn tiles.
fn center_distance(battle: &super::LegendBattle, tile: usize) -> u8 {
    let center = battle
        .board()
        .coords
        .iter()
        .position(|coords| *coords == [3, 0])
        .expect("board centre");
    battle.board().distance[center][tile]
}

/// `MapController.get_empty_center_tiles`: empty tiles from the closest ring
/// outwards, drawn with the battle RNG.
fn empty_center_tiles(ctx: &mut UpgradeCtx<'_>, count: usize) -> Vec<u8> {
    let mut candidates: Vec<(u8, u8)> = ctx
        .empty_tiles()
        .into_iter()
        .map(|tile| (center_distance(ctx.battle(), usize::from(tile)), tile))
        .collect();
    candidates.sort_by_key(|&(distance, tile)| (distance, tile));
    let mut chosen = Vec::new();
    while chosen.len() < count && !candidates.is_empty() {
        let ring = candidates[0].0;
        let ring_len = candidates
            .iter()
            .take_while(|(distance, _)| *distance == ring)
            .count();
        let pick = ctx.rng_bounded(ring_len);
        chosen.push(candidates.remove(pick).1);
    }
    chosen
}

/// Spawn Bombs on central tiles (FIRESTARTER, MUNITIONS_CACHE). Returns the
/// spawned tiles.
fn spawn_center_bombs(ctx: &mut UpgradeCtx<'_>, count: usize) -> Vec<u8> {
    let tiles = empty_center_tiles(ctx, count);
    for tile in &tiles {
        ctx.spawn_minion(Job::BombMinion, *tile, 2);
    }
    tiles
}

/// Spawn Bombs on `tile` and each empty neighbour (IMPACT_CRATER). Returns the
/// number of spawned Bombs.
fn spawn_bombs_around(ctx: &mut UpgradeCtx<'_>, tile: u8) -> usize {
    let neighbors = ctx.battle().board().neighbors[usize::from(tile)];
    let mut tiles: Vec<u8> = (0..crate::TILE_COUNT)
        .filter(|&candidate| {
            (candidate == usize::from(tile) || neighbors & (1 << candidate) != 0)
                && tile_is_free(ctx.battle(), candidate)
        })
        .map(|candidate| candidate as u8)
        .collect();
    tiles.sort_unstable();
    for candidate in &tiles {
        ctx.spawn_minion(Job::BombMinion, *candidate, 2);
    }
    tiles.len()
}

/// `MapController.get_empty_edge_tiles`: prefer single-access edge tiles, then
/// two/three-access ones ordered by free neighbours. The original sorts by
/// reachable neighbours and prevents soft locks; this keeps the same shape
/// without the pathing connectivity probe.
fn spawn_edge_obstacles(ctx: &mut UpgradeCtx<'_>, count: usize) -> usize {
    let battle = ctx.battle();
    let blocked = battle.blocked_tiles();
    let mut candidates: Vec<(u32, u32, u8)> = ctx
        .empty_tiles()
        .into_iter()
        .map(|tile| {
            let neighbors = battle.board().neighbors[usize::from(tile)];
            let open = (neighbors & !blocked).count_ones();
            let free = (neighbors & !blocked & !occupancy(battle)).count_ones();
            (open, u32::MAX - free, tile)
        })
        .filter(|(open, _, _)| *open < 4)
        .collect();
    candidates.sort_unstable();
    let mut chosen = Vec::new();
    while chosen.len() < count && !candidates.is_empty() {
        let open = candidates[0].0;
        let tier_len = candidates
            .iter()
            .take_while(|(candidate, _, _)| *candidate == open)
            .count();
        let pick = ctx.rng_bounded(tier_len);
        chosen.push(candidates.remove(pick).2);
    }
    let mask = chosen.iter().fold(0u32, |mask, tile| mask | (1 << tile));
    ctx.add_obstacles(mask);
    chosen.len()
}

// ---------------------------------------------------------------------------
// Stat / ability passes
// ---------------------------------------------------------------------------

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    // ChampionPassive_Heavyweight.gd::_alter_unit_stats.
    if ctx.id() == "HEAVYWEIGHT" {
        let amount = ctx.health_template(1).unwrap_or(0);
        ctx.add_max_health(ctx.owner, amount as i16);
    }
}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        // ChampionPassive_Heavyweight.gd::_alter_abilities:
        // every skill of the actor can path through obstacles.
        "HEAVYWEIGHT" => ctx.set_ignore_obstacles(ctx.owner, true),
        // ChampionPassive_MunitionsCache.gd / ChampionPassive_ShortFuse.gd:
        // every Bomb minion's blast damage gains `damage_template_1`.
        "MUNITIONS_CACHE" | "SHORT_FUSE" => {
            ctx.add_bomb_damage(ctx.damage_template(1).unwrap_or(0));
            if ctx.id() == "SHORT_FUSE" {
                ctx.enable_execute_death_responses();
            }
        }
        // Master of explosives: executed Bomb minions run their blast.
        "SABOTAGE" => ctx.enable_execute_death_responses(),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Event responses
// ---------------------------------------------------------------------------

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if matches!(event, UpgradeEvent::BattleStart) {
        // Per-upgrade memory already starts fresh with the battle; nothing to
        // reset explicitly except the scratch counters kept below.
        if ctx.id() == "QUIETUS" || ctx.id() == "SOUL_ORB" || ctx.id() == "ANCIENT_CONDUIT" {
            ctx.set_scratch(0);
        }
        if ctx.id() == "BLACK_MAGIC" {
            // Remaining scroll slots at battle start. The battle mirror is
            // synced before BattleStart; it is not updated by cast_scroll, so
            // every SpellCast decrements this counter instead.
            ctx.set_scratch(4 - ctx.scroll_slots_free() as i32);
        }
    }
    match (ctx.id(), event) {
        // ---- Bombard -------------------------------------------------------
        ("HEAVYWEIGHT", UpgradeEvent::BattleStart) => {
            let count = ctx
                .resource_template(1)
                .map_or(0, |template| template.value.max(0) as usize);
            count != 0 && spawn_edge_obstacles(ctx, count) != 0
        }
        ("SABOTAGE", UpgradeEvent::MinionWave { spawned }) => sabotage(ctx, spawned),
        ("BLACK_MAGIC", UpgradeEvent::BattleEnd { victory }) => black_magic(ctx, *victory),
        ("BLACK_MAGIC", UpgradeEvent::SpellCast { .. }) => black_magic_cast(ctx),
        (
            "LANDMINES",
            UpgradeEvent::SkillExecution {
                actor,
                from_tile,
                destination,
                ..
            },
        ) => landmines(ctx, *actor, *from_tile, *destination),
        (
            "QUAKE_BOOTS",
            UpgradeEvent::SkillExecution {
                actor,
                from_tile,
                destination,
                moved,
                ..
            },
        ) => quake_boots(ctx, *actor, *from_tile, *destination, moved),
        (
            "WRECKING_BALL",
            UpgradeEvent::SkillExecution {
                actor, path_len, ..
            },
        ) => wrecking_ball(ctx, *actor, *path_len),
        ("RECYCLE", UpgradeEvent::UnitExecution { unit }) => recycle(ctx, *unit),
        ("TINKER_TOOLS", UpgradeEvent::ObstacleDestruction { tiles }) => tinker_tools(ctx, *tiles),
        ("FIRESTARTER", UpgradeEvent::SpellCast { power, .. }) => firestarter(ctx, *power),
        ("IMPACT_CRATER", UpgradeEvent::Death { unit, cause, .. }) => {
            impact_crater(ctx, *unit, cause)
        }
        ("MUNITIONS_CACHE", UpgradeEvent::TurnStart) => munitions_cache(ctx),
        ("SHORT_FUSE", UpgradeEvent::EnemySpawn { unit }) => short_fuse(ctx, *unit),
        (
            "REVERB",
            UpgradeEvent::Damage {
                target,
                amount,
                cause,
                ..
            },
        ) => reverb(ctx, *target, *amount, cause),
        (
            "SELF_DESTRUCT",
            UpgradeEvent::Death {
                unit,
                cause,
                overkill: _,
                ..
            },
        ) => self_destruct(ctx, *unit, cause),
        ("FIRECRACKERS", UpgradeEvent::Death { unit, cause, .. }) => {
            firecrackers(ctx, *unit, cause)
        }
        (
            "TRACER",
            UpgradeEvent::Damage {
                target,
                amount,
                cause,
                ..
            },
        ) => tracer(ctx, *target, *amount, cause),
        // ---- Bombard/Tyrant skill replacements -----------------------------
        // ---- Tyrant --------------------------------------------------------
        ("CONQUERORS_HELM", UpgradeEvent::TurnEnd) => conquerors_helm(ctx),
        ("NOXSTEEL_PLATE", UpgradeEvent::ModifierChange { .. }) => noxsteel_plate(ctx, event),
        ("BLASPHEMY", UpgradeEvent::Death { unit, .. }) => blasphemy(ctx, *unit),
        ("PILLAGE", UpgradeEvent::Death { unit, cause, .. }) => pillage(ctx, *unit, cause),
        ("QUIETUS", UpgradeEvent::MinionActionAggregate { deaths, .. }) => quietus(ctx, deaths),
        ("QUIETUS", UpgradeEvent::Death { unit, cause, .. }) => quietus_death(ctx, *unit, cause),
        ("QUIETUS", UpgradeEvent::SpellCast { .. }) => quietus_cast(ctx),
        ("SOUL_ORB", UpgradeEvent::MinionActionAggregate { deaths, .. }) => soul_orb(ctx, deaths),
        ("SOUL_ORB", UpgradeEvent::Death { unit, cause, .. }) => soul_orb_death(ctx, *unit, cause),
        ("SOUL_ORB", UpgradeEvent::SpellCast { .. }) => soul_orb_cast(ctx),
        ("TAX", UpgradeEvent::SpellCast { damaged, .. }) => tax(ctx, damaged),
        (
            "WARLORD_BANNER",
            UpgradeEvent::Death {
                unit,
                cause,
                overkill,
                ..
            },
        ) => warlord_banner(ctx, *unit, cause, *overkill),
        ("SHADOWCLOAK", UpgradeEvent::TurnEnd) => shadowcloak(ctx),
        ("SIEGE_WAGON", UpgradeEvent::TurnEnd) => siege_wagon(ctx),
        ("VOLCANICS", UpgradeEvent::TurnEnd) => volcanics(ctx),
        ("WARHORN", UpgradeEvent::SpellCast { spell, .. }) => warhorn(ctx, spell),
        (
            "ANCIENT_CONDUIT",
            UpgradeEvent::Damage {
                target,
                amount,
                cause,
                ..
            },
        ) => ancient_conduit_damage(ctx, *target, *amount, cause),
        ("ANCIENT_CONDUIT", UpgradeEvent::SkillExecution { skill, .. }) => {
            ancient_conduit_action(ctx, skill)
        }
        // ---- multi-turn counters -------------------------------------------
        (_, UpgradeEvent::TurnStart) => {
            if ctx.id() == "QUIETUS" || ctx.id() == "SOUL_ORB" || ctx.id() == "ANCIENT_CONDUIT" {
                ctx.set_scratch(0);
            }
            false
        }
        (_, UpgradeEvent::SkillExecution { .. }) => {
            if ctx.id() == "QUIETUS" || ctx.id() == "SOUL_ORB" {
                ctx.set_scratch(0);
            }
            false
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Bombard
// ---------------------------------------------------------------------------

/// `ChampionPassive_Sabotage.gd`: at the end of the minion wave, execute one
/// random minion spawned by the wave.
fn sabotage(ctx: &mut UpgradeCtx<'_>, spawned: &[usize]) -> bool {
    if spawned.is_empty() {
        return false;
    }
    let index = spawned[ctx.rng_bounded(spawned.len())];
    ctx.execute(index);
    true
}

/// `ChampionPassive_Landmines.gd`: after a Bombard move, spawn a Bomb on the
/// departed tile when it is empty.
fn landmines(ctx: &mut UpgradeCtx<'_>, actor: usize, from_tile: u8, destination: u8) -> bool {
    if actor != ctx.owner || !is_move(from_tile, destination) {
        return false;
    }
    if !tile_is_free(ctx.battle(), usize::from(from_tile)) {
        return false;
    }
    ctx.spawn_minion(Job::BombMinion, from_tile, 2);
    true
}

/// `ChampionPassive_QuakeBoots.gd`: after a Bombard move, execute displaced
/// minions and destroy the obstacles adjacent to Bombard.
fn quake_boots(
    ctx: &mut UpgradeCtx<'_>,
    actor: usize,
    from_tile: u8,
    destination: u8,
    moved: &[usize],
) -> bool {
    if actor != ctx.owner || !is_move(from_tile, destination) {
        return false;
    }
    let minions: Vec<usize> = moved
        .iter()
        .copied()
        .filter(|&index| ctx.unit(index).health() != 0 && ctx.unit(index).job().is_minion())
        .collect();
    for minion in minions {
        ctx.execute(minion);
    }
    let tile = usize::from(ctx.unit(ctx.owner).tile());
    let obstacles = ctx.battle().blocked_tiles() & ctx.battle().board().neighbors[tile];
    let destroyed = ctx.destroy_obstacles(obstacles);
    destroyed != 0 || !moved.is_empty()
}

/// `ChampionPassive_WreckingBall.gd`: a move of at least `resource_template_2`
/// tiles applies Speed Down and lets Bombard move again. The framework's
/// modifier enum has no Speed Down variant, so the stat edit is applied
/// directly through `add_move_range` (permanent for the battle, like the
/// modifier in this upgrade's flow).
fn wrecking_ball(ctx: &mut UpgradeCtx<'_>, actor: usize, path_len: u8) -> bool {
    if actor != ctx.owner {
        return false;
    }
    let threshold = ctx
        .resource_template(2)
        .map_or(0, |template| template.value.max(0) as u8);
    let slow = ctx
        .resource_template(1)
        .map_or(0, |template| template.value.max(0));
    if path_len < threshold {
        return false;
    }
    if slow != 0 {
        ctx.add_move_range(ctx.owner, -slow);
    }
    ctx.allow_move_again(ctx.owner)
}

/// `ChampionPassive_Recycle.gd`: a minion killed by an execute leaves a Bomb on
/// its tile.
fn recycle(ctx: &mut UpgradeCtx<'_>, unit: usize) -> bool {
    if !ctx.unit(unit).job().is_minion() || ctx.unit(unit).health() != 0 {
        return false;
    }
    let tile = ctx.unit(unit).tile();
    if !tile_is_free(ctx.battle(), usize::from(tile)) {
        return false;
    }
    ctx.spawn_minion(Job::BombMinion, tile, 2);
    true
}

/// `ChampionPassive_TinkerTools.gd`: the first obstacle destruction of a turn
/// grants `spell_1` (once per turn, with an empty inventory slot).
fn tinker_tools(ctx: &mut UpgradeCtx<'_>, tiles: u32) -> bool {
    if tiles == 0 || !ctx.once_this_turn(FLAG_TINKER) {
        return false;
    }
    let spell = replaced_spell(ctx, "SPELL_DETONATE");
    ctx.gain_scroll_if_room(spell)
}

/// `ChampionPassive_Firestarter.gd`: a level-3 scroll spawns a Bomb on a random
/// central tile.
fn firestarter(ctx: &mut UpgradeCtx<'_>, power: u16) -> bool {
    if power != 3 {
        return false;
    }
    !spawn_center_bombs(ctx, 1).is_empty()
}

/// `ChampionPassive_ImpactCrater.gd`: every astral killed by a scroll spawns
/// Bombs on its tile and adjacent empty tiles. The original aggregates the
/// deaths of the enclosing `SpellCast`; this responds to the same deaths with
/// the scroll/bomb cause.
fn impact_crater(ctx: &mut UpgradeCtx<'_>, unit: usize, cause: &DamageSource) -> bool {
    if unit < ENEMY || !ctx.unit(unit).job().is_astral() {
        return false;
    }
    if !matches!(cause, DamageSource::Scroll(_) | DamageSource::Bomb) {
        return false;
    }
    let tile = ctx.unit(unit).tile();
    spawn_bombs_around(ctx, tile) != 0
}

/// `ChampionPassive_MunitionsCache.gd`: at the start of turn 2, spawn
/// `resource_template_1` Bombs on random central tiles.
fn munitions_cache(ctx: &mut UpgradeCtx<'_>) -> bool {
    if ctx.turn() != 2 {
        return false;
    }
    let count = ctx
        .resource_template(1)
        .map_or(0, |template| template.value.max(0) as usize);
    count != 0 && !spawn_center_bombs(ctx, count).is_empty()
}

/// `ChampionPassive_ShortFuse.gd`: a Bomb that spawns adjacent to an astral is
/// immediately executed.
fn short_fuse(ctx: &mut UpgradeCtx<'_>, unit: usize) -> bool {
    if ctx.unit(unit).job() != Job::BombMinion || ctx.unit(unit).health() == 0 {
        return false;
    }
    let adjacent_astral = adjacent_units(ctx, unit)
        .into_iter()
        .any(|index| ctx.unit(index).job().is_astral());
    if !adjacent_astral {
        return false;
    }
    ctx.execute(unit);
    true
}

/// `ChampionPassive_Reverb.gd`: after an astral action damaged Bombard, deal
/// `damage_template_1` to every adjacent enemy.
fn reverb(ctx: &mut UpgradeCtx<'_>, target: usize, amount: u16, cause: &DamageSource) -> bool {
    let attacker = match cause {
        DamageSource::Astral(actor) => *actor,
        _ => return false,
    };
    if target != ctx.owner || amount == 0 || attacker >= ctx.units().len() {
        return false;
    }
    let damage = ctx.damage_template(1).unwrap_or(0);
    let targets: Vec<usize> = adjacent_units(ctx, ctx.owner)
        .into_iter()
        .filter(|&index| index >= ENEMY)
        .collect();
    if targets.is_empty() {
        return false;
    }
    for target in targets {
        ctx.damage(target, damage);
    }
    true
}

/// `ChampionPassive_SelfDestruct.gd`: when Bombard dies to an astral action,
/// the killer takes `damage_template_1`.
fn self_destruct(ctx: &mut UpgradeCtx<'_>, unit: usize, cause: &DamageSource) -> bool {
    if unit != ctx.owner {
        return false;
    }
    let killer = match cause {
        DamageSource::Astral(index) => *index,
        DamageSource::Basic(index) | DamageSource::Summon(index) if *index >= ENEMY => *index,
        _ => return false,
    };
    if killer >= ctx.units().len() || ctx.unit(killer).health() == 0 {
        return false;
    }
    let damage = ctx.damage_template(1).unwrap_or(0);
    ctx.damage(killer, damage);
    true
}

/// `ChampionPassive_Firecrackers.gd`: a non-Bomb minion killed by a Bomb blast
/// leaves a Bomb in its place.
fn firecrackers(ctx: &mut UpgradeCtx<'_>, unit: usize, cause: &DamageSource) -> bool {
    if !matches!(cause, DamageSource::Bomb) {
        return false;
    }
    let job = ctx.unit(unit).job();
    if !job.is_minion() || job == Job::BombMinion || ctx.unit(unit).health() != 0 {
        return false;
    }
    let tile = ctx.unit(unit).tile();
    if !tile_is_free(ctx.battle(), usize::from(tile)) {
        return false;
    }
    ctx.spawn_minion(Job::BombMinion, tile, 2);
    true
}

/// `ChampionPassive_Tracer.gd`: an astral damaged by a Bomb gains
/// `modifier_template_1` (MARK 1).
fn tracer(ctx: &mut UpgradeCtx<'_>, target: usize, amount: u16, cause: &DamageSource) -> bool {
    if !matches!(cause, DamageSource::Bomb) || amount == 0 {
        return false;
    }
    if ctx.unit(target).health() == 0 || !ctx.unit(target).job().is_astral() {
        return false;
    }
    let value = ctx
        .modifier_template(1)
        .map_or(0, |template| template.value);
    ctx.add_modifier(target, Modifier::Mark, value);
    true
}

// ---------------------------------------------------------------------------
// Tyrant
// ---------------------------------------------------------------------------

/// `ChampionPassive_ConquerorsHelm.gd`: at turn end, steal `health_template_1`
/// from every adjacent unit (allies included, as in the original).
fn conquerors_helm(ctx: &mut UpgradeCtx<'_>) -> bool {
    let targets = adjacent_units(ctx, ctx.owner);
    if targets.is_empty() {
        return false;
    }
    let amount = steal_amount(ctx, 1);
    let mut stolen = 0;
    for target in targets {
        stolen += ctx.steal_health(target, amount);
    }
    stolen != 0 || amount == 0
}

/// `ChampionPassive_NoxsteelPlate.gd`: when Tyrant gains Haste, steal
/// `health_template_1` from adjacent units.
fn noxsteel_plate(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::ModifierChange {
        unit,
        modifier,
        value,
        ..
    } = event
    else {
        return false;
    };
    if *unit != ctx.owner || *modifier != Modifier::Haste || *value <= 0 {
        return false;
    }
    let targets = adjacent_units(ctx, ctx.owner);
    if targets.is_empty() {
        return false;
    }
    let amount = steal_amount(ctx, 1);
    let mut stolen = 0;
    for target in targets {
        stolen += ctx.steal_health(target, amount);
    }
    stolen != 0
}

/// `ChampionPassive_Blasphemy.gd`: heal Tyrant by the max health of every Soul
/// that dies.
fn blasphemy(ctx: &mut UpgradeCtx<'_>, unit: usize) -> bool {
    if ctx.unit(unit).job() != Job::SoulMinion || ctx.unit(unit).health() != 0 {
        return false;
    }
    let heal = ctx.unit(unit).max_health();
    ctx.heal(ctx.owner, heal) != 0
}

/// `ChampionPassive_Pillage.gd`: when an astral dies, steal `health_template_1`
/// from its adjacent astrals and destroy its adjacent obstacles.
fn pillage(ctx: &mut UpgradeCtx<'_>, unit: usize, _cause: &DamageSource) -> bool {
    if unit < ENEMY || !ctx.unit(unit).job().is_astral() {
        return false;
    }
    let battle = ctx.battle();
    let tile = usize::from(battle.units()[unit].tile);
    let area = battle.board().neighbors[tile];
    let targets: Vec<usize> = (ENEMY..battle.units().len())
        .filter(|&index| {
            battle.units()[index].health != 0
                && battle.units()[index].job.is_astral()
                && area & (1 << battle.units()[index].tile) != 0
        })
        .collect();
    let obstacles = ctx.battle().blocked_tiles() & area;
    if targets.is_empty() && obstacles == 0 {
        return false;
    }
    if obstacles != 0 {
        ctx.destroy_obstacles(obstacles);
    }
    let amount = steal_amount(ctx, 1);
    for target in targets {
        ctx.steal_health(target, amount);
    }
    true
}

/// `ChampionPassive_Quietus.gd`: two or more minion deaths in one action steal
/// `health_template_1` from every astral.
fn quietus(ctx: &mut UpgradeCtx<'_>, deaths: &[usize]) -> bool {
    let minion_deaths = deaths
        .iter()
        .filter(|&&unit| ctx.unit(unit).job().is_minion())
        .count();
    if minion_deaths < 2 {
        return false;
    }
    quietus_steal(ctx)
}

fn quietus_steal(ctx: &mut UpgradeCtx<'_>) -> bool {
    let targets = living_astrals(ctx);
    if targets.is_empty() {
        return false;
    }
    let amount = steal_amount(ctx, 1);
    let mut stolen = 0;
    for target in targets {
        stolen += ctx.steal_health(target, amount);
    }
    stolen != 0 || amount == 0
}

/// Scroll deaths are not wrapped in a `MinionActionAggregate` in this engine,
/// so the cast path counts the deaths caused by the scroll/bomb chain.
fn quietus_death(ctx: &mut UpgradeCtx<'_>, unit: usize, cause: &DamageSource) -> bool {
    if !matches!(cause, DamageSource::Scroll(_) | DamageSource::Bomb)
        || !ctx.unit(unit).job().is_minion()
    {
        return false;
    }
    ctx.add_scratch(1);
    false
}

fn quietus_cast(ctx: &mut UpgradeCtx<'_>) -> bool {
    let deaths = ctx.scratch();
    ctx.set_scratch(0);
    if deaths < 2 {
        return false;
    }
    quietus_steal(ctx)
}

/// `ChampionPassive_SoulOrb.gd`: two or more astral deaths in one action grant
/// `spell_1`.
fn soul_orb(ctx: &mut UpgradeCtx<'_>, deaths: &[usize]) -> bool {
    let astral_deaths = deaths
        .iter()
        .filter(|&&unit| unit >= ENEMY && ctx.unit(unit).job().is_astral())
        .count();
    if astral_deaths < 2 {
        return false;
    }
    soul_orb_grant(ctx)
}

fn soul_orb_grant(ctx: &mut UpgradeCtx<'_>) -> bool {
    let spell = replaced_spell(ctx, "SPELL_MIASMA");
    ctx.gain_scroll_if_room(spell)
}

fn soul_orb_death(ctx: &mut UpgradeCtx<'_>, unit: usize, cause: &DamageSource) -> bool {
    if !matches!(cause, DamageSource::Scroll(_) | DamageSource::Bomb)
        || unit < ENEMY
        || !ctx.unit(unit).job().is_astral()
    {
        return false;
    }
    ctx.add_scratch(1);
    false
}

fn soul_orb_cast(ctx: &mut UpgradeCtx<'_>) -> bool {
    let deaths = ctx.scratch();
    ctx.set_scratch(0);
    if deaths < 2 {
        return false;
    }
    soul_orb_grant(ctx)
}

/// `ChampionPassive_Tax.gd`: steal `health_template_1` from every astral
/// damaged by the scroll.
fn tax(ctx: &mut UpgradeCtx<'_>, damaged: &[usize]) -> bool {
    let targets: Vec<usize> = damaged
        .iter()
        .copied()
        .filter(|&index| {
            ctx.unit(index).health() != 0 && index >= ENEMY && ctx.unit(index).job().is_astral()
        })
        .collect();
    if targets.is_empty() {
        return false;
    }
    let amount = steal_amount(ctx, 1);
    let mut stolen = 0;
    for target in targets {
        stolen += ctx.steal_health(target, amount);
    }
    stolen != 0
}

/// `ChampionPassive_WarlordBanner.gd`: an astral death with at least
/// `resource_template_1` (3) overkill grants `spell_1`. The original also casts
/// the spell immediately; the framework has no in-event cast entry point, so
/// only the grant is modelled.
/// `ChampionPassive_BlackMagic.gd`: on a victory with an empty scroll
/// inventory, gain `spell_2` (DISTORTION) after the last Astral death.
///
/// The battle scroll mirror is only synced by the campaign after the action,
/// so `ctx.has_any_scroll()` is stale while a scroll resolves. `scratch`
/// tracks the number of scrolls left (set at BattleStart, decremented on every
/// SpellCast); `-1` marks the grant so the BattleEnd/SpellCast paths cannot
/// fire twice.
fn black_magic(ctx: &mut UpgradeCtx<'_>, victory: bool) -> bool {
    // The scroll that secured the victory is consumed by the party but is
    // still present in the battle mirror, so at most one slot may remain at
    // this point. A non-scroll victory with exactly one scroll left cannot be
    // distinguished until the mirror is synced after the action.
    if !victory || ctx.scratch() < 0 || ctx.scratch() > 1 || ctx.battle().outcome() as u8 != 1 {
        return false;
    }
    black_magic_grant(ctx)
}

fn black_magic_cast(ctx: &mut UpgradeCtx<'_>) -> bool {
    let left = ctx.scratch();
    if left < 0 {
        return false;
    }
    let remaining = left.saturating_sub(1);
    ctx.set_scratch(remaining);
    if remaining != 0 || ctx.battle().outcome() as u8 != 1 {
        return false;
    }
    black_magic_grant(ctx)
}

fn black_magic_grant(ctx: &mut UpgradeCtx<'_>) -> bool {
    if ctx.scratch() < 0 {
        return false;
    }
    let spell = replaced_spell(ctx, "SPELL_DISTORTION");
    // The inventory is empty in the original; the battle mirror is stale here,
    // so queue the scroll directly (the campaign drains it after the battle).
    ctx.gain_scroll(spell);
    ctx.set_scratch(-1);
    true
}

fn warlord_banner(
    ctx: &mut UpgradeCtx<'_>,
    unit: usize,
    _cause: &DamageSource,
    overkill: u16,
) -> bool {
    if unit < ENEMY || !ctx.unit(unit).job().is_astral() {
        return false;
    }
    let threshold = ctx
        .resource_template(1)
        .map_or(0, |template| template.value.max(0) as u16);
    if overkill == 0 || overkill < threshold {
        return false;
    }
    let spell = replaced_spell(ctx, "SPELL_QUELL");
    // Original: gain the scroll, then cast it immediately when it can be used.
    if ctx.battle().can_cast_scroll(spell) {
        ctx.cast_scroll_now(spell);
        return true;
    }
    ctx.gain_scroll_if_room(spell)
}

/// `ChampionPassive_Shadowcloak.gd`: at turn end, gain `spell_1` when an astral
/// is adjacent to Tyrant.
fn shadowcloak(ctx: &mut UpgradeCtx<'_>) -> bool {
    if !adjacent_units(ctx, ctx.owner)
        .into_iter()
        .any(|index| ctx.unit(index).job().is_astral())
    {
        return false;
    }
    let spell = replaced_spell(ctx, "SPELL_REPULSE");
    ctx.gain_scroll_if_room(spell)
}

/// `ChampionPassive_SiegeWagon.gd`: at turn end, damage one random astral whose
/// health is lower than Tyrant's by `damage_template_1`.
fn siege_wagon(ctx: &mut UpgradeCtx<'_>) -> bool {
    let owner_health = ctx.unit(ctx.owner).health();
    let candidates: Vec<usize> = living_astrals(ctx)
        .into_iter()
        .filter(|&index| ctx.unit(index).health() < owner_health)
        .collect();
    if candidates.is_empty() {
        return false;
    }
    let amount = ctx.damage_template(1).unwrap_or(0);
    let target = candidates[ctx.rng_bounded(candidates.len())];
    ctx.damage(target, amount);
    true
}

/// `ChampionPassive_Volcanics.gd`: at turn end destroy every obstacle adjacent
/// to a champion; when at least `resource_template_1` (2) obstacles are
/// destroyed, gain `spell_1`.
fn volcanics(ctx: &mut UpgradeCtx<'_>) -> bool {
    let mut area = 0u32;
    for champion in 0..PARTY_SIZE {
        if ctx.unit(champion).health() != 0 {
            area |= ctx.battle().board().neighbors[usize::from(ctx.unit(champion).tile())];
        }
    }
    let obstacles = area & ctx.battle().blocked_tiles();
    if obstacles == 0 {
        return false;
    }
    let destroyed = ctx.destroy_obstacles(obstacles);
    let threshold = ctx
        .resource_template(1)
        .map_or(0, |template| template.value.max(0) as u32);
    if destroyed >= threshold {
        let spell = replaced_spell(ctx, "SPELL_SALVO");
        ctx.gain_scroll_if_room(spell);
    }
    true
}

/// `ChampionPassive_Warhorn.gd`: the very first player scroll of the battle
/// (no champion action yet, first spell) deals `damage_template_1` to every
/// champion and grants a copy of the scroll.
fn warhorn(ctx: &mut UpgradeCtx<'_>, spell: &'static str) -> bool {
    if ctx.action_count() != 0 || ctx.turn_flag(FLAG_WARHORN) {
        return false;
    }
    ctx.set_turn_flag(FLAG_WARHORN);
    let amount = ctx.damage_template(1).unwrap_or(0);
    let champions: Vec<usize> = ctx.living_champions().collect();
    for champion in champions {
        ctx.damage(champion, amount);
    }
    ctx.gain_scroll_if_room(spell)
}

/// `ChampionPassive_AncientConduit.gd`: a summon action that damaged Tyrant
/// deals each of those damage amounts to every astral.
fn ancient_conduit_damage(
    ctx: &mut UpgradeCtx<'_>,
    target: usize,
    amount: u16,
    cause: &DamageSource,
) -> bool {
    if target != ctx.owner || amount == 0 {
        return false;
    }
    if !matches!(cause, DamageSource::Summon(_)) {
        return false;
    }
    // The original repeats each Damage that is a direct child of the summon's
    // SkillExecution. The actor can also take a deeper death-passive blast
    // (e.g. the executed Air Minion), which the flat event stream cannot
    // distinguish; the largest qualifying hit is the summon's own self-damage.
    ctx.set_scratch(ctx.scratch().max(i32::from(amount)));
    false
}

fn ancient_conduit_action(ctx: &mut UpgradeCtx<'_>, skill: &SkillKind) -> bool {
    if !matches!(skill, SkillKind::Summon(_)) {
        ctx.set_scratch(0);
        return false;
    }
    let amount = ctx.scratch();
    ctx.set_scratch(0);
    if amount <= 0 {
        return false;
    }
    let amount = amount.min(i32::from(u16::MAX)) as u16;
    for target in living_astrals(ctx) {
        ctx.damage(target, amount);
    }
    ctx.battle.check_outcome();
    true
}

// ---------------------------------------------------------------------------
// Basic-skill replacement / damage edits
// ---------------------------------------------------------------------------

pub(super) fn basic_tiles(
    _battle: &super::LegendBattle,
    _actor: usize,
    _upgrade: &'static str,
    tiles: u32,
) -> u32 {
    // OPTIMIZE and USURPER keep the base targeting; only damage changes.
    tiles
}

/// `Skill_BombardOptimize.gd`: the Bombard damage formula counts adjacent
/// blocked tiles in addition to adjacent units. The base array already carries
/// the unit count, so add one damage per adjacent obstacle for each target.
fn optimize(ctx: &mut BasicDamageCtx<'_>) {
    let blocked = ctx.battle.blocked_tiles();
    for tile in 0..crate::TILE_COUNT {
        if ctx.damage[tile] == 0 {
            continue;
        }
        let obstacles = (blocked & ctx.battle.board().neighbors[tile]).count_ones() as u16;
        ctx.damage[tile] = ctx.damage[tile].saturating_add(obstacles);
    }
}

/// `Skill_Tyrant_Usurper.gd`: the skill is piercing and deals
/// `damage_template_2` (2) extra to targets whose health exceeds the Tyrant's.
fn usurper(ctx: &mut BasicDamageCtx<'_>) {
    ctx.piercing = true;
    let actor_health = ctx.battle.units()[ctx.actor].health;
    let extra = 2;
    for tile in 0..crate::TILE_COUNT {
        if ctx.damage[tile] == 0 {
            continue;
        }
        let stronger = ctx.battle.units().iter().any(|unit| {
            unit.health != 0 && usize::from(unit.tile) == tile && unit.health > actor_health
        });
        if stronger {
            ctx.damage[tile] = ctx.damage[tile].saturating_add(extra);
        }
    }
}

pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("OPTIMIZE") => optimize(ctx),
        Some("USURPER") => usurper(ctx),
        _ => {}
    }
}

/// `ChampionPassive_PerfectBlack.gd`: every player scroll damage event becomes
/// piercing (`Event.is_piercing = true`), so the intercept asks the engine for
/// the piercing override without cancelling the damage.
pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, _amount: &mut u16) -> bool {
    if ctx.id() == "PERFECT_BLACK"
        && let UpgradeEvent::Damage {
            cause: DamageSource::Scroll(_),
            ..
        } = event
    {
        ctx.request_piercing(true);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legend::{LegendBattle, LegendEncounter, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    fn records() -> Vec<Value> {
        include_str!("../../../tests/legend-upgrade-knight_bombard_tyrant-oracle.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn record(case: &str, variant: &str) -> Value {
        records()
            .into_iter()
            .find(|record| record["case"] == case && record["variant"] == variant)
            .unwrap_or_else(|| panic!("missing oracle record {case}/{variant}"))
    }

    fn static_text(text: &str) -> &'static str {
        Box::leak(text.to_owned().into_boxed_str())
    }

    fn static_job(id: &str) -> &'static str {
        Job::champion_for_id(id)
            .unwrap_or_else(|| panic!("unknown champion job {id}"))
            .id()
    }

    fn static_upgrade(id: &str) -> &'static str {
        super::super::catalog_entry(id)
            .unwrap_or_else(|| panic!("unknown upgrade {id}"))
            .id
            .as_str()
    }

    fn seed(record: &Value) -> u64 {
        record["seed"].as_u64().unwrap()
    }

    fn job_id(name: &str) -> String {
        format!("{}_JOB", name.to_uppercase())
    }

    fn jobs(record: &Value) -> [&'static str; PARTY_SIZE] {
        std::array::from_fn(|index| static_job(&job_id(record["roster"][index].as_str().unwrap())))
    }

    fn party_for(record: &Value) -> LegendParty {
        let leader = record["leader"].as_u64().unwrap() as usize;
        let mut party = LegendParty::new(seed(record), jobs(record), leader, false).unwrap();
        // The probe drafts the leader's signature summon into slot 0; injected
        // `summons` entries therefore start at slot 1.
        let mut slots: [Option<&'static str>; 4] = [None; 4];
        for (index, slot) in record["inventory"].as_array().unwrap().iter().enumerate() {
            if let Some(spell) = slot.as_str() {
                slots[index] = Some(static_text(spell));
            }
        }
        party.set_scrolls_for_fixture(slots);
        for pair in record["equip"].as_array().unwrap() {
            party.equip_for_fixture(
                static_job(pair[0].as_str().unwrap()),
                static_upgrade(pair[1].as_str().unwrap()),
            );
        }
        for summon in record["summons"].as_array().unwrap() {
            let owner = match &summon[0] {
                Value::Number(number) => number.as_u64().unwrap() as usize,
                value => jobs(record)
                    .iter()
                    .position(|job| *job == static_job(&job_id(value.as_str().unwrap())))
                    .expect("summon owner in the roster"),
            };
            party.add_summon_for_fixture(owner, static_text(summon[1].as_str().unwrap()));
        }
        party
    }

    fn setup_for(record: &Value) -> LegendEncounter {
        let setup = LegendSetup::from_seed(seed(record))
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

    fn preset_targets(battle: &LegendBattle, target: &str) -> Vec<usize> {
        let living: Vec<usize> = (0..battle.units().len())
            .filter(|&index| battle.units()[index].health != 0)
            .collect();
        let astrals: Vec<usize> = living
            .iter()
            .copied()
            .filter(|&index| battle.units()[index].job.is_astral())
            .collect();
        let minions: Vec<usize> = living
            .iter()
            .copied()
            .filter(|&index| battle.units()[index].job.is_minion())
            .collect();
        match target {
            "all_champions" => (0..PARTY_SIZE)
                .filter(|&index| battle.units()[index].health != 0)
                .collect(),
            "all_astrals" => astrals,
            "all_units" => living,
            "champion:0" => vec![0],
            "champion:1" => vec![1],
            "champion:2" => vec![2],
            _ if target.starts_with("enemy:") => {
                let index: usize = target["enemy:".len()..].parse().unwrap();
                astrals.get(index).copied().into_iter().collect()
            }
            _ if target.starts_with("minion:") => {
                let index: usize = target["minion:".len()..].parse().unwrap();
                minions.get(index).copied().into_iter().collect()
            }
            _ => living
                .into_iter()
                .filter(|&index| battle.units()[index].job_id() == target)
                .collect(),
        }
    }

    fn apply_presets(record: &Value, battle: &mut LegendBattle) {
        for preset in record["presets"].as_array().unwrap() {
            let targets = preset_targets(battle, preset["target"].as_str().unwrap());
            assert!(
                !targets.is_empty(),
                "preset target {} matched no unit",
                preset["target"]
            );
            for index in targets {
                if let Some(hp) = preset["hp"].as_u64() {
                    let maximum = battle.units()[index].max_health();
                    battle.units_mut()[index].health = (hp as u16).clamp(1, maximum);
                }
                if let Some(modifiers) = preset["modifiers"].as_object() {
                    for (id, value) in modifiers {
                        let value = value.as_i64().unwrap_or(0) as i16;
                        let unit = &mut battle.units_mut()[index];
                        match id.as_str() {
                            "REVENGE" => unit.revenge = value.max(0) as u16,
                            "MARK" => unit.mark = value.max(0) as u16,
                            "PROTECT" => unit.protect = value > 0,
                            "HASTE" => unit.haste = value.max(0) as u16,
                            "SPEED_UP" => unit.speed_up = value.max(0) as u16,
                            "FATIGUE" => unit.fatigue = value > 0,
                            other => panic!("unsupported preset modifier {other}"),
                        }
                    }
                }
            }
        }
    }

    fn battle_for(record: &Value) -> (LegendBattle, LegendParty) {
        let mut party = party_for(record);
        let setup = setup_for(record);
        // The probe applies presets after the minion wave and before TurnStart.
        // This engine has no injection point after the wave, so presets are
        // applied after turn start; none of the fixtures below depend on a
        // TurnStart response in between.
        let mut battle = LegendBattle::from_party(
            setup,
            Pcg32::new(seed(record)),
            Pcg32::new(seed(record)),
            &mut party,
        )
        .unwrap();
        if !record["presets"].as_array().unwrap().is_empty() {
            apply_presets(record, &mut battle);
        }
        (battle, party)
    }

    fn base_skill_id(job: &str) -> &'static str {
        match job {
            "TEMPLAR_JOB" => "SKILL_TEMPLAR_SKILL",
            "BASTION_JOB" => "SKILL_BASTION_SKILL",
            "BOMBARD_JOB" => "SKILL_BOMBARD_SKILL",
            "TYRANT_JOB" => "SKILL_TYRANT_SKILL",
            "ACOLYTE_JOB" => "SKILL_ACOLYTE_SKILL",
            "DRUID_JOB" => "SKILL_DRUID_SKILL",
            "ORACLE_JOB" => "SKILL_ORACLE_SKILL",
            "SORCERER_JOB" => "SKILL_SORCERER_SKILL",
            "GLADIATOR_JOB" => "SKILL_GLADIATOR_SKILL",
            "ARCHITECT_JOB" => "SKILL_ARCHITECT_SKILL",
            "BUTCHER_JOB" => "SKILL_BUTCHER_SKILL",
            "HUNTER_JOB" => "SKILL_HUNTER_SKILL",
            other => panic!("unknown champion skill {other}"),
        }
    }

    fn enemy_skill_id(job: &str) -> &'static str {
        match job {
            "MANTICORE_JOB" => "SKILL_MANTICORE_SKILL",
            "GIANT_JOB" => "SKILL_GIANT_SKILL",
            "GARGOYLE_JOB" => "SKILL_GARGOYLE_SKILL",
            other => static_text(&format!(
                "SKILL_{}_SKILL",
                other.strip_suffix("_JOB").unwrap_or(other)
            )),
        }
    }

    fn unit_modifiers(unit: &crate::legend::LegendUnit) -> Vec<Value> {
        let mut rows = Vec::new();
        if unit.revenge() != 0 {
            rows.push(json!(["REVENGE", unit.revenge()]));
        }
        if unit.mark() != 0 {
            rows.push(json!(["MARK", unit.mark()]));
        }
        if unit.protect {
            rows.push(json!(["PROTECT", 1]));
        }
        if unit.haste != 0 {
            rows.push(json!(["HASTE", unit.haste]));
        }
        if unit.speed_up != 0 {
            rows.push(json!(["SPEED_UP", unit.speed_up]));
        }
        if unit.fatigue {
            rows.push(json!(["FATIGUE", 1]));
        }
        if unit.poison() {
            rows.push(json!(["POISON", 1]));
        }
        if unit.curse() {
            rows.push(json!(["CURSE", 1]));
        }
        if unit.confuse() {
            rows.push(json!(["CONFUSE", 1]));
        }
        if unit.rebirth {
            rows.push(json!(["REBIRTH", 1]));
        }
        if unit.damage_up() != 0 {
            rows.push(json!(["DAMAGE_UP", unit.damage_up()]));
        }
        if unit.damage_down() != 0 {
            rows.push(json!(["DAMAGE_DOWN", unit.damage_down()]));
        }
        rows.sort_by_key(|row| row[0].as_str().unwrap().to_string());
        rows
    }

    fn frame_extras(record: &Value, battle: &LegendBattle) -> Vec<Value> {
        let roster_len = PARTY_SIZE + record["enemy_count"].as_u64().unwrap() as usize;
        let mut extras: Vec<_> = battle.units()[roster_len..]
            .iter()
            .filter(|unit| unit.health() != 0)
            .collect();
        extras.sort_unstable_by_key(|unit| unit.tile());
        extras
            .iter()
            .map(|unit| {
                if !unit.is_minion() {
                    json!([unit.tile(), unit.health(), unit.job_id()])
                } else if unit.job() == Job::BombMinion {
                    json!([unit.tile(), unit.health(), "BOMB"])
                } else {
                    json!([unit.tile(), unit.health()])
                }
            })
            .collect()
    }

    fn assert_frame(record: &Value, battle: &LegendBattle, frame: &Value) {
        let label = format!(
            "{}/{} frame {}",
            record["case"].as_str().unwrap(),
            record["variant"].as_str().unwrap(),
            frame["index"]
        );
        let state = &frame["state"];
        assert_eq!(json!(battle.turn()), state[0], "{label} turn");
        assert_eq!(json!(battle.outcome() as u8), state[1], "{label} outcome");
        assert_eq!(json!(battle.actions()), state[2], "{label} action count");
        assert_eq!(json!(battle.overkill()), state[3], "{label} overkill");
        let roster_len = PARTY_SIZE + record["enemy_count"].as_u64().unwrap() as usize;
        let roster: Vec<Value> = battle.units()[..roster_len]
            .iter()
            .map(|unit| {
                let [x, y] = battle.board().coords[usize::from(unit.tile())];
                json!([x, y, unit.health(), u8::from(unit.used())])
            })
            .collect();
        let compare_health = record["compare_health"].as_bool().unwrap_or(true);
        if record["compare_roster"].as_bool().unwrap_or(true) && compare_health {
            assert_eq!(json!(roster), state[4], "{label} roster");
        }
        for row in frame["units"].as_array().unwrap() {
            let job = row["job"].as_str().unwrap();
            let coords = [row["x"].as_i64().unwrap(), row["y"].as_i64().unwrap()];
            let unit = battle
                .units()
                .iter()
                .find(|unit| {
                    unit.job_id() == job
                        && battle
                            .board()
                            .coords
                            .get(usize::from(unit.tile()))
                            .is_some_and(|&[x, y]| [i64::from(x), i64::from(y)] == coords)
                })
                .unwrap_or_else(|| panic!("{label} unit {job} at {coords:?}"));
            if compare_health {
                assert_eq!(json!(unit.health()), row["hp"], "{label} {job} hp");
                assert_eq!(json!(unit.max_health()), row["max"], "{label} {job} max hp");
                assert_eq!(
                    json!(u8::from(unit.used())),
                    row["used"],
                    "{label} {job} used"
                );
            }
            if record["compare_modifiers"].as_bool().unwrap_or(true) {
                let mut expected: Vec<Value> = row["modifiers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|pair| json!([pair[0], pair[1]]))
                    .collect();
                expected.sort_by_key(|row| row[0].as_str().unwrap().to_string());
                assert_eq!(unit_modifiers(unit), expected, "{label} {job} modifiers");
            }
            if let Some(expected_skill) = row["skill"].as_str() {
                let actual = if let Some(champion) = battle.units()[..PARTY_SIZE]
                    .iter()
                    .position(|candidate| candidate.job_id() == job)
                {
                    battle
                        .basic_skill(champion)
                        .skill_id
                        .unwrap_or_else(|| base_skill_id(job))
                } else {
                    enemy_skill_id(job)
                };
                assert_eq!(actual, expected_skill, "{label} {job} skill");
            }
        }
        let extras = json!(frame_extras(record, battle));
        if record["strict_minions"].as_bool().unwrap_or(true) {
            assert_eq!(extras, frame["minions"], "{label} minions");
        } else {
            assert_eq!(
                extras.as_array().unwrap().len(),
                frame["minions"].as_array().unwrap().len(),
                "{label} minion count"
            );
        }
        if record["strict_blocked"].as_bool().unwrap_or(true) {
            assert_eq!(
                json!(battle.blocked_tiles()),
                frame["blocked"],
                "{label} obstacles"
            );
        }
    }

    fn perform_action(
        record: &Value,
        battle: &mut LegendBattle,
        party: &mut LegendParty,
        action: u16,
    ) {
        if (216..220).contains(&action) {
            let slot = usize::from(action - 216);
            let spell = record["inventory"][slot].as_str().unwrap();
            battle.cast_scroll(static_text(spell));
        } else if action >= 220 {
            party.cast_battle_summon(battle, action).unwrap();
        } else {
            battle.step(action).unwrap();
        }
    }

    fn replay(record: &Value) -> (LegendBattle, LegendParty) {
        let (mut battle, mut party) = battle_for(record);
        let frames = record["frames"].as_array().unwrap();
        assert_frame(record, &battle, &frames[0]);
        for frame in &frames[1..] {
            let expected: Vec<u64> = frame["legal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|action| action.as_u64().unwrap())
                .filter(|action| *action < 216)
                .collect();
            let actual: Vec<u64> = battle.legal_actions().iter().map(u64::from).collect();
            assert_eq!(
                actual,
                expected,
                "{}/{} legal mask before action {}",
                record["case"].as_str().unwrap(),
                record["variant"].as_str().unwrap(),
                frame["index"]
            );
            let action = frame["action"].as_u64().unwrap() as u16;
            perform_action(record, &mut battle, &mut party, action);
            assert_frame(record, &battle, frame);
        }
        (battle, party)
    }

    #[test]
    fn optimize_counts_adjacent_obstacles() {
        let equipped = record("opt", "equipped");
        let control = record("opt", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let manticore = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "MANTICORE_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(manticore(&equipped_battle), 12);
        assert_eq!(manticore(&control_battle), 13);
        // Original event rows: 4 damage equipped (1 + 2 adjacent units + 1
        // obstacle), 3 control.
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event[2] == "Event.Damage"
                    && event[3] == "MANTICORE_JOB"
                    && event[5] == 4)
        );
    }

    #[test]
    fn heavyweight_adds_health_obstacles_and_pathing() {
        let equipped = record("heavy", "equipped");
        let control = record("heavy", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.units()[0].max_health(), 12);
        assert_eq!(control_battle.units()[0].max_health(), 10);
        assert!(equipped_battle.units()[0].ignores_obstacles());
        assert!(!control_battle.units()[0].ignores_obstacles());
        let blocked = |battle: &LegendBattle| battle.blocked_tiles().count_ones();
        assert_eq!(blocked(&control_battle), 10);
        assert_eq!(blocked(&equipped_battle), 13);
    }

    #[test]
    fn sabotage_executes_one_minion_of_the_wave() {
        let equipped = record("sabotage", "equipped");
        let control = record("sabotage", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let air = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job() == Job::AirMinion && unit.health() != 0)
                .count()
        };
        assert_eq!(air(&control_battle), 2);
        assert_eq!(air(&equipped_battle), 1);
        // The executed Air Minion's death blast hits the Bombard.
        assert_eq!(control_battle.units()[0].health(), 10);
        assert_eq!(equipped_battle.units()[0].health(), 8);
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Damage" && event[3] == "BOMBARD_JOB" && event[5].as_u64() == Some(2)
        }));
    }

    #[test]
    fn conquerors_helm_steals_from_adjacent_units() {
        let equipped = record("conquerors", "equipped");
        let control = record("conquerors", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let gargoyle = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GARGOYLE_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(gargoyle(&control_battle), 6);
        assert_eq!(gargoyle(&equipped_battle), 5);
        assert_eq!(equipped_battle.units()[0].health(), 5);
        assert_eq!(control_battle.units()[0].health(), 3);
    }

    #[test]
    fn shadowcloak_grants_repulse_at_turn_end() {
        let equipped = record("shadowcloak", "equipped");
        let control = record("shadowcloak", "control");
        let (mut equipped_battle, _) = replay(&equipped);
        let (mut control_battle, _) = replay(&control);
        assert_eq!(
            equipped_battle.take_upgrade_scrolls(),
            vec!["SPELL_REPULSE"]
        );
        assert!(control_battle.take_upgrade_scrolls().is_empty());
    }

    #[test]
    fn siege_wagon_damages_a_weaker_astral() {
        let equipped = record("siege", "equipped");
        let control = record("siege", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let gargoyle = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GARGOYLE_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(gargoyle(&control_battle), 6);
        assert_eq!(gargoyle(&equipped_battle), 5);
    }

    #[test]
    fn reverb_retaliates_after_an_astral_hit() {
        let equipped = record("reverb", "equipped");
        let control = record("reverb", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let gargoyle = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GARGOYLE_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(gargoyle(&equipped_battle), 5);
        assert_eq!(gargoyle(&control_battle), 6);
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Damage" && event[3] == "GARGOYLE_JOB" && event[7] == "BOMBARD_JOB"
        }));
    }

    #[test]
    fn landmines_spawns_a_bomb_on_the_departed_tile() {
        let equipped = record("landmines", "equipped");
        let control = record("landmines", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let bomb_on_start = |battle: &LegendBattle| {
            battle.units().iter().any(|unit| {
                unit.job() == Job::BombMinion && unit.health() != 0 && unit.tile() == 10
            })
        };
        assert!(bomb_on_start(&equipped_battle));
        assert!(!bomb_on_start(&control_battle));
    }

    #[test]
    fn quake_boots_destroys_adjacent_obstacles() {
        let equipped = record("quake", "equipped");
        let (equipped_battle, _) = replay(&equipped);
        assert_eq!(equipped_battle.blocked_tiles(), 1279295769);
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event[2] == "Event.ObstacleDestruction")
        );
    }

    #[test]
    fn quake_boots_executes_a_displaced_minion() {
        let equipped = record("quake-swap", "equipped");
        let control = record("quake-swap", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let minions = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job().is_minion() && unit.health() != 0)
                .count()
        };
        assert_eq!(minions(&control_battle), 3);
        assert_eq!(minions(&equipped_battle), 2);
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event[2] == "Event.UnitExecution")
        );
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Death" && event[3] == "AIR_MINION_JOB" && event[4] == 10
        }));
        // The displaced minion was not next to an obstacle.
        assert_eq!(
            equipped_battle.blocked_tiles(),
            control_battle.blocked_tiles()
        );
    }

    #[test]
    fn pillage_steals_health_next_to_the_dead_astral() {
        let equipped = record("pillage2", "equipped");
        let control = record("pillage2", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let gargoyle = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GARGOYLE_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(gargoyle(&control_battle), 11);
        assert_eq!(gargoyle(&equipped_battle), 10);
        for record in [&equipped, &control] {
            assert!(
                record["events"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|event| { event[2] == "Event.Death" && event[3] == "FAIRY_JOB" })
            );
        }
        // No obstacle was adjacent to the Fairy, so the masks agree.
        assert_eq!(
            equipped_battle.blocked_tiles(),
            control_battle.blocked_tiles()
        );
    }

    #[test]
    fn blasphemy_heals_when_the_soul_dies() {
        let equipped = record("blasphemy2", "equipped");
        let control = record("blasphemy2", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.units()[0].health(), 7);
        assert_eq!(control_battle.units()[0].health(), 4);
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Heal" && event[3] == "TYRANT_JOB" && event[5].as_u64() == Some(3)
        }));
        assert!(!control["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Heal" && event[3] == "TYRANT_JOB" && event[5].as_u64() == Some(3)
        }));
        // Reckoning's Rebirth brings the Soul back with its full health.
        assert!(
            equipped_battle
                .units()
                .iter()
                .any(|unit| { unit.job() == Job::SoulMinion && unit.health() != 0 })
        );
    }

    #[test]
    fn munitions_cache_spawns_bombs_on_turn_two() {
        let equipped = record("munitions", "equipped");
        let control = record("munitions", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let bombs = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job() == Job::BombMinion && unit.health() != 0)
                .count()
        };
        assert_eq!(bombs(&control_battle), 2);
        assert_eq!(bombs(&equipped_battle), 4);
        assert_eq!(control_battle.turn(), 2);
    }

    #[test]
    fn tinker_tools_grants_detonate_on_first_destruction() {
        let equipped = record("tinker", "equipped");
        let control = record("tinker", "control");
        let (mut equipped_battle, _) = replay(&equipped);
        let (mut control_battle, _) = replay(&control);
        assert_eq!(
            equipped_battle.take_upgrade_scrolls(),
            vec!["SPELL_DETONATE"]
        );
        assert!(control_battle.take_upgrade_scrolls().is_empty());
    }

    #[test]
    fn firestarter_spawns_a_bomb_on_a_level_three_scroll() {
        let equipped = record("firestarter", "equipped");
        let control = record("firestarter", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let bombs = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job() == Job::BombMinion && unit.health() != 0)
                .count()
        };
        assert_eq!(bombs(&equipped_battle), bombs(&control_battle) + 1);
    }

    #[test]
    fn impact_crater_spawns_bombs_for_a_scroll_kill() {
        let equipped = record("impact", "equipped");
        let control = record("impact", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let bombs = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job() == Job::BombMinion && unit.health() != 0)
                .count()
        };
        assert_eq!(bombs(&control_battle), 1);
        assert_eq!(bombs(&equipped_battle), 4);
        for tile in [1u8, 5, 9] {
            assert!(
                equipped_battle
                    .units()
                    .iter()
                    .any(|unit| unit.job() == Job::BombMinion
                        && unit.health() != 0
                        && unit.tile() == tile),
                "impact crater bomb on tile {tile}"
            );
        }
    }

    #[test]
    fn tax_steals_from_astrals_damaged_by_the_scroll() {
        let equipped = record("tax", "equipped");
        let control = record("tax", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let giant = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GIANT_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(giant(&control_battle), 16);
        assert_eq!(giant(&equipped_battle), 15);
        assert_eq!(equipped_battle.units()[0].health(), 7);
        assert_eq!(control_battle.units()[0].health(), 6);
    }

    #[test]
    fn soul_orb_grants_miasma_for_two_astral_deaths() {
        let equipped = record("soulorb", "equipped");
        let control = record("soulorb", "control");
        let (mut equipped_battle, _) = replay(&equipped);
        let (mut control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.take_upgrade_scrolls(), vec!["SPELL_MIASMA"]);
        assert!(control_battle.take_upgrade_scrolls().is_empty());
    }

    #[test]
    fn quietus_steals_after_two_minion_deaths() {
        let equipped = record("quietus", "equipped");
        let control = record("quietus", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.units()[0].health(), 10);
        assert_eq!(control_battle.units()[0].health(), 8);
        let manticore = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "MANTICORE_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(manticore(&control_battle), 13);
        assert_eq!(manticore(&equipped_battle), 12);
    }

    #[test]
    fn usurper_hits_harder_and_pierces_protect() {
        for (case, expected_equipped) in [("usurper-bonus", 11), ("usurper-protect", 11)] {
            let equipped = record(case, "equipped");
            let control = record(case, "control");
            let (equipped_battle, _) = replay(&equipped);
            let (control_battle, _) = replay(&control);
            let champion = equipped_battle
                .units()
                .iter()
                .position(|unit| unit.job_id() == "TYRANT_JOB")
                .unwrap();
            assert_eq!(
                equipped_battle.basic_skill(champion).skill_id,
                Some("SKILL_TYRANT_SKILL_USURPER")
            );
            let manticore = |battle: &LegendBattle| {
                battle
                    .units()
                    .iter()
                    .find(|unit| unit.job_id() == "MANTICORE_JOB")
                    .unwrap()
                    .health()
            };
            assert_eq!(manticore(&equipped_battle), expected_equipped, "{case}");
            let control_expected = if case == "usurper-protect" { 16 } else { 13 };
            assert_eq!(manticore(&control_battle), control_expected, "{case}");
        }
    }

    #[test]
    fn warlord_banner_grants_quell_after_big_overkill() {
        let equipped = record("warlord", "equipped");
        let control = record("warlord", "control");
        let (mut equipped_battle, _) = replay(&equipped);
        let (mut control_battle, _) = replay(&control);
        // QUELL is granted and immediately cast (the capture has a
        // UnitExecution row), so the upgrade queue ends empty.
        assert!(equipped_battle.take_upgrade_scrolls().is_empty());
        assert!(control_battle.take_upgrade_scrolls().is_empty());
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Death" && event[3] == "GIANT_JOB" && event[5] == 6
        }));
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event[2] == "Event.UnitExecution")
        );
    }

    #[test]
    fn volcanics_destroys_obstacles_and_grants_salvo() {
        let equipped = record("volcanics", "equipped");
        let control = record("volcanics", "control");
        let (mut equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.blocked_tiles(), 1145045277);
        assert_eq!(control_battle.blocked_tiles(), 1279295773);
        let destroyed = equipped_battle.blocked_tiles() ^ control_battle.blocked_tiles();
        assert_eq!(destroyed.count_ones(), 2);
        assert_eq!(equipped_battle.take_upgrade_scrolls(), vec!["SPELL_SALVO"]);
    }

    #[test]
    fn pillage_destroys_obstacles_around_a_dead_astral() {
        let equipped = record("pillage", "equipped");
        let control = record("pillage", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let removed = control_battle.blocked_tiles() ^ equipped_battle.blocked_tiles();
        assert_eq!(removed.count_ones(), 1);
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event[2] == "Event.Death" && event[3] == "MANTICORE_JOB")
        );
    }

    #[test]
    fn self_destruct_damages_the_astral_killer() {
        let equipped = record("selfdestruct", "equipped");
        let control = record("selfdestruct", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let dead = |battle: &LegendBattle, job: &str| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job_id() == job && unit.health() == 0)
                .count()
        };
        assert_eq!(dead(&equipped_battle, "BOMBARD_JOB"), 1);
        assert_eq!(dead(&equipped_battle, "GARGOYLE_JOB"), 1);
        assert_eq!(dead(&control_battle, "GARGOYLE_JOB"), 0);
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| { event[2] == "Event.Death" && event[3] == "GARGOYLE_JOB" })
        );
    }

    #[test]
    fn warhorn_punishes_the_first_scroll() {
        let equipped = record("warhorn", "equipped");
        let control = record("warhorn", "control");
        let (mut equipped_battle, _) = replay(&equipped);
        let (mut control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.units()[0].health(), 9);
        assert_eq!(equipped_battle.units()[1].health(), 7);
        assert_eq!(equipped_battle.units()[2].health(), 8);
        assert_eq!(control_battle.units()[0].health(), 10);
        assert_eq!(
            equipped_battle.take_upgrade_scrolls(),
            vec!["SPELL_LIGHTNING_BOLT"]
        );
        assert!(control_battle.take_upgrade_scrolls().is_empty());
    }

    #[test]
    fn dynamite_replaces_detonate_and_spawns_two_bombs() {
        let equipped = record("dynamite", "equipped");
        let control = record("dynamite", "control");
        let (equipped_battle, equipped_party) = replay(&equipped);
        let (control_battle, control_party) = replay(&control);
        assert_eq!(equipped_party.scrolls()[0], Some("SPELL_DETONATE_2"));
        assert_eq!(control_party.scrolls()[0], Some("SPELL_DETONATE"));
        let bombs = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job() == Job::BombMinion && unit.health() != 0)
                .count()
        };
        assert_eq!(bombs(&equipped_battle), bombs(&control_battle) + 1);
    }

    #[test]
    fn dark_aura_replaces_repulse() {
        let equipped = record("darkaura", "equipped");
        let control = record("darkaura", "control");
        let (equipped_battle, equipped_party) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        assert_eq!(equipped_party.scrolls()[0], Some("SPELL_REPULSE_2"));
        let health = |battle: &LegendBattle, job: &str| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == job)
                .unwrap()
                .health()
        };
        assert_eq!(health(&equipped_battle, "GARGOYLE_JOB"), 5);
        assert_eq!(health(&control_battle, "GARGOYLE_JOB"), 5);
        assert_eq!(health(&equipped_battle, "MANTICORE_JOB"), 13);
        assert_eq!(health(&control_battle, "MANTICORE_JOB"), 14);
    }

    #[test]
    fn black_magic_replaces_miasma_with_distortion() {
        let equipped = record("blackmagic", "equipped");
        let control = record("blackmagic", "control");
        let (_, equipped_party) = replay(&equipped);
        let (_, control_party) = replay(&control);
        assert_eq!(equipped_party.scrolls()[0], Some("SPELL_DISTORTION"));
        assert_eq!(control_party.scrolls()[0], Some("SPELL_MIASMA"));
    }

    #[test]
    fn black_magic_grants_distortion_after_a_won_battle() {
        let equipped = record("blackmagic-grant", "equipped");
        let control = record("blackmagic-grant", "control");
        let (mut equipped_battle, _) = replay(&equipped);
        let (mut control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.outcome() as u8, 1);
        assert_eq!(control_battle.outcome() as u8, 1);
        assert_eq!(
            equipped_battle.take_upgrade_scrolls(),
            vec!["SPELL_DISTORTION"]
        );
        assert!(control_battle.take_upgrade_scrolls().is_empty());
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event[2] == "Event.SpellGain")
        );
    }

    #[test]
    fn ancient_conduit_repeats_the_summon_self_damage() {
        let equipped = record("ancient6", "equipped");
        let control = record("ancient6", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        // Gauntlet executed the adjacent Air Minion and Manticore and dealt
        // itself 5; the air blast then left the Tyrant at 3 in both variants.
        assert_eq!(equipped_battle.units()[0].health(), 3);
        assert_eq!(control_battle.units()[0].health(), 3);
        let health = |battle: &LegendBattle, job: &str| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == job)
                .unwrap()
                .health()
        };
        assert_eq!(health(&control_battle, "GIANT_JOB"), 1);
        assert_eq!(health(&control_battle, "GARGOYLE_JOB"), 1);
        assert_eq!(health(&equipped_battle, "GIANT_JOB"), 0);
        assert_eq!(health(&equipped_battle, "GARGOYLE_JOB"), 0);
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Damage" && event[3] == "TYRANT_JOB" && event[5].as_u64() == Some(5)
        }));
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Death" && event[3] == "GIANT_JOB" && event[5].as_u64() == Some(4)
        }));
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Death" && event[3] == "GARGOYLE_JOB" && event[5].as_u64() == Some(1)
        }));
        assert!(
            !control["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| { event[2] == "Event.Death" && event[3] == "GIANT_JOB" })
        );
    }

    #[test]
    fn perfect_black_makes_scroll_damage_pierce() {
        let equipped = record("perfectblack2", "equipped");
        let control = record("perfectblack2", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let gargoyle = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GARGOYLE_JOB")
                .unwrap()
                .health()
        };
        // FISSURE deals 2: the Gargoyle halves it to 1 without pierce.
        assert_eq!(gargoyle(&control_battle), 4);
        assert_eq!(gargoyle(&equipped_battle), 3);
        let damage_amount = |record: &Value, amount: u64| {
            record["events"].as_array().unwrap().iter().any(|event| {
                event[2] == "Event.Damage"
                    && event[3] == "GARGOYLE_JOB"
                    && event[5].as_u64() == Some(amount)
            })
        };
        assert!(damage_amount(&equipped, 2));
        assert!(damage_amount(&control, 1));
    }

    #[test]
    fn short_fuse_executes_a_bomb_for_bonus_blast_damage() {
        let equipped = record("shortfuse", "equipped");
        let control = record("shortfuse", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let health = |battle: &LegendBattle, job: &str| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == job)
                .unwrap()
                .health()
        };
        assert_eq!(health(&control_battle, "MANTICORE_JOB"), 14);
        assert_eq!(health(&equipped_battle, "MANTICORE_JOB"), 10);
        assert_eq!(health(&control_battle, "GIANT_JOB"), 19);
        assert_eq!(health(&equipped_battle, "GIANT_JOB"), 16);
        assert!(
            equipped["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| { event[2] == "Event.Death" && event[3] == "BOMB" })
        );
    }

    #[test]
    fn wrecking_ball_allows_another_move_after_a_five_tile_path() {
        let equipped = record("wrecking5", "equipped");
        let (mut battle, mut party) = battle_for(&equipped);
        // SPEED_UP 2 gives a move range of 5; tile 17 is exactly five steps.
        assert!(battle.legal_actions().contains(18));
        perform_action(&equipped, &mut battle, &mut party, 18);
        assert_eq!(battle.actions(), 0);
        assert!(!battle.units()[0].used());
        assert_eq!(battle.units()[0].move_range_bonus(), -1);
        perform_action(&equipped, &mut battle, &mut party, 17);
        assert_eq!(battle.actions(), 1);
        assert!(battle.units()[0].used());

        let control = record("wrecking5", "control");
        let (mut battle, mut party) = battle_for(&control);
        perform_action(&control, &mut battle, &mut party, 18);
        assert_eq!(battle.actions(), 1);
        assert!(battle.units()[0].used());
        assert_eq!(battle.units()[0].move_range_bonus(), 0);
        assert!(
            !battle
                .legal_actions()
                .iter()
                .any(|action| action > 0 && action < 32)
        );
    }

    #[test]
    fn salted_earth_replaces_purify_and_quell_with_raze() {
        let equipped = record("salted", "equipped");
        let control = record("salted", "control");
        let (_, equipped_party) = replay(&equipped);
        let (_, control_party) = replay(&control);
        assert_eq!(equipped_party.scrolls()[0], Some("SPELL_RAZE"));
        assert_eq!(equipped_party.scrolls()[1], Some("SPELL_RAZE"));
        assert_eq!(control_party.scrolls()[0], Some("SPELL_PURIFY"));
        assert_eq!(control_party.scrolls()[1], Some("SPELL_PENANCE"));
    }

    #[test]
    fn recycle_spawns_bombs_for_executed_minions() {
        let equipped = record("recycle", "equipped");
        let control = record("recycle", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let bombs = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .filter(|unit| unit.job() == Job::BombMinion && unit.health() != 0)
                .count()
        };
        assert_eq!(bombs(&control_battle), 1);
        assert_eq!(bombs(&equipped_battle), 3);
    }

    #[test]
    fn total_war_boosts_health_steals() {
        let equipped = record("totalwar", "equipped");
        let control = record("totalwar", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let gargoyle = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GARGOYLE_JOB")
                .unwrap()
                .health()
        };
        // CONQUERORS_HELM steals 1; TOTAL_WAR adds health_template_1 (1).
        assert_eq!(gargoyle(&control_battle), 5);
        assert_eq!(gargoyle(&equipped_battle), 4);
        // The final Tyrant HP differs by the engine's SMITE/blast ordering
        // (`compare_health: false` in the fixture); the heal amount and the
        // stolen health are the upgrade's observable output.
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Heal" && event[3] == "TYRANT_JOB" && event[5] == 4
        }));
        assert!(!control["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Heal" && event[3] == "TYRANT_JOB" && event[5] == 4
        }));
    }

    #[test]
    fn munitions_cache_bomb_damage_bonus() {
        let equipped = record("bombdefense", "equipped");
        let control = record("bombdefense", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let giant = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GIANT_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(giant(&control_battle), 19);
        assert_eq!(giant(&equipped_battle), 16);
        // MUNITIONS_CACHE also spawns two extra central Bombs on turn 2, so
        // the control cannot share the blast positions; the recorded amount
        // itself proves the bonus: a Bomb blast is 2, and the equipped run
        // deals 3 to the Giant.
        let blast = |record: &Value, amount: u64| {
            record["events"].as_array().unwrap().iter().any(|event| {
                event[2] == "Event.Damage"
                    && event[3] == "GIANT_JOB"
                    && event[5].as_u64() == Some(amount)
            })
        };
        assert!(blast(&equipped, 3));
        assert!(!blast(&control, 3));
    }

    #[test]
    fn firecrackers_spawn_bombs_for_bomb_kills() {
        let equipped = record("firecrackers", "equipped");
        let control = record("firecrackers", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let bomb_at = |battle: &LegendBattle, tile: u8| {
            battle.units().iter().any(|unit| {
                unit.job() == Job::BombMinion && unit.health() != 0 && unit.tile() == tile
            })
        };
        // The blast kills the Air Minion on tile 24; FIRECRACKERS leaves a Bomb.
        assert!(bomb_at(&equipped_battle, 24));
        assert!(!bomb_at(&control_battle, 24));
        for record in [&equipped, &control] {
            assert!(record["events"].as_array().unwrap().iter().any(|event| {
                event[2] == "Event.Death" && event[3] == "AIR_MINION_JOB" && event[4] == 24
            }));
        }
    }

    #[test]
    fn tracer_marks_astrals_hit_by_bombs() {
        let equipped = record("tracer", "equipped");
        let control = record("tracer", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        let manticore_mark = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "MANTICORE_JOB")
                .unwrap()
                .mark()
        };
        assert_eq!(manticore_mark(&equipped_battle), 1);
        assert_eq!(manticore_mark(&control_battle), 0);
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.ModifierChange" && event[3] == "MANTICORE_JOB" && event[7] == "MARK"
        }));
    }

    #[test]
    fn noxsteel_plate_steals_when_haste_is_gained() {
        // BATON_PASS (Gladiator) grants HASTE to the other champions, which is
        // exactly the ModifierChange HASTE event NOXSTEEL_PLATE responds to.
        let equipped = record("noxsteel-baton", "equipped");
        let control = record("noxsteel-baton", "control");
        let (equipped_battle, _) = replay(&equipped);
        let (control_battle, _) = replay(&control);
        assert_eq!(equipped_battle.units()[0].health(), 7);
        assert_eq!(control_battle.units()[0].health(), 5);
        let gargoyle = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GARGOYLE_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(gargoyle(&control_battle), 6);
        assert_eq!(gargoyle(&equipped_battle), 5);
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.ModifierChange" && event[3] == "TYRANT_JOB" && event[7] == "HASTE"
        }));
        assert!(equipped["events"].as_array().unwrap().iter().any(|event| {
            event[2] == "Event.Heal" && event[3] == "TYRANT_JOB" && event[5].as_u64() == Some(2)
        }));
    }
}
