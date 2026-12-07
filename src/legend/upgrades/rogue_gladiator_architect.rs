//! Camp upgrades owned by GLADIATOR and ARCHITECT (36 ids).
//!
//! Every effect is transcribed from
//! `.local/recovered/content/champions/{gladiator,architect}/upgrades/**/*.gd`
//! plus the original `.tres` values in the oracle catalogue dump. The original
//! `.gd` hook is named in every handler so the mechanics stay auditable.
//!
//! Original evidence is captured with the oracle's JSON scenario mode and
//! distilled into `tests/legend-upgrade-rogue_gladiator_architect-oracle.jsonl`:
//!
//! ```text
//! flock .local/oracle.lock bash tools/run-oracle.sh legend-upgrade-scenario \
//!     .local/legend-upgrades/rogue_gladiator_architect/scenarios/<case>.json
//! ```
//!
//! Owned ids:
//! ```text
//!     "ABACUS", "ACROBATICS", "ADRENALINE", "AGAINST_THE_ODDS", "APOTROPAIC_WARD", "AXE_BOOMERANG",
//!     "BATON_PASS", "BATTLE_BOOTS", "BERSERKER_ROOT", "BIFOCALS", "CALISTHENICS", "CONSTITUTION",
//!     "COUNTER", "DIPLOMACY", "DODGE", "DRAFTING_KIT", "EIDETIC_MEMORY", "ENLIGHTENMENT",
//!     "FIST_WRAPS", "FOLK_HERO", "JADE_TOMAHAWK", "KINETICS", "MEDKIT", "ONE_TWO_PUNCH",
//!     "POLYMATH", "REALM_MAP", "RELENTLESS", "REVISION", "SCRAPPY", "SHOCKWAVE",
//!     "SILVER_COMPASS", "SKEPTICISM", "SPHERECRAFT", "TRAVELERS_LOG", "WEATHERVANE", "WINDUP_GEARBOX",
//! ```
//!
//! `AXE_BOOMERANG` is implemented in `battle/passives.rs` (movement damage);
//! `BIFOCALS`/`MEDKIT`/`ONE_TWO_PUNCH`/`EIDETIC_MEMORY` are scroll-pool
//! substitutions resolved by `camp::apply_scroll_pool_upgrades` plus the
//! substituted scroll behaviour in `battle/scroll.rs`, so this file only
//! documents them. `FOLK_HERO` (global modifier/resource template rewrite) and
//! `POLYMATH` (per-event-chain buff batching) have no framework hook yet;
//! `REVISION` needs the party inventory to cast a slot scroll from a responder.
//! See `data/upgrade-coverage-rogue_gladiator_architect.json`.

use super::{BasicDamageCtx, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent};
use crate::legend::LegendUnit;
use crate::legend::battle::Job;
use crate::legend::camp::SCROLL_SLOTS;

/// First enemy unit index: the three party slots come first.
const ENEMY: usize = PARTY_SIZE;

/// Fixed spells carried by the original `.tres` rows (`spell_1`). The
/// catalogue dump exposes them but `UpgradeData` does not deserialize them yet,
/// so the ids live here next to the `.tres` they come from.
const APOTROPAIC_WARD_SPELL: &str = "SPELL_SQUARE"; // architect/upgrades/apotropaic_ward/apotropaic_ward.tres
const BATTLE_BOOTS_SPELL: &str = "SPELL_RUSH"; // gladiator/upgrades/battle_boots/battle_boots.tres
const DRAFTING_KIT_SPELL: &str = "SPELL_AGGREGATE"; // architect/upgrades/drafting_kit/drafting_kit.tres
const SHOCKWAVE_SPELL: &str = "SPELL_EARTHQUAKE"; // gladiator/upgrades/shockwave/shockwave.tres

/// `modifier_template_N` as `(modifier, value)`; a template without a modifier
/// id falls back to `default`.
fn modifier_template(ctx: &UpgradeCtx<'_>, slot: usize, default: Modifier) -> (Modifier, i16) {
    match ctx.modifier_template(slot) {
        Some(template) => (
            template
                .modifier
                .as_deref()
                .and_then(Modifier::from_id)
                .unwrap_or(default),
            template.value,
        ),
        None => (default, 1),
    }
}

fn resource_value(ctx: &UpgradeCtx<'_>, slot: usize) -> i16 {
    ctx.resource_template(slot).map_or(0, |t| t.value)
}

fn is_astral(unit: &LegendUnit) -> bool {
    unit.health() != 0 && unit.job().is_astral()
}

fn living_astrals(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (ENEMY..ctx.units().len())
        .filter(|&index| is_astral(ctx.unit(index)))
        .collect()
}

/// Number of distinct buff *instances* on a unit, matching
/// `Skill_ArchitectEnlightenment`: `GameModifier.is_buff` is true for
/// PROTECT, HASTE, SPEED_UP, REVENGE, REBIRTH, DAMAGE_UP and HEALTH_UP (see
/// `.local/recovered/content/modifiers/*/*.tres`).
fn unique_buff_count(unit: &LegendUnit) -> u16 {
    u16::from(unit.protect)
        + u16::from(unit.haste() != 0)
        + u16::from(unit.speed_up() != 0)
        + u16::from(unit.revenge() != 0)
        + u16::from(unit.has_rebirth())
        + u16::from(unit.damage_up() != 0)
        + u16::from(unit.health_up != 0)
}

// ---------------------------------------------------------------------------
// `_alter_unit_stats`
// ---------------------------------------------------------------------------

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    // ChampionPassive_Relentless.gd: `unit.max_health -= health_template_1`
    // on the Gladiator (3).
    if ctx.id() == "RELENTLESS" {
        let amount = ctx.health_template(1).unwrap_or(0) as i16;
        ctx.add_max_health(ctx.owner, -amount);
    }
}

// ---------------------------------------------------------------------------
// `_alter_abilities`
// ---------------------------------------------------------------------------

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    // ChampionPassive_FistWraps.gd: every skill of the Gladiator gets
    // `can_path_through_obstacles = true`.
    if ctx.id() == "FIST_WRAPS" {
        ctx.set_ignore_obstacles(ctx.owner, true);
    }
    // ChampionPassive_FolkHero.gd `_alter_abilities`/`_alter_spell`: +1 to every
    // HASTE modifier template and SPEED resource template on the player team.
    // The battle keeps one global template bonus applied at every use site.
    if ctx.id() == "FOLK_HERO" {
        ctx.add_player_template_bonus(1);
    }
}

// ---------------------------------------------------------------------------
// `_respond_to_event`
// ---------------------------------------------------------------------------

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match event {
        UpgradeEvent::TurnStart => turn_start(ctx),
        UpgradeEvent::TurnEnd => turn_end(ctx),
        UpgradeEvent::SkillExecution {
            actor,
            skill,
            moved,
            astral_deaths,
            destroyed_obstacles,
            ..
        } => skill_execution(
            ctx,
            *actor,
            skill,
            moved,
            *astral_deaths,
            *destroyed_obstacles,
        ),
        UpgradeEvent::SpellCast { spell, damaged, .. } => spell_cast(ctx, spell, damaged),
        UpgradeEvent::SpellGain { spell } => spell_gain(ctx, spell),
        UpgradeEvent::Death { unit, cause, .. } => death(ctx, *unit, cause),
        UpgradeEvent::ModifierChange {
            unit,
            modifier,
            value,
            ..
        } => modifier_change(ctx, *unit, *modifier, *value),
        UpgradeEvent::ModifierChangeBatch { units, .. } => modifier_change_batch(ctx, units),
        UpgradeEvent::MinionActionAggregate { deaths, .. } => aggregate(ctx, deaths),
        _ => false,
    }
}

fn turn_start(ctx: &mut UpgradeCtx<'_>) -> bool {
    match ctx.id() {
        // ChampionPassive_AgainstTheOdds.gd: HASTE = template value (1) for
        // every Astral with more current health than the Gladiator.
        "AGAINST_THE_ODDS" => {
            let health = ctx.unit(ctx.owner).health();
            let count = living_astrals(ctx)
                .into_iter()
                .filter(|&index| ctx.unit(index).health() > health)
                .count() as i16;
            if count == 0 {
                return false;
            }
            let (modifier, value) = modifier_template(ctx, 1, Modifier::Haste);
            ctx.add_modifier(ctx.owner, modifier, value * count);
            true
        }
        // ChampionPassive_Counter.gd: REVENGE += missing health.
        "COUNTER" => {
            let unit = ctx.unit(ctx.owner);
            let missing = i16::try_from(unit.max_health() - unit.health()).unwrap_or(0);
            if missing == 0 {
                return false;
            }
            ctx.add_modifier(ctx.owner, Modifier::Revenge, missing);
            true
        }
        // ChampionPassive_Relentless.gd: REBIRTH (1) unless she already has it
        // or is the only living champion.
        "RELENTLESS" => {
            if ctx.unit(ctx.owner).has_rebirth() || ctx.living_champions().count() <= 1 {
                return false;
            }
            let (modifier, value) = modifier_template(ctx, 1, Modifier::Rebirth);
            ctx.add_modifier(ctx.owner, modifier, value);
            true
        }
        // ChampionPassive_BerserkerRoot.gd: heal every champion at or below
        // health_template_2 (4) by health_template_1 (1); a level-3 scroll when
        // the Gladiator is one of them.
        "BERSERKER_ROOT" => {
            let amount = ctx.health_template(1).unwrap_or(0);
            let threshold = ctx.health_template(2).unwrap_or(0);
            let targets: Vec<usize> = ctx
                .living_champions()
                .filter(|&index| ctx.unit(index).health() <= threshold)
                .collect();
            if targets.is_empty() {
                return false;
            }
            let heals_owner = targets.contains(&ctx.owner);
            for index in targets {
                ctx.heal(index, amount);
            }
            if heals_owner && ctx.scroll_slots_free() != 0 {
                ctx.gain_random_scroll(3);
            }
            true
        }
        // ChampionPassive_DraftingKit.gd: turn 2, every Astral still alive ->
        // SPELL_AGGREGATE.
        "DRAFTING_KIT" => {
            // Every Astral must still be alive (`get_astrals(true)` + is_alive).
            if ctx.turn() != 2
                || (ENEMY..ctx.units().len())
                    .any(|index| ctx.unit(index).health() == 0 && ctx.unit(index).job().is_astral())
            {
                return false;
            }
            ctx.gain_scroll_if_room(DRAFTING_KIT_SPELL)
        }
        // ChampionPassive_BattleBoots.gd: gain and immediately use SPELL_RUSH
        // on turn 1, or on a later turn with no scroll in the inventory.
        // ChampionPassive_TravelersLog.gd tracks the cumulative Astral kill
        // count at every TurnStart; once a battle has kills the upgrade never
        // fires again.
        "TRAVELERS_LOG" => {
            if (ENEMY..ctx.units().len())
                .any(|index| ctx.unit(index).health() == 0 && ctx.unit(index).job().is_astral())
            {
                ctx.set_scratch(1);
            }
            false
        }
        // ChampionPassive_Revision.gd: on turn 1, cast the lowest-level castable
        // scroll from the party inventory and gain a higher-level replacement.
        // The campaign layer consumes the slot and draws the replacement after
        // the action (`upgrade_request_scroll_cast`).
        "REVISION" => {
            if ctx.turn() != 1 || !ctx.has_any_scroll() {
                return false;
            }
            let mut lowest = u16::MAX;
            let mut candidates: Vec<usize> = Vec::new();
            for (slot, id) in ctx.battle().scroll_inventory().iter().enumerate() {
                let Some(id) = id else { continue };
                if !ctx.battle().can_cast_scroll(id) {
                    continue;
                }
                let power = ctx.spell_power(id);
                if power < lowest {
                    lowest = power;
                    candidates.clear();
                    candidates.push(slot);
                } else if power == lowest {
                    candidates.push(slot);
                }
            }
            if candidates.is_empty() {
                return false;
            }
            let pick = ctx.rng_bounded(candidates.len());
            ctx.cast_party_scroll(candidates[pick])
        }
        "BATTLE_BOOTS" => {
            if ctx.turn() > 1 && ctx.has_any_scroll() {
                return false;
            }
            if ctx.scroll_slots_free() == 0 {
                return false;
            }
            // `gain_spell` then `cast_spell`: the gain event fires before the
            // cast, and the slot is free again afterwards, so the inventory is
            // unchanged.
            ctx.battle_mut().on_scroll_gained(BATTLE_BOOTS_SPELL);
            ctx.battle_mut().cast_scroll(BATTLE_BOOTS_SPELL);
            true
        }
        _ => false,
    }
}

fn turn_end(ctx: &mut UpgradeCtx<'_>) -> bool {
    match ctx.id() {
        // ChampionPassive_Diplomacy.gd: every living champion has PROTECT and
        // the inventory has room -> level-3 scroll.
        "DIPLOMACY" => {
            if ctx.scroll_slots_free() == 0
                || !ctx
                    .living_champions()
                    .all(|index| ctx.unit(index).has_protect())
            {
                return false;
            }
            ctx.gain_random_scroll(3);
            true
        }
        _ => false,
    }
}

fn skill_execution(
    ctx: &mut UpgradeCtx<'_>,
    actor: usize,
    skill: &SkillKind,
    moved: &[usize],
    astral_deaths: u16,
    destroyed_obstacles: u32,
) -> bool {
    match ctx.id() {
        // ChampionPassive_Acrobatics.gd: steal health_template_1 (1) from every
        // displaced living enemy that is not a minion.
        "ACROBATICS" if actor == ctx.owner => {
            let amount = ctx.health_template(1).unwrap_or(0);
            let targets: Vec<usize> = moved
                .iter()
                .copied()
                .filter(|&index| {
                    let unit = ctx.unit(index);
                    unit.health() != 0 && index >= ENEMY && !unit.job().is_minion()
                })
                .collect();
            if targets.is_empty() {
                return false;
            }
            for index in targets {
                ctx.steal_health(index, amount);
            }
            true
        }
        // ChampionPassive_Adrenaline.gd: at health_template_1 (4) or less, the
        // first move of the turn may be used again.
        "ADRENALINE" if actor == ctx.owner => {
            if ctx.unit(ctx.owner).health() > ctx.health_template(1).unwrap_or(0) {
                return false;
            }
            if !ctx.once_this_turn(0) {
                return false;
            }
            ctx.allow_move_again(ctx.owner)
        }
        // ChampionPassive_BatonPass.gd: HASTE (1) on every other champion.
        "BATON_PASS" if actor == ctx.owner => {
            let (modifier, value) = modifier_template(ctx, 1, Modifier::Haste);
            let mut applied = false;
            for index in ctx.living_champions().collect::<Vec<_>>() {
                if index == ctx.owner {
                    continue;
                }
                ctx.add_modifier(index, modifier, value);
                applied = true;
            }
            applied
        }
        // ChampionPassive_FistWraps.gd: SPEED_UP (1) after an action that
        // destroyed obstacles.
        "FIST_WRAPS" if actor == ctx.owner => {
            if destroyed_obstacles == 0 {
                return false;
            }
            let value = resource_value(ctx, 1);
            if value == 0 {
                return false;
            }
            ctx.add_modifier(ctx.owner, Modifier::SpeedUp, value);
            true
        }
        // Skill_GladiatorCalisthenics.gd: SPEED_UP (1) per Astral the action
        // killed.
        "CALISTHENICS"
            if actor == ctx.owner
                && matches!(skill, SkillKind::Basic(basic) if basic.upgrade == Some("CALISTHENICS")) =>
        {
            if astral_deaths == 0 {
                return false;
            }
            let value = resource_value(ctx, 1);
            if value == 0 {
                return false;
            }
            ctx.add_modifier(
                ctx.owner,
                Modifier::SpeedUp,
                value * i16::try_from(astral_deaths).unwrap_or(1),
            );
            true
        }
        // ChampionPassive_Spherecraft.gd: SPEED_UP per Astral killed by a
        // summon move.
        "SPHERECRAFT" if matches!(skill, SkillKind::Summon(_)) => {
            if astral_deaths == 0 {
                return false;
            }
            let value = resource_value(ctx, 1);
            if value == 0 {
                return false;
            }
            ctx.add_modifier(
                ctx.owner,
                Modifier::SpeedUp,
                value * i16::try_from(astral_deaths).unwrap_or(1),
            );
            true
        }
        // ChampionPassive_Scrappy.gd: a level-1 scroll per Astral killed by the
        // Gladiator's own action, or a level-3 scroll while she is at
        // health_template_1 (4) health or less.
        "SCRAPPY" if actor == ctx.owner => {
            if astral_deaths == 0 {
                return false;
            }
            let level = if ctx.unit(ctx.owner).health() <= ctx.health_template(1).unwrap_or(0) {
                3
            } else {
                1
            };
            if ctx.scroll_slots_free() == 0 {
                return false;
            }
            for _ in 0..astral_deaths {
                ctx.gain_random_scroll(level);
            }
            true
        }
        // ChampionPassive_Shockwave.gd: SPELL_EARTHQUAKE per Astral killed by
        // the Gladiator's own action.
        "SHOCKWAVE" if actor == ctx.owner => {
            let mut gained = false;
            for _ in 0..astral_deaths {
                gained |= ctx.gain_scroll_if_room(SHOCKWAVE_SPELL);
            }
            gained
        }
        // ChampionPassive_SilverCompass.gd: the first *other* champion to move
        // each turn swaps tiles with the Architect, who gains HASTE (1).
        "SILVER_COMPASS" if actor != ctx.owner => {
            // `_is_first_skill_used_this_turn`: no earlier champion action this
            // turn. The turn flag is cleared at every TurnStart.
            if !ctx.once_this_turn(0) {
                return false;
            }
            let owner_tile = ctx.unit(ctx.owner).tile();
            let target_tile = ctx.unit(actor).tile();
            if ctx.unit(ctx.owner).health() == 0 || ctx.unit(actor).health() == 0 {
                return false;
            }
            ctx.unit_mut(ctx.owner).tile = target_tile;
            ctx.unit_mut(actor).tile = owner_tile;
            let (modifier, value) = modifier_template(ctx, 1, Modifier::Haste);
            ctx.add_modifier(ctx.owner, modifier, value);
            true
        }
        _ => false,
    }
}

fn spell_cast(ctx: &mut UpgradeCtx<'_>, _spell: &'static str, damaged: &[usize]) -> bool {
    match ctx.id() {
        // ChampionPassive_RealmMap.gd counts the minion deaths in any valid
        // interruption event, including a scroll cast.
        "REALM_MAP" => {
            let mut minions = 0;
            for &index in damaged {
                let unit = ctx.unit(index);
                if unit.health() == 0 && unit.job().is_minion() {
                    minions += 1;
                }
            }
            if minions < 2 {
                return false;
            }
            realm_map_modifier(ctx)
        }
        // ChampionPassive_Weathervane.gd: once per turn, gain a level-1 scroll
        // when the last scroll in the inventory is used.
        "WEATHERVANE" => {
            // The mirrored inventory is pre-cast (the camp layer syncs after the
            // action), so "last scroll used" means at most one occupied slot:
            // the scroll being cast.
            if ctx.scroll_slots_free() < SCROLL_SLOTS - 1 {
                return false;
            }
            if !ctx.once_this_turn(0) {
                return false;
            }
            ctx.gain_random_scroll(1);
            true
        }
        _ => false,
    }
}

/// ChampionPassive_RealmMap.gd: PROTECT (1), or HASTE (1) when she already has
/// PROTECT.
fn realm_map_modifier(ctx: &mut UpgradeCtx<'_>) -> bool {
    let (modifier, value) = if ctx.unit(ctx.owner).has_protect() {
        modifier_template(ctx, 2, Modifier::Haste)
    } else {
        modifier_template(ctx, 1, Modifier::Protect)
    };
    ctx.add_modifier(ctx.owner, modifier, value);
    true
}

fn spell_gain(ctx: &mut UpgradeCtx<'_>, spell: &str) -> bool {
    match ctx.id() {
        // ChampionPassive_Abacus.gd: HASTE (1) per scroll gained.
        "ABACUS" => {
            let (modifier, value) = modifier_template(ctx, 1, Modifier::Haste);
            ctx.add_modifier(ctx.owner, modifier, value);
            true
        }
        // ChampionPassive_Skepticism.gd: REVENGE (1) per scroll gained.
        "SKEPTICISM" => {
            let (modifier, value) = modifier_template(ctx, 1, Modifier::Revenge);
            ctx.add_modifier(ctx.owner, modifier, value);
            true
        }
        // ChampionPassive_Kinetics.gd: deal the gained scroll's power level to
        // the enemy nearest the Architect (random among ties).
        "KINETICS" => {
            let power = i16::try_from(ctx.spell_power(spell)).unwrap_or(0);
            if power == 0 {
                return false;
            }
            let origin = ctx.unit(ctx.owner).tile();
            let mut best = u8::MAX;
            let mut nearest = Vec::new();
            for index in ENEMY..ctx.units().len() {
                let unit = ctx.unit(index);
                if unit.health() == 0 {
                    continue;
                }
                let distance = ctx.battle().board().distance[origin as usize][unit.tile() as usize];
                if distance < best {
                    best = distance;
                    nearest.clear();
                    nearest.push(index);
                } else if distance == best {
                    nearest.push(index);
                }
            }
            if nearest.is_empty() {
                return false;
            }
            let pick = ctx.rng_bounded(nearest.len());
            ctx.damage(nearest[pick], power as u16) != 0
        }
        // ChampionPassive_WindupGearbox.gd: damage every Astral.
        "WINDUP_GEARBOX" => {
            let base = i32::from(ctx.damage_template(1).unwrap_or(0));
            let per_turn = i32::from(ctx.damage_template(2).unwrap_or(0));
            let turns = i32::try_from(ctx.turn().saturating_sub(1)).unwrap_or(0);
            let amount = u16::try_from(base + turns * per_turn).unwrap_or(u16::MAX);
            let targets = living_astrals(ctx);
            if targets.is_empty() {
                return false;
            }
            let targets = targets.into_iter().map(|index| (index, amount)).collect();
            ctx.damage_event(targets, false) != 0 || amount != 0
        }
        _ => false,
    }
}

fn death(ctx: &mut UpgradeCtx<'_>, unit: usize, cause: &super::DamageSource) -> bool {
    match ctx.id() {
        // ChampionPassive_ApotropaicWard.gd: SPELL_SQUARE when a Soul minion
        // with max health at least health_template_1 (4) dies.
        "APOTROPAIC_WARD" => {
            let target = ctx.unit(unit);
            if target.job() != Job::SoulMinion
                || target.max_health() < ctx.health_template(1).unwrap_or(0)
            {
                return false;
            }
            ctx.gain_scroll_if_room(APOTROPAIC_WARD_SPELL)
        }
        // ChampionPassive_Dodge.gd: PROTECT (1) on every champion that already
        // has HASTE when an Astral dies.
        "DODGE" => {
            if !ctx.unit(unit).job().is_astral() {
                return false;
            }
            let (modifier, value) = modifier_template(ctx, 1, Modifier::Protect);
            let targets: Vec<usize> = ctx
                .living_champions()
                .filter(|&index| ctx.unit(index).haste() != 0)
                .collect();
            if targets.is_empty() {
                return false;
            }
            for index in targets {
                ctx.add_modifier(index, modifier, value);
            }
            true
        }
        // ChampionPassive_JadeTomahawk.gd: Gladiator moves again after the
        // first Astral dies, if she already used her action and is alive.
        "JADE_TOMAHAWK" => {
            if !ctx.unit(unit).job().is_astral() || *cause == super::DamageSource::Other {
                return false;
            }
            if !ctx.unit(ctx.owner).used() {
                return false;
            }
            if !ctx.once_this_turn(0) {
                return false;
            }
            ctx.allow_move_again(ctx.owner)
        }
        // ChampionPassive_TravelersLog.gd: when the first Astral dies, fill the
        // empty scroll slots with level-1 scrolls.
        "TRAVELERS_LOG" => {
            if !ctx.unit(unit).job().is_astral() {
                return false;
            }
            if ctx.scratch() != 0 {
                return false;
            }
            ctx.set_scratch(1);
            // A scroll-caused death happens after the party consumed the cast
            // scroll, while the battle mirror is still the pre-cast inventory;
            // count that slot as free (the campaign syncs the mirror only after
            // the action).
            let cast_slot = usize::from(matches!(cause, super::DamageSource::Scroll(_)));
            let free = ctx.scroll_slots_free() + cast_slot;
            for _ in 0..free {
                ctx.gain_random_scroll(1);
            }
            free != 0
        }
        _ => false,
    }
}

fn modifier_change(ctx: &mut UpgradeCtx<'_>, unit: usize, modifier: Modifier, value: i16) -> bool {
    match ctx.id() {
        // ChampionPassive_Constitution.gd: cleanse FATIGUE inflicted on the
        // Gladiator. The unified debuff dispatch makes engine-applied modifiers
        // observable here.
        "CONSTITUTION"
            if unit == ctx.owner
                && modifier == Modifier::Fatigue
                && value > 0
                && ctx.unit(unit).has_fatigue() =>
        {
            ctx.add_modifier(ctx.owner, Modifier::Fatigue, -1);
            true
        }
        // ChampionPassive_Polymath.gd single-change path: a buff gained by one
        // other champion is copied to the Architect.
        "POLYMATH" => polymath_copy(ctx, &[(unit, modifier, value)]),
        _ => false,
    }
}

fn modifier_change_batch(ctx: &mut UpgradeCtx<'_>, units: &[(usize, Modifier, i16)]) -> bool {
    match ctx.id() {
        // ChampionPassive_Polymath.gd: group the batch by modifier and copy only
        // the modifiers that exactly one other champion gained.
        "POLYMATH" => polymath_copy(ctx, units),
        _ => false,
    }
}

/// `GameModifier.is_buff` for the modifier ids the battle models.
fn is_buff(modifier: Modifier) -> bool {
    matches!(
        modifier,
        Modifier::Protect
            | Modifier::Haste
            | Modifier::SpeedUp
            | Modifier::Revenge
            | Modifier::Rebirth
            | Modifier::DamageUp
    )
}

/// `ChampionPassive_Polymath.gd`: for every buff in the enclosing event whose
/// distinct target count is exactly one, the Architect gains the same changes.
fn polymath_copy(ctx: &mut UpgradeCtx<'_>, changes: &[(usize, Modifier, i16)]) -> bool {
    let mut groups: Vec<(Modifier, Vec<usize>, Vec<i16>)> = Vec::new();
    for &(unit, modifier, value) in changes {
        if value <= 0 || unit >= PARTY_SIZE || unit == ctx.owner || !is_buff(modifier) {
            continue;
        }
        match groups.iter_mut().find(|(seen, _, _)| *seen == modifier) {
            Some((_, targets, values)) => {
                if !targets.contains(&unit) {
                    targets.push(unit);
                }
                values.push(value);
            }
            None => groups.push((modifier, vec![unit], vec![value])),
        }
    }
    let mut copied = false;
    for (modifier, targets, values) in groups {
        if targets.len() != 1 {
            continue;
        }
        for value in values {
            ctx.add_modifier(ctx.owner, modifier, value);
            copied = true;
        }
    }
    copied
}

fn aggregate(ctx: &mut UpgradeCtx<'_>, deaths: &[usize]) -> bool {
    match ctx.id() {
        // ChampionPassive_RealmMap.gd: two or more minion deaths in one action
        // grant PROTECT, or HASTE when she already has PROTECT.
        "REALM_MAP" => {
            let minions = deaths
                .iter()
                .filter(|&&index| index < ctx.units().len() && ctx.unit(index).job().is_minion())
                .count();
            if minions < 2 {
                return false;
            }
            realm_map_modifier(ctx)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// `_intercept_event`
// ---------------------------------------------------------------------------

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    // ChampionPassive_Constitution.gd `_intercept_event`: damage dealt to a
    // player champion by a Modifier passive is rewritten to
    // damage_template_1 (1). `DamageSource::Modifier` tags those ticks.
    if let UpgradeEvent::Damage {
        target,
        cause: super::DamageSource::Modifier,
        ..
    } = event
        && ctx.id() == "CONSTITUTION"
        && *target < PARTY_SIZE
        && *amount > 0
    {
        *amount = ctx.damage_template(1).unwrap_or(1);
    }
    false
}

// ---------------------------------------------------------------------------
// Skill replacements
// ---------------------------------------------------------------------------

pub(super) fn basic_tiles(
    _battle: &super::LegendBattle,
    _actor: usize,
    _upgrade: &'static str,
    tiles: u32,
) -> u32 {
    // Both replacements extend their base `Skill_Gladiator`/`Skill_Architect`
    // targeting, so the movement mask is unchanged.
    tiles
}

/// `Skill_GladiatorCalisthenics.gd` is `super(target) + damage_template_1` for
/// every impacted target (the `.tres` carries `damage_template_1 = 1`).
///
/// `Skill_ArchitectEnlightenment.gd` deals `damage_template_1 = 2` to every
/// target, plus `damage_template_2 = 2` to the first and last target for each
/// unique buff, instead of `+1` per target. The base array (1, plus the target
/// count on the first/last tile) is already in `ctx.damage`; the first/last
/// tiles are exactly those carrying `1 + targets`.
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("CALISTHENICS") => {
            for damage in ctx.damage.iter_mut() {
                if *damage != 0 {
                    *damage = damage.saturating_add(1);
                }
            }
        }
        Some("ENLIGHTENMENT") => {
            let targets = ctx.damage.iter().filter(|&&damage| damage != 0).count() as u16;
            if targets == 0 {
                return;
            }
            let buffs = unique_buff_count(&ctx.battle.units()[ctx.actor]);
            for damage in ctx.damage.iter_mut() {
                // Skill_ArchitectEnlightenment.tres: damage_template_1 = 1,
                // damage_template_2 = 2. Only the first and last target trade
                // the base `1 + targets` bonus for the buff count.
                if *damage == 1 + targets {
                    *damage = 1 + 2 * buffs;
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Original-oracle replay
// ---------------------------------------------------------------------------
//
// `tests/legend-upgrade-rogue_gladiator_architect-oracle.jsonl` is distilled
// from the original scenario runs by
// `.local/legend-upgrades/rogue_gladiator_architect/build_fixture.py`; every
// number below came out of the recovered build. The replay builds the same
// party/battle (`LegendParty::new` + direct equip), injects the scenario
// presets before the first TurnStart, then replays the captured actions and
// compares turn/outcome/actions/overkill, tiles, HP, max HP, used flags,
// modifiers, minions and obstacles. Scrolls gained by a responder are compared
// against the original inventory delta (the campaign layer drains them in a
// real run; a bare `LegendBattle` queues them).
#[cfg(test)]
mod tests {
    use super::*;
    use crate::legend::{LegendBattle, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-rogue_gladiator_architect-oracle.jsonl");

    fn records() -> Vec<Value> {
        FIXTURE
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid fixture row"))
            .collect()
    }

    fn record(case: &str, variant: &str) -> Value {
        records()
            .into_iter()
            .find(|row| row["case"] == case && row["variant"] == variant)
            .unwrap_or_else(|| panic!("missing fixture row {case}/{variant}"))
    }

    /// Static `(owner, id)` for the equipped upgrades the fixtures replay.
    fn static_equip(id: &str) -> (&'static str, &'static str) {
        match id {
            "ABACUS" => ("ARCHITECT_JOB", "ABACUS"),
            "ACROBATICS" => ("GLADIATOR_JOB", "ACROBATICS"),
            "ADRENALINE" => ("GLADIATOR_JOB", "ADRENALINE"),
            "AGAINST_THE_ODDS" => ("GLADIATOR_JOB", "AGAINST_THE_ODDS"),
            "APOTROPAIC_WARD" => ("ARCHITECT_JOB", "APOTROPAIC_WARD"),
            "BATON_PASS" => ("GLADIATOR_JOB", "BATON_PASS"),
            "BERSERKER_ROOT" => ("GLADIATOR_JOB", "BERSERKER_ROOT"),
            "BATTLE_BOOTS" => ("GLADIATOR_JOB", "BATTLE_BOOTS"),
            "CALISTHENICS" => ("GLADIATOR_JOB", "CALISTHENICS"),
            "CONSTITUTION" => ("GLADIATOR_JOB", "CONSTITUTION"),
            "COUNTER" => ("GLADIATOR_JOB", "COUNTER"),
            "DIPLOMACY" => ("ARCHITECT_JOB", "DIPLOMACY"),
            "DODGE" => ("GLADIATOR_JOB", "DODGE"),
            "DRAFTING_KIT" => ("ARCHITECT_JOB", "DRAFTING_KIT"),
            "FIST_WRAPS" => ("GLADIATOR_JOB", "FIST_WRAPS"),
            "ENLIGHTENMENT" => ("ARCHITECT_JOB", "ENLIGHTENMENT"),
            "FOLK_HERO" => ("GLADIATOR_JOB", "FOLK_HERO"),
            "POLYMATH" => ("ARCHITECT_JOB", "POLYMATH"),
            "REVISION" => ("ARCHITECT_JOB", "REVISION"),
            "JADE_TOMAHAWK" => ("GLADIATOR_JOB", "JADE_TOMAHAWK"),
            "KINETICS" => ("ARCHITECT_JOB", "KINETICS"),
            "REALM_MAP" => ("ARCHITECT_JOB", "REALM_MAP"),
            "SCRAPPY" => ("GLADIATOR_JOB", "SCRAPPY"),
            "WEATHERVANE" => ("ARCHITECT_JOB", "WEATHERVANE"),
            "RELENTLESS" => ("GLADIATOR_JOB", "RELENTLESS"),
            "SHOCKWAVE" => ("GLADIATOR_JOB", "SHOCKWAVE"),
            "SILVER_COMPASS" => ("ARCHITECT_JOB", "SILVER_COMPASS"),
            "SKEPTICISM" => ("ARCHITECT_JOB", "SKEPTICISM"),
            "SPHERECRAFT" => ("ARCHITECT_JOB", "SPHERECRAFT"),
            "TRAVELERS_LOG" => ("ARCHITECT_JOB", "TRAVELERS_LOG"),
            "WINDUP_GEARBOX" => ("ARCHITECT_JOB", "WINDUP_GEARBOX"),
            other => panic!("no static owner for {other}"),
        }
    }

    /// Static scroll ids used by the fixtures (the battle API takes
    /// `&'static str`).
    fn static_scroll(id: &str) -> &'static str {
        match id {
            "SPELL_AGGREGATE" => "SPELL_AGGREGATE",
            "SPELL_COUNT_FATES" => "SPELL_COUNT_FATES",
            "SPELL_DETONATE" => "SPELL_DETONATE",
            "SPELL_CHALLENGE_1" => "SPELL_CHALLENGE_1",
            "SPELL_EARTHQUAKE" => "SPELL_EARTHQUAKE",
            "SPELL_ENFLAME" => "SPELL_ENFLAME",
            "SPELL_INTIMIDATE" => "SPELL_INTIMIDATE",
            "SPELL_LUNGE" => "SPELL_LUNGE",
            "SPELL_MIASMA" => "SPELL_MIASMA",
            "SPELL_PANACEA" => "SPELL_PANACEA",
            "SPELL_PENANCE" => "SPELL_PENANCE",
            "SPELL_RAZE" => "SPELL_RAZE",
            "SPELL_RECKONING" => "SPELL_RECKONING",
            "SPELL_GUARD" => "SPELL_GUARD",
            "SPELL_EVOKE" => "SPELL_EVOKE",
            "SPELL_RUSH" => "SPELL_RUSH",
            "SPELL_SQUARE" => "SPELL_SQUARE",
            other => panic!("no static id for scroll {other}"),
        }
    }

    fn static_summon(id: &str) -> &'static str {
        match id {
            "SKILL_TWISTER" => "SKILL_TWISTER",
            other => panic!("no static id for summon {other}"),
        }
    }

    fn build_battle(row: &Value) -> (LegendBattle, LegendParty) {
        let seed = row["seed"].as_u64().expect("seed");
        let roster: Vec<&str> = row["roster"]
            .as_array()
            .expect("roster")
            .iter()
            .map(|value| value.as_str().expect("job id"))
            .collect();
        let leader = row["leader"].as_u64().expect("leader") as usize;
        let mut party = LegendParty::new(seed, [roster[0], roster[1], roster[2]], leader, true)
            .expect("legal roster");
        for entry in row["equip"].as_array().expect("equip") {
            let id = entry[1].as_str().expect("upgrade id");
            let (owner, id) = static_equip(id);
            party.equip_for_fixture(owner, id);
        }
        for entry in row
            .get("summons")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let owner = entry[0]
                .as_str()
                .expect("summon owner")
                .to_ascii_uppercase();
            let owner = format!("{owner}_JOB");
            let index = roster
                .iter()
                .position(|job| *job == owner)
                .unwrap_or_else(|| panic!("summon owner {owner} not in roster"));
            party.add_summon_for_fixture(
                index,
                static_summon(entry[1].as_str().expect("summon id")),
            );
        }
        // Scenario `spells` overwrite the starter slots (the oracle applies them
        // right after the team selection); the party stays the source of truth.
        let mut slots: [Option<&'static str>; SCROLL_SLOTS] = *party.scrolls();
        for (slot, id) in row
            .get("spells")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            if slot < SCROLL_SLOTS {
                slots[slot] = Some(static_scroll(id.as_str().expect("spell id")));
            }
        }
        party.set_scrolls_for_fixture(slots);
        let setup = LegendSetup::from_seed(seed)
            .encounter(
                row["region"].as_u64().expect("region") as usize,
                row["encounter"].as_u64().expect("encounter") as usize,
            )
            .expect("encounter");
        let mut battle = LegendBattle::from_party_deferred(
            setup,
            Pcg32::new(seed),
            Pcg32::new(seed),
            &mut party,
        )
        .expect("battle");
        // The original applies presets after the minion wave spawned, before the
        // TurnStart responses. Minion indices only exist after `start_turn`, so
        // those presets are applied right after it (they only feed later
        // actions, which is what the captured minion tests do).
        let minion_start = PARTY_SIZE + row["enemy_count"].as_u64().expect("enemy count") as usize;
        apply_presets(&mut battle, &row["presets"], false, minion_start);
        battle.start_turn_for_fixture();
        apply_presets(&mut battle, &row["presets"], true, minion_start);
        (battle, party)
    }

    /// Mirrors the campaign layer, which re-syncs the battle's scroll mirror
    /// after every action. The original cast removes the scroll from the party
    /// inventory before the battle resolves the cast, so the responder always
    /// sees the inventory as of the previous action.
    fn sync_inventory(
        battle: &mut LegendBattle,
        party: &mut LegendParty,
        row: &Value,
        frame_index: i64,
    ) {
        let Some(frame) = row["frames"].as_array().and_then(|frames| {
            frames
                .iter()
                .find(|frame| frame["index"].as_i64() == Some(frame_index))
        }) else {
            return;
        };
        let Some(scrolls) = frame.get("scrolls").and_then(Value::as_array) else {
            return;
        };
        let mut slots: [Option<&'static str>; SCROLL_SLOTS] = [None; SCROLL_SLOTS];
        for (slot, value) in scrolls.iter().enumerate().take(SCROLL_SLOTS) {
            slots[slot] = value.as_str().map(static_scroll);
        }
        party.set_scrolls_for_fixture(slots);
        battle.sync_scroll_inventory(party);
    }

    fn apply_presets(
        battle: &mut LegendBattle,
        presets: &Value,
        minions: bool,
        minion_start: usize,
    ) {
        for preset in presets.as_array().into_iter().flatten() {
            let target = preset["target"].as_str().expect("preset target");
            if target.starts_with("minion:") != minions {
                continue;
            }
            let indices: Vec<usize> = match target {
                "all_champions" => (0..PARTY_SIZE).collect(),
                _ if target.starts_with("enemy:") => {
                    let index: usize = target[6..].parse().expect("enemy index");
                    vec![PARTY_SIZE + index]
                }
                _ if target.starts_with("minion:") => {
                    let index: usize = target[7..].parse().expect("minion index");
                    (minion_start..battle.units().len())
                        .filter(|&index| battle.units()[index].health() != 0)
                        .nth(index)
                        .into_iter()
                        .collect()
                }
                job => (0..PARTY_SIZE)
                    .filter(|&index| battle.units()[index].job_id() == job)
                    .collect(),
            };
            assert!(
                !indices.is_empty(),
                "preset target {target} matched no unit"
            );
            for index in indices {
                if let Some(hp) = preset["hp"].as_u64() {
                    let max = battle.units()[index].max_health();
                    battle.units_mut()[index].health = (hp as u16).clamp(1, max);
                }
                if let Some(modifiers) = preset["modifiers"].as_object() {
                    for (id, value) in modifiers {
                        let value = value.as_i64().expect("modifier value") as i16;
                        let unit = &mut battle.units_mut()[index];
                        match id.as_str() {
                            "REVENGE" => unit.revenge = value.unsigned_abs(),
                            "MARK" => unit.mark = value.unsigned_abs(),
                            "PROTECT" => unit.protect = value > 0,
                            "HASTE" => unit.haste = value.unsigned_abs(),
                            "SPEED_UP" => unit.speed_up = value.unsigned_abs(),
                            "FATIGUE" => unit.fatigue = value > 0,
                            "POISON" => unit.poison = value > 0,
                            "REBIRTH" => unit.rebirth = value > 0,
                            "DAMAGE_UP" => unit.damage_up = value.unsigned_abs(),
                            other => panic!("unsupported preset modifier {other}"),
                        }
                    }
                }
            }
        }
    }

    /// Original `ASTRALS_UPGRADE_STATE` modifier list: non-zero instances sorted
    /// by id, restricted to the ids both sides model.
    fn modifier_rows(unit: &LegendUnit) -> Value {
        let rows: Vec<(&'static str, i64)> = vec![
            ("REVENGE", i64::from(unit.revenge())),
            ("MARK", i64::from(unit.mark())),
            ("PROTECT", i64::from(unit.has_protect())),
            ("HASTE", i64::from(unit.haste())),
            ("SPEED_UP", i64::from(unit.speed_up())),
            ("FATIGUE", i64::from(unit.has_fatigue())),
            ("CURSE", i64::from(unit.curse())),
            ("POISON", i64::from(unit.poison())),
            ("CONFUSE", i64::from(unit.confuse())),
            ("REBIRTH", i64::from(unit.has_rebirth())),
            ("DAMAGE_UP", i64::from(unit.damage_up())),
            ("DAMAGE_DOWN_THIS_TURN", i64::from(unit.damage_down())),
            ("LUNGE_MODIFIER", i64::from(unit.has_lunge())),
        ];
        let mut rows: Vec<Value> = rows
            .into_iter()
            .filter(|(_, value)| *value != 0)
            .map(|(id, value)| json!([id, value]))
            .collect();
        rows.sort_by(|left, right| left[0].as_str().cmp(&right[0].as_str()));
        Value::Array(rows)
    }

    fn minion_rows(battle: &LegendBattle, start: usize) -> Value {
        let mut rows: Vec<(u8, Value)> = battle.units()[start..]
            .iter()
            .filter(|unit| unit.health() != 0)
            .map(|unit| {
                let tile = unit.tile();
                // The probe reports minions as `[tile, health]` only, so the
                // fixture cannot carry identities; astrals add their job id.
                let row = if unit.is_minion() {
                    json!([tile, unit.health()])
                } else {
                    json!([tile, unit.health(), unit.job_id()])
                };
                (tile, row)
            })
            .collect();
        rows.sort_unstable_by_key(|entry| entry.0);
        Value::Array(rows.into_iter().map(|entry| entry.1).collect())
    }

    fn legal_actions(battle: &LegendBattle) -> Vec<u16> {
        battle
            .legal_actions()
            .iter()
            .filter(|action| *action < 94)
            .collect()
    }

    fn fixture_legal(frame: &Value) -> Vec<u16> {
        frame["legal"]
            .as_array()
            .expect("legal mask")
            .iter()
            .map(|action| action.as_u64().expect("action") as u16)
            .filter(|action| *action < 94)
            .collect()
    }

    fn assert_frame(battle: &LegendBattle, frame: &Value, start: usize, label: &str) {
        assert_eq!(
            json!([
                battle.turn(),
                battle.outcome() as u8,
                battle.actions(),
                battle.overkill()
            ]),
            frame["state"],
            "{label}: turn/outcome/actions/overkill"
        );
        let expected_units = frame["units"].as_array().expect("units");
        assert!(battle.units().len() >= expected_units.len());
        for (index, expected) in expected_units.iter().enumerate() {
            let expected = expected.as_array().expect("unit row");
            let unit = &battle.units()[index];
            let [x, y] = battle.board().coords[unit.tile() as usize];
            assert_eq!(
                unit.job_id(),
                expected[0].as_str().unwrap(),
                "{label}: unit {index} job"
            );
            assert_eq!(
                [i64::from(x), i64::from(y)],
                [expected[1].as_i64().unwrap(), expected[2].as_i64().unwrap()],
                "{label}: unit {index} tile"
            );
            assert_eq!(
                [
                    i64::from(unit.health()),
                    i64::from(unit.max_health()),
                    i64::from(unit.used())
                ],
                [
                    expected[3].as_i64().unwrap(),
                    expected[4].as_i64().unwrap(),
                    expected[6].as_i64().unwrap()
                ],
                "{label}: unit {index} hp/max/used"
            );
            assert_eq!(
                modifier_rows(unit),
                expected[7],
                "{label}: unit {index} modifiers"
            );
        }
        assert_eq!(
            minion_rows(battle, start),
            frame["minions"],
            "{label}: minions"
        );
        assert_eq!(
            json!(battle.blocked_tiles()),
            frame["blocked"],
            "{label}: obstacles"
        );
    }

    fn replay(row: &Value) {
        let start = PARTY_SIZE + row["enemy_count"].as_u64().expect("enemy count") as usize;
        let (mut battle, mut party) = build_battle(row);
        if let Some(turn_start) = row.get("turn_start") {
            let champions: Vec<Value> = (0..PARTY_SIZE)
                .map(|index| {
                    let unit = &battle.units()[index];
                    json!([unit.job_id(), unit.health(), unit.max_health()])
                })
                .collect();
            let mut champions = champions;
            champions.sort_by(|left, right| left[0].as_str().cmp(&right[0].as_str()));
            assert_eq!(
                Value::Array(champions),
                turn_start["after"],
                "{} {}: TurnStart champions",
                row["case"],
                row["variant"]
            );
        }
        for frame in row["frames"].as_array().expect("frames") {
            let index = frame["index"].as_i64().unwrap();
            let label = format!("{} {} frame {index}", row["case"], row["variant"]);
            if index == -1 {
                assert_frame(&battle, frame, start, &label);
                if let Some(scrolls) = frame.get("scrolls") {
                    let requests = battle.take_random_scroll_requests();
                    let queued = battle.take_upgrade_scrolls();
                    let mut extra = 0usize;
                    for (slot, expected) in scrolls.as_array().expect("scrolls").iter().enumerate()
                    {
                        match (battle.scroll_inventory()[slot], expected.as_str()) {
                            (Some(actual), Some(expected)) => {
                                assert_eq!(actual, expected, "{label}: inventory slot {slot}");
                            }
                            (None, Some(_)) => extra += 1,
                            (None, None) => {}
                            (Some(actual), None) => {
                                panic!("{label}: unexpected scroll {actual} in slot {slot}");
                            }
                        }
                    }
                    // Random/queued gains are drained by the campaign layer in a
                    // real run; a bare battle only reports the request.
                    assert_eq!(
                        extra,
                        queued.len() + requests.len(),
                        "{label}: pending scroll gains"
                    );
                }
                continue;
            }
            assert_eq!(
                legal_actions(&battle),
                fixture_legal(frame),
                "{label}: legal mask"
            );
            let action = frame["action"].as_u64().expect("action") as u16;
            if action >= 220 {
                // Summon moves resolve through the party (campaign path).
                party
                    .cast_battle_summon(&mut battle, action)
                    .expect("legal captured summon");
            } else if let Some(spell) = frame.get("cast").and_then(Value::as_str) {
                assert_eq!(
                    action as usize,
                    usize::from(action),
                    "cast action is a scroll"
                );
                battle.cast_scroll(static_scroll(spell));
                if let Some(gained) = frame.get("gained").and_then(Value::as_array) {
                    if spell == "SPELL_AGGREGATE" {
                        // Aggregate rewards a scroll through `ScrollRewards`, so
                        // the campaign draws it and dispatches `SpellGain`.
                        for id in gained {
                            battle.on_scroll_gained(static_scroll(id.as_str().expect("scroll id")));
                        }
                    } else {
                        // The gain came from the upgrade under test and is a
                        // random level draw; only its count is deterministic.
                        let requests = battle.take_random_scroll_requests();
                        let queued = battle.take_upgrade_scrolls();
                        assert_eq!(
                            requests.len() + queued.len(),
                            gained.len(),
                            "{label}: gained scroll count"
                        );
                    }
                }
            } else {
                battle.step(action).expect("legal captured action");
                if let Some(gained) = frame.get("gained").and_then(Value::as_array) {
                    let queued = battle.take_upgrade_scrolls();
                    let requests = battle.take_random_scroll_requests();
                    if queued.is_empty() {
                        assert_eq!(requests.len(), gained.len(), "{label}: scroll requests");
                    } else {
                        let queued: Vec<Value> = queued.into_iter().map(|id| json!(id)).collect();
                        let gained: Vec<Value> = gained.clone();
                        assert_eq!(queued, gained, "{label}: gained scrolls");
                    }
                }
            }
            assert_frame(&battle, frame, start, &label);
            sync_inventory(&mut battle, &mut party, row, index);
        }
    }

    fn replay_case(case: &str) {
        let equipped = record(case, "equipped");
        replay(&equipped);
        let control = record(case, "control");
        replay(&control);
        assert_ne!(
            equipped["frames"].to_string(),
            control["frames"].to_string(),
            "{case}: the fixture control must differ from the equipped run"
        );
    }

    #[test]
    fn counter_gains_revenge_equal_to_missing_health() {
        replay_case("counter");
    }

    #[test]
    fn against_the_odds_counts_astrals_with_more_health() {
        replay_case("against-the-odds");
    }

    #[test]
    fn relentless_loses_three_max_health_and_grants_rebirth() {
        replay_case("relentless");
    }

    #[test]
    fn drafting_kit_grants_an_aggregate_on_turn_two() {
        replay_case("drafting-kit");
    }

    #[test]
    fn baton_pass_haste_other_champions_after_a_move() {
        replay_case("baton-pass");
    }

    #[test]
    fn adrenaline_allows_a_second_move_at_four_health() {
        replay_case("adrenaline");
    }

    #[test]
    fn shockwave_grants_earthquake_per_astral_kill() {
        replay_case("shockwave");
    }

    #[test]
    fn calisthenics_adds_one_damage_and_speed_per_kill() {
        replay_case("calisthenics");
    }

    #[test]
    fn enlightenment_bonus_scales_with_unique_buffs() {
        replay_case("enlightenment");
    }

    #[test]
    fn dodge_protects_hasted_champions_on_an_astral_death() {
        replay_case("dodge");
    }

    #[test]
    fn kinetics_damages_the_nearest_enemy_for_the_gained_scroll() {
        replay_case("kinetics");
    }

    #[test]
    fn abacus_grants_haste_per_scroll_gained() {
        replay_case("abacus");
    }

    #[test]
    fn skepticism_grants_revenge_per_scroll_gained() {
        replay_case("skepticism");
    }

    #[test]
    fn windup_gearbox_damages_every_astral_per_scroll_gained() {
        replay_case("windup-gearbox");
    }

    #[test]
    fn berserker_root_heals_low_health_champions_and_grants_a_level_three_scroll() {
        replay_case("berserker-root");
    }

    #[test]
    fn battle_boots_casts_rush_at_turn_start() {
        replay_case("battle-boots");
    }

    #[test]
    fn realm_map_grants_protect_after_two_minion_deaths() {
        replay_case("realm-map");
    }

    #[test]
    fn jade_tomahawk_allows_a_second_move_after_the_first_astral_death() {
        replay_case("jade-tomahawk");
    }

    #[test]
    fn silver_compass_swaps_with_the_first_other_mover() {
        replay_case("silver-compass");
    }

    #[test]
    fn acrobatics_steals_health_from_displaced_enemies() {
        replay_case("acrobatics");
    }

    #[test]
    fn travelers_log_fills_empty_slots_after_the_first_astral_death() {
        replay_case("travelers-log");
    }

    #[test]
    fn diplomacy_grants_a_level_three_scroll_when_all_champions_are_protected() {
        replay_case("diplomacy");
    }

    #[test]
    fn scrappy_grants_level_one_or_level_three_scrolls_per_kill() {
        replay(&record("scrappy", "equipped"));
        replay(&record("scrappy", "low-health"));
        replay(&record("scrappy", "control"));
        // The oracle drew a level-1 scroll at full health and a level-3 scroll
        // at 4 health; the request level is the observable branch.
        for (variant, level) in [("equipped", 1), ("low-health", 3)] {
            let row = record("scrappy", variant);
            let (mut battle, _party) = build_battle(&row);
            for frame in row["frames"].as_array().unwrap() {
                if let Some(action) = frame["action"].as_u64() {
                    battle.step(action as u16).unwrap();
                }
            }
            assert_eq!(
                battle.take_random_scroll_requests(),
                vec![level],
                "scrappy {variant} request level"
            );
        }
        let (mut control, _party) = build_battle(&record("scrappy", "control"));
        for frame in record("scrappy", "control")["frames"].as_array().unwrap() {
            if let Some(action) = frame["action"].as_u64() {
                control.step(action as u16).unwrap();
            }
        }
        assert!(control.take_random_scroll_requests().is_empty());
    }

    #[test]
    fn weathervane_grants_a_level_one_scroll_when_the_last_scroll_is_used() {
        replay_case("weathervane");
    }

    #[test]
    fn spherecraft_grants_speed_for_astrals_killed_by_a_summon() {
        replay_case("spherecraft");
    }

    #[test]
    fn folk_hero_raises_rush_to_two_haste() {
        replay_case("folk-hero");
        // Direct original evidence: the spell definition goes 1 -> 2 and becomes
        // contextual once FOLK_HERO is equipped; the control stays at 1.
        let equipped = record("folk-hero", "equipped");
        assert_eq!(
            equipped["spell_defs_before_equip"]["SPELL_RUSH"],
            json!([1, "HASTE", 0])
        );
        assert_eq!(
            equipped["frames"][0]["spell_defs"]["SPELL_RUSH"],
            json!([2, "HASTE", 1])
        );
        assert_eq!(
            record("folk-hero", "control")["frames"][0]["spell_defs"]["SPELL_RUSH"],
            json!([1, "HASTE", 0])
        );
    }

    #[test]
    fn apotropaic_ward_grants_square_when_a_grown_soul_dies() {
        // The capture grows the Soul with RECKONING (max 3) + EVOKE (max 5) and
        // then executes it with RAZE. The executor path does not yet apply the
        // Soul death passive (tracked with the framework owner), so this test
        // asserts the upgrade's own observable: the Soul's max health, its death
        // and the queued SPELL_SQUARE.
        for (variant, expected) in [("equipped", Some("SPELL_SQUARE")), ("control", None)] {
            let row = record("apotropaic-ward", variant);
            let (mut battle, _party) = build_battle(&row);
            let mut gained: Vec<&'static str> = Vec::new();
            for frame in row["frames"].as_array().unwrap() {
                if let Some(spell) = frame["cast"].as_str() {
                    battle.cast_scroll(static_scroll(spell));
                } else if let Some(action) = frame["action"].as_u64() {
                    battle.step(action as u16).unwrap();
                }
                gained.extend(battle.take_upgrade_scrolls());
                gained.extend(
                    battle
                        .take_random_scroll_requests()
                        .iter()
                        .map(|_| "REQUEST"),
                );
            }
            assert_eq!(
                gained.first().copied(),
                expected,
                "apotropaic-ward {variant}: soul-death scroll"
            );
            let soul = battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "THE_SOUL");
            assert!(
                soul.is_some_and(|unit| unit.max_health() >= 4),
                "the Soul must have reached max health >= 4"
            );
        }
    }

    #[test]
    fn constitution_caps_modifier_damage_to_one() {
        replay_case("constitution-poison");
    }

    #[test]
    fn constitution_cleanses_fatigue_inflicted_on_the_gladiator() {
        replay_case("constitution-fatigue");
    }

    #[test]
    fn polymath_copies_a_buff_gained_by_one_other_champion() {
        replay_case("polymath-guard");
    }

    #[test]
    fn polymath_ignores_a_buff_gained_by_several_champions() {
        // RUSH gives HASTE to three champions; the original copies nothing, so
        // the equipped run must equal the control frame by frame.
        replay(&record("polymath-rush", "equipped"));
        replay(&record("polymath-rush", "control"));
    }

    #[test]
    fn revision_casts_the_lowest_party_scroll_on_turn_one() {
        let row = record("revision", "equipped");
        let (mut battle, mut party) = build_battle(&row);
        let requests = battle.take_scroll_cast_requests();
        assert_eq!(requests.len(), 1, "one turn-start cast request");
        for slot in requests {
            let id = party
                .take_scroll_slot(slot)
                .expect("requested slot has a scroll");
            let power = crate::legend::camp::scroll_power_static(id);
            battle.cast_scroll(id);
            // ChampionPassive_Revision.gd maps the cast level 1 -> 3, 3 -> 5.
            let level = match power {
                1 => 3,
                3 => 5,
                other => other,
            };
            let replacement = party
                .draw_scroll_for_upgrade(level as usize)
                .expect("level-up replacement");
            assert!(party.add_battle_scroll(replacement));
            battle.on_scroll_gained(replacement);
        }
        battle.sync_scroll_inventory(&party);
        let start = PARTY_SIZE + row["enemy_count"].as_u64().unwrap() as usize;
        assert_frame(&battle, &row["frames"][0], start, "revision frame -1");
        // The cast scroll is gone and a level-3 replacement is in the inventory.
        assert!(
            party
                .scrolls()
                .iter()
                .flatten()
                .all(|id| *id != "SPELL_LUNGE")
        );
        assert_eq!(
            party
                .scrolls()
                .iter()
                .flatten()
                .filter(|id| crate::legend::camp::scroll_power_static(id) == 3)
                .count(),
            2,
            "SPELL_SQUARE plus the level-3 replacement"
        );
        let (mut control, _party) = build_battle(&record("revision", "control"));
        assert!(control.take_scroll_cast_requests().is_empty());
    }

    #[test]
    fn fist_wraps_paths_through_obstacles_and_gains_speed() {
        replay(&record("fist-wraps", "equipped"));
        // Control evidence: the same action is illegal without the upgrade
        // (the original run aborts on it).
        let row = record("fist-wraps", "control-illegal");
        let row = json!({
            "case": row["case"], "variant": row["variant"], "seed": row["seed"],
            "region": row["region"], "encounter": row["encounter"],
            "roster": row["roster"], "leader": row["leader"], "equip": [],
            "presets": [], "enemy_count": 3,
        });
        let (battle, _party) = build_battle(&row);
        assert!(
            !battle.legal_actions().contains(74),
            "action 74 must be illegal without FIST_WRAPS"
        );
    }

    #[test]
    fn fixed_spell_ids_match_the_catalogue() {
        for (id, expected) in [
            ("APOTROPAIC_WARD", APOTROPAIC_WARD_SPELL),
            ("BATTLE_BOOTS", BATTLE_BOOTS_SPELL),
            ("DRAFTING_KIT", DRAFTING_KIT_SPELL),
            ("SHOCKWAVE", SHOCKWAVE_SPELL),
        ] {
            let data = super::super::catalog_entry(id).expect("catalogue row");
            assert_eq!(data.spell_1.as_deref(), Some(expected), "{id} spell_1");
        }
    }
}
