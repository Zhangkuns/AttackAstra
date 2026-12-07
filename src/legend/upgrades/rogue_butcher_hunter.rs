//! Camp upgrades owned by BUTCHER and HUNTER (36 ids).
//!
//! Every effect is transcribed from the original scripts under
//! `.local/recovered/content/champions/{butcher,hunter}/upgrades/**/*.gd`.
//! Template values come from the oracle catalogue dump through
//! [`UpgradeCtx`]'s accessors; only `.tres` data the dump cannot express (the
//! `spell_*` grants) is mirrored as a constant below.
//!
//! Owned ids:
//! ```text
//!     "ABOMINATION", "BAIT", "BLOODHOUND", "BOUNTY", "BRAIN_SCREWS", "BREAK",
//!     "CAMOUFLAGE", "CARRION_FEEDER", "CLAUSTROPHOBIA", "DISRUPTOR", "EXORCISE", "GLOOM",
//!     "GRUDGE", "HUNGER", "MASK_OF_RAGE", "NOCTURNAL", "NOMAD", "OBSIDIAN",
//!     "ONYX", "PACK_TACTICS", "PUPPET", "SCARECROW", "SCAVENGE", "SCRIMSHAW",
//!     "SHATTER", "SNARE", "SNIPER", "STYGIAN_SHACKLE", "SUPERSTITION", "THROWING_DAGGERS",
//!     "TOXIC", "UNLEASH", "VAMPIRISM", "VOLATILE", "VOLLEY", "WINDWOLF",
//! ```
//!
//! Framework limits that shape the per-id status in
//! `data/upgrade-coverage-rogue_butcher_hunter.json`:
//!
//! * `Death` is not interceptable, so OBSIDIAN's +1/+3 is applied where this
//!   file's `Death.overkill` observers read it (captured end-to-end: 3 -> 6
//!   overkill, WINDWOLF HASTE 6 -> 12). Other batch files' observers and the
//!   engine's XP overkill counter need a writable/interceptable Death payload.
//! * `execute_threshold_bonus` is consulted for SPELL_CONSUME/2 (party max, per
//!   upgrade-core) and by TOXIC; other execute skills keep fixed thresholds.
//! * A flat dispatcher cannot see the original nested `PassiveResponse` chain,
//!   so "root action" triggers are guarded with `ctx.depth() == 1`, and SNARE
//!   cannot test whether the action inflicted a Mark.
//!   so "root action" triggers are guarded with `ctx.depth() == 1`.

use super::{
    BasicDamageCtx, DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent,
};
use crate::legend::battle::Job;

/// First enemy index: the three party slots come first.
const ENEMY: usize = PARTY_SIZE;

/// `.tres` `spell_1`/`spell_2` grants (the catalogue dump carries the ids but
/// `UpgradeCtx` takes `&'static str`).
const SPELL_CONSUME: &str = "SPELL_CONSUME"; // HUNGER
const SPELL_HUNT: &str = "SPELL_HUNT"; // SNIPER
const SPELL_SHADOW_WAVE: &str = "SPELL_SHADOW_WAVE"; // VOLATILE
const SPELL_TERRIFY: &str = "SPELL_TERRIFY"; // NOCTURNAL
const SPELL_TRAP: &str = "SPELL_TRAP"; // SCAVENGE

// ---------------------------------------------------------------------------
// Small board helpers (the original `units`/`map_controller` helpers)
// ---------------------------------------------------------------------------

fn living_enemies(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (ENEMY..ctx.units().len())
        .filter(|&index| ctx.unit(index).health != 0)
        .collect()
}

fn living_minions(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (ENEMY..ctx.units().len())
        .filter(|&index| ctx.unit(index).health != 0 && ctx.unit(index).job().is_minion())
        .collect()
}

fn is_enemy_astral(ctx: &UpgradeCtx<'_>, index: usize) -> bool {
    index >= ENEMY && ctx.unit(index).job().is_astral()
}

fn living_enemy_astrals(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (ENEMY..ctx.units().len())
        .filter(|&index| ctx.unit(index).health != 0 && ctx.unit(index).job().is_astral())
        .collect()
}

/// `Ability._get_highest_health_targets`: every living target tied for the
/// highest current health.
fn highest_health_astrals(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    let mut best = 0;
    let mut targets = Vec::new();
    for index in living_enemy_astrals(ctx) {
        let health = ctx.unit(index).health;
        if targets.is_empty() || health == best {
            best = health;
            targets.push(index);
        } else if health > best {
            best = health;
            targets.clear();
            targets.push(index);
        }
    }
    targets
}

fn adjacent(ctx: &UpgradeCtx<'_>, a: usize, b: usize) -> bool {
    let tile = usize::from(ctx.unit(a).tile);
    ctx.battle().board().neighbors[tile] & (1 << ctx.unit(b).tile) != 0
}

fn living_champions(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    (0..PARTY_SIZE)
        .filter(|&index| ctx.unit(index).health != 0)
        .collect()
}

/// The original `_is_champion_skill_or_scroll` for a damage event: a player
/// champion's move, an ally's summon, or any scroll.
fn player_skill_or_scroll(cause: DamageSource) -> bool {
    match cause {
        DamageSource::Basic(actor) | DamageSource::Summon(actor) => actor < PARTY_SIZE,
        DamageSource::Scroll(_) => true,
        _ => false,
    }
}

/// Damage attributed to a player champion (VAMPIRISM/BOUNTY heals or speeds the
/// acting champion). Scroll damage has no champion source in the original.
fn player_champion_source(cause: DamageSource) -> Option<usize> {
    match cause {
        DamageSource::Basic(actor) | DamageSource::Summon(actor) if actor < PARTY_SIZE => {
            Some(actor)
        }
        _ => None,
    }
}

fn modifier_value(ctx: &UpgradeCtx<'_>, slot: usize) -> i16 {
    ctx.modifier_template(slot)
        .map_or(0, |template| template.value)
}

// ---------------------------------------------------------------------------
// Stat and ability passes
// ---------------------------------------------------------------------------

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        // ChampionPassive_Abomination.gd: if unit == actor, max_health -= 2.
        "ABOMINATION" => {
            let amount = ctx.health_template(1).unwrap_or(0) as i16;
            ctx.add_max_health(ctx.owner, -amount);
        }
        // ChampionPassive_StygianShackle.gd: if unit == actor, move_range -= 1.
        "STYGIAN_SHACKLE" => ctx.add_move_range(ctx.owner, -1),
        _ => {}
    }
}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        // ABOMINATION / STYGIAN_SHACKLE both raise the Butcher's big hit:
        // `unit.skill.damage_template_2.value += damage_template_1.value`.
        "ABOMINATION" | "STYGIAN_SHACKLE" => {
            let amount = ctx.damage_template(1).unwrap_or(0);
            ctx.add_skill_damage(ctx.owner, 2, amount);
        }
        // ChampionPassive_Camouflage.gd: every Hunter move has Bulldoze.
        "CAMOUFLAGE" => ctx.set_ignore_obstacles(ctx.owner, true),
        // ChampionPassive_Gloom.gd: +1 to every player execute threshold
        // (`skills`, `passives` and, through `_alter_spell`, scrolls). The
        // framework consults the per-unit bonus for SPELL_CONSUME/2 only.
        "GLOOM" => {
            let amount = ctx.health_template(1).unwrap_or(0) as i16;
            for index in 0..PARTY_SIZE {
                ctx.add_execute_threshold(index, amount);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Event responses
// ---------------------------------------------------------------------------

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match ctx.id() {
        "ABOMINATION" | "STYGIAN_SHACKLE" | "CARRION_FEEDER" | "GLOOM" => false,
        "BAIT" => bait(ctx, event),
        "BLOODHOUND" => bloodhound(ctx, event),
        "BOUNTY" => bounty(ctx, event),
        "BRAIN_SCREWS" => brain_screws(ctx, event),
        "BREAK" => fracture(ctx, event),
        "CAMOUFLAGE" => camouflage(ctx, event),
        "CLAUSTROPHOBIA" => claustrophobia(ctx, event),
        "DISRUPTOR" => disruptor(ctx, event),
        "EXORCISE" => exorcise(ctx, event),
        "GRUDGE" => grudge(ctx, event),
        "HUNGER" => hunger(ctx, event),
        "MASK_OF_RAGE" => mask_of_rage(ctx, event),
        "NOCTURNAL" => nocturnal(ctx, event),
        "NOMAD" => nomad(ctx, event),
        // OBSIDIAN raises the overkill other upgrades see; the Death payload
        // is not mutable, so its bonus is applied by the consumers below
        // through `obsidian_bonus` (same-batch upgrades only).
        "OBSIDIAN" => false,
        "ONYX" => onyx(ctx, event),
        "PACK_TACTICS" => pack_tactics(ctx, event),
        "PUPPET" => puppet(ctx, event),
        "SCARECROW" => scarecrow(ctx, event),
        "SCAVENGE" => scavenge(ctx, event),
        "SHATTER" => shatter(ctx, event),
        "SNARE" => snare(ctx, event),
        "SNIPER" => sniper(ctx, event),
        "SUPERSTITION" => superstition(ctx, event),
        "THROWING_DAGGERS" => throwing_daggers(ctx, event),
        "TOXIC" => toxic(ctx, event),
        "UNLEASH" => unleash(ctx, event),
        "VAMPIRISM" => vampirism(ctx, event),
        "VOLATILE" => volatile(ctx, event),
        "VOLLEY" => volley(ctx, event),
        "WINDWOLF" => windwolf(ctx, event),
        _ => false,
    }
}

/// ChampionPassive_Bounty.gd: a champion kills an Astral -> that champion gains
/// Speed equal to the Mark the kill removed.
fn bounty(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Death {
        unit,
        cause,
        removed_mark,
        ..
    } = event
    else {
        return false;
    };
    if ctx.depth() != 1 || !is_enemy_astral(ctx, *unit) || *removed_mark == 0 {
        return false;
    }
    let Some(champion) = player_champion_source(*cause) else {
        return false;
    };
    if ctx.unit(champion).health == 0 {
        return false;
    }
    ctx.add_modifier(champion, Modifier::SpeedUp, *removed_mark as i16);
    true
}

/// ChampionPassive_Obsidian.gd intercepts each enemy Death and adds
/// `resource_template_1` (minion, 1) or `resource_template_2` (Astral, 3) to its
/// overkill. The framework Death payload is immutable and the total overkill
/// counter has no writer, so this batch applies the bonus where its own
/// observers consume `Death.overkill`; OBSIDIAN's own XP contribution is a
/// documented gap.
fn obsidian_bonus(ctx: &UpgradeCtx<'_>, unit: usize) -> u16 {
    let equipped = ctx
        .battle()
        .upgrade_set()
        .entries()
        .iter()
        .any(|entry| entry.id == "OBSIDIAN");
    if !equipped {
        return 0;
    }
    if ctx.unit(unit).job().is_minion() {
        1
    } else {
        3
    }
}

/// ChampionPassive_Bait.gd: a player champion gains Protect -> every adjacent
/// Astral gains `modifier_template_1` Mark per addition.
fn bait(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::ModifierChange {
        unit,
        modifier: Modifier::Protect,
        value,
        ..
    } = event
    else {
        return false;
    };
    if *value <= 0 || *unit >= PARTY_SIZE || ctx.unit(*unit).health == 0 {
        return false;
    }
    let value = modifier_value(ctx, 1);
    let tile = usize::from(ctx.unit(*unit).tile);
    let neighbors = ctx.battle().board().neighbors[tile];
    let mut targets = Vec::new();
    for index in ENEMY..ctx.units().len() {
        let target = ctx.unit(index);
        if target.health != 0 && target.job().is_astral() && neighbors & (1 << target.tile) != 0 {
            targets.push(index);
        }
    }
    if targets.is_empty() {
        return false;
    }
    for target in targets {
        ctx.add_modifier(target, Modifier::Mark, value);
    }
    true
}

/// ChampionPassive_Bloodhound.gd: an Astral takes >= damage_template_1 from any
/// source -> the Hunter may move again.
fn bloodhound(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Damage { target, amount, .. } = event else {
        return false;
    };
    if ctx.depth() != 1 || !is_enemy_astral(ctx, *target) {
        return false;
    }
    if *amount < ctx.damage_template(1).unwrap_or(0) {
        return false;
    }
    ctx.allow_move_again(ctx.owner);
    true
}

/// ChampionPassive_BrainScrews.gd: an own move that killed nobody deals
/// piercing `damage_template_1` to the Butcher, then refreshes her move.
fn brain_screws(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution {
        actor,
        deaths,
        dead_units,
        ..
    } = event
    else {
        return false;
    };
    // `_did_event_kill_anyone`: any death in the enclosing action, including
    // units already dead described by the aggregate.
    if *actor != ctx.owner || *deaths != 0 || !dead_units.is_empty() {
        return false;
    }
    let amount = ctx.damage_template(1).unwrap_or(0);
    ctx.damage_piercing(ctx.owner, amount);
    if ctx.unit(ctx.owner).health != 0 {
        ctx.allow_move_again(ctx.owner);
    }
    true
}

/// ChampionPassive_Break.gd: an Astral takes exactly `damage_template_1` from a
/// move or scroll -> `modifier_template_1` Mark.
fn fracture(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Damage {
        target,
        amount,
        cause,
        ..
    } = event
    else {
        return false;
    };
    if ctx.depth() != 1
        || !is_enemy_astral(ctx, *target)
        || ctx.unit(*target).health == 0
        || !player_skill_or_scroll(*cause)
    {
        return false;
    }
    if *amount != ctx.damage_template(1).unwrap_or(0) {
        return false;
    }
    ctx.add_modifier(*target, Modifier::Mark, modifier_value(ctx, 1));
    true
}

/// ChampionPassive_Camouflage.gd: a player move that destroyed an obstacle
/// marks the Astrals it displaced. The original multiplies by the number of
/// `ObstacleDestruction` events in the action (one per destroy call); the
/// framework exposes a tile count instead, so a single destroy event is
/// assumed.
fn camouflage(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution {
        actor,
        moved,
        destroyed_obstacles,
        ..
    } = event
    else {
        return false;
    };
    if *actor >= PARTY_SIZE || *destroyed_obstacles == 0 {
        return false;
    }
    let value = modifier_value(ctx, 1);
    let targets: Vec<usize> = moved
        .iter()
        .copied()
        .filter(|&index| {
            index >= ENEMY && ctx.unit(index).health != 0 && ctx.unit(index).job().is_astral()
        })
        .collect();
    if targets.is_empty() {
        return false;
    }
    for target in targets {
        ctx.add_modifier(target, Modifier::Mark, value);
    }
    true
}

/// ChampionPassive_Claustrophobia.gd: at turn end, break the Butcher's Protect,
/// deal piercing damage to every enemy, then gain Speed.
fn claustrophobia(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if !matches!(event, UpgradeEvent::TurnEnd) || !ctx.unit(ctx.owner).protect {
        return false;
    }
    ctx.add_modifier(ctx.owner, Modifier::Protect, -1);
    let amount = ctx.damage_template(1).unwrap_or(0);
    for target in living_enemies(ctx) {
        ctx.damage_piercing(target, amount);
    }
    // The original reads `resource_template_1` (SPEED 1), not a modifier
    // template: `command.change_modifier_event(actor, SPEED_UP, resource_1)`.
    let speed = ctx
        .resource_template(1)
        .map_or(0, |template| template.value.max(0));
    ctx.add_modifier(ctx.owner, Modifier::SpeedUp, speed);
    true
}

/// ChampionPassive_Disruptor.gd: on any scroll cast, execute a random minion.
fn disruptor(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if !matches!(event, UpgradeEvent::SpellCast { .. }) {
        return false;
    }
    let minions = living_minions(ctx);
    if minions.is_empty() {
        return false;
    }
    let choice = ctx.rng_bounded(minions.len());
    ctx.execute(minions[choice]);
    true
}

/// ChampionPassive_Exorcise.gd: damage to the Butcher from a player move or a
/// scroll channels The Soul by the damage taken. Flat dispatch delivers one
/// Damage event per hit; the sum is identical.
fn exorcise(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Damage {
        target,
        amount,
        cause,
        ..
    } = event
    else {
        return false;
    };
    if ctx.depth() != 1 || *target != ctx.owner || *amount == 0 {
        return false;
    }
    if !player_skill_or_scroll(*cause) {
        return false;
    }
    ctx.channel_soul(*amount);
    true
}

/// ChampionPassive_Grudge.gd: an adjacent Astral that damages the Hunter gains
/// `modifier_template_1` Mark. The debuff half needs a ModifierChange source.
fn grudge(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Damage {
        target,
        amount,
        source,
        ..
    } = event
    else {
        return false;
    };
    if ctx.depth() != 1 || *target != ctx.owner || *amount == 0 {
        return false;
    }
    let Some(source) = source else {
        return false;
    };
    if !is_enemy_astral(ctx, *source) || !adjacent(ctx, *source, ctx.owner) {
        return false;
    }
    ctx.add_modifier(*source, Modifier::Mark, modifier_value(ctx, 1));
    true
}

/// ChampionPassive_Hunger.gd: gain SPELL_CONSUME for each Astral the Butcher
/// kills with her own action.
fn hunger(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution {
        actor,
        astral_deaths,
        ..
    } = event
    else {
        return false;
    };
    if *actor != ctx.owner || *astral_deaths == 0 {
        return false;
    }
    let mut gained = false;
    for _ in 0..*astral_deaths {
        if !ctx.gain_scroll_if_room(SPELL_CONSUME) {
            break;
        }
        gained = true;
    }
    gained
}

/// ChampionPassive_MaskOfRage.gd: an Astral dies with at least
/// `resource_template_1` overkill -> a random level-1 scroll (resolved by the
/// camp layer). The framework's Damage payload carries the killing hit's
/// overkill; execute deaths carry none.
fn mask_of_rage(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Death { unit, overkill, .. } = event else {
        return false;
    };
    let overkill = overkill.saturating_add(obsidian_bonus(ctx, *unit));
    if ctx.depth() != 1
        || !is_enemy_astral(ctx, *unit)
        || overkill
            < ctx
                .resource_template(1)
                .map_or(0, |template| template.value.max(0) as u16)
    {
        return false;
    }
    if ctx.battle().scroll_space_available() {
        ctx.gain_random_scroll(1);
    }
    true
}

/// ChampionPassive_Nocturnal.gd: at turn start, if any champion has
/// `modifier_template_1` (Revenge 4) or more, gain SPELL_TERRIFY.
fn nocturnal(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if !matches!(event, UpgradeEvent::TurnStart) {
        return false;
    }
    let threshold = modifier_value(ctx, 1);
    if threshold <= 0 {
        return false;
    }
    let has_champion = (0..PARTY_SIZE)
        .any(|index| ctx.unit(index).health != 0 && ctx.unit(index).revenge() as i16 >= threshold);
    if !has_champion {
        return false;
    }
    ctx.gain_scroll_if_room(SPELL_TERRIFY)
}

/// ChampionPassive_Nomad.gd: after a player summon move, deal
/// `damage_template_1` to every marked Astral.
fn nomad(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution {
        actor,
        skill: SkillKind::Summon(_),
        ..
    } = event
    else {
        return false;
    };
    if *actor >= PARTY_SIZE {
        return false;
    }
    let targets: Vec<usize> = living_enemy_astrals(ctx)
        .into_iter()
        .filter(|&index| ctx.unit(index).mark() != 0)
        .collect();
    if targets.is_empty() {
        return false;
    }
    let amount = ctx.damage_template(1).unwrap_or(0);
    ctx.damage_event(
        targets.into_iter().map(|index| (index, amount)).collect(),
        false,
    );
    true
}

/// ChampionPassive_Onyx.gd: a minion the Butcher kills deals its overkill to
/// the highest-health Astrals.
fn onyx(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Death {
        unit,
        overkill,
        cause,
        ..
    } = event
    else {
        return false;
    };
    let overkill = overkill.saturating_add(obsidian_bonus(ctx, *unit));
    if ctx.depth() != 1
        || *unit < ENEMY
        || !ctx.unit(*unit).job().is_minion()
        || overkill == 0
        || player_champion_source(*cause) != Some(ctx.owner)
    {
        return false;
    }
    let targets = highest_health_astrals(ctx);
    if targets.is_empty() {
        return false;
    }
    let total = overkill;
    ctx.damage_event(
        targets.into_iter().map(|index| (index, total)).collect(),
        false,
    );
    true
}

/// ChampionPassive_PackTactics.gd: an Astral takes >= `damage_template_1`
/// damage from any source -> every champion gains `modifier_template_1` Haste.
fn pack_tactics(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Damage { target, amount, .. } = event else {
        return false;
    };
    if ctx.depth() != 1
        || !is_enemy_astral(ctx, *target)
        || *amount < ctx.damage_template(1).unwrap_or(0)
    {
        return false;
    }
    let value = modifier_value(ctx, 1);
    for champion in living_champions(ctx) {
        ctx.add_modifier(champion, Modifier::Haste, value);
    }
    true
}

/// ChampionPassive_Puppet.gd: a summon move that kills an Astral confuses the
/// Butcher; if her move was already used, refresh it.
fn puppet(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution {
        skill: SkillKind::Summon(_),
        astral_deaths,
        ..
    } = event
    else {
        return false;
    };
    if *astral_deaths == 0 {
        return false;
    }
    ctx.add_modifier(ctx.owner, Modifier::Confuse, modifier_value(ctx, 1));
    if ctx.unit(ctx.owner).used() {
        ctx.allow_move_again(ctx.owner);
    }
    true
}

/// ChampionPassive_Scarecrow.gd: BattleStart -> Butcher gains
/// `modifier_template_1` Rebirth.
fn scarecrow(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if !matches!(event, UpgradeEvent::BattleStart) {
        return false;
    }
    ctx.add_modifier(ctx.owner, Modifier::Rebirth, modifier_value(ctx, 1));
    true
}

/// ChampionPassive_Scavenge.gd: an Astral dies with at least
/// `resource_template_1` overkill -> SPELL_TRAP.
fn scavenge(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Death { unit, overkill, .. } = event else {
        return false;
    };
    let overkill = overkill.saturating_add(obsidian_bonus(ctx, *unit));
    if ctx.depth() != 1
        || !is_enemy_astral(ctx, *unit)
        || overkill
            < ctx
                .resource_template(1)
                .map_or(0, |template| template.value.max(0) as u16)
    {
        return false;
    }
    ctx.gain_scroll_if_room(SPELL_TRAP)
}

/// ChampionPassive_Shatter.gd: an Astral's overkill is dealt to the
/// highest-health Astrals.
fn shatter(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Death { unit, overkill, .. } = event else {
        return false;
    };
    let overkill = overkill.saturating_add(obsidian_bonus(ctx, *unit));
    if ctx.depth() != 1 || !is_enemy_astral(ctx, *unit) || overkill == 0 {
        return false;
    }
    let targets = highest_health_astrals(ctx);
    if targets.is_empty() {
        return false;
    }
    let total = overkill;
    ctx.damage_event(
        targets.into_iter().map(|index| (index, total)).collect(),
        false,
    );
    true
}

/// ChampionPassive_Snare.gd: a move or scroll that dealt no damage marks the
/// highest-health Astrals. The original also skips actions that inflicted Mark;
/// the flat payload has no such flag, so only damage is checked.
fn snare(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let dealt_damage = match event {
        UpgradeEvent::SkillExecution { dealt_damage, .. } => *dealt_damage,
        UpgradeEvent::SpellCast { dealt_damage, .. } => *dealt_damage,
        _ => return false,
    };
    if ctx.depth() != 1 || dealt_damage {
        return false;
    }
    let targets = highest_health_astrals(ctx);
    if targets.is_empty() {
        return false;
    }
    let value = modifier_value(ctx, 1);
    for target in targets {
        ctx.add_modifier(target, Modifier::Mark, value);
    }
    true
}

/// ChampionPassive_Sniper.gd: SPELL_HUNT at battle start and for every Astral
/// death (the spell-pool replacement itself is camp wiring).
fn sniper(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if matches!(event, UpgradeEvent::BattleStart) {
        return ctx.gain_scroll_if_room(SPELL_HUNT);
    }
    let UpgradeEvent::Death { unit, .. } = event else {
        return false;
    };
    if ctx.depth() != 1 || !is_enemy_astral(ctx, *unit) {
        return false;
    }
    ctx.gain_scroll_if_room(SPELL_HUNT)
}

/// ChampionPassive_Superstition.gd: THE_SOUL spawns -> every Astral gains
/// `modifier_template_1` Mark. `EnemySpawn` is only dispatched for newly pushed
/// units, not reused minion slots.
fn superstition(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::EnemySpawn { unit } = event else {
        return false;
    };
    if ctx.unit(*unit).job() != Job::SoulMinion {
        return false;
    }
    let targets = living_enemy_astrals(ctx);
    if targets.is_empty() {
        return false;
    }
    let value = modifier_value(ctx, 1);
    for target in targets {
        ctx.add_modifier(target, Modifier::Mark, value);
    }
    true
}

/// ChampionPassive_ThrowingDaggers.gd: an Astral takes >= `damage_template_2`
/// damage -> deal `damage_template_1` to it.
fn throwing_daggers(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Damage { target, amount, .. } = event else {
        return false;
    };
    if ctx.depth() != 1
        || !is_enemy_astral(ctx, *target)
        || ctx.unit(*target).health == 0
        || *amount < ctx.damage_template(2).unwrap_or(0)
    {
        return false;
    }
    let extra = ctx.damage_template(1).unwrap_or(0);
    ctx.damage(*target, extra);
    true
}

/// ChampionPassive_Toxic.gd: enemies displaced by the Butcher's action with at
/// most `health_template_1` health are executed.
fn toxic(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution { actor, moved, .. } = event else {
        return false;
    };
    if ctx.depth() != 1 || *actor != ctx.owner {
        return false;
    }
    let base = ctx.health_template(1).unwrap_or(0) as i32;
    let threshold = (base + i32::from(ctx.unit(*actor).execute_threshold_bonus)).max(0) as u16;
    let targets: Vec<usize> = moved
        .iter()
        .copied()
        .filter(|&index| {
            index >= ENEMY && ctx.unit(index).health != 0 && ctx.unit(index).health <= threshold
        })
        .collect();
    if targets.is_empty() {
        return false;
    }
    for target in targets {
        ctx.execute(target);
    }
    true
}

/// ChampionPassive_Unleash.gd: once per turn, when the Butcher is the last
/// champion with a move left, gain `modifier_template_1` Haste.
fn unleash(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let trigger = matches!(
        event,
        UpgradeEvent::TurnStart
            | UpgradeEvent::SkillExecution { .. }
            | UpgradeEvent::SpellCast { .. }
    );
    if !trigger || ctx.turn_flag(0) {
        return false;
    }
    if ctx.unit(ctx.owner).health == 0 || ctx.unit(ctx.owner).used() {
        return false;
    }
    let ally_can_move = (0..PARTY_SIZE)
        .any(|index| index != ctx.owner && ctx.unit(index).health != 0 && !ctx.unit(index).used());
    if ally_can_move {
        return false;
    }
    ctx.set_turn_flag(0);
    ctx.add_modifier(ctx.owner, Modifier::Haste, modifier_value(ctx, 1));
    true
}

/// ChampionPassive_Vampirism.gd: a champion kills an Astral -> heal that
/// champion by the overkill.
fn vampirism(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Death {
        unit,
        cause,
        overkill,
        ..
    } = event
    else {
        return false;
    };
    let overkill = overkill.saturating_add(obsidian_bonus(ctx, *unit));
    if ctx.depth() != 1 || !is_enemy_astral(ctx, *unit) || overkill == 0 {
        return false;
    }
    let Some(champion) = player_champion_source(*cause) else {
        return false;
    };
    ctx.heal(champion, overkill);
    true
}

/// ChampionPassive_Volatile.gd: at turn start with a Bomb alive, gain and
/// immediately cast SPELL_SHADOW_WAVE. The original gains it into an empty
/// slot and casts that instance, so the net inventory change is zero.
fn volatile(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if !matches!(event, UpgradeEvent::TurnStart) {
        return false;
    }
    if ctx.living_job(Job::BombMinion).is_none() {
        return false;
    }
    if ctx.scroll_slots_free() == 0 {
        return false;
    }
    ctx.cast_scroll_now(SPELL_SHADOW_WAVE);
    true
}

/// ChampionPassive_Volley.gd: at turn end, Astrals not adjacent to a champion
/// take `damage_template_1`; a second wave runs when only one Astral lives.
fn volley(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if !matches!(event, UpgradeEvent::TurnEnd) {
        return false;
    }
    let astrals = living_enemy_astrals(ctx);
    if astrals.is_empty() {
        return false;
    }
    let mut targets: Vec<usize> = astrals
        .iter()
        .copied()
        .filter(|&index| {
            let tile = usize::from(ctx.unit(index).tile);
            ctx.battle().board().neighbors[tile]
                & (0..PARTY_SIZE)
                    .filter(|&champion| ctx.unit(champion).health != 0)
                    .fold(0u32, |mask, champion| mask | (1 << ctx.unit(champion).tile))
                == 0
        })
        .collect();
    if targets.is_empty() {
        return false;
    }
    let waves = if astrals.len() == 1 { 2 } else { 1 };
    let amount = ctx.damage_template(1).unwrap_or(0);
    for _ in 0..waves {
        if targets.is_empty() {
            break;
        }
        for target in &targets {
            ctx.damage(*target, amount);
        }
        targets.retain(|&target| ctx.unit(target).health != 0);
    }
    true
}

/// ChampionPassive_Windwolf.gd: an Astral dies with overkill -> Hunter gains
/// that much Haste.
fn windwolf(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::Death { unit, overkill, .. } = event else {
        return false;
    };
    let overkill = overkill.saturating_add(obsidian_bonus(ctx, *unit));
    if ctx.depth() != 1 || !is_enemy_astral(ctx, *unit) || overkill == 0 {
        return false;
    }
    ctx.add_modifier(ctx.owner, Modifier::Haste, overkill as i16);
    true
}

// ---------------------------------------------------------------------------
// Interception
// ---------------------------------------------------------------------------

/// ChampionPassive_Scrimshaw.gd: Mark adds to scroll damage too. The flat
/// dispatcher has no `previous_event`, so the scroll damage cause is used; the
/// hit is not cancelled.
pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if ctx.id() != "SCRIMSHAW" {
        return false;
    }
    let UpgradeEvent::Damage {
        target,
        cause: DamageSource::Scroll(_),
        ..
    } = event
    else {
        return false;
    };
    let mark = ctx.unit(*target).mark();
    if mark == 0 {
        return false;
    }
    *amount = amount.saturating_add(mark);
    false
}

// ---------------------------------------------------------------------------
// Replacement basic skills (none in this batch)
// ---------------------------------------------------------------------------

pub(super) fn basic_tiles(
    _battle: &super::LegendBattle,
    _actor: usize,
    _upgrade: &'static str,
    tiles: u32,
) -> u32 {
    tiles
}

pub(super) fn adjust_basic_damage(_ctx: &mut BasicDamageCtx<'_>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legend::upgrades::BasicSkill;
    use crate::legend::{LegendBattle, LegendEncounter, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    const BUTCHER: [&str; 3] = ["BASTION_JOB", "ACOLYTE_JOB", "BUTCHER_JOB"];
    const HUNTER: [&str; 3] = ["BASTION_JOB", "ACOLYTE_JOB", "HUNTER_JOB"];

    fn records() -> Vec<Value> {
        include_str!("../../../tests/legend-upgrade-rogue_butcher_hunter-oracle.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn record(case: &str, variant: &str) -> Value {
        records()
            .into_iter()
            .find(|record| record["case"] == case && record["variant"] == variant)
            .unwrap_or_else(|| panic!("missing capture {case}/{variant}"))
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

    fn party_for(record: &Value) -> (LegendEncounter, LegendParty) {
        let seed = record["seed"].as_u64().unwrap();
        let leader = record["leader"].as_u64().unwrap() as usize;
        let jobs: [&'static str; 3] =
            std::array::from_fn(|i| static_job(record["roster"][i].as_str().unwrap()));
        let mut party = LegendParty::new(seed, jobs, leader, false).unwrap();
        for pair in record["equip"].as_array().unwrap() {
            party.equip_for_fixture(
                static_job(pair[0].as_str().unwrap()),
                static_upgrade(pair[1].as_str().unwrap()),
            );
        }
        let setup = LegendSetup::from_seed(seed)
            .encounter(
                record["region"].as_u64().unwrap() as usize,
                record["encounter"].as_u64().unwrap() as usize,
            )
            .unwrap();
        (setup, party)
    }

    fn battle_for(record: &Value) -> LegendBattle {
        let (setup, mut party) = party_for(record);
        let seed = record["seed"].as_u64().unwrap();
        LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party).unwrap()
    }

    fn deferred_for(record: &Value) -> (LegendBattle, LegendParty) {
        let seed = record["seed"].as_u64().unwrap();
        let (setup, mut party) = party_for(record);
        let battle = LegendBattle::from_party_deferred(
            setup,
            Pcg32::new(seed),
            Pcg32::new(seed),
            &mut party,
        )
        .unwrap();
        (battle, party)
    }

    fn simple_battle(
        seed: u64,
        roster: [&str; 3],
        upgrades: &[(&'static str, &'static str)],
    ) -> LegendBattle {
        let jobs: [&'static str; 3] = std::array::from_fn(|i| static_job(roster[i]));
        let mut party = LegendParty::new(seed, jobs, 0, false).unwrap();
        for (owner, id) in upgrades {
            party.equip_for_fixture(static_job(owner), static_upgrade(id));
        }
        let setup = LegendSetup::from_seed(seed).encounter(0, 0).unwrap();
        LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party).unwrap()
    }

    fn champion(battle: &LegendBattle, job: Job) -> usize {
        battle.units()[..PARTY_SIZE]
            .iter()
            .position(|unit| unit.job() == job)
            .unwrap_or_else(|| panic!("missing champion {}", job.id()))
    }

    fn living_astral(battle: &LegendBattle) -> usize {
        (PARTY_SIZE..battle.units().len())
            .find(|&index| {
                let unit = battle.units()[index];
                unit.health != 0 && unit.job().is_astral()
            })
            .expect("living astral")
    }

    fn living_minion(battle: &LegendBattle) -> usize {
        (PARTY_SIZE..battle.units().len())
            .find(|&index| {
                let unit = battle.units()[index];
                unit.health != 0 && unit.job().is_minion()
            })
            .expect("living minion")
    }

    fn damage_event(
        target: usize,
        amount: u16,
        overkill: u16,
        cause: DamageSource,
        source: Option<usize>,
    ) -> UpgradeEvent {
        UpgradeEvent::Damage {
            target,
            raw_amount: amount,
            amount,
            overkill,
            piercing: false,
            source,
            cause,
        }
    }

    fn death_event(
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

    fn skill_event(
        actor: usize,
        skill: SkillKind,
        moved: Vec<usize>,
        dealt_damage: bool,
        astral_deaths: u16,
        destroyed_obstacles: u32,
    ) -> UpgradeEvent {
        UpgradeEvent::SkillExecution {
            actor,
            skill,
            from_tile: 0,
            destination: 0,
            path_len: 0,
            dealt_damage,
            deaths: astral_deaths,
            dead_units: Vec::new(),
            moved,
            damaged: Vec::new(),
            astral_deaths,
            minion_deaths: 0,
            friendly_fire: Vec::new(),
            destroyed_obstacles,
        }
    }

    fn butcher_skill() -> SkillKind {
        SkillKind::Basic(BasicSkill::base(Job::Butcher))
    }

    fn hunter_skill() -> SkillKind {
        SkillKind::Basic(BasicSkill::base(Job::Hunter))
    }

    fn move_adjacent(battle: &mut LegendBattle, unit: usize, anchor: usize) {
        let anchor_tile = usize::from(battle.units()[anchor].tile);
        let board = battle.board();
        let occupied = battle
            .units()
            .iter()
            .filter(|unit| unit.health != 0)
            .fold(0u32, |mask, unit| mask | (1 << unit.tile));
        let free = board.neighbors[anchor_tile] & !occupied & !battle.blocked_tiles();
        let tile = crate::BitIndexes(free).next().expect("free neighbour");
        battle.units_mut()[unit].tile = tile as u8;
    }

    #[test]
    fn butcher_stat_and_ability_upgrades_match_the_original_capture() {
        let equipped_record = record("butcher_stat_ability", "equipped");
        let control_record = record("butcher_stat_ability", "control");
        let equipped = battle_for(&equipped_record);
        let control = battle_for(&control_record);
        let (eb, cb) = (
            champion(&equipped, Job::Butcher),
            champion(&control, Job::Butcher),
        );
        let eq = &equipped_record["butcher"];
        let ct = &control_record["butcher"];
        assert_eq!(
            json!(equipped.units()[eb].max_health()),
            eq["max_health"],
            "ABOMINATION removes 2 max health"
        );
        assert_eq!(json!(control.units()[cb].max_health()), ct["max_health"]);
        assert_eq!(
            equipped.units()[eb].health(),
            equipped.units()[eb].max_health()
        );
        // STYGIAN_SHACKLE: move_range -= 1, captured as the clamped move range.
        let move_delta = eq["move_range"].as_i64().unwrap() - ct["move_range"].as_i64().unwrap();
        assert_eq!(
            i64::from(equipped.units()[eb].move_range_bonus()),
            move_delta,
            "move range delta from the capture"
        );
        assert_eq!(control.units()[cb].move_range_bonus(), 0);
        // ABOMINATION + STYGIAN_SHACKLE raise the big hit (base 5 in the capture).
        let base_big_hit = ct["damage_2"].as_u64().unwrap() as u16;
        let big_hit = eq["damage_2"].as_u64().unwrap() as u16;
        assert_eq!(
            equipped.units()[eb].skill_damage_bonus(2),
            big_hit - base_big_hit
        );
        assert_eq!(equipped.units()[eb].skill_damage_bonus(1), 0);
        assert_eq!(control.units()[cb].skill_damage_bonus(2), 0);
    }

    #[test]
    fn camouflage_expands_the_legal_mask_like_the_original() {
        for variant in ["equipped", "control"] {
            let captured = record("hunter_camouflage_mask", variant);
            let battle = battle_for(&captured);
            let hunter = champion(&battle, Job::Hunter);
            assert_eq!(
                json!(battle.legal_actions().iter().collect::<Vec<_>>()),
                captured["legal"],
                "{variant} legal mask"
            );
            assert!(
                battle
                    .legal_actions()
                    .iter()
                    .collect::<Vec<_>>()
                    .contains(&(captured["action"].as_u64().unwrap() as u16)),
                "{variant} captured action is legal"
            );
            assert_eq!(
                battle.units()[hunter].ignores_obstacles(),
                captured["ignores_obstacles"].as_bool().unwrap()
            );
        }
    }

    fn replay_turn_boundary(captured: &Value) -> LegendBattle {
        let (mut battle, _party) = deferred_for(captured);
        for preset in captured["presets"].as_array().unwrap() {
            let index = champion(
                &battle,
                Job::champion_for_id(preset["target"].as_str().unwrap()).unwrap(),
            );
            if let Some(hp) = preset["hp"].as_u64() {
                battle.units_mut()[index].health = hp as u16;
            }
            for (modifier, value) in preset["modifiers"].as_object().unwrap() {
                match modifier.as_str() {
                    "PROTECT" => battle.units_mut()[index].protect = value.as_u64().unwrap() > 0,
                    "REVENGE" => battle.units_mut()[index].revenge = value.as_u64().unwrap() as u16,
                    other => panic!("unsupported preset modifier {other}"),
                }
            }
        }
        battle.start_turn_for_fixture();
        battle
    }

    #[test]
    fn scarecrow_grants_rebirth_at_battle_start() {
        let captured = record("butcher_battle_start", "equipped");
        let battle = battle_for(&captured);
        let butcher = champion(&battle, Job::Butcher);
        assert_eq!(
            json!([["REBIRTH", 1]]),
            captured["butcher_modifiers"],
            "capture"
        );
        assert!(battle.units()[butcher].has_rebirth());
        for index in 0..PARTY_SIZE {
            if index != butcher {
                assert!(!battle.units()[index].has_rebirth());
            }
        }
    }

    #[test]
    fn sniper_grants_hunt_at_battle_start_and_on_astral_death() {
        let captured = record("hunter_sniper_battle_start", "equipped");
        let mut battle = battle_for(&captured);
        assert_eq!(
            json!(battle.take_upgrade_scrolls()),
            json!(["SPELL_HUNT"]),
            "BattleStart grant"
        );
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(0), 0, 0));
        assert_eq!(json!(battle.take_upgrade_scrolls()), json!(["SPELL_HUNT"]));
    }

    #[test]
    fn nocturnal_and_claustrophobia_match_the_turn_boundary_capture() {
        let equipped_record = record("butcher_turn_boundaries", "equipped");
        let control_record = record("butcher_turn_boundaries", "control");
        let mut equipped = replay_turn_boundary(&equipped_record);
        let mut control = replay_turn_boundary(&control_record);
        let (eb, cb) = (
            champion(&equipped, Job::Butcher),
            champion(&control, Job::Butcher),
        );

        // SCARECROW fires at BattleStart (before TurnStart in start_turn).
        assert!(equipped.units()[eb].has_rebirth());
        // NOCTURNAL gains SPELL_TERRIFY because the preset Acolyte has Revenge 4.
        let queued = equipped.take_upgrade_scrolls();
        assert_eq!(json!(queued), json!(["SPELL_TERRIFY"]));
        assert!(control.take_upgrade_scrolls().is_empty());

        let before: Vec<u16> = equipped.units().iter().map(|unit| unit.health).collect();
        equipped.step(0).unwrap();
        control.step(0).unwrap();

        // CLAUSTROPHOBIA: Protect removed, every enemy hit for 1 piercing,
        // then SPEED_UP +1 (captured event order: -PROTECT, 5x Damage, +SPEED_UP).
        assert!(!equipped.units()[eb].protect);
        assert_eq!(equipped.units()[eb].speed_up(), 1);
        // Both runs lose Protect to an enemy hit during the astral phase; the
        // control simply has no SpeedUp and keeps 3 more health.
        assert!(!control.units()[cb].protect);
        assert_eq!(control.units()[cb].speed_up(), 0);
        assert_eq!(
            control.units()[cb].health,
            equipped.units()[eb].health + 3,
            "captured control 6 vs equipped 3"
        );
        let expected = equipped_record["state"].as_array().unwrap();
        for (index, row) in expected.iter().enumerate() {
            let unit = equipped.units()[index];
            let [x, y] = equipped.board().coords[usize::from(unit.tile)];
            assert_eq!(
                json!([x, y, unit.health, u8::from(unit.used())]),
                *row,
                "equipped frame state unit {index}"
            );
        }
        let expected = control_record["state"].as_array().unwrap();
        for (index, row) in expected.iter().enumerate() {
            let unit = control.units()[index];
            let [x, y] = control.board().coords[usize::from(unit.tile)];
            assert_eq!(
                json!([x, y, unit.health, u8::from(unit.used())]),
                *row,
                "control frame state unit {index}"
            );
        }
        let captured_minions = equipped_record["minions"].as_array().unwrap();
        let mut minions: Vec<Value> = equipped.units()[6..]
            .iter()
            .filter(|unit| unit.health != 0 && unit.job().is_minion())
            .map(|unit| json!([unit.tile, unit.health]))
            .collect();
        minions.sort_by_key(|row| row[0].as_u64().unwrap());
        assert_eq!(json!(minions), json!(captured_minions));
        // Every TurnEnd capture damage row is exactly 1 (piercing) on each
        // enemy that was alive when the event fired.
        let events = equipped_record["turn_end_events"].as_array().unwrap();
        assert_eq!(events.len(), 7);
        for event in &events[1..6] {
            assert_eq!(event[2], json!(1));
        }
        let _ = before;
    }

    #[test]
    fn obsidian_raises_the_overkill_windwolf_observes_end_to_end() {
        // Paired original captures (hunter-obsidian-{obsidian,control}): the
        // same seed/actions/preset kill Ooze and Troll with base overkill 3 in
        // the control and 6 with OBSIDIAN; WINDWOLF therefore grants HASTE 6 vs
        // 12 after the Bastion action, and 9 vs 18 after the Hunter action.
        for variant in ["obsidian", "control"] {
            let captured = record("hunter_obsidian_overkill", variant);
            let (mut battle, _party) = deferred_for(&captured);
            for index in 3..battle.units().len() {
                let unit = &mut battle.units_mut()[index];
                if unit.job().is_astral() {
                    unit.health = captured["preset_astral_hp"].as_u64().unwrap() as u16;
                }
            }
            battle.start_turn_for_fixture();
            let hunter = champion(&battle, Job::Hunter);
            for (step, action) in captured["actions"].as_array().unwrap().iter().enumerate() {
                battle.step(action.as_u64().unwrap() as u16).unwrap();
                let expected = if step == 0 {
                    captured["haste_after_first_action"].clone()
                } else {
                    captured["haste_after_second_action"].clone()
                };
                assert_eq!(
                    json!(battle.units()[hunter].haste()),
                    expected,
                    "{variant} HASTE after action {step}"
                );
            }
        }
        // The captured overkill pair itself (3 base vs 6 with OBSIDIAN) is what
        // the observer reads; a synthetic Death exercises the mechanism without
        // relying on the battle RNG.
        for (equipped, expected) in [(true, 6u16), (false, 3u16)] {
            let upgrades: &[(&'static str, &'static str)] = if equipped {
                &[("HUNTER_JOB", "OBSIDIAN"), ("HUNTER_JOB", "WINDWOLF")]
            } else {
                &[("HUNTER_JOB", "WINDWOLF")]
            };
            let mut battle = simple_battle(11, HUNTER, upgrades);
            let hunter = champion(&battle, Job::Hunter);
            let astral = living_astral(&battle);
            battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(hunter), 3, 0));
            let base = record("hunter_obsidian_overkill", "control")["death_overkill"]
                .as_u64()
                .unwrap() as u16;
            assert_eq!(
                battle.units()[hunter].haste(),
                expected,
                "WINDWOLF sees {base} + OBSIDIAN bonus"
            );
        }
    }

    #[test]
    fn hunter_damage_threshold_upgrades_use_the_original_amounts() {
        let captured = record("hunter_damage_mix", "equipped");

        // BREAK: exactly 1 damage from a move or scroll -> MARK 2.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "BREAK")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        let mark = battle.units()[astral].mark();
        battle.dispatch_upgrade_event(damage_event(
            astral,
            1,
            0,
            DamageSource::Basic(hunter),
            Some(hunter),
        ));
        assert_eq!(
            battle.units()[astral].mark(),
            mark + captured["break_marks"][0][1].as_u64().unwrap() as u16
        );
        battle.dispatch_upgrade_event(damage_event(
            astral,
            1,
            0,
            DamageSource::Scroll("SPELL_TRAP"),
            None,
        ));
        assert_eq!(battle.units()[astral].mark(), mark + 4);
        battle.dispatch_upgrade_event(damage_event(
            astral,
            2,
            0,
            DamageSource::Basic(hunter),
            Some(hunter),
        ));
        assert_eq!(
            battle.units()[astral].mark(),
            mark + 4,
            "2 damage is not Break"
        );

        // PACK_TACTICS: a 5+ hit grants HASTE 1 to every champion.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "PACK_TACTICS")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(damage_event(
            astral,
            captured["big_hit"].as_u64().unwrap() as u16,
            0,
            DamageSource::Basic(hunter),
            Some(hunter),
        ));
        for index in 0..PARTY_SIZE {
            assert_eq!(
                json!(battle.units()[index].haste()),
                captured["pack_haste"][index][1],
                "PACK_TACTICS haste on champion {index}"
            );
        }

        // THROWING_DAGGERS: a 5+ hit deals 1 extra damage to that Astral.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "THROWING_DAGGERS")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.units_mut()[astral].health = 10;
        battle.dispatch_upgrade_event(damage_event(
            astral,
            captured["big_hit"].as_u64().unwrap() as u16,
            0,
            DamageSource::Basic(hunter),
            Some(hunter),
        ));
        assert_eq!(
            battle.units()[astral].health,
            10 - captured["dagger"][0][1].as_u64().unwrap() as u16
        );

        // BLOODHOUND: an 8+ hit on an Astral refreshes the Hunter's move.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "BLOODHOUND")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.units_mut()[hunter].used = true;
        battle.dispatch_upgrade_event(damage_event(astral, 8, 0, DamageSource::Basic(0), Some(0)));
        assert!(!battle.units()[hunter].used());
    }

    #[test]
    fn butcher_kill_and_overkill_upgrades_use_the_original_amounts() {
        // HUNGER: an Astral killed by the Butcher's action grants SPELL_CONSUME.
        let mut battle = simple_battle(11, BUTCHER, &[("BUTCHER_JOB", "HUNGER")]);
        let butcher = champion(&battle, Job::Butcher);
        battle.dispatch_upgrade_event(skill_event(
            butcher,
            butcher_skill(),
            Vec::new(),
            false,
            1,
            0,
        ));
        assert_eq!(
            json!(battle.take_upgrade_scrolls()),
            json!(["SPELL_CONSUME"])
        );

        // VAMPIRISM: the killing champion heals by the overkill amount.
        let mut battle = simple_battle(11, BUTCHER, &[("BUTCHER_JOB", "VAMPIRISM")]);
        let astral = living_astral(&battle);
        battle.units_mut()[0].health = 3;
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(0), 2, 0));
        assert_eq!(battle.units()[0].health, 5);

        // MASK_OF_RAGE: an Astral death with 3+ overkill requests a level-1 scroll.
        let mut battle = simple_battle(11, BUTCHER, &[("BUTCHER_JOB", "MASK_OF_RAGE")]);
        let butcher = champion(&battle, Job::Butcher);
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(butcher), 3, 0));
        assert_eq!(json!(battle.take_random_scroll_requests()), json!([1]));

        // ONYX: a minion the Butcher kills deals its overkill to the highest-health Astrals.
        let mut battle = simple_battle(11, BUTCHER, &[("BUTCHER_JOB", "ONYX")]);
        let butcher = champion(&battle, Job::Butcher);
        let minion = living_minion(&battle);
        let highest = highest_health_astrals(battle.units());
        for index in &highest {
            battle.units_mut()[*index].health = 20;
        }
        battle.dispatch_upgrade_event(death_event(minion, DamageSource::Basic(butcher), 2, 0));
        for index in highest_health_astrals(battle.units()) {
            assert_eq!(battle.units()[index].health, 18, "ONYX overkill damage");
        }

        // SCAVENGE / SHATTER / WINDWOLF on Hunter.
        let mut battle = simple_battle(11, HUNTER, &[("HUNTER_JOB", "SCAVENGE")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(hunter), 3, 0));
        assert_eq!(json!(battle.take_upgrade_scrolls()), json!(["SPELL_TRAP"]));

        let mut battle = simple_battle(11, HUNTER, &[("HUNTER_JOB", "SHATTER")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        for index in 3..battle.units().len() {
            if battle.units()[index].job().is_astral() {
                battle.units_mut()[index].health = 20;
            }
        }
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(hunter), 2, 0));
        for index in 3..battle.units().len() {
            let unit = battle.units()[index];
            if unit.job().is_astral() && unit.health != 0 {
                assert_eq!(unit.health, 18, "SHATTER overkill damage");
            }
        }

        let mut battle = simple_battle(11, HUNTER, &[("HUNTER_JOB", "WINDWOLF")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(hunter), 3, 0));
        assert_eq!(battle.units()[hunter].haste(), 3);

        // OBSIDIAN raises the overkill the Hunter's own observers see (+3 astral).
        let mut battle = simple_battle(
            11,
            HUNTER,
            &[("HUNTER_JOB", "OBSIDIAN"), ("HUNTER_JOB", "WINDWOLF")],
        );
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(hunter), 0, 0));
        assert_eq!(battle.units()[hunter].haste(), 3);

        // BOUNTY: the killer gains Speed equal to the Mark removed.
        let mut battle = simple_battle(11, HUNTER, &[("HUNTER_JOB", "BOUNTY")]);
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(death_event(astral, DamageSource::Basic(0), 0, 2));
        assert_eq!(battle.units()[0].speed_up(), 2);
    }

    #[test]
    fn skill_execution_upgrades_match_the_original_amounts() {
        // BRAIN_SCREWS: an own action that killed nobody deals 3 piercing to the
        // Butcher (capture: "Damage BUTCHER 3 source BUTCHER") and refreshes her.
        let mut battle = simple_battle(7, BUTCHER, &[("BUTCHER_JOB", "BRAIN_SCREWS")]);
        let butcher = champion(&battle, Job::Butcher);
        battle.units_mut()[butcher].health = 8;
        battle.dispatch_upgrade_event(skill_event(
            butcher,
            butcher_skill(),
            Vec::new(),
            false,
            0,
            0,
        ));
        assert_eq!(battle.units()[butcher].health, 8 - 3);
        assert!(!battle.units()[butcher].used());
        let mut battle = simple_battle(7, BUTCHER, &[("BUTCHER_JOB", "BRAIN_SCREWS")]);
        let butcher = champion(&battle, Job::Butcher);
        battle.units_mut()[butcher].health = 8;
        battle.dispatch_upgrade_event(skill_event(
            butcher,
            butcher_skill(),
            Vec::new(),
            false,
            1,
            0,
        ));
        assert_eq!(
            battle.units()[butcher].health,
            8,
            "a kill suppresses the self damage"
        );

        // TOXIC (+GLOOM): displaced enemies at or below 2 (+1) health are executed.
        let mut battle = simple_battle(7, BUTCHER, &[("BUTCHER_JOB", "TOXIC")]);
        let butcher = champion(&battle, Job::Butcher);
        let astral = living_astral(&battle);
        battle.units_mut()[astral].health = 3;
        battle.dispatch_upgrade_event(skill_event(
            butcher,
            butcher_skill(),
            vec![astral],
            false,
            0,
            0,
        ));
        assert_eq!(battle.units()[astral].health, 3, "TOXIC alone caps at 2");
        let mut battle = simple_battle(
            7,
            BUTCHER,
            &[("BUTCHER_JOB", "TOXIC"), ("BUTCHER_JOB", "GLOOM")],
        );
        let butcher = champion(&battle, Job::Butcher);
        let astral = living_astral(&battle);
        battle.units_mut()[astral].health = 3;
        battle.dispatch_upgrade_event(skill_event(
            butcher,
            butcher_skill(),
            vec![astral],
            false,
            0,
            0,
        ));
        assert_eq!(
            battle.units()[astral].health,
            0,
            "GLOOM raises the threshold to 3"
        );

        // NOMAD: a player summon damages every marked Astral for 2.
        let mut battle = simple_battle(7, HUNTER, &[("HUNTER_JOB", "NOMAD")]);
        let hunter = champion(&battle, Job::Hunter);
        // Skip Gargoyle/Lich: their passive halves non-piercing damage.
        let marked: Vec<usize> = (3..battle.units().len())
            .filter(|&index| {
                let unit = battle.units()[index];
                unit.health != 0
                    && unit.job().is_astral()
                    && !matches!(unit.job(), Job::Gargoyle | Job::Lich)
            })
            .collect();
        assert!(!marked.is_empty());
        for &index in &marked {
            battle.units_mut()[index].mark = 1;
            battle.units_mut()[index].health = 10;
        }
        battle.dispatch_upgrade_event(skill_event(
            hunter,
            SkillKind::Summon("SKILL_HUNTER_SUMMON"),
            Vec::new(),
            false,
            0,
            0,
        ));
        for index in &marked {
            assert_eq!(battle.units()[*index].health, 8, "NOMAD damage");
        }

        // PUPPET: a summon kill confuses the Butcher and refreshes a spent move.
        let mut battle = simple_battle(7, BUTCHER, &[("BUTCHER_JOB", "PUPPET")]);
        let butcher = champion(&battle, Job::Butcher);
        battle.units_mut()[butcher].used = true;
        battle.dispatch_upgrade_event(skill_event(
            butcher,
            SkillKind::Summon("SKILL_BUTCHER_SUMMON"),
            Vec::new(),
            false,
            1,
            0,
        ));
        assert!(battle.units()[butcher].confuse());
        assert!(!battle.units()[butcher].used());

        // CAMOUFLAGE: a player move that destroys an obstacle marks the Astrals
        // it displaced.
        let mut battle = simple_battle(7, HUNTER, &[("HUNTER_JOB", "CAMOUFLAGE")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.dispatch_upgrade_event(skill_event(
            hunter,
            hunter_skill(),
            vec![astral],
            false,
            0,
            1,
        ));
        assert_eq!(battle.units()[astral].mark(), 1);

        // SNARE: a move that dealt no damage marks the highest-health Astrals.
        let mut battle = simple_battle(7, HUNTER, &[("HUNTER_JOB", "SNARE")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        battle.units_mut()[astral].health = 40;
        let before = battle.units()[astral].mark();
        battle.dispatch_upgrade_event(skill_event(hunter, hunter_skill(), Vec::new(), false, 0, 0));
        assert_eq!(battle.units()[astral].mark(), before + 2);

        // UNLEASH: once per turn, the last champion to move gains HASTE 2.
        let mut battle = simple_battle(7, BUTCHER, &[("BUTCHER_JOB", "UNLEASH")]);
        let butcher = champion(&battle, Job::Butcher);
        battle.units_mut()[0].used = true;
        battle.units_mut()[1].used = true;
        battle.dispatch_upgrade_event(skill_event(0, butcher_skill(), Vec::new(), false, 0, 0));
        assert_eq!(battle.units()[butcher].haste(), 2);
        battle.dispatch_upgrade_event(skill_event(0, butcher_skill(), Vec::new(), false, 0, 0));
        assert_eq!(battle.units()[butcher].haste(), 2, "once per turn");
    }

    #[test]
    fn spell_board_and_attack_protect_upgrades_match_the_original() {
        // DISRUPTOR: a scroll cast executes one random minion.
        let mut battle = simple_battle(42, BUTCHER, &[("BUTCHER_JOB", "DISRUPTOR")]);
        let minions: Vec<usize> = (3..battle.units().len())
            .filter(|&index| {
                battle.units()[index].health != 0 && battle.units()[index].job().is_minion()
            })
            .collect();
        assert!(!minions.is_empty());
        let living_before = minions
            .iter()
            .filter(|&&index| battle.units()[index].health != 0)
            .count();
        battle.dispatch_upgrade_event(UpgradeEvent::SpellCast {
            spell: "SPELL_GUARD",
            power: 1,
            dealt_damage: false,
            deaths: 0,
            damaged: Vec::new(),
            astral_hits: 0,
            empty_scroll_slot: true,
        });
        let living_after = minions
            .iter()
            .filter(|&&index| battle.units()[index].health != 0)
            .count();
        assert_eq!(living_after + 1, living_before);

        // EXORCISE: damage from a player move channels The Soul by that amount.
        let mut battle = simple_battle(42, BUTCHER, &[("BUTCHER_JOB", "EXORCISE")]);
        let butcher = champion(&battle, Job::Butcher);
        battle.dispatch_upgrade_event(damage_event(butcher, 3, 0, DamageSource::Basic(0), None));
        let soul = battle
            .units()
            .iter()
            .find(|unit| unit.job() == Job::SoulMinion && unit.health != 0)
            .expect("channeled soul");
        assert_eq!(soul.max_health(), 3);

        // BAIT: a champion Protect gain marks adjacent Astrals.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "BAIT")]);
        let astral = living_astral(&battle);
        move_adjacent(&mut battle, astral, 0);
        battle.dispatch_upgrade_event(UpgradeEvent::ModifierChange {
            unit: 0,
            modifier: Modifier::Protect,
            value: 1,
            source: None,
        });
        assert_eq!(battle.units()[astral].mark(), 1);

        // GRUDGE: an adjacent Astral that damages the Hunter is marked.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "GRUDGE")]);
        let hunter = champion(&battle, Job::Hunter);
        let astral = living_astral(&battle);
        move_adjacent(&mut battle, astral, hunter);
        battle.dispatch_upgrade_event(damage_event(
            hunter,
            1,
            0,
            DamageSource::Astral(astral),
            Some(astral),
        ));
        assert_eq!(battle.units()[astral].mark(), 1);

        // SUPERSTITION: THE_SOUL spawning marks every Astral.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "SUPERSTITION")]);
        let soul = living_minion(&battle);
        battle.units_mut()[soul].job = Job::SoulMinion;
        battle.dispatch_upgrade_event(UpgradeEvent::EnemySpawn { unit: soul });
        for index in 3..battle.units().len() {
            let unit = battle.units()[index];
            if unit.health != 0 && unit.job().is_astral() {
                assert_eq!(unit.mark(), 1, "SUPERSTITION mark on {index}");
            }
        }

        // VOLLEY: at turn end, Astrals away from champions take 2 damage.
        let mut battle = simple_battle(42, HUNTER, &[("HUNTER_JOB", "VOLLEY")]);
        let mut expected = Vec::new();
        for index in 3..battle.units().len() {
            let unit = battle.units()[index];
            if unit.health != 0 && unit.job().is_astral() {
                let tile = usize::from(unit.tile);
                let adjacent = (0..PARTY_SIZE).any(|champion| {
                    battle.units()[champion].health != 0
                        && battle.board().neighbors[tile] & (1 << battle.units()[champion].tile)
                            != 0
                });
                expected.push((index, adjacent));
            }
        }
        let before: Vec<u16> = battle.units().iter().map(|unit| unit.health).collect();
        battle.dispatch_upgrade_event(UpgradeEvent::TurnEnd);
        for (index, adjacent) in expected {
            let lost = before[index] - battle.units()[index].health;
            assert_eq!(lost, if adjacent { 0 } else { 2 }, "VOLLEY on {index}");
        }

        // SCRIMSHAW: Mark adds to scroll damage. Play the same scroll with and
        // without the upgrade; the only difference is +3 per hit.
        let damage = |upgrades: &[(&'static str, &'static str)]| {
            let mut battle = simple_battle(42, HUNTER, upgrades);
            for index in 3..battle.units().len() {
                let unit = &mut battle.units_mut()[index];
                if unit.health != 0 && unit.job().is_astral() {
                    unit.health = 40;
                    unit.mark = 3;
                }
            }
            let before: u16 = battle.units()[3..].iter().map(|unit| unit.health).sum();
            battle.cast_scroll("SPELL_CHILL");
            let after: u16 = battle.units()[3..].iter().map(|unit| unit.health).sum();
            before - after
        };
        assert_eq!(damage(&[("HUNTER_JOB", "SCRIMSHAW")]), 5);
        assert_eq!(damage(&[]), 2);

        // VOLATILE: with a Bomb alive at turn start, SPELL_SHADOW_WAVE is cast
        // immediately (1 damage to every enemy minion).
        let mut party = LegendParty::new(11, BUTCHER.map(static_job), 0, false).unwrap();
        party.equip_for_fixture("BUTCHER_JOB", "VOLATILE");
        let setup = LegendSetup::from_seed(11).encounter(0, 0).unwrap();
        let mut battle =
            LegendBattle::from_party_deferred(setup, Pcg32::new(11), Pcg32::new(11), &mut party)
                .unwrap();
        battle.upgrade_spawn(Job::BombMinion, 0, 2);
        battle.start_turn_for_fixture();
        assert!(battle.turn() == 1);
        let minion_healths: Vec<u16> = battle
            .units()
            .iter()
            .filter(|unit| unit.health != 0 && unit.job().is_minion())
            .map(|unit| unit.health)
            .collect();
        assert!(
            minion_healths.iter().all(|&health| health <= 1),
            "SHADOW_WAVE hit the wave: {minion_healths:?}"
        );
    }

    /// Mirrors `Ability._get_highest_health_targets` over the live roster for
    /// tests that need to know the ONYX/SHATTER targets.
    fn highest_health_astrals(units: &[crate::legend::LegendUnit]) -> Vec<usize> {
        let mut best = 0;
        let mut targets = Vec::new();
        for (index, unit) in units.iter().enumerate() {
            if index < PARTY_SIZE || unit.health == 0 || !unit.job().is_astral() {
                continue;
            }
            if targets.is_empty() || unit.health == best {
                best = unit.health;
                targets.push(index);
            } else if unit.health > best {
                best = unit.health;
                targets.clear();
                targets.push(index);
            }
        }
        targets
    }
}
