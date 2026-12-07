//! Camp upgrades owned by ACOLYTE_JOB + DRUID_JOB (36 ids).
//!
//! Sources (`.local/recovered/`):
//!
//! * `content/champions/acolyte/upgrades/<dir>/ChampionPassive_*.gd`
//! * `content/champions/druid/upgrades/<dir>/ChampionPassive_*.gd`
//! * `content/champions/acolyte/upgrades/speaker_of_the_flame/Skill_AcolyteSpeakerOfTheFlame.gd`
//! * `content/champions/druid/upgrades/pollination/Skill_Druid_Pollination.gd`
//! * helper semantics: `src/unit/UnitPassive.gd`, `src/unit/ChampionPassive.gd`
//!
//! Template values come from `data/legend-upgrade-catalog-dump.json` through
//! [`UpgradeCtx`]; only values that live in a replacement skill's own `.tres`
//! are hardcoded, with a comment.
//!
//! Owned ids:
//! ```text
//!     "ASH_KEY", "BLACK_ROSE", "BUTTERFLY_WING", "CANONIZE", "CHANT", "CONGREGATION",
//!     "CORNUCOPIA", "CORTEGE", "DEMAGOGUE", "DRYAD", "FASTING", "FERTILIZER",
//!     "GREEN_THUMB", "IMMOLATE", "LAST_RITES", "MAUSOLEUM_TORCH", "NATURES_REBUKE", "NECRONOMICON",
//!     "OATHBOUND", "OFFERING", "PATHOS", "PEST_CONTROL", "POLLINATION", "PORCUPINE_QUILL",
//!     "PYROKINESIS", "RABBIT_FOOT", "REFORESTATION", "ROOT_OF_THE_FIRST", "SERVITUDE", "SILVER_TONGUE",
//!     "SPARROW_SONG", "SPEAKER_OF_THE_FLAME", "SPRING_FORTH", "TOAD_SKIN", "VIPER_BITE", "WITHER",
//! ```
//!
//! `PATHOS` and `LAST_RITES` are implemented in `battle/passives.rs`;
//! `SPEAKER_OF_THE_FLAME` is implemented in `p0.rs`. This file never
//! re-implements them, but the coverage fragment still lists them.

use super::{BasicDamageCtx, Modifier, PARTY_SIZE, UpgradeCtx, UpgradeEvent};
use crate::legend::battle::Job;

// ---------------------------------------------------------------------------
// Stat layer (`_alter_unit_stats` at battle build)
// ---------------------------------------------------------------------------

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        // ChampionPassive_RabbitFoot.gd: `unit.move_range += 1` for the Druid.
        "RABBIT_FOOT" => {
            let amount = ctx.resource_template(1).map_or(1, |t| t.value);
            ctx.add_move_range(ctx.owner, amount.max(0));
        }
        // ChampionPassive_Dryad.gd: `unit.move_range -= 1` for the Druid.
        "DRYAD" => {
            let amount = ctx.resource_template(1).map_or(1, |t| t.value);
            ctx.add_move_range(ctx.owner, -amount.max(0));
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Ability layer (`_alter_abilities`, after every stat pass)
// ---------------------------------------------------------------------------

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        // ChampionPassive_Dryad.gd: `skill.damage_template_1.value += 2`.
        "DRYAD" => {
            let amount = ctx.damage_template(1).unwrap_or(2);
            ctx.add_skill_damage(ctx.owner, 1, amount);
        }
        // ChampionPassive_Reforestation.gd: every skill of the Druid gets
        // `can_path_through_obstacles = true` (the basic move is the engine's
        // `ignore_obstacles`; summons keep their own pathing rules).
        "REFORESTATION" => ctx.set_ignore_obstacles(ctx.owner, true),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Event responses
// ---------------------------------------------------------------------------

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id(), event) {
        // Root events start a fresh response batch; the original only inspects
        // the children of one skill/scroll event.
        (_, UpgradeEvent::BattleStart | UpgradeEvent::TurnStart | UpgradeEvent::TurnEnd) => {
            on_root_event(ctx, event)
        }
        // ChampionPassive_Pyrokinesis.gd: every BOMB spawn gets REBIRTH.
        ("PYROKINESIS", UpgradeEvent::EnemySpawn { unit }) => {
            if ctx.depth() != 1 || ctx.unit(*unit).job() != Job::BombMinion {
                return false;
            }
            let value = ctx
                .modifier_template(1)
                .map_or(1, |template| template.value);
            ctx.add_modifier(*unit, Modifier::Rebirth, value);
            true
        }
        // ChampionPassive_Oathbound.gd: channel THE_SOUL when it spawns.
        ("OATHBOUND", UpgradeEvent::EnemySpawn { unit }) => {
            if ctx.depth() != 1 || ctx.unit(*unit).job() != Job::SoulMinion {
                return false;
            }
            let amount = ctx.health_template(1).unwrap_or(2);
            ctx.channel_soul(amount);
            true
        }
        // ChampionPassive_Fertilizer.gd: an Astral dies adjacent to the Druid or
        // to a surviving Astral -> gain SPELL_REGENERATE.
        ("FERTILIZER", UpgradeEvent::Death { unit, .. }) => fertilizer(ctx, *unit),
        // ChampionPassive_Cornucopia.gd: the Druid gains a buff -> copy it to a
        // random other champion.
        (
            "CORNUCOPIA",
            UpgradeEvent::ModifierChange {
                unit,
                modifier,
                value,
                ..
            },
        ) => cornucopia(ctx, *unit, *modifier, *value),
        // ChampionPassive_Reforestation.gd counts the ObstacleDestruction
        // children of one action and answers at its end.
        ("REFORESTATION", UpgradeEvent::ObstacleDestruction { tiles }) => {
            if ctx.depth() == 1 && *tiles != 0 {
                ctx.add_scratch(1);
            }
            false
        }
        // ChampionPassive_Cortege.gd records the soul's overkill and answers at
        // the end of the enclosing action.
        ("CORTEGE", UpgradeEvent::Death { unit, overkill, .. }) => {
            if ctx.unit(*unit).job() == Job::SoulMinion {
                ctx.set_scratch(i32::from(*overkill));
            }
            false
        }
        // The heal batch: the original counts the Heal children of one skill or
        // scroll and answers once, so the per-heal Heal event only records.
        (
            "VIPER_BITE" | "PORCUPINE_QUILL" | "BLACK_ROSE",
            UpgradeEvent::Heal { target, amount },
        ) => track_heal(ctx, *target, *amount),
        // Flush the heal batch at the end of the enclosing action.
        ("VIPER_BITE" | "PORCUPINE_QUILL" | "BLACK_ROSE", UpgradeEvent::SpellCast { .. }) => {
            flush_heal_batch(ctx)
        }
        // ChampionPassive_GreenThumb.gd / SpringForth: total healing restored to
        // champions in one action.
        ("GREEN_THUMB" | "SPRING_FORTH", UpgradeEvent::HealBatch { heals }) => {
            green_thumb_or_spring_forth(ctx, heals)
        }
        // ChampionPassive_Offering.gd: channel THE_SOUL for every execution.
        ("OFFERING", UpgradeEvent::UnitExecution { .. }) => {
            let amount = ctx.health_template(1).unwrap_or(1);
            ctx.channel_soul(amount);
            true
        }
        // ChampionPassive_Demagogue.gd: friendly fire in a champion action.
        ("DEMAGOGUE", UpgradeEvent::SkillExecution { friendly_fire, .. }) => {
            if friendly_fire.is_empty() {
                return false;
            }
            let amount = ctx.health_template(1).unwrap_or(1);
            ctx.channel_soul(amount);
            true
        }
        // ChampionPassive_Necronomicon.gd: a level-3+ scroll while the soul is
        // not alive channels it.
        ("NECRONOMICON", UpgradeEvent::SpellCast { spell, .. }) => {
            if ctx.spell_power(spell) < 3 || ctx.living_job(Job::SoulMinion).is_some() {
                return false;
            }
            let amount = ctx.health_template(1).unwrap_or(2);
            ctx.channel_soul(amount);
            true
        }
        // ChampionPassive_Cortege.gd: a soul killed with `OVERKILL 3+` lets the
        // Acolyte move again after it has used its skill.
        ("CORTEGE", UpgradeEvent::SpellCast { .. }) => flush_cortege(ctx),
        (
            "CANONIZE" | "IMMOLATE" | "PEST_CONTROL" | "SILVER_TONGUE" | "WITHER" | "TOAD_SKIN"
            | "SPARROW_SONG" | "POLLINATION",
            UpgradeEvent::SkillExecution { .. },
        ) => skill_execution(ctx, event),
        ("REFORESTATION", UpgradeEvent::SkillExecution { .. })
        | ("REFORESTATION", UpgradeEvent::SpellCast { .. }) => reforestation(ctx),
        ("VIPER_BITE" | "PORCUPINE_QUILL" | "BLACK_ROSE", UpgradeEvent::SkillExecution { .. }) => {
            flush_heal_batch(ctx)
        }
        ("CORTEGE", UpgradeEvent::SkillExecution { .. })
        | ("BUTTERFLY_WING", UpgradeEvent::SkillExecution { .. })
        | ("ROOT_OF_THE_FIRST", UpgradeEvent::SkillExecution { .. }) => {
            move_again_execution(ctx, event)
        }
        _ => false,
    }
}

/// `TurnStart` / `TurnEnd` / `BattleStart` responses, with the per-action
/// scratch state reset (the original starts a new event chain here).
fn on_root_event(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    ctx.set_scratch(0);
    match (ctx.id(), event) {
        // ChampionPassive_MausoleumTorch.gd: all champions alive and none has
        // REBIRTH -> give REBIRTH to the lowest-health champion.
        ("MAUSOLEUM_TORCH", UpgradeEvent::TurnStart) => mausoleum_torch(ctx),
        // ChampionPassive_AshKey.gd: TurnEnd -> execute THE_SOUL.
        ("ASH_KEY", UpgradeEvent::TurnEnd) => ash_key(ctx),
        // ChampionPassive_Congregation.gd: turn 1 TurnEnd + Acolyte adjacent to
        // two or more units -> gain SPELL_EVOKE.
        ("CONGREGATION", UpgradeEvent::TurnEnd) => congregation(ctx),
        // ChampionPassive_Servitude.gd: TurnEnd reward when the Acolyte has the
        // least health, or a spell from level 5.
        ("SERVITUDE", UpgradeEvent::TurnEnd) => servitude(ctx),
        // ChampionPassive_Fasting.gd: TurnStart damage then channel.
        ("FASTING", UpgradeEvent::TurnStart) => fasting(ctx),
        _ => false,
    }
}

/// `ChampionPassive_MausoleumTorch.gd::_respond_to_event`.
fn mausoleum_torch(ctx: &mut UpgradeCtx<'_>) -> bool {
    if !(0..PARTY_SIZE).all(|index| ctx.unit(index).health() != 0) {
        return false;
    }
    if (0..PARTY_SIZE).any(|index| ctx.unit(index).has_rebirth()) {
        return false;
    }
    let lowest = (0..PARTY_SIZE)
        .map(|index| ctx.unit(index).health())
        .min()
        .unwrap_or(0);
    let tied: Vec<usize> = (0..PARTY_SIZE)
        .filter(|&index| ctx.unit(index).health() == lowest)
        .collect();
    let target = tied[ctx.rng_bounded(tied.len())];
    let value = ctx
        .modifier_template(1)
        .map_or(1, |template| template.value);
    ctx.add_modifier(target, Modifier::Rebirth, value);
    true
}

/// `ChampionPassive_Fasting.gd::_respond_to_event`.
fn fasting(ctx: &mut UpgradeCtx<'_>) -> bool {
    let damage = ctx.damage_template(1).unwrap_or(1);
    ctx.damage_piercing(ctx.owner, damage);
    let amount = ctx.health_template(1).unwrap_or(1);
    ctx.channel_soul(amount);
    true
}

/// `ChampionPassive_AshKey.gd::_respond_to_event`.
fn ash_key(ctx: &mut UpgradeCtx<'_>) -> bool {
    let Some(soul) = ctx.living_job(Job::SoulMinion) else {
        return false;
    };
    ctx.execute(soul);
    true
}

/// `ChampionPassive_Congregation.gd::_respond_to_event`.
fn congregation(ctx: &mut UpgradeCtx<'_>) -> bool {
    if ctx.turn() != 1 {
        return false;
    }
    let tile = usize::from(ctx.unit(ctx.owner).tile());
    let neighbors = ctx.battle().board().neighbors[tile];
    let adjacent = ctx
        .units()
        .iter()
        .filter(|unit| unit.health() != 0 && usize::from(unit.tile()) != tile)
        .filter(|unit| neighbors & (1 << unit.tile()) != 0)
        .count();
    if adjacent < 2 {
        return false;
    }
    // `spell_1` of congregation.tres.
    ctx.gain_scroll_if_room("SPELL_EVOKE")
}

/// `ChampionPassive_Servitude.gd::_respond_to_event`.
fn servitude(ctx: &mut UpgradeCtx<'_>) -> bool {
    let health = ctx.unit(ctx.owner).health();
    if (0..PARTY_SIZE).any(|index| index != ctx.owner && ctx.unit(index).health() < health) {
        return false;
    }
    if ctx.level() >= 5 {
        // `spell_1` of servitude.tres.
        return ctx.gain_scroll_if_room("SPELL_PENANCE");
    }
    let amount = ctx
        .resource_template(1)
        .map_or(10, |template| template.value);
    ctx.add_extra_xp(amount.max(0) as u32);
    true
}

/// `ChampionPassive_Pyrokinesis.gd` equivalent for a wave spawn list. The final
// engine dispatches `EnemySpawn` per spawn, which is the path used above; this
// helper is kept for the wave event so the coverage note can point at it.
#[allow(dead_code)]
fn pyrokinesis_wave(ctx: &mut UpgradeCtx<'_>, spawned: &[usize]) -> bool {
    let value = ctx
        .modifier_template(1)
        .map_or(1, |template| template.value);
    let bombs: Vec<usize> = spawned
        .iter()
        .copied()
        .filter(|&index| ctx.unit(index).health() != 0 && ctx.unit(index).job() == Job::BombMinion)
        .collect();
    if bombs.is_empty() {
        return false;
    }
    for bomb in bombs {
        ctx.add_modifier(bomb, Modifier::Rebirth, value);
    }
    true
}

/// `ChampionPassive_Fertilizer.gd::_respond_to_event`.
fn fertilizer(ctx: &mut UpgradeCtx<'_>, dead: usize) -> bool {
    let unit = ctx.unit(dead);
    if unit.health() != 0 || !unit.job().is_astral() {
        return false;
    }
    let tile = usize::from(unit.tile());
    let neighbors = ctx.battle().board().neighbors[tile];
    let druid_tile = ctx.unit(ctx.owner).tile();
    let mut qualifies = ctx.unit(ctx.owner).health() != 0 && neighbors & (1 << druid_tile) != 0;
    if !qualifies {
        qualifies = ctx.units().iter().enumerate().any(|(index, other)| {
            index >= PARTY_SIZE
                && index != dead
                && other.health() != 0
                && other.job().is_astral()
                && neighbors & (1 << other.tile()) != 0
        });
    }
    if !qualifies {
        return false;
    }
    // `spell_1` of fertilizer.tres.
    ctx.gain_scroll_if_room("SPELL_REGENERATE")
}

/// `ChampionPassive_Cornucopia.gd::_respond_to_event`.
///
/// The original refuses its own `PassiveResponse`; the flat dispatcher nestles
/// the copy one depth deeper, so the copy is ignored and a modifier change
/// raised by another upgrade's response (depth 2) still counts.
fn cornucopia(ctx: &mut UpgradeCtx<'_>, unit: usize, modifier: Modifier, value: i16) -> bool {
    if unit != ctx.owner || value <= 0 || ctx.depth() > 2 {
        return false;
    }
    if !is_buff(modifier) {
        return false;
    }
    let others: Vec<usize> = (0..PARTY_SIZE)
        .filter(|&index| index != ctx.owner && ctx.unit(index).health() != 0)
        .collect();
    if others.is_empty() {
        return false;
    }
    let target = others[ctx.rng_bounded(others.len())];
    ctx.add_modifier(target, modifier, value);
    true
}

/// `GameModifier.is_buff` for the modifiers the framework can express.
fn is_buff(modifier: Modifier) -> bool {
    matches!(
        modifier,
        Modifier::Revenge
            | Modifier::Protect
            | Modifier::Haste
            | Modifier::SpeedUp
            | Modifier::DamageUp
            | Modifier::Rebirth
    )
}

/// `ChampionPassive_Reforestation.gd::_respond_to_event`.
fn reforestation(ctx: &mut UpgradeCtx<'_>) -> bool {
    let count = ctx.scratch();
    ctx.set_scratch(0);
    if count <= 0 {
        return false;
    }
    let amount = ctx.damage_template(1).unwrap_or(1);
    let targets: Vec<(usize, u16)> = (PARTY_SIZE..ctx.units().len())
        .filter(|&index| ctx.unit(index).health() != 0 && ctx.unit(index).job().is_astral())
        .map(|index| (index, amount.saturating_mul(count as u16)))
        .collect();
    let hit = !targets.is_empty();
    if !targets.is_empty() {
        ctx.damage_event(targets, false);
    }
    // One new obstacle per destruction event, chosen like
    // `MapController.get_empty_edge_tiles`: isolated tiles first (random pick),
    // then two-edge, then three-edge tiles sorted by occupiable neighbours.
    let board = ctx.battle().board();
    let blocked = ctx.blocked();
    let occupied = ctx
        .units()
        .iter()
        .filter(|unit| unit.health() != 0)
        .fold(0u32, |mask, unit| mask | (1 << unit.tile));
    let mut single = Vec::new();
    let mut two = Vec::new();
    let mut three = Vec::new();
    for tile in 0..crate::TILE_COUNT {
        if occupied & (1 << tile) != 0 || blocked & (1 << tile) != 0 {
            continue;
        }
        match (board.neighbors[tile] & !blocked).count_ones() {
            0 => single.push(tile),
            1 => two.push(tile),
            2 => three.push(tile),
            _ => {}
        }
    }
    let occupiable =
        |tile: usize| crate::BitIndexes(board.neighbors[tile] & !blocked & !occupied).count();
    two.sort_by_key(|&tile| std::cmp::Reverse(occupiable(tile)));
    three.sort_by_key(|&tile| std::cmp::Reverse(occupiable(tile)));
    let choose = |candidates: &[usize]| -> Option<usize> {
        candidates
            .iter()
            .copied()
            .find(|&tile| !soft_locks(board, blocked | (1 << tile), occupied))
    };
    let mut tile = None;
    for _ in 0..count {
        let next = if single.is_empty() {
            choose(&two).or_else(|| choose(&three))
        } else {
            let pick = ctx.rng_bounded(single.len());
            single[pick..]
                .iter()
                .chain(single[..pick].iter())
                .copied()
                .find(|&candidate| !soft_locks(board, blocked | (1 << candidate), occupied))
        };
        if let Some(candidate) = next {
            ctx.add_obstacles(1 << candidate);
            tile = Some(candidate);
        }
    }
    tile.is_some() || hit
}

/// `Pathing.shift_path_to_tile` soft-lock guard: every living unit must stay
/// reachable through unblocked tiles once the obstacle is placed.
fn soft_locks(board: &crate::Board, blocked: u32, occupied: u32) -> bool {
    if occupied == 0 {
        return false;
    }
    let mut reached: u32 = 1 << occupied.trailing_zeros();
    let mut pending = reached;
    while pending != 0 && (occupied & !reached) != 0 {
        let tile = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let neighbors = board.neighbors[tile] & !(blocked | reached);
        reached |= neighbors;
        pending |= neighbors;
    }
    (occupied & !reached) != 0
}

// ---- heal-batch scratch ---------------------------------------------------
//
// `scratch` packs the number of qualifying Heal events (low 16 bits) and the
// total health actually restored (high 16 bits). Only depth-1 Heals count: the
// original filters the children of one skill/scroll event and ignores heal
// events raised inside another passive's response.

fn heal_count(value: i32) -> i32 {
    value & 0xffff
}

fn heal_total(value: i32) -> i32 {
    (value >> 16) & 0xffff
}

fn track_heal(ctx: &mut UpgradeCtx<'_>, target: usize, amount: u16) -> bool {
    if target >= PARTY_SIZE || amount == 0 || ctx.depth() != 1 {
        return false;
    }
    // ChampionPassive_BlackRose.gd only counts heals on *other* champions.
    if ctx.id() == "BLACK_ROSE" && target == ctx.owner {
        return false;
    }
    let amount = i32::from(amount);
    let packed = (heal_count(ctx.scratch()) + 1) | ((heal_total(ctx.scratch()) + amount) << 16);
    ctx.set_scratch(packed);
    false
}

fn flush_heal_batch(ctx: &mut UpgradeCtx<'_>) -> bool {
    let value = ctx.scratch();
    let count = heal_count(value);
    if count == 0 {
        return false;
    }
    ctx.set_scratch(0);
    match ctx.id() {
        // ChampionPassive_ViperBite.gd: one hit on the highest-health Astrals
        // per Heal child, recomputing the target set after every hit.
        "VIPER_BITE" => {
            let amount = ctx.damage_template(1).unwrap_or(1);
            let mut hit = false;
            for _ in 0..count {
                let highest = highest_health_astrals(ctx);
                if highest.is_empty() {
                    break;
                }
                let targets = highest.into_iter().map(|index| (index, amount)).collect();
                ctx.damage_event(targets, false);
                hit = true;
            }
            hit
        }
        // ChampionPassive_PorcupineQuill.gd: REVENGE * heal count in one change.
        "PORCUPINE_QUILL" => {
            let template = ctx.modifier_template(1);
            let modifier = template
                .as_ref()
                .and_then(|template| template.modifier.as_deref())
                .and_then(Modifier::from_id)
                .unwrap_or(Modifier::Revenge);
            let step = template.map_or(1, |template| template.value);
            ctx.add_modifier(ctx.owner, modifier, step.saturating_mul(count as i16));
            true
        }
        // ChampionPassive_BlackRose.gd: one steal of health_template_1 per Heal
        // child from the furthest Astral (ties broken once by the battle RNG).
        "BLACK_ROSE" => {
            let origin = usize::from(ctx.unit(ctx.owner).tile());
            let board = ctx.battle().board();
            let mut furthest = 0;
            let mut candidates = Vec::new();
            for index in PARTY_SIZE..ctx.units().len() {
                let unit = ctx.unit(index);
                if unit.health() == 0 || !unit.job().is_astral() {
                    continue;
                }
                let distance = board.distance[origin][usize::from(unit.tile())];
                if distance > furthest {
                    furthest = distance;
                    candidates.clear();
                }
                if distance == furthest {
                    candidates.push(index);
                }
            }
            if candidates.is_empty() {
                return false;
            }
            let victim = candidates[ctx.rng_bounded(candidates.len())];
            let step = ctx.health_template(1).unwrap_or(1);
            let amount = step.saturating_mul(count as u16);
            ctx.steal_health(victim, amount);
            true
        }
        _ => false,
    }
}

/// `ChampionPassive_GreenThumb.gd` / `ChampionPassive_SpringForth.gd`.
fn green_thumb_or_spring_forth(ctx: &mut UpgradeCtx<'_>, heals: &[(usize, u16)]) -> bool {
    let total: u16 = heals
        .iter()
        .filter(|(target, _)| *target < PARTY_SIZE)
        .map(|(_, amount)| *amount)
        .sum();
    let threshold = ctx.health_template(1).unwrap_or(5);
    if total < threshold {
        return false;
    }
    match ctx.id() {
        // Green Thumb gains a level-3 scroll when there is an empty slot.
        "GREEN_THUMB" => {
            if ctx.scroll_slots_free() == 0 {
                return false;
            }
            ctx.gain_random_scroll(3);
            true
        }
        // Spring Forth lets the Druid move again.
        "SPRING_FORTH" => ctx.allow_move_again(ctx.owner),
        _ => false,
    }
}

/// `ChampionPassive_Cortege.gd`: flush the recorded soul overkill.
fn flush_cortege(ctx: &mut UpgradeCtx<'_>) -> bool {
    let overkill = ctx.scratch();
    ctx.set_scratch(0);
    let threshold = ctx
        .resource_template(1)
        .map_or(3, |template| template.value);
    if overkill < i32::from(threshold) || !ctx.unit(ctx.owner).used() {
        return false;
    }
    ctx.allow_move_again(ctx.owner)
}

/// `ChampionPassive_ButterflyWing.gd` / `RootOfTheFirst.gd` / `Cortege.gd` on a
/// champion action.
fn move_again_execution(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution {
        actor,
        dealt_damage,
        ..
    } = event
    else {
        return false;
    };
    if *actor >= PARTY_SIZE || ctx.unit(*actor).health() == 0 {
        return false;
    }
    match ctx.id() {
        // Cortege: a soul kill with overkill 3+ (recorded by `Death`).
        "CORTEGE" => {
            let overkill = ctx.scratch();
            ctx.set_scratch(0);
            let threshold = ctx
                .resource_template(1)
                .map_or(3, |template| template.value);
            if overkill < i32::from(threshold) || !ctx.unit(ctx.owner).used() {
                return false;
            }
            ctx.allow_move_again(ctx.owner)
        }
        // Butterfly Wing: the first move of a champion that dealt no damage.
        "BUTTERFLY_WING" => {
            let first = !ctx.turn_flag(*actor as u8);
            ctx.set_turn_flag(*actor as u8);
            if !first || *dealt_damage {
                return false;
            }
            ctx.allow_move_again(*actor)
        }
        // Root of the First: from turn 3, the first champion to move each turn.
        "ROOT_OF_THE_FIRST" => {
            if ctx.turn() < 3 {
                return false;
            }
            if !ctx.once_this_turn(3) {
                return false;
            }
            ctx.allow_move_again(*actor)
        }
        _ => false,
    }
}

/// Original `Command_ExecuteUnit` followed by the Rebirth modifier's `Death`
/// response: a champion with REBIRTH revives immediately (full health, REBIRTH
/// consumed, the used action refunded). The engine only resolves champion
/// rebirth at its own call sites, so the responder mirrors it here.
fn execute_with_rebirth(ctx: &mut UpgradeCtx<'_>, index: usize) -> bool {
    let champion = index < PARTY_SIZE && ctx.unit(index).has_rebirth();
    ctx.execute(index);
    if champion && ctx.unit(index).health() == 0 {
        let unit = ctx.unit_mut(index);
        unit.health = unit.max_health;
        unit.rebirth = false;
        let _ = ctx.allow_move_again(index);
    }
    true
}

/// `ChampionPassive_With*`/`Canonize`/`Immolate`/`PestControl`/`SilverTongue`.
fn skill_execution(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    let UpgradeEvent::SkillExecution {
        actor,
        skill,
        dead_units,
        moved,
        friendly_fire,
        destination,
        ..
    } = event
    else {
        return false;
    };
    match ctx.id() {
        // ChampionPassive_Canonize.gd: any champion action that killed an
        // Astral, when the acting champion has REBIRTH -> execute that champion.
        "CANONIZE" => {
            if *actor >= PARTY_SIZE {
                return false;
            }
            let champion = ctx.unit(*actor);
            if champion.health() == 0 || !champion.has_rebirth() {
                return false;
            }
            if !dead_units
                .iter()
                .any(|&index| ctx.unit(index).job().is_astral())
            {
                return false;
            }
            execute_with_rebirth(ctx, *actor);
            true
        }
        // ChampionPassive_Immolate.gd: a champion action that killed THE_SOUL
        // executes the acting champion.
        "IMMOLATE" => {
            if *actor >= PARTY_SIZE || ctx.unit(*actor).health() == 0 {
                return false;
            }
            if !dead_units
                .iter()
                .any(|&index| ctx.unit(index).job() == Job::SoulMinion)
            {
                return false;
            }
            execute_with_rebirth(ctx, *actor);
            true
        }
        // ChampionPassive_PestControl.gd: heal the acting champion 3 per Astral
        // it killed with a move.
        "PEST_CONTROL" => {
            if *actor >= PARTY_SIZE {
                return false;
            }
            let kills = dead_units
                .iter()
                .filter(|&&index| ctx.unit(index).job().is_astral())
                .count() as u16;
            if kills == 0 {
                return false;
            }
            let amount = ctx.health_template(1).unwrap_or(3).saturating_mul(kills);
            ctx.heal(*actor, amount);
            true
        }
        // ChampionPassive_SilverTongue.gd: champions damaged by another
        // champion's move gain PROTECT.
        "SILVER_TONGUE" => {
            let value = ctx
                .modifier_template(1)
                .map_or(1, |template| template.value);
            let targets: Vec<usize> = friendly_fire
                .iter()
                .copied()
                .filter(|&index| index != *actor)
                .filter(|&index| ctx.unit(index).health() != 0)
                .collect();
            if targets.is_empty() {
                return false;
            }
            for index in targets {
                ctx.add_modifier(index, Modifier::Protect, value);
            }
            true
        }
        // ChampionPassive_Wither.gd: deal 2 to every enemy the Druid displaces.
        "WITHER" => {
            if *actor != ctx.owner {
                return false;
            }
            let amount = ctx.damage_template(1).unwrap_or(2);
            let targets: Vec<(usize, u16)> = moved
                .iter()
                .copied()
                .filter(|&index| index >= PARTY_SIZE && ctx.unit(index).health() != 0)
                .map(|index| (index, amount))
                .collect();
            if targets.is_empty() {
                return false;
            }
            ctx.damage_event(targets, false);
            true
        }
        // ChampionPassive_ToadSkin.gd: MARK every Astral the Druid displaces.
        "TOAD_SKIN" => {
            if *actor != ctx.owner {
                return false;
            }
            let value = ctx
                .modifier_template(1)
                .map_or(1, |template| template.value);
            let targets: Vec<usize> = moved
                .iter()
                .copied()
                .filter(|&index| {
                    index >= PARTY_SIZE
                        && ctx.unit(index).health() != 0
                        && ctx.unit(index).job().is_astral()
                })
                .collect();
            if targets.is_empty() {
                return false;
            }
            for index in targets {
                ctx.add_modifier(index, Modifier::Mark, value);
            }
            true
        }
        // ChampionPassive_SparrowSong.gd: heal every champion 1 for each other
        // champion the Druid displaces.
        "SPARROW_SONG" => {
            if *actor != ctx.owner {
                return false;
            }
            let displaced = moved
                .iter()
                .filter(|&&index| index < PARTY_SIZE && index != *actor)
                .filter(|&&index| ctx.unit(index).health() != 0)
                .count() as u16;
            if displaced == 0 {
                return false;
            }
            let amount = ctx
                .health_template(1)
                .unwrap_or(1)
                .saturating_mul(displaced);
            let targets: Vec<usize> = ctx.living_champions().collect();
            for index in targets {
                ctx.heal(index, amount);
            }
            true
        }
        // Skill_Druid_Pollination.gd: champions in the impacted rays are removed
        // from the damage list and healed after the hit.
        "POLLINATION" => {
            let super::SkillKind::Basic(basic) = skill else {
                return false;
            };
            if basic.upgrade != Some("POLLINATION") {
                return false;
            }
            let rays = ctx.battle().board().rays[usize::from(*destination)];
            let amount = ctx.health_template(1).unwrap_or(1);
            let assisted: Vec<usize> = (0..PARTY_SIZE)
                .filter(|&index| {
                    let unit = ctx.unit(index);
                    unit.health() != 0 && rays & (1 << unit.tile()) != 0
                })
                .collect();
            if assisted.is_empty() {
                return false;
            }
            for index in assisted {
                ctx.heal(index, amount);
            }
            true
        }
        _ => false,
    }
}

/// Highest-health living Astrals (`_get_highest_health_targets(units.get_astrals())`).
fn highest_health_astrals(ctx: &UpgradeCtx<'_>) -> Vec<usize> {
    let mut highest = 0;
    let mut targets = Vec::new();
    for index in PARTY_SIZE..ctx.units().len() {
        let unit = ctx.unit(index);
        if unit.health() == 0 || !unit.job().is_astral() {
            continue;
        }
        if unit.health() > highest {
            highest = unit.health();
            targets.clear();
        }
        if unit.health() == highest {
            targets.push(index);
        }
    }
    targets
}

pub(super) fn intercept(
    _ctx: &mut UpgradeCtx<'_>,
    _event: &UpgradeEvent,
    _amount: &mut u16,
) -> bool {
    false
}

// ---------------------------------------------------------------------------
// Replacement basic skills: POLLINATION
// ---------------------------------------------------------------------------

/// `Skill_Druid_Pollination.gd::_set_impacts`: player-team impacts are removed
/// from `impacted_units`, so they take no damage; `_execute_post_damage_logic`
/// then heals each assisted unit by `health_template_1`.
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("POLLINATION") => {
            for index in 0..PARTY_SIZE {
                let unit = ctx.battle.units()[index];
                if unit.health != 0 && ctx.area & (1 << unit.tile) != 0 {
                    ctx.damage[usize::from(unit.tile)] = 0;
                }
            }
        }
        Some("SPEAKER_OF_THE_FLAME") => {
            const DAMAGE_TEMPLATE_2: u16 = 1;
            let actor_tile = usize::from(ctx.battle.units()[ctx.actor].tile);
            for unit in &ctx.battle.units()[PARTY_SIZE..] {
                if unit.health != 0 && ctx.area & (1 << unit.tile) != 0 {
                    let tile = usize::from(unit.tile);
                    ctx.damage[tile] = ctx.damage[tile].saturating_add(DAMAGE_TEMPLATE_2);
                }
            }
            ctx.damage[actor_tile] = ctx.damage[actor_tile].saturating_add(DAMAGE_TEMPLATE_2);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::super::{SkillKind, UpgradeEvent, catalog_entry};
    use crate::legend::battle::Job;
    use crate::legend::{LegendBattle, LegendEncounter, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    fn records() -> Vec<Value> {
        include_str!("../../../tests/legend-upgrade-mage_acolyte_druid-oracle.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn record(case: &str) -> Value {
        records()
            .into_iter()
            .find(|record| record["case"] == case)
            .unwrap_or_else(|| panic!("missing fixture record {case}"))
    }

    fn static_job(id: &str) -> &'static str {
        Job::champion_for_id(id)
            .unwrap_or_else(|| panic!("unknown champion job {id}"))
            .id()
    }

    fn static_upgrade(id: &str) -> &'static str {
        catalog_entry(id)
            .unwrap_or_else(|| panic!("unknown upgrade {id}"))
            .id
            .as_str()
    }

    fn owner_job(upgrade: &str) -> &'static str {
        let owner = catalog_entry(upgrade)
            .unwrap_or_else(|| panic!("unknown upgrade {upgrade}"))
            .owner
            .as_str();
        static_job(owner)
    }

    fn upgrades(record: &Value) -> Vec<&str> {
        if let Some(list) = record["upgrades"].as_array() {
            return list.iter().map(|id| id.as_str().unwrap()).collect();
        }
        match record["upgrade"].as_str() {
            Some(upgrade) => vec![upgrade],
            None => Vec::new(),
        }
    }

    fn setup_for(record: &Value) -> (LegendEncounter, LegendParty) {
        let seed = record["seed"].as_u64().unwrap();
        let jobs: [&'static str; 3] =
            std::array::from_fn(|i| static_job(record["roster"][i].as_str().unwrap()));
        let mut party = LegendParty::new(
            seed,
            jobs,
            record["leader"].as_u64().unwrap() as usize,
            false,
        )
        .unwrap();
        for upgrade in upgrades(record) {
            // ARSENAL is the Bombard *leader* passive, not a 216-upgrade.
            if upgrade == "ARSENAL" {
                party.equip_for_fixture("BOMBARD_JOB", "ARSENAL");
                continue;
            }
            party.equip_for_fixture(owner_job(upgrade), static_upgrade(upgrade));
        }
        // The probe scenario fixtures do not draft the leader signature summon.
        party.clear_summons_for_fixture();
        let setup = LegendSetup::from_seed(seed)
            .encounter(
                record["region"].as_u64().unwrap() as usize,
                record["encounter"].as_u64().unwrap() as usize,
            )
            .unwrap();
        (setup, party)
    }

    fn static_scroll(id: &str) -> &'static str {
        match id {
            "SPELL_EVOKE" => "SPELL_EVOKE",
            "SPELL_SMOKESCREEN" => "SPELL_SMOKESCREEN",
            "SPELL_DISTORTION" => "SPELL_DISTORTION",
            "SPELL_CONSUME" => "SPELL_CONSUME",
            other => panic!("fixture uses unsupported scroll {other}"),
        }
    }

    fn apply_enemy_hp(battle: &mut LegendBattle, record: &Value) {
        if let Some(expected) = record["enemy_hp"].as_object() {
            for (job, health) in expected {
                let index = battle
                    .units()
                    .iter()
                    .position(|unit| unit.job_id() == job && unit.health() != 0)
                    .unwrap_or_else(|| panic!("no living {job}"));
                battle.units_mut()[index].health = health.as_u64().unwrap() as u16;
            }
        }
    }

    fn apply_modifier_presets(battle: &mut LegendBattle, record: &Value) {
        if let Some(expected) = record["preset_modifiers"].as_object() {
            for (job, modifiers) in expected {
                let index = battle
                    .units()
                    .iter()
                    .position(|unit| unit.job_id() == job && unit.health() != 0)
                    .unwrap_or_else(|| panic!("no living {job}"));
                for (id, value) in modifiers.as_object().unwrap() {
                    let amount = value.as_i64().unwrap() as i16;
                    match id.as_str() {
                        "REBIRTH" => battle.units_mut()[index].rebirth = amount > 0,
                        "REVENGE" => battle.units_mut()[index].revenge = amount.max(0) as u16,
                        other => panic!("unsupported modifier preset {other}"),
                    }
                }
            }
        }
    }

    fn soul_hp(battle: &LegendBattle) -> Option<u16> {
        battle
            .units()
            .iter()
            .find(|unit| unit.job() == Job::SoulMinion && unit.health() != 0)
            .map(|unit| unit.health())
    }

    fn battle_for(record: &Value) -> LegendBattle {
        let (setup, mut party) = setup_for(record);
        let seed = record["seed"].as_u64().unwrap();
        LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party).unwrap()
    }

    fn deferred_battle_for(record: &Value) -> LegendBattle {
        let (setup, mut party) = setup_for(record);
        let seed = record["seed"].as_u64().unwrap();
        LegendBattle::from_party_deferred(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party)
            .unwrap()
    }

    fn apply_presets(battle: &mut LegendBattle, record: &Value) {
        if let Some(presets) = record["presets"].as_array() {
            for (index, health) in presets.iter().enumerate() {
                battle.units_mut()[index].health = health.as_u64().unwrap() as u16;
            }
        }
    }

    fn unit_index(battle: &LegendBattle, job: &str) -> usize {
        battle
            .units()
            .iter()
            .position(|unit| unit.job_id() == job && unit.health() != 0)
            .unwrap_or_else(|| panic!("no living {job}"))
    }

    fn assert_astral_hp(battle: &LegendBattle, expected: &Value, case: &str) {
        for (job, health) in expected.as_object().unwrap() {
            let index = unit_index(battle, job);
            assert_eq!(
                battle.units()[index].health(),
                health.as_u64().unwrap() as u16,
                "{case}: {job} health"
            );
        }
    }

    fn assert_champion_hp(battle: &LegendBattle, expected: &Value, case: &str) {
        for (index, health) in expected.as_array().unwrap().iter().enumerate() {
            assert_eq!(
                battle.units()[index].health(),
                health.as_u64().unwrap() as u16,
                "{case}: champion {index} health"
            );
        }
    }

    #[test]
    fn stat_and_ability_templates_match_the_original() {
        for case in ["dryad", "rabbit_foot", "druid_control"] {
            let record = record(case);
            let battle = battle_for(&record);
            let druid = &battle.units()[1];
            assert_eq!(
                i32::from(druid.move_range_bonus),
                record["move_bonus"].as_i64().unwrap() as i32,
                "{case}: move range bonus"
            );
            assert_eq!(
                druid.skill_damage_1_bonus,
                record["damage_1_bonus"].as_u64().unwrap() as u16,
                "{case}: basic skill damage 1 bonus"
            );
        }
    }

    #[test]
    fn mausoleum_torch_grants_rebirth_to_the_lowest_champion() {
        for case in ["mausoleum_torch", "mausoleum_torch_control"] {
            let record = record(case);
            let mut battle = deferred_battle_for(&record);
            apply_presets(&mut battle, &record);
            battle.start_turn_for_fixture();
            let reborn: Vec<&str> = (0..3)
                .filter(|&index| battle.units()[index].has_rebirth())
                .map(|index| battle.units()[index].job_id())
                .collect();
            match record["rebirth"].as_str() {
                Some(job) => assert_eq!(reborn, vec![job], "{case}: reborn champion"),
                None => assert!(reborn.is_empty(), "{case}: no champion reborn"),
            }
        }
    }

    #[test]
    fn heal_batch_upgrades_match_the_original() {
        for case in [
            "viper_bite",
            "porcupine_quill",
            "black_rose",
            "heal_control",
            "cornucopia",
        ] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_presets(&mut battle, &record);
            battle.cast_scroll(static_scroll(record["spell"].as_str().unwrap()));
            if let Some(health) = record["owner_hp"].as_u64() {
                assert_eq!(
                    battle.units()[1].health(),
                    health as u16,
                    "{case}: owner hp"
                );
            }
            if let Some(revenge) = record["owner_revenge"].as_u64() {
                assert_eq!(
                    u64::from(battle.units()[1].revenge()),
                    revenge,
                    "{case}: owner Revenge"
                );
            }
            if let Some(revenge) = record["copied_revenge"].as_u64() {
                let copied = (0..3)
                    .filter(|&index| index != 1)
                    .filter(|&index| u64::from(battle.units()[index].revenge()) == revenge)
                    .count();
                assert_eq!(copied, 1, "{case}: one other champion received the copy");
            }
            if let Some(expected) = record["astral_hp"].as_object() {
                assert_astral_hp(&battle, &json!(expected), case);
            }
            if let Some(expected) = record["champion_hp"].as_array() {
                assert_champion_hp(&battle, &json!(expected), case);
            }
        }
    }

    #[test]
    fn action_upgrades_match_the_original() {
        for case in [
            "wither",
            "wither_control",
            "toad_skin",
            "silver_tongue",
            "silver_tongue_control",
            "pollination",
            "pollination_control",
            "reforestation",
        ] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_presets(&mut battle, &record);
            let action = record["action"].as_u64().unwrap() as u16;
            assert!(
                battle.legal_actions().contains(action),
                "{case}: action {action} is legal"
            );
            battle.step(action).unwrap();
            if let Some(expected) = record["astral_hp"].as_object() {
                assert_astral_hp(&battle, &json!(expected), case);
            }
            if let Some(expected) = record["astral_tile"].as_object() {
                for (job, coords) in expected {
                    let index = unit_index(&battle, job);
                    let [x, y] = battle.board().coords[usize::from(battle.units()[index].tile())];
                    assert_eq!(
                        json!([x, y]),
                        json!([coords[0].as_i64().unwrap(), coords[1].as_i64().unwrap()]),
                        "{case}: {job} tile"
                    );
                }
            }
            if let Some(expected) = record["astral_mark"].as_object() {
                for (job, mark) in expected {
                    let index = unit_index(&battle, job);
                    assert_eq!(
                        u64::from(battle.units()[index].mark()),
                        mark.as_u64().unwrap(),
                        "{case}: {job} Mark"
                    );
                }
            }
            if let Some(protect) = record["protect"].as_str() {
                let index = unit_index(&battle, protect);
                assert!(
                    battle.units()[index].has_protect(),
                    "{case}: {protect} PROTECT"
                );
                let other = (0..3)
                    .filter(|&i| i != index)
                    .filter(|&i| battle.units()[i].has_protect())
                    .count();
                assert_eq!(other, 0, "{case}: only one champion is protected");
            } else if record["protect"].is_null() {
                assert!(
                    (0..3).all(|index| !battle.units()[index].has_protect()),
                    "{case}: no champion protected"
                );
            }
            if let Some(expected) = record["champion_hp"].as_array() {
                assert_champion_hp(&battle, &json!(expected), case);
            }
            if let Some(blocked) = record["blocked"].as_u64() {
                assert_eq!(
                    u64::from(battle.blocked_tiles()),
                    blocked,
                    "{case}: blocked tile mask"
                );
            }
        }
    }

    #[test]
    fn sparrow_song_heals_for_each_displaced_champion() {
        let record = record("sparrow_song");
        let mut battle = battle_for(&record);
        apply_presets(&mut battle, &record);
        let moved: Vec<usize> = record["moved"]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| index.as_u64().unwrap() as usize)
            .collect();
        let skill = battle.basic_skill(1);
        let acted = battle.dispatch_upgrade_event(UpgradeEvent::SkillExecution {
            actor: 1,
            skill: SkillKind::Basic(skill),
            from_tile: 16,
            destination: 10,
            path_len: 0,
            dealt_damage: false,
            deaths: 0,
            dead_units: Vec::new(),
            moved,
            damaged: Vec::new(),
            astral_deaths: 0,
            minion_deaths: 0,
            friendly_fire: Vec::new(),
            destroyed_obstacles: 0,
        });
        assert!(acted, "Sparrow Song claims a champion displacement");
        if let Some(expected) = record["champion_hp"].as_array() {
            assert_champion_hp(&battle, &json!(expected), "sparrow_song");
        }
        let control = record.clone();
        let control_record = json!({
            "case": "sparrow_song_control",
            "seed": control["seed"].clone(),
            "region": control["region"].clone(),
            "encounter": control["encounter"].clone(),
            "roster": control["roster"].clone(),
            "leader": control["leader"].clone(),
            "upgrade": Value::Null,
            "presets": control["presets"].clone(),
        });
        let mut plain = battle_for(&control_record);
        apply_presets(&mut plain, &control_record);
        let skill = plain.basic_skill(1);
        let acted = plain.dispatch_upgrade_event(UpgradeEvent::SkillExecution {
            actor: 1,
            skill: SkillKind::Basic(skill),
            from_tile: 16,
            destination: 10,
            path_len: 0,
            dealt_damage: false,
            deaths: 0,
            dead_units: Vec::new(),
            moved: vec![0],
            damaged: Vec::new(),
            astral_deaths: 0,
            minion_deaths: 0,
            friendly_fire: Vec::new(),
            destroyed_obstacles: 0,
        });
        assert!(!acted, "without the upgrade the event is unclaimed");
        assert_eq!(plain.units()[1].health(), 5, "control keeps its health");
    }

    #[test]
    fn congregation_grants_evoke_on_turn_one() {
        for case in ["congregation", "congregation_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            for action in record["actions"].as_array().unwrap() {
                battle.step(action.as_u64().unwrap() as u16).unwrap();
            }
            let gained = battle.take_upgrade_scrolls();
            match record["scroll"].as_str() {
                Some(spell) => assert_eq!(gained, vec![spell], "{case}: gained scroll"),
                None => assert!(gained.is_empty(), "{case}: no scroll gained"),
            }
        }
    }

    #[test]
    fn ash_key_executes_the_soul_at_turn_end() {
        for case in ["ash_key", "ash_key_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            assert_eq!(
                battle
                    .units()
                    .iter()
                    .filter(|u| u.job() == Job::SoulMinion)
                    .count(),
                0,
                "{case}: no soul before the cast"
            );
            battle.cast_scroll(static_scroll("SPELL_EVOKE"));
            assert!(
                battle
                    .units()
                    .iter()
                    .any(|unit| unit.job() == Job::SoulMinion && unit.health() != 0),
                "{case}: Evoke channels THE_SOUL"
            );
            battle.step(0).unwrap();
            let soul_alive = battle
                .units()
                .iter()
                .any(|unit| unit.job() == Job::SoulMinion && unit.health() != 0);
            assert_eq!(
                soul_alive,
                record["soul_after_end_turn"].as_bool().unwrap(),
                "{case}: soul alive after turn end"
            );
        }
    }
    #[test]
    fn soul_channel_upgrades_match_the_original() {
        for case in [
            "fasting",
            "fasting_control",
            "demagogue",
            "demagogue_control",
            "oathbound",
            "oathbound_control",
            "necronomicon",
            "necronomicon_control",
            "offering",
            "offering_control",
        ] {
            let record = record(case);
            let mut battle = if record["start_turn"].as_bool() == Some(true) {
                let mut battle = deferred_battle_for(&record);
                apply_presets(&mut battle, &record);
                battle.start_turn_for_fixture();
                battle
            } else {
                battle_for(&record)
            };
            apply_enemy_hp(&mut battle, &record);
            if let Some(action) = record["action"].as_u64() {
                battle.step(action as u16).unwrap();
            }
            if let Some(spell) = record["spell"].as_str() {
                battle.cast_scroll(static_scroll(spell));
            }
            match record["soul_hp"].as_u64() {
                Some(expected) => assert_eq!(
                    soul_hp(&battle),
                    Some(expected as u16),
                    "{case}: living soul health"
                ),
                None => assert_eq!(soul_hp(&battle), None, "{case}: no soul"),
            }
            if let Some(expected) = record["owner_hp"].as_u64() {
                assert_eq!(
                    battle.units()[record["owner"].as_u64().unwrap_or(1) as usize].health(),
                    expected as u16,
                    "{case}: owner health"
                );
            }
        }
    }

    #[test]
    fn move_again_upgrades_match_the_original() {
        for case in [
            "butterfly_wing",
            "butterfly_wing_control",
            "spring_forth",
            "spring_forth_control",
        ] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_presets(&mut battle, &record);
            apply_enemy_hp(&mut battle, &record);
            if let Some(action) = record["action"].as_u64() {
                battle.step(action as u16).unwrap();
            }
            for action in record["actions"].as_array().into_iter().flatten() {
                battle.step(action.as_u64().unwrap() as u16).unwrap();
            }
            if let Some(spell) = record["spell"].as_str() {
                battle.cast_scroll(static_scroll(spell));
            }
            let actor = record["actor"].as_u64().unwrap() as usize;
            assert_eq!(
                battle.units()[actor].used(),
                record["used"].as_bool().unwrap(),
                "{case}: actor used flag"
            );
        }
    }

    #[test]
    fn kill_triggered_upgrades_match_the_original() {
        // Pest Control: the killer is healed 3 per Astral killed.
        for case in ["pest_control", "pest_control_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_presets(&mut battle, &record);
            apply_enemy_hp(&mut battle, &record);
            battle
                .step(record["action"].as_u64().unwrap() as u16)
                .unwrap();
            let actor = record["actor"].as_u64().unwrap() as usize;
            assert_eq!(
                battle.units()[actor].health(),
                record["owner_hp"].as_u64().unwrap() as u16,
                "{case}: killer health"
            );
        }
        // Fertilizer: the Giant dies adjacent to the Druid -> level-1 scroll.
        for case in ["fertilizer", "fertilizer_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_enemy_hp(&mut battle, &record);
            battle.step(53).unwrap();
            battle.cast_scroll(static_scroll("SPELL_DISTORTION"));
            let queued = battle.take_upgrade_scrolls();
            match record["scroll"].as_str() {
                Some(spell) => assert_eq!(queued, vec![spell], "{case}: gained scroll"),
                None => assert!(queued.is_empty(), "{case}: no scroll"),
            }
        }
        // Immolate: the Gladiator kills THE_SOUL with a move and is executed.
        for case in ["immolate", "immolate_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            battle.cast_scroll(static_scroll("SPELL_EVOKE"));
            assert_eq!(
                soul_hp(&battle),
                Some(2),
                "{case}: Evoke channels a 2 HP soul"
            );
            battle.step(83).unwrap();
            let ghost = battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "GLADIATOR_JOB")
                .unwrap();
            match record["executed"].as_str() {
                Some(job) => {
                    assert_eq!(ghost.job_id(), job, "{case}: executed champion");
                    assert_eq!(ghost.health(), 0, "{case}: executed champion is dead");
                }
                None => assert_ne!(ghost.health(), 0, "{case}: control champion survives"),
            }
        }
    }

    #[test]
    fn green_thumb_requests_a_level_three_scroll() {
        for case in ["green_thumb", "green_thumb_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_presets(&mut battle, &record);
            apply_enemy_hp(&mut battle, &record);
            battle.cast_scroll(static_scroll("SPELL_DISTORTION"));
            let requests = battle.take_random_scroll_requests();
            match record["scroll_request"].as_u64() {
                Some(level) => assert_eq!(requests, vec![level as u8], "{case}: level request"),
                None => assert!(requests.is_empty(), "{case}: no scroll request"),
            }
        }
    }
    #[test]
    fn canonize_executes_a_rebirth_champion_that_kills_an_astral() {
        for case in ["canonize", "canonize_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_presets(&mut battle, &record);
            apply_modifier_presets(&mut battle, &record);
            apply_enemy_hp(&mut battle, &record);
            battle
                .step(record["action"].as_u64().unwrap() as u16)
                .unwrap();
            let actor = record["actor"].as_u64().unwrap() as usize;
            let champion = &battle.units()[actor];
            assert_eq!(
                champion.health(),
                record["hp_after"].as_u64().unwrap() as u16,
                "{case}: champion health after the execute"
            );
            assert_eq!(
                champion.has_rebirth(),
                record["rebirth_after"].as_bool().unwrap(),
                "{case}: REBIRTH after the response"
            );
            assert_eq!(
                champion.used(),
                record["used_after"].as_bool().unwrap(),
                "{case}: used flag after the response"
            );
            let manticore = battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "MANTICORE_JOB")
                .unwrap();
            assert_eq!(manticore.health(), 0, "{case}: the Astral is dead");
        }
    }

    #[test]
    fn cortege_refunds_the_acolyte_after_an_overkill_soul_kill() {
        for case in ["cortege", "cortege_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            battle.cast_scroll(static_scroll(record["spell"].as_str().unwrap()));
            assert_eq!(
                soul_hp(&battle),
                Some(2),
                "{case}: Evoke channels a 2 HP soul"
            );
            for action in record["actions"].as_array().unwrap() {
                battle.step(action.as_u64().unwrap() as u16).unwrap();
            }
            battle.upgrade_add_summon(
                record["summon_owner"].as_u64().unwrap() as usize,
                match record["summon"].as_str().unwrap() {
                    "SKILL_TEMPEST_COIL" => "SKILL_TEMPEST_COIL",
                    other => panic!("unsupported summon {other}"),
                },
            );
            battle
                .cast_summon(record["summon_action"].as_u64().unwrap() as u16)
                .unwrap();
            assert_eq!(soul_hp(&battle), None, "{case}: the soul died");
            let acolyte = record["actor"].as_u64().unwrap() as usize;
            assert_eq!(
                battle.units()[acolyte].used(),
                record["used_after"].as_bool().unwrap(),
                "{case}: Acolyte used flag"
            );
        }
    }

    #[test]
    fn pyrokinesis_grants_rebirth_to_spawned_bombs() {
        for case in ["pyrokinesis", "pyrokinesis_control"] {
            let record = record(case);
            let battle = battle_for(&record);
            let bombs: Vec<&crate::legend::LegendUnit> = battle
                .units()
                .iter()
                .filter(|unit| unit.job() == Job::BombMinion)
                .collect();
            assert_eq!(bombs.len(), 1, "{case}: Arsenal spawned one central bomb");
            assert_eq!(
                bombs[0].has_rebirth(),
                record["bomb_rebirth"].as_bool().unwrap(),
                "{case}: BOMB REBIRTH"
            );
        }
    }

    #[test]
    fn root_of_the_first_refunds_the_first_move_from_turn_three() {
        for case in ["root_of_the_first", "root_of_the_first_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            for action in record["actions"].as_array().unwrap() {
                battle.step(action.as_u64().unwrap() as u16).unwrap();
            }
            let actor = record["actor"].as_u64().unwrap() as usize;
            assert_eq!(battle.turn(), 3, "{case}: turn three");
            assert_eq!(
                battle.units()[actor].used(),
                record["used_after"].as_bool().unwrap(),
                "{case}: first mover used flag"
            );
        }
    }

    #[test]
    fn servitude_grants_extra_xp_at_turn_end() {
        for case in ["servitude", "servitude_control"] {
            let record = record(case);
            let mut battle = battle_for(&record);
            apply_presets(&mut battle, &record);
            battle
                .step(record["action"].as_u64().unwrap() as u16)
                .unwrap();
            assert_eq!(
                u64::from(battle.observation_counters()[1] as u16),
                record["extra_xp"].as_u64().unwrap(),
                "{case}: battle extra XP"
            );
        }
    }
}
