//! Camp upgrades owned by BOMBARD and TYRANT (36 ids).
use super::{DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent};
use crate::legend::battle::Job;

const ENEMY: usize = PARTY_SIZE;

fn replaced_spell(ctx: &UpgradeCtx<'_>, mut spell: &'static str) -> &'static str {
    loop {
        match spell {
            "SPELL_DETONATE" if ctx.has_upgrade("DYNAMITE") => spell = "SPELL_DETONATE_2",
            "SPELL_REPULSE" if ctx.has_upgrade("DARK_AURA") => spell = "SPELL_REPULSE_2",
            "SPELL_MIASMA" if ctx.has_upgrade("BLACK_MAGIC") => spell = "SPELL_DISTORTION",
            "SPELL_QUELL" if ctx.has_upgrade("SALTED_EARTH") => spell = "SPELL_RAZE",
            _ => return spell,
        }
    }
}

fn steal_amount(ctx: &UpgradeCtx<'_>) -> u16 {
    let bonus = if ctx.has_upgrade("TOTAL_WAR") {
        super::catalog_entry("TOTAL_WAR").map_or(0, |d| d.health(1).unwrap_or(0))
    } else {
        0
    };
    ctx.hp_t(1).saturating_add(bonus)
}

fn steal_many(ctx: &mut UpgradeCtx<'_>, ts: Vec<usize>, allow_zero: bool) -> bool {
    !ts.is_empty() && {
        let amt = steal_amount(ctx);
        let stolen: u16 = ts
            .into_iter()
            .map(|t| ctx.b.upgrade_steal_health(t, amt, ctx.owner))
            .sum();
        stolen != 0 || (allow_zero && amt == 0)
    }
}

fn spawn_center_bombs(ctx: &mut UpgradeCtx<'_>, count: usize) -> bool {
    let center = ctx.center_tile();
    let mut cands: Vec<(u8, u8)> = ctx
        .empty_tiles()
        .into_iter()
        .map(|t| (ctx.b.board.distance[center][usize::from(t)], t))
        .collect();
    cands.sort_unstable();
    let mut n = 0;
    while n < count && !cands.is_empty() {
        let ring = cands[0].0;
        let len = cands.iter().take_while(|(d, _)| *d == ring).count();
        let pick = ctx.rng_bounded(len);
        ctx.b.spawn(Job::BombMinion, cands.remove(pick).1, 2);
        n += 1;
    }
    n != 0
}

fn spawn_edge_obstacles(ctx: &mut UpgradeCtx<'_>, count: usize) -> usize {
    let (blocked, occ) = (ctx.b.blocked, ctx.b.occupancy());
    let mut cands: Vec<(u32, u32, u8)> = ctx
        .empty_tiles()
        .into_iter()
        .filter_map(|t| {
            let nb = ctx.b.board.neighbors[usize::from(t)];
            let open = (nb & !blocked).count_ones();
            (open < 4).then(|| (open, u32::MAX - (nb & !blocked & !occ).count_ones(), t))
        })
        .collect();
    cands.sort_unstable();
    let (mut mask, mut n) = (0u32, 0);
    while n < count && !cands.is_empty() {
        let open = cands[0].0;
        let len = cands.iter().take_while(|(o, _, _)| *o == open).count();
        let pick = ctx.rng_bounded(len);
        mask |= 1 << cands.remove(pick).2;
        n += 1;
    }
    ctx.add_obstacles(mask);
    n
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if matches!(event, UpgradeEvent::BattleStart) {
        if matches!(ctx.id, "QUIETUS" | "SOUL_ORB" | "ANCIENT_CONDUIT") {
            ctx.set_scratch(0);
        } else if ctx.id == "BLACK_MAGIC" {
            ctx.set_scratch(4 - ctx.scroll_slots_free() as i32);
        }
    }
    match (ctx.id, event) {
        ("HEAVYWEIGHT", UpgradeEvent::BattleStart) => {
            let n = ctx.res_val(1, 0).max(0) as usize;
            n != 0 && spawn_edge_obstacles(ctx, n) != 0
        }
        ("SABOTAGE", UpgradeEvent::MinionWave { spawned }) => {
            ctx.random_of(spawned).is_some_and(|i| {
                ctx.execute(i);
                true
            })
        }
        ("BLACK_MAGIC", UpgradeEvent::BattleEnd { victory: true })
            if (0..=1).contains(&ctx.scratch()) && ctx.b.outcome() as u8 == 1 =>
        {
            ctx.b
                .upgrade_scrolls
                .push(replaced_spell(ctx, "SPELL_DISTORTION"));
            ctx.set_scratch(-1);
            true
        }
        ("BLACK_MAGIC", UpgradeEvent::SpellCast { .. }) if ctx.scratch() >= 0 => {
            let rem = ctx.scratch().saturating_sub(1);
            ctx.set_scratch(rem);
            rem == 0 && ctx.b.outcome() as u8 == 1 && {
                ctx.b
                    .upgrade_scrolls
                    .push(replaced_spell(ctx, "SPELL_DISTORTION"));
                ctx.set_scratch(-1);
                true
            }
        }
        (
            "LANDMINES",
            UpgradeEvent::SkillExecution {
                actor,
                from_tile,
                destination,
                ..
            },
        ) if *actor == ctx.owner
            && from_tile != destination
            && (ctx.b.occupancy() | ctx.b.blocked) & (1 << *from_tile) == 0 =>
        {
            ctx.b.spawn(Job::BombMinion, *from_tile, 2);
            true
        }
        (
            "QUAKE_BOOTS",
            UpgradeEvent::SkillExecution {
                actor,
                from_tile,
                destination,
                moved,
                ..
            },
        ) if *actor == ctx.owner && from_tile != destination => {
            let mins: Vec<_> = moved
                .iter()
                .copied()
                .filter(|&i| ctx.unit(i).health != 0 && ctx.unit(i).job.is_minion())
                .collect();
            ctx.exec_each(mins);
            let obs = ctx.b.blocked & ctx.adjacent_mask(ctx.owner);
            ctx.b.destroy_obstacles(obs);
            obs != 0 || !moved.is_empty()
        }
        (
            "WRECKING_BALL",
            UpgradeEvent::SkillExecution {
                actor, path_len, ..
            },
        ) if *actor == ctx.owner && *path_len >= ctx.res_val(2, 0).max(0) as u8 => {
            ctx.b.units[ctx.owner].move_range_bonus -= ctx.res_val(1, 0).max(0);
            ctx.allow_move_again(ctx.owner)
        }
        ("RECYCLE", UpgradeEvent::UnitExecution { unit }) => {
            let u = *ctx.unit(*unit);
            u.job.is_minion()
                && u.health == 0
                && (ctx.b.occupancy() | ctx.b.blocked) & (1 << u.tile) == 0
                && {
                    ctx.b.spawn(Job::BombMinion, u.tile, 2);
                    true
                }
        }
        ("TINKER_TOOLS", UpgradeEvent::ObstacleDestruction { tiles })
            if *tiles != 0 && ctx.once_this_turn(1) =>
        {
            ctx.gain_scroll_if_room(replaced_spell(ctx, "SPELL_DETONATE"))
        }
        ("FIRESTARTER", UpgradeEvent::SpellCast { power: 3, .. }) => spawn_center_bombs(ctx, 1),
        (
            "IMPACT_CRATER",
            UpgradeEvent::Death {
                unit,
                cause: DamageSource::Scroll(_) | DamageSource::Bomb,
                ..
            },
        ) if *unit >= ENEMY && ctx.unit(*unit).job.is_astral() => {
            let t = usize::from(ctx.unit(*unit).tile);
            let free =
                ((1u32 << t) | ctx.b.board.neighbors[t]) & !(ctx.b.occupancy() | ctx.b.blocked);
            for tile in crate::BitIndexes(free) {
                ctx.b.spawn(Job::BombMinion, tile as u8, 2);
            }
            free != 0
        }
        ("MUNITIONS_CACHE", UpgradeEvent::TurnStart) if ctx.b.turn == 2 => {
            let n = ctx.res_val(1, 0).max(0) as usize;
            n != 0 && spawn_center_bombs(ctx, n)
        }
        ("SHORT_FUSE", UpgradeEvent::EnemySpawn { unit })
            if ctx.unit(*unit).job == Job::BombMinion
                && ctx.unit(*unit).health != 0
                && !ctx.adjacent_astrals(*unit).is_empty() =>
        {
            ctx.execute(*unit);
            true
        }
        (
            "REVERB",
            UpgradeEvent::Damage {
                target,
                amount,
                cause: DamageSource::Astral(a),
                ..
            },
        ) if *target == ctx.owner && *amount != 0 && *a < ctx.b.units.len() => {
            let (ts, dmg) = (ctx.adjacent_enemies(ctx.owner), ctx.dmg_t(1));
            !ts.is_empty() && {
                for t in ts {
                    ctx.damage(t, dmg);
                }
                true
            }
        }
        ("SELF_DESTRUCT", UpgradeEvent::Death { unit, cause, .. }) if *unit == ctx.owner => {
            let k = match cause {
                DamageSource::Astral(i) => *i,
                DamageSource::Basic(i) | DamageSource::Summon(i) if *i >= ENEMY => *i,
                _ => return false,
            };
            k < ctx.b.units.len() && ctx.unit(k).health != 0 && {
                ctx.damage(k, ctx.dmg_t(1));
                true
            }
        }
        (
            "FIRECRACKERS",
            UpgradeEvent::Death {
                unit,
                cause: DamageSource::Bomb,
                ..
            },
        ) => {
            let u = *ctx.unit(*unit);
            u.job.is_minion()
                && u.job != Job::BombMinion
                && u.health == 0
                && (ctx.b.occupancy() | ctx.b.blocked) & (1 << u.tile) == 0
                && {
                    ctx.b.spawn(Job::BombMinion, u.tile, 2);
                    true
                }
        }
        (
            "TRACER",
            UpgradeEvent::Damage {
                target,
                amount,
                cause: DamageSource::Bomb,
                ..
            },
        ) if *amount != 0 && ctx.unit(*target).health != 0 && ctx.unit(*target).job.is_astral() => {
            ctx.add_modifier(*target, Modifier::Mark, ctx.mod_val(1, 0));
            true
        }
        ("CONQUERORS_HELM", UpgradeEvent::TurnEnd) => {
            let ts = ctx.adjacent_units(ctx.owner);
            steal_many(ctx, ts, true)
        }
        (
            "NOXSTEEL_PLATE",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Haste,
                value,
                ..
            },
        ) if *unit == ctx.owner && *value > 0 => {
            let ts = ctx.adjacent_units(ctx.owner);
            steal_many(ctx, ts, false)
        }
        ("BLASPHEMY", UpgradeEvent::Death { unit, .. })
            if ctx.unit(*unit).job == Job::SoulMinion && ctx.unit(*unit).health == 0 =>
        {
            ctx.b.heal_living(ctx.owner, ctx.unit(*unit).max_health) != 0
        }
        ("PILLAGE", UpgradeEvent::Death { unit, .. })
            if *unit >= ENEMY && ctx.unit(*unit).job.is_astral() =>
        {
            let (ts, obs) = (
                ctx.adjacent_astrals(*unit),
                ctx.b.blocked & ctx.adjacent_mask(*unit),
            );
            (!ts.is_empty() || obs != 0) && {
                if obs != 0 {
                    ctx.b.destroy_obstacles(obs);
                }
                let amt = steal_amount(ctx);
                for t in ts {
                    ctx.b.upgrade_steal_health(t, amt, ctx.owner);
                }
                true
            }
        }
        ("QUIETUS", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            deaths
                .iter()
                .filter(|&&u| ctx.unit(u).job.is_minion())
                .count()
                >= 2
                && {
                    let ts = ctx.living_astrals();
                    steal_many(ctx, ts, true)
                }
        }
        (
            "QUIETUS",
            UpgradeEvent::Death {
                unit,
                cause: DamageSource::Scroll(_) | DamageSource::Bomb,
                ..
            },
        ) if ctx.unit(*unit).job.is_minion() => {
            ctx.add_scratch(1);
            false
        }
        ("QUIETUS", UpgradeEvent::SpellCast { .. }) => {
            let n = ctx.scratch();
            ctx.set_scratch(0);
            n >= 2 && {
                let ts = ctx.living_astrals();
                steal_many(ctx, ts, true)
            }
        }
        ("SOUL_ORB", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            deaths
                .iter()
                .filter(|&&u| u >= ENEMY && ctx.unit(u).job.is_astral())
                .count()
                >= 2
                && ctx.gain_scroll_if_room(replaced_spell(ctx, "SPELL_MIASMA"))
        }
        (
            "SOUL_ORB",
            UpgradeEvent::Death {
                unit,
                cause: DamageSource::Scroll(_) | DamageSource::Bomb,
                ..
            },
        ) if *unit >= ENEMY && ctx.unit(*unit).job.is_astral() => {
            ctx.add_scratch(1);
            false
        }
        ("SOUL_ORB", UpgradeEvent::SpellCast { .. }) => {
            let n = ctx.scratch();
            ctx.set_scratch(0);
            n >= 2 && ctx.gain_scroll_if_room(replaced_spell(ctx, "SPELL_MIASMA"))
        }
        ("TAX", UpgradeEvent::SpellCast { damaged, .. }) => {
            let ts: Vec<_> = damaged
                .iter()
                .copied()
                .filter(|&i| i >= ENEMY && ctx.unit(i).health != 0 && ctx.unit(i).job.is_astral())
                .collect();
            steal_many(ctx, ts, false)
        }
        ("WARLORD_BANNER", UpgradeEvent::Death { unit, overkill, .. })
            if *unit >= ENEMY
                && ctx.unit(*unit).job.is_astral()
                && *overkill != 0
                && *overkill >= ctx.res_val(1, 0).max(0) as u16 =>
        {
            let spell = replaced_spell(ctx, "SPELL_QUELL");
            if ctx.b.can_cast_scroll(spell) {
                ctx.b.cast_scroll(spell);
                true
            } else {
                ctx.gain_scroll_if_room(spell)
            }
        }
        ("SHADOWCLOAK", UpgradeEvent::TurnEnd) if !ctx.adjacent_astrals(ctx.owner).is_empty() => {
            ctx.gain_scroll_if_room(replaced_spell(ctx, "SPELL_REPULSE"))
        }
        ("SIEGE_WAGON", UpgradeEvent::TurnEnd) => {
            let oh = ctx.unit(ctx.owner).health;
            let cands: Vec<_> = ctx
                .living_astrals()
                .into_iter()
                .filter(|&i| ctx.unit(i).health < oh)
                .collect();
            ctx.random_of(&cands).is_some_and(|t| {
                ctx.damage(t, ctx.dmg_t(1));
                true
            })
        }
        ("VOLCANICS", UpgradeEvent::TurnEnd) => {
            let obs = ctx
                .living_champions()
                .fold(0u32, |m, c| m | ctx.adjacent_mask(c))
                & ctx.b.blocked;
            obs != 0 && {
                ctx.b.destroy_obstacles(obs);
                if obs.count_ones() >= ctx.res_val(1, 0).max(0) as u32 {
                    ctx.gain_scroll_if_room(replaced_spell(ctx, "SPELL_SALVO"));
                }
                true
            }
        }
        ("WARHORN", UpgradeEvent::SpellCast { spell, .. })
            if ctx.b.actions == 0 && ctx.once_this_turn(0) =>
        {
            let amt = ctx.dmg_t(1);
            for c in ctx.living_champions().collect::<Vec<_>>() {
                ctx.damage(c, amt);
            }
            ctx.gain_scroll_if_room(spell)
        }
        (
            "ANCIENT_CONDUIT",
            UpgradeEvent::Damage {
                target,
                amount,
                cause: DamageSource::Summon(_),
                ..
            },
        ) if *target == ctx.owner && *amount != 0 => {
            ctx.set_scratch(ctx.scratch().max(i32::from(*amount)));
            false
        }
        ("ANCIENT_CONDUIT", UpgradeEvent::SkillExecution { skill, .. }) => {
            let amt = ctx.scratch();
            ctx.set_scratch(0);
            matches!(skill, SkillKind::Summon(_)) && amt > 0 && {
                let amt = amt.min(i32::from(u16::MAX)) as u16;
                for t in ctx.living_astrals() {
                    ctx.damage(t, amt);
                }
                ctx.b.check_outcome();
                true
            }
        }
        ("QUIETUS" | "SOUL_ORB" | "ANCIENT_CONDUIT", UpgradeEvent::TurnStart)
        | ("QUIETUS" | "SOUL_ORB", UpgradeEvent::SkillExecution { .. }) => {
            ctx.set_scratch(0);
            false
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use crate::legend::LegendBattle;
    use crate::rng::Pcg32;
    use serde_json::Value;

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-knight_bombard_tyrant-oracle.jsonl");
    fn rec(c: &str, v: &str) -> Value {
        find_record(FIXTURE, c, v)
    }

    #[test]
    fn bombard_tyrant_batch_matches_godot_oracle() {
        for c in "opt heavy sabotage conquerors siege reverb landmines quake-swap pillage2 blasphemy2 munitions firestarter impact tax quietus usurper-bonus usurper-protect pillage selfdestruct ancient6 perfectblack2 shortfuse recycle totalwar bombdefense firecrackers tracer noxsteel-baton".split_ascii_whitespace() {
            replay_oracle(&rec(c, "equipped"), OracleStyle::Bombard);
            replay_oracle(&rec(c, "control"), OracleStyle::Bombard);
        }
        replay_oracle(&rec("quake", "equipped"), OracleStyle::Bombard);
        for (c, want) in [
            ("shadowcloak", vec!["SPELL_REPULSE"]),
            ("tinker", vec!["SPELL_DETONATE"]),
            ("soulorb", vec!["SPELL_MIASMA"]),
            ("warlord", vec![]),
            ("volcanics", vec!["SPELL_SALVO"]),
            ("warhorn", vec!["SPELL_LIGHTNING_BOLT"]),
            ("blackmagic-grant", vec!["SPELL_DISTORTION"]),
        ] {
            let (mut eb, mut cb) = (
                replay_oracle(&rec(c, "equipped"), OracleStyle::Bombard).0,
                replay_oracle(&rec(c, "control"), OracleStyle::Bombard).0,
            );
            assert_eq!(
                (eb.take_upgrade_scrolls(), cb.take_upgrade_scrolls()),
                (want, vec![]),
                "{c}"
            );
        }
        for (c, eq, ctrl) in [
            ("dynamite", Some("SPELL_DETONATE_2"), Some("SPELL_DETONATE")),
            ("darkaura", Some("SPELL_REPULSE_2"), Some("SPELL_REPULSE")),
            ("blackmagic", Some("SPELL_DISTORTION"), Some("SPELL_MIASMA")),
            ("salted", Some("SPELL_RAZE"), Some("SPELL_PURIFY")),
        ] {
            assert_eq!(
                (
                    replay_oracle(&rec(c, "equipped"), OracleStyle::Bombard)
                        .1
                        .scrolls()[0],
                    replay_oracle(&rec(c, "control"), OracleStyle::Bombard)
                        .1
                        .scrolls()[0]
                ),
                (eq, ctrl),
                "{c}"
            );
        }
        for (v, after1) in [("equipped", (false, 0, -1)), ("control", (true, 1, 0))] {
            let r = rec("wrecking5", v);
            let (mut p, s) = (
                party_for_fixture(&r, false, false),
                r["seed"].as_u64().unwrap(),
            );
            let mut b =
                LegendBattle::from_party(setup_for(&r), Pcg32::new(s), Pcg32::new(s), &mut p)
                    .unwrap();
            apply_presets(&mut b, &r["presets"], None);
            assert!(b.legal_actions().contains(18));
            b.step(18).unwrap();
            assert_eq!(
                (
                    b.units()[0].used,
                    b.actions(),
                    b.units()[0].move_range_bonus
                ),
                after1
            );
            if v == "equipped" {
                b.step(17).unwrap();
                assert!(b.units()[0].used && b.actions() == 1);
            }
        }
    }
}
