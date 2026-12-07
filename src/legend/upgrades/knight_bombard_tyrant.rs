//! Camp upgrades owned by BOMBARD and TYRANT (36 ids).
use super::{
    BasicDamageCtx, DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent,
};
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

fn steal_amount(ctx: &UpgradeCtx<'_>, slot: usize) -> u16 {
    let base = ctx.health_template(slot).unwrap_or(0);
    let bonus = if ctx.has_upgrade("TOTAL_WAR") {
        super::catalog_entry("TOTAL_WAR").map_or(0, |d| d.health(slot).unwrap_or(0))
    } else {
        0
    };
    base.saturating_add(bonus)
}

fn steal_many(ctx: &mut UpgradeCtx<'_>, targets: Vec<usize>) -> bool {
    if targets.is_empty() {
        return false;
    }
    let amt = steal_amount(ctx, 1);
    let mut stolen = 0;
    for t in targets {
        stolen += ctx.steal_health(t, amt);
    }
    stolen != 0 || amt == 0
}

fn empty_center_tiles(ctx: &mut UpgradeCtx<'_>, count: usize) -> Vec<u8> {
    let center = ctx.center_tile();
    let mut cands: Vec<(u8, u8)> = ctx
        .empty_tiles()
        .into_iter()
        .map(|t| (ctx.battle().board().distance[center][usize::from(t)], t))
        .collect();
    cands.sort_by_key(|&(d, t)| (d, t));
    let mut out = Vec::new();
    while out.len() < count && !cands.is_empty() {
        let ring = cands[0].0;
        let len = cands.iter().take_while(|(d, _)| *d == ring).count();
        let pick = ctx.rng_bounded(len);
        out.push(cands.remove(pick).1);
    }
    out
}

fn spawn_center_bombs(ctx: &mut UpgradeCtx<'_>, count: usize) -> bool {
    let tiles = empty_center_tiles(ctx, count);
    for &t in &tiles {
        ctx.spawn_minion(Job::BombMinion, t, 2);
    }
    !tiles.is_empty()
}

fn spawn_edge_obstacles(ctx: &mut UpgradeCtx<'_>, count: usize) -> usize {
    let (blocked, occ) = (ctx.blocked(), ctx.occupancy());
    let mut cands: Vec<(u32, u32, u8)> = ctx
        .empty_tiles()
        .into_iter()
        .filter_map(|t| {
            let nb = ctx.battle().board().neighbors[usize::from(t)];
            let open = (nb & !blocked).count_ones();
            (open < 4).then(|| (open, u32::MAX - (nb & !blocked & !occ).count_ones(), t))
        })
        .collect();
    cands.sort_unstable();
    let mut mask = 0u32;
    let mut n = 0;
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

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    if ctx.id() == "HEAVYWEIGHT" {
        ctx.add_max_health(ctx.owner, ctx.health_template(1).unwrap_or(0) as i16);
    }
}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "HEAVYWEIGHT" => ctx.set_ignore_obstacles(ctx.owner, true),
        "MUNITIONS_CACHE" | "SHORT_FUSE" => {
            ctx.add_bomb_damage(ctx.damage_template(1).unwrap_or(0));
            if ctx.id() == "SHORT_FUSE" {
                ctx.enable_execute_death_responses();
            }
        }
        "SABOTAGE" => ctx.enable_execute_death_responses(),
        _ => {}
    }
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if matches!(event, UpgradeEvent::BattleStart) {
        if matches!(ctx.id(), "QUIETUS" | "SOUL_ORB" | "ANCIENT_CONDUIT") {
            ctx.set_scratch(0);
        }
        if ctx.id() == "BLACK_MAGIC" {
            ctx.set_scratch(4 - ctx.scroll_slots_free() as i32);
        }
    }
    match (ctx.id(), event) {
        ("HEAVYWEIGHT", UpgradeEvent::BattleStart) => {
            let n = ctx.res_val(1, 0).max(0) as usize;
            n != 0 && spawn_edge_obstacles(ctx, n) != 0
        }
        ("SABOTAGE", UpgradeEvent::MinionWave { spawned }) => {
            let Some(i) = ctx.random_of(spawned) else {
                return false;
            };
            ctx.execute(i);
            true
        }
        ("BLACK_MAGIC", UpgradeEvent::BattleEnd { victory }) => {
            if !*victory
                || ctx.scratch() < 0
                || ctx.scratch() > 1
                || ctx.battle().outcome() as u8 != 1
            {
                return false;
            }
            ctx.gain_scroll(replaced_spell(ctx, "SPELL_DISTORTION"));
            ctx.set_scratch(-1);
            true
        }
        ("BLACK_MAGIC", UpgradeEvent::SpellCast { .. }) => {
            let left = ctx.scratch();
            if left < 0 {
                return false;
            }
            let rem = left.saturating_sub(1);
            ctx.set_scratch(rem);
            if rem != 0 || ctx.battle().outcome() as u8 != 1 {
                return false;
            }
            ctx.gain_scroll(replaced_spell(ctx, "SPELL_DISTORTION"));
            ctx.set_scratch(-1);
            true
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
            && ctx.tile_is_free(usize::from(*from_tile)) =>
        {
            ctx.spawn_minion(Job::BombMinion, *from_tile, 2);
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
                .filter(|&i| ctx.unit(i).health() != 0 && ctx.unit(i).job().is_minion())
                .collect();
            for m in mins {
                ctx.execute(m);
            }
            let obs = ctx.blocked() & ctx.adjacent_mask(ctx.owner);
            ctx.destroy_obstacles(obs) != 0 || !moved.is_empty()
        }
        (
            "WRECKING_BALL",
            UpgradeEvent::SkillExecution {
                actor, path_len, ..
            },
        ) if *actor == ctx.owner => {
            if *path_len < ctx.res_val(2, 0).max(0) as u8 {
                return false;
            }
            let slow = ctx.res_val(1, 0).max(0);
            if slow != 0 {
                ctx.add_move_range(ctx.owner, -slow);
            }
            ctx.allow_move_again(ctx.owner)
        }
        ("RECYCLE", UpgradeEvent::UnitExecution { unit }) => {
            let u = ctx.unit(*unit);
            if !u.job().is_minion() || u.health() != 0 || !ctx.tile_is_free(usize::from(u.tile())) {
                return false;
            }
            ctx.spawn_minion(Job::BombMinion, u.tile(), 2);
            true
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
        ) if *unit >= ENEMY && ctx.unit(*unit).job().is_astral() => {
            let tile = usize::from(ctx.unit(*unit).tile());
            let mask = (1u32 << tile) | ctx.battle().board().neighbors[tile];
            let free = mask & !(ctx.occupancy() | ctx.blocked());
            for t in crate::BitIndexes(free) {
                ctx.spawn_minion(Job::BombMinion, t as u8, 2);
            }
            free != 0
        }
        ("MUNITIONS_CACHE", UpgradeEvent::TurnStart) if ctx.turn() == 2 => {
            let n = ctx.res_val(1, 0).max(0) as usize;
            n != 0 && spawn_center_bombs(ctx, n)
        }
        ("SHORT_FUSE", UpgradeEvent::EnemySpawn { unit })
            if ctx.unit(*unit).job() == Job::BombMinion
                && ctx.unit(*unit).health() != 0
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
        ) if *target == ctx.owner && *amount != 0 && *a < ctx.units().len() => {
            let ts = ctx.adjacent_enemies(ctx.owner);
            if ts.is_empty() {
                return false;
            }
            let dmg = ctx.damage_template(1).unwrap_or(0);
            for t in ts {
                ctx.damage(t, dmg);
            }
            true
        }
        ("SELF_DESTRUCT", UpgradeEvent::Death { unit, cause, .. }) if *unit == ctx.owner => {
            let killer = match cause {
                DamageSource::Astral(i) => *i,
                DamageSource::Basic(i) | DamageSource::Summon(i) if *i >= ENEMY => *i,
                _ => return false,
            };
            if killer >= ctx.units().len() || ctx.unit(killer).health() == 0 {
                return false;
            }
            ctx.damage(killer, ctx.damage_template(1).unwrap_or(0));
            true
        }
        (
            "FIRECRACKERS",
            UpgradeEvent::Death {
                unit,
                cause: DamageSource::Bomb,
                ..
            },
        ) => {
            let u = ctx.unit(*unit);
            if !u.job().is_minion()
                || u.job() == Job::BombMinion
                || u.health() != 0
                || !ctx.tile_is_free(usize::from(u.tile()))
            {
                return false;
            }
            ctx.spawn_minion(Job::BombMinion, u.tile(), 2);
            true
        }
        (
            "TRACER",
            UpgradeEvent::Damage {
                target,
                amount,
                cause: DamageSource::Bomb,
                ..
            },
        ) if *amount != 0
            && ctx.unit(*target).health() != 0
            && ctx.unit(*target).job().is_astral() =>
        {
            ctx.add_modifier(*target, Modifier::Mark, ctx.mod_val(1, 0));
            true
        }
        ("CONQUERORS_HELM", UpgradeEvent::TurnEnd) => {
            let ts = ctx.adjacent_units(ctx.owner);
            steal_many(ctx, ts)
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
            if ts.is_empty() {
                return false;
            }
            let amt = steal_amount(ctx, 1);
            let mut stolen = 0;
            for t in ts {
                stolen += ctx.steal_health(t, amt);
            }
            stolen != 0
        }
        ("BLASPHEMY", UpgradeEvent::Death { unit, .. })
            if ctx.unit(*unit).job() == Job::SoulMinion && ctx.unit(*unit).health() == 0 =>
        {
            ctx.heal(ctx.owner, ctx.unit(*unit).max_health()) != 0
        }
        ("PILLAGE", UpgradeEvent::Death { unit, .. })
            if *unit >= ENEMY && ctx.unit(*unit).job().is_astral() =>
        {
            let area = ctx.adjacent_mask(*unit);
            let ts = ctx.adjacent_astrals(*unit);
            let obs = ctx.blocked() & area;
            if ts.is_empty() && obs == 0 {
                return false;
            }
            if obs != 0 {
                ctx.destroy_obstacles(obs);
            }
            let amt = steal_amount(ctx, 1);
            for t in ts {
                ctx.steal_health(t, amt);
            }
            true
        }
        ("QUIETUS", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            deaths
                .iter()
                .filter(|&&u| ctx.unit(u).job().is_minion())
                .count()
                >= 2
                && {
                    let ts = ctx.living_astrals();
                    steal_many(ctx, ts)
                }
        }
        (
            "QUIETUS",
            UpgradeEvent::Death {
                unit,
                cause: DamageSource::Scroll(_) | DamageSource::Bomb,
                ..
            },
        ) if ctx.unit(*unit).job().is_minion() => {
            ctx.add_scratch(1);
            false
        }
        ("QUIETUS", UpgradeEvent::SpellCast { .. }) => {
            let n = ctx.scratch();
            ctx.set_scratch(0);
            n >= 2 && {
                let ts = ctx.living_astrals();
                steal_many(ctx, ts)
            }
        }
        ("SOUL_ORB", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            deaths
                .iter()
                .filter(|&&u| u >= ENEMY && ctx.unit(u).job().is_astral())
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
        ) if *unit >= ENEMY && ctx.unit(*unit).job().is_astral() => {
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
                .filter(|&i| {
                    i >= ENEMY && ctx.unit(i).health() != 0 && ctx.unit(i).job().is_astral()
                })
                .collect();
            if ts.is_empty() {
                return false;
            }
            let amt = steal_amount(ctx, 1);
            let mut stolen = 0;
            for t in ts {
                stolen += ctx.steal_health(t, amt);
            }
            stolen != 0
        }
        ("WARLORD_BANNER", UpgradeEvent::Death { unit, overkill, .. })
            if *unit >= ENEMY
                && ctx.unit(*unit).job().is_astral()
                && *overkill != 0
                && *overkill >= ctx.res_val(1, 0).max(0) as u16 =>
        {
            let spell = replaced_spell(ctx, "SPELL_QUELL");
            if ctx.battle().can_cast_scroll(spell) {
                ctx.cast_scroll_now(spell);
                true
            } else {
                ctx.gain_scroll_if_room(spell)
            }
        }
        ("SHADOWCLOAK", UpgradeEvent::TurnEnd) if !ctx.adjacent_astrals(ctx.owner).is_empty() => {
            ctx.gain_scroll_if_room(replaced_spell(ctx, "SPELL_REPULSE"))
        }
        ("SIEGE_WAGON", UpgradeEvent::TurnEnd) => {
            let oh = ctx.unit(ctx.owner).health();
            let cands: Vec<_> = ctx
                .living_astrals()
                .into_iter()
                .filter(|&i| ctx.unit(i).health() < oh)
                .collect();
            let Some(t) = ctx.random_of(&cands) else {
                return false;
            };
            ctx.damage(t, ctx.damage_template(1).unwrap_or(0));
            true
        }
        ("VOLCANICS", UpgradeEvent::TurnEnd) => {
            let area = ctx
                .living_champions()
                .fold(0u32, |m, c| m | ctx.adjacent_mask(c));
            let obs = area & ctx.blocked();
            if obs == 0 {
                return false;
            }
            if ctx.destroy_obstacles(obs) >= ctx.res_val(1, 0).max(0) as u32 {
                ctx.gain_scroll_if_room(replaced_spell(ctx, "SPELL_SALVO"));
            }
            true
        }
        ("WARHORN", UpgradeEvent::SpellCast { spell, .. })
            if ctx.action_count() == 0 && ctx.once_this_turn(0) =>
        {
            let amt = ctx.damage_template(1).unwrap_or(0);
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
            if !matches!(skill, SkillKind::Summon(_)) || amt <= 0 {
                return false;
            }
            let amt = amt.min(i32::from(u16::MAX)) as u16;
            for t in ctx.living_astrals() {
                ctx.damage(t, amt);
            }
            ctx.battle_mut().check_outcome();
            true
        }
        ("QUIETUS" | "SOUL_ORB" | "ANCIENT_CONDUIT", UpgradeEvent::TurnStart)
        | ("QUIETUS" | "SOUL_ORB", UpgradeEvent::SkillExecution { .. }) => {
            ctx.set_scratch(0);
            false
        }
        _ => false,
    }
}

pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("OPTIMIZE") => {
            let blocked = ctx.battle.blocked_tiles();
            for tile in 0..crate::TILE_COUNT {
                if ctx.damage[tile] != 0 {
                    ctx.damage[tile] = ctx.damage[tile].saturating_add(
                        (blocked & ctx.battle.board().neighbors[tile]).count_ones() as u16,
                    );
                }
            }
        }
        Some("USURPER") => {
            ctx.piercing = true;
            let ah = ctx.battle.units()[ctx.actor].health;
            for u in ctx.battle.units() {
                if u.health > ah && ctx.damage[usize::from(u.tile)] != 0 {
                    ctx.damage[usize::from(u.tile)] =
                        ctx.damage[usize::from(u.tile)].saturating_add(2);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, _amount: &mut u16) -> bool {
    if ctx.id() == "PERFECT_BLACK"
        && matches!(
            event,
            UpgradeEvent::Damage {
                cause: DamageSource::Scroll(_),
                ..
            }
        )
    {
        ctx.request_piercing(true);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use crate::legend::{LegendBattle, LegendParty};
    use crate::rng::Pcg32;
    use serde_json::Value;

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-knight_bombard_tyrant-oracle.jsonl");
    fn rec(case: &str, v: &str) -> Value {
        find_record(FIXTURE, case, v)
    }
    fn build(r: &Value) -> (LegendBattle, LegendParty) {
        let mut p = party_for_fixture(r, false, false);
        let s = r["seed"].as_u64().unwrap();
        let mut b =
            LegendBattle::from_party(setup_for(r), Pcg32::new(s), Pcg32::new(s), &mut p).unwrap();
        apply_presets(&mut b, &r["presets"], None);
        (b, p)
    }
    fn perform(r: &Value, b: &mut LegendBattle, p: &mut LegendParty, a: u16) {
        match a {
            216..=219 => {
                b.cast_scroll(leak(r["inventory"][usize::from(a - 216)].as_str().unwrap()));
            }
            220.. => p.cast_battle_summon(b, a).unwrap(),
            _ => b.step(a).unwrap(),
        }
    }
    fn replay(r: &Value) -> (LegendBattle, LegendParty) {
        let (mut b, mut p) = build(r);
        let fs = r["frames"].as_array().unwrap();
        assert_oracle_frame(r, &b, &fs[0], OracleStyle::Bombard);
        for f in &fs[1..] {
            let exp: Vec<u16> = f["legal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u16)
                .filter(|&a| a < 216)
                .collect();
            assert_eq!(
                b.legal_actions().iter().collect::<Vec<_>>(),
                exp,
                "{}/{} f{}",
                r["case"],
                r["variant"],
                f["index"]
            );
            perform(r, &mut b, &mut p, f["action"].as_u64().unwrap() as u16);
            assert_oracle_frame(r, &b, f, OracleStyle::Bombard);
        }
        (b, p)
    }
    #[test]
    fn bombard_tyrant_batch_matches_godot_oracle() {
        for c in [
            "opt",
            "heavy",
            "sabotage",
            "conquerors",
            "siege",
            "reverb",
            "landmines",
            "quake-swap",
            "pillage2",
            "blasphemy2",
            "munitions",
            "firestarter",
            "impact",
            "tax",
            "quietus",
            "usurper-bonus",
            "usurper-protect",
            "pillage",
            "selfdestruct",
            "ancient6",
            "perfectblack2",
            "shortfuse",
            "recycle",
            "totalwar",
            "bombdefense",
            "firecrackers",
            "tracer",
            "noxsteel-baton",
        ] {
            replay(&rec(c, "equipped"));
            replay(&rec(c, "control"));
        }
        replay(&rec("quake", "equipped"));
        for (c, want) in [
            ("shadowcloak", vec!["SPELL_REPULSE"]),
            ("tinker", vec!["SPELL_DETONATE"]),
            ("soulorb", vec!["SPELL_MIASMA"]),
            ("warlord", vec![]),
            ("volcanics", vec!["SPELL_SALVO"]),
            ("warhorn", vec!["SPELL_LIGHTNING_BOLT"]),
            ("blackmagic-grant", vec!["SPELL_DISTORTION"]),
        ] {
            let (mut eb, _) = replay(&rec(c, "equipped"));
            let (mut cb, _) = replay(&rec(c, "control"));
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
                    replay(&rec(c, "equipped")).1.scrolls()[0],
                    replay(&rec(c, "control")).1.scrolls()[0]
                ),
                (eq, ctrl),
                "{c}"
            );
        }
        let r = rec("wrecking5", "equipped");
        let (mut b, mut p) = build(&r);
        assert!(b.legal_actions().contains(18));
        perform(&r, &mut b, &mut p, 18);
        assert!(!b.units()[0].used() && b.actions() == 0 && b.units()[0].move_range_bonus() == -1);
        perform(&r, &mut b, &mut p, 17);
        assert!(b.units()[0].used() && b.actions() == 1);
        let rc = rec("wrecking5", "control");
        let (mut b, mut p) = build(&rc);
        perform(&rc, &mut b, &mut p, 18);
        assert!(b.units()[0].used() && b.actions() == 1 && b.units()[0].move_range_bonus() == 0);
    }
}
