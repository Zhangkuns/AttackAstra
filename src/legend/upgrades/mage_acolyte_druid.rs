//! Camp upgrades owned by ACOLYTE_JOB + DRUID_JOB (36 ids).
use super::{BasicDamageCtx, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent};
use crate::legend::battle::Job;

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "RABBIT_FOOT" => ctx.add_move_range(ctx.owner, ctx.res_val(1, 1).max(0)),
        "DRYAD" => ctx.add_move_range(ctx.owner, -ctx.res_val(1, 1).max(0)),
        _ => {}
    }
}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "DRYAD" => ctx.add_skill_damage(ctx.owner, 1, ctx.damage_template(1).unwrap_or(2)),
        "REFORESTATION" => ctx.set_ignore_obstacles(ctx.owner, true),
        _ => {}
    }
}

fn soft_locks(board: &crate::Board, blocked: u32, occupied: u32) -> bool {
    if occupied == 0 {
        return false;
    }
    let mut reached = 1u32 << occupied.trailing_zeros();
    let mut pending = reached;
    while pending != 0 && (occupied & !reached) != 0 {
        let t = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let nb = board.neighbors[t] & !(blocked | reached);
        reached |= nb;
        pending |= nb;
    }
    (occupied & !reached) != 0
}

fn reforestation(ctx: &mut UpgradeCtx<'_>) -> bool {
    let count = ctx.scratch();
    ctx.set_scratch(0);
    if count <= 0 {
        return false;
    }
    let dmg = ctx
        .damage_template(1)
        .unwrap_or(1)
        .saturating_mul(count as u16);
    let ts: Vec<_> = ctx.living_astrals().into_iter().map(|i| (i, dmg)).collect();
    let hit = !ts.is_empty();
    if hit {
        ctx.damage_event(ts, false);
    }
    let (board, blocked, occupied) = (ctx.battle().board(), ctx.blocked(), ctx.occupancy());
    let (mut s0, mut s1, mut s2) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..crate::TILE_COUNT {
        if (occupied | blocked) & (1 << t) != 0 {
            continue;
        }
        match (board.neighbors[t] & !blocked).count_ones() {
            0 => s0.push(t),
            1 => s1.push(t),
            2 => s2.push(t),
            _ => {}
        }
    }
    let occ_nb = |t: usize| (board.neighbors[t] & !(blocked | occupied)).count_ones();
    s1.sort_by_key(|&t| std::cmp::Reverse(occ_nb(t)));
    s2.sort_by_key(|&t| std::cmp::Reverse(occ_nb(t)));
    let choose = |cs: &[usize]| {
        cs.iter()
            .copied()
            .find(|&t| !soft_locks(board, blocked | (1 << t), occupied))
    };
    let mut placed = false;
    for _ in 0..count {
        let next = if s0.is_empty() {
            choose(&s1).or_else(|| choose(&s2))
        } else {
            let pick = ctx.rng_bounded(s0.len());
            s0[pick..]
                .iter()
                .chain(&s0[..pick])
                .copied()
                .find(|&t| !soft_locks(board, blocked | (1 << t), occupied))
        };
        if let Some(t) = next {
            ctx.add_obstacles(1 << t);
            placed = true;
        }
    }
    placed || hit
}

fn flush_heal_batch(ctx: &mut UpgradeCtx<'_>) -> bool {
    let count = ctx.scratch() & 0xffff;
    if count == 0 {
        return false;
    }
    ctx.set_scratch(0);
    match ctx.id() {
        "VIPER_BITE" => {
            let amt = ctx.damage_template(1).unwrap_or(1);
            let mut hit = false;
            for _ in 0..count {
                let ts: Vec<_> = ctx
                    .highest_health_astrals()
                    .into_iter()
                    .map(|i| (i, amt))
                    .collect();
                if ts.is_empty() {
                    break;
                }
                ctx.damage_event(ts, false);
                hit = true;
            }
            hit
        }
        "PORCUPINE_QUILL" => {
            let (m, step) = ctx.mod_or(1, Modifier::Revenge);
            ctx.add_modifier(ctx.owner, m, step.saturating_mul(count as i16));
            true
        }
        "BLACK_ROSE" => {
            let orig = usize::from(ctx.unit(ctx.owner).tile());
            let (mut far, mut cands) = (0u8, Vec::new());
            for i in ctx.living_astrals() {
                let d = ctx.battle().board().distance[orig][usize::from(ctx.unit(i).tile())];
                if d > far {
                    far = d;
                    cands.clear();
                }
                if d == far {
                    cands.push(i);
                }
            }
            let Some(v) = ctx.random_of(&cands) else {
                return false;
            };
            ctx.steal_health(
                v,
                ctx.health_template(1)
                    .unwrap_or(1)
                    .saturating_mul(count as u16),
            );
            true
        }
        _ => false,
    }
}

fn execute_with_rebirth(ctx: &mut UpgradeCtx<'_>, i: usize) -> bool {
    let had = i < PARTY_SIZE && ctx.unit(i).has_rebirth();
    ctx.execute(i);
    if had && ctx.unit(i).health() == 0 {
        let u = ctx.unit_mut(i);
        u.health = u.max_health;
        u.rebirth = false;
        let _ = ctx.allow_move_again(i);
    }
    true
}

fn flush_cortege(ctx: &mut UpgradeCtx<'_>) -> bool {
    let ok = ctx.scratch();
    ctx.set_scratch(0);
    ok >= i32::from(ctx.res_val(1, 3))
        && ctx.unit(ctx.owner).used()
        && ctx.allow_move_again(ctx.owner)
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if matches!(
        event,
        UpgradeEvent::BattleStart | UpgradeEvent::TurnStart | UpgradeEvent::TurnEnd
    ) {
        ctx.set_scratch(0);
    }
    match (ctx.id(), event) {
        ("MAUSOLEUM_TORCH", UpgradeEvent::TurnStart) => {
            if !(0..PARTY_SIZE).all(|i| ctx.unit(i).health() != 0)
                || (0..PARTY_SIZE).any(|i| ctx.unit(i).has_rebirth())
            {
                return false;
            }
            let lo = (0..PARTY_SIZE)
                .map(|i| ctx.unit(i).health())
                .min()
                .unwrap_or(0);
            let tied: Vec<_> = (0..PARTY_SIZE)
                .filter(|&i| ctx.unit(i).health() == lo)
                .collect();
            let t = ctx.random_of(&tied).unwrap();
            ctx.add_modifier(t, Modifier::Rebirth, ctx.mod_val(1, 1));
            true
        }
        ("FASTING", UpgradeEvent::TurnStart) => {
            ctx.damage_piercing(ctx.owner, ctx.damage_template(1).unwrap_or(1));
            ctx.channel_soul(ctx.health_template(1).unwrap_or(1));
            true
        }
        ("ASH_KEY", UpgradeEvent::TurnEnd) => ctx.living_job(Job::SoulMinion).is_some_and(|s| {
            ctx.execute(s);
            true
        }),
        ("CONGREGATION", UpgradeEvent::TurnEnd) => {
            ctx.turn() == 1
                && ctx.adjacent_units(ctx.owner).len() >= 2
                && ctx.gain_scroll_if_room("SPELL_EVOKE")
        }
        ("SERVITUDE", UpgradeEvent::TurnEnd) => {
            let hp = ctx.unit(ctx.owner).health();
            if (0..PARTY_SIZE).any(|i| i != ctx.owner && ctx.unit(i).health() < hp) {
                return false;
            }
            if ctx.level() >= 5 {
                return ctx.gain_scroll_if_room("SPELL_PENANCE");
            }
            ctx.add_extra_xp(ctx.res_val(1, 10).max(0) as u32);
            true
        }
        ("PYROKINESIS", UpgradeEvent::EnemySpawn { unit })
            if ctx.depth() == 1 && ctx.unit(*unit).job() == Job::BombMinion =>
        {
            ctx.add_modifier(*unit, Modifier::Rebirth, ctx.mod_val(1, 1));
            true
        }
        ("OATHBOUND", UpgradeEvent::EnemySpawn { unit })
            if ctx.depth() == 1 && ctx.unit(*unit).job() == Job::SoulMinion =>
        {
            ctx.channel_soul(ctx.health_template(1).unwrap_or(2));
            true
        }
        ("FERTILIZER", UpgradeEvent::Death { unit, .. }) => {
            let u = ctx.unit(*unit);
            if u.health() != 0 || !u.job().is_astral() {
                return false;
            }
            let nb = ctx.adjacent_mask(*unit);
            let adj_druid =
                ctx.unit(ctx.owner).health() != 0 && nb & (1 << ctx.unit(ctx.owner).tile()) != 0;
            let adj_astral = ctx.units().iter().enumerate().any(|(i, o)| {
                i >= PARTY_SIZE
                    && i != *unit
                    && o.health() != 0
                    && o.job().is_astral()
                    && nb & (1 << o.tile()) != 0
            });
            (adj_druid || adj_astral) && ctx.gain_scroll_if_room("SPELL_REGENERATE")
        }
        (
            "CORNUCOPIA",
            UpgradeEvent::ModifierChange {
                unit,
                modifier,
                value,
                ..
            },
        ) if *unit == ctx.owner && *value > 0 && ctx.depth() <= 2 && modifier.is_buff() => {
            let others: Vec<_> = ctx.living_champions().filter(|&i| i != ctx.owner).collect();
            ctx.random_of(&others).is_some_and(|t| {
                ctx.add_modifier(t, *modifier, *value);
                true
            })
        }
        ("REFORESTATION", UpgradeEvent::ObstacleDestruction { tiles }) => {
            if ctx.depth() == 1 && *tiles != 0 {
                ctx.add_scratch(1);
            }
            false
        }
        ("CORTEGE", UpgradeEvent::Death { unit, overkill, .. }) => {
            if ctx.unit(*unit).job() == Job::SoulMinion {
                ctx.set_scratch(i32::from(*overkill));
            }
            false
        }
        (
            "VIPER_BITE" | "PORCUPINE_QUILL" | "BLACK_ROSE",
            UpgradeEvent::Heal { target, amount },
        ) => {
            if *target < PARTY_SIZE
                && *amount != 0
                && ctx.depth() == 1
                && !(ctx.id() == "BLACK_ROSE" && *target == ctx.owner)
            {
                let s = ctx.scratch();
                ctx.set_scratch(
                    ((s & 0xffff) + 1) | ((((s >> 16) & 0xffff) + i32::from(*amount)) << 16),
                );
            }
            false
        }
        (
            "VIPER_BITE" | "PORCUPINE_QUILL" | "BLACK_ROSE",
            UpgradeEvent::SpellCast { .. } | UpgradeEvent::SkillExecution { .. },
        ) => flush_heal_batch(ctx),
        ("GREEN_THUMB" | "SPRING_FORTH", UpgradeEvent::HealBatch { heals }) => {
            let total: u16 = heals
                .iter()
                .filter(|(t, _)| *t < PARTY_SIZE)
                .map(|(_, a)| *a)
                .sum();
            if total < ctx.health_template(1).unwrap_or(5) {
                return false;
            }
            if ctx.id() == "GREEN_THUMB" {
                if ctx.scroll_slots_free() == 0 {
                    return false;
                }
                ctx.gain_random_scroll(3);
                true
            } else {
                ctx.allow_move_again(ctx.owner)
            }
        }
        ("OFFERING", UpgradeEvent::UnitExecution { .. }) => {
            ctx.channel_soul(ctx.health_template(1).unwrap_or(1));
            true
        }
        ("DEMAGOGUE", UpgradeEvent::SkillExecution { friendly_fire, .. })
            if !friendly_fire.is_empty() =>
        {
            ctx.channel_soul(ctx.health_template(1).unwrap_or(1));
            true
        }
        ("NECRONOMICON", UpgradeEvent::SpellCast { spell, .. })
            if ctx.spell_power(spell) >= 3 && ctx.living_job(Job::SoulMinion).is_none() =>
        {
            ctx.channel_soul(ctx.health_template(1).unwrap_or(2));
            true
        }
        ("CORTEGE", UpgradeEvent::SpellCast { .. }) => flush_cortege(ctx),
        ("CORTEGE", UpgradeEvent::SkillExecution { actor, .. })
            if *actor < PARTY_SIZE && ctx.unit(*actor).health() != 0 =>
        {
            flush_cortege(ctx)
        }
        (
            "BUTTERFLY_WING",
            UpgradeEvent::SkillExecution {
                actor,
                dealt_damage,
                ..
            },
        ) if *actor < PARTY_SIZE && ctx.unit(*actor).health() != 0 => {
            let first = ctx.once_this_turn(*actor as u8);
            first && !*dealt_damage && ctx.allow_move_again(*actor)
        }
        ("ROOT_OF_THE_FIRST", UpgradeEvent::SkillExecution { actor, .. })
            if *actor < PARTY_SIZE
                && ctx.unit(*actor).health() != 0
                && ctx.turn() >= 3
                && ctx.once_this_turn(3) =>
        {
            ctx.allow_move_again(*actor)
        }
        ("REFORESTATION", UpgradeEvent::SkillExecution { .. } | UpgradeEvent::SpellCast { .. }) => {
            reforestation(ctx)
        }
        (
            "CANONIZE",
            UpgradeEvent::SkillExecution {
                actor, dead_units, ..
            },
        ) if *actor < PARTY_SIZE
            && ctx.unit(*actor).health() != 0
            && ctx.unit(*actor).has_rebirth()
            && dead_units.iter().any(|&i| ctx.unit(i).job().is_astral()) =>
        {
            execute_with_rebirth(ctx, *actor)
        }
        (
            "IMMOLATE",
            UpgradeEvent::SkillExecution {
                actor, dead_units, ..
            },
        ) if *actor < PARTY_SIZE
            && ctx.unit(*actor).health() != 0
            && dead_units
                .iter()
                .any(|&i| ctx.unit(i).job() == Job::SoulMinion) =>
        {
            execute_with_rebirth(ctx, *actor)
        }
        (
            "PEST_CONTROL",
            UpgradeEvent::SkillExecution {
                actor, dead_units, ..
            },
        ) if *actor < PARTY_SIZE => {
            let kills = dead_units
                .iter()
                .filter(|&&i| ctx.unit(i).job().is_astral())
                .count() as u16;
            if kills == 0 {
                return false;
            }
            ctx.heal(
                *actor,
                ctx.health_template(1).unwrap_or(3).saturating_mul(kills),
            );
            true
        }
        (
            "SILVER_TONGUE",
            UpgradeEvent::SkillExecution {
                actor,
                friendly_fire,
                ..
            },
        ) => {
            let v = ctx.mod_val(1, 1);
            let ts: Vec<_> = friendly_fire
                .iter()
                .copied()
                .filter(|&i| i != *actor && ctx.unit(i).health() != 0)
                .collect();
            for &i in &ts {
                ctx.add_modifier(i, Modifier::Protect, v);
            }
            !ts.is_empty()
        }
        ("WITHER", UpgradeEvent::SkillExecution { actor, moved, .. }) if *actor == ctx.owner => {
            let amt = ctx.damage_template(1).unwrap_or(2);
            let ts: Vec<_> = moved
                .iter()
                .copied()
                .filter(|&i| i >= PARTY_SIZE && ctx.unit(i).health() != 0)
                .map(|i| (i, amt))
                .collect();
            !ts.is_empty() && {
                ctx.damage_event(ts, false);
                true
            }
        }
        ("TOAD_SKIN", UpgradeEvent::SkillExecution { actor, moved, .. }) if *actor == ctx.owner => {
            let v = ctx.mod_val(1, 1);
            let ts: Vec<_> = moved
                .iter()
                .copied()
                .filter(|&i| {
                    i >= PARTY_SIZE && ctx.unit(i).health() != 0 && ctx.unit(i).job().is_astral()
                })
                .collect();
            for &i in &ts {
                ctx.add_modifier(i, Modifier::Mark, v);
            }
            !ts.is_empty()
        }
        ("SPARROW_SONG", UpgradeEvent::SkillExecution { actor, moved, .. })
            if *actor == ctx.owner =>
        {
            let n = moved
                .iter()
                .filter(|&&i| i < PARTY_SIZE && i != *actor && ctx.unit(i).health() != 0)
                .count() as u16;
            if n == 0 {
                return false;
            }
            let amt = ctx.health_template(1).unwrap_or(1).saturating_mul(n);
            for i in ctx.living_champions().collect::<Vec<_>>() {
                ctx.heal(i, amt);
            }
            true
        }
        (
            "POLLINATION",
            UpgradeEvent::SkillExecution {
                skill: SkillKind::Basic(b),
                destination,
                ..
            },
        ) if b.upgrade == Some("POLLINATION") => {
            let rays = ctx.battle().board().rays[usize::from(*destination)];
            let amt = ctx.health_template(1).unwrap_or(1);
            let ts: Vec<_> = ctx
                .living_champions()
                .filter(|&i| rays & (1 << ctx.unit(i).tile()) != 0)
                .collect();
            for &i in &ts {
                ctx.heal(i, amt);
            }
            !ts.is_empty()
        }
        _ => false,
    }
}

pub(super) fn intercept(
    _ctx: &mut UpgradeCtx<'_>,
    _event: &UpgradeEvent,
    _amount: &mut u16,
) -> bool {
    false
}

pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("POLLINATION") => {
            for u in &ctx.battle.units()[..PARTY_SIZE] {
                if u.health != 0 && ctx.area & (1 << u.tile) != 0 {
                    ctx.damage[usize::from(u.tile)] = 0;
                }
            }
        }
        Some("SPEAKER_OF_THE_FLAME") => {
            let at = usize::from(ctx.battle.units()[ctx.actor].tile);
            for u in &ctx.battle.units()[PARTY_SIZE..] {
                if u.health != 0 && ctx.area & (1 << u.tile) != 0 {
                    ctx.damage[usize::from(u.tile)] =
                        ctx.damage[usize::from(u.tile)].saturating_add(1);
                }
            }
            ctx.damage[at] = ctx.damage[at].saturating_add(1);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::super::{SkillKind, UpgradeEvent, catalog_entry};
    use crate::legend::battle::Job;
    use crate::legend::{LegendBattle, LegendParty};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-mage_acolyte_druid-oracle.jsonl");
    fn rec(case: &str) -> Value {
        FIXTURE
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .find(|r| r["case"] == case)
            .unwrap()
    }

    fn build(r: &Value, deferred: bool) -> LegendBattle {
        let seed = r["seed"].as_u64().unwrap();
        let jobs: [&'static str; 3] =
            std::array::from_fn(|i| static_job(r["roster"][i].as_str().unwrap()));
        let mut p =
            LegendParty::new(seed, jobs, r["leader"].as_u64().unwrap() as usize, false).unwrap();
        let upgs: Vec<&str> = r["upgrades"]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_str().unwrap()).collect())
            .unwrap_or_else(|| r["upgrade"].as_str().into_iter().collect());
        for u in upgs {
            if u == "ARSENAL" {
                p.equip_for_fixture("BOMBARD_JOB", "ARSENAL");
            } else {
                p.equip_for_fixture(
                    static_job(&catalog_entry(u).unwrap().owner),
                    static_upgrade(u),
                );
            }
        }
        p.clear_summons_for_fixture();
        let setup = setup_for(r);
        if deferred {
            LegendBattle::from_party_deferred(setup, Pcg32::new(seed), Pcg32::new(seed), &mut p)
                .unwrap()
        } else {
            LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut p).unwrap()
        }
    }

    fn prep(b: &mut LegendBattle, r: &Value) {
        for (i, hp) in r["presets"].as_array().into_iter().flatten().enumerate() {
            b.units_mut()[i].health = hp.as_u64().unwrap() as u16;
        }
        for (job, hp) in r["enemy_hp"].as_object().into_iter().flatten() {
            let i = b
                .units()
                .iter()
                .position(|u| u.job_id() == job && u.health() != 0)
                .unwrap();
            b.units_mut()[i].health = hp.as_u64().unwrap() as u16;
        }
        for (job, mods) in r["preset_modifiers"].as_object().into_iter().flatten() {
            let i = b
                .units()
                .iter()
                .position(|u| u.job_id() == job && u.health() != 0)
                .unwrap();
            for (id, v) in mods.as_object().unwrap() {
                let v = v.as_i64().unwrap();
                match id.as_str() {
                    "REBIRTH" => b.units_mut()[i].rebirth = v > 0,
                    "REVENGE" => b.units_mut()[i].revenge = v.max(0) as u16,
                    o => panic!("{o}"),
                }
            }
        }
    }

    fn soul_hp(b: &LegendBattle) -> Option<u16> {
        b.units()
            .iter()
            .find(|u| u.job() == Job::SoulMinion && u.health() != 0)
            .map(|u| u.health())
    }

    #[test]
    fn acolyte_druid_batch_matches_godot_oracle() {
        for c in ["dryad", "rabbit_foot", "druid_control"] {
            let r = rec(c);
            let b = build(&r, false);
            assert_eq!(
                (
                    i64::from(b.units()[1].move_range_bonus),
                    u64::from(b.units()[1].skill_damage_1_bonus)
                ),
                (
                    r["move_bonus"].as_i64().unwrap(),
                    r["damage_1_bonus"].as_u64().unwrap()
                ),
                "{c}"
            );
        }
        for c in ["mausoleum_torch", "mausoleum_torch_control"] {
            let r = rec(c);
            let mut b = build(&r, true);
            prep(&mut b, &r);
            b.start_turn_for_fixture();
            let got: Vec<_> = (0..3)
                .filter(|&i| b.units()[i].has_rebirth())
                .map(|i| b.units()[i].job_id())
                .collect();
            assert_eq!(
                got,
                r["rebirth"].as_str().into_iter().collect::<Vec<_>>(),
                "{c}"
            );
        }
        for c in [
            "viper_bite",
            "porcupine_quill",
            "black_rose",
            "heal_control",
            "cornucopia",
        ] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            b.cast_scroll(leak(r["spell"].as_str().unwrap()));
            if let Some(hp) = r["owner_hp"].as_u64() {
                assert_eq!(b.units()[1].health(), hp as u16, "{c}");
            }
            if let Some(rv) = r["owner_revenge"].as_u64() {
                assert_eq!(u64::from(b.units()[1].revenge()), rv, "{c}");
            }
            if let Some(rv) = r["copied_revenge"].as_u64() {
                assert_eq!(
                    (0..3)
                        .filter(|&i| i != 1 && u64::from(b.units()[i].revenge()) == rv)
                        .count(),
                    1,
                    "{c}"
                );
            }
            for (j, hp) in r["astral_hp"].as_object().into_iter().flatten() {
                assert_eq!(unit_hp(&b, j), hp.as_u64().unwrap() as u16, "{c}");
            }
            for (i, hp) in r["champion_hp"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                assert_eq!(b.units()[i].health(), hp.as_u64().unwrap() as u16, "{c}");
            }
        }
        for c in [
            "wither",
            "wither_control",
            "toad_skin",
            "silver_tongue",
            "silver_tongue_control",
            "pollination",
            "pollination_control",
            "reforestation",
        ] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            let a = r["action"].as_u64().unwrap() as u16;
            assert!(b.legal_actions().contains(a), "{c}");
            b.step(a).unwrap();
            for (j, hp) in r["astral_hp"].as_object().into_iter().flatten() {
                assert_eq!(unit_hp(&b, j), hp.as_u64().unwrap() as u16, "{c}");
            }
            for (j, xy) in r["astral_tile"].as_object().into_iter().flatten() {
                let u = b
                    .units()
                    .iter()
                    .find(|u| u.job_id() == j && u.health() != 0)
                    .unwrap();
                assert_eq!(json!(b.board().coords[usize::from(u.tile())]), *xy, "{c}");
            }
            for (j, m) in r["astral_mark"].as_object().into_iter().flatten() {
                let u = b
                    .units()
                    .iter()
                    .find(|u| u.job_id() == j && u.health() != 0)
                    .unwrap();
                assert_eq!(u64::from(u.mark()), m.as_u64().unwrap(), "{c}");
            }
            if let Some(j) = r["protect"].as_str() {
                let idx = champion_index(&b, j);
                assert!(
                    b.units()[idx].has_protect()
                        && (0..3)
                            .filter(|&i| i != idx && b.units()[i].has_protect())
                            .count()
                            == 0,
                    "{c}"
                );
            } else if r.get("protect").is_some_and(Value::is_null) {
                assert!((0..3).all(|i| !b.units()[i].has_protect()), "{c}");
            }
            for (i, hp) in r["champion_hp"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                assert_eq!(b.units()[i].health(), hp.as_u64().unwrap() as u16, "{c}");
            }
            if let Some(bl) = r["blocked"].as_u64() {
                assert_eq!(u64::from(b.blocked_tiles()), bl, "{c}");
            }
        }
        // Sparrow Song
        let r = rec("sparrow_song");
        let mut b = build(&r, false);
        prep(&mut b, &r);
        let moved: Vec<_> = r["moved"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let sk = b.basic_skill(1);
        assert!(b.dispatch_upgrade_event(UpgradeEvent::SkillExecution {
            actor: 1,
            skill: SkillKind::Basic(sk),
            from_tile: 16,
            destination: 10,
            path_len: 0,
            dealt_damage: false,
            deaths: 0,
            dead_units: vec![],
            moved,
            damaged: vec![],
            astral_deaths: 0,
            minion_deaths: 0,
            friendly_fire: vec![],
            destroyed_obstacles: 0
        }));
        for (i, hp) in r["champion_hp"].as_array().unwrap().iter().enumerate() {
            assert_eq!(b.units()[i].health(), hp.as_u64().unwrap() as u16);
        }
        let mut ctrl = r.clone();
        ctrl["upgrade"] = Value::Null;
        let mut pb = build(&ctrl, false);
        prep(&mut pb, &ctrl);
        let sk = pb.basic_skill(1);
        assert!(!pb.dispatch_upgrade_event(UpgradeEvent::SkillExecution {
            actor: 1,
            skill: SkillKind::Basic(sk),
            from_tile: 16,
            destination: 10,
            path_len: 0,
            dealt_damage: false,
            deaths: 0,
            dead_units: vec![],
            moved: vec![0],
            damaged: vec![],
            astral_deaths: 0,
            minion_deaths: 0,
            friendly_fire: vec![],
            destroyed_obstacles: 0
        }));
        assert_eq!(pb.units()[1].health(), 5);
        // Congregation & Ash Key
        for c in ["congregation", "congregation_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            for a in r["actions"].as_array().unwrap() {
                b.step(a.as_u64().unwrap() as u16).unwrap();
            }
            assert_eq!(
                b.take_upgrade_scrolls(),
                r["scroll"].as_str().into_iter().collect::<Vec<_>>(),
                "{c}"
            );
        }
        for c in ["ash_key", "ash_key_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            b.cast_scroll("SPELL_EVOKE");
            assert!(soul_hp(&b).is_some());
            b.step(0).unwrap();
            assert_eq!(
                soul_hp(&b).is_some(),
                r["soul_after_end_turn"].as_bool().unwrap(),
                "{c}"
            );
        }
        // Soul channels
        for c in [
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
            let r = rec(c);
            let mut b = if r["start_turn"].as_bool() == Some(true) {
                let mut b = build(&r, true);
                prep(&mut b, &r);
                b.start_turn_for_fixture();
                b
            } else {
                build(&r, false)
            };
            prep(&mut b, &r);
            if let Some(a) = r["action"].as_u64() {
                b.step(a as u16).unwrap();
            }
            if let Some(sp) = r["spell"].as_str() {
                b.cast_scroll(leak(sp));
            }
            assert_eq!(soul_hp(&b), r["soul_hp"].as_u64().map(|v| v as u16), "{c}");
            if let Some(hp) = r["owner_hp"].as_u64() {
                assert_eq!(
                    b.units()[r["owner"].as_u64().unwrap_or(1) as usize].health(),
                    hp as u16,
                    "{c}"
                );
            }
        }
        // Move-again, Pest Control, Fertilizer, Immolate, Green Thumb, Canonize, Cortege, Pyrokinesis, Root of the First, Servitude
        for c in [
            "butterfly_wing",
            "butterfly_wing_control",
            "spring_forth",
            "spring_forth_control",
        ] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            if let Some(a) = r["action"].as_u64() {
                b.step(a as u16).unwrap();
            }
            for a in r["actions"].as_array().into_iter().flatten() {
                b.step(a.as_u64().unwrap() as u16).unwrap();
            }
            if let Some(sp) = r["spell"].as_str() {
                b.cast_scroll(leak(sp));
            }
            assert_eq!(
                b.units()[r["actor"].as_u64().unwrap() as usize].used(),
                r["used"].as_bool().unwrap(),
                "{c}"
            );
        }
        for c in ["pest_control", "pest_control_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            b.step(r["action"].as_u64().unwrap() as u16).unwrap();
            assert_eq!(
                b.units()[r["actor"].as_u64().unwrap() as usize].health(),
                r["owner_hp"].as_u64().unwrap() as u16,
                "{c}"
            );
        }
        for c in ["fertilizer", "fertilizer_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            b.step(53).unwrap();
            b.cast_scroll("SPELL_DISTORTION");
            assert_eq!(
                b.take_upgrade_scrolls(),
                r["scroll"].as_str().into_iter().collect::<Vec<_>>(),
                "{c}"
            );
        }
        for c in ["immolate", "immolate_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            b.cast_scroll("SPELL_EVOKE");
            assert_eq!(soul_hp(&b), Some(2));
            b.step(83).unwrap();
            assert_eq!(
                unit_hp(&b, "GLADIATOR_JOB") == 0,
                r["executed"].is_string(),
                "{c}"
            );
        }
        for c in ["green_thumb", "green_thumb_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            b.cast_scroll("SPELL_DISTORTION");
            assert_eq!(
                b.take_random_scroll_requests(),
                r["scroll_request"]
                    .as_u64()
                    .map(|v| v as u8)
                    .into_iter()
                    .collect::<Vec<_>>(),
                "{c}"
            );
        }
        for c in ["canonize", "canonize_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            b.step(r["action"].as_u64().unwrap() as u16).unwrap();
            let u = b.units()[r["actor"].as_u64().unwrap() as usize];
            assert_eq!(
                (
                    u.health(),
                    u.has_rebirth(),
                    u.used(),
                    unit_hp(&b, "MANTICORE_JOB")
                ),
                (
                    r["hp_after"].as_u64().unwrap() as u16,
                    r["rebirth_after"].as_bool().unwrap(),
                    r["used_after"].as_bool().unwrap(),
                    0
                ),
                "{c}"
            );
        }
        for c in ["cortege", "cortege_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            b.cast_scroll(leak(r["spell"].as_str().unwrap()));
            for a in r["actions"].as_array().unwrap() {
                b.step(a.as_u64().unwrap() as u16).unwrap();
            }
            b.upgrade_add_summon(
                r["summon_owner"].as_u64().unwrap() as usize,
                leak(r["summon"].as_str().unwrap()),
            );
            b.cast_summon(r["summon_action"].as_u64().unwrap() as u16)
                .unwrap();
            assert_eq!(
                (
                    soul_hp(&b),
                    b.units()[r["actor"].as_u64().unwrap() as usize].used()
                ),
                (None, r["used_after"].as_bool().unwrap()),
                "{c}"
            );
        }
        for c in ["pyrokinesis", "pyrokinesis_control"] {
            let r = rec(c);
            let b = build(&r, false);
            let bombs: Vec<_> = b
                .units()
                .iter()
                .filter(|u| u.job() == Job::BombMinion)
                .collect();
            assert_eq!(
                (bombs.len(), bombs[0].has_rebirth()),
                (1, r["bomb_rebirth"].as_bool().unwrap()),
                "{c}"
            );
        }
        for c in ["root_of_the_first", "root_of_the_first_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            for a in r["actions"].as_array().unwrap() {
                b.step(a.as_u64().unwrap() as u16).unwrap();
            }
            assert_eq!(
                (
                    b.turn(),
                    b.units()[r["actor"].as_u64().unwrap() as usize].used()
                ),
                (3, r["used_after"].as_bool().unwrap()),
                "{c}"
            );
        }
        for c in ["servitude", "servitude_control"] {
            let r = rec(c);
            let mut b = build(&r, false);
            prep(&mut b, &r);
            b.step(r["action"].as_u64().unwrap() as u16).unwrap();
            assert_eq!(
                u64::from(b.observation_counters()[1] as u16),
                r["extra_xp"].as_u64().unwrap(),
                "{c}"
            );
        }
    }
}
