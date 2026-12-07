//! Camp upgrades owned by GLADIATOR and ARCHITECT (36 ids).
use super::{DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent, camp};
use crate::legend::battle::Job;
use crate::legend::camp::SCROLL_SLOTS;

const ENEMY: usize = PARTY_SIZE;

fn realm_map_mod(ctx: &mut UpgradeCtx<'_>) -> bool {
    let (m, v) = if ctx.unit(ctx.owner).protect {
        ctx.mod_or(2, Modifier::Haste)
    } else {
        ctx.mod_or(1, Modifier::Protect)
    };
    ctx.add_modifier(ctx.owner, m, v);
    true
}

fn polymath_copy(ctx: &mut UpgradeCtx<'_>, changes: &[(usize, Modifier, i16)]) -> bool {
    let mut groups: Vec<(Modifier, Vec<usize>, Vec<i16>)> = Vec::new();
    for &(u, m, v) in changes {
        if v <= 0 || u >= PARTY_SIZE || u == ctx.owner || !m.is_buff() {
            continue;
        }
        match groups.iter_mut().find(|(seen, _, _)| *seen == m) {
            Some((_, ts, vs)) => {
                if !ts.contains(&u) {
                    ts.push(u);
                }
                vs.push(v);
            }
            None => groups.push((m, vec![u], vec![v])),
        }
    }
    let mut copied = false;
    for (m, ts, vs) in groups {
        if ts.len() == 1 {
            for v in vs {
                ctx.add_modifier(ctx.owner, m, v);
                copied = true;
            }
        }
    }
    copied
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id, event) {
        ("AGAINST_THE_ODDS", UpgradeEvent::TurnStart) => {
            let hp = ctx.unit(ctx.owner).health;
            let n = ctx
                .living_astrals()
                .into_iter()
                .filter(|&i| ctx.unit(i).health > hp)
                .count() as i16;
            n != 0 && {
                let (m, v) = ctx.mod_or(1, Modifier::Haste);
                ctx.add_modifier(ctx.owner, m, v * n);
                true
            }
        }
        ("COUNTER", UpgradeEvent::TurnStart) => {
            let missing =
                i16::try_from(ctx.unit(ctx.owner).max_health - ctx.unit(ctx.owner).health)
                    .unwrap_or(0);
            missing != 0 && {
                ctx.add_modifier(ctx.owner, Modifier::Revenge, missing);
                true
            }
        }
        ("RELENTLESS", UpgradeEvent::TurnStart)
            if !ctx.unit(ctx.owner).rebirth && ctx.living_champions().count() > 1 =>
        {
            let (m, v) = ctx.mod_or(1, Modifier::Rebirth);
            ctx.add_modifier(ctx.owner, m, v);
            true
        }
        ("BERSERKER_ROOT", UpgradeEvent::TurnStart) => {
            let (amt, thr) = (ctx.hp_t(1), ctx.hp_t(2));
            let ts: Vec<_> = ctx
                .living_champions()
                .filter(|&i| ctx.unit(i).health <= thr)
                .collect();
            let own = ts.contains(&ctx.owner);
            ctx.heal_each(ts, amt) && {
                if own {
                    ctx.gain_scroll_lvl(3);
                }
                true
            }
        }
        ("DRAFTING_KIT", UpgradeEvent::TurnStart) => {
            ctx.b.turn == 2
                && !ctx.b.units[ENEMY..]
                    .iter()
                    .any(|u| u.health == 0 && u.job.is_astral())
                && ctx.gain_scroll_if_room("SPELL_AGGREGATE")
        }
        ("TRAVELERS_LOG", UpgradeEvent::TurnStart) => {
            if ctx.b.units[ENEMY..]
                .iter()
                .any(|u| u.health == 0 && u.job.is_astral())
            {
                ctx.set_scratch(1);
            }
            false
        }
        ("REVISION", UpgradeEvent::TurnStart)
            if ctx.b.turn == 1 && ctx.b.scroll_inventory.iter().any(Option::is_some) =>
        {
            let (mut lo, mut cands) = (u16::MAX, Vec::new());
            for (slot, id) in ctx.b.scroll_inventory.iter().enumerate() {
                let Some(id) = id else { continue };
                if !ctx.b.can_cast_scroll(id) {
                    continue;
                }
                let pw = camp::scroll_power_static(id);
                if pw < lo {
                    lo = pw;
                    cands.clear();
                }
                if pw == lo {
                    cands.push(slot);
                }
            }
            ctx.random_of(&cands).is_some_and(|s| {
                ctx.b.scroll_cast_requests.push(s);
                true
            })
        }
        ("BATTLE_BOOTS", UpgradeEvent::TurnStart) => {
            let has_sc = ctx.b.scroll_inventory.iter().any(Option::is_some);
            !(ctx.b.turn > 1 && has_sc) && ctx.scroll_slots_free() != 0 && {
                ctx.b.on_scroll_gained("SPELL_RUSH");
                ctx.b.cast_scroll("SPELL_RUSH");
                true
            }
        }
        ("DIPLOMACY", UpgradeEvent::TurnEnd)
            if ctx.living_champions().all(|i| ctx.unit(i).protect) =>
        {
            ctx.gain_scroll_lvl(3)
        }
        ("ACROBATICS", UpgradeEvent::SkillExecution { actor, moved, .. })
            if *actor == ctx.owner =>
        {
            let (amt, ts): (_, Vec<_>) = (
                ctx.hp_t(1),
                moved
                    .iter()
                    .copied()
                    .filter(|&i| {
                        i >= ENEMY && ctx.unit(i).health != 0 && !ctx.unit(i).job.is_minion()
                    })
                    .collect(),
            );
            !ts.is_empty() && {
                for i in ts {
                    ctx.b.upgrade_steal_health(i, amt, ctx.owner);
                }
                true
            }
        }
        ("ADRENALINE", UpgradeEvent::SkillExecution { actor, .. })
            if *actor == ctx.owner
                && ctx.unit(ctx.owner).health <= ctx.hp_t(1)
                && ctx.once_this_turn(0) =>
        {
            ctx.allow_move_again(ctx.owner)
        }
        ("BATON_PASS", UpgradeEvent::SkillExecution { actor, .. }) if *actor == ctx.owner => {
            let ((m, v), ts): (_, Vec<_>) = (
                ctx.mod_or(1, Modifier::Haste),
                ctx.living_champions().filter(|&i| i != ctx.owner).collect(),
            );
            ctx.mod_each(ts, m, v)
        }
        (
            "FIST_WRAPS",
            UpgradeEvent::SkillExecution {
                actor,
                destroyed_obstacles,
                ..
            },
        ) if *actor == ctx.owner && *destroyed_obstacles != 0 => {
            let v = ctx.res_val(1, 0);
            v != 0 && {
                ctx.add_modifier(ctx.owner, Modifier::SpeedUp, v);
                true
            }
        }
        (
            "CALISTHENICS",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Basic(b),
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner && b.upgrade == Some("CALISTHENICS") && *astral_deaths > 0 => {
            let v = ctx.res_val(1, 0);
            v != 0 && {
                ctx.add_modifier(
                    ctx.owner,
                    Modifier::SpeedUp,
                    v * i16::try_from(*astral_deaths).unwrap_or(1),
                );
                true
            }
        }
        (
            "SPHERECRAFT",
            UpgradeEvent::SkillExecution {
                skill: SkillKind::Summon(_),
                astral_deaths,
                ..
            },
        ) if *astral_deaths > 0 => {
            let v = ctx.res_val(1, 0);
            v != 0 && {
                ctx.add_modifier(
                    ctx.owner,
                    Modifier::SpeedUp,
                    v * i16::try_from(*astral_deaths).unwrap_or(1),
                );
                true
            }
        }
        (
            "SCRAPPY",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner && *astral_deaths > 0 && ctx.scroll_slots_free() != 0 => {
            let lv = if ctx.unit(ctx.owner).health <= ctx.hp_t(1) {
                3
            } else {
                1
            };
            for _ in 0..*astral_deaths {
                ctx.b.upgrade_scroll_levels.push(lv);
            }
            true
        }
        (
            "SHOCKWAVE",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner => (0..*astral_deaths).fold(false, |g, _| {
            g | ctx.gain_scroll_if_room("SPELL_EARTHQUAKE")
        }),
        ("SILVER_COMPASS", UpgradeEvent::SkillExecution { actor, .. })
            if *actor != ctx.owner
                && ctx.once_this_turn(0)
                && ctx.unit(ctx.owner).health != 0
                && ctx.unit(*actor).health != 0 =>
        {
            let (ot, at) = (ctx.unit(ctx.owner).tile, ctx.unit(*actor).tile);
            ctx.b.units[ctx.owner].tile = at;
            ctx.b.units[*actor].tile = ot;
            let (m, v) = ctx.mod_or(1, Modifier::Haste);
            ctx.add_modifier(ctx.owner, m, v);
            true
        }
        ("REALM_MAP", UpgradeEvent::SpellCast { damaged, .. }) => {
            damaged
                .iter()
                .filter(|&&i| ctx.unit(i).health == 0 && ctx.unit(i).job.is_minion())
                .count()
                >= 2
                && realm_map_mod(ctx)
        }
        ("REALM_MAP", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            deaths
                .iter()
                .filter(|&&i| i < ctx.b.units.len() && ctx.unit(i).job.is_minion())
                .count()
                >= 2
                && realm_map_mod(ctx)
        }
        ("WEATHERVANE", UpgradeEvent::SpellCast { .. })
            if ctx.scroll_slots_free() >= SCROLL_SLOTS - 1 && ctx.once_this_turn(0) =>
        {
            ctx.b.upgrade_scroll_levels.push(1);
            true
        }
        ("ABACUS" | "SKEPTICISM", UpgradeEvent::SpellGain { .. }) => {
            let (m, v) = ctx.mod_or(
                1,
                if ctx.id == "ABACUS" {
                    Modifier::Haste
                } else {
                    Modifier::Revenge
                },
            );
            ctx.add_modifier(ctx.owner, m, v);
            true
        }
        ("KINETICS", UpgradeEvent::SpellGain { spell }) => {
            let pw = camp::scroll_power_static(spell);
            if pw == 0 {
                return false;
            }
            let orig = usize::from(ctx.unit(ctx.owner).tile);
            let live: Vec<_> = (ENEMY..ctx.b.units.len())
                .filter(|&i| ctx.unit(i).health != 0)
                .collect();
            let best = live
                .iter()
                .map(|&i| ctx.b.board.distance[orig][usize::from(ctx.unit(i).tile)])
                .min()
                .unwrap_or(u8::MAX);
            let near: Vec<_> = live
                .into_iter()
                .filter(|&i| ctx.b.board.distance[orig][usize::from(ctx.unit(i).tile)] == best)
                .collect();
            ctx.random_of(&near).is_some_and(|t| ctx.damage(t, pw) != 0)
        }
        ("WINDUP_GEARBOX", UpgradeEvent::SpellGain { .. }) => {
            let amt = (i32::from(ctx.dmg_t(1))
                + i32::try_from(ctx.b.turn.saturating_sub(1)).unwrap_or(0)
                    * i32::from(ctx.dmg_t(2)))
            .clamp(0, i32::from(u16::MAX)) as u16;
            let ts: Vec<_> = ctx.living_astrals().into_iter().map(|i| (i, amt)).collect();
            !ts.is_empty() && (ctx.damage_event(ts, false) != 0 || amt != 0)
        }
        ("APOTROPAIC_WARD", UpgradeEvent::Death { unit, .. }) => {
            let u = ctx.unit(*unit);
            u.job == Job::SoulMinion
                && u.max_health >= ctx.hp_t(1)
                && ctx.gain_scroll_if_room("SPELL_SQUARE")
        }
        ("DODGE", UpgradeEvent::Death { unit, .. }) if ctx.unit(*unit).job.is_astral() => {
            let ((m, v), ts): (_, Vec<_>) = (
                ctx.mod_or(1, Modifier::Protect),
                ctx.living_champions()
                    .filter(|&i| ctx.unit(i).haste != 0)
                    .collect(),
            );
            ctx.mod_each(ts, m, v)
        }
        ("JADE_TOMAHAWK", UpgradeEvent::Death { unit, cause, .. })
            if ctx.unit(*unit).job.is_astral()
                && *cause != DamageSource::Other
                && ctx.unit(ctx.owner).used
                && ctx.once_this_turn(0) =>
        {
            ctx.allow_move_again(ctx.owner)
        }
        ("TRAVELERS_LOG", UpgradeEvent::Death { unit, cause, .. })
            if ctx.unit(*unit).job.is_astral() && ctx.scratch() == 0 =>
        {
            ctx.set_scratch(1);
            let free =
                ctx.scroll_slots_free() + usize::from(matches!(cause, DamageSource::Scroll(_)));
            for _ in 0..free {
                ctx.b.upgrade_scroll_levels.push(1);
            }
            free != 0
        }
        (
            "CONSTITUTION",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Fatigue,
                value,
                ..
            },
        ) if *unit == ctx.owner && *value > 0 && ctx.unit(*unit).fatigue => {
            ctx.add_modifier(ctx.owner, Modifier::Fatigue, -1);
            true
        }
        (
            "POLYMATH",
            UpgradeEvent::ModifierChange {
                unit,
                modifier,
                value,
                ..
            },
        ) => polymath_copy(ctx, &[(*unit, *modifier, *value)]),
        ("POLYMATH", UpgradeEvent::ModifierChangeBatch { units, .. }) => polymath_copy(ctx, units),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use serde_json::{Value, json};

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-rogue_gladiator_architect-oracle.jsonl");
    fn rec(c: &str, v: &str) -> Value {
        find_record(FIXTURE, c, v)
    }

    #[test]
    fn gladiator_architect_batch_matches_godot_oracle() {
        for case in "counter against-the-odds relentless drafting-kit baton-pass adrenaline shockwave calisthenics enlightenment dodge kinetics abacus skepticism windup-gearbox berserker-root battle-boots realm-map jade-tomahawk silver-compass acrobatics travelers-log diplomacy weathervane spherecraft folk-hero constitution-poison constitution-fatigue polymath-guard".split_ascii_whitespace() {
            let (eq, ctrl) = (rec(case, "equipped"), rec(case, "control"));
            replay_oracle(&eq, OracleStyle::Gladiator);
            replay_oracle(&ctrl, OracleStyle::Gladiator);
            assert_ne!(eq["frames"].to_string(), ctrl["frames"].to_string(), "{case}");
        }
        for pair in "polymath-rush/equipped polymath-rush/control scrappy/equipped scrappy/low-health scrappy/control fist-wraps/equipped".split_ascii_whitespace() {
            let (c, v) = pair.split_once('/').unwrap();
            replay_oracle(&rec(c, v), OracleStyle::Gladiator);
        }
        for (v, lv) in [
            ("equipped", vec![1]),
            ("low-health", vec![3]),
            ("control", vec![]),
        ] {
            let r = rec("scrappy", v);
            let (mut b, _) = build_deferred(&r, true, false);
            for f in r["frames"].as_array().unwrap() {
                if let Some(a) = f["action"].as_u64() {
                    b.step(a as u16).unwrap();
                }
            }
            assert_eq!(b.take_random_scroll_requests(), lv);
        }
        for (v, exp) in [("equipped", Some("SPELL_SQUARE")), ("control", None)] {
            let r = rec("apotropaic-ward", v);
            let (mut b, mut g) = (build_deferred(&r, true, false).0, Vec::new());
            for f in r["frames"].as_array().unwrap() {
                if let Some(sp) = f["cast"].as_str() {
                    b.cast_scroll(leak(sp));
                } else if let Some(a) = f["action"].as_u64() {
                    b.step(a as u16).unwrap();
                }
                g.extend(b.take_upgrade_scrolls());
                g.extend(b.take_random_scroll_requests().iter().map(|_| "REQUEST"));
            }
            assert_eq!(g.first().copied(), exp);
            assert!(
                b.units()
                    .iter()
                    .find(|u| u.job_id() == "THE_SOUL")
                    .is_some_and(|u| u.max_health >= 4)
            );
        }
        let r = rec("revision", "equipped");
        let (mut b, mut p) = build_deferred(&r, true, false);
        let reqs = b.take_scroll_cast_requests();
        assert_eq!(reqs.len(), 1);
        for slot in reqs {
            let id = p.take_scroll_slot(slot).unwrap();
            b.cast_scroll(id);
            let lv = match camp::scroll_power_static(id) {
                1 => 3,
                3 => 5,
                o => o,
            };
            let rep = p.draw_scroll_for_upgrade(lv as usize).unwrap();
            assert!(p.add_battle_scroll(rep));
            b.on_scroll_gained(rep);
        }
        b.sync_scroll_inventory(&p);
        assert_oracle_frame(&r, &b, &r["frames"][0], OracleStyle::Gladiator);
        assert!(p.scrolls().iter().flatten().all(|&id| id != "SPELL_LUNGE"));
        assert_eq!(
            p.scrolls()
                .iter()
                .flatten()
                .filter(|&&id| camp::scroll_power_static(id) == 3)
                .count(),
            2
        );
        assert!(
            build_deferred(&rec("revision", "control"), true, false)
                .0
                .take_scroll_cast_requests()
                .is_empty()
        );
        let r = rec("fist-wraps", "control-illegal");
        let (b, _) = build_deferred(
            &json!({
                "case": r["case"], "variant": r["variant"], "seed": r["seed"], "region": r["region"],
                "encounter": r["encounter"], "roster": r["roster"], "leader": r["leader"],
                "equip": [], "presets": [], "enemy_count": 3
            }),
            true,
            false,
        );
        assert!(!b.legal_actions().contains(74));
        for (id, sp) in [
            ("APOTROPAIC_WARD", "SPELL_SQUARE"),
            ("BATTLE_BOOTS", "SPELL_RUSH"),
            ("DRAFTING_KIT", "SPELL_AGGREGATE"),
            ("SHOCKWAVE", "SPELL_EARTHQUAKE"),
        ] {
            assert_eq!(
                super::super::catalog_entry(id).unwrap().spell_1.as_deref(),
                Some(sp)
            );
        }
    }
}
