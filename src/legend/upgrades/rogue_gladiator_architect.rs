//! Camp upgrades owned by GLADIATOR and ARCHITECT (36 ids).
use super::{
    BasicDamageCtx, DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent,
};
use crate::legend::LegendUnit;
use crate::legend::battle::Job;
use crate::legend::camp::SCROLL_SLOTS;

const ENEMY: usize = PARTY_SIZE;

fn unique_buff_count(u: &LegendUnit) -> u16 {
    u16::from(u.protect)
        + u16::from(u.haste() != 0)
        + u16::from(u.speed_up() != 0)
        + u16::from(u.revenge() != 0)
        + u16::from(u.has_rebirth())
        + u16::from(u.damage_up() != 0)
        + u16::from(u.health_up != 0)
}

fn realm_map_mod(ctx: &mut UpgradeCtx<'_>) -> bool {
    let (m, v) = if ctx.unit(ctx.owner).has_protect() {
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

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    if ctx.id() == "RELENTLESS" {
        ctx.add_max_health(ctx.owner, -(ctx.health_template(1).unwrap_or(0) as i16));
    }
}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "FIST_WRAPS" => ctx.set_ignore_obstacles(ctx.owner, true),
        "FOLK_HERO" => ctx.add_player_template_bonus(1),
        _ => {}
    }
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id(), event) {
        ("AGAINST_THE_ODDS", UpgradeEvent::TurnStart) => {
            let hp = ctx.unit(ctx.owner).health();
            let n = ctx
                .living_astrals()
                .into_iter()
                .filter(|&i| ctx.unit(i).health() > hp)
                .count() as i16;
            if n == 0 {
                return false;
            }
            let (m, v) = ctx.mod_or(1, Modifier::Haste);
            ctx.add_modifier(ctx.owner, m, v * n);
            true
        }
        ("COUNTER", UpgradeEvent::TurnStart) => {
            let u = ctx.unit(ctx.owner);
            let missing = i16::try_from(u.max_health() - u.health()).unwrap_or(0);
            if missing == 0 {
                return false;
            }
            ctx.add_modifier(ctx.owner, Modifier::Revenge, missing);
            true
        }
        ("RELENTLESS", UpgradeEvent::TurnStart) => {
            if ctx.unit(ctx.owner).has_rebirth() || ctx.living_champions().count() <= 1 {
                return false;
            }
            let (m, v) = ctx.mod_or(1, Modifier::Rebirth);
            ctx.add_modifier(ctx.owner, m, v);
            true
        }
        ("BERSERKER_ROOT", UpgradeEvent::TurnStart) => {
            let (amt, thr) = (
                ctx.health_template(1).unwrap_or(0),
                ctx.health_template(2).unwrap_or(0),
            );
            let ts: Vec<_> = ctx
                .living_champions()
                .filter(|&i| ctx.unit(i).health() <= thr)
                .collect();
            if ts.is_empty() {
                return false;
            }
            let own = ts.contains(&ctx.owner);
            for i in ts {
                ctx.heal(i, amt);
            }
            if own && ctx.scroll_slots_free() != 0 {
                ctx.gain_random_scroll(3);
            }
            true
        }
        ("DRAFTING_KIT", UpgradeEvent::TurnStart) => {
            ctx.turn() == 2
                && !ctx.units()[ENEMY..]
                    .iter()
                    .any(|u| u.health() == 0 && u.job().is_astral())
                && ctx.gain_scroll_if_room("SPELL_AGGREGATE")
        }
        ("TRAVELERS_LOG", UpgradeEvent::TurnStart) => {
            if ctx.units()[ENEMY..]
                .iter()
                .any(|u| u.health() == 0 && u.job().is_astral())
            {
                ctx.set_scratch(1);
            }
            false
        }
        ("REVISION", UpgradeEvent::TurnStart) if ctx.turn() == 1 && ctx.has_any_scroll() => {
            let (mut lo, mut cands) = (u16::MAX, Vec::new());
            for (slot, id) in ctx.battle().scroll_inventory().iter().enumerate() {
                let Some(id) = id else { continue };
                if !ctx.battle().can_cast_scroll(id) {
                    continue;
                }
                let pw = ctx.spell_power(id);
                if pw < lo {
                    lo = pw;
                    cands.clear();
                }
                if pw == lo {
                    cands.push(slot);
                }
            }
            ctx.random_of(&cands)
                .is_some_and(|s| ctx.cast_party_scroll(s))
        }
        ("BATTLE_BOOTS", UpgradeEvent::TurnStart) => {
            if (ctx.turn() > 1 && ctx.has_any_scroll()) || ctx.scroll_slots_free() == 0 {
                return false;
            }
            ctx.battle_mut().on_scroll_gained("SPELL_RUSH");
            ctx.battle_mut().cast_scroll("SPELL_RUSH");
            true
        }
        ("DIPLOMACY", UpgradeEvent::TurnEnd) => {
            if ctx.scroll_slots_free() == 0
                || !ctx.living_champions().all(|i| ctx.unit(i).has_protect())
            {
                return false;
            }
            ctx.gain_random_scroll(3);
            true
        }
        ("ACROBATICS", UpgradeEvent::SkillExecution { actor, moved, .. })
            if *actor == ctx.owner =>
        {
            let amt = ctx.health_template(1).unwrap_or(0);
            let ts: Vec<_> = moved
                .iter()
                .copied()
                .filter(|&i| {
                    i >= ENEMY && ctx.unit(i).health() != 0 && !ctx.unit(i).job().is_minion()
                })
                .collect();
            if ts.is_empty() {
                return false;
            }
            for i in ts {
                ctx.steal_health(i, amt);
            }
            true
        }
        ("ADRENALINE", UpgradeEvent::SkillExecution { actor, .. })
            if *actor == ctx.owner
                && ctx.unit(ctx.owner).health() <= ctx.health_template(1).unwrap_or(0)
                && ctx.once_this_turn(0) =>
        {
            ctx.allow_move_again(ctx.owner)
        }
        ("BATON_PASS", UpgradeEvent::SkillExecution { actor, .. }) if *actor == ctx.owner => {
            let (m, v) = ctx.mod_or(1, Modifier::Haste);
            let ts: Vec<_> = ctx.living_champions().filter(|&i| i != ctx.owner).collect();
            for &i in &ts {
                ctx.add_modifier(i, m, v);
            }
            !ts.is_empty()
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
            if v == 0 {
                return false;
            }
            ctx.add_modifier(ctx.owner, Modifier::SpeedUp, v);
            true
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
            if v == 0 {
                return false;
            }
            ctx.add_modifier(
                ctx.owner,
                Modifier::SpeedUp,
                v * i16::try_from(*astral_deaths).unwrap_or(1),
            );
            true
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
            if v == 0 {
                return false;
            }
            ctx.add_modifier(
                ctx.owner,
                Modifier::SpeedUp,
                v * i16::try_from(*astral_deaths).unwrap_or(1),
            );
            true
        }
        (
            "SCRAPPY",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner && *astral_deaths > 0 && ctx.scroll_slots_free() != 0 => {
            let lv = if ctx.unit(ctx.owner).health() <= ctx.health_template(1).unwrap_or(0) {
                3
            } else {
                1
            };
            for _ in 0..*astral_deaths {
                ctx.gain_random_scroll(lv);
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
        ("SILVER_COMPASS", UpgradeEvent::SkillExecution { actor, .. }) if *actor != ctx.owner => {
            if !ctx.once_this_turn(0)
                || ctx.unit(ctx.owner).health() == 0
                || ctx.unit(*actor).health() == 0
            {
                return false;
            }
            let (ot, at) = (ctx.unit(ctx.owner).tile(), ctx.unit(*actor).tile());
            ctx.unit_mut(ctx.owner).tile = at;
            ctx.unit_mut(*actor).tile = ot;
            let (m, v) = ctx.mod_or(1, Modifier::Haste);
            ctx.add_modifier(ctx.owner, m, v);
            true
        }
        ("REALM_MAP", UpgradeEvent::SpellCast { damaged, .. }) => {
            damaged
                .iter()
                .filter(|&&i| ctx.unit(i).health() == 0 && ctx.unit(i).job().is_minion())
                .count()
                >= 2
                && realm_map_mod(ctx)
        }
        ("REALM_MAP", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            deaths
                .iter()
                .filter(|&&i| i < ctx.units().len() && ctx.unit(i).job().is_minion())
                .count()
                >= 2
                && realm_map_mod(ctx)
        }
        ("WEATHERVANE", UpgradeEvent::SpellCast { .. })
            if ctx.scroll_slots_free() >= SCROLL_SLOTS - 1 && ctx.once_this_turn(0) =>
        {
            ctx.gain_random_scroll(1);
            true
        }
        ("ABACUS", UpgradeEvent::SpellGain { .. }) => {
            let (m, v) = ctx.mod_or(1, Modifier::Haste);
            ctx.add_modifier(ctx.owner, m, v);
            true
        }
        ("SKEPTICISM", UpgradeEvent::SpellGain { .. }) => {
            let (m, v) = ctx.mod_or(1, Modifier::Revenge);
            ctx.add_modifier(ctx.owner, m, v);
            true
        }
        ("KINETICS", UpgradeEvent::SpellGain { spell }) => {
            let pw = ctx.spell_power(spell);
            if pw == 0 {
                return false;
            }
            let orig = usize::from(ctx.unit(ctx.owner).tile());
            let (mut best, mut near) = (u8::MAX, Vec::new());
            for i in ENEMY..ctx.units().len() {
                if ctx.unit(i).health() == 0 {
                    continue;
                }
                let d = ctx.battle().board().distance[orig][usize::from(ctx.unit(i).tile())];
                if d < best {
                    best = d;
                    near.clear();
                }
                if d == best {
                    near.push(i);
                }
            }
            ctx.random_of(&near).is_some_and(|t| ctx.damage(t, pw) != 0)
        }
        ("WINDUP_GEARBOX", UpgradeEvent::SpellGain { .. }) => {
            let amt = (i32::from(ctx.damage_template(1).unwrap_or(0))
                + i32::try_from(ctx.turn().saturating_sub(1)).unwrap_or(0)
                    * i32::from(ctx.damage_template(2).unwrap_or(0)))
            .clamp(0, i32::from(u16::MAX)) as u16;
            let ts: Vec<_> = ctx.living_astrals().into_iter().map(|i| (i, amt)).collect();
            !ts.is_empty() && (ctx.damage_event(ts, false) != 0 || amt != 0)
        }
        ("APOTROPAIC_WARD", UpgradeEvent::Death { unit, .. }) => {
            let u = ctx.unit(*unit);
            u.job() == Job::SoulMinion
                && u.max_health() >= ctx.health_template(1).unwrap_or(0)
                && ctx.gain_scroll_if_room("SPELL_SQUARE")
        }
        ("DODGE", UpgradeEvent::Death { unit, .. }) if ctx.unit(*unit).job().is_astral() => {
            let (m, v) = ctx.mod_or(1, Modifier::Protect);
            let ts: Vec<_> = ctx
                .living_champions()
                .filter(|&i| ctx.unit(i).haste() != 0)
                .collect();
            for &i in &ts {
                ctx.add_modifier(i, m, v);
            }
            !ts.is_empty()
        }
        ("JADE_TOMAHAWK", UpgradeEvent::Death { unit, cause, .. })
            if ctx.unit(*unit).job().is_astral()
                && *cause != DamageSource::Other
                && ctx.unit(ctx.owner).used()
                && ctx.once_this_turn(0) =>
        {
            ctx.allow_move_again(ctx.owner)
        }
        ("TRAVELERS_LOG", UpgradeEvent::Death { unit, cause, .. })
            if ctx.unit(*unit).job().is_astral() && ctx.scratch() == 0 =>
        {
            ctx.set_scratch(1);
            let free =
                ctx.scroll_slots_free() + usize::from(matches!(cause, DamageSource::Scroll(_)));
            for _ in 0..free {
                ctx.gain_random_scroll(1);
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
        ) if *unit == ctx.owner && *value > 0 && ctx.unit(*unit).has_fatigue() => {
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

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if ctx.id() == "CONSTITUTION"
        && let UpgradeEvent::Damage {
            target,
            cause: DamageSource::Modifier,
            ..
        } = event
        && *target < PARTY_SIZE
        && *amount > 0
    {
        *amount = ctx.damage_template(1).unwrap_or(1);
    }
    false
}

pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("CALISTHENICS") => {
            for d in ctx.damage.iter_mut() {
                if *d != 0 {
                    *d = d.saturating_add(1);
                }
            }
        }
        Some("ENLIGHTENMENT") => {
            let targets = ctx.damage.iter().filter(|&&d| d != 0).count() as u16;
            if targets == 0 {
                return;
            }
            let buffs = unique_buff_count(&ctx.battle.units()[ctx.actor]);
            for d in ctx.damage.iter_mut() {
                if *d == 1 + targets {
                    *d = 1 + 2 * buffs;
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use crate::legend::{LegendBattle, LegendParty};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-rogue_gladiator_architect-oracle.jsonl");
    fn rec(case: &str, v: &str) -> Value {
        find_record(FIXTURE, case, v)
    }

    fn build(r: &Value) -> (LegendBattle, LegendParty) {
        let mut p = party_for_fixture(r, true, false);
        let s = r["seed"].as_u64().unwrap();
        let mut b =
            LegendBattle::from_party_deferred(setup_for(r), Pcg32::new(s), Pcg32::new(s), &mut p)
                .unwrap();
        apply_presets(&mut b, &r["presets"], Some(false));
        b.start_turn_for_fixture();
        apply_presets(&mut b, &r["presets"], Some(true));
        (b, p)
    }

    fn assert_frame(b: &LegendBattle, f: &Value, start: usize, lbl: &str) {
        assert_eq!(
            json!([b.turn(), b.outcome() as u8, b.actions(), b.overkill()]),
            f["state"],
            "{lbl}"
        );
        for (i, e) in f["units"].as_array().unwrap().iter().enumerate() {
            let u = &b.units()[i];
            let [x, y] = b.board().coords[usize::from(u.tile())];
            assert_eq!(u.job_id(), e[0].as_str().unwrap(), "{lbl} u{i}");
            assert_eq!(
                json!([x, y, u.health(), u.max_health(), u8::from(u.used())]),
                json!([e[1], e[2], e[3], e[4], e[6]]),
                "{lbl} u{i}"
            );
            assert_eq!(
                json!(unit_modifiers(u, "DAMAGE_DOWN_THIS_TURN")),
                e[7],
                "{lbl} u{i} mods"
            );
        }
        assert_eq!(
            json!(frame_extras(b, start, false)),
            f["minions"],
            "{lbl} minions"
        );
        assert_eq!(json!(b.blocked_tiles()), f["blocked"], "{lbl} blocked");
    }

    fn replay(r: &Value) {
        let start = PARTY_SIZE + r["enemy_count"].as_u64().unwrap() as usize;
        let (mut b, mut p) = build(r);
        if let Some(ts) = r.get("turn_start") {
            let mut ch: Vec<Value> = (0..PARTY_SIZE)
                .map(|i| {
                    let u = b.units()[i];
                    json!([u.job_id(), u.health(), u.max_health()])
                })
                .collect();
            ch.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
            assert_eq!(Value::Array(ch), ts["after"]);
        }
        for f in r["frames"].as_array().unwrap() {
            let idx = f["index"].as_i64().unwrap();
            let lbl = format!("{} {} f{idx}", r["case"], r["variant"]);
            if idx == -1 {
                assert_frame(&b, f, start, &lbl);
                if let Some(sc) = f.get("scrolls").and_then(Value::as_array) {
                    let (reqs, queued) =
                        (b.take_random_scroll_requests(), b.take_upgrade_scrolls());
                    let mut extra = 0;
                    for (slot, exp) in sc.iter().enumerate() {
                        match (b.scroll_inventory()[slot], exp.as_str()) {
                            (Some(a), Some(e)) => assert_eq!(a, e, "{lbl} slot {slot}"),
                            (None, Some(_)) => extra += 1,
                            (None, None) => {}
                            (Some(a), None) => panic!("{lbl}: unexpected {a}"),
                        }
                    }
                    assert_eq!(extra, queued.len() + reqs.len(), "{lbl} pending");
                }
                continue;
            }
            let got: Vec<u16> = b.legal_actions().iter().filter(|&a| a < 94).collect();
            let exp: Vec<u16> = f["legal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u16)
                .filter(|&a| a < 94)
                .collect();
            assert_eq!(got, exp, "{lbl} legal");
            let a = f["action"].as_u64().unwrap() as u16;
            if a >= 220 {
                p.cast_battle_summon(&mut b, a).unwrap();
            } else if let Some(sp) = f.get("cast").and_then(Value::as_str) {
                b.cast_scroll(leak(sp));
                if let Some(g) = f.get("gained").and_then(Value::as_array) {
                    if sp == "SPELL_AGGREGATE" {
                        for id in g {
                            b.on_scroll_gained(leak(id.as_str().unwrap()));
                        }
                    } else {
                        assert_eq!(
                            b.take_random_scroll_requests().len() + b.take_upgrade_scrolls().len(),
                            g.len()
                        );
                    }
                }
            } else {
                b.step(a).unwrap();
                if let Some(g) = f.get("gained").and_then(Value::as_array) {
                    let (q, r) = (b.take_upgrade_scrolls(), b.take_random_scroll_requests());
                    if q.is_empty() {
                        assert_eq!(r.len(), g.len());
                    } else {
                        assert_eq!(q.into_iter().map(|s| json!(s)).collect::<Vec<_>>(), *g);
                    }
                }
            }
            assert_frame(&b, f, start, &lbl);
            if let Some(sc) = f.get("scrolls").and_then(Value::as_array) {
                p.set_scrolls_for_fixture(std::array::from_fn(|i| {
                    sc.get(i).and_then(Value::as_str).map(leak)
                }));
                b.sync_scroll_inventory(&p);
            }
        }
    }

    #[test]
    fn gladiator_architect_batch_matches_godot_oracle() {
        for case in [
            "counter",
            "against-the-odds",
            "relentless",
            "drafting-kit",
            "baton-pass",
            "adrenaline",
            "shockwave",
            "calisthenics",
            "enlightenment",
            "dodge",
            "kinetics",
            "abacus",
            "skepticism",
            "windup-gearbox",
            "berserker-root",
            "battle-boots",
            "realm-map",
            "jade-tomahawk",
            "silver-compass",
            "acrobatics",
            "travelers-log",
            "diplomacy",
            "weathervane",
            "spherecraft",
            "folk-hero",
            "constitution-poison",
            "constitution-fatigue",
            "polymath-guard",
        ] {
            let (eq, ctrl) = (rec(case, "equipped"), rec(case, "control"));
            replay(&eq);
            replay(&ctrl);
            assert_ne!(
                eq["frames"].to_string(),
                ctrl["frames"].to_string(),
                "{case}"
            );
        }
        replay(&rec("polymath-rush", "equipped"));
        replay(&rec("polymath-rush", "control"));
        for v in ["equipped", "low-health", "control"] {
            replay(&rec("scrappy", v));
        }
        for (v, lv) in [
            ("equipped", vec![1]),
            ("low-health", vec![3]),
            ("control", vec![]),
        ] {
            let r = rec("scrappy", v);
            let (mut b, _) = build(&r);
            for f in r["frames"].as_array().unwrap() {
                if let Some(a) = f["action"].as_u64() {
                    b.step(a as u16).unwrap();
                }
            }
            assert_eq!(b.take_random_scroll_requests(), lv);
        }
        for (v, exp) in [("equipped", Some("SPELL_SQUARE")), ("control", None)] {
            let r = rec("apotropaic-ward", v);
            let (mut b, _) = build(&r);
            let mut g = Vec::new();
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
                    .is_some_and(|u| u.max_health() >= 4)
            );
        }
        let r = rec("revision", "equipped");
        let (mut b, mut p) = build(&r);
        let reqs = b.take_scroll_cast_requests();
        assert_eq!(reqs.len(), 1);
        for slot in reqs {
            let id = p.take_scroll_slot(slot).unwrap();
            let pw = super::super::camp::scroll_power_static(id);
            b.cast_scroll(id);
            let lv = match pw {
                1 => 3,
                3 => 5,
                o => o,
            };
            let rep = p.draw_scroll_for_upgrade(lv as usize).unwrap();
            assert!(p.add_battle_scroll(rep));
            b.on_scroll_gained(rep);
        }
        b.sync_scroll_inventory(&p);
        assert_frame(
            &b,
            &r["frames"][0],
            PARTY_SIZE + r["enemy_count"].as_u64().unwrap() as usize,
            "revision",
        );
        assert!(p.scrolls().iter().flatten().all(|&id| id != "SPELL_LUNGE"));
        assert_eq!(
            p.scrolls()
                .iter()
                .flatten()
                .filter(|&&id| super::super::camp::scroll_power_static(id) == 3)
                .count(),
            2
        );
        assert!(
            build(&rec("revision", "control"))
                .0
                .take_scroll_cast_requests()
                .is_empty()
        );
        replay(&rec("fist-wraps", "equipped"));
        let r = rec("fist-wraps", "control-illegal");
        let (b, _) = build(
            &json!({"case": r["case"], "variant": r["variant"], "seed": r["seed"], "region": r["region"], "encounter": r["encounter"], "roster": r["roster"], "leader": r["leader"], "equip": [], "presets": [], "enemy_count": 3}),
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
