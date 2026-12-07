//! Camp upgrades owned by BUTCHER and HUNTER (36 ids).
use super::{
    BasicDamageCtx, DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent,
};
use crate::legend::battle::Job;

const ENEMY: usize = PARTY_SIZE;

fn player_skill_or_scroll(cause: DamageSource) -> bool {
    matches!(cause, DamageSource::Basic(a) | DamageSource::Summon(a) if a < PARTY_SIZE)
        || matches!(cause, DamageSource::Scroll(_))
}

fn player_champ(cause: DamageSource) -> Option<usize> {
    match cause {
        DamageSource::Basic(a) | DamageSource::Summon(a) if a < PARTY_SIZE => Some(a),
        _ => None,
    }
}

fn obsidian_overkill(ctx: &UpgradeCtx<'_>, unit: usize, overkill: u16) -> u16 {
    if !ctx.has_upgrade("OBSIDIAN") {
        return overkill;
    }
    overkill.saturating_add(if ctx.unit(unit).job.is_minion() { 1 } else { 3 })
}

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id {
        "ABOMINATION" => ctx.add_max_health(ctx.owner, -(ctx.hp_t(1) as i16)),
        "STYGIAN_SHACKLE" => ctx.b.units[ctx.owner].move_range_bonus -= 1,
        _ => {}
    }
}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id {
        "ABOMINATION" | "STYGIAN_SHACKLE" => {
            let d = ctx.dmg_t(1);
            let b = &mut ctx.b.units[ctx.owner].skill_damage_2_bonus;
            *b = b.saturating_add(d);
        }
        "CAMOUFLAGE" => ctx.b.units[ctx.owner].ignore_obstacles = true,
        "GLOOM" => {
            let amt = ctx.hp_t(1) as i16;
            for i in 0..PARTY_SIZE {
                let b = &mut ctx.b.units[i].execute_threshold_bonus;
                *b = b.saturating_add(amt);
            }
        }
        _ => {}
    }
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id, event) {
        ("SCARECROW", UpgradeEvent::BattleStart) => {
            ctx.add_modifier(ctx.owner, Modifier::Rebirth, ctx.mod_val(1, 0));
            true
        }
        ("SNIPER", UpgradeEvent::BattleStart) => ctx.gain_scroll_if_room("SPELL_HUNT"),
        ("SNIPER", UpgradeEvent::Death { unit, .. })
            if ctx.depth == 1 && *unit >= ENEMY && ctx.unit(*unit).job.is_astral() =>
        {
            ctx.gain_scroll_if_room("SPELL_HUNT")
        }
        ("NOCTURNAL", UpgradeEvent::TurnStart) => {
            let thr = ctx.mod_val(1, 0);
            thr > 0
                && ctx
                    .living_champions()
                    .any(|i| ctx.unit(i).revenge as i16 >= thr)
                && ctx.gain_scroll_if_room("SPELL_TERRIFY")
        }
        ("VOLATILE", UpgradeEvent::TurnStart)
            if ctx.living_job(Job::BombMinion).is_some() && ctx.scroll_slots_free() != 0 =>
        {
            ctx.b.cast_scroll("SPELL_SHADOW_WAVE");
            true
        }
        ("CLAUSTROPHOBIA", UpgradeEvent::TurnEnd) if ctx.unit(ctx.owner).protect => {
            ctx.add_modifier(ctx.owner, Modifier::Protect, -1);
            let amt = ctx.dmg_t(1);
            let enemies: Vec<_> = (PARTY_SIZE..ctx.b.units.len())
                .filter(|&i| ctx.unit(i).health != 0)
                .collect();
            for t in enemies {
                ctx.b.upgrade_damage(t, amt, true);
            }
            ctx.add_modifier(ctx.owner, Modifier::SpeedUp, ctx.res_val(1, 0).max(0));
            true
        }
        ("VOLLEY", UpgradeEvent::TurnEnd) => {
            let asts = ctx.living_astrals();
            let ch_mask = ctx
                .living_champions()
                .fold(0u32, |m, c| m | (1 << ctx.unit(c).tile));
            let mut ts: Vec<_> = asts
                .iter()
                .copied()
                .filter(|&i| ctx.adjacent_mask(i) & ch_mask == 0)
                .collect();
            !ts.is_empty() && {
                let amt = ctx.dmg_t(1);
                for _ in 0..(if asts.len() == 1 { 2 } else { 1 }) {
                    if ts.is_empty() {
                        break;
                    }
                    for &t in &ts {
                        ctx.damage(t, amt);
                    }
                    ts.retain(|&t| ctx.unit(t).health != 0);
                }
                true
            }
        }
        (
            "BOUNTY",
            UpgradeEvent::Death {
                unit,
                cause,
                removed_mark,
                ..
            },
        ) if ctx.depth == 1
            && *unit >= ENEMY
            && ctx.unit(*unit).job.is_astral()
            && *removed_mark != 0 =>
        {
            player_champ(*cause).is_some_and(|c| {
                ctx.unit(c).health != 0 && {
                    ctx.add_modifier(c, Modifier::SpeedUp, *removed_mark as i16);
                    true
                }
            })
        }
        ("MASK_OF_RAGE", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth == 1
                && *unit >= ENEMY
                && ctx.unit(*unit).job.is_astral()
                && obsidian_overkill(ctx, *unit, *overkill) >= ctx.res_val(1, 0).max(0) as u16 =>
        {
            if ctx.b.scroll_space_available() {
                ctx.b.upgrade_scroll_levels.push(1);
            }
            true
        }
        ("SCAVENGE", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth == 1
                && *unit >= ENEMY
                && ctx.unit(*unit).job.is_astral()
                && obsidian_overkill(ctx, *unit, *overkill) >= ctx.res_val(1, 0).max(0) as u16 =>
        {
            ctx.gain_scroll_if_room("SPELL_TRAP")
        }
        (
            "ONYX",
            UpgradeEvent::Death {
                unit,
                overkill,
                cause,
                ..
            },
        ) if ctx.depth == 1
            && *unit >= ENEMY
            && ctx.unit(*unit).job.is_minion()
            && player_champ(*cause) == Some(ctx.owner) =>
        {
            let (ok, ts) = (
                obsidian_overkill(ctx, *unit, *overkill),
                ctx.highest_health_astrals(),
            );
            ok != 0 && ctx.dmg_each(ts, ok, false)
        }
        ("SHATTER", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth == 1 && *unit >= ENEMY && ctx.unit(*unit).job.is_astral() =>
        {
            let (ok, ts) = (
                obsidian_overkill(ctx, *unit, *overkill),
                ctx.highest_health_astrals(),
            );
            ok != 0 && ctx.dmg_each(ts, ok, false)
        }
        (
            "VAMPIRISM",
            UpgradeEvent::Death {
                unit,
                cause,
                overkill,
                ..
            },
        ) if ctx.depth == 1 && *unit >= ENEMY && ctx.unit(*unit).job.is_astral() => {
            let ok = obsidian_overkill(ctx, *unit, *overkill);
            ok != 0
                && player_champ(*cause).is_some_and(|c| {
                    ctx.b.heal_living(c, ok);
                    true
                })
        }
        ("WINDWOLF", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth == 1 && *unit >= ENEMY && ctx.unit(*unit).job.is_astral() =>
        {
            let ok = obsidian_overkill(ctx, *unit, *overkill);
            ok != 0 && {
                ctx.add_modifier(ctx.owner, Modifier::Haste, ok as i16);
                true
            }
        }
        (
            "BAIT",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Protect,
                value,
                ..
            },
        ) if *value > 0 && *unit < PARTY_SIZE && ctx.unit(*unit).health != 0 => {
            let (ts, v) = (ctx.adjacent_astrals(*unit), ctx.mod_val(1, 0));
            ctx.mod_each(ts, Modifier::Mark, v)
        }
        ("BLOODHOUND", UpgradeEvent::Damage { target, amount, .. })
            if ctx.depth == 1
                && *target >= ENEMY
                && ctx.unit(*target).job.is_astral()
                && *amount >= ctx.dmg_t(1) =>
        {
            ctx.allow_move_again(ctx.owner);
            true
        }
        (
            "BREAK",
            UpgradeEvent::Damage {
                target,
                amount,
                cause,
                ..
            },
        ) if ctx.depth == 1
            && *target >= ENEMY
            && ctx.unit(*target).health != 0
            && ctx.unit(*target).job.is_astral()
            && player_skill_or_scroll(*cause)
            && *amount == ctx.dmg_t(1) =>
        {
            ctx.add_modifier(*target, Modifier::Mark, ctx.mod_val(1, 0));
            true
        }
        (
            "EXORCISE",
            UpgradeEvent::Damage {
                target,
                amount,
                cause,
                ..
            },
        ) if ctx.depth == 1
            && *target == ctx.owner
            && *amount != 0
            && player_skill_or_scroll(*cause) =>
        {
            ctx.b.channel_soul(*amount);
            true
        }
        (
            "GRUDGE",
            UpgradeEvent::Damage {
                target,
                amount,
                source: Some(src),
                ..
            },
        ) if ctx.depth == 1
            && *target == ctx.owner
            && *amount != 0
            && *src >= ENEMY
            && ctx.unit(*src).job.is_astral()
            && ctx.adjacent_mask(*src) & (1 << ctx.unit(ctx.owner).tile) != 0 =>
        {
            ctx.add_modifier(*src, Modifier::Mark, ctx.mod_val(1, 0));
            true
        }
        ("PACK_TACTICS", UpgradeEvent::Damage { target, amount, .. })
            if ctx.depth == 1
                && *target >= ENEMY
                && ctx.unit(*target).job.is_astral()
                && *amount >= ctx.dmg_t(1) =>
        {
            let (ch, v): (Vec<_>, _) = (ctx.living_champions().collect(), ctx.mod_val(1, 0));
            ctx.mod_each(ch, Modifier::Haste, v);
            true
        }
        ("THROWING_DAGGERS", UpgradeEvent::Damage { target, amount, .. })
            if ctx.depth == 1
                && *target >= ENEMY
                && ctx.unit(*target).health != 0
                && ctx.unit(*target).job.is_astral()
                && *amount >= ctx.dmg_t(2) =>
        {
            ctx.damage(*target, ctx.dmg_t(1));
            true
        }
        (
            "BRAIN_SCREWS",
            UpgradeEvent::SkillExecution {
                actor,
                deaths: 0,
                dead_units,
                ..
            },
        ) if *actor == ctx.owner && dead_units.is_empty() => {
            ctx.b.upgrade_damage(ctx.owner, ctx.dmg_t(1), true);
            if ctx.unit(ctx.owner).health != 0 {
                ctx.allow_move_again(ctx.owner);
            }
            true
        }
        (
            "CAMOUFLAGE",
            UpgradeEvent::SkillExecution {
                actor,
                moved,
                destroyed_obstacles,
                ..
            },
        ) if *actor < PARTY_SIZE && *destroyed_obstacles != 0 => {
            let v = ctx.mod_val(1, 0);
            let ts: Vec<_> = moved
                .iter()
                .copied()
                .filter(|&i| i >= ENEMY && ctx.unit(i).health != 0 && ctx.unit(i).job.is_astral())
                .collect();
            ctx.mod_each(ts, Modifier::Mark, v)
        }
        (
            "HUNGER",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner && *astral_deaths > 0 => {
            (0..*astral_deaths)
                .take_while(|_| ctx.gain_scroll_if_room("SPELL_CONSUME"))
                .count()
                != 0
        }
        (
            "NOMAD",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(_),
                ..
            },
        ) if *actor < PARTY_SIZE => {
            let amt = ctx.dmg_t(1);
            let ts: Vec<_> = ctx
                .living_astrals()
                .into_iter()
                .filter(|&i| ctx.unit(i).mark != 0)
                .collect();
            ctx.dmg_each(ts, amt, false)
        }
        (
            "PUPPET",
            UpgradeEvent::SkillExecution {
                skill: SkillKind::Summon(_),
                astral_deaths,
                ..
            },
        ) if *astral_deaths > 0 => {
            ctx.add_modifier(ctx.owner, Modifier::Confuse, ctx.mod_val(1, 0));
            if ctx.unit(ctx.owner).used {
                ctx.allow_move_again(ctx.owner);
            }
            true
        }
        ("TOXIC", UpgradeEvent::SkillExecution { actor, moved, .. })
            if ctx.depth == 1 && *actor == ctx.owner =>
        {
            let thr = (i32::from(ctx.hp_t(1)) + i32::from(ctx.unit(*actor).execute_threshold_bonus))
                .max(0) as u16;
            let ts: Vec<_> = moved
                .iter()
                .copied()
                .filter(|&i| i >= ENEMY && ctx.unit(i).health != 0 && ctx.unit(i).health <= thr)
                .collect();
            ctx.exec_each(ts)
        }
        (
            "SNARE",
            UpgradeEvent::SkillExecution {
                dealt_damage: false,
                ..
            }
            | UpgradeEvent::SpellCast {
                dealt_damage: false,
                ..
            },
        ) if ctx.depth == 1 => {
            let (ts, v) = (ctx.highest_health_astrals(), ctx.mod_val(1, 0));
            ctx.mod_each(ts, Modifier::Mark, v)
        }
        ("DISRUPTOR", UpgradeEvent::SpellCast { .. }) => {
            let mins = ctx.living_minions();
            ctx.random_of(&mins).is_some_and(|m| {
                ctx.execute(m);
                true
            })
        }
        ("SUPERSTITION", UpgradeEvent::EnemySpawn { unit })
            if ctx.unit(*unit).job == Job::SoulMinion =>
        {
            let (ts, v) = (ctx.living_astrals(), ctx.mod_val(1, 0));
            ctx.mod_each(ts, Modifier::Mark, v)
        }
        (
            "UNLEASH",
            UpgradeEvent::TurnStart
            | UpgradeEvent::SkillExecution { .. }
            | UpgradeEvent::SpellCast { .. },
        ) if ctx.b.upgrade_memory[ctx.slot].turn_flags & 1 == 0
            && ctx.unit(ctx.owner).health != 0
            && !ctx.unit(ctx.owner).used
            && !ctx
                .living_champions()
                .any(|i| i != ctx.owner && !ctx.unit(i).used) =>
        {
            ctx.once_this_turn(0);
            ctx.add_modifier(ctx.owner, Modifier::Haste, ctx.mod_val(1, 0));
            true
        }
        _ => false,
    }
}

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if ctx.id == "SCRIMSHAW"
        && let UpgradeEvent::Damage {
            target,
            cause: DamageSource::Scroll(_),
            ..
        } = event
    {
        *amount = amount.saturating_add(ctx.unit(*target).mark);
    }
    false
}

pub(super) fn adjust_basic_damage(_ctx: &mut BasicDamageCtx<'_>) {}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use crate::legend::upgrades::BasicSkill;
    use crate::legend::{LegendBattle, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-rogue_butcher_hunter-oracle.jsonl");
    const BUTCHER: [&str; 3] = ["BASTION_JOB", "ACOLYTE_JOB", "BUTCHER_JOB"];
    const HUNTER: [&str; 3] = ["BASTION_JOB", "ACOLYTE_JOB", "HUNTER_JOB"];

    fn rec(c: &str, v: &str) -> Value {
        find_record(FIXTURE, c, v)
    }
    fn b_for(r: &Value, def: bool) -> LegendBattle {
        let (mut p, s) = (
            party_for_fixture(r, false, false),
            r["seed"].as_u64().unwrap(),
        );
        if def {
            LegendBattle::from_party_deferred(setup_for(r), Pcg32::new(s), Pcg32::new(s), &mut p)
                .unwrap()
        } else {
            LegendBattle::from_party(setup_for(r), Pcg32::new(s), Pcg32::new(s), &mut p).unwrap()
        }
    }
    fn simple(
        seed: u64,
        roster: [&'static str; 3],
        upgs: &[(&'static str, &'static str)],
    ) -> LegendBattle {
        let mut p = LegendParty::new(seed, roster, 0, false).unwrap();
        for &(o, id) in upgs {
            p.equip_for_fixture(o, static_upgrade(id));
        }
        LegendBattle::from_party(
            LegendSetup::from_seed(seed).encounter(0, 0).unwrap(),
            Pcg32::new(seed),
            Pcg32::new(seed),
            &mut p,
        )
        .unwrap()
    }
    fn first_enemy(b: &LegendBattle, astral: bool) -> usize {
        (3..b.units().len())
            .find(|&i| b.units()[i].health != 0 && b.units()[i].job.is_astral() == astral)
            .unwrap()
    }

    #[test]
    fn butcher_hunter_batch_matches_godot_oracle() {
        let (er, cr) = (
            rec("butcher_stat_ability", "equipped"),
            rec("butcher_stat_ability", "control"),
        );
        let (eb, cb) = (b_for(&er, false), b_for(&cr, false));
        assert_eq!(
            (
                &json!(eb.units()[2].max_health),
                &json!(cb.units()[2].max_health)
            ),
            (&er["butcher"]["max_health"], &cr["butcher"]["max_health"])
        );
        assert_eq!(
            i64::from(eb.units()[2].move_range_bonus),
            er["butcher"]["move_range"].as_i64().unwrap()
                - cr["butcher"]["move_range"].as_i64().unwrap()
        );
        assert_eq!(
            u64::from(eb.units()[2].skill_damage_2_bonus),
            er["butcher"]["damage_2"].as_u64().unwrap()
                - cr["butcher"]["damage_2"].as_u64().unwrap()
        );
        for v in ["equipped", "control"] {
            let (r, b) = (
                rec("hunter_camouflage_mask", v),
                b_for(&rec("hunter_camouflage_mask", v), false),
            );
            assert_eq!(
                json!(b.legal_actions().iter().collect::<Vec<_>>()),
                r["legal"]
            );
            assert_eq!(
                b.units()[2].ignore_obstacles,
                r["ignores_obstacles"].as_bool().unwrap()
            );
        }
        let b = b_for(&rec("butcher_battle_start", "equipped"), false);
        assert!(b.units()[2].rebirth && !b.units()[0].rebirth && !b.units()[1].rebirth);
        let mut b = b_for(&rec("hunter_sniper_battle_start", "equipped"), false);
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_HUNT"]);
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(death_evt(a, DamageSource::Basic(0), 0, 0));
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_HUNT"]);
        let (er, cr) = (
            rec("butcher_turn_boundaries", "equipped"),
            rec("butcher_turn_boundaries", "control"),
        );
        let (mut eb, mut cb) = (b_for(&er, true), b_for(&cr, true));
        for (b, r) in [(&mut eb, &er), (&mut cb, &cr)] {
            apply_presets(b, &r["presets"], None);
            b.start_turn_for_fixture();
        }
        assert!(
            eb.units()[2].rebirth
                && eb.take_upgrade_scrolls() == vec!["SPELL_TERRIFY"]
                && cb.take_upgrade_scrolls().is_empty()
        );
        eb.step(0).unwrap();
        cb.step(0).unwrap();
        assert!(
            !eb.units()[2].protect
                && eb.units()[2].speed_up == 1
                && cb.units()[2].speed_up == 0
                && cb.units()[2].health == eb.units()[2].health + 3
        );
        for (b, r) in [(&eb, &er), (&cb, &cr)] {
            for (i, row) in r["state"].as_array().unwrap().iter().enumerate() {
                let (u, [x, y]) = (
                    b.units()[i],
                    b.board().coords[usize::from(b.units()[i].tile)],
                );
                assert_eq!(json!([x, y, u.health, u8::from(u.used)]), *row);
            }
        }
        for v in ["obsidian", "control"] {
            let r = rec("hunter_obsidian_overkill", v);
            let mut b = b_for(&r, true);
            for u in b.units_mut()[3..].iter_mut().filter(|u| u.job.is_astral()) {
                u.health = r["preset_astral_hp"].as_u64().unwrap() as u16;
            }
            b.start_turn_for_fixture();
            for (step, a) in r["actions"].as_array().unwrap().iter().enumerate() {
                b.step(a.as_u64().unwrap() as u16).unwrap();
                assert_eq!(
                    json!(b.units()[2].haste),
                    r[if step == 0 {
                        "haste_after_first_action"
                    } else {
                        "haste_after_second_action"
                    }]
                );
            }
        }
        let r = rec("hunter_damage_mix", "equipped");
        let big = r["big_hit"].as_u64().unwrap() as u16;
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "BREAK")]);
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(dmg_evt(a, 1, DamageSource::Basic(2), Some(2)));
        b.dispatch_upgrade_event(dmg_evt(a, 1, DamageSource::Scroll("SPELL_TRAP"), None));
        b.dispatch_upgrade_event(dmg_evt(a, 2, DamageSource::Basic(2), Some(2)));
        assert_eq!(b.units()[a].mark, 4);
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "PACK_TACTICS")]);
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(dmg_evt(a, big, DamageSource::Basic(2), Some(2)));
        for i in 0..3 {
            assert_eq!(json!(b.units()[i].haste), r["pack_haste"][i][1]);
        }
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "THROWING_DAGGERS")]);
        let a = first_enemy(&b, true);
        b.units_mut()[a].health = 10;
        b.dispatch_upgrade_event(dmg_evt(a, big, DamageSource::Basic(2), Some(2)));
        assert_eq!(
            b.units()[a].health,
            10 - r["dagger"][0][1].as_u64().unwrap() as u16
        );
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "BLOODHOUND")]);
        let a = first_enemy(&b, true);
        b.units_mut()[2].used = true;
        b.dispatch_upgrade_event(dmg_evt(a, 8, DamageSource::Basic(0), Some(0)));
        assert!(!b.units()[2].used);
        let (bsk, hsk) = (
            SkillKind::Basic(BasicSkill::base(Job::Butcher)),
            SkillKind::Basic(BasicSkill::base(Job::Hunter)),
        );
        let mut b = simple(11, BUTCHER, &[("BUTCHER_JOB", "HUNGER")]);
        b.dispatch_upgrade_event(sk_evt(2, bsk, vec![], vec![], 1, 0, false, 0));
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_CONSUME"]);
        let mut b = simple(11, BUTCHER, &[("BUTCHER_JOB", "VAMPIRISM")]);
        let a = first_enemy(&b, true);
        b.units_mut()[0].health = 3;
        b.dispatch_upgrade_event(death_evt(a, DamageSource::Basic(0), 2, 0));
        assert_eq!(b.units()[0].health, 5);
        let mut b = simple(11, BUTCHER, &[("BUTCHER_JOB", "MASK_OF_RAGE")]);
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(death_evt(a, DamageSource::Basic(2), 3, 0));
        assert_eq!(b.take_random_scroll_requests(), vec![1]);
        for (roster, owner, upg, is_astral) in [
            (BUTCHER, "BUTCHER_JOB", "ONYX", false),
            (HUNTER, "HUNTER_JOB", "SHATTER", true),
        ] {
            let mut b = simple(11, roster, &[(owner, upg)]);
            let t = first_enemy(&b, is_astral);
            for u in b.units_mut()[3..].iter_mut().filter(|u| u.job.is_astral()) {
                u.health = 20;
            }
            b.dispatch_upgrade_event(death_evt(t, DamageSource::Basic(2), 2, 0));
            assert!(
                b.units()[3..]
                    .iter()
                    .filter(|u| u.job.is_astral() && u.health != 0)
                    .all(|u| u.health == 18)
            );
        }
        let mut b = simple(11, HUNTER, &[("HUNTER_JOB", "SCAVENGE")]);
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(death_evt(a, DamageSource::Basic(2), 3, 0));
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_TRAP"]);
        let mut b = simple(
            11,
            HUNTER,
            &[("HUNTER_JOB", "OBSIDIAN"), ("HUNTER_JOB", "WINDWOLF")],
        );
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(death_evt(a, DamageSource::Basic(2), 0, 0));
        assert_eq!(b.units()[2].haste, 3);
        let mut b = simple(11, HUNTER, &[("HUNTER_JOB", "BOUNTY")]);
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(death_evt(a, DamageSource::Basic(0), 0, 2));
        assert_eq!(b.units()[0].speed_up, 2);
        let mut b = simple(7, BUTCHER, &[("BUTCHER_JOB", "BRAIN_SCREWS")]);
        b.units_mut()[2].health = 8;
        b.dispatch_upgrade_event(sk0(2, bsk));
        assert_eq!((b.units()[2].health, b.units()[2].used), (5, false));
        for (upgs, exp) in [
            (&[("BUTCHER_JOB", "TOXIC")][..], 3),
            (&[("BUTCHER_JOB", "TOXIC"), ("BUTCHER_JOB", "GLOOM")][..], 0),
        ] {
            let mut b = simple(7, BUTCHER, upgs);
            let a = first_enemy(&b, true);
            b.units_mut()[a].health = 3;
            b.dispatch_upgrade_event(sk_evt(2, bsk, vec![a], vec![], 0, 0, false, 0));
            assert_eq!(b.units()[a].health, exp);
        }
        let mut b = simple(7, HUNTER, &[("HUNTER_JOB", "NOMAD")]);
        let ms: Vec<_> = (3..b.units().len())
            .filter(|&i| {
                b.units()[i].health != 0
                    && b.units()[i].job.is_astral()
                    && !matches!(b.units()[i].job, Job::Gargoyle | Job::Lich)
            })
            .collect();
        for &i in &ms {
            b.units_mut()[i].mark = 1;
            b.units_mut()[i].health = 10;
        }
        b.dispatch_upgrade_event(sk0(2, SkillKind::Summon("SKILL_HUNTER_SUMMON")));
        assert!(ms.iter().all(|&i| b.units()[i].health == 8));
        let mut b = simple(7, BUTCHER, &[("BUTCHER_JOB", "PUPPET")]);
        b.units_mut()[2].used = true;
        b.dispatch_upgrade_event(sk_evt(
            2,
            SkillKind::Summon("SKILL_BUTCHER_SUMMON"),
            vec![],
            vec![],
            1,
            0,
            false,
            0,
        ));
        assert!(b.units()[2].confuse && !b.units()[2].used);
        let mut b = simple(7, HUNTER, &[("HUNTER_JOB", "CAMOUFLAGE")]);
        let a = first_enemy(&b, true);
        b.dispatch_upgrade_event(sk_evt(2, hsk, vec![a], vec![], 0, 0, false, 1));
        assert_eq!(b.units()[a].mark, 1);
        let mut b = simple(7, HUNTER, &[("HUNTER_JOB", "SNARE")]);
        let a = first_enemy(&b, true);
        b.units_mut()[a].health = 40;
        b.dispatch_upgrade_event(sk0(2, hsk));
        assert_eq!(b.units()[a].mark, 2);
        let mut b = simple(7, BUTCHER, &[("BUTCHER_JOB", "UNLEASH")]);
        b.units_mut()[0].used = true;
        b.units_mut()[1].used = true;
        b.dispatch_upgrade_event(sk0(0, bsk));
        b.dispatch_upgrade_event(sk0(0, bsk));
        assert_eq!(b.units()[2].haste, 2);
        let mut b = simple(42, BUTCHER, &[("BUTCHER_JOB", "DISRUPTOR")]);
        let m0 = b.units()[3..]
            .iter()
            .filter(|u| u.health != 0 && u.job.is_minion())
            .count();
        b.dispatch_upgrade_event(cast_evt("SPELL_GUARD", 1, 0, vec![]));
        assert_eq!(
            b.units()[3..]
                .iter()
                .filter(|u| u.health != 0 && u.job.is_minion())
                .count()
                + 1,
            m0
        );
        let mut b = simple(42, BUTCHER, &[("BUTCHER_JOB", "EXORCISE")]);
        b.dispatch_upgrade_event(dmg_evt(2, 3, DamageSource::Basic(0), None));
        assert_eq!(
            b.units()
                .iter()
                .find(|u| u.job == Job::SoulMinion && u.health != 0)
                .unwrap()
                .max_health,
            3
        );
        let adj_move = |b: &mut LegendBattle, u: usize, anchor: usize| {
            let free = b.board().neighbors[usize::from(b.units()[anchor].tile)]
                & !(b.occupancy() | b.blocked_tiles());
            b.units_mut()[u].tile = crate::BitIndexes(free).next().unwrap() as u8;
        };
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "BAIT")]);
        let a = first_enemy(&b, true);
        adj_move(&mut b, a, 0);
        b.dispatch_upgrade_event(UpgradeEvent::ModifierChange {
            unit: 0,
            modifier: Modifier::Protect,
            value: 1,
            source: None,
        });
        assert_eq!(b.units()[a].mark, 1);
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "GRUDGE")]);
        let a = first_enemy(&b, true);
        adj_move(&mut b, a, 2);
        b.dispatch_upgrade_event(dmg_evt(2, 1, DamageSource::Astral(a), Some(a)));
        assert_eq!(b.units()[a].mark, 1);
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "SUPERSTITION")]);
        let s = first_enemy(&b, false);
        b.units_mut()[s].job = Job::SoulMinion;
        b.dispatch_upgrade_event(UpgradeEvent::EnemySpawn { unit: s });
        assert!(
            b.units()[3..]
                .iter()
                .filter(|u| u.health != 0 && u.job.is_astral())
                .all(|u| u.mark == 1)
        );
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "VOLLEY")]);
        let (bef, ch_m): (Vec<_>, u32) = (
            b.units().iter().map(|u| u.health).collect(),
            (0..3).fold(0, |m, c| m | (1 << b.units()[c].tile)),
        );
        let exp: Vec<_> = (3..b.units().len())
            .filter(|&i| b.units()[i].health != 0 && b.units()[i].job.is_astral())
            .map(|i| {
                (
                    i,
                    b.board().neighbors[usize::from(b.units()[i].tile)] & ch_m != 0,
                )
            })
            .collect();
        b.dispatch_upgrade_event(UpgradeEvent::TurnEnd);
        for (i, adj) in exp {
            assert_eq!(bef[i] - b.units()[i].health, if adj { 0 } else { 2 });
        }
        let sc_dmg = |upgs: &[(&'static str, &'static str)]| {
            let mut b = simple(42, HUNTER, upgs);
            for u in b.units_mut()[3..]
                .iter_mut()
                .filter(|u| u.health != 0 && u.job.is_astral())
            {
                u.health = 40;
                u.mark = 3;
            }
            let bef: u16 = b.units()[3..].iter().map(|u| u.health).sum();
            b.cast_scroll("SPELL_CHILL");
            bef - b.units()[3..].iter().map(|u| u.health).sum::<u16>()
        };
        assert_eq!(
            (sc_dmg(&[("HUNTER_JOB", "SCRIMSHAW")]), sc_dmg(&[])),
            (5, 2)
        );
        let mut p = LegendParty::new(11, BUTCHER, 0, false).unwrap();
        p.equip_for_fixture("BUTCHER_JOB", "VOLATILE");
        let mut b = LegendBattle::from_party_deferred(
            LegendSetup::from_seed(11).encounter(0, 0).unwrap(),
            Pcg32::new(11),
            Pcg32::new(11),
            &mut p,
        )
        .unwrap();
        b.spawn(Job::BombMinion, 0, 2);
        b.start_turn_for_fixture();
        assert!(
            b.units()
                .iter()
                .filter(|u| u.health != 0 && u.job.is_minion())
                .all(|u| u.health <= 1)
        );
    }
}
