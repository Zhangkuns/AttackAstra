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
    overkill.saturating_add(if ctx.unit(unit).job().is_minion() {
        1
    } else {
        3
    })
}

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "ABOMINATION" => {
            ctx.add_max_health(ctx.owner, -(ctx.health_template(1).unwrap_or(0) as i16))
        }
        "STYGIAN_SHACKLE" => ctx.add_move_range(ctx.owner, -1),
        _ => {}
    }
}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "ABOMINATION" | "STYGIAN_SHACKLE" => {
            ctx.add_skill_damage(ctx.owner, 2, ctx.damage_template(1).unwrap_or(0))
        }
        "CAMOUFLAGE" => ctx.set_ignore_obstacles(ctx.owner, true),
        "GLOOM" => {
            let amt = ctx.health_template(1).unwrap_or(0) as i16;
            for i in 0..PARTY_SIZE {
                ctx.add_execute_threshold(i, amt);
            }
        }
        _ => {}
    }
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id(), event) {
        ("SCARECROW", UpgradeEvent::BattleStart) => {
            ctx.add_modifier(ctx.owner, Modifier::Rebirth, ctx.mod_val(1, 0));
            true
        }
        ("SNIPER", UpgradeEvent::BattleStart) => ctx.gain_scroll_if_room("SPELL_HUNT"),
        ("SNIPER", UpgradeEvent::Death { unit, .. })
            if ctx.depth() == 1 && *unit >= ENEMY && ctx.unit(*unit).job().is_astral() =>
        {
            ctx.gain_scroll_if_room("SPELL_HUNT")
        }
        ("NOCTURNAL", UpgradeEvent::TurnStart) => {
            let thr = ctx.mod_val(1, 0);
            thr > 0
                && ctx
                    .living_champions()
                    .any(|i| ctx.unit(i).revenge() as i16 >= thr)
                && ctx.gain_scroll_if_room("SPELL_TERRIFY")
        }
        ("VOLATILE", UpgradeEvent::TurnStart)
            if ctx.living_job(Job::BombMinion).is_some() && ctx.scroll_slots_free() != 0 =>
        {
            ctx.cast_scroll_now("SPELL_SHADOW_WAVE");
            true
        }
        ("CLAUSTROPHOBIA", UpgradeEvent::TurnEnd) if ctx.unit(ctx.owner).protect => {
            ctx.add_modifier(ctx.owner, Modifier::Protect, -1);
            let amt = ctx.damage_template(1).unwrap_or(0);
            for t in ctx.living_enemies() {
                ctx.damage_piercing(t, amt);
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
            if ts.is_empty() {
                return false;
            }
            let amt = ctx.damage_template(1).unwrap_or(0);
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
        (
            "BOUNTY",
            UpgradeEvent::Death {
                unit,
                cause,
                removed_mark,
                ..
            },
        ) if ctx.depth() == 1
            && *unit >= ENEMY
            && ctx.unit(*unit).job().is_astral()
            && *removed_mark != 0 =>
        {
            let Some(c) = player_champ(*cause) else {
                return false;
            };
            if ctx.unit(c).health == 0 {
                return false;
            }
            ctx.add_modifier(c, Modifier::SpeedUp, *removed_mark as i16);
            true
        }
        ("MASK_OF_RAGE", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth() == 1
                && *unit >= ENEMY
                && ctx.unit(*unit).job().is_astral()
                && obsidian_overkill(ctx, *unit, *overkill) >= ctx.res_val(1, 0).max(0) as u16 =>
        {
            if ctx.battle().scroll_space_available() {
                ctx.gain_random_scroll(1);
            }
            true
        }
        ("SCAVENGE", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth() == 1
                && *unit >= ENEMY
                && ctx.unit(*unit).job().is_astral()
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
        ) if ctx.depth() == 1
            && *unit >= ENEMY
            && ctx.unit(*unit).job().is_minion()
            && player_champ(*cause) == Some(ctx.owner) =>
        {
            let ok = obsidian_overkill(ctx, *unit, *overkill);
            let ts: Vec<_> = ctx
                .highest_health_astrals()
                .into_iter()
                .map(|i| (i, ok))
                .collect();
            ok != 0 && !ts.is_empty() && {
                ctx.damage_event(ts, false);
                true
            }
        }
        ("SHATTER", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth() == 1 && *unit >= ENEMY && ctx.unit(*unit).job().is_astral() =>
        {
            let ok = obsidian_overkill(ctx, *unit, *overkill);
            let ts: Vec<_> = ctx
                .highest_health_astrals()
                .into_iter()
                .map(|i| (i, ok))
                .collect();
            ok != 0 && !ts.is_empty() && {
                ctx.damage_event(ts, false);
                true
            }
        }
        (
            "VAMPIRISM",
            UpgradeEvent::Death {
                unit,
                cause,
                overkill,
                ..
            },
        ) if ctx.depth() == 1 && *unit >= ENEMY && ctx.unit(*unit).job().is_astral() => {
            let ok = obsidian_overkill(ctx, *unit, *overkill);
            let Some(c) = player_champ(*cause) else {
                return false;
            };
            ok != 0 && {
                ctx.heal(c, ok);
                true
            }
        }
        ("WINDWOLF", UpgradeEvent::Death { unit, overkill, .. })
            if ctx.depth() == 1 && *unit >= ENEMY && ctx.unit(*unit).job().is_astral() =>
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
            let v = ctx.mod_val(1, 0);
            let ts = ctx.adjacent_astrals(*unit);
            for &t in &ts {
                ctx.add_modifier(t, Modifier::Mark, v);
            }
            !ts.is_empty()
        }
        ("BLOODHOUND", UpgradeEvent::Damage { target, amount, .. })
            if ctx.depth() == 1
                && *target >= ENEMY
                && ctx.unit(*target).job().is_astral()
                && *amount >= ctx.damage_template(1).unwrap_or(0) =>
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
        ) if ctx.depth() == 1
            && *target >= ENEMY
            && ctx.unit(*target).health != 0
            && ctx.unit(*target).job().is_astral()
            && player_skill_or_scroll(*cause)
            && *amount == ctx.damage_template(1).unwrap_or(0) =>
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
        ) if ctx.depth() == 1
            && *target == ctx.owner
            && *amount != 0
            && player_skill_or_scroll(*cause) =>
        {
            ctx.channel_soul(*amount);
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
        ) if ctx.depth() == 1
            && *target == ctx.owner
            && *amount != 0
            && *src >= ENEMY
            && ctx.unit(*src).job().is_astral()
            && ctx.adjacent_mask(*src) & (1 << ctx.unit(ctx.owner).tile) != 0 =>
        {
            ctx.add_modifier(*src, Modifier::Mark, ctx.mod_val(1, 0));
            true
        }
        ("PACK_TACTICS", UpgradeEvent::Damage { target, amount, .. })
            if ctx.depth() == 1
                && *target >= ENEMY
                && ctx.unit(*target).job().is_astral()
                && *amount >= ctx.damage_template(1).unwrap_or(0) =>
        {
            let v = ctx.mod_val(1, 0);
            for c in ctx.living_champions().collect::<Vec<_>>() {
                ctx.add_modifier(c, Modifier::Haste, v);
            }
            true
        }
        ("THROWING_DAGGERS", UpgradeEvent::Damage { target, amount, .. })
            if ctx.depth() == 1
                && *target >= ENEMY
                && ctx.unit(*target).health != 0
                && ctx.unit(*target).job().is_astral()
                && *amount >= ctx.damage_template(2).unwrap_or(0) =>
        {
            ctx.damage(*target, ctx.damage_template(1).unwrap_or(0));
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
            ctx.damage_piercing(ctx.owner, ctx.damage_template(1).unwrap_or(0));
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
                .filter(|&i| i >= ENEMY && ctx.unit(i).health != 0 && ctx.unit(i).job().is_astral())
                .collect();
            for &t in &ts {
                ctx.add_modifier(t, Modifier::Mark, v);
            }
            !ts.is_empty()
        }
        (
            "HUNGER",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner && *astral_deaths > 0 => {
            let mut g = false;
            for _ in 0..*astral_deaths {
                if !ctx.gain_scroll_if_room("SPELL_CONSUME") {
                    break;
                }
                g = true;
            }
            g
        }
        (
            "NOMAD",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(_),
                ..
            },
        ) if *actor < PARTY_SIZE => {
            let amt = ctx.damage_template(1).unwrap_or(0);
            let ts: Vec<_> = ctx
                .living_astrals()
                .into_iter()
                .filter(|&i| ctx.unit(i).mark() != 0)
                .map(|i| (i, amt))
                .collect();
            !ts.is_empty() && {
                ctx.damage_event(ts, false);
                true
            }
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
            if ctx.unit(ctx.owner).used() {
                ctx.allow_move_again(ctx.owner);
            }
            true
        }
        ("TOXIC", UpgradeEvent::SkillExecution { actor, moved, .. })
            if ctx.depth() == 1 && *actor == ctx.owner =>
        {
            let thr = (i32::from(ctx.health_template(1).unwrap_or(0))
                + i32::from(ctx.unit(*actor).execute_threshold_bonus))
            .max(0) as u16;
            let ts: Vec<_> = moved
                .iter()
                .copied()
                .filter(|&i| i >= ENEMY && ctx.unit(i).health != 0 && ctx.unit(i).health <= thr)
                .collect();
            for &t in &ts {
                ctx.execute(t);
            }
            !ts.is_empty()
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
        ) if ctx.depth() == 1 => {
            let v = ctx.mod_val(1, 0);
            let ts = ctx.highest_health_astrals();
            for &t in &ts {
                ctx.add_modifier(t, Modifier::Mark, v);
            }
            !ts.is_empty()
        }
        ("DISRUPTOR", UpgradeEvent::SpellCast { .. }) => {
            let mins = ctx.living_minions();
            ctx.random_of(&mins).is_some_and(|m| {
                ctx.execute(m);
                true
            })
        }
        ("SUPERSTITION", UpgradeEvent::EnemySpawn { unit })
            if ctx.unit(*unit).job() == Job::SoulMinion =>
        {
            let v = ctx.mod_val(1, 0);
            let ts = ctx.living_astrals();
            for &t in &ts {
                ctx.add_modifier(t, Modifier::Mark, v);
            }
            !ts.is_empty()
        }
        (
            "UNLEASH",
            UpgradeEvent::TurnStart
            | UpgradeEvent::SkillExecution { .. }
            | UpgradeEvent::SpellCast { .. },
        ) if !ctx.turn_flag(0)
            && ctx.unit(ctx.owner).health != 0
            && !ctx.unit(ctx.owner).used()
            && !ctx
                .living_champions()
                .any(|i| i != ctx.owner && !ctx.unit(i).used()) =>
        {
            ctx.set_turn_flag(0);
            ctx.add_modifier(ctx.owner, Modifier::Haste, ctx.mod_val(1, 0));
            true
        }
        _ => false,
    }
}

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if ctx.id() == "SCRIMSHAW"
        && let UpgradeEvent::Damage {
            target,
            cause: DamageSource::Scroll(_),
            ..
        } = event
    {
        *amount = amount.saturating_add(ctx.unit(*target).mark());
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
        let mut p = party_for_fixture(r, false, false);
        let s = r["seed"].as_u64().unwrap();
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
    fn astral(b: &LegendBattle) -> usize {
        (3..b.units().len())
            .find(|&i| b.units()[i].health != 0 && b.units()[i].job().is_astral())
            .unwrap()
    }
    fn minion(b: &LegendBattle) -> usize {
        (3..b.units().len())
            .find(|&i| b.units()[i].health != 0 && b.units()[i].job().is_minion())
            .unwrap()
    }
    fn dmg(target: usize, amount: u16, cause: DamageSource, source: Option<usize>) -> UpgradeEvent {
        UpgradeEvent::Damage {
            target,
            raw_amount: amount,
            amount,
            overkill: 0,
            piercing: false,
            source,
            cause,
        }
    }
    fn death(unit: usize, cause: DamageSource, overkill: u16, removed_mark: u16) -> UpgradeEvent {
        UpgradeEvent::Death {
            unit,
            cause,
            overkill,
            removed_mark,
        }
    }
    fn sk(actor: usize, skill: SkillKind, moved: Vec<usize>, ad: u16, obs: u32) -> UpgradeEvent {
        UpgradeEvent::SkillExecution {
            actor,
            skill,
            from_tile: 0,
            destination: 0,
            path_len: 0,
            dealt_damage: false,
            deaths: ad,
            dead_units: vec![],
            moved,
            damaged: vec![],
            astral_deaths: ad,
            minion_deaths: 0,
            friendly_fire: vec![],
            destroyed_obstacles: obs,
        }
    }

    #[test]
    fn butcher_hunter_batch_matches_godot_oracle() {
        // Stat/ability, Camouflage, Scarecrow, Sniper
        let (er, cr) = (
            rec("butcher_stat_ability", "equipped"),
            rec("butcher_stat_ability", "control"),
        );
        let (eb, cb) = (b_for(&er, false), b_for(&cr, false));
        assert_eq!(
            (
                &json!(eb.units()[2].max_health()),
                &json!(cb.units()[2].max_health())
            ),
            (&er["butcher"]["max_health"], &cr["butcher"]["max_health"])
        );
        assert_eq!(
            i64::from(eb.units()[2].move_range_bonus()),
            er["butcher"]["move_range"].as_i64().unwrap()
                - cr["butcher"]["move_range"].as_i64().unwrap()
        );
        assert_eq!(
            u64::from(eb.units()[2].skill_damage_bonus(2)),
            er["butcher"]["damage_2"].as_u64().unwrap()
                - cr["butcher"]["damage_2"].as_u64().unwrap()
        );
        for v in ["equipped", "control"] {
            let r = rec("hunter_camouflage_mask", v);
            let b = b_for(&r, false);
            assert_eq!(
                json!(b.legal_actions().iter().collect::<Vec<_>>()),
                r["legal"]
            );
            assert_eq!(
                b.units()[2].ignores_obstacles(),
                r["ignores_obstacles"].as_bool().unwrap()
            );
        }
        let b = b_for(&rec("butcher_battle_start", "equipped"), false);
        assert!(
            b.units()[2].has_rebirth()
                && !b.units()[0].has_rebirth()
                && !b.units()[1].has_rebirth()
        );
        let mut b = b_for(&rec("hunter_sniper_battle_start", "equipped"), false);
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_HUNT"]);
        let a = astral(&b);
        b.dispatch_upgrade_event(death(a, DamageSource::Basic(0), 0, 0));
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_HUNT"]);
        // Nocturnal & Claustrophobia turn-boundary capture
        let (er, cr) = (
            rec("butcher_turn_boundaries", "equipped"),
            rec("butcher_turn_boundaries", "control"),
        );
        let (mut eb, mut cb) = (b_for(&er, true), b_for(&cr, true));
        apply_presets(&mut eb, &er["presets"], None);
        eb.start_turn_for_fixture();
        apply_presets(&mut cb, &cr["presets"], None);
        cb.start_turn_for_fixture();
        assert!(
            eb.units()[2].has_rebirth()
                && eb.take_upgrade_scrolls() == vec!["SPELL_TERRIFY"]
                && cb.take_upgrade_scrolls().is_empty()
        );
        eb.step(0).unwrap();
        cb.step(0).unwrap();
        assert!(
            !eb.units()[2].protect
                && eb.units()[2].speed_up() == 1
                && cb.units()[2].speed_up() == 0
                && cb.units()[2].health == eb.units()[2].health + 3
        );
        for (b, r) in [(&eb, &er), (&cb, &cr)] {
            for (i, row) in r["state"].as_array().unwrap().iter().enumerate() {
                let u = b.units()[i];
                let [x, y] = b.board().coords[usize::from(u.tile)];
                assert_eq!(json!([x, y, u.health, u8::from(u.used())]), *row);
            }
        }
        // Obsidian + Windwolf end-to-end
        for v in ["obsidian", "control"] {
            let r = rec("hunter_obsidian_overkill", v);
            let mut b = b_for(&r, true);
            for u in b.units_mut()[3..]
                .iter_mut()
                .filter(|u| u.job().is_astral())
            {
                u.health = r["preset_astral_hp"].as_u64().unwrap() as u16;
            }
            b.start_turn_for_fixture();
            for (step, a) in r["actions"].as_array().unwrap().iter().enumerate() {
                b.step(a.as_u64().unwrap() as u16).unwrap();
                assert_eq!(
                    json!(b.units()[2].haste()),
                    r[if step == 0 {
                        "haste_after_first_action"
                    } else {
                        "haste_after_second_action"
                    }]
                );
            }
        }
        // Break, Pack Tactics, Throwing Daggers, Bloodhound
        let r = rec("hunter_damage_mix", "equipped");
        let big = r["big_hit"].as_u64().unwrap() as u16;
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "BREAK")]);
        let a = astral(&b);
        b.dispatch_upgrade_event(dmg(a, 1, DamageSource::Basic(2), Some(2)));
        b.dispatch_upgrade_event(dmg(a, 1, DamageSource::Scroll("SPELL_TRAP"), None));
        b.dispatch_upgrade_event(dmg(a, 2, DamageSource::Basic(2), Some(2)));
        assert_eq!(b.units()[a].mark(), 4);
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "PACK_TACTICS")]);
        let a = astral(&b);
        b.dispatch_upgrade_event(dmg(a, big, DamageSource::Basic(2), Some(2)));
        for i in 0..3 {
            assert_eq!(json!(b.units()[i].haste()), r["pack_haste"][i][1]);
        }
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "THROWING_DAGGERS")]);
        let a = astral(&b);
        b.units_mut()[a].health = 10;
        b.dispatch_upgrade_event(dmg(a, big, DamageSource::Basic(2), Some(2)));
        assert_eq!(
            b.units()[a].health,
            10 - r["dagger"][0][1].as_u64().unwrap() as u16
        );
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "BLOODHOUND")]);
        let a = astral(&b);
        b.units_mut()[2].used = true;
        b.dispatch_upgrade_event(dmg(a, 8, DamageSource::Basic(0), Some(0)));
        assert!(!b.units()[2].used());
        // Hunger, Vampirism, Mask of Rage, Onyx, Scavenge, Shatter, Windwolf, Obsidian, Bounty
        let mut b = simple(11, BUTCHER, &[("BUTCHER_JOB", "HUNGER")]);
        b.dispatch_upgrade_event(sk(
            2,
            SkillKind::Basic(BasicSkill::base(Job::Butcher)),
            vec![],
            1,
            0,
        ));
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_CONSUME"]);
        let mut b = simple(11, BUTCHER, &[("BUTCHER_JOB", "VAMPIRISM")]);
        let a = astral(&b);
        b.units_mut()[0].health = 3;
        b.dispatch_upgrade_event(death(a, DamageSource::Basic(0), 2, 0));
        assert_eq!(b.units()[0].health, 5);
        let mut b = simple(11, BUTCHER, &[("BUTCHER_JOB", "MASK_OF_RAGE")]);
        let a = astral(&b);
        b.dispatch_upgrade_event(death(a, DamageSource::Basic(2), 3, 0));
        assert_eq!(b.take_random_scroll_requests(), vec![1]);
        let mut b = simple(11, BUTCHER, &[("BUTCHER_JOB", "ONYX")]);
        let m = minion(&b);
        for u in b.units_mut()[3..]
            .iter_mut()
            .filter(|u| u.job().is_astral())
        {
            u.health = 20;
        }
        b.dispatch_upgrade_event(death(m, DamageSource::Basic(2), 2, 0));
        assert!(
            b.units()[3..]
                .iter()
                .filter(|u| u.job().is_astral())
                .all(|u| u.health == 18)
        );
        let mut b = simple(11, HUNTER, &[("HUNTER_JOB", "SCAVENGE")]);
        let a = astral(&b);
        b.dispatch_upgrade_event(death(a, DamageSource::Basic(2), 3, 0));
        assert_eq!(b.take_upgrade_scrolls(), vec!["SPELL_TRAP"]);
        let mut b = simple(11, HUNTER, &[("HUNTER_JOB", "SHATTER")]);
        let a = astral(&b);
        for u in b.units_mut()[3..]
            .iter_mut()
            .filter(|u| u.job().is_astral())
        {
            u.health = 20;
        }
        b.dispatch_upgrade_event(death(a, DamageSource::Basic(2), 2, 0));
        assert!(
            b.units()[3..]
                .iter()
                .filter(|u| u.job().is_astral() && u.health != 0)
                .all(|u| u.health == 18)
        );
        let mut b = simple(
            11,
            HUNTER,
            &[("HUNTER_JOB", "OBSIDIAN"), ("HUNTER_JOB", "WINDWOLF")],
        );
        let a = astral(&b);
        b.dispatch_upgrade_event(death(a, DamageSource::Basic(2), 0, 0));
        assert_eq!(b.units()[2].haste(), 3);
        let mut b = simple(11, HUNTER, &[("HUNTER_JOB", "BOUNTY")]);
        let a = astral(&b);
        b.dispatch_upgrade_event(death(a, DamageSource::Basic(0), 0, 2));
        assert_eq!(b.units()[0].speed_up(), 2);
        // Brain Screws, Toxic (+Gloom), Nomad, Puppet, Camouflage, Snare, Unleash
        let bsk = SkillKind::Basic(BasicSkill::base(Job::Butcher));
        let hsk = SkillKind::Basic(BasicSkill::base(Job::Hunter));
        let mut b = simple(7, BUTCHER, &[("BUTCHER_JOB", "BRAIN_SCREWS")]);
        b.units_mut()[2].health = 8;
        b.dispatch_upgrade_event(sk(2, bsk, vec![], 0, 0));
        assert_eq!((b.units()[2].health, b.units()[2].used()), (5, false));
        let mut b = simple(7, BUTCHER, &[("BUTCHER_JOB", "TOXIC")]);
        let a = astral(&b);
        b.units_mut()[a].health = 3;
        b.dispatch_upgrade_event(sk(2, bsk, vec![a], 0, 0));
        assert_eq!(b.units()[a].health, 3);
        let mut b = simple(
            7,
            BUTCHER,
            &[("BUTCHER_JOB", "TOXIC"), ("BUTCHER_JOB", "GLOOM")],
        );
        let a = astral(&b);
        b.units_mut()[a].health = 3;
        b.dispatch_upgrade_event(sk(2, bsk, vec![a], 0, 0));
        assert_eq!(b.units()[a].health, 0);
        let mut b = simple(7, HUNTER, &[("HUNTER_JOB", "NOMAD")]);
        let ms: Vec<_> = (3..b.units().len())
            .filter(|&i| {
                b.units()[i].health != 0
                    && b.units()[i].job().is_astral()
                    && !matches!(b.units()[i].job(), Job::Gargoyle | Job::Lich)
            })
            .collect();
        for &i in &ms {
            b.units_mut()[i].mark = 1;
            b.units_mut()[i].health = 10;
        }
        b.dispatch_upgrade_event(sk(
            2,
            SkillKind::Summon("SKILL_HUNTER_SUMMON"),
            vec![],
            0,
            0,
        ));
        assert!(ms.iter().all(|&i| b.units()[i].health == 8));
        let mut b = simple(7, BUTCHER, &[("BUTCHER_JOB", "PUPPET")]);
        b.units_mut()[2].used = true;
        b.dispatch_upgrade_event(sk(
            2,
            SkillKind::Summon("SKILL_BUTCHER_SUMMON"),
            vec![],
            1,
            0,
        ));
        assert!(b.units()[2].confuse() && !b.units()[2].used());
        let mut b = simple(7, HUNTER, &[("HUNTER_JOB", "CAMOUFLAGE")]);
        let a = astral(&b);
        b.dispatch_upgrade_event(sk(2, hsk, vec![a], 0, 1));
        assert_eq!(b.units()[a].mark(), 1);
        let mut b = simple(7, HUNTER, &[("HUNTER_JOB", "SNARE")]);
        let a = astral(&b);
        b.units_mut()[a].health = 40;
        b.dispatch_upgrade_event(sk(2, hsk, vec![], 0, 0));
        assert_eq!(b.units()[a].mark(), 2);
        let mut b = simple(7, BUTCHER, &[("BUTCHER_JOB", "UNLEASH")]);
        b.units_mut()[0].used = true;
        b.units_mut()[1].used = true;
        b.dispatch_upgrade_event(sk(0, bsk, vec![], 0, 0));
        b.dispatch_upgrade_event(sk(0, bsk, vec![], 0, 0));
        assert_eq!(b.units()[2].haste(), 2);
        // Disruptor, Exorcise, Bait, Grudge, Superstition, Volley, Scrimshaw, Volatile
        let mut b = simple(42, BUTCHER, &[("BUTCHER_JOB", "DISRUPTOR")]);
        let m0 = b.units()[3..]
            .iter()
            .filter(|u| u.health != 0 && u.job().is_minion())
            .count();
        b.dispatch_upgrade_event(UpgradeEvent::SpellCast {
            spell: "SPELL_GUARD",
            power: 1,
            dealt_damage: false,
            deaths: 0,
            damaged: vec![],
            astral_hits: 0,
            empty_scroll_slot: true,
        });
        assert_eq!(
            b.units()[3..]
                .iter()
                .filter(|u| u.health != 0 && u.job().is_minion())
                .count()
                + 1,
            m0
        );
        let mut b = simple(42, BUTCHER, &[("BUTCHER_JOB", "EXORCISE")]);
        b.dispatch_upgrade_event(dmg(2, 3, DamageSource::Basic(0), None));
        assert_eq!(
            b.units()
                .iter()
                .find(|u| u.job() == Job::SoulMinion && u.health != 0)
                .unwrap()
                .max_health(),
            3
        );
        let adj_move = |b: &mut LegendBattle, u: usize, anchor: usize| {
            let occ = b
                .units()
                .iter()
                .filter(|u| u.health != 0)
                .fold(0u32, |m, u| m | (1 << u.tile));
            let free = b.board().neighbors[usize::from(b.units()[anchor].tile)]
                & !(occ | b.blocked_tiles());
            b.units_mut()[u].tile = crate::BitIndexes(free).next().unwrap() as u8;
        };
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "BAIT")]);
        let a = astral(&b);
        adj_move(&mut b, a, 0);
        b.dispatch_upgrade_event(UpgradeEvent::ModifierChange {
            unit: 0,
            modifier: Modifier::Protect,
            value: 1,
            source: None,
        });
        assert_eq!(b.units()[a].mark(), 1);
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "GRUDGE")]);
        let a = astral(&b);
        adj_move(&mut b, a, 2);
        b.dispatch_upgrade_event(dmg(2, 1, DamageSource::Astral(a), Some(a)));
        assert_eq!(b.units()[a].mark(), 1);
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "SUPERSTITION")]);
        let s = minion(&b);
        b.units_mut()[s].job = Job::SoulMinion;
        b.dispatch_upgrade_event(UpgradeEvent::EnemySpawn { unit: s });
        assert!(
            b.units()[3..]
                .iter()
                .filter(|u| u.health != 0 && u.job().is_astral())
                .all(|u| u.mark() == 1)
        );
        let mut b = simple(42, HUNTER, &[("HUNTER_JOB", "VOLLEY")]);
        let bef: Vec<_> = b.units().iter().map(|u| u.health).collect();
        let ch_m = (0..3).fold(0u32, |m, c| m | (1 << b.units()[c].tile));
        let exp: Vec<_> = (3..b.units().len())
            .filter(|&i| b.units()[i].health != 0 && b.units()[i].job().is_astral())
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
                .filter(|u| u.health != 0 && u.job().is_astral())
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
        b.upgrade_spawn(Job::BombMinion, 0, 2);
        b.start_turn_for_fixture();
        assert!(
            b.units()
                .iter()
                .filter(|u| u.health != 0 && u.job().is_minion())
                .all(|u| u.health <= 1)
        );
    }
}
