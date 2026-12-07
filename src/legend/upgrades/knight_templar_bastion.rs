//! Camp upgrades owned by TEMPLAR and BASTION (36 ids).
use super::{
    BasicDamageCtx, DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent, camp,
};

const TEMPLAR_SPELL_POOL: &[&str] = &[
    "SPELL_BLITZ",
    "SPELL_CLEANSE",
    "SPELL_CONSECRATE",
    "SPELL_ENFLAME",
    "SPELL_INFERNO",
    "SPELL_INNER_FIRE",
    "SPELL_INTIMIDATE",
    "SPELL_LUNGE",
    "SPELL_PURGE",
    "SPELL_SACRED_GROUND",
    "SPELL_SANCTIFY",
    "SPELL_SMITE",
    "SPELL_SUNDER",
    "SPELL_ZEALOTRY",
];

fn last_mover(ctx: &UpgradeCtx<'_>) -> Option<usize> {
    let mut found = None;
    for i in 0..PARTY_SIZE {
        let u = ctx.unit(i);
        if u.health() != 0 && !u.used() {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "BRAND" => {
            let loss = ctx.health_template(1).unwrap_or(0) as i16;
            for i in 0..PARTY_SIZE {
                ctx.add_max_health(i, -loss);
            }
        }
        "TITANIC_STRENGTH" => {
            ctx.add_max_health(ctx.owner, ctx.health_template(1).unwrap_or(0) as i16)
        }
        _ => {}
    }
}

pub(super) fn apply_abilities(_ctx: &mut UpgradeCtx<'_>) {}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if ctx.unit(ctx.owner).health() == 0 {
        return false;
    }
    match (ctx.id(), event) {
        ("BRAND", UpgradeEvent::BattleStart) => {
            for t in ctx.living_champions().collect::<Vec<_>>() {
                ctx.grant_mod(t, 1);
            }
            true
        }
        ("SHIELD_TOSS", UpgradeEvent::BattleStart) => ctx.grant_mod(ctx.owner, 1),
        (
            "SHIELD_TOSS",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Protect,
                value,
                source,
            },
        ) if *value < 0 && *unit < PARTY_SIZE => {
            let Some(actor) = *source else { return false };
            actor != *unit
                && actor < PARTY_SIZE
                && ctx.unit(actor).health() != 0
                && ctx.grant_mod(actor, 1)
        }
        ("NIGHT_WATCH", UpgradeEvent::BattleStart) => {
            let mut fams = Vec::new();
            for o in 0..PARTY_SIZE {
                if o == ctx.owner {
                    continue;
                }
                for s in ctx.summons_for(o) {
                    if let Some(f) = camp::summon_unit_idx(s)
                        && !fams.contains(&f)
                    {
                        fams.push(f);
                    }
                }
            }
            if fams.is_empty() {
                return false;
            }
            for f in fams {
                let skills: Vec<&'static str> = camp::draftable_summons_for_role(0)
                    .filter(|s| camp::summon_unit_idx(s) == Some(f))
                    .collect();
                if let Some(pick) = ctx.random_of(&skills) {
                    ctx.grant_summon_skill(ctx.owner, pick);
                }
            }
            true
        }
        ("DEUS_EX_MACHINA", UpgradeEvent::TurnStart) => {
            let max_hp = ctx.health_template(1).unwrap_or(0);
            ctx.units()[..PARTY_SIZE]
                .iter()
                .all(|u| u.health() <= max_hp)
                && ctx.gain_scroll_if_room("SPELL_INFERNO")
        }
        ("MITHRIL_MAIL", UpgradeEvent::TurnStart) => {
            if ctx.units()[PARTY_SIZE..]
                .iter()
                .any(|u| u.job().is_astral() && u.health() == 0)
            {
                return false;
            }
            ctx.grant_mod(ctx.owner, 1);
            ctx.grant_mod(ctx.owner, 2);
            true
        }
        ("PEARLESCENT_ARMOR", UpgradeEvent::TurnStart) => {
            let (first, bonus) = (
                ctx.health_template(1).unwrap_or(0),
                ctx.health_template(2).unwrap_or(0),
            );
            let thr = ctx.mod_val(1, 0).max(0) as u16;
            let mut healed = false;
            for i in 0..PARTY_SIZE {
                let u = ctx.unit(i);
                if u.health() != 0 && u.revenge() != 0 {
                    ctx.heal(i, first + if u.revenge() >= thr { bonus } else { 0 });
                    healed = true;
                }
            }
            healed
        }
        ("FORMATION", UpgradeEvent::TurnEnd) => {
            let adj = ctx
                .adjacent_units(ctx.owner)
                .into_iter()
                .filter(|&i| i < PARTY_SIZE)
                .count();
            if adj == 0 || ctx.scroll_slots_free() == 0 {
                return false;
            }
            ctx.gain_random_scroll(if adj == 2 { 3 } else { 1 });
            true
        }
        ("HELPING_HAND", UpgradeEvent::TurnEnd) => {
            !ctx.units()[..PARTY_SIZE]
                .iter()
                .any(|u| u.health() != 0 && u.has_protect())
                && ctx.gain_scroll_if_room("SPELL_GUARD")
        }
        (
            "MEDITATION",
            UpgradeEvent::TurnStart
            | UpgradeEvent::SkillExecution { .. }
            | UpgradeEvent::SpellCast { .. },
        ) => {
            let Some(t) = last_mover(ctx) else {
                return false;
            };
            if !ctx.once_this_turn(0) {
                return false;
            }
            ctx.heal(t, ctx.health_template(1).unwrap_or(0));
            true
        }
        (
            "ZEAL",
            UpgradeEvent::TurnStart
            | UpgradeEvent::SkillExecution { .. }
            | UpgradeEvent::SpellCast { .. },
        ) => {
            let Some(t) = last_mover(ctx) else {
                return false;
            };
            if !ctx.once_this_turn(0) {
                return false;
            }
            let amt = ctx
                .damage_template(1)
                .unwrap_or(0)
                .min(ctx.unit(t).health().saturating_sub(1));
            if amt != 0 {
                ctx.damage(t, amt);
            }
            ctx.grant_mod(t, 1);
            true
        }
        (
            "DANCE_OF_DEATH",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Basic(_),
                deaths,
                ..
            },
        ) if *actor == ctx.owner && *deaths >= 3 => ctx.allow_move_again(*actor),
        (
            "EN_GARDE",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths: 0,
                ..
            },
        ) if *actor == ctx.owner => {
            ctx.adjacent_astrals(ctx.owner).len() >= ctx.res_val(1, 0).max(0) as usize
                && ctx.gain_scroll_if_room("SPELL_INTIMIDATE")
        }
        (
            "FRENZY",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner && *astral_deaths > 0 => {
            (0..*astral_deaths).fold(false, |g, _| g | ctx.gain_scroll_if_room("SPELL_LUNGE"))
        }
        (
            "INDIGNATION",
            UpgradeEvent::SkillExecution {
                actor,
                minion_deaths,
                ..
            },
        ) if *minion_deaths > 0 && ctx.unit(*actor).health() != 0 => {
            let v = ctx
                .mod_val(1, 0)
                .saturating_mul(i16::try_from(*minion_deaths).unwrap_or(i16::MAX));
            ctx.add_modifier(*actor, Modifier::Revenge, v);
            true
        }
        ("OASIS_CRYSTAL", UpgradeEvent::SkillExecution { actor, .. })
            if *actor != ctx.owner
                && *actor < PARTY_SIZE
                && ctx.unit(*actor).health() != 0
                && ctx.adjacent_mask(ctx.owner) & (1 << ctx.unit(*actor).tile()) != 0
                && ctx.once_this_turn(0) =>
        {
            ctx.grant_mod(*actor, 1)
        }
        (
            "RUBY_VINTAGE",
            UpgradeEvent::SkillExecution {
                actor, path_len, ..
            },
        ) if *actor < PARTY_SIZE && u16::from(*path_len) >= ctx.res_val(1, 0).max(0) as u16 => {
            ctx.gain_scroll_if_room("SPELL_INNER_FIRE")
        }
        ("SADISM", UpgradeEvent::UnitExecution { unit }) if *unit >= PARTY_SIZE => {
            ctx.add_modifier(ctx.owner, Modifier::SpeedUp, ctx.res_val(1, 0));
            true
        }
        ("CENSOR", UpgradeEvent::SpellCast { spell, .. })
            if !TEMPLAR_SPELL_POOL.contains(spell) =>
        {
            ctx.grant_mod(ctx.owner, 1)
        }
        ("RUNE_OF_RESONANCE", UpgradeEvent::SpellCast { astral_hits, .. }) if *astral_hits > 0 => {
            let amt = ctx.damage_template(1).unwrap_or(0);
            if ctx.adjacent_enemies(ctx.owner).is_empty() {
                return false;
            }
            for _ in 0..*astral_hits {
                let ts: Vec<_> = ctx
                    .adjacent_enemies(ctx.owner)
                    .into_iter()
                    .map(|i| (i, amt))
                    .collect();
                if ts.is_empty() {
                    break;
                }
                ctx.damage_event(ts, false);
            }
            true
        }
        (
            "SPELLBLADE",
            UpgradeEvent::SpellCast {
                damaged,
                empty_scroll_slot: true,
                ..
            },
        ) => {
            let kills = damaged
                .iter()
                .filter(|&&u| ctx.unit(u).job().is_astral() && ctx.unit(u).health() == 0)
                .count();
            if kills == 0 {
                return false;
            }
            let total = ctx
                .mod_val(1, 0)
                .saturating_mul(i16::try_from(kills).unwrap_or(i16::MAX));
            for t in ctx.living_champions().collect::<Vec<_>>() {
                ctx.add_modifier(t, Modifier::Revenge, total);
            }
            true
        }
        ("RUNIC_HAMMER", UpgradeEvent::SpellGain { .. }) => {
            let amt = ctx.damage_template(1).unwrap_or(0);
            let ts: Vec<_> = ctx
                .adjacent_enemies(ctx.owner)
                .into_iter()
                .map(|i| (i, amt))
                .collect();
            if ts.is_empty() {
                return false;
            }
            ctx.damage_event(ts, false);
            true
        }
        ("BATTLEFIELD_MEMORIAL", UpgradeEvent::Death { unit, .. }) if *unit < PARTY_SIZE => {
            let ts: Vec<_> = ctx.living_champions().collect();
            if ts.is_empty() {
                return false;
            }
            for t in ts {
                ctx.grant_mod(t, 1);
            }
            if ctx.scroll_slots_free() != 0 {
                ctx.gain_random_scroll(3);
            }
            true
        }
        ("SAINTHOOD", UpgradeEvent::Death { unit, .. })
            if ctx.unit(*unit).job().is_astral() && ctx.scratch() == 0 =>
        {
            ctx.set_scratch(1);
            let hp = ctx
                .health_template(1)
                .unwrap_or(0)
                .min(ctx.unit(ctx.owner).max_health());
            ctx.unit_mut(ctx.owner).health = hp;
            ctx.grant_mod(ctx.owner, 1)
        }
        (
            "VENGEANCE",
            UpgradeEvent::Damage {
                target, raw_amount, ..
            },
        ) if *target < PARTY_SIZE
            && ctx.unit(*target).health() != 0
            && *raw_amount >= ctx.damage_template(1).unwrap_or(0) =>
        {
            ctx.grant_mod(*target, 1)
        }
        (
            "BARRIER_BURST",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Protect,
                value,
                source,
            },
        ) if *value < 0 && *unit < PARTY_SIZE => {
            let Some(a) = *source else { return false };
            if a < PARTY_SIZE || !ctx.unit(a).job().is_astral() || ctx.unit(a).health() == 0 {
                return false;
            }
            ctx.damage_event(vec![(a, ctx.damage_template(1).unwrap_or(0))], false);
            true
        }
        (
            "DAWN_MIRROR",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Protect,
                value,
                ..
            },
        ) if *value < 0
            && *unit < PARTY_SIZE
            && ctx.unit(*unit).health() != 0
            && ctx.adjacent_mask(ctx.owner) & (1 << ctx.unit(*unit).tile()) != 0 =>
        {
            let amt = ctx.damage_template(1).unwrap_or(0);
            let ts: Vec<_> = ctx.living_astrals().into_iter().map(|i| (i, amt)).collect();
            if ts.is_empty() {
                return false;
            }
            ctx.damage_event(ts, false);
            true
        }
        (
            "DISPEL",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Protect,
                value,
                ..
            },
        ) if *value > 0 && *unit < PARTY_SIZE => {
            let ts: Vec<_> = ctx
                .adjacent_enemies(*unit)
                .into_iter()
                .filter(|&i| ctx.unit(i).job().is_minion())
                .collect();
            if ts.is_empty() {
                return false;
            }
            for t in ts {
                ctx.execute(t);
            }
            true
        }
        (
            "STATIC_SHIELD",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Protect,
                value,
                ..
            },
        ) if *value > 0 && *unit < PARTY_SIZE => {
            let amt = ctx.damage_template(1).unwrap_or(0);
            let ts: Vec<_> = ctx
                .adjacent_astrals(*unit)
                .into_iter()
                .map(|i| (i, amt))
                .collect();
            if ts.is_empty() {
                return false;
            }
            ctx.damage_event(ts, false);
            true
        }
        (
            "GLEAM",
            UpgradeEvent::ModifierChange {
                unit,
                modifier,
                value,
                ..
            },
        ) if *unit == ctx.owner && *value > 0 && !modifier.is_buff() => {
            let stacks = (*value).max(1);
            let (Some((m1, v1)), Some((m2, v2))) = (ctx.mod_template(1), ctx.mod_template(2))
            else {
                return false;
            };
            ctx.add_modifier(ctx.owner, m1, v1.saturating_mul(stacks));
            ctx.add_modifier(ctx.owner, m2, v2.saturating_mul(stacks));
            true
        }
        _ => false,
    }
}

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    if ctx.id() == "CRUMPLE"
        && let UpgradeEvent::Damage {
            target,
            source,
            cause,
            ..
        } = event
        && *source == Some(ctx.owner)
        && *cause == DamageSource::Basic(ctx.owner)
    {
        *amount = amount.saturating_add(ctx.unit(*target).mark());
    }
    false
}

pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    match ctx.upgrade {
        Some("FLAMETONGUE") => {
            let u = ctx.battle.units()[ctx.actor];
            let path = u16::from(ctx.path_len);
            let moved_mask = ctx
                .moved
                .iter()
                .fold(0u32, |m, &i| m | (1 << ctx.battle.units()[i].tile));
            for (tile, amt) in ctx.damage.iter_mut().enumerate() {
                if *amt == 0 {
                    continue;
                }
                *amt = if moved_mask & (1 << tile) != 0 {
                    3 + u.skill_damage_1_bonus + path + u.skill_damage_2_bonus
                } else {
                    amt.saturating_add(1)
                };
            }
        }
        Some("SHIELDMASTER")
            if ctx.battle.units()[..PARTY_SIZE]
                .iter()
                .any(|u| u.health() != 0 && u.has_protect()) =>
        {
            for amt in ctx.damage.iter_mut() {
                if *amt != 0 {
                    *amt = amt.saturating_add(2);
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
        include_str!("../../../tests/legend-upgrade-knight_templar_bastion-oracle.jsonl");
    fn rec(case: &str, v: &str) -> Value {
        find_record(FIXTURE, case, v)
    }
    fn deferred(r: &Value) -> (LegendBattle, LegendParty) {
        build_deferred(r, true, true)
    }
    fn assert_scrolls(r: &Value, p: &LegendParty, frame: i64) {
        if let Some(row) = r["scrolls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r[1].as_i64() == Some(frame))
        {
            assert_eq!(json!(p.scrolls()), row[2]);
        }
    }
    fn replay(r: &Value) -> (LegendBattle, LegendParty) {
        let (mut b, mut p) = if r["presets"].as_array().unwrap().is_empty() {
            let (setup, mut p) = (setup_for(r), party_for_fixture(r, true, true));
            let s = r["seed"].as_u64().unwrap();
            (
                LegendBattle::from_party(setup, Pcg32::new(s), Pcg32::new(s), &mut p).unwrap(),
                p,
            )
        } else {
            deferred(r)
        };
        let fs = r["frames"].as_array().unwrap();
        assert_oracle_frame(r, &b, &fs[0], OracleStyle::Templar);
        assert_scrolls(r, &p, -1);
        for f in &fs[1..] {
            let mut exp: Vec<u16> = f["legal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u16)
                .collect();
            let mut got: Vec<u16> = b.legal_actions().iter().collect();
            if r["scroll_actions"].as_bool() == Some(true) {
                for slot in 0..4 {
                    if r["initial_scrolls"][slot]
                        .as_str()
                        .is_some_and(|id| b.can_cast_scroll(id))
                    {
                        got.push(216 + slot as u16);
                    }
                }
            }
            if r.get("summons").is_some() {
                got.extend(b.summon_actions(b.legal_actions()));
            }
            exp.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, exp, "{}/{} f{}", r["case"], r["variant"], f["index"]);
            match f["action"].as_u64().unwrap() as u16 {
                a @ 0..=215 => b.step(a).unwrap(),
                a @ 216..=219 => {
                    let slot = usize::from(a - 216);
                    let id = leak(r["initial_scrolls"][slot].as_str().unwrap());
                    let mut slots = *p.scrolls();
                    slots[slot] = None;
                    p.set_scrolls_for_fixture(slots);
                    b.sync_scroll_inventory(&p);
                    let rw = b.cast_scroll(id);
                    if let Some(fixed) = rw.fixed_scroll
                        && p.add_battle_scroll(fixed)
                    {
                        b.on_scroll_gained(fixed);
                    }
                    if let Some(pw) = rw.power
                        && let Some(d) = p.draw_scroll_for_upgrade(pw)
                        && p.add_battle_scroll(d)
                    {
                        b.on_scroll_gained(d);
                    }
                }
                a => b.cast_summon(a).unwrap(),
            }
            drain_scrolls(&mut b, &mut p);
            assert_oracle_frame(r, &b, f, OracleStyle::Templar);
            assert_scrolls(r, &p, f["index"].as_i64().unwrap());
        }
        (b, p)
    }
    fn no_wave(r: &Value) -> LegendBattle {
        let (mut b, _) = deferred(r);
        for u in &mut b.units_mut()[PARTY_SIZE..] {
            if u.job().is_minion() {
                u.health = 0;
            }
        }
        b
    }

    #[test]
    fn templar_bastion_batch_matches_godot_oracle() {
        for (c, v) in [
            ("brand", "equipped"),
            ("brand", "control"),
            ("shield_toss", "equipped"),
            ("shield_toss", "control"),
            ("mithril_mail", "equipped"),
            ("mithril_mail", "control"),
            ("deus_ex_machina", "equipped"),
            ("deus_ex_machina", "control"),
            ("helping_hand", "equipped"),
            ("helping_hand", "control"),
            ("meditation", "equipped"),
            ("zeal", "equipped"),
            ("oasis_crystal", "equipped"),
            ("sadism", "equipped"),
            ("sainthood", "equipped"),
            ("frenzy", "equipped"),
            ("indignation", "equipped"),
            ("censor", "non-templar"),
            ("censor", "templar-control"),
            ("static_shield", "equipped"),
            ("runic_hammer", "equipped"),
            ("rune_of_resonance", "equipped"),
            ("formation", "one"),
            ("formation", "two"),
            ("crumple", "marked"),
            ("crumple", "control"),
            ("shieldmaster", "protected"),
            ("shieldmaster", "control"),
            ("flametongue", "equipped"),
            ("flametongue", "control"),
            ("battlefield_memorial", "equipped"),
            ("dance_of_death", "below-threshold"),
            ("dance_of_death", "control"),
            ("dance_of_death", "kills"),
            ("en_garde", "equipped"),
            ("ruby_vintage", "equipped"),
            ("gleam", "equipped"),
            ("gleam", "control"),
        ] {
            replay(&rec(c, v));
        }
        assert_eq!(
            replay(&rec("night_watch", "equipped"))
                .0
                .summons
                .skill_ids(0)
                .len(),
            replay(&rec("night_watch", "control"))
                .0
                .summons
                .skill_ids(0)
                .len()
                + 3
        );
        let (b, _) = deferred(&rec("mithril_mail", "dead-astral"));
        let i = champion_index(&b, "BASTION_JOB");
        assert!(!b.units()[i].has_protect() && b.units()[i].haste() == 0);
        let r = rec("vengeance", "equipped");
        let (setup, mut p) = (setup_for(&r), party_for_fixture(&r, true, true));
        let s = r["seed"].as_u64().unwrap();
        let mut b = LegendBattle::from_party(setup, Pcg32::new(s), Pcg32::new(s), &mut p).unwrap();
        let ac = champion_index(&b, "ACOLYTE_JOB");
        b.upgrade_damage(ac, 2, false);
        assert_eq!(b.units()[ac].revenge(), 0);
        b.upgrade_damage(ac, 3, false);
        assert_eq!(b.units()[ac].revenge(), 3);
        for (c, sp, prot) in [
            ("dispel", "SPELL_GUARD", true),
            ("spellblade", "SPELL_SMITE", false),
        ] {
            let (mut b, mut p) = deferred(&rec(c, "equipped"));
            let mut sl = *p.scrolls();
            sl[0] = None;
            p.set_scrolls_for_fixture(sl);
            b.sync_scroll_inventory(&p);
            b.cast_scroll(sp);
            if prot {
                assert!(b.units()[champion_index(&b, "BASTION_JOB")].has_protect());
                assert_eq!(
                    b.units()
                        .iter()
                        .filter(|u| u.job_id() == "AIR_MINION_JOB" && u.health() == 0)
                        .count(),
                    1
                );
            } else {
                assert!((0..PARTY_SIZE).all(|i| b.units()[i].revenge() == 3));
            }
        }
        let mut b = no_wave(&rec("barrier_burst", "equipped"));
        b.step(0).unwrap();
        assert!(
            unit_hp(&b, "GARGOYLE_JOB") == 5
                && !b.units()[champion_index(&b, "BASTION_JOB")].has_protect()
        );
        let mut b = no_wave(&rec("dawn_mirror", "equipped"));
        b.step(12).unwrap();
        assert_eq!(
            (
                unit_hp(&b, "MANTICORE_JOB"),
                unit_hp(&b, "GIANT_JOB"),
                unit_hp(&b, "GARGOYLE_JOB")
            ),
            (13, 16, 5)
        );
        let mut b = no_wave(&rec("dawn_mirror", "control"));
        b.step(12).unwrap();
        assert_eq!(
            (unit_hp(&b, "MANTICORE_JOB"), unit_hp(&b, "GIANT_JOB")),
            (16, 19)
        );
    }
}
