//! Camp upgrades owned by TEMPLAR and BASTION (36 ids).
use super::{Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent, camp};

const TEMPLAR_SPELLS: &str = "SPELL_BLITZ SPELL_CLEANSE SPELL_CONSECRATE SPELL_ENFLAME SPELL_INFERNO SPELL_INNER_FIRE SPELL_INTIMIDATE SPELL_LUNGE SPELL_PURGE SPELL_SACRED_GROUND SPELL_SANCTIFY SPELL_SMITE SPELL_SUNDER SPELL_ZEALOTRY";

fn last_mover(ctx: &UpgradeCtx<'_>) -> Option<usize> {
    let mut found = None;
    for i in 0..PARTY_SIZE {
        let u = ctx.unit(i);
        if u.health != 0 && !u.used {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    if ctx.unit(ctx.owner).health == 0 {
        return false;
    }
    match (ctx.id, event) {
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
        ) if *value < 0 && *unit < PARTY_SIZE => source.is_some_and(|a| {
            a != *unit && a < PARTY_SIZE && ctx.unit(a).health != 0 && ctx.grant_mod(a, 1)
        }),
        ("NIGHT_WATCH", UpgradeEvent::BattleStart) => {
            let mut fams = Vec::new();
            for o in (0..PARTY_SIZE).filter(|&o| o != ctx.owner) {
                for s in ctx.b.summons.skill_ids(o) {
                    if let Some(f) = camp::summon_unit_idx(s)
                        && !fams.contains(&f)
                    {
                        fams.push(f);
                    }
                }
            }
            for &f in &fams {
                let skills: Vec<_> = camp::draftable_summons_for_role(0)
                    .filter(|s| camp::summon_unit_idx(s) == Some(f))
                    .collect();
                if let Some(pick) = ctx.random_of(&skills) {
                    ctx.b.summons.add_for_upgrade(ctx.owner, pick);
                }
            }
            !fams.is_empty()
        }
        ("DEUS_EX_MACHINA", UpgradeEvent::TurnStart) => {
            ctx.b.units[..PARTY_SIZE]
                .iter()
                .all(|u| u.health <= ctx.hp_t(1))
                && ctx.gain_scroll_if_room("SPELL_INFERNO")
        }
        ("MITHRIL_MAIL", UpgradeEvent::TurnStart) => {
            !ctx.b.units[PARTY_SIZE..]
                .iter()
                .any(|u| u.job.is_astral() && u.health == 0)
                && {
                    ctx.grant_mod(ctx.owner, 1);
                    ctx.grant_mod(ctx.owner, 2);
                    true
                }
        }
        ("PEARLESCENT_ARMOR", UpgradeEvent::TurnStart) => {
            let (first, bonus, thr, mut healed) = (
                ctx.hp_t(1),
                ctx.hp_t(2),
                ctx.mod_val(1, 0).max(0) as u16,
                false,
            );
            for i in 0..PARTY_SIZE {
                let u = ctx.unit(i);
                if u.health != 0 && u.revenge != 0 {
                    ctx.b
                        .heal_living(i, first + if u.revenge >= thr { bonus } else { 0 });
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
            adj != 0 && ctx.gain_scroll_lvl(if adj == 2 { 3 } else { 1 })
        }
        ("HELPING_HAND", UpgradeEvent::TurnEnd) => {
            !ctx.b.units[..PARTY_SIZE]
                .iter()
                .any(|u| u.health != 0 && u.protect)
                && ctx.gain_scroll_if_room("SPELL_GUARD")
        }
        (
            "MEDITATION" | "ZEAL",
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
            if ctx.id == "MEDITATION" {
                ctx.b.heal_living(t, ctx.hp_t(1));
            } else {
                let amt = ctx.dmg_t(1).min(ctx.unit(t).health.saturating_sub(1));
                if amt != 0 {
                    ctx.damage(t, amt);
                }
                ctx.grant_mod(t, 1);
            }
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
        ) if *minion_deaths > 0 && ctx.unit(*actor).health != 0 => {
            ctx.add_modifier(
                *actor,
                Modifier::Revenge,
                ctx.mod_val(1, 0)
                    .saturating_mul(i16::try_from(*minion_deaths).unwrap_or(i16::MAX)),
            );
            true
        }
        ("OASIS_CRYSTAL", UpgradeEvent::SkillExecution { actor, .. })
            if *actor != ctx.owner
                && *actor < PARTY_SIZE
                && ctx.unit(*actor).health != 0
                && ctx.adj_pair(ctx.owner, *actor)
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
            if !TEMPLAR_SPELLS.split_ascii_whitespace().any(|s| s == *spell) =>
        {
            ctx.grant_mod(ctx.owner, 1)
        }
        ("RUNE_OF_RESONANCE", UpgradeEvent::SpellCast { astral_hits, .. }) if *astral_hits > 0 => {
            let (amt, mut hit) = (ctx.dmg_t(1), false);
            for _ in 0..*astral_hits {
                let ts = ctx.adjacent_enemies(ctx.owner);
                if !ctx.dmg_each(ts, amt, false) {
                    break;
                }
                hit = true;
            }
            hit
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
                .filter(|&&u| ctx.unit(u).job.is_astral() && ctx.unit(u).health == 0)
                .count();
            kills != 0 && {
                let v = ctx
                    .mod_val(1, 0)
                    .saturating_mul(i16::try_from(kills).unwrap_or(i16::MAX));
                let ch: Vec<_> = ctx.living_champions().collect();
                ctx.mod_each(ch, Modifier::Revenge, v)
            }
        }
        ("RUNIC_HAMMER", UpgradeEvent::SpellGain { .. }) => {
            let (ts, amt) = (ctx.adjacent_enemies(ctx.owner), ctx.dmg_t(1));
            ctx.dmg_each(ts, amt, false)
        }
        ("BATTLEFIELD_MEMORIAL", UpgradeEvent::Death { unit, .. }) if *unit < PARTY_SIZE => {
            let ts: Vec<_> = ctx.living_champions().collect();
            !ts.is_empty() && {
                for t in ts {
                    ctx.grant_mod(t, 1);
                }
                ctx.gain_scroll_lvl(3);
                true
            }
        }
        ("SAINTHOOD", UpgradeEvent::Death { unit, .. })
            if ctx.unit(*unit).job.is_astral() && ctx.scratch() == 0 =>
        {
            ctx.set_scratch(1);
            ctx.b.units[ctx.owner].health = ctx.hp_t(1).min(ctx.unit(ctx.owner).max_health);
            ctx.grant_mod(ctx.owner, 1)
        }
        (
            "VENGEANCE",
            UpgradeEvent::Damage {
                target, raw_amount, ..
            },
        ) if *target < PARTY_SIZE
            && ctx.unit(*target).health != 0
            && *raw_amount >= ctx.dmg_t(1) =>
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
        ) if *value < 0 && *unit < PARTY_SIZE => source.is_some_and(|a| {
            a >= PARTY_SIZE && ctx.unit(a).job.is_astral() && ctx.unit(a).health != 0 && {
                let amt = ctx.dmg_t(1);
                ctx.dmg_each([a], amt, false)
            }
        }),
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
            && ctx.unit(*unit).health != 0
            && ctx.adj_pair(ctx.owner, *unit) =>
        {
            let (ts, amt) = (ctx.living_astrals(), ctx.dmg_t(1));
            ctx.dmg_each(ts, amt, false)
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
                .filter(|&i| ctx.unit(i).job.is_minion())
                .collect();
            ctx.exec_each(ts)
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
            let (ts, amt) = (ctx.adjacent_astrals(*unit), ctx.dmg_t(1));
            ctx.dmg_each(ts, amt, false)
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
            let (s, Some((m1, v1)), Some((m2, v2))) =
                ((*value).max(1), ctx.mod_template(1), ctx.mod_template(2))
            else {
                return false;
            };
            ctx.add_modifier(ctx.owner, m1, v1.saturating_mul(s));
            ctx.add_modifier(ctx.owner, m2, v2.saturating_mul(s));
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use crate::legend::LegendBattle;
    use crate::rng::Pcg32;
    use serde_json::Value;

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-knight_templar_bastion-oracle.jsonl");
    fn rec(c: &str, v: &str) -> Value {
        find_record(FIXTURE, c, v)
    }
    fn no_wave(r: &Value) -> LegendBattle {
        let (mut b, _) = build_deferred(r, true, true);
        for u in b.units_mut()[PARTY_SIZE..]
            .iter_mut()
            .filter(|u| u.job.is_minion())
        {
            u.health = 0;
        }
        b
    }

    #[test]
    fn templar_bastion_batch_matches_godot_oracle() {
        for pair in "brand/equipped brand/control shield_toss/equipped shield_toss/control mithril_mail/equipped mithril_mail/control deus_ex_machina/equipped deus_ex_machina/control helping_hand/equipped helping_hand/control meditation/equipped zeal/equipped oasis_crystal/equipped sadism/equipped sainthood/equipped frenzy/equipped indignation/equipped censor/non-templar censor/templar-control static_shield/equipped runic_hammer/equipped rune_of_resonance/equipped formation/one formation/two crumple/marked crumple/control shieldmaster/protected shieldmaster/control flametongue/equipped flametongue/control battlefield_memorial/equipped dance_of_death/below-threshold dance_of_death/control dance_of_death/kills en_garde/equipped ruby_vintage/equipped gleam/equipped gleam/control".split_ascii_whitespace() {
            let (c, v) = pair.split_once('/').unwrap();
            replay_oracle(&rec(c, v), OracleStyle::Templar);
        }
        assert_eq!(
            replay_oracle(&rec("night_watch", "equipped"), OracleStyle::Templar)
                .0
                .summons
                .skill_ids(0)
                .len(),
            replay_oracle(&rec("night_watch", "control"), OracleStyle::Templar)
                .0
                .summons
                .skill_ids(0)
                .len()
                + 3
        );
        let (b, _) = build_deferred(&rec("mithril_mail", "dead-astral"), true, true);
        let i = champion_index(&b, "BASTION_JOB");
        assert!(!b.units()[i].protect && b.units()[i].haste == 0);
        let r = rec("vengeance", "equipped");
        let (mut p, s) = (
            party_for_fixture(&r, true, true),
            r["seed"].as_u64().unwrap(),
        );
        let mut b =
            LegendBattle::from_party(setup_for(&r), Pcg32::new(s), Pcg32::new(s), &mut p).unwrap();
        let ac = champion_index(&b, "ACOLYTE_JOB");
        b.upgrade_damage(ac, 2, false);
        assert_eq!(b.units()[ac].revenge, 0);
        b.upgrade_damage(ac, 3, false);
        assert_eq!(b.units()[ac].revenge, 3);
        for (c, sp, prot) in [
            ("dispel", "SPELL_GUARD", true),
            ("spellblade", "SPELL_SMITE", false),
        ] {
            let (mut b, mut p) = build_deferred(&rec(c, "equipped"), true, true);
            let mut sl = *p.scrolls();
            sl[0] = None;
            p.set_scrolls_for_fixture(sl);
            b.sync_scroll_inventory(&p);
            b.cast_scroll(sp);
            if prot {
                assert!(b.units()[champion_index(&b, "BASTION_JOB")].protect);
                assert_eq!(
                    b.units()
                        .iter()
                        .filter(|u| u.job_id() == "AIR_MINION_JOB" && u.health == 0)
                        .count(),
                    1
                );
            } else {
                assert!((0..PARTY_SIZE).all(|i| b.units()[i].revenge == 3));
            }
        }
        let mut b = no_wave(&rec("barrier_burst", "equipped"));
        b.step(0).unwrap();
        assert!(
            unit_hp(&b, "GARGOYLE_JOB") == 5
                && !b.units()[champion_index(&b, "BASTION_JOB")].protect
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
