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
    use super::super::catalog_entry;
    use super::super::test_util::*;
    use super::*;
    use crate::legend::{LegendBattle, LegendParty};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-knight_templar_bastion-oracle.jsonl");
    fn rec(case: &str, variant: &str) -> Value {
        find_record(FIXTURE, case, variant)
    }

    fn assert_frame(r: &Value, b: &LegendBattle, f: &Value) {
        let lbl = format!("{}/{} f{}", r["case"], r["variant"], f["index"]);
        let exp = &f["state"];
        assert_eq!(
            json!([b.turn(), b.outcome() as u8, b.actions(), b.overkill()]),
            json!([exp[0], exp[1], exp[2], exp[3]]),
            "{lbl}"
        );
        let n = PARTY_SIZE + r["enemy_count"].as_u64().unwrap() as usize;
        let roster: Vec<Value> = b.units()[..n]
            .iter()
            .map(|u| {
                let [x, y] = b.board().coords[usize::from(u.tile())];
                json!([x, y, u.health(), u8::from(u.used())])
            })
            .collect();
        assert_eq!(json!(roster), exp[4], "{lbl} roster");
        assert_eq!(
            json!(frame_extras(b, n, false)),
            f["minions"],
            "{lbl} minions"
        );
        assert_eq!(json!(b.blocked_tiles()), f["blocked"], "{lbl} blocked");
        for row in f["units"].as_array().unwrap() {
            let job = row["job"].as_str().unwrap();
            let xy = [row["x"].as_i64().unwrap(), row["y"].as_i64().unwrap()];
            let Some(u) = b.units().iter().find(|u| {
                u.job_id() == job
                    && b.board()
                        .coords
                        .get(usize::from(u.tile()))
                        .is_some_and(|&[x, y]| [i64::from(x), i64::from(y)] == xy)
            }) else {
                continue;
            };
            assert_eq!(
                json!([u.health(), u.max_health(), u8::from(u.used())]),
                json!([row["hp"], row["max"], row["used"]]),
                "{lbl} {job}"
            );
            let mut em: Vec<Value> = row["modifiers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| json!([p[0], p[1]]))
                .collect();
            em.sort_by(|a, b| a[0].as_str().cmp(&b[0].as_str()));
            assert_eq!(unit_modifiers(u, "DAMAGE_DOWN"), em, "{lbl} {job} mods");
            if let Some(c) = b.units()[..PARTY_SIZE]
                .iter()
                .position(|u| u.job_id() == job)
            {
                assert_eq!(
                    b.basic_skill(c)
                        .skill_id
                        .unwrap_or_else(|| base_skill_id(job)),
                    row["skill"].as_str().unwrap(),
                    "{lbl} {job} skill"
                );
                let mut eu: Vec<_> = row["passives"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|v| v.as_str())
                    .filter(|id| catalog_entry(id).is_some())
                    .collect();
                let mut au: Vec<_> = b
                    .upgrade_set()
                    .entries()
                    .iter()
                    .filter(|e| usize::from(e.owner) == c)
                    .map(|e| e.id())
                    .collect();
                eu.sort_unstable();
                au.sort_unstable();
                assert_eq!(au, eu, "{lbl} {job} upgrades");
            }
        }
    }

    fn assert_scrolls(r: &Value, party: &LegendParty, frame: i64) {
        if let Some(row) = r["scrolls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row[1].as_i64() == Some(frame))
        {
            assert_eq!(json!(party.scrolls()), row[2]);
        }
    }

    fn deferred(r: &Value) -> (LegendBattle, LegendParty) {
        let (setup, mut party) = (setup_for(r), party_for_fixture(r, true, true));
        let seed = r["seed"].as_u64().unwrap();
        let mut b = LegendBattle::from_party_deferred(
            setup,
            Pcg32::new(seed),
            Pcg32::new(seed),
            &mut party,
        )
        .unwrap();
        apply_presets(&mut b, &r["presets"], Some(false));
        b.start_turn_for_fixture();
        apply_presets(&mut b, &r["presets"], Some(true));
        (b, party)
    }

    fn replay(r: &Value) -> (LegendBattle, LegendParty) {
        let (mut b, mut party) = if r["presets"].as_array().unwrap().is_empty() {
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
        assert_frame(r, &b, &fs[0]);
        assert_scrolls(r, &party, -1);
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
                    let mut slots = *party.scrolls();
                    slots[slot] = None;
                    party.set_scrolls_for_fixture(slots);
                    b.sync_scroll_inventory(&party);
                    let rw = b.cast_scroll(id);
                    if let Some(fixed) = rw.fixed_scroll
                        && party.add_battle_scroll(fixed)
                    {
                        b.on_scroll_gained(fixed);
                    }
                    if let Some(pw) = rw.power
                        && let Some(d) = party.draw_scroll_for_upgrade(pw)
                        && party.add_battle_scroll(d)
                    {
                        b.on_scroll_gained(d);
                    }
                }
                a => b.cast_summon(a).unwrap(),
            }
            drain_scrolls(&mut b, &mut party);
            assert_frame(r, &b, f);
            assert_scrolls(r, &party, f["index"].as_i64().unwrap());
        }
        (b, party)
    }

    fn no_wave(r: &Value) -> LegendBattle {
        let (mut b, _) = deferred(r);
        for i in PARTY_SIZE..b.units().len() {
            if b.units()[i].job().is_minion() {
                b.units_mut()[i].health = 0;
            }
        }
        b
    }

    #[test]
    fn templar_bastion_batch_matches_godot_oracle() {
        for v in ["equipped", "control"] {
            let (b, _) = replay(&rec("brand", v));
            let loss = u16::from(v == "equipped");
            for (j, base) in [
                ("TEMPLAR_JOB", 10),
                ("ACOLYTE_JOB", 8),
                ("GLADIATOR_JOB", 9),
            ] {
                assert_eq!(b.units()[champion_index(&b, j)].max_health(), base - loss);
            }
            let (b, _) = replay(&rec("shield_toss", v));
            assert_eq!(
                unit_hp(&b, "BASTION_JOB"),
                if v == "equipped" { 9 } else { 7 }
            );
        }
        let (b, _) = replay(&rec("mithril_mail", "equipped"));
        let idx = champion_index(&b, "BASTION_JOB");
        assert!(b.units()[idx].has_protect() && b.units()[idx].haste() == 1);
        for v in ["control", "dead-astral"] {
            let (b, _) = if v == "control" {
                replay(&rec("mithril_mail", v))
            } else {
                deferred(&rec("mithril_mail", v))
            };
            let i = champion_index(&b, "BASTION_JOB");
            assert!(!b.units()[i].has_protect() && b.units()[i].haste() == 0);
        }
        let _ = replay(&rec("deus_ex_machina", "equipped"));
        assert_eq!(
            replay(&rec("deus_ex_machina", "control")).1.scrolls()[3],
            Some("SPELL_INFERNO")
        );
        assert_eq!(
            replay(&rec("helping_hand", "equipped")).1.scrolls()[3],
            Some("SPELL_GUARD")
        );
        assert_eq!(replay(&rec("helping_hand", "control")).1.scrolls()[3], None);
        assert_eq!(
            unit_hp(&replay(&rec("meditation", "equipped")).0, "BASTION_JOB"),
            5
        );
        let (b, _) = replay(&rec("zeal", "equipped"));
        let g = champion_index(&b, "GLADIATOR_JOB");
        assert_eq!((b.units()[g].haste(), b.units()[g].health()), (2, 3));
        let (b, _) = replay(&rec("oasis_crystal", "equipped"));
        assert!(b.units()[champion_index(&b, "ACOLYTE_JOB")].has_protect());
        let (b, _) = replay(&rec("sadism", "equipped"));
        assert_eq!(b.units()[champion_index(&b, "TEMPLAR_JOB")].speed_up(), 1);
        let (b, _) = replay(&rec("sainthood", "equipped"));
        let t = champion_index(&b, "TEMPLAR_JOB");
        assert!(b.units()[t].health() == 2 && b.units()[t].has_rebirth());
        assert_eq!(
            replay(&rec("frenzy", "equipped")).1.scrolls()[3],
            Some("SPELL_LUNGE")
        );
        assert_eq!(
            replay(&rec("indignation", "equipped")).0.units()
                [champion_index(&replay(&rec("indignation", "equipped")).0, "TEMPLAR_JOB")]
            .revenge(),
            1
        );
        // Vengeance
        let r = rec("vengeance", "equipped");
        let (setup, mut p) = (setup_for(&r), party_for_fixture(&r, true, true));
        let s = r["seed"].as_u64().unwrap();
        let mut b = LegendBattle::from_party(setup, Pcg32::new(s), Pcg32::new(s), &mut p).unwrap();
        let ac = champion_index(&b, "ACOLYTE_JOB");
        b.upgrade_damage(ac, 2, false);
        assert_eq!(b.units()[ac].revenge(), 0);
        b.upgrade_damage(ac, 3, false);
        assert_eq!(b.units()[ac].revenge(), 3);
        // Censor, Static Shield, Dispel, Runic Hammer, Rune of Resonance, Spellblade
        assert_eq!(
            replay(&rec("censor", "non-templar")).0.units()[0].revenge(),
            1
        );
        assert_eq!(
            replay(&rec("censor", "templar-control")).0.units()[0].revenge(),
            0
        );
        assert_eq!(
            unit_hp(&replay(&rec("static_shield", "equipped")).0, "GARGOYLE_JOB"),
            5
        );
        let (mut b, mut p) = deferred(&rec("dispel", "equipped"));
        let mut sl = *p.scrolls();
        sl[0] = None;
        p.set_scrolls_for_fixture(sl);
        b.sync_scroll_inventory(&p);
        b.cast_scroll("SPELL_GUARD");
        assert!(b.units()[champion_index(&b, "BASTION_JOB")].has_protect());
        assert_eq!(
            b.units()
                .iter()
                .filter(|u| u.job_id() == "AIR_MINION_JOB" && u.health() == 0)
                .count(),
            1
        );
        assert_eq!(
            unit_hp(&replay(&rec("runic_hammer", "equipped")).0, "GARGOYLE_JOB"),
            4
        );
        let (b, _) = replay(&rec("rune_of_resonance", "equipped"));
        assert_eq!(unit_hp(&b, "GARGOYLE_JOB"), 4);
        assert_eq!(
            b.units()
                .iter()
                .filter(|u| u.job_id() == "AIR_MINION_JOB" && u.health() == 0)
                .count(),
            1
        );
        let (mut b, mut p) = deferred(&rec("spellblade", "equipped"));
        let mut sl = *p.scrolls();
        sl[0] = None;
        p.set_scrolls_for_fixture(sl);
        b.sync_scroll_inventory(&p);
        b.cast_scroll("SPELL_SMITE");
        for i in 0..PARTY_SIZE {
            assert_eq!(b.units()[i].revenge(), 3);
        }
        // Formation, Barrier Burst, Dawn Mirror, Crumple, Shieldmaster, Flametongue
        assert_eq!(
            replay(&rec("formation", "one")).1.scrolls()[3],
            Some("SPELL_CALM")
        );
        assert_eq!(
            camp::scroll_power(replay(&rec("formation", "two")).1.scrolls()[3].unwrap()),
            3
        );
        let mut b = no_wave(&rec("barrier_burst", "equipped"));
        b.step(0).unwrap();
        assert_eq!(unit_hp(&b, "GARGOYLE_JOB"), 5);
        assert!(!b.units()[champion_index(&b, "BASTION_JOB")].has_protect());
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
        assert_eq!(
            unit_hp(&replay(&rec("crumple", "marked")).0, "GARGOYLE_JOB"),
            1
        );
        assert_eq!(
            unit_hp(&replay(&rec("crumple", "control")).0, "GARGOYLE_JOB"),
            4
        );
        assert_eq!(
            unit_hp(&replay(&rec("shieldmaster", "protected")).0, "GARGOYLE_JOB"),
            3
        );
        assert_eq!(
            unit_hp(&replay(&rec("shieldmaster", "control")).0, "GARGOYLE_JOB"),
            4
        );
        let (b, _) = replay(&rec("flametongue", "equipped"));
        assert_eq!(unit_hp(&b, "ACOLYTE_JOB"), 5);
        assert_eq!(
            b.basic_skill(champion_index(&b, "TEMPLAR_JOB")).skill_id,
            Some("SKILL_TEMPLAR_SKILL_FLAMETONGUE")
        );
        assert_eq!(
            unit_hp(&replay(&rec("flametongue", "control")).0, "ACOLYTE_JOB"),
            6
        );
        // Battlefield Memorial, Dance of Death, Night Watch, En Garde, Ruby Vintage, Gleam
        let (b, p) = replay(&rec("battlefield_memorial", "equipped"));
        assert_eq!(unit_hp(&b, "ACOLYTE_JOB"), 0);
        assert_eq!(camp::scroll_power(p.scrolls()[3].unwrap()), 3);
        for v in ["below-threshold", "control"] {
            let (b, _) = replay(&rec("dance_of_death", v));
            assert!(b.units()[champion_index(&b, "TEMPLAR_JOB")].used() && b.actions() == 1);
        }
        let (b, _) = replay(&rec("dance_of_death", "kills"));
        assert!(!b.units()[champion_index(&b, "TEMPLAR_JOB")].used());
        assert_eq!(
            replay(&rec("night_watch", "equipped"))
                .0
                .upgrade_summons_for(0)
                .len(),
            replay(&rec("night_watch", "control"))
                .0
                .upgrade_summons_for(0)
                .len()
                + 3
        );
        assert_eq!(
            replay(&rec("en_garde", "equipped")).1.scrolls()[3],
            Some("SPELL_INTIMIDATE")
        );
        assert_eq!(
            replay(&rec("ruby_vintage", "equipped")).1.scrolls()[3],
            Some("SPELL_INNER_FIRE")
        );
        let (b, _) = replay(&rec("gleam", "equipped"));
        let t = b.units()[champion_index(&b, "TEMPLAR_JOB")];
        assert!(t.fatigue && t.confuse && t.haste() == 2 && t.revenge() == 2);
        let (b, _) = replay(&rec("gleam", "control"));
        let t = b.units()[champion_index(&b, "TEMPLAR_JOB")];
        assert!(t.fatigue && t.confuse && t.haste() == 0 && t.revenge() == 0);
    }
}
