//! Camp upgrades owned by ORACLE and SORCERER (36 ids).
use super::{
    BasicDamageCtx, DamageSource, Modifier, PARTY_SIZE, SkillKind, UpgradeCtx, UpgradeEvent, camp,
};
use crate::legend::battle::Job;
use crate::{BitIndexes, TILE_COUNT};

fn astral_kills(ctx: &UpgradeCtx<'_>, damaged: &[usize]) -> u16 {
    damaged
        .iter()
        .filter(|&&i| i >= PARTY_SIZE && ctx.unit(i).health == 0 && ctx.unit(i).job().is_astral())
        .count() as u16
}

fn empty_center_tiles(ctx: &mut UpgradeCtx<'_>, count: usize) -> Vec<usize> {
    let center = ctx.center_tile();
    let free = ((1u32 << TILE_COUNT) - 1) & !(ctx.occupancy() | ctx.blocked());
    let board = ctx.battle().board();
    let (mut selected, mut tiles) = (0u32, Vec::new());
    for radius in 1..5u8 {
        let mut choices: Vec<usize> = (0..TILE_COUNT)
            .filter(|&t| t != center && board.distance[center][t] <= radius)
            .chain([center])
            .filter(|&t| (free & !selected) & (1 << t) != 0)
            .collect();
        while tiles.len() < count && !choices.is_empty() {
            let t = choices.remove(ctx.rng_next() as usize % choices.len());
            selected |= 1 << t;
            tiles.push(t);
        }
        if tiles.len() == count {
            break;
        }
    }
    tiles
}

fn nearest_free_tile(ctx: &mut UpgradeCtx<'_>) -> Option<usize> {
    let free = ((1u32 << TILE_COUNT) - 1) & !(ctx.occupancy() | ctx.blocked());
    let champs: Vec<_> = ctx.living_champions().collect();
    if free == 0 || champs.is_empty() {
        return None;
    }
    let board = ctx.battle().board();
    let near = |t: usize| {
        champs
            .iter()
            .map(|&i| board.distance[t][usize::from(ctx.unit(i).tile)])
            .min()
            .unwrap_or(u8::MAX)
    };
    let best = BitIndexes(free).map(near).min()?;
    let ties: Vec<_> = BitIndexes(free).filter(|&t| near(t) == best).collect();
    ctx.random_of(&ties)
}

pub(super) fn apply_stats(_ctx: &mut UpgradeCtx<'_>) {}

pub(super) fn apply_abilities(ctx: &mut UpgradeCtx<'_>) {
    match ctx.id() {
        "FORGOTTEN_CIPHER" => ctx.add_level3_scroll_damage(ctx.damage_template(1).unwrap_or(0)),
        "DREAMCATCHER" => {
            for i in ctx.living_champions().collect::<Vec<_>>() {
                ctx.set_summons_repeatable(i, true);
            }
        }
        _ => {}
    }
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id(), event) {
        ("ABSORB_ELEMENTS", UpgradeEvent::UnitExecution { unit })
            if *unit >= PARTY_SIZE
                && *unit < ctx.units().len()
                && ctx.unit(*unit).health != 0
                && ctx.unit(*unit).job().is_astral() =>
        {
            ctx.gain_scroll("SPELL_BARRAGE");
            true
        }
        ("ATMOS", UpgradeEvent::SpellCast { .. }) => {
            let amt = ctx.damage_template(1).unwrap_or(0);
            if amt == 0 {
                return false;
            }
            let mut pool = ctx.living_enemies();
            let mut ts = Vec::new();
            while ts.len() < 3 && !pool.is_empty() {
                let i = ctx.rng_bounded(pool.len());
                ts.push((pool.remove(i), amt));
            }
            !ts.is_empty() && {
                ctx.damage_event(ts, false);
                true
            }
        }
        (
            "AURORA",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(_),
                astral_deaths,
                ..
            },
        ) if *actor < PARTY_SIZE && *astral_deaths > 0 => {
            for _ in 0..*astral_deaths {
                ctx.gain_scroll("SPELL_CHILL");
            }
            true
        }
        ("BLIZZARD", UpgradeEvent::SpellCast { damaged, .. }) => {
            let mark = ctx.mod_val(1, 1).max(0);
            let mut hit = false;
            for _ in 0..astral_kills(ctx, damaged) {
                let astrals = ctx.living_astrals();
                if astrals.is_empty() {
                    break;
                }
                for &i in &astrals {
                    ctx.add_modifier(i, Modifier::Mark, mark);
                }
                let ts: Vec<_> = astrals.iter().map(|&i| (i, ctx.unit(i).mark())).collect();
                ctx.damage_event(ts, false);
                hit = true;
            }
            hit
        }
        ("CELESTIAL_BEACON", UpgradeEvent::TurnStart) => {
            let astrals = ctx.living_astrals();
            if astrals.len() != 1 {
                return false;
            }
            let Some(tile) = empty_center_tiles(ctx, 1)
                .pop()
                .or_else(|| nearest_free_tile(ctx))
            else {
                return false;
            };
            let hp = ctx.health_template(1).unwrap_or(0);
            let g = ctx.spawn_minion(Job::Goblin, tile as u8, 16);
            ctx.unit_mut(g).health = hp;
            ctx.execute(astrals[0]);
            true
        }
        ("CONSULTATION", UpgradeEvent::MinionActionAggregate { deaths, .. }) => {
            if deaths
                .iter()
                .filter(|&&i| i >= PARTY_SIZE && ctx.unit(i).job().is_astral())
                .count()
                < 2
            {
                return false;
            }
            ctx.gain_scroll("SPELL_FORESIGHT");
            true
        }
        ("CONSULTATION", UpgradeEvent::SpellCast { damaged, .. }) => {
            if astral_kills(ctx, damaged) < 2 {
                return false;
            }
            ctx.gain_scroll("SPELL_FORESIGHT");
            true
        }
        (
            "ESPERS_MARK",
            UpgradeEvent::SkillExecution {
                actor,
                astral_deaths,
                ..
            },
        ) if *actor == ctx.owner && *astral_deaths > 0 => {
            for _ in 0..*astral_deaths {
                ctx.gain_scroll("SPELL_LIGHTNING_BOLT");
            }
            true
        }
        ("ICICLES", UpgradeEvent::SkillExecution { actor, .. })
            if *actor < PARTY_SIZE && ctx.unit(*actor).health != 0 =>
        {
            let thr = ctx.mod_val(1, 0).max(0) as u16;
            if thr == 0 || ctx.unit(*actor).revenge() < thr {
                return false;
            }
            ctx.add_modifier(*actor, Modifier::Fatigue, ctx.mod_val(2, 1).max(0));
            ctx.add_modifier(*actor, Modifier::Revenge, -(thr as i16));
            ctx.allow_move_again(*actor);
            true
        }
        (
            "IMPALE",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(_),
                dealt_damage: true,
                damaged,
                ..
            },
        ) if *actor < PARTY_SIZE => {
            let thr = ctx.health_template(1).unwrap_or(0);
            let mut ts = Vec::new();
            for &i in damaged {
                if i >= PARTY_SIZE
                    && !ts.contains(&i)
                    && ctx.unit(i).health != 0
                    && ctx.unit(i).health <= thr
                {
                    ts.push(i);
                }
            }
            for &i in &ts {
                ctx.execute(i);
            }
            !ts.is_empty()
        }
        ("SANDSTORM", UpgradeEvent::ObstacleDestruction { tiles }) if *tiles != 0 => {
            let amt = ctx.damage_template(1).unwrap_or(0);
            if amt == 0 {
                return false;
            }
            let mut hit = false;
            for _ in 0..tiles.count_ones() {
                let mut ts = Vec::new();
                let mins = ctx.living_minions();
                if let Some(i) = ctx.random_of(&mins) {
                    ts.push((i, amt));
                }
                let asts = ctx.living_astrals();
                if let Some(i) = ctx.random_of(&asts) {
                    ts.push((i, amt));
                }
                if ts.is_empty() {
                    break;
                }
                ctx.damage_event(ts, false);
                hit = true;
            }
            hit
        }
        (
            "SINGING_BOWL",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(_),
                ..
            },
        ) if *actor < PARTY_SIZE => {
            let asts = ctx.living_astrals();
            let Some(lo) = asts.iter().map(|&i| ctx.unit(i).health).min() else {
                return false;
            };
            let mut amt = ctx.damage_template(1).unwrap_or(0);
            if asts.len() == 1 {
                amt = amt.saturating_mul(2);
            }
            let ts: Vec<_> = asts
                .into_iter()
                .filter(|&i| ctx.unit(i).health == lo)
                .map(|i| (i, amt))
                .collect();
            !ts.is_empty() && {
                ctx.damage_event(ts, true);
                true
            }
        }
        ("THAW", UpgradeEvent::BattleStart) => {
            let ch: Vec<_> = ctx.living_champions().collect();
            ctx.random_of(&ch).is_some_and(|t| {
                ctx.add_modifier(t, Modifier::Fatigue, ctx.mod_val(1, 1).max(0));
                true
            })
        }
        (
            "THAW",
            UpgradeEvent::ModifierChange {
                unit,
                modifier: Modifier::Fatigue,
                value,
                ..
            },
        ) if *unit < PARTY_SIZE && *value < 0 && ctx.unit(*unit).health != 0 => {
            ctx.add_modifier(*unit, Modifier::SpeedUp, ctx.res_val(1, 1));
            true
        }
        ("TIMELESS_TOTEM", UpgradeEvent::TurnStart) if ctx.turn() == 3 => {
            ctx.spawn_minion_wave();
            ctx.gain_scroll_if_room("SPELL_CRYSTALLIZE");
            true
        }
        ("LEY_LINE", UpgradeEvent::TurnStart) => {
            let center = ctx.center_tile();
            let from = ctx.unit(ctx.owner).tile;
            if usize::from(from) == center {
                return false;
            }
            let occ = ctx
                .units()
                .iter()
                .position(|u| u.health != 0 && usize::from(u.tile) == center);
            if ctx.blocked() & (1 << center) != 0 {
                ctx.destroy_obstacles(1 << center);
            }
            ctx.unit_mut(ctx.owner).tile = center as u8;
            if let Some(o) = occ {
                ctx.unit_mut(o).tile = from;
            }
            true
        }
        (
            "DOUBLECAST",
            UpgradeEvent::SpellCast {
                power: 1,
                spell,
                deaths,
                ..
            },
        ) if *deaths > 0 => {
            let mut cast = false;
            for _ in 0..*deaths {
                if !ctx.battle().can_cast_scroll(spell) {
                    break;
                }
                ctx.battle_mut().cast_scroll(spell);
                cast = true;
            }
            cast
        }
        ("CHAIN_LIGHTNING", UpgradeEvent::SkillExecution { actor, moved, .. })
            if *actor < PARTY_SIZE && moved.contains(&ctx.owner) =>
        {
            let amt = ctx.damage_template(1).unwrap_or(0);
            if amt == 0 {
                return false;
            }
            let mut ts = Vec::new();
            for &i in moved {
                if i >= PARTY_SIZE && ctx.unit(i).health != 0 && !ts.contains(&i) {
                    ts.push(i);
                }
            }
            !ts.is_empty() && {
                ctx.damage_event(ts.into_iter().map(|i| (i, amt)).collect(), false);
                true
            }
        }
        (
            "FLOAT",
            UpgradeEvent::SkillExecution {
                actor, path_len, ..
            },
        ) if *actor == ctx.owner => {
            let need = ctx.res_val(1, 0);
            if need >= 0
                && i32::from(*path_len) >= i32::from(need)
                && ctx.battle().scroll_space_available()
            {
                ctx.gain_random_scroll(1);
            }
            false
        }
        ("POWER_SURGE", UpgradeEvent::SkillExecution { actor, damaged, .. })
            if *actor == ctx.owner =>
        {
            let thr = ctx
                .res_val(1, 0)
                .max(0)
                .saturating_sub(ctx.turn().saturating_sub(1) as i16);
            (damaged.len() as i16) >= thr && ctx.allow_move_again(ctx.owner)
        }
        ("LIBRARY_OBELISK", UpgradeEvent::SpellCast { power, .. }) if !ctx.turn_flag(0) => {
            let from = usize::from(ctx.unit(ctx.owner).tile);
            let asts = ctx.living_astrals();
            let board = ctx.battle().board();
            let Some(near) = asts
                .iter()
                .map(|&i| board.distance[from][usize::from(ctx.unit(i).tile)])
                .min()
            else {
                return false;
            };
            let ties: Vec<_> = asts
                .into_iter()
                .filter(|&i| board.distance[from][usize::from(ctx.unit(i).tile)] == near)
                .collect();
            let Some(t) = ctx.random_of(&ties) else {
                return false;
            };
            ctx.set_turn_flag(0);
            ctx.damage_event(vec![(t, *power)], false);
            true
        }
        (
            "RECALL",
            UpgradeEvent::SpellCast {
                spell,
                power,
                empty_scroll_slot: true,
                ..
            },
        ) if *power <= 1 && ctx.scratch() == 0 => {
            ctx.set_scratch(1);
            ctx.gain_scroll_if_room(spell);
            ctx.add_modifier(ctx.owner, Modifier::Fatigue, ctx.mod_val(1, 1).max(0));
            true
        }
        ("SCHISM", UpgradeEvent::SkillExecution { actor, moved, .. })
            if *actor < PARTY_SIZE && moved.len() >= 3 && ctx.battle().scroll_space_available() =>
        {
            ctx.gain_scroll_if_room("SPELL_CHAOS_BOLT");
            if ctx.battle().can_cast_scroll("SPELL_CHAOS_BOLT") {
                ctx.battle_mut().cast_scroll("SPELL_CHAOS_BOLT");
            }
            true
        }
        (
            "CONFLUENCE",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(id),
                ..
            },
        ) if *actor < PARTY_SIZE
            && *actor != ctx.owner
            && !ctx.summons_for(ctx.owner).contains(id) =>
        {
            ctx.grant_summon_skill(ctx.owner, id)
        }
        (
            "ASTRONOMY",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(used),
                ..
            },
        ) if *actor < PARTY_SIZE && ctx.unit(*actor).health != 0 => {
            let eq = ctx.summons_for(*actor);
            let Some(role) = ctx.unit(*actor).job().champion_role() else {
                return false;
            };
            let cands: Vec<_> = camp::draftable_summons_for_role(role)
                .filter(|s| !eq.contains(s))
                .collect();
            if cands.is_empty() {
                return false;
            }
            let pick = ctx.rng_next() as usize % cands.len();
            ctx.replace_summon_skill(*actor, used, cands[pick])
        }
        (
            "DREAMCATCHER",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(_),
                ..
            },
        ) if *actor < PARTY_SIZE
            && ctx.unit(*actor).health != 0
            && ctx.unit(*actor).summons_repeatable() =>
        {
            ctx.allow_summon_again(*actor);
            true
        }
        (
            "AVALANCHE",
            UpgradeEvent::SkillExecution {
                actor,
                skill: SkillKind::Summon(_),
                ..
            },
        ) if *actor < PARTY_SIZE => {
            let obs = empty_center_tiles(ctx, 1);
            let mut sp = empty_center_tiles(ctx, 1);
            if let Some(&t) = obs.first() {
                ctx.add_obstacles(1 << t);
                sp = empty_center_tiles(ctx, 1);
            }
            if let Some(&t) = sp.first() {
                ctx.spawn_minion(Job::BombMinion, t as u8, 2);
            }
            true
        }
        ("ICE_WITCH", UpgradeEvent::SkillExecution { actor, .. })
            if *actor < PARTY_SIZE
                && *actor != ctx.owner
                && ctx.unit(*actor).health != 0
                && ctx.battle().board().distance[usize::from(ctx.unit(ctx.owner).tile)]
                    [usize::from(ctx.unit(*actor).tile)]
                    <= 1
                && ctx.once_this_turn(0) =>
        {
            ctx.unit_mut(*actor).health = ctx.health_template(1).unwrap_or(0);
            ctx.allow_move_again(*actor);
            true
        }
        ("NIMBUS", UpgradeEvent::TurnStart) => {
            ctx.set_scratch(0);
            false
        }
        ("NIMBUS", UpgradeEvent::SpellCast { .. }) => {
            ctx.add_scratch(1);
            false
        }
        _ => false,
    }
}

pub(super) fn intercept(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent, amount: &mut u16) -> bool {
    let UpgradeEvent::Damage {
        target,
        amount: ev_amt,
        piercing,
        cause,
        ..
    } = event
    else {
        return false;
    };
    match ctx.id() {
        "COUNTERSPELL"
            if *target < PARTY_SIZE
                && *amount > 0
                && !*piercing
                && matches!(cause, DamageSource::Scroll(_)) =>
        {
            *amount = 0;
            true
        }
        "FLICKER"
            if *target == ctx.owner
                && *amount > 0
                && matches!(cause, DamageSource::Basic(a) | DamageSource::Summon(a) if *a < PARTY_SIZE && *a != ctx.owner) =>
        {
            *amount = 0;
            true
        }
        "OVERWATCH" if *target >= PARTY_SIZE && *ev_amt > 0 => {
            let u = ctx.unit(*target);
            if u.health != 0 && !u.job().is_minion() && (!u.protect || *piercing) {
                let dealt = if !*piercing && matches!(u.job(), Job::Gargoyle | Job::Lich) {
                    *ev_amt / 2
                } else {
                    *ev_amt
                };
                let mark = u.mark();
                if dealt >= u.health && mark >= 1 {
                    for i in ctx.living_astrals().into_iter().filter(|&i| i != *target) {
                        ctx.add_modifier(i, Modifier::Mark, mark as i16);
                    }
                }
            }
            false
        }
        "STATIC_DISCHARGE" if *target < PARTY_SIZE && *ev_amt > 0 && !*piercing => {
            let u = ctx.unit(*target);
            let dmg = ctx.damage_template(1).unwrap_or(0);
            if u.health != 0 && u.protect && dmg != 0 {
                let mut ts = Vec::new();
                let mins = ctx.living_minions();
                if let Some(i) = ctx.random_of(&mins) {
                    ts.push((i, dmg));
                }
                let asts = ctx.living_astrals();
                if let Some(i) = ctx.random_of(&asts) {
                    ts.push((i, dmg));
                }
                if !ts.is_empty() {
                    ctx.damage_event(ts, false);
                }
            }
            false
        }
        _ => false,
    }
}

pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    let Some(dest) = ctx.destination else { return };
    let occ = ctx
        .battle
        .units()
        .iter()
        .filter(|u| u.health != 0)
        .fold(0u32, |m, u| m | (1 << u.tile));
    let board = ctx.battle.board();
    match ctx.upgrade {
        Some("PROPHECY") => {
            let (mut rays, mut singles) = (0u32, 0u32);
            for ray in board.directional_rays[dest] {
                let hits = ray & occ;
                if hits != 0 {
                    rays += 1;
                    if hits.is_power_of_two() {
                        singles |= hits;
                    }
                }
            }
            let mult = if rays == 1 { 2 } else { 1 };
            for t in 0..TILE_COUNT {
                if ctx.damage[t] != 0 {
                    ctx.damage[t] = (if singles & (1 << t) != 0 { 2 } else { 3 }) * mult;
                }
            }
        }
        Some("NIMBUS") => {
            let Some(slot) = ctx
                .battle
                .upgrade_set()
                .entries()
                .iter()
                .position(|e| usize::from(e.owner) == ctx.actor && e.id() == "NIMBUS")
            else {
                return;
            };
            let scrolls = ctx
                .battle
                .upgrade_memory()
                .get(slot)
                .map_or(0, |m| m.scratch.max(0));
            let delta = 2 * (scrolls - 1);
            if delta == 0 {
                return;
            }
            for ray in board.directional_rays[dest] {
                if let Some(t) = BitIndexes(ray & occ).min_by_key(|&t| board.distance[dest][t]) {
                    ctx.damage[t] = (i32::from(ctx.damage[t]) + delta).max(0) as u16;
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
    use crate::legend::{LegendBattle, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    const FIXTURE: &str =
        include_str!("../../../tests/legend-upgrade-mage_oracle_sorcerer-oracle.jsonl");
    const SORC: [&str; 3] = ["TEMPLAR_JOB", "SORCERER_JOB", "GLADIATOR_JOB"];
    const ORACLE: [&str; 3] = ["TEMPLAR_JOB", "ORACLE_JOB", "GLADIATOR_JOB"];

    fn obs(id: &str) -> Value {
        FIXTURE
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .find(|r| r["id"] == id)
            .unwrap()["observations"]
            .clone()
    }
    fn new_b(
        roster: [&'static str; 3],
        upg: Option<(&'static str, &'static str)>,
        start: bool,
    ) -> (LegendBattle, LegendParty) {
        let setup = LegendSetup::from_seed(42).encounter(0, 0).unwrap();
        let mut p = LegendParty::new(42, roster, 0, false).unwrap();
        p.clear_summons_for_fixture();
        if let Some((o, id)) = upg {
            p.equip_for_fixture(o, id);
        }
        let mut b =
            LegendBattle::from_party_deferred(setup, Pcg32::new(42), Pcg32::new(42), &mut p)
                .unwrap();
        if start {
            b.start_turn_for_fixture();
        }
        (b, p)
    }
    fn cast(spell: &'static str, power: u16, deaths: u16, damaged: Vec<usize>) -> UpgradeEvent {
        UpgradeEvent::SpellCast {
            spell,
            power,
            dealt_damage: true,
            deaths,
            damaged,
            astral_hits: deaths,
            empty_scroll_slot: true,
        }
    }
    fn sk(
        actor: usize,
        skill: SkillKind,
        ad: u16,
        dmg: Vec<usize>,
        mv: Vec<usize>,
        pl: u8,
        dd: bool,
    ) -> UpgradeEvent {
        UpgradeEvent::SkillExecution {
            actor,
            skill,
            from_tile: 0,
            destination: 0,
            path_len: pl,
            dealt_damage: dd,
            deaths: ad,
            dead_units: vec![],
            moved: mv,
            damaged: dmg,
            astral_deaths: ad,
            minion_deaths: 0,
            friendly_fire: vec![],
            destroyed_obstacles: 0,
        }
    }
    fn e_hp(b: &LegendBattle) -> Vec<u16> {
        b.units()[PARTY_SIZE..].iter().map(|u| u.health).collect()
    }

    #[test]
    fn oracle_sorcerer_batch_matches_godot_oracle() {
        let mut seen = std::collections::BTreeSet::new();
        for l in FIXTURE.lines() {
            let r: Value = serde_json::from_str(l).unwrap();
            assert!(
                seen.insert(r["id"].as_str().unwrap().to_owned())
                    && r["seed"] == 42
                    && r["observations"].is_object()
            );
        }
        assert!(seen.len() >= 20);
        // Absorb Elements
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "ABSORB_ELEMENTS")), false);
        assert!(b.dispatch_upgrade_event(UpgradeEvent::UnitExecution { unit: PARTY_SIZE }));
        assert_eq!(
            b.take_upgrade_scrolls().len() as u64,
            obs("ABSORB_ELEMENTS")["executions"].as_u64().unwrap()
        );
        b.units_mut()[PARTY_SIZE].health = 0;
        assert!(!b.dispatch_upgrade_event(UpgradeEvent::UnitExecution { unit: PARTY_SIZE }));
        // Atmos
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "ATMOS")), true);
        b.units_mut()[PARTY_SIZE + 2].health = 0;
        let bef = e_hp(&b);
        assert!(b.dispatch_upgrade_event(cast("SPELL_BARRAGE", 3, 0, vec![])));
        let aft = e_hp(&b);
        assert_eq!(
            bef.iter().zip(&aft).filter(|(a, b)| a > b).count() as u64,
            obs("ATMOS")["hits"].as_u64().unwrap()
        );
        // Aurora & Avalanche & Blizzard & Chain Lightning & Confluence
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "AURORA")), false);
        let d = obs("AURORA")["astral_deaths"].as_u64().unwrap() as u16;
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
            d,
            vec![],
            vec![],
            0,
            true
        )));
        assert_eq!(
            b.take_upgrade_scrolls(),
            vec![obs("AURORA")["spell"].as_str().unwrap(); usize::from(d)]
        );
        assert!(!b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Basic(b.basic_skill(1)),
            1,
            vec![],
            vec![],
            0,
            true
        )));
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "AVALANCHE")), false);
        let bb = b.blocked_tiles().count_ones();
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
            0,
            vec![],
            vec![],
            0,
            false
        )));
        assert_eq!(
            (b.blocked_tiles().count_ones() - bb) as u64,
            obs("AVALANCHE")["obstacles"].as_u64().unwrap()
        );
        assert_eq!(
            b.units()
                .iter()
                .filter(|u| u.job() == Job::BombMinion && u.health == 2)
                .count() as u64,
            obs("AVALANCHE")["bombs"].as_u64().unwrap()
        );
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "BLIZZARD")), false);
        b.units_mut()[PARTY_SIZE].health = 5;
        b.units_mut()[PARTY_SIZE + 1].health = 5;
        b.units_mut()[PARTY_SIZE + 2].health = 0;
        assert!(b.dispatch_upgrade_event(cast(
            "SPELL_CHILL",
            1,
            obs("BLIZZARD")["iterations"].as_u64().unwrap() as u16,
            vec![PARTY_SIZE + 2]
        )));
        for i in PARTY_SIZE..PARTY_SIZE + 2 {
            assert_eq!(
                (b.units()[i].mark, b.units()[i].health),
                (
                    obs("BLIZZARD")["mark_added"].as_u64().unwrap() as u16,
                    5 - obs("BLIZZARD")["damage_each"].as_u64().unwrap() as u16
                )
            );
        }
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "CHAIN_LIGHTNING")), false);
        assert!(b.dispatch_upgrade_event(sk(
            0,
            SkillKind::Basic(b.basic_skill(0)),
            0,
            vec![],
            vec![1, PARTY_SIZE + 2],
            0,
            true
        )));
        assert_eq!(
            b.units()[PARTY_SIZE + 2].health,
            6 - obs("CHAIN_LIGHTNING")["dealt"].as_u64().unwrap() as u16
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "CONFLUENCE")), false);
        let s = leak(obs("CONFLUENCE")["skill"].as_str().unwrap());
        assert!(b.dispatch_upgrade_event(sk(0, SkillKind::Summon(s), 0, vec![], vec![], 0, false)));
        assert!(
            b.upgrade_summons_for(1).contains(&s)
                && !b.dispatch_upgrade_event(sk(
                    1,
                    SkillKind::Summon(s),
                    0,
                    vec![],
                    vec![],
                    0,
                    false
                ))
        );
        // Counterspell, Doublecast, Espers Mark, Flicker
        for (upg, key) in [
            (Some(("SORCERER_JOB", "COUNTERSPELL")), "champion_damage"),
            (None, "control_champion_damage"),
        ] {
            let (mut b, mut p) = new_b(SORC, upg, false);
            p.set_scrolls_for_fixture([Some("SPELL_SACRIFICE_1"), None, None, None]);
            b.sync_scroll_inventory(&p);
            let bef: Vec<_> = b.units()[..3].iter().map(|u| u.health).collect();
            p.cast_battle_scroll(&mut b, 0);
            let lost: Vec<_> = bef
                .iter()
                .zip(&b.units()[..3])
                .map(|(x, u)| x - u.health)
                .collect();
            let want = obs("COUNTERSPELL")[key].as_u64().unwrap() as u16;
            assert!(lost.iter().all(|&d| d == want));
        }
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "DOUBLECAST")), false);
        b.units_mut()[PARTY_SIZE + 2].health = 0;
        let bef = e_hp(&b);
        assert!(b.dispatch_upgrade_event(cast(
            "SPELL_CHILL",
            1,
            obs("DOUBLECAST")["recasts"].as_u64().unwrap() as u16,
            vec![PARTY_SIZE + 2]
        )));
        assert_eq!(
            bef.iter().zip(e_hp(&b)).map(|(a, b)| a - b).sum::<u16>(),
            obs("DOUBLECAST")["damage"].as_u64().unwrap() as u16
        );
        assert!(!b.dispatch_upgrade_event(cast("SPELL_BARRAGE", 2, 1, vec![])));
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "ESPERS_MARK")), false);
        let d = obs("ESPERS_MARK")["astral_deaths"].as_u64().unwrap() as u16;
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
            d,
            vec![],
            vec![],
            0,
            true
        )));
        assert_eq!(
            b.take_upgrade_scrolls()[0],
            obs("ESPERS_MARK")["spell"].as_str().unwrap()
        );
        for (upg, key) in [
            (Some(("SORCERER_JOB", "FLICKER")), "sorcerer_damage"),
            (None, "control_sorcerer_damage"),
        ] {
            let (mut b, _) = new_b(SORC, upg, true);
            b.step(12).unwrap();
            assert_eq!(
                8 - b.units()[1].health,
                obs("FLICKER")[key].as_u64().unwrap() as u16
            );
        }
        // Icicles, Impale, Ley Line, Library Obelisk, Nimbus, Overwatch, Prophecy
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "ICICLES")), false);
        b.units_mut()[0].revenge = obs("ICICLES")["threshold"].as_u64().unwrap() as u16;
        b.units_mut()[0].used = true;
        assert!(b.dispatch_upgrade_event(sk(
            0,
            SkillKind::Basic(b.basic_skill(0)),
            0,
            vec![],
            vec![],
            0,
            true
        )));
        assert!(b.units()[0].fatigue && b.units()[0].revenge == 0 && !b.units()[0].used);
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "IMPALE")), true);
        b.units_mut()[PARTY_SIZE + 3].health = 1;
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
            0,
            vec![PARTY_SIZE + 3],
            vec![],
            0,
            true
        )));
        assert_eq!(b.units()[PARTY_SIZE + 3].health, 0);
        let (b, _) = new_b(SORC, Some(("SORCERER_JOB", "LEY_LINE")), true);
        assert_eq!(
            json!(b.board().coords[usize::from(b.units()[1].tile)]),
            obs("LEY_LINE")["to"]
        );
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "LIBRARY_OBELISK")), false);
        let pw = obs("LIBRARY_OBELISK")["power"].as_u64().unwrap() as u16;
        assert!(
            b.dispatch_upgrade_event(cast("SPELL_BARRAGE", pw, 0, vec![]))
                && !b.dispatch_upgrade_event(cast("SPELL_BARRAGE", pw, 0, vec![]))
        );
        b.start_turn_for_fixture();
        assert!(b.dispatch_upgrade_event(cast("SPELL_BARRAGE", pw, 0, vec![])));
        // Nimbus & Prophecy basic damage
        let run_basic = |b: &mut LegendBattle, job, init: u16| {
            let s = b.basic_skill(1);
            let mut dmg = [0u16; TILE_COUNT];
            dmg[24] = init;
            let mut ctx = BasicDamageCtx {
                battle: b,
                actor: 1,
                job,
                upgrade: s.upgrade,
                area: 0,
                from_tile: 16,
                destination: Some(12),
                path_len: 0,
                piercing: false,
                moved: vec![],
                damage: &mut dmg,
            };
            adjust_basic_damage(&mut ctx);
            dmg[24]
        };
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "NIMBUS")), true);
        assert_eq!(
            run_basic(&mut b, Job::Sorcerer, 4),
            obs("NIMBUS")["base_damage"].as_u64().unwrap() as u16
        );
        for _ in 0..obs("NIMBUS")["scrolls"].as_u64().unwrap() {
            b.dispatch_upgrade_event(cast("SPELL_BARRAGE", 3, 0, vec![]));
        }
        assert_eq!(
            run_basic(&mut b, Job::Sorcerer, 4),
            obs("NIMBUS")["damage"].as_u64().unwrap() as u16
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "PROPHECY")), true);
        assert_eq!(
            run_basic(&mut b, Job::Oracle, 6),
            obs("PROPHECY")["damage"].as_u64().unwrap() as u16
        );
        assert_eq!(
            run_basic(&mut new_b(ORACLE, None, true).0, Job::Oracle, 6),
            obs("PROPHECY")["control_damage"].as_u64().unwrap() as u16
        );
        // Overwatch, Recall, Sandstorm, Singing Bowl, Static Discharge, Thaw, Celestial Beacon, Ice Witch, Float, Consultation, Astronomy, Dreamcatcher, Forgotten Cipher, Timeless Totem, Schism, Power Surge, Camp Scroll Merges
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "OVERWATCH")), false);
        let mk = obs("OVERWATCH")["mark"].as_u64().unwrap() as u16;
        b.units_mut()[PARTY_SIZE + 2].health = 1;
        b.units_mut()[PARTY_SIZE + 2].mark = mk;
        b.upgrade_damage(PARTY_SIZE + 2, 2, true);
        assert_eq!(
            (PARTY_SIZE..PARTY_SIZE + 2)
                .filter(|&i| b.units()[i].mark == mk)
                .count() as u64,
            obs("OVERWATCH")["copied_to"].as_u64().unwrap()
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "RECALL")), false);
        let sp = leak(obs("RECALL")["spell"].as_str().unwrap());
        assert!(
            b.dispatch_upgrade_event(cast(sp, 1, 0, vec![]))
                && b.units()[1].fatigue
                && b.take_upgrade_scrolls() == vec![sp]
                && !b.dispatch_upgrade_event(cast(sp, 1, 0, vec![]))
        );
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "SANDSTORM")), true);
        b.units_mut()[PARTY_SIZE + 2].health = 0;
        let (mb, ab) = (
            b.units()[PARTY_SIZE + 3..]
                .iter()
                .map(|u| u.health)
                .sum::<u16>(),
            b.units()[PARTY_SIZE..PARTY_SIZE + 2]
                .iter()
                .map(|u| u.health)
                .sum::<u16>(),
        );
        assert!(b.dispatch_upgrade_event(UpgradeEvent::ObstacleDestruction {
            tiles: (1 << 14) | (1 << 24)
        }));
        assert_eq!(
            (
                mb - b.units()[PARTY_SIZE + 3..]
                    .iter()
                    .map(|u| u.health)
                    .sum::<u16>(),
                ab - b.units()[PARTY_SIZE..PARTY_SIZE + 2]
                    .iter()
                    .map(|u| u.health)
                    .sum::<u16>()
            ),
            (
                obs("SANDSTORM")["minion_damage"].as_u64().unwrap() as u16,
                obs("SANDSTORM")["astral_damage"].as_u64().unwrap() as u16
            )
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "SINGING_BOWL")), false);
        let lo = obs("SINGING_BOWL")["lowest_health"].as_u64().unwrap() as u16;
        b.units_mut()[PARTY_SIZE].health = 10;
        b.units_mut()[PARTY_SIZE + 1].health = 8;
        b.units_mut()[PARTY_SIZE + 2].health = lo;
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
            0,
            vec![],
            vec![],
            0,
            true
        )));
        assert_eq!(
            b.units()[PARTY_SIZE + 2].health,
            lo - obs("SINGING_BOWL")["damage"].as_u64().unwrap() as u16
        );
        b.units_mut()[PARTY_SIZE].health = 0;
        b.units_mut()[PARTY_SIZE + 1].health = 0;
        let prev = b.units()[PARTY_SIZE + 2].health;
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
            0,
            vec![],
            vec![],
            0,
            true
        )));
        assert_eq!(
            prev - b.units()[PARTY_SIZE + 2].health,
            obs("SINGING_BOWL")["single_astral_damage"]
                .as_u64()
                .unwrap() as u16
        );
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "STATIC_DISCHARGE")), true);
        b.units_mut()[0].protect = true;
        let mb: u16 = b.units()[PARTY_SIZE + 3..].iter().map(|u| u.health).sum();
        b.upgrade_damage(0, 1, false);
        assert_eq!(
            mb - b.units()[PARTY_SIZE + 3..]
                .iter()
                .map(|u| u.health)
                .sum::<u16>(),
            obs("STATIC_DISCHARGE")["minion_damage"].as_u64().unwrap() as u16
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "THAW")), true);
        let f = (0..3).find(|&i| b.units()[i].fatigue).unwrap();
        assert!(b.dispatch_upgrade_event(UpgradeEvent::ModifierChange {
            unit: f,
            modifier: Modifier::Fatigue,
            value: -1,
            source: None
        }));
        assert_eq!(
            b.units()[f].speed_up,
            obs("THAW")["speed_up"].as_u64().unwrap() as u16
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "CELESTIAL_BEACON")), false);
        b.units_mut()[PARTY_SIZE].health = 0;
        b.units_mut()[PARTY_SIZE + 2].health = 0;
        b.start_turn_for_fixture();
        let g = b.units().iter().find(|u| u.job() == Job::Goblin).unwrap();
        assert_eq!(
            (g.health, g.max_health, b.units()[PARTY_SIZE + 1].health),
            (
                obs("CELESTIAL_BEACON")["goblin_health"].as_u64().unwrap() as u16,
                16,
                0
            )
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "ICE_WITCH")), false);
        b.units_mut()[0].tile = 11;
        b.units_mut()[0].health = 10;
        let s0 = b.basic_skill(0);
        assert!(b.dispatch_upgrade_event(sk(0, SkillKind::Basic(s0), 0, vec![], vec![], 0, false)));
        assert_eq!(
            (b.units()[0].health, b.units()[0].used),
            (obs("ICE_WITCH")["health"].as_u64().unwrap() as u16, false)
        );
        assert!(!b.dispatch_upgrade_event(sk(
            0,
            SkillKind::Basic(s0),
            0,
            vec![],
            vec![],
            0,
            false
        )));
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "FLOAT")), false);
        let pl = obs("FLOAT")["path_len"].as_u64().unwrap() as u8;
        b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Basic(b.basic_skill(1)),
            0,
            vec![],
            vec![],
            pl,
            false,
        ));
        assert_eq!(b.take_random_scroll_requests(), vec![1]);
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "CONSULTATION")), false);
        b.units_mut()[PARTY_SIZE].health = 0;
        b.units_mut()[PARTY_SIZE + 1].health = 0;
        assert!(
            b.dispatch_upgrade_event(cast(
                "SPELL_BARRAGE",
                3,
                2,
                vec![PARTY_SIZE, PARTY_SIZE + 1]
            )) && b.take_upgrade_scrolls() == vec!["SPELL_FORESIGHT"]
        );
        let setup = LegendSetup::from_seed(42).encounter(0, 0).unwrap();
        let mut p = LegendParty::new(42, ORACLE, 0, false).unwrap();
        p.clear_summons_for_fixture();
        p.add_summon_for_fixture(1, "SKILL_HEAVENS_SPEAR");
        p.equip_for_fixture("ORACLE_JOB", "ASTRONOMY");
        let mut b =
            LegendBattle::from_party_deferred(setup, Pcg32::new(42), Pcg32::new(42), &mut p)
                .unwrap();
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
            0,
            vec![],
            vec![],
            0,
            false
        )));
        assert!(
            b.upgrade_summons_for(1).len() == 1
                && b.upgrade_summons_for(1)[0] != "SKILL_HEAVENS_SPEAR"
        );
        let (mut b, _) = new_b(ORACLE, Some(("ORACLE_JOB", "DREAMCATCHER")), false);
        assert!(
            b.units()[1].summons_repeatable()
                && b.dispatch_upgrade_event(sk(
                    1,
                    SkillKind::Summon("SKILL_HEAVENS_SPEAR"),
                    0,
                    vec![],
                    vec![],
                    0,
                    false
                ))
        );
        for (upg, key) in [
            (None, "damage_control"),
            (
                Some(("SORCERER_JOB", "FORGOTTEN_CIPHER")),
                "damage_equipped",
            ),
        ] {
            let (mut b, mut p) = new_b(SORC, upg, false);
            b.units_mut()[PARTY_SIZE + 1].health = 0;
            b.units_mut()[PARTY_SIZE + 2].health = 0;
            p.set_scrolls_for_fixture([Some("SPELL_BARRAGE"), None, None, None]);
            b.sync_scroll_inventory(&p);
            let bef: u16 = e_hp(&b).iter().sum();
            p.cast_battle_scroll(&mut b, 0);
            assert_eq!(
                bef - e_hp(&b).iter().sum::<u16>(),
                2 * obs("FORGOTTEN_CIPHER")[key].as_u64().unwrap() as u16
            );
        }
        let (mut b, mut p) = new_b(ORACLE, Some(("ORACLE_JOB", "TIMELESS_TOTEM")), false);
        p.set_scrolls_for_fixture([None; 4]);
        b.sync_scroll_inventory(&p);
        b.start_turn_for_fixture();
        b.start_turn_for_fixture();
        let m0 = b.units()[PARTY_SIZE..]
            .iter()
            .filter(|u| u.job().is_minion())
            .count();
        b.start_turn_for_fixture();
        assert!(
            b.units()[PARTY_SIZE..]
                .iter()
                .filter(|u| u.job().is_minion())
                .count()
                > m0
                && b.take_upgrade_scrolls().contains(&"SPELL_CRYSTALLIZE")
        );
        let (mut b, mut p) = new_b(SORC, Some(("SORCERER_JOB", "SCHISM")), false);
        p.set_scrolls_for_fixture([None; 4]);
        b.sync_scroll_inventory(&p);
        let bef: u16 = e_hp(&b).iter().sum();
        assert!(b.dispatch_upgrade_event(sk(
            1,
            SkillKind::Basic(b.basic_skill(1)),
            0,
            vec![],
            vec![3, 4, 5],
            0,
            false
        )));
        assert!(
            b.take_upgrade_scrolls().contains(&"SPELL_CHAOS_BOLT")
                && e_hp(&b).iter().sum::<u16>() < bef
        );
        let (mut b, _) = new_b(SORC, Some(("SORCERER_JOB", "POWER_SURGE")), false);
        b.units_mut()[1].used = true;
        assert!(
            b.dispatch_upgrade_event(sk(
                1,
                SkillKind::Basic(b.basic_skill(1)),
                0,
                (3..9).collect(),
                vec![],
                0,
                false
            )) && !b.units()[1].used
        );
        for (roster, owner, upg, init, want) in [
            (
                ORACLE,
                "ORACLE_JOB",
                "COLD_SNAP",
                "SPELL_CHILL",
                "SPELL_FREEZE",
            ),
            (
                ORACLE,
                "ORACLE_JOB",
                "GALE",
                "SPELL_CHILL",
                "SPELL_WHITE_WIND",
            ),
            (
                SORC,
                "SORCERER_JOB",
                "STORM_CALL",
                "SPELL_LIGHTNING_BOLT",
                "SPELL_LIGHTNING_BOLT_2",
            ),
        ] {
            let mut p = LegendParty::new(42, roster, 0, false).unwrap();
            p.set_scrolls_for_fixture([Some(init), None, None, None]);
            p.equip_for_fixture(owner, upg);
            assert_eq!(p.scrolls()[0], Some(want));
        }
    }
}
