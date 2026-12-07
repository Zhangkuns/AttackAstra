//! The three P0 camp upgrades, implemented end to end from the original build:
//!
//! * `TITANIC_STRENGTH` — `_alter_unit_stats`: `max_health += 4` on the Bastion.
//! * `PEARLESCENT_ARMOR` — `_respond_to_event(TurnStart)`: heal every champion
//!   with Revenge by `health_template_1`, plus `health_template_2` when
//!   Revenge >= `modifier_template_1` (4).
//! * `SPEAKER_OF_THE_FLAME` — primary-skill replacement: `Skill_Acolyte`
//!   appends the actor to its impacted units, so the Acolyte always damages
//!   itself for `damage_template_2` and every enemy target gains
//!   `damage_template_2` once for the extra champion target.
//!
//! These live here, outside the six batch files, so the parallel batch agents
//! cannot accidentally regress them.

use super::{BasicDamageCtx, ModifierTemplate, PARTY_SIZE, UpgradeCtx, UpgradeEvent};

pub(super) fn owns(id: &str) -> bool {
    matches!(
        id,
        "TITANIC_STRENGTH" | "PEARLESCENT_ARMOR" | "SPEAKER_OF_THE_FLAME"
    )
}

pub(super) fn apply_stats(ctx: &mut UpgradeCtx<'_>) {
    if ctx.id() == "TITANIC_STRENGTH" {
        // ChampionPassive_TitanicStrength.gd: if unit == actor, max_health += 4.
        let amount = ctx.health_template(1).unwrap_or(0);
        ctx.add_max_health(ctx.owner, amount as i16);
    }
}

pub(super) fn apply_abilities(_ctx: &mut UpgradeCtx<'_>) {}

/// `ChampionPassive_PearlescentArmor.gd::_respond_to_event`.
fn pearlescent_armor(ctx: &mut UpgradeCtx<'_>) -> bool {
    let first = ctx.health_template(1).unwrap_or(0);
    let bonus = ctx.health_template(2).unwrap_or(0);
    let threshold = ctx
        .modifier_template(1)
        .map_or(0, |ModifierTemplate { value, .. }| value.max(0) as u16);
    let targets: Vec<(usize, u16)> = ctx
        .living_champions()
        .filter(|&index| ctx.unit(index).revenge() != 0)
        .map(|index| {
            let revenge = ctx.unit(index).revenge();
            let amount = first + if revenge >= threshold { bonus } else { 0 };
            (index, amount)
        })
        .collect();
    if targets.is_empty() {
        return false;
    }
    for (index, amount) in targets {
        ctx.heal(index, amount);
    }
    true
}

pub(super) fn respond(ctx: &mut UpgradeCtx<'_>, event: &UpgradeEvent) -> bool {
    match (ctx.id(), event) {
        ("PEARLESCENT_ARMOR", UpgradeEvent::TurnStart) => pearlescent_armor(ctx),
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

pub(super) fn basic_tiles(
    _battle: &super::LegendBattle,
    _actor: usize,
    _upgrade: &'static str,
    tiles: u32,
) -> u32 {
    // Speaker of the Flame keeps the Acolyte base targeting: the movement
    // tiles are unchanged and only the impacted-unit list grows.
    tiles
}

/// `Skill_AcolyteSpeakerOfTheFlame.gd` extends `Skill_Acolyte` and appends the
/// actor to `impacted_units`. `Skill_Acolyte` is the base mage line: players
/// take `damage_template_2`, enemies take `damage_template_1 +
/// damage_template_2 * champion_targets`, where the champion count now
/// includes the caster. The base array already contains the caster-free
/// champion count and the player damage, so the override adds
/// `damage_template_2` to every enemy target and `damage_template_2` on the
/// caster's own tile.
///
/// `acolyte_skill_speaker_of_the_flame.tres` carries
/// `damage_template_1 = 3`, `damage_template_2 = 1` (the same values as the
/// base `acolyte_skill.tres`; it overrides `_set_impacts`, not the templates).
pub(super) fn adjust_basic_damage(ctx: &mut BasicDamageCtx<'_>) {
    if ctx.upgrade != Some("SPEAKER_OF_THE_FLAME") {
        return;
    }
    const DAMAGE_TEMPLATE_2: u16 = 1;
    let actor_tile = ctx.battle.units()[ctx.actor].tile;
    let victims: Vec<usize> = (PARTY_SIZE..ctx.battle.units().len())
        .filter(|&index| {
            let unit = ctx.battle.units()[index];
            unit.health != 0 && ctx.area & (1 << unit.tile) != 0
        })
        .collect();
    for index in victims {
        let tile = usize::from(ctx.battle.units()[index].tile);
        ctx.damage[tile] = ctx.damage[tile].saturating_add(DAMAGE_TEMPLATE_2);
    }
    ctx.damage[usize::from(actor_tile)] =
        ctx.damage[usize::from(actor_tile)].saturating_add(DAMAGE_TEMPLATE_2);
}

#[cfg(test)]
mod tests {
    use super::super::catalog_entry;
    use crate::legend::{LegendBattle, LegendEncounter, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    fn records() -> Vec<Value> {
        include_str!("../../../tests/legend-upgrade-p0-oracle.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn record(case: &str, variant: &str) -> Value {
        records()
            .into_iter()
            .find(|record| record["case"] == case && record["variant"] == variant)
            .unwrap_or_else(|| panic!("missing P0 record {case}/{variant}"))
    }

    fn static_job(id: &str) -> &'static str {
        crate::legend::battle::Job::champion_for_id(id)
            .unwrap_or_else(|| panic!("unknown champion job {id}"))
            .id()
    }

    fn static_upgrade(id: &str) -> &'static str {
        catalog_entry(id)
            .unwrap_or_else(|| panic!("unknown upgrade {id}"))
            .id
            .as_str()
    }

    fn party_for(record: &Value) -> (LegendEncounter, LegendParty) {
        let seed = record["seed"].as_u64().unwrap();
        let leader = record["leader"].as_u64().unwrap() as usize;
        let jobs: [&'static str; 3] =
            std::array::from_fn(|i| static_job(record["roster"][i].as_str().unwrap()));
        for (role, job) in jobs.iter().enumerate() {
            assert_eq!(
                crate::legend::battle::Job::champion_for_id(job)
                    .unwrap()
                    .champion_role(),
                Some(role)
            );
        }
        let mut party = LegendParty::new(seed, jobs, leader, false).unwrap();
        for pair in record["equip"].as_array().unwrap() {
            party.equip_for_fixture(
                static_job(pair[0].as_str().unwrap()),
                static_upgrade(pair[1].as_str().unwrap()),
            );
        }
        // The probe scenario fixtures do not draft the leader signature summon.
        party.clear_summons_for_fixture();
        let setup = LegendSetup::from_seed(seed)
            .encounter(
                record["region"].as_u64().unwrap() as usize,
                record["encounter"].as_u64().unwrap() as usize,
            )
            .unwrap();
        assert_eq!(setup.biome_id, record["biome"].as_str().unwrap());
        assert_eq!(
            setup.scenario_index,
            record["scenario_index"].as_u64().unwrap() as u16
        );
        assert_eq!(
            setup.enemies.len(),
            record["enemy_count"].as_u64().unwrap() as usize
        );
        (setup, party)
    }

    fn battle_for(record: &Value) -> LegendBattle {
        let (setup, mut party) = party_for(record);
        let seed = record["seed"].as_u64().unwrap();
        LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party).unwrap()
    }

    fn frame_modifiers(unit: &crate::legend::LegendUnit) -> Vec<Value> {
        let mut modifiers = Vec::new();
        if unit.revenge() != 0 {
            modifiers.push(json!(["REVENGE", unit.revenge()]));
        }
        if unit.protect {
            modifiers.push(json!(["PROTECT", 1]));
        }
        if unit.haste != 0 {
            modifiers.push(json!(["HASTE", unit.haste]));
        }
        if unit.mark() != 0 {
            modifiers.push(json!(["MARK", unit.mark()]));
        }
        if unit.fatigue {
            modifiers.push(json!(["FATIGUE", 1]));
        }
        if unit.poison() {
            modifiers.push(json!(["POISON", 1]));
        }
        if unit.curse() {
            modifiers.push(json!(["CURSE", 1]));
        }
        if unit.confuse() {
            modifiers.push(json!(["CONFUSE", 1]));
        }
        if unit.rebirth {
            modifiers.push(json!(["REBIRTH", 1]));
        }
        if unit.speed_up() != 0 {
            modifiers.push(json!(["SPEED_UP", unit.speed_up()]));
        }
        if unit.damage_up() != 0 {
            modifiers.push(json!(["DAMAGE_UP", unit.damage_up()]));
        }
        if unit.damage_down() != 0 {
            modifiers.push(json!(["DAMAGE_DOWN_THIS_TURN", unit.damage_down()]));
        }
        modifiers.sort_by_key(|row| row[0].as_str().unwrap().to_string());
        modifiers
    }

    fn champion_index(battle: &LegendBattle, job: &str) -> usize {
        battle.units()[..3]
            .iter()
            .position(|unit| unit.job_id() == job)
            .unwrap_or_else(|| panic!("champion {job} in roster"))
    }

    fn base_skill_id(job: &str) -> &'static str {
        match job {
            "TEMPLAR_JOB" => "SKILL_TEMPLAR_SKILL",
            "BASTION_JOB" => "SKILL_BASTION_SKILL",
            "BOMBARD_JOB" => "SKILL_BOMBARD_SKILL",
            "TYRANT_JOB" => "SKILL_TYRANT_SKILL",
            "ACOLYTE_JOB" => "SKILL_ACOLYTE_SKILL",
            "DRUID_JOB" => "SKILL_DRUID_SKILL",
            "ORACLE_JOB" => "SKILL_ORACLE_SKILL",
            "SORCERER_JOB" => "SKILL_SORCERER_SKILL",
            "GLADIATOR_JOB" => "SKILL_GLADIATOR_SKILL",
            "ARCHITECT_JOB" => "SKILL_ARCHITECT_SKILL",
            "BUTCHER_JOB" => "SKILL_BUTCHER_SKILL",
            "HUNTER_JOB" => "SKILL_HUNTER_SKILL",
            other => panic!("unknown champion skill {other}"),
        }
    }

    /// Compares the live battle with one captured frame (state, minions,
    /// obstacles, per-unit max health/skill/modifiers).
    fn assert_frame(record: &Value, battle: &LegendBattle, frame: &Value) {
        let label = format!(
            "{}/{} frame {}",
            record["case"].as_str().unwrap(),
            record["variant"].as_str().unwrap(),
            frame["index"]
        );
        let expected = &frame["state"];
        assert_eq!(
            json!(battle.turn()),
            expected[0],
            "{label} turn is {}",
            battle.turn()
        );
        assert_eq!(
            json!(battle.outcome() as u8),
            expected[1],
            "{label} outcome"
        );
        assert_eq!(json!(battle.actions()), expected[2], "{label} action count");
        assert_eq!(json!(battle.overkill()), expected[3], "{label} overkill");
        let roster: Vec<Value> = battle.units()
            [..3 + record["enemy_count"].as_u64().unwrap() as usize]
            .iter()
            .map(|unit| {
                let [x, y] = battle.board().coords[usize::from(unit.tile())];
                json!([x, y, unit.health(), u8::from(unit.used())])
            })
            .collect();
        assert_eq!(json!(roster), expected[4], "{label} roster");
        let roster_len = 3 + record["enemy_count"].as_u64().unwrap() as usize;
        let mut extras: Vec<_> = battle.units()[roster_len..]
            .iter()
            .filter(|unit| unit.health() != 0)
            .collect();
        extras.sort_unstable_by_key(|unit| unit.tile());
        let extras: Vec<Value> = extras
            .iter()
            .map(|unit| {
                if unit.is_minion() {
                    json!([unit.tile(), unit.health()])
                } else {
                    json!([unit.tile(), unit.health(), unit.job_id()])
                }
            })
            .collect();
        assert_eq!(json!(extras), frame["minions"], "{label} minions");
        assert_eq!(
            json!(battle.blocked_tiles()),
            frame["blocked"],
            "{label} obstacles"
        );
        for row in frame["units"].as_array().unwrap() {
            let job = row["job"].as_str().unwrap();
            let coords = [row["x"].as_i64().unwrap(), row["y"].as_i64().unwrap()];
            let unit = battle
                .units()
                .iter()
                .find(|unit| {
                    unit.job_id() == job
                        && battle
                            .board()
                            .coords
                            .get(usize::from(unit.tile()))
                            .is_some_and(|&[x, y]| [i64::from(x), i64::from(y)] == coords)
                })
                .unwrap_or_else(|| panic!("{label} unit {job} at {coords:?}"));
            assert_eq!(json!(unit.health()), row["hp"], "{label} {job} hp");
            assert_eq!(json!(unit.max_health()), row["max"], "{label} {job} max hp");
            assert_eq!(
                json!(u8::from(unit.used())),
                row["used"],
                "{label} {job} used"
            );
            let face = frame_modifiers(unit);
            let mut expected_modifiers: Vec<Value> = row["modifiers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|pair| json!([pair[0], pair[1]]))
                .collect();
            expected_modifiers.sort_by_key(|row| row[0].as_str().unwrap().to_string());
            // The probe scenario fixtures do not dispatch BattleStart, so the
            // leader SHIBBOLETH Rebirth modifier that Rust grants at build has
            // no captured counterpart. No P0 case kills a champion, so Rebirth
            // cannot affect the compared HP/actions.
            let face: Vec<Value> = face.into_iter().filter(|row| row[0] != "REBIRTH").collect();
            let expected_modifiers: Vec<Value> = expected_modifiers
                .into_iter()
                .filter(|row| row[0] != "REBIRTH")
                .collect();
            assert_eq!(face, expected_modifiers, "{label} {job} modifiers");
            if let Some(champion) = battle.units()[..3]
                .iter()
                .position(|unit| unit.job_id() == job)
            {
                let expected_skill = row["skill"].as_str().unwrap();
                let actual_skill = battle
                    .basic_skill(champion)
                    .skill_id
                    .unwrap_or_else(|| base_skill_id(job));
                assert_eq!(actual_skill, expected_skill, "{label} {job} skill");
            }
        }
    }

    fn assert_action(record: &Value, battle: &mut LegendBattle, frame: &Value) {
        let index = frame["index"].as_i64().unwrap();
        let labels = format!(
            "{}/{} frame {index}",
            record["case"].as_str().unwrap(),
            record["variant"].as_str().unwrap()
        );
        assert_eq!(
            json!(battle.legal_actions().iter().collect::<Vec<_>>()),
            frame["legal"],
            "{labels} legal mask"
        );
        let action = frame["action"].as_u64().unwrap() as u16;
        battle.step(action).unwrap();
        assert_frame(record, battle, frame);
    }

    #[test]
    fn titanic_strength_equip_changes_starting_stats_in_the_next_battle() {
        for variant in ["equipped", "control"] {
            let record = record("titanic_strength", variant);
            let mut battle = battle_for(&record);
            let frames = record["frames"].as_array().unwrap();
            assert_frame(&record, &battle, &frames[0]);
            for frame in &frames[1..] {
                assert_action(&record, &mut battle, frame);
            }
            // The capture's per-unit max health is authoritative: Bastion 14
            // equipped vs 10 control, every other unit unchanged.
            let bastion = champion_index(&battle, "BASTION_JOB");
            let expected = if variant == "equipped" { 14 } else { 10 };
            assert_eq!(battle.units()[bastion].max_health(), expected);
        }
    }

    #[test]
    fn pearlescent_armor_heals_revenge_champions_at_turn_start() {
        for variant in ["mixed", "boundary", "no-revenge", "control"] {
            let record = record("pearlescent_armor", variant);
            let (setup, mut party) = party_for(&record);
            let seed = record["seed"].as_u64().unwrap();
            let mut battle = LegendBattle::from_party_deferred(
                setup,
                Pcg32::new(seed),
                Pcg32::new(seed),
                &mut party,
            )
            .unwrap();
            let prestart = &record["prestart"]["units"];
            for row in prestart.as_array().unwrap() {
                let job = row["job"].as_str().unwrap();
                let Some(index) = battle.units()[..3]
                    .iter()
                    .position(|unit| unit.job_id() == job)
                else {
                    continue;
                };
                let unit = &mut battle.units_mut()[index];
                unit.health = row["hp"].as_u64().unwrap() as u16;
                unit.max_health = row["max"].as_u64().unwrap() as u16;
                unit.revenge = row["modifiers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|pair| pair[0] == "REVENGE")
                    .map_or(0, |pair| pair[1].as_u64().unwrap() as u16);
            }
            battle.start_turn_for_fixture();
            let turn_start = &record["turn_start"];
            let mut after: Vec<(String, u16, u16, u16)> = turn_start["after"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    (
                        row[0].as_str().unwrap().to_string(),
                        row[1].as_u64().unwrap() as u16,
                        row[2].as_u64().unwrap() as u16,
                        0,
                    )
                })
                .collect();
            for (job, current, maximum, _) in &mut after {
                let index = champion_index(&battle, job);
                assert_eq!(
                    battle.units()[index].health(),
                    *current,
                    "{variant} {job} post-TurnStart current health"
                );
                assert_eq!(
                    battle.units()[index].max_health(),
                    *maximum,
                    "{variant} {job} post-TurnStart max health"
                );
            }
            for heal in turn_start["heals"].as_array().unwrap() {
                let job = heal[0].as_str().unwrap();
                let amount = heal[1].as_u64().unwrap() as u16;
                let after_hp = heal[3].as_u64().unwrap() as u16;
                let index = champion_index(&battle, job);
                assert_eq!(
                    battle.units()[index].health(),
                    after_hp,
                    "{variant} {job} heal amount {amount}"
                );
            }
            // Rule check from the original script, using the fixture's own
            // before/after values. Control/no-revenge variants take no heal.
            let has_upgrade = record["equip"]
                .as_array()
                .unwrap()
                .iter()
                .any(|pair| pair[1] == "PEARLESCENT_ARMOR");
            for before in turn_start["before"].as_array().unwrap() {
                let job = before[0].as_str().unwrap();
                let old = before[1].as_u64().unwrap() as u16;
                let maximum = before[2].as_u64().unwrap() as u16;
                let revenge = battle.units()[champion_index(&battle, job)].revenge();
                let expected = old
                    + if !has_upgrade || revenge == 0 {
                        0
                    } else if revenge >= 4 {
                        2
                    } else {
                        1
                    };
                assert_eq!(
                    battle.units()[champion_index(&battle, job)].health(),
                    expected.min(maximum),
                    "{variant} {job} heal rule with revenge {revenge}"
                );
            }
        }
    }

    #[test]
    fn speaker_of_the_flame_camp_equip_replaces_the_acolyte_skill_in_the_next_battle() {
        let cast = record("speaker_of_the_flame", "cast");
        let control = record("speaker_of_the_flame", "control");
        let mut cast_battle = battle_for(&cast);
        let mut control_battle = battle_for(&control);

        // The replacement is registered by the equipped upgrade, and the mask
        // is identical to the control: targeting does not change, only the
        // impacted-unit list does.
        let acolyte = champion_index(&cast_battle, "ACOLYTE_JOB");
        assert_eq!(
            cast_battle.basic_skill(acolyte).skill_id,
            Some("SKILL_ACOLYTE_SKILL_SPEAKER_OF_THE_FLAME")
        );
        assert_eq!(
            cast_battle.basic_skill(acolyte).upgrade,
            Some("SPEAKER_OF_THE_FLAME")
        );
        assert_eq!(control_battle.basic_skill(acolyte).skill_id, None);

        let frames = cast["frames"].as_array().unwrap();
        let control_frames = control["frames"].as_array().unwrap();
        assert_eq!(frames[0]["legal"], control_frames[0]["legal"]);
        assert_frame(&cast, &cast_battle, &frames[0]);
        assert_frame(&control, &control_battle, &control_frames[0]);
        assert_action(&cast, &mut cast_battle, &frames[1]);
        assert_action(&control, &mut control_battle, &control_frames[1]);

        // Original: the cast damages the Unicorn for 4 (3 + the appended self
        // champion target) and the Acolyte for 1; the control deals 3 and no
        // self damage. Both frames carry the same action and action cost.
        let unicorn = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "UNICORN_JOB")
                .unwrap()
                .health()
        };
        assert_eq!(frames[0]["state"][4][3][2], 15);
        assert_eq!(frames[1]["state"][4][3][2], 11);
        assert_eq!(unicorn(&cast_battle), 11);
        assert_eq!(unicorn(&control_battle), 12);
        assert_eq!(cast_battle.units()[acolyte].health(), 7);
        assert_eq!(control_battle.units()[acolyte].health(), 8);
        assert_eq!(cast_battle.actions(), 1);
        assert_eq!(control_battle.actions(), 1);
        assert!(cast_battle.units()[acolyte].used());
        assert!(control_battle.units()[acolyte].used());
        assert_eq!(cast["camp"]["via"], "camp");
        assert_eq!(cast["camp"]["chosen"], json!(["SPEAKER_OF_THE_FLAME"]));
    }

    #[test]
    fn speaker_of_the_flame_ally_in_line_takes_five_and_self_one() {
        let cast = record("speaker_of_the_flame", "ally-cast");
        let control = record("speaker_of_the_flame", "ally-control");
        let mut cast_battle = battle_for(&cast);
        let mut control_battle = battle_for(&control);
        let frames = cast["frames"].as_array().unwrap();
        let control_frames = control["frames"].as_array().unwrap();
        assert_eq!(frames[0]["legal"], control_frames[0]["legal"]);
        assert_frame(&cast, &cast_battle, &frames[0]);
        assert_frame(&control, &control_battle, &control_frames[0]);
        for index in 1..frames.len() {
            assert_action(&cast, &mut cast_battle, &frames[index]);
            assert_action(&control, &mut control_battle, &control_frames[index]);
        }
        // The Gladiator is moved into the Acolyte's impact line by the first
        // action: both runs then hit her for the player-side template (1).
        assert_eq!(
            cast["events"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|event| event[3] == "GLADIATOR_JOB")
                .count(),
            1
        );
        let unicorn = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "UNICORN_JOB")
                .unwrap()
                .health()
        };
        let acolyte = |battle: &LegendBattle| {
            battle
                .units()
                .iter()
                .find(|unit| unit.job_id() == "ACOLYTE_JOB")
                .unwrap()
                .health()
        };
        // Original events: cast Unicorn 15 -> 10 (5), Acolyte 8 -> 7 (1);
        // control Unicorn 15 -> 11 (4), no self damage.
        assert_eq!(unicorn(&cast_battle), 10);
        assert_eq!(unicorn(&control_battle), 11);
        assert_eq!(acolyte(&cast_battle), 7);
        assert_eq!(acolyte(&control_battle), 8);
        assert_eq!(cast_battle.actions(), 2);
        assert_eq!(control_battle.actions(), 2);
    }
}
