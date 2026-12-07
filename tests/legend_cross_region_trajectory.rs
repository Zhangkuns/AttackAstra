//! Cross-region trajectory replay: Bastion/Acolyte/Gladiator under the
//! Gladiator (WARCRY) leader.
//!
//! This is the P1 "different lineup, non-Acolyte leader, cross-region" case.
//! The committed fixture `tests/legend-cross-region-trajectory-oracle.jsonl`
//! was captured from the recovered build `27106769` with
//! `legend-roster-campaign` (see the `command`, `raw_log` and `raw_err` fields
//! in the trajectory row). It records four victories: region 0 encounter
//! 0/1/2 then region 1 encounter 0, so the region index changes 0 -> 1 at
//! battle 3. XP and levels are the engine's normal settlement; the camp after
//! battle 0 picks `TITANIC_STRENGTH`, which raises the Bastion's max and
//! current health from 10 to 14 for battles 1-3.
//!
//! Every frame asserted here is the original's own: legal-action mask before
//! the action, action id, champion/Astral coordinates, HP and used flag,
//! spawned-Astral/minion tile+HP rows, blocked tiles, scroll inventory,
//! Protect/Haste/SpeedUp flags, per-battle XP/level and the camp offers/pick.
//!
//! Note: `tests/legend-cross-region-oracle.jsonl` is the pre-existing compact
//! 12-battle canonical campaign fixture (`legend_cross_region_campaign_and_
//! summon_branches_match_original`), so this new trajectory has its own file
//! and does not overwrite it.

use astrals_sim::Outcome;
use astrals_sim::legend::{
    LEGEND_CONTINUE, LEGEND_OPEN_SCROLL, LEGEND_OPEN_SUMMON, LEGEND_OPEN_UPGRADE,
    LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LEGEND_SKIP_SCROLL, LegendCampaign, LegendPhase,
    LegendReward, LegendSetup, legend_champions,
};
use serde_json::{Value, json};

fn rows() -> Vec<Value> {
    include_str!("legend-cross-region-trajectory-oracle.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn row(kind: &str) -> Value {
    rows()
        .into_iter()
        .find(|row| row["kind"] == kind)
        .unwrap_or_else(|| panic!("missing {kind} row"))
}

fn battle_rows() -> Vec<Value> {
    let mut battles: Vec<Value> = rows()
        .into_iter()
        .filter(|row| row["kind"] == "battle")
        .collect();
    battles.sort_by_key(|row| row["index"].as_u64().unwrap());
    battles
}

fn camp_row(after_battle: usize) -> Option<Value> {
    rows().into_iter().find(|row| {
        row["kind"] == "camp" && row["after_battle"].as_u64() == Some(after_battle as u64)
    })
}

fn start_campaign(trajectory: &Value) -> LegendCampaign {
    let seed = trajectory["seed"].as_u64().unwrap();
    let leader = trajectory["leader"].as_u64().unwrap() as usize;
    let roster = trajectory["roster"].as_array().unwrap();
    let champions = legend_champions();
    let mut campaign = LegendCampaign::full_unlock(seed);
    for (role, id) in roster.iter().enumerate() {
        let id = id.as_str().unwrap();
        let index = champions
            .iter()
            .position(|champion| champion.id == id && champion.role == role)
            .unwrap_or_else(|| panic!("champion {id} for role {role}"));
        campaign.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
    }
    campaign.step(LEGEND_PICK_LEADER + leader as u16).unwrap();
    assert_eq!(campaign.phase(), LegendPhase::Battle);
    campaign
}

fn inventory(campaign: &LegendCampaign) -> Value {
    let party = campaign.party().unwrap();
    json!([
        party.scrolls(),
        party
            .equipped()
            .iter()
            .map(|upgrade| [upgrade.owner, upgrade.id])
            .collect::<Vec<_>>(),
        party.summons(),
    ])
}

fn assert_frame_state(campaign: &LegendCampaign, frame: &Value, label: &str) {
    let battle = campaign.battle();
    let state = frame["state"].as_array().unwrap();
    let roster_len = state[4].as_array().unwrap().len();
    let roster: Vec<Value> = battle.units()[..roster_len]
        .iter()
        .map(|unit| {
            let [x, y] = battle.board().coords[usize::from(unit.tile())];
            json!([x, y, unit.health(), u8::from(unit.used())])
        })
        .collect();
    assert_eq!(
        json!([
            battle.turn(),
            battle.outcome() as u8,
            battle.actions(),
            battle.overkill(),
            roster
        ]),
        frame["state"].clone(),
        "{label} state"
    );
    let mut minions: Vec<Value> = battle.units()[roster_len..]
        .iter()
        .filter(|unit| unit.health() != 0)
        .map(|unit| {
            match unit.job_id() {
                // Bomb/Soul and spawned non-minion Astrals keep their job id
                // in the oracle row; the probe only elides it for plain
                // minions.
                "THE_SOUL" => json!([unit.tile(), unit.health(), unit.job_id(), unit.max_health()]),
                "BOMB" => json!([unit.tile(), unit.health(), unit.job_id()]),
                _ if unit.is_minion() => json!([unit.tile(), unit.health()]),
                _ => json!([unit.tile(), unit.health(), unit.job_id()]),
            }
        })
        .collect();
    minions.sort_by_key(|row| row[0].as_u64().unwrap());
    assert_eq!(json!(minions), frame["minions"], "{label} minions");
    assert_eq!(
        battle.blocked_tiles() as u64,
        frame["blocked_tiles"].as_u64().unwrap(),
        "{label} blocked tiles"
    );
}

fn assert_scroll_state(campaign: &LegendCampaign, scroll: &Value, label: &str) {
    let party = campaign.party().unwrap();
    assert_eq!(
        json!(party.scrolls()),
        scroll["spells"],
        "{label} scroll inventory"
    );
    let champions = &campaign.battle().units()[..3];
    assert_eq!(
        json!(
            champions
                .iter()
                .map(|unit| unit.has_protect())
                .collect::<Vec<_>>()
        ),
        scroll["protect"],
        "{label} protect"
    );
    assert_eq!(
        json!(
            champions
                .iter()
                .map(|unit| unit.haste())
                .collect::<Vec<_>>()
        ),
        scroll["haste"],
        "{label} haste"
    );
}

fn assert_speed(campaign: &LegendCampaign, speed: &Value, label: &str) {
    let champions = &campaign.battle().units()[..3];
    assert_eq!(
        json!(
            champions
                .iter()
                .map(|unit| unit.speed_up())
                .collect::<Vec<_>>()
        ),
        speed["speed"],
        "{label} speed-up"
    );
}

fn replay_camp(campaign: &mut LegendCampaign, camp: &Value) {
    let actions: Vec<u16> = camp["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|action| action.as_u64().unwrap() as u16)
        .collect();
    let after = camp["after_battle"].as_u64().unwrap();
    let label = format!("camp after battle {after}");
    let mut index = 0;
    while index < actions.len() {
        let action = actions[index];
        assert!(
            campaign.legal_actions().any(|legal| legal == action),
            "{label}: action {action} not legal"
        );
        campaign.step(action).unwrap();
        match action {
            LEGEND_OPEN_SCROLL => {
                let choice = actions[index + 1];
                assert_eq!(choice, LEGEND_SKIP_SCROLL, "{label} scroll choice");
                let scroll = &camp["scroll"];
                let Some(LegendReward::Scrolls(offers)) = campaign.party().unwrap().reward() else {
                    panic!("{label}: expected scroll reward");
                };
                assert_eq!(json!(offers), scroll["offers"], "{label} scroll offers");
                assert!(campaign.legal_actions().any(|legal| legal == choice));
                campaign.step(choice).unwrap();
                index += 2;
            }
            LEGEND_OPEN_SUMMON => {
                let choice = actions[index + 1];
                assert!((114..117).contains(&choice), "{label} summon choice");
                let summon = &camp["summon"];
                let Some(LegendReward::Summons { owner, offers }) =
                    campaign.party().unwrap().reward()
                else {
                    panic!("{label}: expected summon reward");
                };
                assert_eq!(
                    json!(*owner as u64),
                    summon["owner"],
                    "{label} summon owner"
                );
                assert_eq!(json!(offers), summon["offers"], "{label} summon offers");
                assert!(campaign.legal_actions().any(|legal| legal == choice));
                campaign.step(choice).unwrap();
                index += 2;
            }
            LEGEND_OPEN_UPGRADE => {
                let choice = actions[index + 1];
                assert!((117..120).contains(&choice), "{label} upgrade choice");
                let upgrade = &camp["upgrade"];
                let Some(LegendReward::Upgrades(offers)) = campaign.party().unwrap().reward()
                else {
                    panic!("{label}: expected upgrade reward");
                };
                assert_eq!(
                    json!(
                        offers
                            .iter()
                            .map(|offer| [offer.owner, offer.id])
                            .collect::<Vec<_>>()
                    ),
                    upgrade["offers"],
                    "{label} upgrade offers"
                );
                assert!(campaign.legal_actions().any(|legal| legal == choice));
                campaign.step(choice).unwrap();
                index += 2;
            }
            LEGEND_CONTINUE => {
                index += 1;
                assert_eq!(index, actions.len(), "{label}: continue ends camp");
            }
            other => panic!("{label}: unexpected camp action {other}"),
        }
    }
    assert_eq!(
        inventory(campaign),
        camp["state"],
        "{label} final inventory"
    );
}

#[test]
fn bastion_acolyte_gladiator_cross_region_trajectory_matches_original() {
    let trajectory = row("trajectory");
    let seed = trajectory["seed"].as_u64().unwrap();
    assert_eq!(seed, 46);
    assert_eq!(
        trajectory["roster"],
        json!(["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"])
    );
    assert_eq!(trajectory["leader"], 2);
    assert_eq!(trajectory["leader_upgrade"], "WARCRY");
    assert_eq!(trajectory["is_acolyte_leader"], false);

    let setup = LegendSetup::from_seed(seed);
    let mut campaign = start_campaign(&trajectory);
    assert_eq!(campaign.party().unwrap().leader(), 2);
    assert_eq!(
        campaign.party().unwrap().jobs(),
        ["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"]
    );

    let mut regions = Vec::new();
    for battle_row in battle_rows() {
        let index = battle_row["index"].as_u64().unwrap() as usize;
        let (region, encounter) = campaign.location();
        assert_eq!(
            region,
            battle_row["region"].as_u64().unwrap() as usize,
            "battle {index} region"
        );
        assert_eq!(
            encounter,
            battle_row["encounter"].as_u64().unwrap() as usize,
            "battle {index} encounter"
        );
        assert_eq!(
            setup.encounter(region, encounter).unwrap().scenario_index as u64,
            battle_row["scenario_index"].as_u64().unwrap(),
            "battle {index} scenario"
        );
        assert_eq!(
            inventory(&campaign),
            battle_row["inventory"],
            "battle {index} start inventory"
        );
        assert_eq!(
            json!(
                campaign
                    .party()
                    .unwrap()
                    .equipped()
                    .iter()
                    .map(|upgrade| [upgrade.owner, upgrade.id])
                    .collect::<Vec<_>>()
            ),
            battle_row["equipped"],
            "battle {index} equipped"
        );
        regions.push(region);

        // The captured `start` row is the encounter's enemy list; the battle's
        // first roster rows must reveal those same units.
        let start = battle_row["start"].as_array().unwrap();
        assert_eq!(start[0].as_u64().unwrap(), seed);
        for expected in start[1].as_array().unwrap() {
            let job = expected[0].as_str().unwrap();
            let coords = expected[1].as_array().unwrap();
            let x = coords[0].as_i64().unwrap() as i8;
            let y = coords[1].as_i64().unwrap() as i8;
            let hp = expected[2].as_u64().unwrap() as u16;
            let unit = campaign.battle().units().iter().find(|unit| {
                let [ux, uy] = campaign.battle().board().coords[usize::from(unit.tile())];
                unit.job_id() == job && ux == x && uy == y
            });
            let unit = unit.unwrap_or_else(|| panic!("battle {index}: missing {job} at ({x},{y})"));
            assert_eq!(unit.health(), hp, "battle {index}: {job} start HP");
        }

        let actions: Vec<u16> = battle_row["actions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|action| action.as_u64().unwrap() as u16)
            .collect();
        let frames = battle_row["frames"].as_array().unwrap();
        let scrolls = battle_row["scrolls"].as_array().unwrap();
        let speeds = battle_row["speed"].as_array().unwrap();
        assert_eq!(frames.len(), actions.len() + 1);
        assert_eq!(scrolls.len(), frames.len());
        assert_eq!(speeds.len(), frames.len());

        for (offset, frame) in frames.iter().enumerate() {
            let frame_index = frame["i"].as_i64().unwrap();
            if let Some(action) = frame["action"].as_u64() {
                let expected_action = actions[offset - 1];
                assert_eq!(
                    action as u16, expected_action,
                    "battle {index} frame {frame_index}"
                );
                let legal: Vec<u16> = campaign.legal_actions().collect();
                assert_eq!(
                    json!(legal),
                    frame["legal"],
                    "battle {index} frame {frame_index} legal mask"
                );
                campaign.step(expected_action).unwrap();
            } else {
                assert_eq!(frame_index, -1, "battle {index} pre-action frame");
                assert_eq!(offset, 0);
            }
            let label = format!("battle {index} frame {frame_index}");
            assert_frame_state(&campaign, frame, &label);
            assert_scroll_state(&campaign, &scrolls[offset], &label);
            assert_speed(&campaign, &speeds[offset], &label);

            if frame_index == -1 && index == 0 {
                // Base Bastion max health before the camp upgrade.
                assert_eq!(campaign.battle().units()[0].max_health(), 10);
                assert_eq!(campaign.battle().units()[0].health(), 10);
            }
            if frame_index == -1 && index == 1 {
                // TITANIC_STRENGTH: +4 max health, applied at unit creation,
                // so the full-health Bastion starts battle 1 at 14/14.
                let bastion = &campaign.battle().units()[0];
                assert_eq!(bastion.health(), 14, "triggered TITANIC_STRENGTH health");
                assert_eq!(bastion.max_health(), 14, "triggered TITANIC_STRENGTH max");
                assert!(
                    campaign
                        .party()
                        .unwrap()
                        .equipped()
                        .iter()
                        .any(|upgrade| upgrade.owner == "BASTION_JOB"
                            && upgrade.id == "TITANIC_STRENGTH"),
                    "battle 1 must have the camp-picked upgrade equipped"
                );
            }
        }

        assert_eq!(
            campaign.battle().outcome(),
            Outcome::Victory,
            "battle {index}"
        );
        assert_eq!(
            campaign.progress().xp() as u64,
            battle_row["xp"].as_u64().unwrap(),
            "battle {index} XP"
        );
        assert_eq!(
            campaign.progress().level() as u64,
            battle_row["level"].as_u64().unwrap(),
            "battle {index} level"
        );
        assert_eq!(battle_row["outcome"], "victory");
        assert_eq!(campaign.phase(), LegendPhase::Camp);

        if let Some(camp) = camp_row(index) {
            replay_camp(&mut campaign, &camp);
        }
    }

    assert_eq!(regions, [0, 0, 0, 1], "region sequence");
    assert_eq!(campaign.location(), (1, 0));
    assert_eq!(campaign.progress().xp(), 192);
    assert_eq!(campaign.progress().level(), 3);

    // The trigger row must agree with the frames it was distilled from.
    let trigger = row("upgrade_trigger");
    assert_eq!(trigger["upgrade"], "TITANIC_STRENGTH");
    assert_eq!(trigger["owner"], "BASTION_JOB");
    assert_eq!(trigger["picked_after_battle"], 0);
    assert_eq!(trigger["triggers_in_battle"], 1);
    let battle1 = battle_rows();
    let frame = &battle1[1]["frames"][0];
    assert_eq!(
        frame["state"][4][0][2].as_u64().unwrap(),
        trigger["observed_current_health"].as_u64().unwrap()
    );
}
