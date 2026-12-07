//! Original-oracle regression for cross-battle growth: a camp reward (scroll and
//! an implemented upgrade) acquired after one battle and carried into the next.
//! The fixture is captured from the Godot build with
//! `tools/run-oracle.sh legend-linked-roster ...` (see `.local/legend-growth/`).

use crate::legend::camp::LegendReward;
use crate::legend::campaign::{
    LEGEND_CONTINUE, LEGEND_OPEN_SCROLL, LEGEND_OPEN_UPGRADE, LEGEND_PICK_CHAMPION,
    LEGEND_PICK_LEADER, LEGEND_PICK_UPGRADE, LegendPhase, legend_scroll_action,
};
use crate::legend::{LegendBattle, LegendCampaign, LegendSetup, legend_champions};
use serde_json::{Value, json};

#[test]
fn cross_battle_growth_carries_camp_rewards_into_the_next_battle() {
    for line in include_str!("../../../tests/legend-growth-oracle.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let seed = record["seed"].as_u64().unwrap();
        let roster: Vec<&str> = record["roster"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_str().unwrap())
            .collect();
        let leader = record["leader"].as_u64().unwrap() as u16;
        let mut game = LegendCampaign::full_unlock(seed);
        for id in &roster {
            let index = legend_champions()
                .iter()
                .position(|champion| champion.id == *id)
                .unwrap();
            game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
        }
        game.step(LEGEND_PICK_LEADER + leader).unwrap();
        let mut camp = record["camp"].as_array().unwrap().iter();
        let battles = record["battles"].as_array().unwrap();
        for (encounter, expected) in battles.iter().enumerate() {
            for pair in expected.as_array().unwrap() {
                let frame = &pair[0];
                let scroll = &pair[1];
                let label = format!("{} battle {encounter} frame {}", roster.join("/"), frame[1]);
                if let Some(action) = frame[3].as_u64() {
                    assert_eq!(
                        json!(game.legal_actions().collect::<Vec<_>>()),
                        frame[2],
                        "legal mask {label}"
                    );
                    game.step(action as u16).unwrap();
                }
                assert_frame_state(game.battle(), seed, encounter, frame, &label);
                let champions = &game.battle().units()[..3];
                assert_eq!(
                    json!(game.party().unwrap().scrolls()),
                    scroll[2],
                    "scroll inventory {label}"
                );
                assert_eq!(
                    json!(
                        champions
                            .iter()
                            .map(|unit| unit.has_protect())
                            .collect::<Vec<_>>()
                    ),
                    scroll[3],
                    "protect {label}"
                );
                assert_eq!(
                    json!(
                        champions
                            .iter()
                            .map(|unit| unit.haste())
                            .collect::<Vec<_>>()
                    ),
                    scroll[4],
                    "haste {label}"
                );
            }
            if let Some(xp) = record["legend_xp"].get(encounter) {
                let result = game.battle().victory_xp().unwrap();
                assert_eq!(
                    json!([
                        result.astrals,
                        result.minions,
                        result.overkill,
                        result.survivors,
                        result.efficiency
                    ]),
                    *xp,
                    "victory XP {roster:?} battle {encounter}"
                );
                assert_eq!(
                    json!([game.progress().xp(), game.progress().level()]),
                    record["progress"][encounter],
                    "progress {roster:?} battle {encounter}"
                );
            }
            if encounter + 1 == battles.len() {
                break;
            }
            assert_eq!(game.phase(), LegendPhase::Camp);
            for entry in camp.next().expect("camp entries").as_array().unwrap() {
                match entry[0].as_str().unwrap() {
                    "scroll" => {
                        game.step(LEGEND_OPEN_SCROLL).unwrap();
                        let Some(LegendReward::Scrolls(offers)) = game.party().unwrap().reward()
                        else {
                            panic!("expected scroll offers");
                        };
                        assert_eq!(json!(offers), entry[2], "scroll offers");
                        let action = legend_scroll_action(
                            entry[3].as_u64().unwrap() as usize,
                            entry[4].as_u64().unwrap() as u8,
                            entry[5].as_u64().unwrap() as u8,
                        )
                        .unwrap();
                        game.step(action).unwrap();
                    }
                    "upgrade" => {
                        game.step(LEGEND_OPEN_UPGRADE).unwrap();
                        let Some(LegendReward::Upgrades(offers)) = game.party().unwrap().reward()
                        else {
                            panic!("expected upgrade offers");
                        };
                        assert_eq!(
                            json!(offers.iter().map(|u| [u.owner, u.id]).collect::<Vec<_>>()),
                            entry[2],
                            "upgrade offers"
                        );
                        let chosen = entry[3].as_str().unwrap();
                        let index = offers.iter().position(|u| u.id == chosen).unwrap();
                        game.step(LEGEND_PICK_UPGRADE + index as u16).unwrap();
                    }
                    "summon" => {
                        game.step(crate::legend::LEGEND_OPEN_SUMMON).unwrap();
                        let Some(LegendReward::Summons { owner, offers }) =
                            game.party().unwrap().reward()
                        else {
                            panic!("expected summon offers");
                        };
                        assert_eq!(
                            json!([owner, offers]),
                            json!([entry[1], entry[2]]),
                            "summon offers"
                        );
                        game.step(
                            crate::legend::LEGEND_PICK_SUMMON + entry[3].as_u64().unwrap() as u16,
                        )
                        .unwrap();
                    }
                    other => panic!("unknown camp entry {other}"),
                }
            }
            if game.phase() == LegendPhase::Camp {
                game.step(LEGEND_CONTINUE).unwrap();
            }
            assert_eq!(game.phase(), LegendPhase::Battle);
        }
    }
}

fn assert_frame_state(
    battle: &LegendBattle,
    seed: u64,
    encounter: usize,
    expected: &Value,
    label: &str,
) {
    let roster_len = 3 + LegendSetup::from_seed(seed)
        .encounter(0, encounter)
        .unwrap()
        .enemies
        .len();
    let roster: Vec<_> = battle.units()[..roster_len]
        .iter()
        .map(|unit| {
            let [x, y] = battle.board().coords[unit.tile() as usize];
            json!([x, y, unit.health(), u8::from(unit.used())])
        })
        .collect();
    let mut minions: Vec<_> = battle.units()[roster_len..]
        .iter()
        .filter(|unit| unit.health() != 0)
        .map(|unit| {
            let tile = unit.tile();
            let row = if unit.job_id() == "THE_SOUL" {
                json!([tile, unit.health(), unit.job_id(), unit.max_health()])
            } else if unit.job_id() == "BOMB_MINION" {
                json!([tile, unit.health(), unit.job_id()])
            } else if unit.is_minion() {
                json!([tile, unit.health()])
            } else {
                json!([tile, unit.health(), unit.job_id()])
            };
            (tile, row)
        })
        .collect();
    minions.sort_unstable_by_key(|entry| entry.0);
    let minions: Vec<_> = minions.into_iter().map(|entry| entry.1).collect();
    assert_eq!(
        json!([
            battle.turn(),
            battle.outcome() as u8,
            battle.actions(),
            battle.overkill(),
            roster
        ]),
        expected[4],
        "state {label}"
    );
    assert_eq!(json!(minions), expected[5], "minions {label}");
    assert_eq!(
        json!(battle.blocked_tiles()),
        expected[6],
        "obstacles {label}"
    );
}
