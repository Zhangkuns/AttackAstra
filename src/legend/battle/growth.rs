//! Original-oracle regression for cross-battle growth.

use super::frame_check::{ExtraFmt, assert_frame, draft_campaign};
use crate::legend::camp::LegendReward;
use crate::legend::campaign::{
    LEGEND_CONTINUE, LEGEND_OPEN_SCROLL, LEGEND_OPEN_SUMMON, LEGEND_OPEN_UPGRADE,
    LEGEND_PICK_SUMMON, LEGEND_PICK_UPGRADE, LegendPhase, legend_scroll_action,
};
use serde_json::{Value, json};

#[test]
fn cross_battle_growth_carries_camp_rewards_into_the_next_battle() {
    for line in include_str!("../../../tests/legend-growth-oracle.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let seed = record["seed"].as_u64().unwrap();
        let r: Vec<&str> = record["roster"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_str().unwrap())
            .collect();
        let mut game = draft_campaign(
            seed,
            [r[0], r[1], r[2]],
            record["leader"].as_u64().unwrap() as u16,
        );
        let mut camp = record["camp"].as_array().unwrap().iter();
        let battles = record["battles"].as_array().unwrap();
        for (encounter, expected) in battles.iter().enumerate() {
            for pair in expected.as_array().unwrap() {
                let (frame, scroll) = (&pair[0], &pair[1]);
                let label = format!("{} battle {encounter} frame {}", r.join("/"), frame[1]);
                if let Some(action) = frame[3].as_u64() {
                    assert_eq!(
                        json!(game.legal_actions().collect::<Vec<_>>()),
                        frame[2],
                        "legal {label}"
                    );
                    game.step(action as u16).unwrap();
                }
                assert_frame(game.battle(), frame, ExtraFmt::Full, &label);
                let champs = &game.battle().units()[..3];
                assert_eq!(
                    json!(game.party().unwrap().scrolls()),
                    scroll[2],
                    "scrolls {label}"
                );
                assert_eq!(
                    json!(champs.iter().map(|u| u.has_protect()).collect::<Vec<_>>()),
                    scroll[3],
                    "protect {label}"
                );
                assert_eq!(
                    json!(champs.iter().map(|u| u.haste()).collect::<Vec<_>>()),
                    scroll[4],
                    "haste {label}"
                );
            }
            if let Some(xp) = record["legend_xp"].get(encounter) {
                let x = game.battle().victory_xp().unwrap();
                assert_eq!(
                    json!([x.astrals, x.minions, x.overkill, x.survivors, x.efficiency]),
                    *xp
                );
                assert_eq!(
                    json!([game.progress().xp(), game.progress().level()]),
                    record["progress"][encounter]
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
                            panic!()
                        };
                        assert_eq!(json!(offers), entry[2], "scroll offers");
                        let a = legend_scroll_action(
                            entry[3].as_u64().unwrap() as usize,
                            entry[4].as_u64().unwrap() as u8,
                            entry[5].as_u64().unwrap() as u8,
                        )
                        .unwrap();
                        game.step(a).unwrap();
                    }
                    "upgrade" => {
                        game.step(LEGEND_OPEN_UPGRADE).unwrap();
                        let Some(LegendReward::Upgrades(offers)) = game.party().unwrap().reward()
                        else {
                            panic!()
                        };
                        assert_eq!(
                            json!(offers.iter().map(|u| [u.owner, u.id]).collect::<Vec<_>>()),
                            entry[2]
                        );
                        let idx = offers
                            .iter()
                            .position(|u| u.id == entry[3].as_str().unwrap())
                            .unwrap();
                        game.step(LEGEND_PICK_UPGRADE + idx as u16).unwrap();
                    }
                    "summon" => {
                        game.step(LEGEND_OPEN_SUMMON).unwrap();
                        let Some(LegendReward::Summons { owner, offers }) =
                            game.party().unwrap().reward()
                        else {
                            panic!()
                        };
                        assert_eq!(json!([owner, offers]), json!([entry[1], entry[2]]));
                        game.step(LEGEND_PICK_SUMMON + entry[3].as_u64().unwrap() as u16)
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
