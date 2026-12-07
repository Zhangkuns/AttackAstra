//! P1-A (Soul/Bomb response order) & P1-B (two-battle cross-camp trajectory) oracle tests.
#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use crate::legend::battle::Job;
    use crate::legend::campaign::{
        LEGEND_CONTINUE, LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LEGEND_PICK_SCROLL,
        LEGEND_PICK_UPGRADE, LEGEND_SKIP_SCROLL, LegendCampaign, LegendPhase,
    };
    use crate::legend::{LegendBattle, LegendParty, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    fn parse_rows(raw: &str) -> Vec<Value> {
        raw.lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn victory_race_bomb_before_soul_wins_with_five_overkill() {
        let cap = parse_rows(include_str!(
            "../../../tests/legend-p1-chain-bomb-soul-oracle.jsonl"
        ))
        .into_iter()
        .find(|r| r["kind"] == "capture" && r["id"] == "victory-race")
        .unwrap();
        let seed = cap["seed"].as_u64().unwrap();
        let mut party = LegendParty::new(
            seed,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            0,
            false,
        )
        .unwrap();
        party.equip_for_fixture("ACOLYTE_JOB", static_upgrade("FASTING"));
        party.clear_summons_for_fixture();
        let setup = LegendSetup::from_seed(seed).encounter(0, 0).unwrap();
        let mut b = LegendBattle::from_party(setup, Pcg32::new(seed), Pcg32::new(seed), &mut party)
            .unwrap();
        for u in b.units_mut().iter_mut().filter(|u| u.job().is_astral()) {
            u.health = 3;
        }
        b.units_mut()
            .retain(|u| !(u.job_id() == "LIGHT_MINION_JOB" && u.tile() == 11));
        for u in b
            .units_mut()
            .iter_mut()
            .filter(|u| u.job_id() == "LIGHT_MINION_JOB")
        {
            u.health = 2;
        }
        b.cast_scroll("SPELL_SALVO");
        b.cast_scroll("SPELL_SALVO");
        let mut bombs: Vec<usize> = b
            .units()
            .iter()
            .enumerate()
            .filter(|(_, u)| u.job_id() == "BOMB")
            .map(|(i, _)| i)
            .collect();
        bombs.sort_by_key(|&i| b.units()[i].tile());
        for (i, t) in bombs.into_iter().zip([5u8, 11, 15, 16]) {
            b.units_mut()[i].tile = t;
        }
        b.cast_scroll("SPELL_MIASMA");
        assert_eq!(
            (b.outcome(), b.overkill(), b.victory_xp().unwrap().overkill),
            (crate::Outcome::Victory, 5, 5)
        );
        assert_eq!(
            (
                cap["battle_end"][3].as_u64().unwrap(),
                cap["battle_end"][4].as_u64().unwrap()
            ),
            (142, 2)
        );
        let got: Vec<_> = b
            .units()
            .iter()
            .filter(|u| u.job().is_astral())
            .map(|u| {
                let [x, y] = b.board().coords[usize::from(u.tile())];
                (x, y, u.health())
            })
            .collect();
        let exp: Vec<_> = cap["final_frame"]["units"]
            .as_array()
            .unwrap()
            .iter()
            .skip(3)
            .map(|r| {
                (
                    r[0].as_i64().unwrap() as i8,
                    r[1].as_i64().unwrap() as i8,
                    r[2].as_u64().unwrap() as u16,
                )
            })
            .collect();
        assert_eq!(got, exp);
    }

    fn draft(c: &mut LegendCampaign, roster: &[&str], leader: usize) {
        let champs = crate::legend::legend_champions();
        for (role, id) in roster.iter().enumerate() {
            let i = champs
                .iter()
                .position(|ch| ch.id == *id && ch.role == role)
                .unwrap();
            c.step(LEGEND_PICK_CHAMPION + i as u16).unwrap();
        }
        c.step(LEGEND_PICK_LEADER + leader as u16).unwrap();
    }

    fn assert_traj_state(b: &LegendBattle, f: &Value) {
        let s = &f["state"];
        assert_eq!(
            json!([b.turn(), b.outcome() as u8, b.actions(), b.overkill()]),
            json!([s[0], s[1], s[2], s[3]])
        );
        let n = s[4].as_array().unwrap().len();
        for (u, exp) in b.units()[..n].iter().zip(s[4].as_array().unwrap()) {
            let [x, y] = b.board().coords[usize::from(u.tile())];
            assert_eq!(json!([x, y, u.health(), u8::from(u.used())]), *exp);
        }
        let mut mins: Vec<Value> = b.units()[n..]
            .iter()
            .filter(|u| u.health() != 0)
            .map(|u| {
                if u.job() == Job::SoulMinion {
                    json!([u.tile(), u.health(), u.job_id(), u.max_health()])
                } else if u.job().is_minion() && u.job() != Job::BombMinion {
                    json!([u.tile(), u.health()])
                } else {
                    json!([u.tile(), u.health(), u.job_id()])
                }
            })
            .collect();
        mins.sort_by_key(|r| r[0].as_u64().unwrap());
        assert_eq!(mins, *f["minions"].as_array().unwrap());
        assert_eq!(
            b.blocked_tiles() as u64,
            f["blocked_tiles"].as_u64().unwrap()
        );
    }

    fn play_battle(c: &mut LegendCampaign, br: &Value) {
        {
            let (p, b) = c.opening_fixture_parts();
            let sp = br["scrolls"][0]["spells"].as_array().unwrap();
            p.set_scrolls_for_fixture(std::array::from_fn(|i| sp[i].as_str().map(leak)));
            b.sync_scroll_inventory(p);
        }
        let fs = br["frames"].as_array().unwrap();
        assert_traj_state(c.battle(), &fs[0]);
        for (off, f) in fs.iter().enumerate().skip(1) {
            let a = br["actions"][1][off - 1].as_u64().unwrap() as u16;
            assert_eq!(f["action"].as_u64().unwrap() as u16, a);
            let exp: Vec<u16> = f["legal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u16)
                .collect();
            assert_eq!(c.legal_actions().collect::<Vec<_>>(), exp);
            c.step(a).unwrap();
            assert_traj_state(c.battle(), f);
            if let Some(d) = br["detail_units"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["action_index"].as_u64() == Some((off - 1) as u64))
            {
                for e in d["units"].as_array().unwrap() {
                    let (job, xy) = (e[0].as_str().unwrap(), e[4].as_str().unwrap());
                    let u = c
                        .battle()
                        .units()
                        .iter()
                        .find(|u| {
                            let [ux, uy] = c.battle().board().coords[usize::from(u.tile())];
                            u.job_id() == job && format!("({ux}, {uy})") == xy
                        })
                        .unwrap();
                    assert_eq!(u.health() as u64, e[2].as_u64().unwrap());
                }
            }
        }
        assert_eq!(c.phase(), LegendPhase::Camp);
        assert_eq!(
            (c.progress().xp() as u64, c.progress().level() as u64),
            (
                br["progress"][0].as_u64().unwrap(),
                br["progress"][1].as_u64().unwrap()
            )
        );
    }

    #[test]
    fn templar_acolyte_butcher_trajectory_matches_the_two_battle_capture() {
        let rows = parse_rows(include_str!(
            "../../../tests/legend-p1-trajectory-oracle.jsonl"
        ));
        let find = |k: &str, idx: Option<u64>| {
            rows.iter()
                .find(|r| r["kind"] == k && idx.is_none_or(|i| r["index"].as_u64() == Some(i)))
                .unwrap()
                .clone()
        };
        let (traj, b0, b1, camp) = (
            find("trajectory", None),
            find("battle", Some(0)),
            find("battle", Some(1)),
            find("camp", None),
        );
        let mut c = LegendCampaign::full_unlock(traj["seed"].as_u64().unwrap());
        let roster: Vec<&str> = traj["roster"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| static_job(v.as_str().unwrap()))
            .collect();
        draft(&mut c, &roster, traj["leader"].as_u64().unwrap() as usize);
        assert_eq!(
            (c.location(), b0["scenario_index"].as_u64().unwrap()),
            ((0, 0), 23)
        );
        play_battle(&mut c, &b0);
        let picked = leak(camp["picked"].as_str().unwrap());
        assert_eq!(camp["offers"].as_array().unwrap().len(), 3);
        while c.phase() == LegendPhase::Camp {
            let acts: Vec<u16> = c.legal_actions().collect();
            if acts.contains(&LEGEND_CONTINUE) {
                c.step(LEGEND_CONTINUE).unwrap();
                break;
            }
            let a = acts
                .iter()
                .copied()
                .find(|a| (LEGEND_PICK_UPGRADE..LEGEND_PICK_SCROLL).contains(a))
                .or_else(|| acts.iter().copied().find(|&a| a == LEGEND_SKIP_SCROLL))
                .unwrap_or(acts[0]);
            c.step(a).unwrap();
        }
        {
            let (p, _) = c.opening_fixture_parts();
            if !p.equipped().iter().any(|u| u.id == picked) {
                p.equip_for_fixture("ACOLYTE_JOB", picked);
            }
            p.clear_summons_for_fixture();
        }
        assert_eq!(c.location(), (0, 1));
        play_battle(&mut c, &b1);
        assert_eq!(
            (
                c.progress().xp(),
                c.progress().level(),
                b1["last_rites"].as_array().unwrap().len()
            ),
            (113, 2, 5)
        );
    }

    #[test]
    fn repro_seed_104_random_and_stride() {
        for random in [true, false] {
            let mut rng = Pcg32::new(0x5eed);
            let mut c = LegendCampaign::full_unlock(104);
            draft(&mut c, &["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"], 2);
            for step in 0..(if random { 5000 } else { 256 }) {
                let acts: Vec<u16> = c.legal_actions().collect();
                if acts.is_empty() {
                    break;
                }
                let idx = if random {
                    rng.next() as usize
                } else {
                    step * 7
                };
                c.step(acts[idx % acts.len()]).unwrap();
                if !random && c.phase() != LegendPhase::Battle {
                    break;
                }
            }
        }
    }
}
