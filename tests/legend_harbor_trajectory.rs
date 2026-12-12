//! Independent replay of LIVE-PARITY-AUDIT.md (d6816a2, audit.log SHA-256
//! 9d81c9b863db6b78bb26368adba3b0039f11a7457d59959de41bf3c950e428c6).
//! The save's common pool was Dwarf/Elf/Imp/Gargoyle/Fairy. Replaying the
//! same inputs in Godot with the all-unlocked pool instead reproduced the
//! simulator's Cockatrice branch. Neither replay goes through live capture.

use astrals_sim::Outcome;
use astrals_sim::legend::{
    LegendCampaign, LegendPhase, job_id_for_code, layout_rows, snapshot_crc32,
};

const ACTIONS: [u16; 13] = [60, 81, 17, 0, 78, 61, 20, 0, 64, 7, 57, 0, 16];

fn draft() -> LegendCampaign {
    let mut game = LegendCampaign::full_unlock(1_770_850_182);
    for action in [105, 95, 96, 107] {
        game.step(action).unwrap();
    }
    let enemy = game.battle().units()[4];
    assert_eq!(
        (enemy.job_id(), enemy.tile(), enemy.health()),
        ("COCKATRICE_JOB", 16, 9)
    );
    game
}

// Supply the saved opening, not a new training rule. These are the only
// payload differences observed when initializing with the saved single-target
// job before turn start. Preserve draft, both RNG streams and every other unit.
// Stop at camp: snapshot restore regenerates *future* encounters from seed.
fn saved_opening() -> LegendCampaign {
    let mut bytes = draft().try_snapshot().unwrap();
    let rows = layout_rows();
    let offset = |name| rows.iter().find(|r| r.0 == name).unwrap().1;
    let stride: usize = rows
        .iter()
        .filter(|r| r.0.starts_with("battle.units[]."))
        .map(|r| r.2)
        .sum();
    let unit = |field| offset(field) + 4 * stride;
    bytes[unit("battle.units[].job")] = (0..=u8::MAX)
        .find(|&id| job_id_for_code(id) == Some("DWARF_JOB"))
        .unwrap();
    for field in ["battle.units[].health", "battle.units[].max_health"] {
        let start = unit(field);
        bytes[start..start + 2].copy_from_slice(&8u16.to_le_bytes());
    }
    bytes[unit("battle.units[].protect")] = 1;
    bytes[offset("battle.enemy_flags")] &= !(1 << 1); // Cockatrice was the only EF_SKILL_ENEMY.
    let crc = snapshot_crc32(&bytes[offset("campaign.seed")..]);
    let start = offset("header.crc32");
    bytes[start..start + 4].copy_from_slice(&crc.to_le_bytes());
    LegendCampaign::restore(&bytes).unwrap()
}

fn hp(game: &LegendCampaign) -> [u16; 6] {
    std::array::from_fn(|i| game.battle().units()[i].health())
}

#[test]
fn saved_pool_matches_audit_through_victory() {
    // REPLAY before each decision, then TERMINAL. Role order, Siren, Dwarf, Gargoyle.
    let expected = [
        [10, 8, 9, 15, 8, 6],
        [10, 8, 8, 11, 8, 6],
        [10, 8, 6, 8, 8, 6],
        [9, 8, 6, 8, 3, 6],
        [6, 7, 5, 8, 3, 6],
        [6, 7, 5, 5, 3, 6],
        [6, 5, 5, 2, 0, 6],
        [6, 5, 5, 0, 0, 6],
        [5, 4, 4, 0, 0, 6],
        [5, 4, 4, 0, 0, 5],
        [5, 4, 2, 0, 0, 3],
        [5, 4, 2, 0, 0, 2],
        [4, 3, 1, 0, 0, 1],
        [4, 3, 1, 0, 0, 0],
    ];
    // ctx.rng.battle.state traced in the copied game, before decisions by turn.
    let rng = [
        -5065535406870260161i64,
        -513533339434898455,
        1553474377482752404,
        1553474377482752404,
    ];
    let rng_offset = layout_rows()
        .iter()
        .find(|r| r.0 == "battle.rng")
        .unwrap()
        .1;
    let mut game = saved_opening();
    for (i, action) in ACTIONS.into_iter().enumerate() {
        let turn = i / 4;
        assert_eq!(game.battle().turn() as usize, turn + 1);
        assert_eq!(hp(&game), expected[i], "before action {action} at step {i}");
        assert_eq!(
            &game.snapshot()[rng_offset..rng_offset + 8],
            &rng[turn].to_le_bytes(),
            "RNG at step {i}"
        );
        assert!(
            game.legal_actions().any(|a| a == action),
            "illegal {action} at step {i}"
        );
        game.step(action).unwrap();
    }
    assert_eq!(hp(&game), expected[ACTIONS.len()]);
    assert_eq!(game.battle().outcome(), Outcome::Victory);
    assert_eq!(game.phase(), LegendPhase::Camp);
}

#[test]
fn full_unlock_matches_godot_with_the_training_pool() {
    let mut game = draft();
    for (i, &action) in ACTIONS[..10].iter().enumerate() {
        game.step(action).unwrap();
        match i + 1 {
            3 => assert_eq!(hp(&game), [9, 8, 6, 8, 0, 6]),
            4 => assert_eq!(hp(&game), [8, 7, 5, 8, 0, 6]),
            6 => assert_eq!(hp(&game), [8, 0, 5, 3, 0, 6]),
            _ => {}
        }
    }
    assert_eq!(hp(&game), [4, 0, 2, 1, 0, 3]);
    assert_eq!(game.legal_actions().collect::<Vec<_>>(), [0, 216, 217, 218]);
}
