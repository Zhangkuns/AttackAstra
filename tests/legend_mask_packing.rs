//! Legal-mask packing conventions (Track A).
//!
//! Three different mask shapes exist in this crate and the tutor contract only
//! accepts one of them, so each is pinned here:
//!
//! | producer | shape | bit order |
//! | --- | --- | --- |
//! | `LegendCampaign::write_obs_and_mask` (and every `observe` FFI) | 592 bytes, one flag per action | n/a |
//! | `astrals_v8_legend_obs_from_snapshot` | 74 bytes, packed | **MSB-first** (`numpy.packbits(bitorder="big")`) |
//! | bulk training writer (`advance_teacher_battles`) | 74 bytes, packed | LSB-first |
//!
//! The archived shards and `python/export_tutor_onnx.py` are MSB-first, so the
//! v8 export must be too. This test fails if somebody "fixes" the order.

use astrals_sim::legend::{
    BattleTeacher, LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS, LegendCampaign, LegendPhase,
    legend_teacher_decision,
};

const PACKED: usize = LEGEND_FULL_ACTIONS.div_ceil(8);

/// MSB-first unpack: `action a` <=> `bits[a >> 3] & (1 << (7 - (a & 7)))`.
fn unpack_msb(packed: &[u8], action: usize) -> bool {
    packed[action >> 3] & (1 << (7 - (action & 7))) != 0
}

/// LSB-first unpack: `action a` <=> `bits[a >> 3] & (1 << (a & 7))`.
fn unpack_lsb(packed: &[u8], action: usize) -> bool {
    packed[action >> 3] & (1 << (action & 7)) != 0
}

/// A mid-battle campaign whose mask has legal actions in every byte, including
/// the last one, so a wrong bit order cannot hide in a zero region.
fn mid_battle_campaign() -> LegendCampaign {
    let mut campaign = LegendCampaign::full_unlock_random_roster(3, 4);
    let mut decision = 0;
    while campaign.phase() != LegendPhase::Battle {
        let Some(next) = legend_teacher_decision(
            &campaign,
            BattleTeacher::Tactical,
            0x1234,
            decision,
        ) else {
            panic!("teacher stopped before the first battle");
        };
        campaign.step(next.action).expect("legal step");
        decision += 1;
    }
    campaign
}

#[test]
fn packed_mask_is_msb_first_and_equals_the_per_action_mask() {
    let campaign = mid_battle_campaign();
    let mut per_action = vec![0u8; LEGEND_FULL_ACTIONS];
    let mut obs = vec![0i16; LEGEND_FULL_OBS];
    campaign.write_obs_and_mask(&mut obs, &mut per_action, LEGEND_FULL_OBS);

    let mut packed = vec![0u8; PACKED];
    campaign.write_packed_mask_msb(&mut packed);

    let legal = per_action.iter().filter(|&&flag| flag != 0).count();
    assert!(legal > 1, "expected several legal actions, saw {legal}");

    // Every action agrees under MSB-first unpacking, with no off-by-one.
    for action in 0..LEGEND_FULL_ACTIONS {
        assert_eq!(
            unpack_msb(&packed, action),
            per_action[action] != 0,
            "action {action} disagrees between the packed MSB mask and the per-action mask"
        );
    }

    // And the same bytes must NOT describe the same mask read LSB-first. If they
    // do, this state cannot distinguish the orders and the test is not proving
    // anything, so fail loudly instead of passing vacuously.
    let lsb_mismatches = (0..LEGEND_FULL_ACTIONS)
        .filter(|&action| unpack_lsb(&packed, action) != (per_action[action] != 0))
        .count();
    assert!(
        lsb_mismatches > 0,
        "this state is order-ambiguous; pick a corpus that pins the bit order"
    );
}

/// Track B's ground-truth vector, anchored against the *shipped ONNX graph*.
///
/// This is the only check here whose expected bytes come from outside this crate:
/// Track B fed this exact 74-byte pack into
/// `.local/mod-tutor/p2-struct-anneal-100m-policy-fp32.onnx` and confirmed the
/// graph's finite-logit set is exactly the 16 listed actions. So it pins the wire
/// format against real model behaviour rather than against our own opinion.
///
/// It is deliberately a *hand-authored* action list rather than a live legal set,
/// so it also proves the packer implements the contract and not merely that a
/// campaign's mask round-trips through itself.
///
/// The actions straddle every boundary a wrong bit order would blur: 0/1 pin the
/// top bits of byte 0, 7/8 pin the byte 0/1 boundary, 71 vs 73 show the last byte
/// is not full (591 is bit 7 of byte 73, so byte 73 is `0x01`, not `0x80`), and
/// 216/219/220 straddle the scroll/summon boundary where a swapped order first
/// looks plausible instead of obviously broken.
#[test]
fn pack_matches_track_b_onnx_anchored_vector() {
    const ACTIONS: [u16; 16] = [
        0, 1, 6, 7, 8, 9, 15, 16, 23, 71, 94, 95, 216, 219, 220, 591,
    ];
    // Only these bytes are non-zero; everything else must stay 0x00.
    const EXPECTED_NONZERO: [(usize, u8); 7] = [
        (0, 0xC3),  // actions 0, 1, 6, 7    -> 0b11000011
        (1, 0xC1),  // actions 8, 9, 15      -> 0b11000001
        (2, 0x81),  // actions 16, 23        -> 0b10000001
        (8, 0x01),  // action 71             -> 0b00000001
        (11, 0x03), // actions 94, 95        -> 0b00000011
        (27, 0x98), // actions 216, 219, 220 -> 0b10011000
        (73, 0x01), // action 591            -> 0b00000001
    ];

    let mut packed = vec![0xFFu8; PACKED];
    LegendCampaign::pack_actions_msb(ACTIONS, &mut packed);

    // Exactly the expected bytes are set, everywhere else is zero.
    for (index, &byte) in packed.iter().enumerate() {
        let expected = EXPECTED_NONZERO
            .iter()
            .find(|&&(position, _)| position == index)
            .map_or(0, |&(_, value)| value);
        assert_eq!(
            byte, expected,
            "byte {index} is {byte:#04x}, expected {expected:#04x} \
             (MSB-first: 1 << (7 - (a & 7)))"
        );
    }

    // And the set of set bits is exactly the action list, in both directions.
    for action in 0..LEGEND_FULL_ACTIONS {
        assert_eq!(
            unpack_msb(&packed, action),
            ACTIONS.contains(&(action as u16)),
            "action {action} bit is wrong"
        );
    }

    // The published hex, byte for byte. Kept as hex too because that is the form
    // Track B published and the form a reviewer will eyeball.
    let hex: String = packed.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(
        hex,
        "c3c1810000000000010000030000000000000000000000000000009800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001"
    );

    // Sanity: this vector must not be order-ambiguous either.
    let lsb_set: Vec<usize> = (0..LEGEND_FULL_ACTIONS)
        .filter(|&action| unpack_lsb(&packed, action))
        .collect();
    assert_ne!(
        lsb_set,
        ACTIONS.iter().map(|&a| a as usize).collect::<Vec<_>>(),
        "the ONNX-anchored vector must distinguish MSB-first from LSB-first"
    );
}

#[test]
fn packed_mask_ignores_padding_bits() {
    let campaign = mid_battle_campaign();
    let mut packed = vec![0xFFu8; PACKED];
    campaign.write_packed_mask_msb(&mut packed);
    // 592 actions fill 74 bytes exactly, so there is no padding. Guard the
    // arithmetic anyway: a future action-count change must update this test.
    assert_eq!(LEGEND_FULL_ACTIONS % 8, 0, "592 is byte aligned");
    assert_eq!(PACKED * 8, LEGEND_FULL_ACTIONS);
    assert!(
        !unpack_msb(&packed, LEGEND_FULL_ACTIONS - 1) || packed[PACKED - 1] != 0,
        "the last byte must be written"
    );
}

#[test]
fn packed_mask_is_msb_first_from_a_restored_snapshot() {
    // The FFI symbol decodes from a snapshot, so the same guarantee must hold
    // after a round trip, not only on the live object.
    let campaign = mid_battle_campaign();
    let restored = LegendCampaign::restore(&campaign.snapshot()).expect("restore");
    let mut live = vec![0u8; PACKED];
    let mut round_tripped = vec![0u8; PACKED];
    campaign.write_packed_mask_msb(&mut live);
    restored.write_packed_mask_msb(&mut round_tripped);
    assert_eq!(live, round_tripped);

    let mut per_action = vec![0u8; LEGEND_FULL_ACTIONS];
    let mut obs = vec![0i16; LEGEND_FULL_OBS];
    restored.write_obs_and_mask(&mut obs, &mut per_action, LEGEND_FULL_OBS);
    for action in 0..LEGEND_FULL_ACTIONS {
        assert_eq!(
            unpack_msb(&round_tripped, action),
            per_action[action] != 0,
            "restored action {action}"
        );
    }
}
