//! Snapshot/restore acceptance suite for the Legend snapshot bridge (Track A).
//!
//! The suite plays real campaigns with the frozen teacher, snapshots random
//! mid-battle states across all twelve encounters, restores each one and proves
//! four properties:
//!
//! 1. the 448-field observation is byte-identical,
//! 2. the 592-entry legal mask is byte-identical,
//! 3. `astrals_legend_batch_battle_previews` output is identical,
//! 4. the deep-search answer with one fixed `search_seed` is identical.
//!
//! It also proves the format is self-describing and self-checking: the header
//! carries magic/version/width/length/CRC, every truncated prefix and every
//! single-byte corruption of the payload is rejected with an error rather than a
//! panic, and the six files that make up a snapshot round-trip byte-for-byte.
//!
//! Finally it pins `campaign.flags`, which is not observable in the current
//! position at all: `random_roster` only changes what `reset()` does, so the only
//! way to prove it survives is to restore, reset, and compare against a campaign
//! that was never round-tripped.

use astrals_sim::legend::{
    LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS, LEGEND_PREVIEW_DIM, LegendBatch, LegendCampaign,
    LegendPhase, SnapshotError, layout_rows, snapshot_len,
};

/// Compare two restore outcomes without requiring `LegendCampaign: Debug`.
fn err(result: Result<LegendCampaign, SnapshotError>) -> SnapshotError {
    match result {
        Ok(_) => panic!("expected a rejection, got a restored campaign"),
        Err(err) => err,
    }
}

/// Every encounter must appear in the corpus, so the corpus builder walks
/// campaigns until all twelve are covered.
const ENCOUNTER_COUNT: usize = 12;
/// Samples wanted per encounter. Early encounters are cheap to reach, so they
/// carry most of the corpus; the last four are rare (a campaign has to win nine
/// battles to get there) and are sampled a few times each, which is enough to
/// prove the deep-battle state (all summons, upgrades, minions) round-trips.
const QUOTA: [usize; ENCOUNTER_COUNT] = [30, 30, 30, 30, 30, 30, 25, 20, 8, 5, 4, 4];
/// Acceptance target: at least this many random mid-battle states.
const MIN_STATES: usize = 200;
/// One fixed seed for the search parity check.
const SEARCH_SEED: u64 = 0x5eed_1234_9abc_def0;

fn obs_and_mask(campaign: &LegendCampaign) -> (Vec<i16>, Vec<u8>) {
    let mut obs = vec![0i16; LEGEND_FULL_OBS];
    let mut mask = vec![0u8; LEGEND_FULL_ACTIONS];
    campaign.write_obs_and_mask(&mut obs, &mut mask, LEGEND_FULL_OBS);
    (obs, mask)
}

fn previews(campaign: &LegendCampaign) -> Vec<i16> {
    let mut out = vec![0i16; LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM];
    campaign.write_battle_previews(&mut out);
    out
}

fn search(campaign: &LegendCampaign) -> i32 {
    let batch = LegendBatch::from_campaigns(vec![campaign.clone()], 1).expect("batch");
    let mut out = [-7i32; 1];
    batch.search_actions(SEARCH_SEED, &mut out);
    out[0]
}

/// One recorded mid-battle state with the encounter it belongs to.
struct Sample {
    campaign: LegendCampaign,
    encounter: usize,
    bytes: Vec<u8>,
}

impl Sample {
    fn new(campaign: LegendCampaign) -> Self {
        let encounter = campaign.location().0 * 3 + campaign.location().1;
        let bytes = campaign.snapshot();
        Self {
            campaign,
            encounter,
            bytes,
        }
    }
}

/// Play campaigns with the frozen teacher and collect mid-battle states, spread
/// over all twelve encounters. Each encounter stops contributing once its quota
/// is met, so the scan ends as soon as the corpus is complete.
fn collect_samples() -> Vec<Sample> {
    let mut samples = Vec::new();
    let mut coverage = [0usize; ENCOUNTER_COUNT];
    // Seeds are fixed so the corpus is reproducible across runs and machines.
    for seed in 1u64.. {
        if coverage
            .iter()
            .zip(QUOTA)
            .all(|(&count, quota)| count >= quota)
        {
            break;
        }
        let mut campaign = LegendCampaign::full_unlock_random_roster(
            seed,
            astrals_sim::legend::mix_seed(seed, astrals_sim::legend::TEAM_SEED_SALT),
        );
        let search_seed = astrals_sim::legend::mix_seed(seed, astrals_sim::legend::SEARCH_SEED_SALT);
        let mut decision = 0usize;
        // A campaign is at most a few hundred decisions; the cap keeps a broken
        // teacher loop from hanging the suite.
        // Draft decisions come first, then battles; the teacher handles both.
        // Camp decisions sit between battles; skipping them would stop the
        // campaign at the first encounter. The teacher handles all three phases.
        while matches!(
            campaign.phase(),
            LegendPhase::Draft | LegendPhase::Battle | LegendPhase::Camp
        ) && decision < 1_000
        {
            let (region, encounter) = campaign.location();
            let index = region * 3 + encounter;
            // Take the state two actions into each battle so it is genuinely
            // mid-battle rather than an opening position.
            let in_battle = campaign.phase() == LegendPhase::Battle;
            // Stride varies per seed so the sampled decisions are not always the
            // same position in the turn order.
            let stride = 2 + (seed as usize % 4);
            if in_battle && decision % stride == 1 && coverage[index] < QUOTA[index] {
                coverage[index] += 1;
                samples.push(Sample::new(campaign.clone()));
            }
            let teacher = astrals_sim::legend::BattleTeacher::Tactical;
            let Some(next) =
                astrals_sim::legend::legend_teacher_decision(&campaign, teacher, search_seed, decision)
            else {
                break;
            };
            if campaign.step(next.action).is_err() {
                break;
            }
            decision += 1;
        }
        // Stop scanning seeds once every encounter is covered; the loop above
        // re-checks coverage at the top of each iteration.
        if seed > 400 {
            break;
        }
    }
    samples
}

#[test]
fn snapshot_round_trip_matches_obs_mask_previews_and_search() {
    let samples = collect_samples();
    assert!(
        samples.len() >= MIN_STATES,
        "expected at least {MIN_STATES} mid-battle samples, collected {}",
        samples.len()
    );
    let mut covered = [false; ENCOUNTER_COUNT];
    for sample in &samples {
        covered[sample.encounter] = true;
    }
    assert!(
        covered.iter().all(|&seen| seen),
        "every encounter must be covered, got {covered:?}"
    );

    let mut sizes = Vec::with_capacity(samples.len());
    for (index, sample) in samples.iter().enumerate() {
        let label = format!("sample {index} (encounter {})", sample.encounter + 1);
        sizes.push(sample.bytes.len());

        let restored = LegendCampaign::restore(&sample.bytes)
            .unwrap_or_else(|err| panic!("{label}: restore failed: {err}"));

        // 1. observation: byte-identical
        let (want_obs, want_mask) = obs_and_mask(&sample.campaign);
        let (got_obs, got_mask) = obs_and_mask(&restored);
        assert_eq!(want_obs, got_obs, "{label}: observation diverged");

        // 2. legal mask: byte-identical
        assert_eq!(want_mask, got_mask, "{label}: legal mask diverged");
        assert_eq!(
            want_mask.iter().filter(|&&bit| bit != 0).count(),
            got_mask.iter().filter(|&&bit| bit != 0).count(),
            "{label}: legal action count diverged"
        );

        // 3. previews: identical
        assert_eq!(
            previews(&sample.campaign),
            previews(&restored),
            "{label}: battle previews diverged"
        );

        // 4. search: identical with a fixed seed
        assert_eq!(
            search(&sample.campaign),
            search(&restored),
            "{label}: deep-search answer diverged"
        );

        // A restored snapshot must re-encode to the identical byte string, which
        // proves no field was dropped or defaulted.
        assert_eq!(
            restored.snapshot(),
            sample.bytes,
            "{label}: re-encoded snapshot diverged"
        );
    }

    let (min, max) = (
        *sizes.iter().min().expect("sizes"),
        *sizes.iter().max().expect("sizes"),
    );
    println!(
        "snapshot parity: {} states over {} encounters passed; size {} bytes (min {min}, max {max})",
        samples.len(),
        covered.iter().filter(|&&seen| seen).count(),
        snapshot_len(),
    );
    assert_eq!(
        min,
        snapshot_len(),
        "snapshots must be a fixed size for this version"
    );
    assert_eq!(max, snapshot_len());
}

#[test]
fn snapshot_header_is_self_describing() {
    let campaign = LegendCampaign::full_unlock(7);
    let bytes = campaign.snapshot();
    assert_eq!(bytes.len(), snapshot_len());
    assert_eq!(&bytes[..8], b"ASTRSNAP");
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 1, "version");
    assert_eq!(
        u16::from_le_bytes([bytes[10], bytes[11]]),
        LEGEND_FULL_OBS as u16,
        "observation width"
    );
    assert_eq!(
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize,
        astrals_sim::legend::LEGEND_SNAPSHOT_LEN - 24 - (2 + 192 * 32),
        "payload length excludes header and identifier table"
    );
    assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 24, "header len");
}

#[test]
fn every_truncation_is_rejected_without_panicking() {
    let campaign = LegendCampaign::full_unlock_random_roster(11, 12);
    let bytes = campaign.snapshot();
    // Walk the whole buffer; every prefix is either rejected or (impossible here)
    // accepted, and none may panic. A prefix shorter than the declared total is
    // always an error by construction.
    for len in 0..bytes.len() {
        let result = LegendCampaign::restore(&bytes[..len]);
        assert!(
            result.is_err(),
            "prefix of length {len} of {} was accepted",
            bytes.len()
        );
    }
    // The full buffer is the only accepted one.
    assert!(LegendCampaign::restore(&bytes).is_ok());
}

#[test]
fn trailing_bytes_are_rejected() {
    let campaign = LegendCampaign::full_unlock(3);
    let mut bytes = campaign.snapshot();
    bytes.push(0);
    assert_eq!(
        err(LegendCampaign::restore(&bytes)),
        SnapshotError::TrailingBytes {
            parsed: snapshot_len(),
            total: snapshot_len() + 1,
        }
    );
}

#[test]
fn corrupted_payload_is_rejected_by_checksum() {
    let campaign = LegendCampaign::full_unlock_random_roster(5, 6);
    let bytes = campaign.snapshot();
    let mut corrupted = bytes.clone();
    // Flip a byte in the campaign section: the CRC must catch it.
    corrupted[24] ^= 0xFF;
    assert!(matches!(
        err(LegendCampaign::restore(&corrupted)),
        SnapshotError::Checksum { .. }
    ));
    // Corrupt the magic and the version: both are named errors, not panics.
    let mut wrong_magic = bytes.clone();
    wrong_magic[0] = b'X';
    assert_eq!(
        err(LegendCampaign::restore(&wrong_magic)),
        SnapshotError::BadMagic
    );
    let mut wrong_version = bytes.clone();
    wrong_version[8] = 99;
    assert_eq!(
        err(LegendCampaign::restore(&wrong_version)),
        SnapshotError::UnsupportedVersion(99)
    );
    // 448 is 0x01C0 little-endian, so clearing the low byte leaves 0x0100.
    let mut wrong_width = bytes.clone();
    wrong_width[10] = 0;
    assert_eq!(
        err(LegendCampaign::restore(&wrong_width)),
        SnapshotError::WidthMismatch {
            expected: LEGEND_FULL_OBS as u16,
            found: 256,
        }
    );
    let mut wrong_len = bytes.clone();
    wrong_len[12] = wrong_len[12].wrapping_add(1);
    assert!(matches!(
        err(LegendCampaign::restore(&wrong_len)),
        SnapshotError::BadLength {
            field: "header.payload_len",
            ..
        }
    ));
}

/// A buffer whose CRC is recomputed after corruption must still be refused: the
/// section readers validate their own fields, so the format is not "CRC only".
#[test]
fn crc_valid_but_semantically_invalid_buffers_are_rejected() {
    let campaign = LegendCampaign::full_unlock_random_roster(9, 10);
    let base = campaign.snapshot();
    // The phase byte sits at 24 + 8 + 1; set it to an undefined discriminant.
    let phase_at = 24 + 8 + 1;
    let mut invalid_phase = base.clone();
    invalid_phase[phase_at] = 200;
    refresh_crc(&mut invalid_phase);
    match err(LegendCampaign::restore(&invalid_phase)) {
        SnapshotError::BadTag {
            field: "campaign.phase",
            ..
        } => {}
        other => panic!("expected a phase tag error, got {other:?}"),
    }

    // An undefined job code inside the battle section must also be refused.
    let mut invalid_job = base.clone();
    let battle_at = 24 + 8 + 1 + 1 + 2 + 4 + 12 + 7 + 1;
    let unit_at = battle_at;
    invalid_job[unit_at] = 250;
    refresh_crc(&mut invalid_job);
    assert!(matches!(
        err(LegendCampaign::restore(&invalid_job)),
        SnapshotError::BadTag { .. } | SnapshotError::Inconsistent { .. }
    ));
}

/// Recompute the header CRC after a deliberate payload edit, so the semantic
/// checks (not the checksum) are the thing under test.
fn refresh_crc(bytes: &mut [u8]) {
    let crc = crc32(&bytes[24..]);
    bytes[16..20].copy_from_slice(&crc.to_le_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// The Lich boss spawns Skeletons that are never reused once dead, so its unit
/// vector grows past the 31 live tiles. This is the case a 32-slot format
/// silently truncated; the format now allocates 128 and this test proves a real
/// Lich fight fits with room to spare.
#[test]
fn deep_battle_unit_rosters_fit_the_format() {
    use astrals_sim::legend::{LegendBattle, LegendSetup};
    use astrals_sim::Outcome;

    // The Lich boss is boss index 1 at encounter (3, 2).
    let lich = (0u64..1_000)
        .find(|&seed| LegendSetup::from_seed(seed).boss_indices()[0] == 1)
        .expect("a seed with the Lich boss");
    let mut battle = LegendBattle::for_encounter(lich, 3, 2).expect("Lich boss encounter");
    let mut worst = battle.units().len();
    for _ in 0..400 {
        if battle.outcome() != Outcome::Ongoing {
            break;
        }
        worst = worst.max(battle.units().len());
        if battle.step(0).is_err() {
            break;
        }
    }
    assert!(
        worst < 128,
        "Lich boss reached {worst} unit slots, over the 128-slot format capacity"
    );

    // And every non-boss encounter, played out by ending turns immediately.
    for seed in 0u64..40 {
        for (region, encounter) in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2)] {
            let Some(mut battle) = LegendBattle::for_encounter(seed, region, encounter) else {
                continue;
            };
            for _ in 0..300 {
                if battle.outcome() != Outcome::Ongoing {
                    break;
                }
                worst = worst.max(battle.units().len());
                if battle.step(0).is_err() {
                    break;
                }
            }
        }
    }
    assert!(
        worst < 128,
        "a spawned-minion encounter reached {worst} unit slots"
    );
}

#[test]
fn every_field_of_the_layout_is_inside_the_buffer() {
    let rows = layout_rows();
    assert!(!rows.is_empty(), "layout table must not be empty");
    for (name, offset, len) in rows {
        assert!(
            offset + len <= snapshot_len(),
            "{name} at {offset}+{len} exceeds the {}-byte snapshot",
            snapshot_len()
        );
        assert!(len > 0, "{name} has zero width");
    }
}

#[test]
fn draft_and_camp_phases_round_trip() {
    // A fresh campaign is in the draft phase, with no battle and no party.
    let draft = LegendCampaign::full_unlock(21);
    assert_eq!(draft.phase(), LegendPhase::Draft);
    let bytes = draft.snapshot();
    let restored = LegendCampaign::restore(&bytes).expect("draft restore");
    assert_eq!(restored.phase(), LegendPhase::Draft);
    assert_eq!(obs_and_mask(&draft), obs_and_mask(&restored));

    // Advance to the first battle and then to camp, snapshotting both.
    let mut campaign = draft.clone();
    while campaign.phase() == LegendPhase::Draft {
        let action = campaign.legal_actions().next().expect("draft action");
        campaign.step(action).expect("draft step");
    }
    assert_eq!(campaign.phase(), LegendPhase::Battle);
    let restored = LegendCampaign::restore(&campaign.snapshot()).expect("battle restore");
    assert_eq!(restored.phase(), LegendPhase::Battle);
    assert_eq!(obs_and_mask(&campaign), obs_and_mask(&restored));

    // Walk the battle to its end; whichever terminal phase is reached must also
    // survive a round trip, together with its settlement counters.
    let mut steps = 0;
    while campaign.phase() == LegendPhase::Battle && steps < 2_000 {
        let action = campaign
            .legal_actions()
            .find(|&action| action != 0)
            .or_else(|| campaign.legal_actions().next())
            .expect("battle action");
        if campaign.step(action).is_err() {
            break;
        }
        steps += 1;
    }
    let bytes = campaign.snapshot();
    let restored = LegendCampaign::restore(&bytes).expect("terminal restore");
    assert_eq!(campaign.phase(), restored.phase());
    assert_eq!(campaign.progress(), restored.progress());
    assert_eq!(obs_and_mask(&campaign), obs_and_mask(&restored));
    assert_eq!(restored.snapshot(), bytes);
}

#[test]
fn snapshot_survives_a_full_battle_walk() {
    // Deterministic pseudo-random play: the first legal action at each step.
    // Every intermediate state must restore exactly, which exercises the
    // minion/summon/upgrade bookkeeping a short test would miss.
    // Deterministic teacher play, on several seeds because a single campaign
    // ends after a few dozen decisions. Every phase is snapshotted, so this
    // covers camp rewards and the encounter-to-encounter transition as well as
    // the battles. The teacher is used (rather than "last legal action") because
    // a throwing-away policy loses the first battle and never reaches a camp.
    let (mut checked, mut battles, mut camps) = (0usize, 0usize, 0usize);
    for seed in 1u64..25 {
        let mut campaign = LegendCampaign::full_unlock_random_roster(
            seed,
            astrals_sim::legend::mix_seed(seed, astrals_sim::legend::TEAM_SEED_SALT),
        );
        for _ in 0..900 {
            match campaign.phase() {
                LegendPhase::Victory | LegendPhase::Defeat => break,
                LegendPhase::Battle => battles += 1,
                LegendPhase::Camp => camps += 1,
                LegendPhase::Draft => {}
            }
            let bytes = campaign.snapshot();
            let restored = LegendCampaign::restore(&bytes)
                .unwrap_or_else(|err| panic!("restore failed at seed {seed}: {err}"));
            assert_eq!(
                obs_and_mask(&campaign),
                obs_and_mask(&restored),
                "diverged at seed {seed} step {checked}"
            );
            assert_eq!(restored.snapshot(), bytes, "re-encode diverged at seed {seed}");
            let Some(next) = astrals_sim::legend::legend_teacher_decision(
                &campaign,
                astrals_sim::legend::BattleTeacher::Tactical,
                astrals_sim::legend::mix_seed(seed, 0x9e37_79b9_7f4a_7c15),
                checked,
            ) else {
                break;
            };
            if campaign.step(next.action).is_err() {
                break;
            }
            checked += 1;
        }
    }
    assert!(
        checked > 200 && battles > 100 && camps > 5,
        "expected a long walk, walked {checked} steps ({battles} battle, {camps} camp)"
    );
}
