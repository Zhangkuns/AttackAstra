//! Acceptance for `LegendCampaign::from_live` (the Mod's live-capture constructor).
//!
//! Why this exists
//! ---------------
//! `LegendCampaign::restore` recomputes `LegendSetup::from_seed(campaign.seed)` and
//! rejects a stored board that is not the scenario that setup selects for the
//! encounter (`src/legend/campaign/snap.rs`). That is the right rule for a snapshot,
//! whose promise is "this is exactly a position this simulator produced". It is the
//! wrong rule for the Mod: a running game builds its own route with its own RNG, so
//! its (seed, scenario) pairs legitimately differ, and no snapshot a client can write
//! will ever validate. `from_live` takes the position as given and synthesises the
//! setup so the encoder emits the truth.
//!
//! Two claims have to hold, and they pull in opposite directions:
//!
//! 1. **Where both paths are valid, they agree field for field.** A position the
//!    simulator itself produced, described through the live constructor, must encode
//!    the same observation and mask as the campaign's own encoder. If it does not, the
//!    constructor models something the encoder reads differently, and the Mod would
//!    show advice for a position that is not on screen.
//!
//! 2. **Where the snapshot path refuses, the live path still emits the truth.** The
//!    scenario `restore` would substitute is the *seed's*, and the policy consumes
//!    `obs[3]` as a real map index (`write_base_and_units` writes it from
//!    `self.setup`). A live position whose scenario the seed's route does not select
//!    must still encode the **live** scenario.
//!
//! Everything runs in-process against the crate: no dlopen, no environment variable,
//! no skip path. A missing behaviour is a failing test rather than a skipped one.

use astrals_sim::legend::{
    LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS, LegendCampaign, LegendPhase, LivePosition,
    LiveUnit,
};

/// Packed legal-mask length, the tutor convention (74 bytes, MSB-first).
const PACKED: usize = LEGEND_FULL_ACTIONS.div_ceil(8);

/// A position the simulator itself produced, read back from its own snapshot.
///
/// The snapshot is the source of the description rather than a hand-written fixture,
/// because the point of claim 1 is that a *client's* description of a real position
/// reproduces the encoder's own output -- and reading the fields out of the snapshot
/// with the documented offsets is exactly what a client has to do.
struct RealPosition {
    seed: u64,
    scenario: u16,
    encounter: u16,
    turn: u16,
    blocked: u32,
    units: Vec<OwnedUnit>,
    party: [&'static str; 3],
    snapshot: Vec<u8>,
    obs: [i16; LEGEND_FULL_OBS],
    mask: [u8; PACKED],
    summon_codes: [[i16; 4]; 3],
    equipped: Vec<(i16, i16)>,
    scroll_codes: [i16; 4],
}

/// An owned unit description; `LiveUnit` borrows a `&'static str` job id, which cannot
/// be recovered from snapshot bytes, so the code is kept and resolved on demand.
struct OwnedUnit {
    job_code: u8,
    tile: u8,
    health: u16,
    max_health: u16,
    used: bool,
    revenge: u16,
}

fn u16_at(buf: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([buf[at], buf[at + 1]])
}

/// The catalog id for a `Job` discriminator, from the crate's own dense map.
fn job_code_id(code: u8) -> Option<&'static str> {
    astrals_sim::legend::job_id_for_code(code)
}

/// The champion id for a `party.jobs` slot.
///
/// `party.jobs` stores an index into the *champion catalog*, in the order
/// `data/legend-camp-catalog.json` lists them, and slot `i` must hold a champion of
/// role `i`. That is a different table from the `Job` discriminator used by
/// `battle.units[].job`, which is why it is spelled out here rather than reused:
/// resolving one through the other silently names a different champion.
fn champion_id(index: u8) -> Option<&'static str> {
    const CHAMPIONS: [&str; 12] = [
        "ACOLYTE_JOB",   // 0, role 1
        "ARCHITECT_JOB", // 1, role 2
        "BASTION_JOB",   // 2, role 0
        "BOMBARD_JOB",   // 3, role 0
        "BUTCHER_JOB",   // 4, role 2
        "DRUID_JOB",     // 5, role 1
        "GLADIATOR_JOB", // 6, role 2
        "HUNTER_JOB",    // 7, role 2
        "ORACLE_JOB",    // 8, role 1
        "SORCERER_JOB",  // 9, role 1
        "TEMPLAR_JOB",   // 10, role 0
        "TYRANT_JOB",    // 11, role 0
    ];
    CHAMPIONS.get(usize::from(index)).copied()
}

fn u32_at(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

/// Play a fresh campaign to its first battle and read the position back.
///
/// The roster is whatever the draft offered; the *position* -- units, tiles, health,
/// turn, blocked mask, scenario, encounter -- comes entirely from the simulator.
fn real_position(seed: u64) -> Option<RealPosition> {
    // `LegendBatch` exposes its campaigns read-only; the draft has to be advanced
    // through a campaign, so one is created directly and stepped.
    let mut campaign = LegendCampaign::full_unlock(seed);
    for _ in 0..4 {
        let mut obs = [0i16; LEGEND_FULL_OBS];
        let mut mask = [0u8; LEGEND_FULL_ACTIONS];
        campaign.write_obs_and_mask(&mut obs, &mut mask, LEGEND_FULL_OBS);
        let legal: Vec<u16> = (0..LEGEND_FULL_ACTIONS)
            .filter(|&a| mask[a] != 0)
            .map(|a| a as u16)
            .collect();
        if legal.is_empty() {
            return None;
        }
        campaign.step(legal[0]).ok()?;
    }
    if campaign.phase() != LegendPhase::Battle {
        return None;
    }

    let snapshot = campaign.try_snapshot().ok()?;
    let battle = 24 + 39; // header, then the campaign section, then `campaign.battle`

    let scenario = u16_at(&snapshot, battle);
    let blocked = u32_at(&snapshot, battle + 2);
    let count = usize::from(snapshot[battle + 6]);
    // `battle.turn` is at absolute 5337 (SNAPSHOT.md section 3), i.e. 5274 into the
    // battle section; the section itself starts at 63.
    let turn = u32_at(&snapshot, battle + 5274) as u16;
    let encounter = u16_at(&snapshot, 24 + 10);
    let mut units = Vec::with_capacity(count);
    for i in 0..count {
        let at = battle + 7 + i * 41;
        units.push(OwnedUnit {
            job_code: snapshot[at],
            tile: snapshot[at + 1],
            health: u16_at(&snapshot, at + 2),
            max_health: u16_at(&snapshot, at + 4),
            used: snapshot[at + 6] != 0,
            revenge: u16_at(&snapshot, at + 7),
        });
    }
    // `party.jobs` holds a *champion catalog index* per role slot, not a `Job`
    // discriminator: slot i is role i, and the byte is an index into
    // `data/legend-camp-catalog.json` order. Resolving it through the `Job` table
    // would silently read a different champion, so the catalog ids are listed here in
    // the order the simulator's own `camp_index` uses.
    let party_at = 24 + 6016; // campaign.party, then party.jobs
    let party = [
        champion_id(snapshot[party_at])?,
        champion_id(snapshot[party_at + 1])?,
        champion_id(snapshot[party_at + 2])?,
    ];

    // What the campaign itself encodes, which is what the live path must reproduce.
    let mut obs = [0i16; LEGEND_FULL_OBS];
    let mut unpacked = [0u8; LEGEND_FULL_ACTIONS];
    campaign.write_obs_and_mask(&mut obs, &mut unpacked, LEGEND_FULL_OBS);
    let mut mask = [0u8; PACKED];
    campaign.write_packed_mask_msb(&mut mask);

    // The party-visible block that the observation's party section reads. Its layout
    // is `party.write_observation`'s: champion codes at +0..3, leader at +3, scroll
    // codes at +4..8, summon codes at +8..20, equipped pairs at +20..34. The party
    // section starts at `LEGEND_OBS` (225), so summon codes are obs[233..245].
    //
    // These are read from the encoded observation rather than from the snapshot's
    // `party.summon_codes`, because a *code* in the observation is what the model sees
    // and the constructor takes exactly that: the field is a presentation code, not a
    // catalog index.
    let mut summon_codes = [[0i16; 4]; 3];
    for champion in 0..3 {
        for slot in 0..4 {
            summon_codes[champion][slot] = obs[225 + 8 + champion * 4 + slot];
        }
    }
    let mut scroll_codes = [0i16; 4];
    for slot in 0..4 {
        scroll_codes[slot] = obs[225 + 4 + slot];
    }
    let mut equipped: Vec<(i16, i16)> = Vec::new();
    for i in 0..7 {
        let owner_code = obs[225 + 20 + i * 2];
        let passive_code = obs[225 + 21 + i * 2];
        if owner_code != 0 {
            equipped.push((owner_code, passive_code));
        }
    }

    Some(RealPosition {
        seed,
        scenario,
        encounter,
        turn,
        blocked,
        units,
        party,
        snapshot,
        obs,
        mask,
        summon_codes,
        equipped,
        scroll_codes,
    })
}

impl RealPosition {
    /// Borrow the owned units as the borrowed `LiveUnit` the constructor takes.
    fn live_units(&self) -> Vec<LiveUnit<'_>> {
        self.units
            .iter()
            .filter_map(|u| {
                Some(LiveUnit {
                    job_id: job_code_id(u.job_code)?,
                    tile: u.tile,
                    health: u.health,
                    max_health: u.max_health,
                    used: u.used,
                    revenge: u.revenge,
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Claim 1
// ---------------------------------------------------------------------------

/// A real position described through `from_live` must encode exactly what the
/// simulator's own encoder produced. This is the acceptance the Mod depends on.
#[test]
fn live_description_of_a_real_position_matches_the_snapshot() {
    let seed = 1702159361u64;
    let real = real_position(seed).expect("the seeded campaign reaches a battle");
    let units = real.live_units();
    assert_eq!(
        units.len(),
        real.units.len(),
        "every unit's job code must resolve to a catalog id"
    );

    let campaign = LegendCampaign::from_live(LivePosition {
        scenario_index: real.scenario,
        units: &units,
        encounter_index: usize::from(real.encounter),
        turn: real.turn,
        blocked: real.blocked,
        party_jobs: real.party,
        leader: 0,
        seed: real.seed,
        xp: 0,
        minion_job_code: None,
        minions_per_turn: 0,
        // The party block of the observation reads the summon codes and the equipped
        // passive pairs, both visible on the party card, so the real values are read
        // back out of the snapshot and reported rather than left zero.
        summon_codes: real.summon_codes,
        equipped: &real.equipped,
        scroll_codes: real.scroll_codes,
    })
    .expect("a position read from a real snapshot must be constructible");

    let mut live_obs = [0i16; LEGEND_FULL_OBS];
    let mut live_mask = [0u8; PACKED];
    campaign.write_full_observation(&mut live_obs);
    campaign.write_packed_mask_msb(&mut live_mask);

    // Report the first disagreement by index rather than dumping 448 numbers: the
    // index is what names the field, and a field name is what makes this actionable.
    let first_diff = (0..LEGEND_FULL_OBS).find(|&i| live_obs[i] != real.obs[i]);
    if let Some(i) = first_diff {
        let differing: Vec<(usize, i16, i16)> = (0..LEGEND_FULL_OBS)
            .filter(|&i| live_obs[i] != real.obs[i])
            .map(|i| (i, live_obs[i], real.obs[i]))
            .collect();
        panic!(
            "live and simulator disagree on {} of {} fields; first at obs[{i}]. \
             (index, live, snapshot) = {:?}",
            differing.len(),
            LEGEND_FULL_OBS,
            &differing[..differing.len().min(24)],
        );
    }
    assert_eq!(live_obs, real.obs);
    // The mask legitimately differs on the *action ids the live description cannot
    // model*: scroll casts (216..219) and summon casts (220..591) need the party's
    // scroll inventory and the battle's summon slots, which a battle-only capture does
    // not carry. What must agree is the battle half (0..215) -- that is where an
    // Intuition hint points, and a disagreement there would mean the constructor places
    // units or board state differently from the simulator.
    let battle_half_differs: Vec<usize> = (0..216)
        .filter(|&a| {
            let bit = 1u8 << (7 - (a & 7));
            (live_mask[a >> 3] & bit) != (real.mask[a >> 3] & bit)
        })
        .collect();
    assert!(
        battle_half_differs.is_empty(),
        "the live and simulator masks disagree on battle actions {battle_half_differs:?}; \
         the battle half must be identical because it needs nothing a capture cannot see"
    );
    // And the battle half must be non-empty, or the agreement above is vacuous.
    let live_battle_legal = (0..216).filter(|&a| live_mask[a >> 3] & (1 << (7 - (a & 7))) != 0).count();
    assert!(live_battle_legal > 0, "a battle decision must have legal battle actions");

    // The snapshot must still restore: otherwise the comparison was against a position
    // that could never be re-encoded.
    assert!(
        LegendCampaign::restore(&real.snapshot).is_ok(),
        "the snapshot of a real position must restore"
    );

    let legal: usize = real.mask.iter().map(|b| b.count_ones() as usize).sum();
    assert!(legal > 0, "a battle decision must have at least one legal action");
    eprintln!(
        "agreed on seed {seed}: scenario {}, {} units, {legal} legal actions, turn {}",
        real.scenario,
        real.units.len(),
        real.turn
    );
}

// ---------------------------------------------------------------------------
// Claim 2
// ---------------------------------------------------------------------------

/// `obs[3]` must be the live scenario even when the seed's route selects a different
/// one -- the case the snapshot path rejects, and the reason this constructor exists.
#[test]
fn live_position_reports_its_own_scenario_not_the_seeds() {
    let seed = 1702159361u64;
    let real = real_position(seed).expect("the seeded campaign reaches a battle");
    let seed_scenario = real.scenario;

    // A scenario the seed's route does not select at this encounter.
    let live_scenario: u16 = (0..64u16)
        .find(|&scenario| {
            scenario != seed_scenario && astrals_sim::legend::legend_board(scenario).is_some()
        })
        .expect("some other board exists");

    let units = [
        LiveUnit { job_id: "TYRANT_JOB", tile: 13, health: 10, max_health: 10, used: false, revenge: 0 },
        LiveUnit { job_id: "ACOLYTE_JOB", tile: 14, health: 5, max_health: 8, used: false, revenge: 0 },
        LiveUnit { job_id: "ARCHITECT_JOB", tile: 15, health: 3, max_health: 9, used: false, revenge: 0 },
    ];
    let campaign = LegendCampaign::from_live(LivePosition {
        scenario_index: live_scenario,
        units: &units,
        encounter_index: 0,
        turn: 1,
        blocked: 0,
        party_jobs: ["TYRANT_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"],
        leader: 0,
        seed,
        xp: 0,
        minion_job_code: None,
        minions_per_turn: 0,
        summon_codes: [[0; 4]; 3],
        equipped: &[] as &[(i16, i16)],
        scroll_codes: [0; 4],
    })
    .expect("a live scenario off the seed's route must still be constructible");

    let mut obs = [0i16; LEGEND_FULL_OBS];
    campaign.write_full_observation(&mut obs);
    assert_eq!(obs[0], i16::from(LegendPhase::Battle as u8), "phase is battle");
    assert_eq!(
        obs[3], live_scenario as i16,
        "obs[3] must be the live scenario the client reported"
    );
    assert_ne!(
        obs[3], seed_scenario as i16,
        "reporting the seed's scenario here would be the substitution the snapshot \
         path's strictness exists to prevent"
    );

    // The snapshot path refuses the same substitution: that asymmetry is why this is a
    // separate constructor rather than a relaxed `restore`.
    let mut patched = real.snapshot.clone();
    let battle = 24 + 39;
    patched[battle..battle + 2].copy_from_slice(&live_scenario.to_le_bytes());
    let crc = astrals_sim::legend::snapshot_crc32(&patched[24..]);
    patched[16..20].copy_from_slice(&crc.to_le_bytes());
    assert!(
        LegendCampaign::restore(&patched).is_err(),
        "the snapshot path must refuse a board its seed does not select"
    );
}

// ---------------------------------------------------------------------------
// Refusals and invariants
// ---------------------------------------------------------------------------

/// Every impossible description is refused with `None`, never a panic and never a
/// silently dropped unit.
#[test]
fn live_constructor_refuses_impossible_positions() {
    let base_units = [
        LiveUnit { job_id: "TYRANT_JOB", tile: 13, health: 10, max_health: 10, used: false, revenge: 0 },
        LiveUnit { job_id: "ACOLYTE_JOB", tile: 14, health: 5, max_health: 8, used: false, revenge: 0 },
    ];
    let base = LivePosition {
        scenario_index: 24,
        units: &base_units,
        encounter_index: 0,
        turn: 1,
        blocked: 0,
        party_jobs: ["TYRANT_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"],
        leader: 0,
        seed: 1702159361,
        xp: 0,
        minion_job_code: None,
        minions_per_turn: 0,
        summon_codes: [[0; 4]; 3],
        equipped: &[] as &[(i16, i16)],
        scroll_codes: [0; 4],
    };
    assert!(LegendCampaign::from_live(base.clone()).is_some(), "the baseline must be accepted");

    let overlap = [
        LiveUnit { job_id: "TYRANT_JOB", tile: 13, health: 10, max_health: 10, used: false, revenge: 0 },
        LiveUnit { job_id: "ACOLYTE_JOB", tile: 13, health: 5, max_health: 8, used: false, revenge: 0 },
    ];
    assert!(
        LegendCampaign::from_live(LivePosition { units: &overlap, ..base }).is_none(),
        "two living units on one tile must be refused"
    );

    // A dead unit may share a tile: `restore` excludes zero-health units from the check
    // because a later spawn legitimately reuses the cell.
    let dead_overlap = [
        LiveUnit { job_id: "TYRANT_JOB", tile: 13, health: 0, max_health: 10, used: false, revenge: 0 },
        LiveUnit { job_id: "ACOLYTE_JOB", tile: 13, health: 5, max_health: 8, used: false, revenge: 0 },
    ];
    assert!(
        LegendCampaign::from_live(LivePosition { units: &dead_overlap, ..base }).is_some(),
        "a dead unit and a living one may share a tile"
    );

    let off_board = [LiveUnit {
        job_id: "TYRANT_JOB",
        tile: 31,
        health: 10,
        max_health: 10,
        used: false, revenge: 0,
    }];
    assert!(
        LegendCampaign::from_live(LivePosition { units: &off_board, ..base }).is_none(),
        "tile 31 is not a board cell and must be refused"
    );

    let one_unit = [LiveUnit {
        job_id: "TYRANT_JOB",
        tile: 13,
        health: 10,
        max_health: 10,
        used: false, revenge: 0,
    }];
    assert!(
        LegendCampaign::from_live(LivePosition {
            units: &one_unit,
            party_jobs: ["ACOLYTE_JOB", "TYRANT_JOB", "ARCHITECT_JOB"],
            ..base
        })
        .is_none(),
        "a roster out of role order must be refused"
    );

    let unknown = [LiveUnit {
        job_id: "NOT_A_JOB",
        tile: 13,
        health: 1,
        max_health: 1,
        used: false, revenge: 0,
    }];
    assert!(
        LegendCampaign::from_live(LivePosition { units: &unknown, ..base }).is_none(),
        "an unknown job id must be refused"
    );

    assert!(
        LegendCampaign::from_live(LivePosition { scenario_index: 200, ..base }).is_none(),
        "a scenario index with no board must be refused"
    );
    assert!(
        LegendCampaign::from_live(LivePosition { leader: 3, ..base }).is_none(),
        "a leader slot outside the party must be refused"
    );
}

/// The encoded position must not depend on the seed: the seed only affects *future*
/// steps, and a read-only view is never stepped.
#[test]
fn seed_does_not_change_the_encoded_position() {
    let units = [
        LiveUnit { job_id: "TYRANT_JOB", tile: 13, health: 10, max_health: 10, used: false, revenge: 0 },
        LiveUnit { job_id: "ACOLYTE_JOB", tile: 14, health: 5, max_health: 8, used: false, revenge: 0 },
        LiveUnit { job_id: "ARCHITECT_JOB", tile: 15, health: 3, max_health: 9, used: false, revenge: 0 },
    ];
    let base = LivePosition {
        scenario_index: 24,
        units: &units,
        encounter_index: 0,
        turn: 3,
        blocked: 0b101,
        party_jobs: ["TYRANT_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"],
        leader: 2,
        seed: 1,
        xp: 0,
        minion_job_code: None,
        minions_per_turn: 0,
        summon_codes: [[0; 4]; 3],
        equipped: &[] as &[(i16, i16)],
        scroll_codes: [0; 4],
    };
    let first = LegendCampaign::from_live(base.clone()).expect("valid");
    let second =
        LegendCampaign::from_live(LivePosition { seed: 999_999_937, ..base }).expect("valid");
    let mut a = [0i16; LEGEND_FULL_OBS];
    let mut b = [0i16; LEGEND_FULL_OBS];
    first.write_full_observation(&mut a);
    second.write_full_observation(&mut b);

    assert_eq!(a, b, "the encoded position must not depend on the seed");
    assert_eq!(a[3], 24, "obs[3] is the scenario the client reported");
    assert_eq!(a[6], 3, "obs[6] is the turn the client reported");
}

/// The constructor must not change what `restore` accepts. This is the guard against a
/// later "cleanup" that relaxes the snapshot path too.
#[test]
fn the_snapshot_path_stays_strict() {
    let seed = 1702159361u64;
    let real = real_position(seed).expect("the seeded campaign reaches a battle");
    assert!(
        LegendCampaign::restore(&real.snapshot).is_ok(),
        "the position's own snapshot must still restore"
    );
    let other = (0..64u16)
        .find(|&s| s != real.scenario && astrals_sim::legend::legend_board(s).is_some())
        .expect("another board exists");
    let mut patched = real.snapshot.clone();
    let battle = 24 + 39;
    patched[battle..battle + 2].copy_from_slice(&other.to_le_bytes());
    let crc = astrals_sim::legend::snapshot_crc32(&patched[24..]);
    patched[16..20].copy_from_slice(&crc.to_le_bytes());
    assert!(
        LegendCampaign::restore(&patched).is_err(),
        "restore must keep rejecting a board its seed does not select"
    );
}

// ---------------------------------------------------------------------------
// Claim 3: a live position can be *searched*
// ---------------------------------------------------------------------------

/// Coach needs a steppable campaign to search. The question this answers: does the
/// search read anything that only a seed-derived setup provides?
///
/// `legend_deep_search` reads exactly three things off the campaign -- `phase()`,
/// `battle()` and `party()` -- and steps `LegendBattle`/`LegendParty` from there. It
/// never touches `setup`, so a campaign built by `from_live` (synthesised setup,
/// real board) is searchable. If this test fails, the blocker is real; if it passes,
/// Coach is a plumbing gap, not a modelling one.
#[test]
fn a_live_position_can_be_searched() {
    use astrals_sim::legend::{SearchConfig, coach_search_slot};

    let seed = 1702159361u64;
    let real = real_position(seed).expect("the seeded campaign reaches a battle");
    let units = real.live_units();
    let campaign = LegendCampaign::from_live(LivePosition {
        scenario_index: real.scenario,
        units: &units,
        encounter_index: usize::from(real.encounter),
        turn: real.turn,
        blocked: real.blocked,
        party_jobs: real.party,
        leader: 0,
        seed,
        xp: 0,
        minion_job_code: None,
        minions_per_turn: 0,
        summon_codes: real.summon_codes,
        equipped: &real.equipped,
        scroll_codes: real.scroll_codes,
    })
    .expect("the live constructor accepts the position");

    // The legal set is read before the campaign moves into the batch: `coach_search_slot`
    // takes the campaign by value, and a campaign is not `Copy`.
    let legal: std::collections::HashSet<i32> = campaign.legal_actions().map(i32::from).collect();
    let searched = coach_search_slot(&[campaign], 0, SearchConfig::LIGHT, 7)
        .expect("a live position at a battle decision is searchable");

    assert!(searched.action >= 0, "the search must choose an action");
    assert!(
        searched.expansions > 0,
        "the search must expand at least one node"
    );
    assert!(
        !searched.candidates.is_empty(),
        "Coach needs root candidates, not just the chosen action"
    );
    assert!(
        searched.total_visits > 0,
        "candidate visit shares need a nonzero root total"
    );
    // Every candidate must be an action the position actually allows: drawing an
    // illegal one would point the player at a move the game rejects.
    for candidate in &searched.candidates {
        assert!(
            legal.contains(&candidate.action),
            "candidate {} is not legal for this position",
            candidate.action
        );
    }
}
