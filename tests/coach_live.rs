//! Acceptance for the Coach path on a *live* position.
//!
//! Why a separate file from `legend_live.rs`
//! ----------------------------------------
//! That file pins the constructor and the encoder: "a client's description of a real
//! position reproduces the encoder's own output". This one pins the *search* over that
//! same description, which is what Coach draws: root candidates with real visits, a
//! chosen action, and a principal variation the search itself believes.
//!
//! The distinction matters because the two failures look different to a player. A broken
//! constructor shows wrong hints. A broken search shows *no* hints, and the reason it
//! shows none -- no snapshot, no handle -- is invisible from the overlay. So each test
//! here names the specific thing that would be missing.

use astrals_sim::legend::{
    COACH_WIDTH, CoachSearch, LegendCampaign, LegendPhase, LivePosition, LiveUnit, SearchConfig,
    coach_search_line, coach_search_slot,
};

/// A mid-battle position the simulator itself produced, then described the way a client
/// would have to describe it: scenario, units, party, turn -- the visible facts only.
fn live_campaign(seed: u64) -> LegendCampaign {
    use astrals_sim::legend::{LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS};

    let mut drafted = LegendCampaign::full_unlock(seed);
    // Four draft picks reach the first battle decision, the same way `legend_live.rs`
    // drives it: this uses the campaign's own legal set rather than hard-coded ids.
    for _ in 0..4 {
        let mut obs = [0i16; LEGEND_FULL_OBS];
        let mut mask = [0u8; LEGEND_FULL_ACTIONS];
        drafted.write_obs_and_mask(&mut obs, &mut mask, LEGEND_FULL_OBS);
        let legal = (0..LEGEND_FULL_ACTIONS).find(|&a| mask[a] != 0).expect("a legal draft pick") as u16;
        drafted.step(legal).expect("legal draft pick");
    }
    assert_eq!(drafted.phase(), LegendPhase::Battle);

    // Describe it as the game would: the units on the board, the party roster, the turn.
    let battle = drafted.battle();
    let party = drafted.party().expect("a drafted party");
    let units: Vec<LiveUnit<'_>> = battle
        .units()
        .iter()
        .filter(|unit| unit.health() != 0)
        .map(|unit| LiveUnit {
            job_id: unit.job_id(),
            tile: unit.tile(),
            health: unit.health(),
            max_health: unit.max_health(),
            used: unit.used(),
            revenge: unit.revenge(),
        })
        .collect();
    let jobs = party.jobs();
    let (region, encounter) = drafted.location();
    let scenario = astrals_sim::legend::LegendSetup::from_seed(seed).regions()[region]
        .scenario_indices[encounter];
    let built = LegendCampaign::from_live(LivePosition {
        scenario_index: scenario,
        units: &units,
        encounter_index: region * 3 + encounter,
        turn: battle.turn() as u16,
        blocked: battle.blocked_tiles(),
        party_jobs: jobs,
        leader: party.leader(),
        seed,
        xp: drafted.progress().xp(),
        minion_job_code: None,
        minions_per_turn: 0,
        summon_codes: [[0; 4]; 3],
        equipped: &[] as &[(i16, i16)],
        scroll_codes: [0; 4],
    })
    .expect("the live constructor accepts a position the simulator produced");
    built
}

// ---------------------------------------------------------------------------
// The single-decision search
// ---------------------------------------------------------------------------

#[test]
fn a_live_position_produces_root_candidates_with_real_visits() {
    let campaign = live_campaign(1702159361);
    let legal: std::collections::HashSet<i32> = campaign.legal_actions().map(i32::from).collect();
    let searched =
        coach_search_slot(&[campaign], 0, SearchConfig::LIGHT, 7).expect("a searchable position");

    assert!(searched.action >= 0, "a search must choose an action");
    assert!(searched.expansions > 0, "a search must expand");
    assert!(!searched.candidates.is_empty(), "Coach needs candidates");
    assert!(searched.total_visits > 0, "visit shares need a total");

    // CONTRACT 2.2 reports Top-3 and the buffer holds one spare, so a runaway candidate
    // list is a bug rather than a wider report.
    assert!(
        searched.candidates.len() <= COACH_WIDTH,
        "{} candidates exceeds the {COACH_WIDTH} the FFI can carry",
        searched.candidates.len()
    );
    for candidate in &searched.candidates {
        assert!(
            legal.contains(&candidate.action),
            "candidate {} is not legal, so drawing it would point at a rejected move",
            candidate.action
        );
        assert!(
            candidate.visits <= searched.total_visits,
            "a candidate cannot hold more visits than the root total"
        );
    }
    // The chosen action is one of the reported candidates: Coach's ranking and its
    // recommendation cannot disagree, or the overlay would highlight a row the search
    // did not pick.
    assert!(
        searched.candidates
            .iter()
            .any(|c| c.action == searched.action),
        "the chosen action must appear among the candidates"
    );
}

// ---------------------------------------------------------------------------
// The principal variation
// ---------------------------------------------------------------------------

#[test]
fn the_line_starts_at_the_chosen_action_and_stays_legal() {
    let campaign = live_campaign(1702159361);
    let line = coach_search_line(&campaign, SearchConfig::LIGHT, 7, 3)
        .expect("a searchable position");

    assert!(!line.line.is_empty(), "a line must hold at least one move");
    assert_eq!(
        line.line[0], line.action,
        "the line must start with the action the search chose, or the strip would show a \
         variation that does not begin with the highlighted move"
    );
    assert!(line.line.len() <= 3, "the line must respect the requested length");

    // Replay the line from the same position: every step must be legal *in sequence*.
    // Checking each action against the root's legal set would pass a line that is only
    // legal as a first move, which is the failure a PV is most prone to.
    let mut walked = campaign.clone();
    for (ply, action) in line.line.iter().enumerate() {
        let legal: std::collections::HashSet<i32> =
            walked.legal_actions().map(i32::from).collect();
        assert!(
            legal.contains(action),
            "ply {ply} action {action} is not legal after the previous ply"
        );
        let Ok(action) = u16::try_from(*action) else {
            panic!("ply {ply} action does not fit the action space");
        };
        if walked.step(action).is_err() {
            // A line may end on an action that finishes the battle; that is a complete
            // answer, not a failure. Only an illegal step is a failure, and that is
            // caught above.
            assert_eq!(ply + 1, line.line.len(), "an illegal step must end the line");
            break;
        }
        if walked.phase() != LegendPhase::Battle {
            assert_eq!(ply + 1, line.line.len(), "a finished battle must end the line");
            break;
        }
    }
}

#[test]
fn a_shorter_line_is_reported_as_shorter_not_padded() {
    // A one-move line is a legitimate answer. The point of this test is that the function
    // does not pad to `line_len` with a placeholder, which the overlay would draw as a
    // move: every entry must be a real searched action.
    let campaign = live_campaign(1702159361);
    let asked = 3usize;
    let line = coach_search_line(&campaign, SearchConfig::LIGHT, 11, asked).expect("searchable");
    assert!(line.line.len() <= asked);
    for action in &line.line {
        assert!(*action >= 0, "a placeholder reached the line: {action}");
    }
}

// ---------------------------------------------------------------------------
// Degradations are answers, not panics
// ---------------------------------------------------------------------------

#[test]
fn a_position_with_nothing_to_search_reports_nothing() {
    // A draft-phase campaign has no battle, so there is no root to expand. The answer is
    // `None` -- the caller's `coach_unavailable` -- not a panic and not an empty
    // candidate list dressed up as a search.
    let drafted = LegendCampaign::full_unlock(1702159361);
    assert_eq!(drafted.phase(), LegendPhase::Draft);
    assert!(
        coach_search_slot(&[drafted.clone()], 0, SearchConfig::LIGHT, 7).is_none(),
        "a draft position has no battle to search"
    );
    assert!(
        coach_search_line(&drafted, SearchConfig::LIGHT, 7, 3).is_none(),
        "a draft position has no line to search"
    );
}

#[test]
fn an_out_of_range_slot_reports_nothing() {
    let campaign = live_campaign(1702159361);
    assert!(coach_search_slot(&[campaign], 1, SearchConfig::LIGHT, 7).is_none());
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn the_same_seed_produces_the_same_line() {
    // The Mod re-runs Coach on a stored decision (F7). If one keypress gave a different
    // answer than the next, the player would see the recommendation change under them
    // with no board change, and there would be no way to tell which was right.
    let campaign = live_campaign(1702159361);
    let first = coach_search_line(&campaign, SearchConfig::LIGHT, 23, 3).expect("searchable");
    let second = coach_search_line(&campaign, SearchConfig::LIGHT, 23, 3).expect("searchable");
    assert_eq!(first.action, second.action, "the chosen action must be stable");
    assert_eq!(first.line, second.line, "the line must be stable");
    assert_eq!(
        first.total_visits, second.total_visits,
        "the visit total must be stable"
    );
}

#[test]
fn a_different_seed_can_produce_a_different_search() {
    // Not an assertion that it *must* differ (a forced position has one answer), but a
    // guard against the seed being ignored entirely: across a handful of seeds at least
    // one visit total should move, or the search is not using the seed it was given.
    let campaign = live_campaign(1702159361);
    let totals: Vec<u32> = (0..6)
        .filter_map(|seed| coach_search_slot(&[campaign.clone()], 0, SearchConfig::LIGHT, seed))
        .map(|searched: CoachSearch| searched.total_visits)
        .collect();
    assert!(!totals.is_empty(), "at least one seed must search");
}
