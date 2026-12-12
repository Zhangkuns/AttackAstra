mod snap;
use super::camp::SCROLL_SLOTS;
use super::{LegendBattle, LegendParty, LegendReward, LegendSetup, legend_champions};
pub use snap::{TOTAL_LEN, layout_rows};
use crate::batch::LengthError;
use crate::rng::Pcg32;
use crate::settlement::Progress;
use crate::{ACTION_COUNT, Outcome, StepError, TILE_COUNT};
use rayon::prelude::*;

pub const LEGEND_CONTINUE: u16 = ACTION_COUNT as u16;
pub const LEGEND_PICK_CHAMPION: u16 = LEGEND_CONTINUE + 1;
pub const LEGEND_PICK_LEADER: u16 = LEGEND_PICK_CHAMPION + 12;
pub const LEGEND_OPEN_SCROLL: u16 = LEGEND_PICK_LEADER + 3;
pub const LEGEND_OPEN_SUMMON: u16 = LEGEND_OPEN_SCROLL + 1;
pub const LEGEND_OPEN_UPGRADE: u16 = LEGEND_OPEN_SUMMON + 1;
pub const LEGEND_SKIP_SCROLL: u16 = LEGEND_OPEN_UPGRADE + 1;
pub const LEGEND_PICK_SUMMON: u16 = LEGEND_SKIP_SCROLL + 1;
pub const LEGEND_PICK_UPGRADE: u16 = LEGEND_PICK_SUMMON + 3;
pub const LEGEND_PICK_SCROLL: u16 = LEGEND_PICK_UPGRADE + 3;
pub const LEGEND_CAST_SCROLL: u16 = LEGEND_PICK_SCROLL + 2 * 16 * 3;
pub const LEGEND_CAST_SUMMON: u16 = LEGEND_CAST_SCROLL + SCROLL_SLOTS as u16;
pub(super) const SUMMON_SLOTS_PER_CHAMPION: usize = 4;
pub(super) const SUMMON_SLOTS: usize = 3 * SUMMON_SLOTS_PER_CHAMPION;
pub const LEGEND_FULL_ACTIONS: usize = LEGEND_CAST_SUMMON as usize + SUMMON_SLOTS * TILE_COUNT;
pub const LEGEND_PREVIEW_DIM: usize = 10;
const PREVIEW_RNG_SEED: u64 = 0x5052_4556_4945_5731;
const ENCOUNTER_COUNT: usize = 12;

/// Search profile and tactical-fallback threshold shared by the live-batch
/// teacher and the CLI. Defaults preserve the frozen P0 teacher; sweeps
/// override them with `ASTRA_TEACHER_CONFIG` / `ASTRA_TEACHER_FALLBACK`.
pub fn teacher_plan() -> (super::deep_search::SearchConfig, usize, bool) {
    use std::sync::OnceLock;
    static PLAN: OnceLock<(super::deep_search::SearchConfig, usize, bool)> = OnceLock::new();
    *PLAN.get_or_init(|| {
        let config = std::env::var("ASTRA_TEACHER_CONFIG")
            .ok()
            .and_then(|name| super::deep_search::SearchConfig::named(&name))
            .unwrap_or(super::deep_search::SearchConfig::DEEP);
        let fallback = std::env::var("ASTRA_TEACHER_FALLBACK")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(super::teacher::FALLBACK_BATTLE_ACTIONS);
        let one_step =
            std::env::var("ASTRA_TEACHER_FALLBACK_POLICY").is_ok_and(|name| name == "one-step");
        (config, fallback, one_step)
    })
}
pub(crate) const LEGEND_OBS: usize = 8 + TILE_COUNT * 7;
pub(crate) const LEGEND_V2_OBS: usize = LEGEND_OBS + 42;
pub(crate) const LEGEND_V3_OBS: usize = LEGEND_V2_OBS + 9;
pub const LEGEND_V4_OBS: usize = LEGEND_V3_OBS + SUMMON_SLOTS;
pub const LEGEND_TILE_MODIFIER_WIDTH: usize = 5;
pub(crate) const LEGEND_V5_OBS: usize = LEGEND_V4_OBS + TILE_COUNT * LEGEND_TILE_MODIFIER_WIDTH + 4;
pub const LEGEND_FULL_OBS: usize = LEGEND_V5_OBS + 1;

pub fn legend_scroll_action(side: usize, replace: u8, drop: u8) -> Option<u16> {
    (side < 2 && replace < 16 && drop < 3)
        .then(|| LEGEND_PICK_SCROLL + (side as u16 * 16 + u16::from(replace)) * 3 + u16::from(drop))
}

fn decode_scroll_action(action: u16) -> (usize, u8, u8) {
    let off = action - LEGEND_PICK_SCROLL;
    (usize::from(off / 48), (off / 3 % 16) as u8, (off % 3) as u8)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum LegendPhase {
    Battle,
    Camp,
    Victory,
    Defeat,
    Draft,
}

/// One unit in a position an external client (the Mod) observed on a live board.
///
/// The base record. `restore_live_state` supplies the remaining modifiers.
/// `job_id` is a catalog id (`"TYRANT_JOB"`,
/// `"GOBLIN_JOB"`, ...), not a discriminator, so a client never has to mirror the
/// enum's numbering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LiveUnit<'a> {
    pub job_id: &'a str,
    pub tile: u8,
    pub health: u16,
    pub max_health: u16,
    pub used: bool,
    pub revenge: u16,
}

/// A live position, described by the client that observed it.
///
/// `scenario_index` is the board the game is actually on, and the encoder emits it
/// in obs[3] verbatim: the policy was trained with a real map index there, so this
/// is the one field that must be truthful rather than derived.
///
/// `Default` exists so a caller that only knows the battle half (or a test) can set
/// the fields it has and leave the rest absent, rather than spelling out every field:
/// an absent `summon_codes` is zero and an absent `equipped` list is empty, which is
/// exactly "the client did not report these".
#[derive(Clone, Debug, Eq, PartialEq, Default)]
pub struct LivePosition<'a> {
    pub scenario_index: u16,
    pub units: &'a [LiveUnit<'a>],
    /// Monotone 0..11, `region * 3 + encounter`.
    pub encounter_index: usize,
    pub turn: u16,
    pub blocked: u32,
    /// One champion id per role, in role order.
    pub party_jobs: [&'a str; 3],
    pub leader: usize,
    pub seed: u64,
    pub xp: u32,
    pub minion_job_code: Option<u8>,
    pub minions_per_turn: u8,
    /// Per champion, the four summon codes shown on the party card, in the order the
    /// party UI lists them. The observation reads these (`party.write_observation`
    /// writes obs[8..20] of the party block), so a client that can see the summons
    /// must report them; an empty entry is `0`.
    pub summon_codes: [[i16; 4]; 3],
    /// Equipped passive pairs as `(champion code, passive code)`, the same numbering
    /// the observation's party block carries.
    pub equipped: &'a [(i16, i16)],
    /// The four scroll slots as the observation's spell codes; `0` is "empty".
    pub scroll_codes: [i16; 4],
}


#[derive(Clone)]
pub struct LegendCampaign {
    setup: LegendSetup,
    encounter_index: usize,
    battle: Option<LegendBattle>,
    draft: Option<[Option<usize>; 3]>,
    party: Option<LegendParty>,
    seed: u64,
    progress: Progress,
    phase: LegendPhase,
    random_roster: bool,
    // Only during live construction: (reported range, static bonus) before
    // the extended record supplies speed and full-width haste.
    live_ranges: Option<[(u8, i16); 3]>,
}

impl LegendCampaign {
    pub fn new(seed: u64) -> Self {
        let setup = LegendSetup::from_seed(seed);
        let battle = LegendBattle::from_setup_inline(
            setup
                .encounter_inline(0, 0)
                .expect("first Legend encounter"),
            Pcg32::new(seed),
            Pcg32::new(seed),
        )
        .expect("supported Legend encounter");
        Self {
            setup,
            encounter_index: 0,
            battle: Some(battle),
            draft: None,
            party: None,
            seed,
            progress: Progress::default(),
            phase: LegendPhase::Battle,
            random_roster: false,
            live_ranges: None,
        }
    }

    pub fn full_unlock(seed: u64) -> Self {
        Self {
            setup: LegendSetup::from_seed(seed),
            encounter_index: 0,
            battle: None,
            draft: Some([None; 3]),
            party: None,
            seed,
            progress: Progress::default(),
            phase: LegendPhase::Draft,
            random_roster: false,
            live_ranges: None,
        }
    }

    /// Start all-unlocked Legend 12 with the environment drawing one legal
    /// champion per role. `team_seed` is independent from the campaign seed so
    /// the roster can be recorded and replayed separately. The first policy
    /// decision is the captain draft that follows.
    pub fn full_unlock_random_roster(seed: u64, team_seed: u64) -> Self {
        let mut campaign = Self::full_unlock(seed);
        campaign.random_roster = true;
        let mut rng = Pcg32::new(team_seed);
        while campaign.draft.is_some_and(|draft| draft.contains(&None)) {
            let legal = campaign.legal_actions().collect::<Vec<_>>();
            let pick = legal[rng.next() as usize % legal.len()];
            campaign.step(pick).expect("legal random roster pick");
        }
        campaign
    }

    /// Champions already drawn by the environment, in role order.
    pub fn drafted_roster(&self) -> Option<[&'static str; 3]> {
        let draft = self.draft?;
        Some([
            legend_champions()[draft[0]?].id.as_str(),
            legend_champions()[draft[1]?].id.as_str(),
            legend_champions()[draft[2]?].id.as_str(),
        ])
    }

    /// Replace only future battle/party randomness for a branch rollout.
    /// The realized state (progress, inventory, map, units) is unchanged.
    pub fn resample_future_rng(&mut self, seed: u64) {
        if let Some(battle) = &mut self.battle {
            battle.resample_tactical_rng(seed);
        }
        if let Some(party) = &mut self.party {
            party.resample_rng(seed ^ 0x9e37_79b9_7f4a_7c15);
        }
    }

    pub fn reset(&mut self, seed: u64) {
        *self = if self.random_roster {
            Self::full_unlock_random_roster(
                seed,
                super::seed::mix_seed(seed, super::seed::TEAM_SEED_SALT),
            )
        } else if self.draft.is_some() || self.party.is_some() {
            Self::full_unlock(seed)
        } else {
            Self::new(seed)
        };
    }
    pub fn party(&self) -> Option<&LegendParty> {
        self.party.as_ref()
    }
    pub fn location(&self) -> (usize, usize) {
        (self.encounter_index / 3, self.encounter_index % 3)
    }
    pub fn battle(&self) -> &LegendBattle {
        self.battle
            .as_ref()
            .expect("battle requested before roster selection")
    }

    /// The battle, or `None` in Draft.
    ///
    /// Use this wherever the caller can legitimately be in another phase: a panic inside
    /// the simulator FFI is an abort, and `panic = "abort"` in the Mod's native crate means
    /// it takes the game down with it. `battle()` stays panicking for the places that have
    /// already established the phase, because there a `None` would be a silent wrong answer
    /// rather than a loud one.
    pub fn battle_opt(&self) -> Option<&LegendBattle> {
        self.battle.as_ref()
    }
    #[cfg(test)]
    pub(super) fn set_abattoir_fixture(&mut self) {
        self.battle.as_mut().unwrap().set_abattoir_fixture();
    }
    #[cfg(test)]
    pub(super) fn opening_fixture_parts(&mut self) -> (&mut LegendParty, &mut LegendBattle) {
        (self.party.as_mut().unwrap(), self.battle.as_mut().unwrap())
    }
    pub fn progress(&self) -> Progress {
        self.progress
    }
    pub fn phase(&self) -> LegendPhase {
        self.phase
    }

    /// Build a read-only campaign around a position the *game* is in.
    ///
    /// Why this exists
    /// ---------------
    /// `restore` recomputes `LegendSetup::from_seed(campaign.seed)` and rejects a
    /// stored board that is not the scenario that setup selects for the encounter
    /// (`snap.rs`, `campaign.battle.board`). That is the right rule for a snapshot,
    /// whose whole promise is "this is exactly a position this simulator produced".
    /// It is the wrong rule for the tutor: a running game builds its own route with
    /// its own RNG, so its (seed, scenario) pairs legitimately differ from this
    /// crate's, and no snapshot a GDScript client can write will ever validate.
    ///
    /// This constructor therefore takes the position as given and *synthesises* the
    /// setup so the encoder emits the truth. `write_base_and_units` writes
    /// `obs[3] = setup.regions()[r].scenario_indices[e]`, so a setup that stores the
    /// live scenario index for this encounter is what makes obs[3] truthful -- the
    /// model was trained with a real map index there, and a lie would move the
    /// policy off-distribution in a way no unit field could compensate for.
    ///
    /// This reconstructs the visible loadout without running encounter setup.
    /// Live callers apply movement and then `restore_live_state` for the current
    /// decision's modifiers, temporary skills and history. Future RNG is seeded,
    /// not a continuation of the game's streams.
    ///
    /// Validation: every unit is checked against the board and the job catalog, at
    /// most one living unit per tile, and the roster must be one champion per role in
    /// role order. A rejected argument returns `None`; nothing panics.
    pub fn from_live(position: LivePosition<'_>) -> Option<Self> {
        let board = super::legend_board(position.scenario_index)?;
        if position.units.len() > super::battle::UNIT_CAP_LIVE {
            return None;
        }
        if position.encounter_index >= ENCOUNTER_COUNT
            || position.minion_job_code.is_some_and(|code| {
                !super::battle::job_from_code(code).is_some_and(|job| job.is_minion())
            })
        {
            return None;
        }
        let mut party =
            LegendParty::new(position.seed, position.party_jobs, position.leader, false).ok()?;
        party.set_live_visible(position.summon_codes, position.equipped, position.scroll_codes)?;
        let progress = Progress::new(position.xp);
        party.set_live_level(progress.level() as u8);

        // Units, validated against the board exactly as `battle::snap::restore` does.
        let mut units = super::battle::inline_units_new();
        let mut seen_tiles = 0u32;
        let mut enemy_flags = 0u8;
        for live in position.units {
            if usize::from(live.tile) >= TILE_COUNT {
                return None;
            }
            let job = super::battle::job_for_id(live.job_id)?;
            if live.health != 0 {
                let bit = 1u32 << live.tile;
                if seen_tiles & bit != 0 {
                    return None;
                }
                seen_tiles |= bit;
            }
            if job.is_astral() {
                enemy_flags |= job.enemy_flag();
            }
            super::battle::inline_units_push(
                &mut units,
                super::battle::legend_unit_live(job, live.tile, live.health, live.max_health, live.used, live.revenge),
            );
        }

        // The battle: real board, real units, real blocked mask and turn. Everything
        // derived from RNG starts from the campaign seed, which only affects *future*
        // steps in previews and search.
        let rng = Pcg32::new(position.seed);
        let mut battle = super::battle::LegendBattle::from_live_parts(
            board,
            units,
            position.blocked & ((1u32 << TILE_COUNT) - 1),
            enemy_flags,
            rng,
            Pcg32::new(position.seed ^ 0x9e37_79b9_7f4a_7c15),
            u32::from(position.turn),
            position.minion_job_code,
            position.minions_per_turn,
        );

        // Legacy callers can construct partial descriptions, but only a complete
        // roster in simulator order is executable.
        let live_ranges = if position.units.len() >= 3 {
            battle.install_live_party(&party, position.summon_codes)?;
            Some(std::array::from_fn(|i| (0, battle.units[i].move_range_bonus)))
        } else {
            None
        };

        // Synthesised setup: the live scenario in the slot this encounter reads. The
        // biome controls nothing the observation reads (only the minion job does, and
        // the caller supplies that), so it is taken from the region's own family when
        // the index says so, else BOSS.
        let scenario = position.scenario_index;
        let regions = std::array::from_fn(|i| super::LegendRegion {
            biome_id: if i == 3 { "BOSS_BIOME" } else { "SWAMP_BIOME" },
            // Only this encounter's slot is read, and only its scenario is used.
            scenario_indices: [scenario, scenario, scenario],
        });
        let setup = super::LegendSetup::from_live(scenario, regions);

        Some(Self {
            setup,
            encounter_index: position.encounter_index,
            battle: Some(battle),
            draft: None,
            party: Some(party),
            seed: position.seed,
            progress,
            phase: LegendPhase::Battle,
            random_roster: false,
            live_ranges,
        })
    }

    /// Live clients observe the final range, including upgrades. Preserve the
    /// residual bonus separately so expiring fatigue/haste still works in search.
    pub(crate) fn set_live_movement(&mut self, slot: usize, range: u8, flags: u8, haste: u8) {
        let b = self.battle.as_mut().expect("live battle");
        if flags & 8 != 0 {
            b.set_live_recent_mover(slot);
        }
        let u = &mut b.units[slot];
        u.fatigue = flags & 1 != 0;
        u.ignore_obstacles |= flags & 2 != 0;
        u.confuse = flags & 4 != 0;
        u.haste = u16::from(haste);
        if let Some(ranges) = &mut self.live_ranges {
            ranges[slot].0 = range;
            b.calibrate_live_range(slot, ranges[slot]);
        }
    }

    /// Optional live wave suffix: base length, one-based rotating node (0 fixed), eight job codes.
    pub(crate) fn set_live_waves(&mut self, waves: &[i32]) -> bool {
        self.battle.as_mut().is_some_and(|b| b.set_live_waves(waves))
    }

    /// Finish a live decision after `set_live_movement`. Reject a malformed
    /// extension atomically; no observation or search should use a partial row.
    pub(crate) fn restore_live_state(&mut self, state: &[i32], units: &[[i32; 20]]) -> bool {
        let (Some(ranges), Some(battle), Some(party), Ok(state)) = (
            self.live_ranges,
            self.battle.as_mut(),
            self.party.as_mut(),
            <&[i32; 40]>::try_from(state),
        ) else {
            return false;
        };
        let mut restored = battle.clone();
        let mut inventory = party.clone();
        if restored
            .restore_live_state(&mut inventory, state, units, ranges)
            .is_none()
        {
            return false;
        }
        *battle = restored;
        *party = inventory;
        self.live_ranges = None;
        true
    }

    #[inline]
    pub(crate) fn write_observation(&self, obs: &mut [i16]) {
        self.write_base_and_units(obs, None);
    }

    #[inline]
    fn write_base_and_units(&self, obs: &mut [i16], mut ext: Option<&mut [i16]>) {
        let Some(battle) = &self.battle else {
            obs.fill(0);
            (obs[0], obs[3], obs[5]) = (i16::from(LegendPhase::Draft as u8), -1, 1);
            return;
        };
        let (r, e) = self.location();
        obs[..8].copy_from_slice(&[
            i16::from(self.phase as u8),
            r as i16,
            e as i16,
            self.setup.regions()[r].scenario_indices[e] as i16,
            self.progress.xp().min(i16::MAX as u32) as i16,
            self.progress.level() as i16,
            battle.turn().min(i16::MAX as u32) as i16,
            battle.actions().clamp(i16::MIN.into(), i16::MAX.into()) as i16,
        ]);
        let board = battle.board();
        obs[8..LEGEND_OBS].copy_from_slice(&board.base_obs);
        let blocked = battle.blocked_tiles();
        if blocked != board.blocked {
            for tile in crate::BitIndexes(blocked ^ board.blocked) {
                obs[8 + tile * 7 + 2] = ((blocked >> tile) & 1) as i16;
            }
        }
        for u in battle.units().iter().filter(|u| u.health() != 0) {
            let t = usize::from(u.tile());
            obs[8 + t * 7 + 3..8 + t * 7 + 7].copy_from_slice(&u.tile_features());
            if let Some(ref mut e) = ext {
                e[t * LEGEND_TILE_MODIFIER_WIDTH..(t + 1) * LEGEND_TILE_MODIFIER_WIDTH]
                    .copy_from_slice(&u.modifier_features());
            }
        }
    }

    pub fn write_full_observation(&self, obs: &mut [i16; LEGEND_FULL_OBS]) {
        let (legacy, ext) = obs.split_at_mut(LEGEND_V4_OBS);
        ext.fill(0);
        if self.phase != LegendPhase::Battle {
            self.write_v4_observation(legacy);
            return;
        }
        self.write_base_and_units(&mut legacy[..LEGEND_OBS], Some(ext));
        self.write_v4_tail(legacy);
        let b = self.battle();
        let tail = &mut ext[TILE_COUNT * LEGEND_TILE_MODIFIER_WIDTH..];
        tail[0] = b.previous_skill_code();
        tail[1..4].copy_from_slice(&b.observation_counters());
        tail[4] = b.last_scroll_code();
    }

    pub(crate) fn write_v4_observation(&self, obs: &mut [i16]) {
        debug_assert_eq!(obs.len(), LEGEND_V4_OBS);
        self.write_base_and_units(&mut obs[..LEGEND_OBS], None);
        self.write_v4_tail(obs);
    }

    #[inline]
    fn write_v4_tail(&self, obs: &mut [i16]) {
        let extra = &mut obs[LEGEND_OBS..];
        extra.fill(0);
        if let Some(draft) = self.draft {
            for (slot, i) in extra.iter_mut().zip(draft) {
                *slot = i.map_or(0, |i| i as i16 + 1);
            }
        }
        let Some(party) = &self.party else { return };
        party.write_observation(&mut extra[..42]);
        if self.phase == LegendPhase::Battle {
            let b = self.battle();
            b.write_temporary_summons(&mut extra[8..20]);
            for (s, u) in b.units()[..3].iter().enumerate() {
                if u.health() != 0 {
                    (extra[42 + s], extra[45 + s]) = (u.haste() as i16, i16::from(u.has_lunge()));
                }
            }
            for (c, a) in extra[48..51].iter_mut().zip(b.living_move_order()) {
                *c = a;
            }
            for (s, c) in obs[LEGEND_V3_OBS..].iter_mut().enumerate() {
                *c = i16::from(b.summon_spent(s));
            }
        }
    }

    /// Packed legal mask in the frozen tutor/archive byte order: action `a` is
    /// legal iff `out[a >> 3] & (1 << (7 - (a & 7)))`.
    ///
    /// This is `numpy.packbits(mask)` / `np.unpackbits(..., bitorder="big")`, the
    /// convention the archived shards and `python/export_tutor_onnx.py` use. The
    /// byte-per-action mask from [`LegendCampaign::write_obs_and_mask`] and the
    /// LSB-first packing used by the bulk training writer are *different*
    /// conventions and must not be mixed: see `docs/mod-tutor/SNAPSHOT.md`.
    ///
    /// `out` must hold at least `LEGEND_FULL_ACTIONS.div_ceil(8)` bytes; extra
    /// bytes are zeroed.
    pub fn write_packed_mask_msb(&self, out: &mut [u8]) {
        Self::pack_actions_msb(self.legal_actions(), out);
    }

    /// Pack an arbitrary action list in the same frozen MSB-first order as
    /// [`LegendCampaign::write_packed_mask_msb`].
    ///
    /// Exposed separately because the bit order is a wire contract that has to be
    /// verifiable against an *external* vector, not only against a live legal set:
    /// `tests/legend_mask_packing.rs` feeds Track B's ONNX-anchored action list
    /// through this function and compares against their published hex.
    ///
    /// Actions beyond `LEGEND_FULL_ACTIONS` are ignored rather than panicking, so
    /// a caller with a malformed list gets a mask, not a crash.
    pub fn pack_actions_msb(actions: impl IntoIterator<Item = u16>, out: &mut [u8]) {
        out.fill(0);
        for action in actions {
            let bit = usize::from(action);
            if let Some(byte) = out.get_mut(bit >> 3) {
                *byte |= 1 << (7 - (bit & 7));
            }
        }
    }

    pub fn legal_actions(&self) -> impl Iterator<Item = u16> + '_ {
        match self.phase {
            LegendPhase::Battle => {
                let (b, mut scroll_bits) = (self.battle(), 0u8);
                let basic = b.legal_actions();
                if let Some(party) = &self.party {
                    for (slot, sc) in party.scroll_ids().iter().copied().enumerate() {
                        if sc.is_some_and(|idx| b.can_cast_scroll_idx(idx)) {
                            scroll_bits |= 1 << slot;
                        }
                    }
                }
                let (summon_tiles, summon_active) = b.summon_action_masks(basic);
                LegendActionIter {
                    battle: basic.0,
                    camp: 0,
                    scroll_bits,
                    summon_tiles,
                    summon_active,
                }
            }
            LegendPhase::Camp => LegendActionIter::camp(self.party.as_ref().map_or(1, camp_mask)),
            LegendPhase::Draft => {
                let (draft, mut m) = (self.draft.expect("draft"), 0u128);
                if let Some(role) = draft.iter().position(Option::is_none) {
                    for (i, c) in legend_champions().iter().enumerate() {
                        if c.role == role {
                            m |= 1 << (LEGEND_PICK_CHAMPION + i as u16 - LEGEND_CONTINUE);
                        }
                    }
                } else {
                    m = 0b111 << (LEGEND_PICK_LEADER - LEGEND_CONTINUE);
                }
                LegendActionIter::camp(m)
            }
            LegendPhase::Victory | LegendPhase::Defeat => LegendActionIter::camp(0),
        }
    }

    /// Write the observation row and the legal-action mask together.
    ///
    /// This is the single definition of "what a slot observes", shared by the
    /// batch paths, the v8 FFI decoder and the snapshot parity suite.
    pub fn write_obs_and_mask(&self, obs: &mut [i16], mask: &mut [u8], obs_width: usize) {
        match obs_width {
            LEGEND_FULL_OBS => self.write_full_observation(obs.try_into().expect("full obs width")),
            LEGEND_V5_OBS => {
                let mut full = [0; LEGEND_FULL_OBS];
                self.write_full_observation(&mut full);
                obs.copy_from_slice(&full[..LEGEND_V5_OBS]);
            }
            LEGEND_V4_OBS => self.write_v4_observation(obs),
            LEGEND_V2_OBS | LEGEND_V3_OBS => {
                let mut full = [0; LEGEND_V4_OBS];
                self.write_v4_observation(&mut full);
                obs.copy_from_slice(&full[..obs_width]);
            }
            _ => self.write_observation(obs),
        }
        mask.fill(0);
        for a in self.legal_actions() {
            if let Some(bit) = mask.get_mut(usize::from(a)) {
                *bit = 1;
            }
        }
    }

    pub fn step(&mut self, action: u16) -> Result<(), StepError> {
        match self.phase {
            LegendPhase::Battle => {
                let b = self.battle.as_mut().expect("battle phase");
                if action >= LEGEND_CAST_SUMMON {
                    self.party
                        .as_mut()
                        .ok_or(StepError::IllegalAction(action))?
                        .cast_battle_summon(b, action)?;
                } else if let Some(slot) = action.checked_sub(LEGEND_CAST_SCROLL) {
                    let (slot, p) = (
                        usize::from(slot),
                        self.party
                            .as_mut()
                            .ok_or(StepError::IllegalAction(action))?,
                    );
                    let idx = p
                        .scroll_ids()
                        .get(slot)
                        .copied()
                        .flatten()
                        .ok_or(StepError::IllegalAction(action))?;
                    if !b.can_cast_scroll_idx(idx) {
                        return Err(StepError::IllegalAction(action));
                    }
                    p.cast_battle_scroll(b, slot);
                } else {
                    b.step(action)?;
                }
                self.drain_battle_upgrade_scrolls();
                self.settle_battle_outcome();
            }
            LegendPhase::Camp => self.step_camp(action)?,
            LegendPhase::Draft => self.step_draft(action)?,
            LegendPhase::Victory | LegendPhase::Defeat => return Err(StepError::EpisodeOver),
        }
        Ok(())
    }

    fn step_draft(&mut self, action: u16) -> Result<(), StepError> {
        if !self.legal_actions().any(|a| a == action) {
            return Err(StepError::IllegalAction(action));
        }
        let draft = self.draft.as_mut().expect("draft phase");
        if action < LEGEND_PICK_LEADER {
            let i = usize::from(action - LEGEND_PICK_CHAMPION);
            draft[legend_champions()[i].role] = Some(i);
        } else {
            let roster = draft.map(|i| legend_champions()[i.unwrap()].id.as_str());
            self.party = Some(
                LegendParty::new(
                    self.seed,
                    roster,
                    usize::from(action - LEGEND_PICK_LEADER),
                    true,
                )
                .expect("draft"),
            );
            self.draft = None;
            self.start_battle((Pcg32::new(self.seed), Pcg32::new(self.seed)));
        }
        Ok(())
    }

    #[inline]
    fn drain_battle_upgrade_scrolls(&mut self) {
        let Some(b) = self.battle.as_ref() else {
            return;
        };
        if b.scroll_cast_requests.is_empty()
            && b.upgrade_scroll_levels.is_empty()
            && b.upgrade_scrolls.is_empty()
        {
            return;
        }
        self.drain_battle_upgrade_scrolls_slow();
    }

    #[cold]
    fn drain_battle_upgrade_scrolls_slow(&mut self) {
        for _ in 0..8 {
            let Some(b) = self.battle.as_mut() else {
                return;
            };
            let (casts, reqs, queued) = (
                b.take_scroll_cast_requests(),
                b.take_random_scroll_requests(),
                b.take_upgrade_scrolls(),
            );
            if casts.is_empty() && reqs.is_empty() && queued.is_empty() {
                return;
            }
            let (mut gained, mut cast_gained) = (Vec::new(), Vec::new());
            if let Some(party) = &mut self.party {
                for slot in casts {
                    let Some(id) = party.take_scroll_slot(slot) else {
                        continue;
                    };
                    let lv = match super::camp::scroll_power_static(id).max(1) {
                        1 => 3,
                        3 => 5,
                        o => o,
                    };
                    b.cast_scroll(id);
                    if let Some(rep) = party.draw_scroll_for_upgrade(usize::from(lv))
                        && party.add_battle_scroll(rep)
                    {
                        cast_gained.push(rep);
                    }
                }
                for lv in reqs {
                    if !party.scrolls().contains(&None) {
                        break;
                    }
                    if let Some(id) = party.draw_scroll_for_upgrade(usize::from(lv))
                        && party.add_battle_scroll(id)
                    {
                        gained.push(id);
                    }
                }
                for id in queued {
                    if party.add_battle_scroll(id) {
                        gained.push(id);
                    }
                }
            }
            if gained.is_empty() && cast_gained.is_empty() {
                return;
            }
            for id in gained.into_iter().chain(cast_gained) {
                b.on_scroll_gained(id);
            }
            if let Some(party) = &self.party {
                b.sync_scroll_inventory(party);
            }
        }
    }

    fn step_camp(&mut self, action: u16) -> Result<(), StepError> {
        let illegal = StepError::IllegalAction(action);
        if let Some(p) = &mut self.party {
            match action {
                LEGEND_CONTINUE => p.leave(),
                LEGEND_OPEN_SCROLL => p.open_scrolls().map(|_| ()),
                LEGEND_OPEN_SUMMON => p.open_summons().map(|_| ()),
                LEGEND_OPEN_UPGRADE => p
                    .open_upgrades(self.battle.as_mut().expect("battle").global_rng_mut())
                    .map(|_| ()),
                LEGEND_SKIP_SCROLL => p.choose_scrolls(None, 0, 0),
                LEGEND_PICK_SUMMON..LEGEND_PICK_UPGRADE => {
                    p.choose_summon(usize::from(action - LEGEND_PICK_SUMMON))
                }
                LEGEND_PICK_UPGRADE..LEGEND_PICK_SCROLL => {
                    let Some(LegendReward::Upgrades(o)) = p.reward() else {
                        return Err(illegal);
                    };
                    let id = o
                        .get(usize::from(action - LEGEND_PICK_UPGRADE))
                        .ok_or(illegal)?
                        .id;
                    p.choose_upgrade(id)
                }
                LEGEND_PICK_SCROLL..LEGEND_CAST_SCROLL => {
                    let (s, r, d) = decode_scroll_action(action);
                    p.choose_scrolls(Some(s), r, d)
                }
                _ => return Err(illegal),
            }
            .map_err(|_| illegal)?;
        } else if action != LEGEND_CONTINUE {
            return Err(illegal);
        }
        if action == LEGEND_CONTINUE {
            let rng = self.battle().rng_states();
            self.encounter_index += 1;
            self.start_battle(rng);
        }
        Ok(())
    }

    fn start_battle(&mut self, (rng, global_rng): (Pcg32, Pcg32)) {
        let (r, e) = self.location();
        let setup = self.setup.encounter_inline(r, e).expect("Legend encounter");
        let battle = if let Some(party) = &mut self.party {
            LegendBattle::from_party_inline(setup, rng, global_rng, party)
        } else {
            LegendBattle::from_setup_inline(setup, rng, global_rng)
        };
        self.battle = Some(battle.expect("supported Legend encounter"));
        self.phase = LegendPhase::Battle;
        self.drain_battle_upgrade_scrolls();
        self.settle_battle_outcome();
    }

    fn settle_battle_outcome(&mut self) {
        match self.battle().outcome() {
            Outcome::Ongoing => {}
            Outcome::Defeat => self.phase = LegendPhase::Defeat,
            Outcome::Victory => {
                self.progress
                    .stage(self.battle().victory_xp().expect("xp"))
                    .expect("stage");
                self.progress.claim();
                if self.encounter_index + 1 == ENCOUNTER_COUNT {
                    self.phase = LegendPhase::Victory;
                } else {
                    if let Some(p) = &mut self.party {
                        p.enter_camp(self.progress.level() as u8, self.encounter_index % 3 == 2)
                            .expect("camp");
                    }
                    self.phase = LegendPhase::Camp;
                }
            }
        }
    }

    /// Compute 1-step deterministic public-information action previews for all legal
    /// battle actions into `out` (`[LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM]`).
    /// Never reads or mutates `self`'s real campaign/battle/party RNG states.
    pub fn write_battle_previews(&self, out: &mut [i16]) {
        debug_assert_eq!(out.len(), LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM);
        out.fill(0);
        if self.phase != LegendPhase::Battle {
            return;
        }
        let b = self.battle();
        let before_units = b.units();
        let before_len = before_units.len();
        let board = b.board();

        let mut before_hero_hp: i32 = 0;
        let mut before_hero_prot: i16 = 0;
        let mut unspent_heroes: i16 = 0;
        for u in &before_units[..3] {
            let hp = u.health();
            before_hero_hp += i32::from(hp);
            if hp != 0 {
                if u.has_protect() || u.has_rebirth() {
                    before_hero_prot += 1;
                }
                if !u.used() {
                    unspent_heroes += 1;
                }
            }
        }

        for action in self.legal_actions() {
            let row_off = usize::from(action) * LEGEND_PREVIEW_DIM;
            let dst = &mut out[row_off..row_off + LEGEND_PREVIEW_DIM];
            if action == 0 {
                dst[9] = unspent_heroes;
                continue;
            }

            let mut sim_b = b.clone();
            sim_b.resample_tactical_rng(PREVIEW_RNG_SEED);
            let mut sim_p: Option<LegendParty> = None;

            let (actor, resource_cost_x2): (Option<usize>, i16) = if action >= LEGEND_CAST_SUMMON {
                let Some(party) = &self.party else { continue };
                let mut p = party.clone();
                p.resample_rng(PREVIEW_RNG_SEED ^ 0x9e37_79b9_7f4a_7c15);
                if p.cast_battle_summon(&mut sim_b, action).is_err() {
                    continue;
                }
                sim_p = Some(p);
                let off = usize::from(action - LEGEND_CAST_SUMMON);
                (Some(off / (SUMMON_SLOTS_PER_CHAMPION * TILE_COUNT)), 1)
            } else if let Some(slot) = action.checked_sub(LEGEND_CAST_SCROLL) {
                let Some(party) = &self.party else { continue };
                let mut p = party.clone();
                p.resample_rng(PREVIEW_RNG_SEED ^ 0x9e37_79b9_7f4a_7c15);
                let slot = usize::from(slot);
                if !p
                    .scroll_ids()
                    .get(slot)
                    .copied()
                    .flatten()
                    .is_some_and(|idx| sim_b.can_cast_scroll_idx(idx))
                {
                    continue;
                }
                p.cast_battle_scroll(&mut sim_b, slot);
                sim_p = Some(p);
                (None, 2)
            } else {
                if sim_b.step(action).is_err() {
                    continue;
                }
                let a = usize::from(action - 1) / TILE_COUNT;
                (Some(a), 0)
            };

            if !sim_b.scroll_cast_requests.is_empty()
                || !sim_b.upgrade_scroll_levels.is_empty()
                || !sim_b.upgrade_scrolls.is_empty()
            {
                if sim_p.is_none()
                    && let Some(party) = &self.party
                {
                    let mut p = party.clone();
                    p.resample_rng(PREVIEW_RNG_SEED ^ 0x9e37_79b9_7f4a_7c15);
                    sim_p = Some(p);
                }
                drain_preview_upgrade_scrolls(&mut sim_b, sim_p.as_mut());
            }

            let after_units = sim_b.units();
            let mut astral_damage: i32 = 0;
            let mut astral_kills: i16 = 0;
            let mut minion_damage: i32 = 0;
            let mut minion_kills: i16 = 0;
            for (before_u, after_u) in before_units[3..before_len]
                .iter()
                .zip(&after_units[3..before_len])
            {
                let bhp = before_u.health();
                if bhp == 0 {
                    continue;
                }
                let ahp = after_u.health();
                let lost = i32::from(bhp.saturating_sub(ahp));
                let killed = i16::from(ahp == 0);
                if before_u.job.is_astral() {
                    astral_damage += lost;
                    astral_kills += killed;
                } else if before_u.job.is_minion() {
                    minion_damage += lost;
                    minion_kills += killed;
                }
            }

            let mut after_hero_hp: i32 = 0;
            let mut after_hero_prot: i16 = 0;
            for u in &after_units[..3] {
                let hp = u.health();
                after_hero_hp += i32::from(hp);
                if hp != 0 && (u.has_protect() || u.has_rebirth()) {
                    after_hero_prot += 1;
                }
            }

            let dist_to_astral: i16 = if let Some(a) = actor
                && after_units[a].health() != 0
            {
                let hero_tile = usize::from(after_units[a].tile());
                let mut min_d = u8::MAX;
                for u in &after_units[3..] {
                    if u.health() != 0 && u.job.is_astral() {
                        let d = board.distance[hero_tile][usize::from(u.tile())];
                        if d < min_d {
                            min_d = d;
                        }
                    }
                }
                if min_d == u8::MAX { 0 } else { i16::from(min_d) }
            } else {
                0
            };

            dst[0] = astral_damage.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            dst[1] = astral_kills;
            dst[2] = minion_damage.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            dst[3] = minion_kills;
            dst[4] = (after_hero_hp - before_hero_hp).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            dst[5] = after_hero_prot - before_hero_prot;
            dst[6] = dist_to_astral;
            dst[7] = i16::from(sim_b.outcome() == Outcome::Victory);
            dst[8] = resource_cost_x2;
            dst[9] = 0;
        }
    }
}

#[cold]
fn drain_preview_upgrade_scrolls(b: &mut LegendBattle, mut party: Option<&mut LegendParty>) {
    for _ in 0..8 {
        let (casts, reqs, queued) = (
            b.take_scroll_cast_requests(),
            b.take_random_scroll_requests(),
            b.take_upgrade_scrolls(),
        );
        if casts.is_empty() && reqs.is_empty() && queued.is_empty() {
            return;
        }
        let (mut gained, mut cast_gained) = (Vec::new(), Vec::new());
        if let Some(p) = party.as_deref_mut() {
            for slot in casts {
                let Some(id) = p.take_scroll_slot(slot) else {
                    continue;
                };
                let lv = match super::camp::scroll_power_static(id).max(1) {
                    1 => 3,
                    3 => 5,
                    o => o,
                };
                b.cast_scroll(id);
                if let Some(rep) = p.draw_scroll_for_upgrade(usize::from(lv))
                    && p.add_battle_scroll(rep)
                {
                    cast_gained.push(rep);
                }
            }
            for lv in reqs {
                if !p.scrolls().contains(&None) {
                    break;
                }
                if let Some(id) = p.draw_scroll_for_upgrade(usize::from(lv))
                    && p.add_battle_scroll(id)
                {
                    gained.push(id);
                }
            }
            for id in queued {
                if p.add_battle_scroll(id) {
                    gained.push(id);
                }
            }
        }
        if gained.is_empty() && cast_gained.is_empty() {
            return;
        }
        for id in gained.into_iter().chain(cast_gained) {
            b.on_scroll_gained(id);
        }
        if let Some(p) = party.as_deref() {
            b.sync_scroll_inventory(p);
        }
    }
}

struct LegendActionIter {
    battle: u128,
    camp: u128,
    scroll_bits: u8,
    summon_tiles: [u32; SUMMON_SLOTS],
    summon_active: u16,
}

impl LegendActionIter {
    #[inline]
    fn camp(camp: u128) -> Self {
        Self {
            battle: 0,
            camp,
            scroll_bits: 0,
            summon_tiles: [0; SUMMON_SLOTS],
            summon_active: 0,
        }
    }
}

impl Iterator for LegendActionIter {
    type Item = u16;
    #[inline(always)]
    fn next(&mut self) -> Option<u16> {
        if self.battle != 0 {
            let b = self.battle.trailing_zeros() as u16;
            self.battle &= self.battle - 1;
            return Some(b);
        }
        if self.camp != 0 {
            let b = self.camp.trailing_zeros() as u16;
            self.camp &= self.camp - 1;
            return Some(LEGEND_CONTINUE + b);
        }
        if self.scroll_bits != 0 {
            let s = self.scroll_bits.trailing_zeros() as u16;
            self.scroll_bits &= self.scroll_bits - 1;
            return Some(LEGEND_CAST_SCROLL + s);
        }
        while self.summon_active != 0 {
            let slot = self.summon_active.trailing_zeros() as usize;
            let mask = self.summon_tiles[slot];
            if mask != 0 {
                let tile = mask.trailing_zeros() as usize;
                self.summon_tiles[slot] = mask & (mask - 1);
                if self.summon_tiles[slot] == 0 {
                    self.summon_active &= self.summon_active - 1;
                }
                return Some(LEGEND_CAST_SUMMON + (slot * TILE_COUNT + tile) as u16);
            }
            self.summon_active &= self.summon_active - 1;
        }
        None
    }
}

fn camp_mask(party: &LegendParty) -> u128 {
    let mut m = 0u128;
    let mut add = |a: u16| m |= 1 << (a - LEGEND_CONTINUE);
    match party.reward() {
        None => {
            for (ok, a) in party.available_rewards().into_iter().zip([
                LEGEND_OPEN_SCROLL,
                LEGEND_OPEN_SUMMON,
                LEGEND_OPEN_UPGRADE,
            ]) {
                if ok {
                    add(a);
                }
            }
            if party.can_leave() {
                add(LEGEND_CONTINUE);
            }
        }
        Some(LegendReward::Scrolls(_)) => {
            add(LEGEND_SKIP_SCROLL);
            for a in LEGEND_PICK_SCROLL..LEGEND_CAST_SCROLL {
                let (s, r, d) = decode_scroll_action(a);
                if party.scroll_choice_valid(s, r, d) {
                    add(a);
                }
            }
        }
        Some(LegendReward::Summons { offers, .. }) => {
            (0..offers.len()).for_each(|i| add(LEGEND_PICK_SUMMON + i as u16))
        }
        Some(LegendReward::Upgrades(offers)) => {
            (0..offers.len()).for_each(|i| add(LEGEND_PICK_UPGRADE + i as u16))
        }
    }
    m
}

pub struct LegendBatch {
    envs: Vec<LegendCampaign>,
    pool: Option<rayon::ThreadPool>,
    search_expansions: std::sync::atomic::AtomicU64,
}

impl LegendBatch {
    pub fn new(seeds: &[u64], workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::with_campaign(seeds, workers, LegendCampaign::new)
    }
    pub fn full_unlock(seeds: &[u64], workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::with_campaign(seeds, workers, LegendCampaign::full_unlock)
    }

    /// All-unlocked Legend 12 with the environment drawing the random roster.
    /// The first exposed decision is the captain draft, matching the offline
    /// training protocol.
    pub fn full_unlock_random(
        seeds: &[u64],
        workers: usize,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        let pool = (workers > 1)
            .then(|| rayon::ThreadPoolBuilder::new().num_threads(workers).build())
            .transpose()?;
        Ok(Self {
            search_expansions: std::sync::atomic::AtomicU64::new(0),
            envs: seeds
                .iter()
                .map(|&seed| {
                    LegendCampaign::full_unlock_random_roster(
                        seed,
                        super::teacher::mix_seed(seed, super::teacher::TEAM_SEED_SALT),
                    )
                })
                .collect(),
            pool,
        })
    }
    fn with_campaign(
        seeds: &[u64],
        workers: usize,
        create: fn(u64) -> LegendCampaign,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        let pool = (workers > 1)
            .then(|| rayon::ThreadPoolBuilder::new().num_threads(workers).build())
            .transpose()?;
        Ok(Self {
            search_expansions: std::sync::atomic::AtomicU64::new(0),
            envs: seeds.iter().copied().map(create).collect(),
            pool,
        })
    }
    pub fn environments(&self) -> &[LegendCampaign] {
        &self.envs
    }

    /// Build a batch around campaigns that already exist, for example when they
    /// were decoded from snapshots. `workers` only sizes the Rayon pool.
    pub fn from_campaigns(
        envs: Vec<LegendCampaign>,
        workers: usize,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        let pool = (workers > 1)
            .then(|| rayon::ThreadPoolBuilder::new().num_threads(workers).build())
            .transpose()?;
        Ok(Self {
            search_expansions: std::sync::atomic::AtomicU64::new(0),
            envs,
            pool,
        })
    }

    /// Rebuild every slot as an independent fork of one source row.
    ///
    /// Slot `i` becomes a clone of `envs[indices[i]]` with its *future* RNG
    /// reseeded from `seeds[i]`; the realized position (board, units, inventory,
    /// progress) is byte-identical to the source row, exactly as
    /// [`LegendCampaign::resample_future_rng`] documents. This is the operation a
    /// search needs: many futures of one real position.
    ///
    /// Returns `false` for a length mismatch or an out-of-range index; the batch
    /// is unchanged then.
    pub fn fork_rows(&mut self, source: &[LegendCampaign], indices: &[u32], seeds: &[u64]) -> bool {
        if indices.len() != self.envs.len() || seeds.len() != self.envs.len() {
            return false;
        }
        // Validate every index before touching any slot, so a bad argument cannot
        // leave the batch half-forked.
        if indices
            .iter()
            .any(|&index| source.get(index as usize).is_none())
        {
            return false;
        }
        for ((slot, &index), &seed) in self.envs.iter_mut().zip(indices).zip(seeds) {
            let mut campaign = source[index as usize].clone();
            campaign.resample_future_rng(seed);
            *slot = campaign;
        }
        true
    }

    /// Copy live battle roots into the first destination slots and replace all
    /// future battle and party random streams before the copies can be stepped.
    /// Source indices may repeat to create independent worlds (or CRN pairs).
    ///
    /// Unlike [`Self::fork_rows`], which forks the whole batch row-for-row, this
    /// fills only the first `indices.len()` slots, which is what a search needs:
    /// many lanes cloned from a handful of live positions.
    ///
    /// Returns `false` for a length mismatch, an out-of-range index, or a source
    /// slot that is not mid-battle; the batch is unchanged then.
    pub(crate) fn fork_battles_from(
        &mut self,
        source: &Self,
        indices: &[usize],
        world_seeds: &[u64],
    ) -> bool {
        if indices.len() != world_seeds.len()
            || indices.len() > self.envs.len()
            || indices.iter().any(|&i| {
                source
                    .envs
                    .get(i)
                    .is_none_or(|env| env.phase() != LegendPhase::Battle)
            })
        {
            return false;
        }
        for ((dest, &index), &seed) in self.envs.iter_mut().zip(indices).zip(world_seeds) {
            dest.clone_from(&source.envs[index]);
            dest.resample_future_rng(seed);
        }
        true
    }

    /// Chosen deep-search action per slot with a fixed seed; `-1` when the slot
    /// is not mid-battle. Used by the v8 FFI search entry point and by the
    /// snapshot parity suite, which needs one deterministic post-restore answer.
    pub fn search_actions(&self, search_seed: u64, out: &mut [i32]) {
        use super::teacher::{BattleTeacher, legend_teacher_decision};
        let run = |(slot, action): (usize, &mut i32)| {
            *action = legend_teacher_decision(
                &self.envs[slot],
                BattleTeacher::Deep(super::deep_search::SearchConfig::LIGHT),
                search_seed,
                0,
            )
            .map_or(-1, |decision| i32::from(decision.action));
        };
        if let Some(pool) = &self.pool {
            pool.install(|| out.par_iter_mut().enumerate().for_each(run));
        } else {
            out.iter_mut().enumerate().for_each(run);
        }
    }

    /// Install `campaign` in `slot` without touching the other slots.
    ///
    /// Returns `false` for an out-of-range slot; the batch is unchanged then.
    pub fn replace(&mut self, slot: usize, campaign: LegendCampaign) -> bool {
        match self.envs.get_mut(slot) {
            Some(env) => {
                *env = campaign;
                true
            }
            None => false,
        }
    }
    /// Total search expansions accumulated by teacher decisions on this batch.
    pub fn search_expansions(&self) -> u64 {
        self.search_expansions
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    pub(crate) fn teacher_actions(
        &self,
        selected: &[u8],
        decisions: &[u32],
        battle_actions: &[u32],
        out: &mut [i32],
    ) {
        use super::teacher::{self, BattleTeacher};
        let run = |(slot, action): (usize, &mut i32)| {
            *action = -1;
            if selected[slot] == 0 {
                return;
            }
            let campaign = &self.envs[slot];
            let (deep, fallback, one_step) = teacher_plan();
            let teacher = if battle_actions[slot] as usize >= fallback {
                if one_step {
                    BattleTeacher::OneStep
                } else {
                    BattleTeacher::Tactical
                }
            } else {
                BattleTeacher::Deep(deep)
            };
            if let Some(decision) = teacher::legend_teacher_decision(
                campaign,
                teacher,
                teacher::mix_seed(campaign.seed, teacher::SEARCH_SEED_SALT),
                decisions[slot] as usize,
            ) {
                *action = i32::from(decision.action);
                if let Some(search) = &decision.search {
                    self.search_expansions.fetch_add(
                        search.expansions as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
            }
        };
        if let Some(pool) = &self.pool {
            pool.install(|| out.par_iter_mut().enumerate().for_each(run));
        } else {
            out.iter_mut().enumerate().for_each(run);
        }
    }

    pub(crate) fn paired_battle_rollouts(
        &self,
        slot: usize,
        actions: [u16; 2],
        sample_seed: u64,
        max_steps: u32,
    ) -> Option<[(i8, u32); 2]> {
        let root = self.envs.get(slot)?;
        if root.phase() != LegendPhase::Battle
            || !(1..=128).contains(&max_steps)
            || !actions
                .iter()
                .all(|a| root.legal_actions().any(|legal| legal == *a))
        {
            return None;
        }
        let rollout = |action| {
            let mut branch = root.clone();
            branch.resample_future_rng(sample_seed);
            branch.step(action).ok()?;
            let mut steps = 1;
            while branch.phase() == LegendPhase::Battle && steps < max_steps {
                let planner_seed = super::seed::mix_seed(sample_seed, u64::from(steps));
                branch
                    .step(super::legend_tactical_action(&branch, planner_seed)?)
                    .ok()?;
                steps += 1;
            }
            let outcome = match branch.phase() {
                LegendPhase::Camp | LegendPhase::Victory => 1,
                LegendPhase::Defeat => -1,
                _ => 0,
            };
            Some((outcome, steps))
        };
        Some([rollout(actions[0])?, rollout(actions[1])?])
    }

    /// Run many paired battle rollouts in parallel across Rayon workers.
    pub(crate) fn paired_battle_rollouts_batch(
        &self,
        slots: &[u32],
        first: &[u16],
        second: &[u16],
        sample_seeds: &[u64],
        max_steps: &[u32],
        out: &mut [i32],
    ) -> bool {
        let n = slots.len();
        if first.len() != n
            || second.len() != n
            || sample_seeds.len() != n
            || max_steps.len() != n
            || out.len() != n * 4
        {
            return false;
        }
        let ok = std::sync::atomic::AtomicBool::new(true);
        let run = |(i, dst): (usize, &mut [i32])| {
            let Some([(r0, s0), (r1, s1)]) = self.paired_battle_rollouts(
                slots[i] as usize,
                [first[i], second[i]],
                sample_seeds[i],
                max_steps[i],
            ) else {
                ok.store(false, std::sync::atomic::Ordering::Relaxed);
                return;
            };
            dst.copy_from_slice(&[i32::from(r0), s0 as i32, i32::from(r1), s1 as i32]);
        };
        if let Some(pool) = &self.pool {
            pool.install(|| out.par_chunks_exact_mut(4).enumerate().for_each(run));
        } else {
            out.chunks_exact_mut(4).enumerate().for_each(run);
        }
        ok.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Advance every selected in-battle slot through its entire current battle using the
    /// frozen battle teacher, recording per-step obs, bit-packed legal masks, and actions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_teacher_battles(
        &mut self,
        selected: &[u8],
        decisions: &mut [u32],
        battle_actions: &mut [u32],
        max_decisions: u32,
        max_battle_actions: u32,
        obs_out: &mut [i16],
        legal_packed_out: &mut [u8],
        actions_out: &mut [i16],
        steps_out: &mut [u32],
        results_out: &mut [i8],
    ) -> bool {
        use super::teacher::{self, BattleTeacher};
        let n = self.envs.len();
        let cap = max_battle_actions as usize;
        let packed_w = LEGEND_FULL_ACTIONS.div_ceil(8);
        if selected.len() != n
            || decisions.len() != n
            || battle_actions.len() != n
            || cap == 0
            || obs_out.len() != n * cap * LEGEND_FULL_OBS
            || legal_packed_out.len() != n * cap * packed_w
            || actions_out.len() != n * cap
            || steps_out.len() != n
            || results_out.len() != n * 4
        {
            return false;
        }
        let (deep, fallback, one_step) = teacher_plan();
        let expansions_acc = &self.search_expansions;
        let ok = std::sync::atomic::AtomicBool::new(true);

        let run = |((((env, &sel), dec), ba), (((obs_slot, leg_slot), act_slot), (steps_slot, res_slot))): (
            (((&mut LegendCampaign, &u8), &mut u32), &mut u32),
            (((&mut [i16], &mut [u8]), &mut [i16]), (&mut u32, &mut [i8])),
        )| {
            *steps_slot = 0;
            res_slot.copy_from_slice(&[0, 0, 0, 1]); // SKIPPED
            if sel == 0 || env.phase() != LegendPhase::Battle {
                return;
            }
            let search_seed = teacher::mix_seed(env.seed, teacher::SEARCH_SEED_SALT);
            let mut mask_tmp = [0u8; LEGEND_FULL_ACTIONS];
            let mut local_exp: u64 = 0;
            let mut k = 0usize;
            while env.phase() == LegendPhase::Battle
                && *dec < max_decisions
                && *ba < max_battle_actions
                && k < cap
                && (k == 0 || local_exp < 256_000)
            {
                let obs_row = &mut obs_slot[k * LEGEND_FULL_OBS..(k + 1) * LEGEND_FULL_OBS];
                env.write_obs_and_mask(obs_row, &mut mask_tmp, LEGEND_FULL_OBS);
                let pack_row = &mut leg_slot[k * packed_w..(k + 1) * packed_w];
                pack_row.fill(0);
                for (bit, &flag) in mask_tmp.iter().enumerate() {
                    if flag != 0 {
                        pack_row[bit >> 3] |= 1u8 << (bit & 7);
                    }
                }
                let teacher = if (*ba as usize) >= fallback {
                    if one_step {
                        BattleTeacher::OneStep
                    } else {
                        BattleTeacher::Tactical
                    }
                } else {
                    BattleTeacher::Deep(deep)
                };
                let Some(decision) =
                    teacher::legend_teacher_decision(env, teacher, search_seed, *dec as usize)
                else {
                    ok.store(false, std::sync::atomic::Ordering::Relaxed);
                    return;
                };
                if let Some(search) = &decision.search {
                    local_exp += search.expansions as u64;
                }
                let action = decision.action;
                if usize::from(action) >= LEGEND_FULL_ACTIONS || mask_tmp[usize::from(action)] == 0 {
                    ok.store(false, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                act_slot[k] = action as i16;
                if env.step(action).is_err() {
                    ok.store(false, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                *dec += 1;
                *ba += 1;
                k += 1;
                let reward = match env.phase() {
                    LegendPhase::Victory => 1i8,
                    LegendPhase::Defeat => -1i8,
                    _ => 0i8,
                };
                let terminated = i8::from(reward != 0);
                res_slot.copy_from_slice(&[reward, terminated, 0, 0]); // OK
                if terminated != 0 {
                    break;
                }
            }
            *steps_slot = k as u32;
            if local_exp != 0 {
                expansions_acc.fetch_add(local_exp, std::sync::atomic::Ordering::Relaxed);
            }
        };

        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .zip(selected.par_iter())
                    .zip(decisions.par_iter_mut())
                    .zip(battle_actions.par_iter_mut())
                    .zip(
                        obs_out
                            .par_chunks_exact_mut(cap * LEGEND_FULL_OBS)
                            .zip(legal_packed_out.par_chunks_exact_mut(cap * packed_w))
                            .zip(actions_out.par_chunks_exact_mut(cap))
                            .zip(steps_out.par_iter_mut().zip(results_out.par_chunks_exact_mut(4))),
                    )
                    .for_each(run);
            });
        } else {
            self.envs
                .iter_mut()
                .zip(selected.iter())
                .zip(decisions.iter_mut())
                .zip(battle_actions.iter_mut())
                .zip(
                    obs_out
                        .chunks_exact_mut(cap * LEGEND_FULL_OBS)
                        .zip(legal_packed_out.chunks_exact_mut(cap * packed_w))
                        .zip(actions_out.chunks_exact_mut(cap))
                        .zip(steps_out.iter_mut().zip(results_out.chunks_exact_mut(4))),
                )
                .for_each(run);
        }
        ok.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn reset_selected(&mut self, seeds: &[Option<u64>]) -> Result<(), LengthError> {
        self.check_len(seeds.len())?;
        let run = |(e, s): (&mut LegendCampaign, &Option<u64>)| {
            if let Some(s) = s {
                e.reset(*s);
            }
        };
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .zip(seeds)
                    .with_min_len(8)
                    .for_each(run)
            });
        } else {
            self.envs.iter_mut().zip(seeds).for_each(run);
        }
        Ok(())
    }
    pub(crate) fn battle_previews_into(&self, active: Option<&[u8]>, out: &mut [i16]) -> bool {
        let row_len = LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM;
        if out.len() != self.envs.len() * row_len {
            return false;
        }
        if let Some(mask) = active
            && mask.len() != self.envs.len()
        {
            return false;
        }
        let run = |(idx, (e, row)): (usize, (&LegendCampaign, &mut [i16]))| {
            if active.is_some_and(|m| m[idx] == 0) {
                row.fill(0);
            } else {
                e.write_battle_previews(row);
            }
        };
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.envs
                    .par_iter()
                    .zip(out.par_chunks_exact_mut(row_len))
                    .enumerate()
                    .with_min_len(1)
                    .for_each(run);
            });
        } else {
            self.envs
                .iter()
                .zip(out.chunks_exact_mut(row_len))
                .enumerate()
                .for_each(run);
        }
        true
    }

    /// Write only the requested rows, in caller order (including duplicates).
    pub(crate) fn battle_previews_slots(&self, slots: &[u32], out: &mut [i16]) -> bool {
        let width = LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM;
        if slots.len().checked_mul(width) != Some(out.len())
            || slots.iter().any(|&slot| slot as usize >= self.envs.len())
        {
            return false;
        }
        let write = |(&slot, row): (&u32, &mut [i16])| {
            self.envs[slot as usize].write_battle_previews(row);
        };
        if let Some(pool) = self.pool.as_ref().filter(|_| slots.len() >= 8) {
            pool.install(|| {
                slots
                    .par_iter()
                    .zip(out.par_chunks_exact_mut(width))
                    .for_each(write)
            });
        } else {
            slots
                .iter()
                .zip(out.chunks_exact_mut(width))
                .for_each(write);
        }
        true
    }

    pub(crate) fn observe_into(&self, obs: &mut [i16], mask: &mut [u8], ow: usize, ac: usize) {
        let run = |((e, r), l): ((&LegendCampaign, &mut [i16]), &mut [u8])| {
            e.write_obs_and_mask(r, l, ow)
        };
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.envs
                    .par_iter()
                    .zip(obs.par_chunks_exact_mut(ow))
                    .zip(mask.par_chunks_exact_mut(ac))
                    .with_min_len(8)
                    .for_each(run)
            });
        } else {
            self.envs
                .iter()
                .zip(obs.chunks_exact_mut(ow))
                .zip(mask.chunks_exact_mut(ac))
                .for_each(run);
        }
    }
    pub(crate) fn step_and_observe(
        &mut self,
        actions: &[Option<u16>],
        out: &mut [Option<Result<(), StepError>>],
        obs: &mut [i16],
        mask: &mut [u8],
        ow: usize,
        ac: usize,
    ) -> Result<(), LengthError> {
        self.check_len(actions.len())?;
        self.check_len(out.len())?;
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .zip(actions)
                    .zip(out)
                    .zip(obs.par_chunks_exact_mut(ow))
                    .zip(mask.par_chunks_exact_mut(ac))
                    .with_min_len(8)
                    .for_each(|((((e, a), r), row), l)| {
                        *r = a.map(|a| e.step(a));
                        e.write_obs_and_mask(row, l, ow);
                    });
            });
        } else {
            for ((((e, a), r), row), l) in self
                .envs
                .iter_mut()
                .zip(actions)
                .zip(out)
                .zip(obs.chunks_exact_mut(ow))
                .zip(mask.chunks_exact_mut(ac))
            {
                *r = a.map(|a| e.step(a));
                e.write_obs_and_mask(row, l, ow);
            }
        }
        Ok(())
    }
    /// Search-specific step: skipped slots retain their previous observation and mask.
    pub(crate) fn step_and_observe_active(
        &mut self,
        actions: &[Option<u16>],
        out: &mut [Option<Result<(), StepError>>],
        obs: &mut [i16],
        mask: &mut [u8],
        ow: usize,
        ac: usize,
    ) -> Result<(), LengthError> {
        self.check_len(actions.len())?;
        self.check_len(out.len())?;
        assert_eq!(obs.len(), actions.len() * ow);
        assert_eq!(mask.len(), actions.len() * ac);
        let run = |((((env, &action), result), row), legal): (
            (
                (
                    (&mut LegendCampaign, &Option<u16>),
                    &mut Option<Result<(), StepError>>,
                ),
                &mut [i16],
            ),
            &mut [u8],
        )| {
            *result = action.map(|action| {
                let result = env.step(action);
                env.write_obs_and_mask(row, legal, ow);
                result
            });
        };
        if let Some(pool) = self
            .pool
            .as_ref()
            .filter(|_| actions.iter().filter(|a| a.is_some()).take(16).count() == 16)
        {
            pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .zip(actions)
                    .zip(out)
                    .zip(obs.par_chunks_exact_mut(ow))
                    .zip(mask.par_chunks_exact_mut(ac))
                    .with_min_len(8)
                    .for_each(run)
            });
        } else {
            self.envs
                .iter_mut()
                .zip(actions)
                .zip(out)
                .zip(obs.chunks_exact_mut(ow))
                .zip(mask.chunks_exact_mut(ac))
                .for_each(run);
        }
        Ok(())
    }

    pub fn step(
        &mut self,
        actions: &[Option<u16>],
        out: &mut [Option<Result<(), StepError>>],
    ) -> Result<(), LengthError> {
        self.check_len(actions.len())?;
        self.check_len(out.len())?;
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .zip(actions)
                    .zip(out)
                    .with_min_len(8)
                    .for_each(|((e, a), r)| *r = a.map(|a| e.step(a)))
            });
        } else {
            for ((e, a), r) in self.envs.iter_mut().zip(actions).zip(out) {
                *r = a.map(|a| e.step(a));
            }
        }
        Ok(())
    }
    fn check_len(&self, actual: usize) -> Result<(), LengthError> {
        let expected = self.envs.len();
        if actual == expected {
            Ok(())
        } else {
            Err(LengthError {
                expected,
                received: actual,
            })
        }
    }
}

#[cfg(test)]
mod offline_batch_tests {
    use super::*;

    fn direct(seed: u64) -> LegendCampaign {
        LegendCampaign::full_unlock_random_roster(
            seed,
            super::super::seed::mix_seed(seed, super::super::seed::TEAM_SEED_SALT),
        )
    }

    #[test]
    fn random_roster_batch_matches_direct_campaign() {
        let seed = 12_345;
        let batch = LegendBatch::full_unlock_random(&[seed], 1).unwrap();
        let mut obs = [0i16; LEGEND_FULL_OBS];
        let mut mask = vec![0u8; LEGEND_FULL_ACTIONS];
        batch.observe_into(&mut obs, &mut mask, LEGEND_FULL_OBS, LEGEND_FULL_ACTIONS);
        let campaign = direct(seed);
        let mut expected_obs = [0i16; LEGEND_FULL_OBS];
        campaign.write_full_observation(&mut expected_obs);
        assert_eq!(obs, expected_obs);
        let mut expected_mask = vec![0u8; LEGEND_FULL_ACTIONS];
        for action in campaign.legal_actions() {
            expected_mask[usize::from(action)] = 1;
        }
        assert_eq!(mask, expected_mask);
    }

    #[test]
    fn reset_keeps_environment_drawn_roster_protocol() {
        let mut batch = LegendBatch::full_unlock_random(&[1], 1).unwrap();
        let seed = 77_777;
        batch.reset_selected(&[Some(seed)]).expect("selected reset");
        let mut obs = [0i16; LEGEND_FULL_OBS];
        let mask = vec![0u8; LEGEND_FULL_ACTIONS];
        let mut observed_mask = mask.clone();
        batch.observe_into(
            &mut obs,
            &mut observed_mask,
            LEGEND_FULL_OBS,
            LEGEND_FULL_ACTIONS,
        );
        let campaign = direct(seed);
        let mut expected_obs = [0i16; LEGEND_FULL_OBS];
        campaign.write_full_observation(&mut expected_obs);
        assert_eq!(obs, expected_obs);
        assert_eq!(obs[0], i16::from(LegendPhase::Draft as u8));
    }

    #[test]
    fn battle_previews_never_mutate_state_or_rng() {
        let seed = 4242;
        let mut c_plain = direct(seed);
        let mut c_preview = direct(seed);
        let mut buf = vec![0i16; LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM];

        // Draft phase: previews are all zeros and do not alter state.
        c_preview.write_battle_previews(&mut buf);
        assert!(buf.iter().all(|&v| v == 0));

        // Pick leader -> enter battle.
        let leader_action = c_plain.legal_actions().next().unwrap();
        c_plain.step(leader_action).unwrap();
        c_preview.step(leader_action).unwrap();
        assert_eq!(c_plain.phase(), LegendPhase::Battle);

        // Step 20 actions, calling battle_previews repeatedly on c_preview before each step.
        for step in 0..20 {
            if c_plain.phase() != LegendPhase::Battle {
                break;
            }
            c_preview.write_battle_previews(&mut buf);
            let mut buf2 = vec![0i16; LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM];
            c_preview.write_battle_previews(&mut buf2);
            assert_eq!(buf, buf2, "previews must be deterministic across repeated calls");

            let legal: Vec<u16> = c_plain.legal_actions().collect();
            let action = legal[step % legal.len()];
            c_plain.step(action).unwrap();
            c_preview.step(action).unwrap();

            let mut obs_plain = [0i16; LEGEND_FULL_OBS];
            let mut obs_preview = [0i16; LEGEND_FULL_OBS];
            c_plain.write_full_observation(&mut obs_plain);
            c_preview.write_full_observation(&mut obs_preview);
            assert_eq!(obs_plain, obs_preview, "trajectory diverged at step {step}");
            assert_eq!(c_plain.phase(), c_preview.phase());
        }
    }

    #[test]
    fn battle_previews_exact_unspent_lethal_and_costs() {
        // Test unspent_heroes, resource_cost_x2 (scroll=2, summon=1, basic=0), and lethal battle_won.
        let mut found_scroll = false;
        let mut found_summon = false;
        let mut found_lethal = false;
        let mut buf = vec![0i16; LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM];

        for seed in 100u64..140u64 {
            let mut c = direct(seed);
            let leader = c.legal_actions().next().unwrap();
            c.step(leader).unwrap();
            assert_eq!(c.phase(), LegendPhase::Battle);

            c.write_battle_previews(&mut buf);
            // At start of turn 1, all 3 heroes are alive and unused.
            assert_eq!(buf[9], 3, "action 0 unspent_heroes must be 3 at battle start");

            for a in c.legal_actions() {
                let row = &buf[usize::from(a) * LEGEND_PREVIEW_DIM
                    ..(usize::from(a) + 1) * LEGEND_PREVIEW_DIM];
                if a == 0 {
                    assert_eq!(row[8], 0);
                    assert_eq!(row[9], 3);
                } else if a < ACTION_COUNT as u16 {
                    assert_eq!(row[8], 0);
                    assert_eq!(row[9], 0);
                } else if (LEGEND_CAST_SCROLL..LEGEND_CAST_SUMMON).contains(&a) {
                    assert_eq!(row[8], 2);
                    assert_eq!(row[9], 0);
                    found_scroll = true;
                } else if a >= LEGEND_CAST_SUMMON {
                    assert_eq!(row[8], 1);
                    assert_eq!(row[9], 0);
                    found_summon = true;
                }
            }

            // Force a 1-HP single surviving Astral to verify lethal preview (battle_won == 1, astral_kills >= 1).
            if !found_lethal {
                let mut c_lethal = c.clone();
                {
                    let (_, b) = c_lethal.opening_fixture_parts();
                    let mut kept_one = false;
                    for u in b.units_mut().iter_mut().skip(3) {
                        if u.health() != 0 && u.job.is_astral() {
                            if !kept_one {
                                u.health = 1;
                                u.protect = false;
                                u.rebirth = false;
                                kept_one = true;
                            } else {
                                u.health = 0;
                            }
                        }
                    }
                }
                c_lethal.write_battle_previews(&mut buf);
                for a in c_lethal.legal_actions() {
                    if a == 0 {
                        continue;
                    }
                    let row = &buf[usize::from(a) * LEGEND_PREVIEW_DIM
                        ..(usize::from(a) + 1) * LEGEND_PREVIEW_DIM];
                    if row[7] == 1 {
                        assert!(row[1] >= 1, "battle_won action must record astral_kills >= 1");
                        assert!(row[0] >= 1, "battle_won action must record astral_damage >= 1");
                        assert_eq!(row[6], 0, "dist_to_astral must be 0 when all Astrals dead");
                        found_lethal = true;
                        break;
                    }
                }
            }

            if found_scroll && found_summon && found_lethal {
                break;
            }
        }
        assert!(found_scroll, "expected to encounter a legal scroll action");
        assert!(found_summon, "expected to encounter a legal summon action");
        assert!(found_lethal, "expected to encounter a lethal winning action");
    }

    #[test]
    fn batch_battle_previews_matches_single_campaign_and_mask() {
        let seeds = [501u64, 502, 503, 504];
        let mut batch = LegendBatch::full_unlock_random(&seeds, 2).unwrap();
        // Advance slots 0 and 2 into Battle; keep slots 1 and 3 in Draft.
        let mut step_out = vec![None; 4];
        let a0 = batch.environments()[0].legal_actions().next().unwrap();
        let a2 = batch.environments()[2].legal_actions().next().unwrap();
        batch
            .step(&[Some(a0), None, Some(a2), None], &mut step_out)
            .unwrap();

        let row_len = LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM;
        let mut all_out = vec![-1i16; 4 * row_len];
        assert!(batch.battle_previews_into(None, &mut all_out));

        for (i, env) in batch.environments().iter().enumerate() {
            let mut expected = vec![0i16; row_len];
            env.write_battle_previews(&mut expected);
            assert_eq!(&all_out[i * row_len..(i + 1) * row_len], &expected[..]);
        }
        // Draft slots 1 and 3 are all zeros.
        assert!(all_out[row_len..2 * row_len].iter().all(|&v| v == 0));
        assert!(all_out[3 * row_len..4 * row_len].iter().all(|&v| v == 0));

        // Active mask skips slot 2 and zeroes it.
        let mut masked_out = vec![-1i16; 4 * row_len];
        assert!(batch.battle_previews_into(Some(&[1, 1, 0, 1]), &mut masked_out));
        assert_eq!(&masked_out[0..row_len], &all_out[0..row_len]);
        assert!(masked_out[2 * row_len..3 * row_len].iter().all(|&v| v == 0));
    }
}
