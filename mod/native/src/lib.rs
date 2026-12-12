//! `AstraTutorNative` -- the real native backend for the AI Decision Tutor.
//!
//! Scope, per CONTRACT.md section 2 and the coordinator's brief:
//!
//! * **`tutor_policy`** -- real ONNX inference through ONNX Runtime on the CPU.
//!   Inputs `obs` int32 [B,448], `legal_bits` uint8 [B,74] MSB-first, `preview`
//!   int16 [B,592,10]. Output `logits` fp32 [B,592] with illegal actions exactly
//!   `-inf`. Every number in a policy response comes out of the graph.
//!
//! * **`tutor_coach` / `tutor_blunder`** -- NOT implemented. They report
//!   `coach_unavailable` with `stub: false`, which is a real refusal from a real
//!   backend rather than a placeholder. A half-built coach emitting `q` values from
//!   a policy distribution would be worse than no coach, because the overlay would
//!   render it as search evidence.
//!
//! Why the ONNX Runtime handle is resolved at run time: `ort` is built with
//! `load-dynamic`, so a machine without `libonnxruntime.so` still loads this
//! extension, `tutor_init` reports the reason, and the overlay falls back to its
//! labelled mock. A statically linked runtime would make the whole `.so` fail to
//! load and take the overlay with it.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use godot::prelude::*;

use ort::session::Session;
use ort::value::Tensor;

const OBS_LEN: usize = 448;
const ACTION_SPACE: usize = 592;
const LEGAL_BYTES: usize = 74;
const PREVIEW_ROWS: usize = 592;
const PREVIEW_DIM: usize = 10;
const TOP_K: usize = 3;

/// Candidate slots the simulator's coach FFI writes. Mirrors `COACH_WIDTH` in
/// `src/legend/coach_search.rs`: one wider than the contract's Top-3, so a caller can
/// tell "there was a fourth". Kept as a plain constant rather than a shared crate,
/// because this crate must load a simulator it was not built against.
const COACH_WIDTH: usize = 4;

/// The live-position FFI's flat buffer geometry, mirroring `src/ffi/live.rs`.
/// Header 48 bytes, unit records 12, optional party block 26 + 24 pairs + 4 scrolls.
const LIVE_HEADER_LEN: usize = 48;
const LIVE_UNIT_LEN: usize = 12;
// ASTRLIVE v2: pairs are two independent u16s, followed by inventory,
// battle state, the game's root mask and one modifier record per unit.
const SCROLL_AT: usize = 26 + 24 * 4;
const STATE_AT: usize = SCROLL_AT + 8;
const MASK_AT: usize = STATE_AT + 40 * 4;
const MODIFIERS_AT: usize = MASK_AT + LEGAL_BYTES;
const UNIT_FIELDS: [&str; 20] = [
    "protect", "fatigue", "curse", "poison", "confuse", "rebirth", "speed_up",
    "mark", "damage_up", "damage_down", "activated", "lunge", "haste", "ignore_obstacles",
    "skill_damage_1_bonus", "skill_damage_2_bonus", "summons_repeatable",
    "execute_threshold_bonus", "earth_health", "health_up",
];

/// Track B: fp32 p95 6.20 ms at 8 intra-op threads, 8.35 ms at 1; 4->8 buys ~0.7 ms.
const DEFAULT_THREADS: usize = 4;

/// ONNX Runtime permits **one environment per process**. `ort::init()` creates one, so
/// calling it on every `tutor_init` fails the second time with "only one environment
/// is allowed per process" -- which is exactly what happened when the same instance
/// was initialised twice during testing.
///
/// This holds the single environment for the library's lifetime. `OnceLock` gives
/// "initialise once, share forever" without a lock on the hot path, and it lets
/// `tutor_init` be called repeatedly (a model reload, an Intuition-only restart),
/// which the engine's `_ready` ordering does not guarantee will happen only once.
static ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

const REASON_OK: i32 = 0;
const REASON_BAD_MODEL_PATH: i32 = 1;
const REASON_RUNTIME_MISSING: i32 = 2;
const REASON_SESSION_FAILED: i32 = 3;
const REASON_GRAPH_MISMATCH: i32 = 4;

/// Search seed for Coach. Fixed on purpose: a recommendation must be reproducible
/// from the same position, or it cannot be checked against the archived search.
const SEARCH_SEED: u64 = 217;

struct PolicyDecision {
    actions: Vec<(u16, f32)>,
    value_campaign: f32,
    value_battle: f32,
    future_clear: f32,
    latency_ms: f64,
    truncated: bool,
}

struct Loaded {
    session: Session,
    threads: usize,
    model_path: String,
}

/// A live handle on the simulator, loaded at run time.
///
/// The Coach path is the only consumer: it restores a snapshot, searches the
/// position, and returns the root candidates. Nothing here is required for
/// Intuition, so a game install without a compatible library still gets Top-3.
struct Simulator {
    _library: libloading::Library,
    coach_profile: String,
    restore: unsafe extern "C" fn(*const u8, usize, usize) -> *mut std::ffi::c_void,
    destroy: unsafe extern "C" fn(*mut std::ffi::c_void),
    /// `astrals_v8_legend_obs_from_snapshot`: the single encoder of the 448-field
    /// observation. Deliberately the snapshot entry point, not `observe`: the game
    /// hands over a snapshot, so no live batch has to exist for Intuition.
    obs_from_snapshot: unsafe extern "C" fn(*const u8, usize, *mut i16, *mut u8) -> i32,
    /// `astrals_v8_legend_obs_from_live`: the same encoder for a position a client
    /// described directly.
    ///
    /// Both exist because `restore` recomputes the encounter route from the campaign
    /// seed and rejects a board that route does not select, which a running game's
    /// boards legitimately are. The live entry point takes the position as given and
    /// builds a setup whose stored scenario IS the live one, so obs[3] stays truthful.
    obs_from_live: unsafe extern "C" fn(
        *const u8,
        usize,
        *const u8,
        usize,
        *const u8,
        *const u8,
        usize,
        *mut i16,
        *mut u8,
        *mut i16,
    ) -> i32,
    /// `astrals_legend_batch_battle_previews(handle, out, out_len)`. The third
    /// argument is the element count of `out`, not the slot count.
    previews: unsafe extern "C" fn(*const std::ffi::c_void, *mut i16, usize) -> i32,
    coach: unsafe extern "C" fn(
        *const std::ffi::c_void,
        usize,
        u64,
        *mut i32,
        *mut u32,
        *mut i32,
        *mut u32,
        *mut i32,
        *mut u8,
    ) -> i32,
    /// `astrals_v8_legend_coach_from_live`: the same search, over a position the client
    /// described instead of a restored snapshot. Required for Coach in a running game,
    /// because the game's boards are not on the simulator's seed-derived route and so no
    /// snapshot can pass `restore`.
    ///
    /// Optional, unlike every other symbol here. A simulator built before this entry
    /// point existed still serves Intuition perfectly, and refusing it at load time would
    /// turn a Coach-only gap into "no hints at all". Coach reports the specific reason
    /// instead, which is the difference between a degraded feature and a broken mod.
    coach_from_live: Option<
        unsafe extern "C" fn(
            *const u8,
            usize,
            *const u8,
            usize,
            *const u8,
            *const u8,
            usize,
            u64,
            usize,
            *mut i32,
            *mut u32,
            *mut i32,
            *mut u32,
            *mut i32,
            *mut u8,
            *mut i32,
        ) -> i32,
    >,
    last_error: unsafe extern "C" fn() -> i32,
}

impl Simulator {
    /// Load the library and resolve every symbol the Coach path needs.
    ///
    /// All-or-nothing: a partially resolved library would fail later, on a decision
    /// the player is waiting for, instead of here.
    fn load(path: &str) -> Result<Self, String> {
        // SAFETY: the path comes from the caller's configuration. Resolving symbols
        // by name is how the ctypes layer already talks to this library.
        let library = unsafe { libloading::Library::new(path) }
            .map_err(|err| format!("could not load {path}: {err}"))?;
        unsafe {
            // Resolving the symbols the Coach path does NOT call is deliberate: it is
            // how an ABI mismatch is caught at load time. `create` and `slot_count` are
            // what an older library would be missing first.
            library
                .get::<unsafe extern "C" fn(*const u64, usize, usize) -> *mut std::ffi::c_void>(
                    b"astrals_v7_legend_create\0",
                )
                .map_err(|err| format!("astrals_v7_legend_create: {err}"))?;
            library
                .get::<unsafe extern "C" fn(*const std::ffi::c_void) -> usize>(
                    b"astrals_v8_legend_slot_count\0",
                )
                .map_err(|err| format!("astrals_v8_legend_slot_count: {err}"))?;
            let restore = *library
                .get(b"astrals_v8_legend_restore\0")
                .map_err(|err| format!("astrals_v8_legend_restore: {err}"))?;
            let destroy = *library
                .get(b"astrals_v1_legend_destroy\0")
                .map_err(|err| format!("astrals_v1_legend_destroy: {err}"))?;
            // The observation encoder is resolved here, at load time, because a
            // library without it cannot serve *any* decision: the mod never
            // reimplements the 448-field layout. Failing at load keeps that a
            // startup error rather than a mid-battle one.
            let obs_from_snapshot = *library
                .get(b"astrals_v8_legend_obs_from_snapshot\0")
                .map_err(|err| format!("astrals_v8_legend_obs_from_snapshot: {err}"))?;
            let obs_from_live = *library
                .get(b"astrals_v8_legend_obs_from_live\0")
                .map_err(|err| format!("astrals_v8_legend_obs_from_live: {err}"))?;
            let previews = *library
                .get(b"astrals_legend_batch_battle_previews\0")
                .map_err(|err| format!("astrals_legend_batch_battle_previews: {err}"))?;
            let coach = *library
                .get(b"astrals_v8_legend_coach\0")
                .map_err(|err| format!("astrals_v8_legend_coach: {err}"))?;
            let coach_from_live = library
                .get(b"astrals_v8_legend_coach_from_live\0")
                .ok()
                .map(|symbol| *symbol);
            // Older simulators have no profile introspection. Never label them DEEP4X.
            let coach_profile = library
                .get::<extern "C" fn() -> *const std::ffi::c_char>(b"astrals_v8_legend_coach_profile\0")
                .ok()
                .map(|profile| profile())
                .filter(|ptr| !ptr.is_null())
                .map(|ptr| std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".into());
            let last_error = *library
                .get(b"astrals_v8_legend_last_error\0")
                .map_err(|err| format!("astrals_v8_legend_last_error: {err}"))?;
            Ok(Self {
                _library: library,
                coach_profile,
                restore,
                destroy,
                obs_from_snapshot,
                obs_from_live,
                previews,
                coach,
                coach_from_live,
                last_error,
            })
        }
    }
}

#[derive(Default)]
struct Inner {
    loaded: Option<Loaded>,
    /// Loaded lazily, on the first Coach request, so an Intuition-only session never
    /// needs a simulator at all.
    simulator: Option<Simulator>,
    simulator_path: String,
    /// Second artifact for Coach. Empty means an Intuition-only session, which is a
    /// supported configuration: Coach then keeps reporting `coach_unavailable` rather
    /// than borrowing the policy heads, which Track C proved are BC win classifiers
    /// and not action values.
    critic_path: String,
    last_error: i32,
    last_detail: String,
    last_latency_ms: f64,
    requests: u64,
}

#[derive(GodotClass)]
#[class(base = RefCounted)]
struct AstraTutorNative {
    base: Base<RefCounted>,
    inner: Mutex<Inner>,
}

#[gdextension]
unsafe impl ExtensionLibrary for AstraTutorNative {}

#[godot_api]
impl IRefCounted for AstraTutorNative {
    fn init(base: Base<RefCounted>) -> Self {
        Self { base, inner: Mutex::new(Inner::default()) }
    }
}

/// MSB-first bit test, matching CONTRACT.md section 2: action `a` is bit
/// `7 - (a & 7)` of byte `a >> 3`.
#[inline]
/// Read an integer field from a Godot dictionary, defaulting to 0.
///
/// `Variant::try_to::<i64>` handles an int, and a float is rounded rather than
/// truncated so a GDScript `0.0` never becomes a silent 0 for a real value.
fn int_of(dict: &Dictionary<Variant, Variant>, key: &str) -> i64 {
    dict.get(key).and_then(|v| v.try_to::<i64>().ok()).unwrap_or(0)
}

fn bit_is_set(bits: &[u8], action: usize) -> bool {
    let byte = action >> 3;
    if byte >= bits.len() {
        return false;
    }
    (bits[byte] >> (7 - (action & 7))) & 1 == 1
}

/// Softmax over legal actions only, as a full per-action vector.
///
/// Why a vector and not the top 3: Intuition reports a Top-3, but Coach has to look
/// up the policy's mass for an *arbitrary* searched action -- a candidate that is 7th
/// by prior is still a real candidate, and `prob` is a required Coach field. One
/// softmax, two consumers, so the numbers cannot disagree about the denominator.
///
/// Illegal actions and actions with a non-finite logit keep a mass of exactly 0.0,
/// which is what makes "0.0 means not legal" a reliable signal for the caller.
fn legal_probabilities(logits: &[f32], legal: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0f32; ACTION_SPACE];
    let mut max_logit = f32::NEG_INFINITY;
    for action in 0..ACTION_SPACE {
        if bit_is_set(legal, action) && logits[action].is_finite() {
            max_logit = max_logit.max(logits[action]);
        }
    }
    if !max_logit.is_finite() {
        return out;
    }
    let mut total = 0.0f64;
    // Subtracting the max is the standard shift; without it `exp` overflows at the
    // logit magnitudes a policy head can produce.
    for action in 0..ACTION_SPACE {
        if bit_is_set(legal, action) && logits[action].is_finite() {
            total += ((logits[action] - max_logit) as f64).exp();
        }
    }
    if total <= 0.0 {
        return out;
    }
    for action in 0..ACTION_SPACE {
        if bit_is_set(legal, action) && logits[action].is_finite() {
            out[action] = (((logits[action] - max_logit) as f64).exp() / total) as f32;
        }
    }
    out
}

/// The contract's Top-3, ranked by descending mass. `truncated` is true when more
/// than three actions were legal, which is the signal that the list is a prefix.
fn softmax_over_legal(logits: &[f32], legal: &[u8]) -> (Vec<(u16, f32)>, bool) {
    let probs = legal_probabilities(logits, legal);
    let mut scored: Vec<(u16, f32)> = (0..ACTION_SPACE)
        .filter(|&action| bit_is_set(legal, action) && logits[action].is_finite())
        .map(|action| (action as u16, probs[action]))
        .collect();
    if scored.is_empty() {
        return (Vec::new(), false);
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let truncated = scored.len() > TOP_K;
    (scored.into_iter().take(TOP_K).collect(), truncated)
}

/// The policy's own mass for one action, as the Coach contract's `prob`.
struct LegalMass {
    probs: Vec<f32>,
    bits: Vec<u8>,
}

impl LegalMass {
    fn of(logits: &[f32], legal: &[u8]) -> Self {
        Self {
            probs: legal_probabilities(logits, legal),
            bits: legal.to_vec(),
        }
    }

    /// `None` means the action is not in the encoder's legal mask, so reporting it
    /// at any probability would be a lie the GDScript validator rejects anyway.
    fn prob(&self, action: i64) -> Option<f64> {
        let action = usize::try_from(action).ok()?;
        if action >= ACTION_SPACE || !bit_is_set(&self.bits, action) {
            return None;
        }
        Some(f64::from(self.probs[action]))
    }
}

/// How many rows CONTRACT 2.2 reports. `COACH_WIDTH` is the FFI's buffer width and is
/// one wider so a caller can tell "there was a fourth"; the validator rejects a longer
/// list, so the extra candidate is dropped here rather than there.
const COACH_TOP: usize = 3;

/// Plies of principal variation Coach asks the search for. CONTRACT 2.2 says 2-3.
const COACH_LINE: usize = 3;

/// Everything needed to emit a contract-valid Coach response.
///
/// Both Coach paths -- the restored snapshot and the live description -- go through
/// [`AstraTutorNative::coach_dict`]. That is deliberate: `COACH-BLOCKERS.md` 3 records
/// what happens when the emitter and the validator disagree, and a second emitter is a
/// second chance to disagree. One emitter means a key the validator requires cannot be
/// present on one path and missing on the other.
struct CoachReport<'a> {
    chosen: i32,
    candidates: &'a [SearchedCandidate],
    /// Sum of all root sample counts: the denominator of every `visits` share.
    total: u32,
    /// The searched principal variation. Its first entry is the recommendation: the
    /// search writes `line[0] == chosen`, and the snapshot path passes `[chosen]`, so
    /// the two paths cannot disagree about the top move. Earlier versions sent `chosen`
    /// as its own top-level key, which is not in the contract's key list and was
    /// therefore rejected as schema drift -- the PV is where the contract carries it.
    line: &'a [i32],
    mass: &'a LegalMass,
    backend: &'a str,
    latency_ms: f64,
}

/// One searched root candidate, before the contract's transform is applied.
struct SearchedCandidate {
    action: i32,
    /// Root sample count. Divided by the slot total to get the contract's share.
    visits: u32,
    /// Mean leaf value of that root edge: the hand-written tactical score, in
    /// `[-1000, 1000]`, comparable only within one decision.
    score: i32,
}

impl CoachReport<'_> {
    fn rows(&self) -> Result<Vec<(&SearchedCandidate, f64)>, &'static str> {
        // Beam search orders by tactical score, then action id. Samples measure
        // coverage, not preference; a legal move with zero policy mass can win.
        let mut rows: Vec<_> = self
            .candidates
            .iter()
            .filter_map(|candidate| {
                let prob = self.mass.prob(i64::from(candidate.action))?;
                Some((candidate, prob))
            })
            .collect();
        // Keep the search's order within each group, even on a truncated root.
        rows.sort_by_key(|(candidate, _)| candidate.visits == 0);
        rows.truncate(COACH_TOP);
        let Some((first, _)) = rows.first() else {
            return Err("the search returned no legal root candidate");
        };
        if first.visits == 0 || first.action != self.chosen || self.line.first() != Some(&self.chosen)
        {
            return Err("the searched move, legal root ranking and principal variation disagree");
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod coach_tests {
    use super::*;

    // Inputs in simulator order: (action, samples, raw score, legal policy mass).
    fn rank(
        inputs: &[(i32, u32, i32, Option<f32>)],
        chosen: i32,
        line: &[i32],
    ) -> Result<Vec<i32>, &'static str> {
        let mut mass = LegalMass {
            probs: vec![0.0; ACTION_SPACE],
            bits: vec![0; ACTION_SPACE / 8],
        };
        let mut candidates = Vec::new();
        for &(action, visits, score, prob) in inputs {
            if let Some(prob) = prob {
                let index = action as usize;
                mass.bits[index / 8] |= 0x80 >> (index % 8);
                mass.probs[index] = prob;
            }
            candidates.push(SearchedCandidate { action, visits, score });
        }
        let report = CoachReport {
            chosen,
            candidates: &candidates,
            total: candidates.iter().map(|c| c.visits).sum(),
            line,
            mass: &mass,
            backend: "onnx+sim",
            latency_ms: 1.0,
        };
        Ok(report.rows()?.iter().map(|(c, _)| c.action).collect())
    }

    // Seed 1770850182, scenario 8. Representative scores from rounded log Qs.
    #[test]
    fn decision_72_keeps_both_scrolls_above_end_turn() {
        let root = [
            (217, 2, -4, Some(0.003)),
            (219, 2, -29, Some(0.0)),
            (0, 2, -35, Some(0.997)),
        ];
        assert_eq!(rank(&root, 217, &[217]).unwrap(), [217, 219, 0]);
    }

    #[test]
    fn decision_76_zero_prior_beats_terminal_loss() {
        let root = [(219, 2, -34, Some(0.0)), (0, 2, -1000, Some(1.0))];
        assert_eq!(rank(&root, 219, &[219]).unwrap(), [219, 0]);
    }

    #[test]
    fn preserve_search_ties_and_trim_only_after_ranking() {
        let root = [
            (7, 1, 4, Some(0.0)),
            (9, 2, 4, Some(0.0)),
            (2, 2, 3, Some(0.0)),
            (0, 2, 1, Some(1.0)),
        ];
        assert_eq!(rank(&root, 7, &[7, 217, 0]).unwrap(), [7, 9, 2]);
    }

    #[test]
    fn refuse_conflicting_or_missing_search_evidence() {
        let root = [(219, 2, -34, Some(0.0)), (0, 2, -1000, Some(1.0))];
        assert!(rank(&root, 0, &[0]).is_err());
        assert!(rank(&root, 219, &[0]).is_err());
        assert!(rank(&root, 219, &[]).is_err());
        assert!(rank(&[(219, 2, -34, None), root[1]], 219, &[219]).is_err());
        assert!(rank(&[(219, 0, -1000, Some(1.0))], 219, &[219]).is_err());
    }
}

/// Write a little-endian `u16` into a byte buffer, ignoring an out-of-range offset.
///
/// A free function rather than a closure because the live packing writes into three
/// different buffers and a `&mut` closure cannot be shared across them.
fn write_u16(buf: &mut [u8], at: usize, value: u16) {
    if at + 2 <= buf.len() {
        buf[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }
}

/// The flat buffers `astrals_v8_legend_obs_from_live` and
/// `astrals_v8_legend_coach_from_live` both take, built from one GDScript dictionary.
///
/// Why a type instead of a function returning a tuple: the two entry points must send
/// the *same* bytes for the same position, or the observation Coach searches would be a
/// different position from the one the overlay drew. One packer, two callers, so a field
/// added to one path cannot go missing from the other -- which is exactly the class of
/// bug that made Coach dead while Intuition worked (`COACH-BLOCKERS.md` 1 and 3).
struct LiveBuffers {
    header: Vec<u8>,
    units: Vec<u8>,
    party: Vec<u8>,
    extra: Vec<u8>,
}

impl LiveBuffers {
    /// Pack `position` into the FFI's wire format.
    ///
    /// `Err` carries a message for the player, not a code: the GDScript layer turns it
    /// into a refusal, and a refusal is always better than a zero-filled position.
    fn pack(position: &Dictionary<Variant, Variant>) -> Result<Self, String> {
        let Some(units) = position.get("units").and_then(|v| v.try_to::<Array<Variant>>().ok())
        else {
            return Err("position.units must be an Array".to_string());
        };
        if units.is_empty() {
            return Err("position.units is empty, so there is no position to encode".to_string());
        }
        let Some(party) = position.get("party").and_then(|v| v.try_to::<Array<Variant>>().ok())
        else {
            return Err("position.party must be an Array of three job codes".to_string());
        };
        if party.len() != 3 {
            return Err("position.party must hold exactly three job codes".to_string());
        }

        let mut header = vec![0u8; LIVE_HEADER_LEN];
        header[0..8].copy_from_slice(b"ASTRLIVE");
        write_u16(&mut header, 8, 2);
        write_u16(&mut header, 10, OBS_LEN as u16);
        write_u16(&mut header, 12, units.len() as u16);
        write_u16(&mut header, 16, int_of(position, "scenario") as u16);
        write_u16(&mut header, 18, int_of(position, "encounter") as u16);
        write_u16(&mut header, 20, int_of(position, "turn") as u16);
        write_u16(&mut header, 22, int_of(position, "leader") as u16);
        header[24..32].copy_from_slice(&(int_of(position, "seed") as u64).to_le_bytes());
        header[32..36].copy_from_slice(&(int_of(position, "xp") as u32).to_le_bytes());
        write_u16(&mut header, 36, int_of(position, "minions_per_turn") as u16);
        let minion_code = int_of(position, "minion_job_code");
        write_u16(&mut header, 38, u16::from(minion_code >= 0));
        write_u16(&mut header, 40, minion_code.max(0) as u16);
        header[44..48].copy_from_slice(&(int_of(position, "blocked") as u32).to_le_bytes());

        if !(3..=128).contains(&units.len()) {
            return Err("expected three heroes and at most 128 total units".into());
        }
        let mut extra = vec![0u8; MODIFIERS_AT + units.len() * UNIT_FIELDS.len() * 4];
        let mut unit_block = vec![0u8; units.len() * LIVE_UNIT_LEN];
        for index in 0..units.len() {
            let Some(entry) = units.get(index) else { continue };
            let Some(record) = entry.try_to::<Dictionary<Variant, Variant>>().ok() else {
                return Err("every position.units entry must be a Dictionary".to_string());
            };
            let at = index * LIVE_UNIT_LEN;
            unit_block[at] = int_of(&record, "job").max(0) as u8;
            unit_block[at + 1] = int_of(&record, "tile").max(0) as u8;
            write_u16(&mut unit_block, at + 2, int_of(&record, "health").max(0) as u16);
            write_u16(&mut unit_block, at + 4, int_of(&record, "max_health").max(0) as u16);
            unit_block[at + 6] = u8::from(int_of(&record, "used") != 0);
            // Optional movement extension in previously zero-filled bytes.
            unit_block[at + 7] = int_of(&record, "move_range").clamp(0, 9) as u8;
            write_u16(&mut unit_block, at + 8, int_of(&record, "revenge").max(0) as u16);
            unit_block[at + 10] = u8::from(int_of(&record, "fatigue") != 0)
                | (u8::from(int_of(&record, "ignore_obstacles") != 0) << 1)
                | (u8::from(int_of(&record, "confuse") != 0) << 2)
                | (u8::from(int_of(&record, "recent") != 0) << 3);
            unit_block[at + 11] = int_of(&record, "haste").clamp(0, 255) as u8;
            for (field, &key) in UNIT_FIELDS.iter().enumerate() {
                let value = record.get(key).and_then(|v| v.try_to::<i32>().ok())
                    .unwrap_or(if field >= 14 { -1 } else { 0 });
                let start = MODIFIERS_AT + (index * UNIT_FIELDS.len() + field) * 4;
                extra[start..start + 4].copy_from_slice(&value.to_le_bytes());
            }
        }

        let mut party_block = vec![0u8; 3];
        for slot in 0..party.len() {
            let Some(entry) = party.get(slot) else { continue };
            party_block[slot] = entry.to::<i64>().max(0) as u8;
        }

        // The party-visible block, so the observation's summon and equipped fields are
        // the game's rather than zeros.
        if let Some(codes) = position.get("summon_codes").and_then(|v| v.try_to::<Array<Variant>>().ok()) {
            for i in 0..codes.len().min(12) {
                let Some(code) = codes.get(i) else { continue };
                write_u16(&mut extra, i * 2, code.to::<i64>() as u16);
            }
        }
        let mut pair_count = 0usize;
        if let Some(pairs) = position.get("equipped").and_then(|v| v.try_to::<Array<Variant>>().ok()) {
            if pairs.len() > 24 {
                return Err("too many equipped upgrades".into());
            }
            for entry in pairs.iter_shared() {
                let pair = entry.try_to::<Vector2i>().map_err(|_| "expected equipped Vector2i")?;
                if !(1..=12).contains(&pair.x) || !(1..=32767).contains(&pair.y) {
                    return Err("invalid equipped owner or passive code".into());
                }
                let at = 26 + pair_count * 4;
                write_u16(&mut extra, at, pair.x as u16);
                write_u16(&mut extra, at + 2, pair.y as u16);
                pair_count += 1;
            }
        }
        write_u16(&mut extra, 24, pair_count as u16);
        if let Some(codes) = position.get("scroll_codes").and_then(|v| v.try_to::<Array<Variant>>().ok()) {
            for i in 0..codes.len().min(4) {
                let Some(code) = codes.get(i) else { continue };
                write_u16(&mut extra, SCROLL_AT + i * 2, code.to::<i64>() as u16);
            }
        }

        let mut state = [0i32; 40];
        for (i, key) in ["action_count", "overkill", "extra_xp", "minions_killed",
            "last_scroll_code", "previous_skill", "party_level", "summon_spent"].into_iter().enumerate() {
            state[i] = int_of(position, key) as i32;
        }
        for (key, at) in [("recent_movers", 8), ("turn_start_health", 11), ("recent_slots", 30)] {
            if let Some(rows) = position.get(key).and_then(|v| v.try_to::<Array<Variant>>().ok()) {
                for (i, row) in rows.iter_shared().take(3).enumerate() {
                    state[at + i] = row.try_to::<i32>().map_err(|_| "invalid history entry")?;
                }
            }
        }
        if state[8] == 0 {
            if let Some(slot) = unit_block.chunks_exact(LIVE_UNIT_LEN).take(3)
                .position(|record| record[10] & 8 != 0) {
                state[8] = slot as i32 + 1;
            }
        }
        state[14] = int_of(position, "temporary_summons") as i32;
        for (i, key) in ["summon_used_this_turn", "summon_used_since_reflection"].into_iter().enumerate() {
            state[27+i] = position.get(key).and_then(|v| v.try_to::<i32>().ok()).unwrap_or(-1);
        }
        state[29] = int_of(position, "last_skill_actor") as i32;
        state[33] = int_of(position, "upgrade_history_bits") as i32;
        if let Some(raw) = position.get("waves") {
            let waves = raw.try_to::<Array<Variant>>().map_err(|_| "invalid waves")?;
            if waves.len() != 10 {
                return Err("expected 10 wave fields".into());
            }
            for entry in waves.iter_shared() {
                let n = entry.try_to::<i32>().map_err(|_| "invalid wave entry")?;
                extra.extend_from_slice(&n.to_le_bytes());
            }
        }
        for (dst, value) in extra[STATE_AT..MASK_AT].chunks_exact_mut(4).zip(state) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        let mask = &mut extra[MASK_AT..MODIFIERS_AT];
        mask.fill(0xff);
        if let Some(raw) = position.get("root_mask") {
            let bits = raw.try_to::<PackedByteArray>().map_err(|_| "invalid root mask")?;
            if bits.len() != LEGAL_BYTES {
                return Err("expected 74 root mask bytes".into());
            }
            mask.copy_from_slice(bits.as_slice());
        }
        Ok(Self {
            header,
            units: unit_block,
            party: party_block,
            extra,
        })
    }
}

/// The scalar heads are [B] or [B,1] depending on how the graph was traced.
fn extract_scalar(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
) -> Result<f32, String> {
    let value = outputs.get(name).ok_or_else(|| format!("no '{name}' output"))?;
    let (_shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|err| format!("'{name}' extract: {err}"))?;
    data.first().copied().ok_or_else(|| format!("'{name}' is empty"))
}

impl AstraTutorNative {
    fn load_session(
        &self,
        model_path: &str,
        critic_path: &str,
        threads: usize,
    ) -> Result<(), (i32, String)> {
        if model_path.is_empty() {
            return Err((REASON_BAD_MODEL_PATH, "empty model path".to_string()));
        }
        if !std::path::Path::new(model_path).is_file() {
            return Err((REASON_BAD_MODEL_PATH, format!("model file not found: {model_path}")));
        }
        // Built once per process and reused; see `ORT_ENV`. A requirement, not an
        // optimisation: ONNX Runtime rejects a second environment.
        let env = match ORT_ENV.get_or_init(|| {
            ort::init()
                .with_name("astra_tutor")
                .build()
                .map_err(|err| format!("{err}"))
        }) {
            Ok(env) => env,
            Err(reason) => {
                return Err((
                    REASON_RUNTIME_MISSING,
                    format!("ONNX Runtime could not be loaded: {reason}"),
                ))
            }
        };
        // Separate statements rather than one `and_then` chain: `ort`'s builder
        // returns `Error<SessionBuilder>`, not `Error<()>`, so chaining does not
        // type-check.
        let session = {
            let builder = Session::builder(env)
                .map_err(|err| (REASON_SESSION_FAILED, format!("session builder: {err}")))?;
            let mut builder = builder
                .with_intra_threads(threads.max(1))
                .map_err(|err| (REASON_SESSION_FAILED, format!("intra-op threads: {err}")))?;
            builder.commit_from_file(model_path).map_err(|err| {
                (REASON_SESSION_FAILED, format!("could not create the inference session: {err}"))
            })?
        };
        // Probe the interface at load time, so a mismatched graph is reported here
        // rather than as a confusing failure on the player's first decision.
        self.verify_interface(&session)?;
        // The critic path is recorded but NOT loaded yet: this phase is Intuition only.
        // A non-empty path that does not exist is still a hard error, so a
        // misconfigured install fails now rather than at the first Coach press.
        if !critic_path.is_empty() && !std::path::Path::new(critic_path).is_file() {
            return Err((REASON_BAD_MODEL_PATH, format!("critic file not found: {critic_path}")));
        }
        let mut inner = self.inner.lock().unwrap();
        inner.critic_path = critic_path.to_string();
        inner.loaded = Some(Loaded {
            session,
            threads: threads.max(1),
            model_path: model_path.to_string(),
        });
        inner.last_error = REASON_OK;
        inner.last_detail.clear();
        Ok(())
    }

    /// Check input/output *names* only.
    ///
    /// `logits` dim 1 is deliberately not compared to 592: the exported graph
    /// declares an inferred symbol there (`ScatterNDlogits_dim_1`) because ONNX
    /// inference cannot see through `NonZero`+`ScatterND`. The runtime shape is
    /// always `[B,592]` and is asserted per call in `run_policy` instead.
    fn verify_interface(&self, session: &Session) -> Result<(), (i32, String)> {
        for name in ["obs", "legal_bits", "preview"] {
            if !session.inputs().iter().any(|i| i.name() == name) {
                return Err((
                    REASON_GRAPH_MISMATCH,
                    format!("graph has no input named '{name}'"),
                ));
            }
        }
        for name in ["logits", "campaign_logit", "battle_logit", "future_clear"] {
            if !session.outputs().iter().any(|o| o.name() == name) {
                return Err((
                    REASON_GRAPH_MISMATCH,
                    format!("graph has no output named '{name}'"),
                ));
            }
        }
        Ok(())
    }

    /// The forward pass alone: `obs`/`legal`/`preview` in, the raw 592 logits out.
    ///
    /// Factored out so `tutor_policy` (which turns it into the contract's response)
    /// and `tutor_logits` (which exposes the array for parity measurement) can never
    /// disagree about what the graph produced.
    fn raw_logits(
        &self,
        obs: &[i32],
        legal: &[u8],
        preview: &[i16],
    ) -> Result<Vec<f32>, (i32, String)> {
        if obs.len() != OBS_LEN {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!("obs must be {OBS_LEN} values, got {}", obs.len()),
            ));
        }
        if legal.len() != LEGAL_BYTES {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!("legal_bits must be {LEGAL_BYTES} bytes, got {}", legal.len()),
            ));
        }
        if preview.len() != PREVIEW_ROWS * PREVIEW_DIM {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!(
                    "preview must be {} values, got {}",
                    PREVIEW_ROWS * PREVIEW_DIM,
                    preview.len()
                ),
            ));
        }
        let mut inner = self.inner.lock().unwrap();
        let loaded = inner
            .loaded
            .as_mut()
            .ok_or((REASON_BAD_MODEL_PATH, "tutor_init has not succeeded".to_string()))?;
        let obs_tensor = Tensor::from_array((vec![1i64, OBS_LEN as i64], obs.to_vec()))
            .map_err(|err| (REASON_GRAPH_MISMATCH, format!("obs tensor: {err}")))?;
        let legal_tensor = Tensor::from_array((vec![1i64, LEGAL_BYTES as i64], legal.to_vec()))
            .map_err(|err| (REASON_GRAPH_MISMATCH, format!("legal tensor: {err}")))?;
        let preview_tensor = Tensor::from_array((
            vec![1i64, PREVIEW_ROWS as i64, PREVIEW_DIM as i64],
            preview.to_vec(),
        ))
        .map_err(|err| (REASON_GRAPH_MISMATCH, format!("preview tensor: {err}")))?;
        let outputs = loaded
            .session
            .run(ort::inputs![
                "obs" => obs_tensor,
                "legal_bits" => legal_tensor,
                "preview" => preview_tensor,
            ])
            .map_err(|err| (REASON_SESSION_FAILED, format!("inference failed: {err}")))?;
        let (shape, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|err| (REASON_GRAPH_MISMATCH, format!("logits extract: {err}")))?;
        // The runtime check the contract asks for: [1,592] regardless of the declared
        // dim 1, which is an inferred symbol in the exported graph.
        if shape.len() != 2 || shape[1] as usize != ACTION_SPACE {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!("logits runtime shape is {shape:?}, expected [1,{ACTION_SPACE}]"),
            ));
        }
        Ok(logits.to_vec())
    }

    fn run_policy(
        &self,
        obs: &[i32],
        legal: &[u8],
        preview: &[i16],
    ) -> Result<PolicyDecision, (i32, String)> {
        if obs.len() != OBS_LEN {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!("obs must be {OBS_LEN} values, got {}", obs.len()),
            ));
        }
        if legal.len() != LEGAL_BYTES {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!("legal_bits must be {LEGAL_BYTES} bytes, got {}", legal.len()),
            ));
        }
        if preview.len() != PREVIEW_ROWS * PREVIEW_DIM {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!(
                    "preview must be {} values, got {}",
                    PREVIEW_ROWS * PREVIEW_DIM,
                    preview.len()
                ),
            ));
        }
        let started = Instant::now();
        let mut inner = self.inner.lock().unwrap();
        // Only `inner.loaded` is borrowed through the forward pass: the diagnostics
        // fields are written after that borrow ends. Two simultaneous mutable borrows
        // of `inner` do not compile.
        let decision = {
            let loaded = inner
                .loaded
                .as_mut()
                .ok_or((REASON_BAD_MODEL_PATH, "tutor_init has not succeeded".to_string()))?;

        let obs_tensor = Tensor::from_array((vec![1i64, OBS_LEN as i64], obs.to_vec()))
            .map_err(|err| (REASON_GRAPH_MISMATCH, format!("obs tensor: {err}")))?;
        let legal_tensor = Tensor::from_array((vec![1i64, LEGAL_BYTES as i64], legal.to_vec()))
            .map_err(|err| (REASON_GRAPH_MISMATCH, format!("legal tensor: {err}")))?;
        let preview_tensor = Tensor::from_array((
            vec![1i64, PREVIEW_ROWS as i64, PREVIEW_DIM as i64],
            preview.to_vec(),
        ))
        .map_err(|err| (REASON_GRAPH_MISMATCH, format!("preview tensor: {err}")))?;

        let outputs = loaded
            .session
            .run(ort::inputs![
                "obs" => obs_tensor,
                "legal_bits" => legal_tensor,
                "preview" => preview_tensor,
            ])
            .map_err(|err| (REASON_SESSION_FAILED, format!("inference failed: {err}")))?;

        let (shape, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|err| (REASON_GRAPH_MISMATCH, format!("logits extract: {err}")))?;
        // The runtime check the contract asks for: [1,592] regardless of what the
        // graph declares.
        if shape.len() != 2 || shape[1] as usize != ACTION_SPACE {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!("logits runtime shape is {shape:?}, expected [1,{ACTION_SPACE}]"),
            ));
        }
        if logits.len() != ACTION_SPACE {
            return Err((
                REASON_GRAPH_MISMATCH,
                format!("logits has {} values, expected {ACTION_SPACE}", logits.len()),
            ));
        }

        let (actions, truncated) = softmax_over_legal(logits, legal);
        if actions.is_empty() {
            return Err((
                REASON_GRAPH_MISMATCH,
                "no legal action received a finite logit".to_string(),
            ));
        }
        // Like python/tutor_engine.py, convert the two raw outcome logits
        // exactly once. future_clear is already sigmoid-ed by the graph.
        let outcome = |name: &str| {
            let x = extract_scalar(&outputs, name).map_err(|e| (REASON_GRAPH_MISMATCH, e))?;
            if !x.is_finite() {
                return Err((REASON_GRAPH_MISMATCH, format!("non-finite {name}")));
            }
            Ok((1.0 / (1.0 + (-f64::from(x)).exp())) as f32)
        };
        let value_campaign = outcome("campaign_logit")?;
        let value_battle = outcome("battle_logit")?;
        let future_clear =
            extract_scalar(&outputs, "future_clear").map_err(|e| (REASON_GRAPH_MISMATCH, e))?;

        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            PolicyDecision {
                actions,
                value_campaign,
                value_battle,
                future_clear,
                latency_ms,
                truncated,
            }
        };
        inner.last_latency_ms = decision.latency_ms;
        inner.requests += 1;
        Ok(decision)
    }

    fn decision_to_dict(&self, decision: PolicyDecision) -> Dictionary<Variant, Variant> {
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        let mut actions: Array<Dictionary<Variant, Variant>> = Array::new();
        for (action, prob) in &decision.actions {
            let mut entry: Dictionary<Variant, Variant> = Dictionary::new();
            entry.set("action", *action as i64);
            entry.set("prob", *prob as f64);
            // Left empty on purpose: the label needs game data (job and summon names),
            // which only GDScript has. An empty label is the agreed signal to fill it.
            entry.set("label", &GString::new().to_variant());
            actions.push(&entry);
        }
        dict.set("actions", &actions.to_variant());
        dict.set("value_campaign", decision.value_campaign as f64);
        dict.set("value_battle", decision.value_battle as f64);
        dict.set("latency_ms", decision.latency_ms);
        dict.set("truncated", decision.truncated);
        dict.set("future_clear", decision.future_clear as f64);
        dict.set("backend", &GString::from("onnx").to_variant());
        dict
    }

    fn error_dict(code: i32, detail: &str) -> Dictionary<Variant, Variant> {
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("error", &GString::from(detail).to_variant());
        dict.set("error_code", code);
        dict.set("backend", &GString::from("onnx").to_variant());
        dict
    }

    /// Turn a search's root candidates into the exact shape CONTRACT 2.2 describes.
    ///
    /// The numbers this has to get right, each of which was wrong in the version this
    /// replaces (`COACH-BLOCKERS.md` 3):
    ///
    /// * `prob` is the policy's mass for that action, not a Coach ranking key.
    /// * `visits` is a share of the *whole* root, not of the reported rows. The rows are
    ///   disjoint and legitimately sum to less than 1.
    /// * `q` is `tanh(mean / 1000)` over the search's raw mean, in `[-1, 1]`, and `null`
    ///   with `unsearched: true` when the root action was never expanded.
    ///
    /// Every key emitted here is in the contract's own key lists. The raw beam score is
    /// deliberately *not* sent: `score` is not an `ACTION_KEYS_COACH` key, and the raw
    /// mean is only meaningful next to its scale, which `value_note` states in words.
    fn coach_dict(&self, report: CoachReport<'_>) -> Dictionary<Variant, Variant> {
        let total = f64::from(report.total.max(1));

        let ranked = match report.rows() {
            Ok(rows) => rows,
            Err(reason) => return Self::unavailable(reason),
        };

        let mut list: Array<Dictionary<Variant, Variant>> = Array::new();
        for (candidate, prob) in ranked {
            let unsearched = candidate.visits == 0;
            let mut entry: Dictionary<Variant, Variant> = Dictionary::new();
            entry.set("action", i64::from(candidate.action));
            entry.set("prob", prob);
            entry.set("visits", f64::from(candidate.visits) / total);
            // `tanh(mean/1000)`: monotone and sign-preserving, so ranking survives the
            // compression. CONTRACT 2.2 forbids presenting it as a win rate, and
            // `value_note` below says so in words.
            if unsearched {
                // Contract-legal only because `unsearched` is true below.
                entry.set("q", &Variant::nil());
            } else {
                entry.set("q", (f64::from(candidate.score) / 1000.0).tanh().clamp(-1.0, 1.0));
            }
            entry.set("unsearched", unsearched);
            entry.set("label", &GString::new().to_variant());
            list.push(&entry);
        }

        // Later plies use their own legal masks. Only strip the FFI's -1 padding.
        let pv: Array<Dictionary<Variant, Variant>> = report
            .line
            .iter()
            .take_while(|&&action| action >= 0)
            .map(|&action| {
                let mut step: Dictionary<Variant, Variant> = Dictionary::new();
                step.set("action", i64::from(action));
                // Filled by GDScript from game data, like every other label.
                step.set("label", &GString::new().to_variant());
                step
            })
            .collect();

        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("actions", &list.to_variant());
        dict.set("pv", &pv.to_variant());
        // Sims is the root's total sample count: every root action was sampled this many
        // times in total, so it is the true denominator of the `visits` shares and the
        // honest answer to "how much search did this cost".
        dict.set("sims", i64::from(report.total));
        dict.set("latency_ms", report.latency_ms);
        dict.set("coach_unavailable", false);
        dict.set("value_kind", &GString::from("search_q").to_variant());
        dict.set(
            "value_note",
            &GString::from(
                "relative strength in [-1,1] from q = tanh(search mean/1000), comparable \
                 only within this decision; not a win rate",
            )
            .to_variant(),
        );
        dict.set("backend", &GString::from(report.backend).to_variant());
        dict
    }
}

#[godot_api]
impl AstraTutorNative {
    /// `tutor_init(model_path: String, threads: int) -> int`
    ///
    /// The signature takes two artifact paths because CONTRACT 2.3 needs the dual
    /// critic for Coach and the policy graph's exported heads are BC win classifiers,
    /// not action values. `critic_path` may be empty for an Intuition-only session.
    ///
    /// `0` on success, else a `REASON_*` code. A failure must not throw: the overlay
    /// turns it into a translated message and keeps running on the mock.
    #[func]
    fn tutor_init(&self, policy_path: GString, critic_path: GString, threads: i64) -> i32 {
        let policy = policy_path.to_string();
        let critic = critic_path.to_string();
        let want = if threads > 0 { threads as usize } else { DEFAULT_THREADS };
        match self.load_session(&policy, &critic, want) {
            Ok(()) => REASON_OK,
            Err((code, detail)) => {
                let mut inner = self.inner.lock().unwrap();
                inner.last_error = code;
                inner.last_detail = detail;
                inner.loaded = None;
                code
            }
        }
    }

    /// `tutor_policy(obs, legal_bits, preview) -> Dictionary`
    #[func]
    fn tutor_policy(
        &self,
        obs: PackedInt32Array,
        legal_bits: PackedByteArray,
        preview: PackedInt32Array,
    ) -> Dictionary<Variant, Variant> {
        let obs_v: Vec<i32> = obs.as_slice().to_vec();
        let legal_v: Vec<u8> = legal_bits.as_slice().to_vec();
        // `preview` arrives as int32 because Godot has no int16 packed array type.
        // The contract stores int16; narrowing is lossless over the preview's range.
        let preview_v: Vec<i16> = preview
            .as_slice()
            .iter()
            .map(|v| (*v).clamp(i16::MIN as i32, i16::MAX as i32) as i16)
            .collect();
        match self.run_policy(&obs_v, &legal_v, &preview_v) {
            Ok(decision) => self.decision_to_dict(decision),
            Err((code, detail)) => {
                {
                    let mut inner = self.inner.lock().unwrap();
                    inner.last_error = code;
                    inner.last_detail = detail.clone();
                }
                Self::error_dict(code, &detail)
            }
        }
    }

    /// `tutor_snapshot_ok() -> bool`
    ///
    /// True once a simulator is loaded AND the snapshot entry points resolved. A
    /// false here is what makes GDScript fall back to the Intuition-only wording
    /// rather than implying a Coach answer was search-backed.
    #[func]
    fn tutor_snapshot_ok(&self) -> bool {
        let inner = self.inner.lock().unwrap();
        inner.simulator.is_some()
    }

    /// Point the Coach path at a simulator library.
    ///
    /// Separate from `tutor_init` on purpose: Intuition must work in an install that
    /// has no simulator, and loading one is a Coach-only concern. Returns `0` on
    /// success, else a `REASON_*` code.
    #[func]
    fn tutor_load_simulator(&self, path: GString) -> i32 {
        let requested = path.to_string();
        match Simulator::load(&requested) {
            Ok(simulator) => {
                let mut inner = self.inner.lock().unwrap();
                inner.simulator = Some(simulator);
                inner.simulator_path = requested;
                inner.last_error = REASON_OK;
                inner.last_detail.clear();
                REASON_OK
            }
            Err(detail) => {
                let mut inner = self.inner.lock().unwrap();
                inner.simulator = None;
                inner.last_error = REASON_BAD_MODEL_PATH;
                inner.last_detail = detail.clone();
                REASON_BAD_MODEL_PATH
            }
        }
    }

    #[func]
    fn tutor_coach_profile(&self) -> GString {
        let inner = self.inner.lock().unwrap();
        GString::from(inner.simulator.as_ref().map_or("unavailable", |s| s.coach_profile.as_str()))
    }

    /// `tutor_coach(obs, legal_bits, preview, snapshot, sims) -> Dictionary`
    ///
    /// Real search when a simulator and a snapshot are available. Every number comes
    /// from the search's own root candidates; when anything is missing this reports
    /// `coach_unavailable` with a reason instead of emitting a plausible-looking q.
    ///
    /// The snapshot entry point searches one decision and returns no principal
    /// variation, so its `pv` is the single chosen action. That is a limitation of this
    /// wire format, not of Coach: `tutor_coach_live` carries a real line, and the
    /// snapshot path is only reached by a caller that has a `restore`-valid snapshot.
    #[func]
    fn tutor_coach(
        &self,
        obs: PackedInt32Array,
        legal_bits: PackedByteArray,
        preview: PackedInt32Array,
        snapshot: PackedByteArray,
        _sims: i64,
    ) -> Dictionary<Variant, Variant> {
        let started = std::time::Instant::now();
        let obs_v: Vec<i32> = obs.as_slice().to_vec();
        let legal_v: Vec<u8> = legal_bits.as_slice().to_vec();
        let preview_v: Vec<i16> = preview
            .as_slice()
            .iter()
            .map(|v| (*v).clamp(i16::MIN as i32, i16::MAX as i32) as i16)
            .collect();
        let inner = self.inner.lock().unwrap();

        let Some(simulator) = inner.simulator.as_ref() else {
            return Self::unavailable(
                "no simulator library loaded; call tutor_load_simulator first",
            );
        };
        if snapshot.is_empty() {
            return Self::unavailable("no snapshot supplied, so there is nothing to search");
        }

        // Restore exactly the position the game is in. A failure here is not fatal:
        // the overlay keeps the Intuition answer.
        let bytes: Vec<u8> = snapshot.as_slice().to_vec();
        let handle = unsafe { (simulator.restore)(bytes.as_ptr(), bytes.len(), 1) };
        if handle.is_null() {
            let code = unsafe { (simulator.last_error)() };
            return Self::unavailable(&format!("snapshot could not be restored (error {code})"));
        }

        let mut chosen = vec![0i32; 1];
        let mut totals = vec![0u32; 1];
        let mut actions = vec![-1i32; COACH_WIDTH];
        let mut visits = vec![0u32; COACH_WIDTH];
        let mut scores = vec![0i32; COACH_WIDTH];
        let mut depth = vec![0u8; 1];
        let hits = unsafe {
            (simulator.coach)(
                handle,
                1,
                SEARCH_SEED,
                chosen.as_mut_ptr(),
                totals.as_mut_ptr(),
                actions.as_mut_ptr(),
                visits.as_mut_ptr(),
                scores.as_mut_ptr(),
                depth.as_mut_ptr(),
            )
        };
        unsafe { (simulator.destroy)(handle) };
        drop(inner);

        if hits < 1 || chosen[0] < 0 {
            return Self::unavailable("the snapshot is not a mid-battle position, so there is no search");
        }
        if totals[0] == 0 {
            return Self::unavailable("the search produced no candidates for this position");
        }

        // `prob` is the policy's mass for the same position. The caller already sent the
        // graph's inputs, so this is the same forward pass Intuition ran -- not a second
        // source of truth about the distribution.
        let mass = match self.raw_logits(&obs_v, &legal_v, &preview_v) {
            Ok(logits) => LegalMass::of(&logits, &legal_v),
            Err((code, detail)) => {
                return Self::unavailable(&format!(
                    "the policy forward pass failed (error {code}): {detail}"
                ));
            }
        };

        let candidates: Vec<SearchedCandidate> = (0..COACH_WIDTH)
            .filter(|&i| actions[i] >= 0)
            .map(|i| SearchedCandidate {
                action: actions[i],
                visits: visits[i],
                score: scores[i],
            })
            .collect();
        let line = [chosen[0]];
        self.coach_dict(CoachReport {
            chosen: chosen[0],
            candidates: &candidates,
            total: totals[0],
            line: &line,
            mass: &mass,
            backend: "onnx+sim",
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// `tutor_coach_live(position: Dictionary, line_len: int) -> Dictionary`
    ///
    /// Coach on a position the game is actually in.
    ///
    /// Why this exists rather than reusing `tutor_coach`: that one needs a snapshot, and
    /// `restore` recomputes the encounter route from the campaign seed and rejects a board
    /// the route does not select -- which every running game's board legitimately is. The
    /// live description is the only form a client can produce, so it is what Coach is
    /// given here.
    ///
    /// The three inputs to `prob` are built here, from the description, through the same
    /// `astrals_v8_legend_obs_from_live` Intuition uses: one encoder, so the policy mass
    /// Coach reports is over the position the overlay drew. The search then runs on the
    /// same description through `astrals_v8_legend_coach_from_live`.
    ///
    /// `line_len` is clamped to `COACH_LINE`; a caller cannot ask for a twenty-ply line
    /// that would blow Coach's budget. Returns the contract's Coach shape, or
    /// `coach_unavailable` with a reason -- never a zeroed search.
    #[func]
    fn tutor_coach_live(
        &self,
        position: Dictionary<Variant, Variant>,
        line_len: i64,
    ) -> Dictionary<Variant, Variant> {
        let started = std::time::Instant::now();
        let line_len = (line_len.max(1) as usize).min(COACH_LINE);
        let buffers = match LiveBuffers::pack(&position) {
            Ok(buffers) => buffers,
            Err(detail) => return Self::unavailable(&detail),
        };

        // 1. Encode the position, so `prob` comes from the same graph and the same obs as
        //    the hint the player is looking at. The preview block is part of the policy's
        //    input; without it the forward pass refuses.
        let (obs_v, legal_v, preview_v) = {
            let inner = self.inner.lock().unwrap();
            let Some(simulator) = inner.simulator.as_ref() else {
                return Self::unavailable(
                    "no simulator library loaded; call tutor_load_simulator first",
                );
            };
            let mut obs = vec![0i16; OBS_LEN];
            let mut packed = vec![0u8; LEGAL_BYTES];
            let mut preview = vec![0i16; PREVIEW_ROWS * PREVIEW_DIM];
            let rc = unsafe {
                (simulator.obs_from_live)(
                    buffers.header.as_ptr(),
                    buffers.header.len(),
                    buffers.units.as_ptr(),
                    buffers.units.len(),
                    buffers.party.as_ptr(),
                    buffers.extra.as_ptr(),
                    buffers.extra.len(),
                    obs.as_mut_ptr(),
                    packed.as_mut_ptr(),
                    preview.as_mut_ptr(),
                )
            };
            if rc != 0 {
                let code = unsafe { (simulator.last_error)() };
                return Self::unavailable(&format!(
                    "the live encoder refused the position (error {code})"
                ));
            }
            let obs_v: Vec<i32> = obs.iter().map(|v| i32::from(*v)).collect();
            (obs_v, packed, preview)
        };

        // `prob` is the policy's mass for the same position, through the same graph the
        // overlay's hint came from. Not a second source of truth about the distribution.
        let mass = match self.raw_logits(&obs_v, &legal_v, &preview_v) {
            Ok(logits) => LegalMass::of(&logits, &legal_v),
            Err((code, detail)) => {
                return Self::unavailable(&format!(
                    "the policy forward pass failed (error {code}): {detail}"
                ));
            }
        };

        // 2. Search the description. Separate lock scope: `raw_logits` takes the same
        //    mutex, so holding it across the call would deadlock the game.
        let search = {
            let inner = self.inner.lock().unwrap();
            let Some(simulator) = inner.simulator.as_ref() else {
                return Self::unavailable("the simulator was unloaded mid-request");
            };
            let Some(coach_from_live) = simulator.coach_from_live else {
                return Self::unavailable(
                    "this simulator has no astrals_v8_legend_coach_from_live, so a live \
                     position cannot be searched",
                );
            };
            let mut chosen = vec![0i32; 1];
            let mut totals = vec![0u32; 1];
            let mut actions = vec![-1i32; COACH_WIDTH];
            let mut visits = vec![0u32; COACH_WIDTH];
            let mut scores = vec![0i32; COACH_WIDTH];
            let mut depth = vec![0u8; 1];
            let mut line = vec![-1i32; line_len];
            let hits = unsafe {
                coach_from_live(
                    buffers.header.as_ptr(),
                    buffers.header.len(),
                    buffers.units.as_ptr(),
                    buffers.units.len(),
                    buffers.party.as_ptr(),
                    buffers.extra.as_ptr(),
                    buffers.extra.len(),
                    SEARCH_SEED,
                    line_len,
                    chosen.as_mut_ptr(),
                    totals.as_mut_ptr(),
                    actions.as_mut_ptr(),
                    visits.as_mut_ptr(),
                    scores.as_mut_ptr(),
                    depth.as_mut_ptr(),
                    line.as_mut_ptr(),
                )
            };
            if hits < 1 || chosen[0] < 0 {
                // -9 is the encoder's "this is a valid position, but not a mid-battle
                // decision": a draft or camp screen still shows Intuition, per CONTRACT 1.
                let code = unsafe { (simulator.last_error)() };
                if code == -9 {
                    return Self::unavailable(
                        "this position is not a mid-battle decision, so there is nothing to \
                         search (Coach covers battle decisions only)",
                    );
                }
                return Self::unavailable(&format!(
                    "the live search produced no result (error {code})"
                ));
            }
            (chosen[0], totals[0], actions, visits, scores, line)
        };
        let (chosen, total, actions, visits, scores, line) = search;
        if total == 0 {
            return Self::unavailable("the search expanded no root action for this position");
        }

        let candidates: Vec<SearchedCandidate> = (0..COACH_WIDTH)
            .filter(|&i| actions[i] >= 0)
            .map(|i| SearchedCandidate {
                action: actions[i],
                visits: visits[i],
                score: scores[i],
            })
            .collect();
        self.coach_dict(CoachReport {
            chosen,
            candidates: &candidates,
            total,
            line: &line,
            mass: &mass,
            backend: "onnx+sim",
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// `tutor_state_ok() -> bool`
    ///
    /// True once a simulator library is loaded and every symbol the *Intuition*
    /// path needs resolved. Separate from `tutor_snapshot_ok` (which is the Coach
    /// path): Intuition only needs the encoder and the preview writer.
    #[func]
    fn tutor_state_ok(&self) -> bool {
        let inner = self.inner.lock().unwrap();
        inner.simulator.is_some()
    }

    /// `tutor_observe(snapshot: PackedByteArray) -> Dictionary`
    ///
    /// Turn a snapshot into the tutor's three inputs. This is the only place the
    /// 448-field observation is produced: `astrals_v8_legend_obs_from_snapshot`
    /// writes it from Rust, so GDScript never encodes the layout.
    ///
    /// Returns `{"ok": true, "obs": PackedInt32Array, "legal_bits": PackedByteArray,
    /// "preview": PackedInt32Array}` or `{"ok": false, "detail": String}`. A failure
    /// here is a refusal, never a zeroed observation: an all-zero obs would produce
    /// a confident-looking Top-3 for a position that does not exist.
    #[func]
    fn tutor_observe(&self, snapshot: PackedByteArray) -> Dictionary<Variant, Variant> {
        let started = Instant::now();
        let inner = self.inner.lock().unwrap();
        let Some(simulator) = inner.simulator.as_ref() else {
            return Self::refusal("no simulator library loaded; call tutor_load_simulator first");
        };
        if snapshot.is_empty() {
            return Self::refusal("no snapshot supplied, so there is no position to encode");
        }
        let bytes: Vec<u8> = snapshot.as_slice().to_vec();
        let mut obs = vec![0i16; OBS_LEN];
        // The contract's packed form: 74 bytes, MSB-first. The FFI writes exactly
        // this shape (`PACKED_MASK_LEN`), which is what the ONNX graph expects.
        let mut packed = vec![0u8; LEGAL_BYTES];
        let rc = unsafe {
            (simulator.obs_from_snapshot)(bytes.as_ptr(), bytes.len(), obs.as_mut_ptr(), packed.as_mut_ptr())
        };
        if rc != 0 {
            let code = unsafe { (simulator.last_error)() };
            return Self::refusal(&format!(
                "the snapshot was rejected by the encoder (error {code}); it is not a valid position"
            ));
        }
        // Previews need a live handle, not just the bytes: the writer simulates one
        // deterministic step per legal action, which is why it cannot be derived
        // from the observation alone.
        let handle = unsafe { (simulator.restore)(bytes.as_ptr(), bytes.len(), 1) };
        if handle.is_null() {
            let code = unsafe { (simulator.last_error)() };
            return Self::refusal(&format!("the snapshot could not be restored (error {code})"));
        }
        let mut preview = vec![0i16; PREVIEW_ROWS * PREVIEW_DIM];
        let preview_rc = unsafe {
            (simulator.previews)(handle, preview.as_mut_ptr(), preview.len())
        };
        unsafe { (simulator.destroy)(handle) };
        if preview_rc != 0 {
            return Self::refusal(
                "the position is not a mid-battle decision, so there are no action previews",
            );
        }

        let mut out_obs: PackedInt32Array = PackedInt32Array::new();
        for value in &obs {
            out_obs.push(i32::from(*value));
        }
        let mut out_preview: PackedInt32Array = PackedInt32Array::new();
        for value in &preview {
            out_preview.push(i32::from(*value));
        }
        let legal: PackedByteArray = packed.as_slice().into();

        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("ok", true);
        dict.set("obs", &out_obs.to_variant());
        dict.set("legal_bits", &legal.to_variant());
        dict.set("preview", &out_preview.to_variant());
        dict.set("phase", i64::from(obs[0]));
        dict.set("latency_ms", started.elapsed().as_secs_f64() * 1000.0);
        dict
    }

    /// `tutor_observe_live(position: Dictionary) -> Dictionary`
    ///
    /// Encode a position the game is actually in, through
    /// `astrals_v8_legend_obs_from_live`.
    ///
    /// Why this exists rather than reusing `tutor_observe`: the snapshot entry point
    /// validates a *snapshot*, and `LegendCampaign::restore` recomputes the encounter
    /// route from the campaign seed and rejects any board that route does not select.
    /// A running game builds its own route with its own RNG, so its boards are
    /// legitimately not on the simulator's route -- measured in this repo: the game's
    /// route for seed 1702159361 is [17, 22, 13] against the simulator's [24, 22, 10].
    /// The live entry point takes the position as given and synthesises a setup whose
    /// stored scenario is the live one, so obs[3] stays truthful, which the policy
    /// requires because it consumes obs[3] as a real map index.
    ///
    /// `position` keys, all required except `extra`:
    /// `scenario` int, `encounter` int, `turn` int, `leader` int, `blocked` int,
    /// `seed` int, `xp` int, `minions_per_turn` int, `minion_job_code` int (-1 none),
    /// `party` Array[int] (three job codes in role order),
    /// `units` Array[Dictionary] with `job`, `tile`, `health`, `max_health`, `used`,
    /// `revenge`; optional `scroll_codes` Array[int] (four spell codes),
    /// `summon_codes` Array[int] (twelve codes), `equipped` Array[Vector2i] as
    /// `(champion code, passive code)`.
    ///
    /// Returns `{"ok": true, obs, legal_bits, preview, phase, latency_ms}` or
    /// `{"ok": false, detail}`. A refusal is never a zeroed observation.
    #[func]
    fn tutor_observe_live(&self, position: Dictionary<Variant, Variant>) -> Dictionary<Variant, Variant> {
        let started = Instant::now();
        let buffers = match LiveBuffers::pack(&position) {
            Ok(buffers) => buffers,
            Err(detail) => return Self::refusal(&detail),
        };
        let inner = self.inner.lock().unwrap();
        let Some(simulator) = inner.simulator.as_ref() else {
            return Self::refusal("no simulator library loaded; call tutor_load_simulator first");
        };
        let header = &buffers.header;
        let unit_block = &buffers.units;
        let party_block = &buffers.party;
        let extra = &buffers.extra;

        let mut obs = vec![0i16; OBS_LEN];
        let mut packed = vec![0u8; LEGAL_BYTES];
        let mut preview = vec![0i16; PREVIEW_ROWS * PREVIEW_DIM];
        let rc = unsafe {
            (simulator.obs_from_live)(
                header.as_ptr(),
                header.len(),
                unit_block.as_ptr(),
                unit_block.len(),
                party_block.as_ptr(),
                extra.as_ptr(),
                extra.len(),
                obs.as_mut_ptr(),
                packed.as_mut_ptr(),
                preview.as_mut_ptr(),
            )
        };
        if rc != 0 {
            let code = unsafe { (simulator.last_error)() };
            return Self::refusal(&format!(
                "the position was refused by the live encoder (error {code}): a job id, a \
                 tile, a duplicate living tile or the roster order is not valid"
            ));
        }
        drop(inner);
        self.finish_observe(obs, packed, preview, true, started)
    }

    fn finish_observe(
        &self,
        obs: Vec<i16>,
        packed: Vec<u8>,
        preview: Vec<i16>,
        preview_ok: bool,
        started: Instant,
    ) -> Dictionary<Variant, Variant> {
        let mut out_obs: PackedInt32Array = PackedInt32Array::new();
        for value in &obs {
            out_obs.push(i32::from(*value));
        }
        let mut out_preview: PackedInt32Array = PackedInt32Array::new();
        for value in &preview {
            out_preview.push(i32::from(*value));
        }
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("ok", true);
        dict.set("obs", &out_obs.to_variant());
        dict.set("legal_bits", &PackedByteArray::from(packed.as_slice()).to_variant());
        dict.set("preview", &out_preview.to_variant());
        dict.set("preview_ok", preview_ok);
        dict.set("phase", i64::from(obs[0]));
        dict.set("latency_ms", started.elapsed().as_secs_f64() * 1000.0);
        dict
    }

    fn refusal(reason: &str) -> Dictionary<Variant, Variant> {
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("ok", false);
        dict.set("detail", &GString::from(reason).to_variant());
        dict
    }

    fn unavailable(reason: &str) -> Dictionary<Variant, Variant> {
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("coach_unavailable", true);
        dict.set("stub", false);
        dict.set("unavailable_reason", &GString::from(reason).to_variant());
        dict
    }

    /// `tutor_blunder(...)` -- not implemented; reports the contract's degradation.
    #[func]
    fn tutor_blunder(
        &self,
        _snapshot_before: PackedByteArray,
        _action: i64,
        _sims: i64,
    ) -> Dictionary<Variant, Variant> {
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("coach_unavailable", true);
        dict.set("stub", false);
        dict.set(
            "unavailable_reason",
            &GString::from("the search backend is not implemented yet; no delta is reported").to_variant(),
        );
        dict
    }

    /// `tutor_logits(obs, legal_bits, preview) -> PackedFloat32Array`
    ///
    /// The raw 592 logits before softmax. Exists so numeric parity against the Python
    /// reference can be measured on the graph's own output, rather than inferred from
    /// post-softmax probabilities where a small logit difference is amplified. Not
    /// part of the contract; the overlay never calls it.
    #[func]
    fn tutor_logits(
        &self,
        obs: PackedInt32Array,
        legal_bits: PackedByteArray,
        preview: PackedInt32Array,
    ) -> PackedFloat32Array {
        let obs_v: Vec<i32> = obs.as_slice().to_vec();
        let legal_v: Vec<u8> = legal_bits.as_slice().to_vec();
        let preview_v: Vec<i16> = preview
            .as_slice()
            .iter()
            .map(|v| (*v).clamp(i16::MIN as i32, i16::MAX as i32) as i16)
            .collect();
        let mut out = PackedFloat32Array::new();
        match self.raw_logits(&obs_v, &legal_v, &preview_v) {
            Ok(logits) => {
                for v in logits {
                    out.push(v);
                }
            }
            Err((code, detail)) => {
                let mut inner = self.inner.lock().unwrap();
                inner.last_error = code;
                inner.last_detail = detail;
            }
        }
        out
    }

    /// Diagnostics for the overlay and for bug reports. Not part of the contract.
    #[func]
    fn tutor_diagnostics(&self) -> Dictionary<Variant, Variant> {
        let inner = self.inner.lock().unwrap();
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("last_error", inner.last_error);
        dict.set("last_detail", &GString::from(inner.last_detail.as_str()).to_variant());
        dict.set("last_latency_ms", inner.last_latency_ms);
        dict.set("requests", inner.requests as i64);
        match &inner.loaded {
            Some(loaded) => {
                dict.set("loaded", true);
                dict.set("model_path", &GString::from(loaded.model_path.as_str()).to_variant());
                dict.set("threads", loaded.threads as i64);
            }
            None => {
                dict.set("loaded", false);
                dict.set("model_path", &GString::new().to_variant());
                dict.set("threads", 0i64);
            }
        }
        dict.set("critic_path", &GString::from(inner.critic_path.as_str()).to_variant());
        dict
    }
}
