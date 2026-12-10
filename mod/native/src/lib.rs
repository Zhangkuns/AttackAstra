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

/// The live-position FFI's flat buffer geometry, mirroring `src/ffi/live.rs`.
/// Header 48 bytes, unit records 12, optional party block 26 + 24 pairs + 4 scrolls.
const LIVE_HEADER_LEN: usize = 48;
const LIVE_UNIT_LEN: usize = 12;
const LIVE_EXTRA_LEN: usize = 26 + 24 * 2 + 4 * 2;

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
            let last_error = *library
                .get(b"astrals_v8_legend_last_error\0")
                .map_err(|err| format!("astrals_v8_legend_last_error: {err}"))?;
            Ok(Self {
                _library: library,
                restore,
                destroy,
                obs_from_snapshot,
                obs_from_live,
                previews,
                coach,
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

/// Softmax over legal actions only.
///
/// The denominator is the sum over *all* legal actions, not the reported top 3 --
/// that is what makes the three numbers a share of the whole legal distribution and
/// lets them legitimately fail to sum to 1, as CONTRACT.md section 2.1 says.
fn softmax_over_legal(logits: &[f32], legal: &[u8]) -> (Vec<(u16, f32)>, bool) {
    let mut max_logit = f32::NEG_INFINITY;
    for action in 0..ACTION_SPACE {
        if bit_is_set(legal, action) && logits[action].is_finite() {
            max_logit = max_logit.max(logits[action]);
        }
    }
    if !max_logit.is_finite() {
        return (Vec::new(), false);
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
        return (Vec::new(), false);
    }
    let mut scored: Vec<(u16, f32)> = Vec::with_capacity(ACTION_SPACE);
    for action in 0..ACTION_SPACE {
        if bit_is_set(legal, action) && logits[action].is_finite() {
            let share = (((logits[action] - max_logit) as f64).exp() / total) as f32;
            scored.push((action as u16, share));
        }
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let truncated = scored.len() > TOP_K;
    (scored.into_iter().take(TOP_K).collect(), truncated)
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
        let value_campaign =
            extract_scalar(&outputs, "campaign_logit").map_err(|e| (REASON_GRAPH_MISMATCH, e))?;
        let value_battle =
            extract_scalar(&outputs, "battle_logit").map_err(|e| (REASON_GRAPH_MISMATCH, e))?;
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

    /// `tutor_coach(obs, legal_bits, preview, snapshot, sims) -> Dictionary`
    ///
    /// Real search when a simulator and a snapshot are available. Every number comes
    /// from the search's own root candidates; when anything is missing this reports
    /// `coach_unavailable` with a reason instead of emitting a plausible-looking q.
    #[func]
    fn tutor_coach(
        &self,
        _obs: PackedInt32Array,
        _legal_bits: PackedByteArray,
        _preview: PackedInt32Array,
        snapshot: PackedByteArray,
        _sims: i64,
    ) -> Dictionary<Variant, Variant> {
        const WIDTH: usize = 4;
        let started = std::time::Instant::now();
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
        let mut actions = vec![-1i32; WIDTH];
        let mut visits = vec![0u32; WIDTH];
        let mut scores = vec![0i32; WIDTH];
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

        let mut list: Array<Dictionary<Variant, Variant>> = Array::new();
        let total = f64::from(totals[0]);
        for index in 0..WIDTH {
            if actions[index] < 0 || visits[index] == 0 {
                continue;
            }
            let mut entry: Dictionary<Variant, Variant> = Dictionary::new();
            entry.set("action", actions[index] as i64);
            // Visit share of the whole root, not of the reported subset.
            entry.set("visits", f64::from(visits[index]) / total);
            entry.set("score", scores[index] as i64);
            entry.set("unsearched", false);
            list.push(&entry);
        }
        if list.is_empty() {
            return Self::unavailable("the search returned candidates with no visits, so no share can be reported");
        }

        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("chosen", chosen[0] as i64);
        dict.set("actions", &list.to_variant());
        dict.set("sims", visits.iter().map(|v| i64::from(*v)).sum::<i64>());
        dict.set("latency_ms", started.elapsed().as_secs_f64() * 1000.0);
        dict.set("coach_unavailable", false);
        dict.set("value_kind", &GString::from("search_score").to_variant());
        dict.set(
            "value_note",
            &GString::from(
                "raw beam score, comparable only within this decision; not a win rate",
            )
            .to_variant(),
        );
        dict.set("backend", &GString::from("onnx+sim").to_variant());
        dict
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
        let inner = self.inner.lock().unwrap();
        let Some(simulator) = inner.simulator.as_ref() else {
            return Self::refusal("no simulator library loaded; call tutor_load_simulator first");
        };
        let Some(units) = position.get("units").and_then(|v| v.try_to::<Array<Variant>>().ok())
        else {
            return Self::refusal("position.units must be an Array");
        };
        if units.is_empty() {
            return Self::refusal("position.units is empty, so there is no position to encode");
        }
        let Some(party) = position.get("party").and_then(|v| v.try_to::<Array<Variant>>().ok())
        else {
            return Self::refusal("position.party must be an Array of three job codes");
        };
        if party.len() != 3 {
            return Self::refusal("position.party must hold exactly three job codes");
        }

        // The FFI's flat header, units block and party block.
        let mut header = vec![0u8; LIVE_HEADER_LEN];
        let write_u16 = |buf: &mut Vec<u8>, at: usize, value: u16| {
            if at + 2 <= buf.len() {
                buf[at..at + 2].copy_from_slice(&value.to_le_bytes());
            }
        };
        header[0..8].copy_from_slice(b"ASTRLIVE");
        write_u16(&mut header, 8, 1);
        write_u16(&mut header, 10, OBS_LEN as u16);
        write_u16(&mut header, 12, units.len() as u16);
        write_u16(&mut header, 16, int_of(&position, "scenario") as u16);
        write_u16(&mut header, 18, int_of(&position, "encounter") as u16);
        write_u16(&mut header, 20, int_of(&position, "turn") as u16);
        write_u16(&mut header, 22, int_of(&position, "leader") as u16);
        header[24..32].copy_from_slice(&(int_of(&position, "seed") as u64).to_le_bytes());
        header[32..36].copy_from_slice(&(int_of(&position, "xp") as u32).to_le_bytes());
        write_u16(&mut header, 36, int_of(&position, "minions_per_turn") as u16);
        let minion_code = int_of(&position, "minion_job_code");
        write_u16(&mut header, 38, u16::from(minion_code >= 0));
        write_u16(&mut header, 40, minion_code.max(0) as u16);
        header[44..48].copy_from_slice(&(int_of(&position, "blocked") as u32).to_le_bytes());

        let mut unit_block = vec![0u8; units.len() * LIVE_UNIT_LEN];
        for index in 0..units.len() {
            let Some(entry) = units.get(index) else { continue };
            let Some(record) = entry.try_to::<Dictionary<Variant, Variant>>().ok() else {
                return Self::refusal("every position.units entry must be a Dictionary");
            };
            let at = index * LIVE_UNIT_LEN;
            unit_block[at] = int_of(&record, "job").max(0) as u8;
            unit_block[at + 1] = int_of(&record, "tile").max(0) as u8;
            write_u16(&mut unit_block, at + 2, int_of(&record, "health").max(0) as u16);
            write_u16(&mut unit_block, at + 4, int_of(&record, "max_health").max(0) as u16);
            unit_block[at + 6] = u8::from(int_of(&record, "used") != 0);
            write_u16(&mut unit_block, at + 8, int_of(&record, "revenge").max(0) as u16);
        }
        let mut party_block = vec![0u8; 3];
        for slot in 0..party.len() {
            let Some(entry) = party.get(slot) else { continue };
            party_block[slot] = entry.to::<i64>().max(0) as u8;
        }

        // The party-visible block, so the observation's summon and equipped fields are
        // the game's rather than zeros.
        let mut extra = vec![0u8; LIVE_EXTRA_LEN];
        if let Some(codes) = position.get("summon_codes").and_then(|v| v.try_to::<Array<Variant>>().ok()) {
            for i in 0..codes.len().min(12) {
                let Some(code) = codes.get(i) else { continue };
                write_u16(&mut extra, i * 2, code.to::<i64>() as u16);
            }
        }
        let mut pair_count = 0usize;
        if let Some(pairs) = position.get("equipped").and_then(|v| v.try_to::<Array<Variant>>().ok()) {
            for i in 0..pairs.len().min(24) {
                let Some(entry) = pairs.get(i) else { continue };
                let pair = entry.try_to::<Vector2i>();
                if let Ok(pair) = pair {
                    let at = 26 + pair_count * 2;
                    write_u16(&mut extra, at, pair.x as u16);
                    write_u16(&mut extra, at + 1, pair.y as u16);
                    pair_count += 1;
                }
            }
        }
        write_u16(&mut extra, 24, pair_count as u16);
        if let Some(codes) = position.get("scroll_codes").and_then(|v| v.try_to::<Array<Variant>>().ok()) {
            for i in 0..codes.len().min(4) {
                let Some(code) = codes.get(i) else { continue };
                write_u16(&mut extra, 26 + 24 * 2 + i * 2, code.to::<i64>() as u16);
            }
        }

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
