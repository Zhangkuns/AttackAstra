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

#[derive(Default)]
struct Inner {
    loaded: Option<Loaded>,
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
    /// False until the simulator bridge is wired. Reporting true here would let
    /// GDScript believe a Coach response was search-backed.
    #[func]
    fn tutor_snapshot_ok(&self) -> bool {
        false
    }

    /// `tutor_coach(...)` -- not implemented; reports the contract's degradation.
    #[func]
    fn tutor_coach(
        &self,
        _obs: PackedInt32Array,
        _legal_bits: PackedByteArray,
        _preview: PackedInt32Array,
        _snapshot: PackedByteArray,
        _sims: i64,
    ) -> Dictionary<Variant, Variant> {
        let mut dict: Dictionary<Variant, Variant> = Dictionary::new();
        dict.set("coach_unavailable", true);
        dict.set("stub", false);
        dict.set(
            "unavailable_reason",
            &GString::from("the search backend is not implemented yet; no q values are reported").to_variant(),
        );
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
