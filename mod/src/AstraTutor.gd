extends Node
## AstraTutor: the mod's autoload. Owns backend selection, the request cycle, and
## the overlay's lifetime.
##
## Backend resolution (contract section 2)
## ---------------------------------------
## The contract names one GDExtension class `AstraTutor` exposing `tutor_init`,
## `tutor_policy`, `tutor_coach`, `tutor_blunder`. That class cannot also be the
## name of this autoload node, so the binding is resolved in a documented order:
##
##   1. `Engine.has_singleton("AstraTutorNative")` -- the extension registered a
##      singleton. Preferred.
##   2. `ClassDB.instantiate("AstraTutorNative")` -- class registered, no singleton.
##   3. `Engine.has_singleton("AstraTutor")` -- the extension took the contract's
##      exact name. Only reachable when this autoload is mounted under another
##      name; the installer therefore names the autoload `AstraTutorAutoload`, so
##      this node stays self-consistent either way.
##
## Absent extension = the mock backend, and every surface says so. Nothing here
## probes files, patches memory or inspects the game process: a missing extension is
## a normal, expected state.
##
## The `stub` flag
## ---------------
## The shipped GDExtension is a stub (no inference). Its responses carry
## `"stub": true`, and this node refuses to present them as advice: it reports a
## rejection so the overlay shows no result rather than a fabricated percentage.
## That is the difference between "the binding works" and "the model works".
##
## Threading
## ---------
## All four calls are synchronous. The contract's budgets (<= 30 ms Intuition p95,
## Coach measured) mean the native side owns any worker pool; this script never
## spawns a thread and never awaits inside a draw.

const Contract := preload("res://src/TutorContract.gd")
const MockBackend := preload("res://src/backend/MockBackend.gd")
const TutorLocale := preload("res://src/i18n/TutorLocale.gd")
const TutorActions := preload("res://src/overlay/TutorActions.gd")
const TutorLabel := preload("res://src/TutorLabel.gd")
const TutorOverlay := preload("res://src/overlay/TutorOverlay.gd")
const TutorCapture := preload("res://src/capture/TutorCapture.gd")
const TutorReward := preload("res://src/capture/TutorReward.gd")
const TutorDraft := preload("res://src/capture/TutorDraft.gd")
const TutorWaves := preload("res://src/capture/TutorWaves.gd")

## Contract constants, section 2.
const ACTION_SPACE := 592
const LEGAL_MASK_BYTES := 74
const OBS_SIZE := 448
const PREVIEW_ROWS := 592
const PREVIEW_DIM := 10

## Track B measured fp32 ONNX at p95 6.20 ms with 8 intra-op threads and 8.35 ms
## with 1; 1->2 buys nothing and 4->8 buys about 0.7 ms. 4 is the useful default.
const DEFAULT_THREADS := 4

## Where the exported weights live inside the game's install dir. Not read at
## startup; `init_backend` must be called with real paths by whoever knows where they
## are. Two artifacts since CONTRACT 2.3 was amended: the policy graph for Intuition
## and the dual critic for Coach (Track C proved the policy's exported heads are BC
## win classifiers, not action values).
const DEFAULT_POLICY_RELATIVE := "astra_tutor/tutor.onnx"
const DEFAULT_CRITIC_RELATIVE := "astra_tutor/tutor_critic.onnx"

## Coach's search budget. CONTRACT 2.2 targets 200-1000 ms and its ship gate is
## `sims=32` p95 <= 400 ms.
##
## The live search runs `SearchConfig::LIGHT` (2 samples, beam 8), whose root pass
## expands every legal action once per sample. So the search spends roughly
## `2 x legal_actions` root samples -- 80 at the measured 40-legal board -- and the
## `sims` field reports that *measured* total rather than echoing this number. 32 is what
## the contract asks a caller to request; it is not a cap the LIGHT search can honour
## without a different search configuration on the FFI.
const DEFAULT_COACH_SIMS := 32

## Plies of principal variation requested for a live decision. CONTRACT 2.2 asks for
## 2-3; each ply is a full search, so 3 is the honest upper bound for the budget.
const COACH_LINE := 3

signal decision_ready(result: Dictionary)
signal decision_failed(errors: Array)
signal backend_changed(backend_kind: String)
signal mode_changed(mode: String)
signal locale_changed(code: String)

enum Mode { INTUITION, COACH }

var mode: String = "intuition"
var backend_kind: String = "mock"

var _native: Object = null
var _mock: RefCounted = null
var _locale: RefCounted = null
var _overlay: CanvasLayer = null
var _init_error: int = -1
var _init_reason: String = "overlay.backend.mock_reason.absent"
var _model_path: String = ""
var _critic_path: String = ""
var _threads: int = DEFAULT_THREADS

## Set by the bootstrap when it managed to load the GDExtension, so a `native`
## backend that then fails to resolve is reported as an installation problem
## rather than silently looking like a normal script-only run.
var native_expected: bool = false

## Last validated response. The overlay reads this; it never draws a raw native
## dictionary.
var last_result: Dictionary = {}
var last_kind: String = ""
var last_latency_ms: float = 0.0

## The most recent inputs, kept so Coach can rerun the same decision and so a
## language change can relabel without asking the backend again.
var _last_inputs: Dictionary = {}

## Live capture state. Kept on the node rather than in a separate driver so the
## poll cannot outlive the autoload that owns the backend.
var _capture_enabled: bool = false
var _capture_reason: String = "live capture has not been started"
var _capture_timer: Timer = null
var _last_signature: String = ""
var _last_sim_mask := PackedByteArray()
var _last_refusal_reason: String = ""
var _last_refusal_key: String = ""
var _capture_decisions: int = 0
var _capture_refusals: int = 0
var _saw_battle: bool = false
var _last_absence_ms: int = 0

## Long enough to be useful, short enough that a 40-second run still shows the
## transitions. Not a per-frame log: that is the whole point of the throttle.
const ABSENCE_LOG_INTERVAL_MS := 4000

## Diagnostics for the in-game run and for a bug report: the last observation the
## encoder produced and the last snapshot it came from. Never written to disk.
var last_capture_obs: PackedInt32Array = PackedInt32Array()
var last_capture_snapshot: PackedByteArray = PackedByteArray()


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	_mock = MockBackend.new()
	_locale = TutorLocale.new()
	var err: Error = _locale.load_tables()
	if err != OK:
		push_error("AstraTutor: locale tables failed to load (%s)" % error_string(err))
	_sync_locale()
	_resolve_native()
	var actions: RefCounted = TutorActions.new()
	actions.install_defaults()
	_connect_game_locale()
	_spawn_overlay()
	# A Timer rather than `_process`: the poll does real work (a capture plus a
	# forward pass is ~10-20 ms) and must not run on animation frames. It is
	# paused with the tree, which is what a paused game wants.
	_capture_timer = Timer.new()
	_capture_timer.name = "AstraTutorCapture"
	_capture_timer.wait_time = CAPTURE_INTERVAL
	_capture_timer.one_shot = false
	_capture_timer.autostart = false
	_capture_timer.process_mode = Node.PROCESS_MODE_ALWAYS
	add_child(_capture_timer)


## --- backend selection -------------------------------------------------------

func _resolve_native() -> void:
	_init_error = -1
	_native = null
	if Engine.has_singleton("AstraTutorNative"):
		_native = Engine.get_singleton("AstraTutorNative")
	elif ClassDB.class_exists("AstraTutorNative") and ClassDB.can_instantiate("AstraTutorNative"):
		_native = ClassDB.instantiate("AstraTutorNative")
	elif Engine.has_singleton("AstraTutor"):
		_native = Engine.get_singleton("AstraTutor")
	if _native != null and not _has_tutor_api(_native):
		push_warning("AstraTutor: object named like the native tutor lacks the tutor_* API; using mock")
		_native = null
	if _native == null:
		backend_kind = "mock"
		_init_reason = "overlay.backend.mock_reason.absent"
		if native_expected:
			push_warning("AstraTutor: the bootstrap loaded a GDExtension but no "
				+ "AstraTutorNative class/singleton resolved; check the .gdextension "
				+ "entry symbol and library path")
	else:
		backend_kind = "native"
		_init_reason = ""
	backend_changed.emit(backend_kind)


func _has_tutor_api(object: Object) -> bool:
	for method: String in ["tutor_init", "tutor_policy", "tutor_coach", "tutor_blunder"]:
		if not object.has_method(method):
			return false
	return true


## Explicit init, separate from `_ready`, because only the loader knows where the
## weights are. Returns the Godot Error code so a caller can report it.
func init_backend(policy_path: String, critic_path: String = "",
		threads: int = DEFAULT_THREADS) -> int:
	_model_path = policy_path
	_critic_path = critic_path
	_threads = maxi(1, threads)
	if _native == null:
		# The mock needs no weights and must never fail here, or the overlay would
		# be untestable without native code -- which is the whole point of it.
		return _mock.tutor_init(policy_path, _threads)
	var result: Variant = _native.call("tutor_init", policy_path, critic_path, _threads)
	var code: int = int(result) if typeof(result) == TYPE_INT else ERR_CANT_CREATE
	if code != OK:
		_init_error = code
		_init_reason = "overlay.backend.mock_reason.init_failed"
		push_warning("AstraTutor: native tutor_init failed (%s); falling back to mock"
			% error_string(code))
		_native = null
		backend_kind = "mock"
		backend_changed.emit(backend_kind)
		return code
	_init_reason = ""
	return OK


func is_mock() -> bool:
	return backend_kind == "mock"


func is_native() -> bool:
	return backend_kind == "native"


## The last native failure, as the backend described it. Empty when there has been
## none. Used by the benchmark and by the overlay's diagnostics row, so a user report
## can say what actually went wrong instead of "no model".
func get_init_detail() -> String:
	if _native == null or not _native.has_method("tutor_diagnostics"):
		return ""
	var diag: Variant = _native.call("tutor_diagnostics")
	if diag is Dictionary:
		return str((diag as Dictionary).get("last_detail", ""))
	return ""


func backend_label() -> String:
	if backend_kind == "native":
		return _locale.text("overlay.backend.native")
	if _init_reason.is_empty() or _init_reason == "overlay.backend.mock_reason.absent":
		return _locale.text("overlay.backend.mock")
	return "%s -- %s" % [_locale.text("overlay.backend.mock"), _locale.text(_init_reason)]


func get_init_error() -> int:
	return _init_error


func get_native() -> Object:
	return _native


## --- requests ----------------------------------------------------------------

## One Intuition decision. `obs`, `legal_bits` and `preview` are the contract's
## Bridge arguments. `labels` maps action id -> display label produced from game
## data; anything missing is formatted from the encoding by TutorLabel.
##
## `legal_bits` may be given in either the packed 74-byte form or the raw 592-byte
## form `observe()` writes; `TutorContract.pack_bits` normalises it, so the
## conversion lives in one tested place instead of at every call site.
##
## `description` is the live position dictionary the caller encoded, when there is
## one. It is stored, not used: Coach needs the *description* rather than a snapshot,
## because `restore` rejects a client-written board (see `request_coach`). Optional so
## every existing caller keeps working, and empty for a snapshot-only session.
func request_intuition(obs: PackedInt32Array, legal_bits: PackedByteArray,
		preview: PackedInt32Array, labels: Dictionary = {},
		description: Dictionary = {}) -> Dictionary:
	return _request("policy", obs, legal_bits, preview, labels, PackedByteArray(), 0,
		description)


## One Coach decision.
##
## Two search paths, chosen by what the caller has, because they are not
## interchangeable:
##
##   * `description` non-empty -> `tutor_coach_live`, which builds the campaign from
##     the position the game is in and searches it. This is the only path that works
##     in a running game: the game builds its encounter route with its own RNG, so its
##     boards are not the simulator's seed-derived route and `restore` -- correctly --
##     rejects every snapshot a client can write.
##   * otherwise `tutor_coach` on a restored snapshot, gated on `tutor_snapshot_ok()`.
##
## A refusal on either path degrades to a policy-only answer flagged
## `coach_unavailable`, which is the contract's documented behaviour rather than an
## error. `coach_unavailable` stays reachable for every genuine refusal; what it must
## not do is stand in for a working search, which is what it did when the live path
## handed `tutor_coach` an empty snapshot.
func request_coach(obs: PackedInt32Array, legal_bits: PackedByteArray,
		preview: PackedInt32Array, snapshot: PackedByteArray,
		sims: int, labels: Dictionary = {},
		description: Dictionary = {}) -> Dictionary:
	if _native == null:
		return _degraded_coach(obs, legal_bits, preview, labels)
	if not description.is_empty() and _native.has_method("tutor_coach_live"):
		return _request_coach_live(description, obs, legal_bits, preview, labels, sims)
	if _native.has_method("tutor_snapshot_ok") and not bool(_native.call("tutor_snapshot_ok")):
		return _degraded_coach(obs, legal_bits, preview, labels)
	var snap: Dictionary = _request("coach", obs, legal_bits, preview, labels, snapshot,
		sims, description)
	return _report_coach(snap, "snapshot")


## Coach on a live description.
##
## Apply the game's mask to the native policy and search before ranking. Keep
## validating the answer as a second check against a mismatched installation.
func _request_coach_live(description: Dictionary, obs: PackedInt32Array,
		legal_bits: PackedByteArray, preview: PackedInt32Array,
		labels: Dictionary, sims: int) -> Dictionary:
	var packed: Dictionary = Contract.pack_bits(legal_bits)
	var bits: PackedByteArray = packed["bits"] if packed["ok"] else PackedByteArray()
	if bits.size() != LEGAL_MASK_BYTES:
		return _fail(["error.bad_actions"])
	description = description.duplicate()
	description["root_mask"] = bits
	_last_inputs = {
		"obs": obs, "bits": bits, "preview": preview, "labels": labels,
		"snapshot": PackedByteArray(), "sims": sims, "description": description,
	}
	var started: int = Time.get_ticks_usec()
	var raw: Variant = _native.call("tutor_coach_live", description, COACH_LINE)
	last_latency_ms = (Time.get_ticks_usec() - started) / 1000.0
	if raw is Dictionary and bool((raw as Dictionary).get("stub", false)):
		return _fail(["error.stub_backend"])
	# A native refusal is a *degradation*, not a malformed response. `unavailable()`
	# carries `coach_unavailable: true`, `unavailable_reason` and no `actions` -- so
	# handing it to `validate_coach` hits the degraded branch, which re-validates it as a
	# policy result and rejects it as `error.bad_actions`. That is how a real refusal
	# ("no simulator", "not a battle") was being reported as a schema bug and the
	# documented `coach_unavailable` path became unreachable. The contract says degrade to
	# the policy answer with that flag, so that is what happens here.
	if raw is Dictionary and bool((raw as Dictionary).get("coach_unavailable", false)):
		return _degraded_coach(obs, legal_bits, preview, labels,
			str((raw as Dictionary).get("unavailable_reason", "")))
	var checked: Dictionary = Contract.validate_coach(raw)
	if not checked["ok"]:
		return _fail(checked["errors"])
	var data: Dictionary = checked["data"]
	if not Contract.actions_are_legal(data["actions"], bits):
		return _degraded_coach(obs, bits, preview, labels, "Coach target not reachable in game")
	for entry: Dictionary in data.get("actions", []):
		if str(entry.get("label", "")).is_empty():
			entry["label"] = TutorLabel.action_label(int(entry["action"]), _locale, labels)
	for step: Dictionary in data.get("pv", []):
		if str(step.get("label", "")).is_empty():
			step["label"] = TutorLabel.action_label(int(step["action"]), _locale, labels)
	_finish(data)
	return _report_coach({"ok": true, "errors": [], "data": data}, "live")


## One line per Coach attempt, on the same surface as the Intuition decision lines.
##
## Both outcomes are printed, and with different words: a search that ran and a search
## that refused look identical in `last_result` (`kind` is `coach` vs
## `coach_unavailable`, but a log reader should not have to know the schema). Refusals
## name the backend's reason, because "no snapshot supplied" and "not a mid-battle
## decision" call for different fixes.
func _report_coach(result: Dictionary, path: String) -> Dictionary:
	if not bool(result.get("ok", false)):
		print("[AstraTutor] coach refused (%s): %s" % [path, str(result.get("errors", []))])
		return result
	var data: Dictionary = result.get("data", {})
	var kind: String = str(data.get("kind", ""))
	var rows: PackedStringArray = []
	for entry: Dictionary in (data.get("actions", []) as Array):
		rows.append("%d:visits=%.3f,q=%s,prob=%.3f" % [
			int(entry["action"]), float(entry.get("visits", 0.0)),
			"null" if entry.get("q") == null else "%.3f" % float(entry["q"]),
			float(entry.get("prob", 0.0))])
	var line: PackedStringArray = []
	for step: Dictionary in (data.get("pv", []) as Array):
		line.append(str(int(step["action"])))
	# `sims` is the contract's field and is the search's *root sample total*, not the
	# budget the caller asked for. With `SearchConfig::LIGHT` every legal root action is
	# sampled twice, so the total is 2 x legal and can be much larger than 32; printing
	# both stops that from reading as "the budget was ignored".
	print("[AstraTutor] coach %s  path=%s  root_samples=%d (budget asked %d)  pv=[%s]  %0.1f ms  top3=[%s]"
		% [kind, path, int(data.get("sims", 0)), _requested_coach_sims(),
			", ".join(line), float(data.get("latency_ms", 0.0)), "; ".join(rows)])
	if kind != "coach":
		# The degraded answer is the policy's, so the reason for it is the only thing
		# that says why no search happened. Printed separately and once per attempt:
		# it is the difference between "Coach is not wired" and "this screen has no
		# battle to search".
		print("[AstraTutor] coach unavailable: %s"
			% str(data.get("unavailable_reason", "no reason reported")))
	# Whether the overlay painted it. A Coach answer computed and not drawn is not a
	# Coach answer, and the two failure modes are identical from outside the process --
	# the same reason the Intuition path prints this.
	if _overlay != null and is_instance_valid(_overlay):
		print("[AstraTutor] coach drew %d rings, %d labels"
			% [int(_overlay.get("marks_drawn")), int(_overlay.get("labels_drawn"))])
	return result


func request_blunder(snapshot_before: PackedByteArray, action: int,
		sims: int, legal_bits: PackedByteArray, labels: Dictionary = {}) -> Dictionary:
	if _native != null:
		var raw: Variant = _native.call("tutor_blunder", snapshot_before, action, sims)
		return _validate_and_finish("blunder", raw, _bits_or_empty(legal_bits))
	var mocked: Dictionary = _mock.tutor_blunder(action, legal_bits, labels)
	var checked: Dictionary = Contract.validate_blunder({
		"chosen": mocked["chosen"], "best": mocked["best"],
		"delta_q": mocked["delta_q"], "severity": mocked["severity"],
		"pv": mocked["pv"],
	})
	if not checked["ok"]:
		return _fail(checked["errors"])
	var data: Dictionary = checked["data"]
	data["coach_unavailable"] = true
	_finish(data)
	return {"ok": true, "errors": [], "data": data}


func _bits_or_empty(legal_bits: PackedByteArray) -> PackedByteArray:
	var packed: Dictionary = Contract.pack_bits(legal_bits)
	return packed["bits"] if packed["ok"] else PackedByteArray()


func _degraded_coach(obs: PackedInt32Array, legal_bits: PackedByteArray,
		preview: PackedInt32Array, labels: Dictionary,
		reason: String = "") -> Dictionary:
	# The description is carried through the policy request so `_last_inputs` keeps it.
	# Without that, one refusal -- a transient forward pass, a simulator not yet
	# loaded -- would erase the only input the live search can use on this board, and
	# every later F7 would refuse for the same reason: sticky, and invisible.
	var description: Dictionary = {}
	if _last_inputs.get("description") is Dictionary:
		description = _last_inputs["description"]
	var policy: Dictionary = _request("policy", obs, legal_bits, preview, labels,
		PackedByteArray(), 0, description)
	if not policy.get("ok", false):
		return policy
	var data: Dictionary = (policy["data"] as Dictionary).duplicate(true)
	data["kind"] = "coach_unavailable"
	data["coach_unavailable"] = true
	data["sims"] = 0
	data["pv"] = []
	data["unavailable_reason"] = reason if not reason.is_empty() else _coach_refusal_reason()
	for entry: Dictionary in data["actions"]:
		entry["visits"] = 0.0
		entry["q"] = null
		entry["unsearched"] = true
	_finish(data)
	return _report_coach({"ok": true, "errors": [], "data": data}, "degraded")


## Why the degraded path was taken, in the terms the causes deserve: a missing backend
## and a missing simulator are installation problems, not game states.
func _coach_refusal_reason() -> String:
	if _native == null:
		return "no native backend, so nothing can be searched"
	if _native.has_method("tutor_snapshot_ok") and not bool(_native.call("tutor_snapshot_ok")):
		return "no simulator library loaded, so a live position cannot be searched"
	return "no live description and no restorable snapshot, so there is nothing to search"


## The budget the last Coach request asked for, so a log reader can compare it with the
## root samples the search actually spent and see that they are different quantities.
##
## `0` is what the Intuition request stores (`sims` is meaningless there), and a Coach
## request that inherits it through `rerun_as_coach` would print "budget asked 0", which
## reads like a bug rather than "the caller did not choose a budget". Falling back to the
## contract default says what happened.
func _requested_coach_sims() -> int:
	var sims: Variant = _last_inputs.get("sims", DEFAULT_COACH_SIMS)
	var value: int = int(sims) if sims != null else 0
	return value if value > 0 else DEFAULT_COACH_SIMS


func _request(which: String, obs: PackedInt32Array, legal_bits: PackedByteArray,
		preview: PackedInt32Array, labels: Dictionary,
		snapshot: PackedByteArray = PackedByteArray(), sims: int = 0,
		description: Dictionary = {}) -> Dictionary:
	var packed: Dictionary = Contract.pack_bits(legal_bits)
	if not packed["ok"]:
		return _fail(["error.bad_actions"])
	var bits: PackedByteArray = packed["bits"]
	_last_inputs = {
		"obs": obs, "bits": bits, "preview": preview, "labels": labels,
		"snapshot": snapshot, "sims": sims, "description": description,
	}
	var started: int = Time.get_ticks_usec()
	var raw: Variant
	if _native == null:
		raw = _mock.tutor_coach(bits, labels) if which.begins_with("coach") \
			else _mock.tutor_policy(bits, labels)
	elif which == "coach":
		raw = _native.call("tutor_coach", obs, bits, preview, snapshot, sims)
	else:
		raw = _native.call("tutor_policy", obs, bits, preview)
	last_latency_ms = (Time.get_ticks_usec() - started) / 1000.0
	return _validate_and_finish(which, raw, bits)


func _validate_and_finish(which: String, raw: Variant, legal_bits: PackedByteArray) -> Dictionary:
	if raw is Dictionary and bool((raw as Dictionary).get("stub", false)):
		# A stub response is a well-formed description of "no inference". Accepting
		# it would paint stub numbers on the board; refusing it tells the player the
		# truth, which is that the native bridge is live but has no model behind it.
		return _fail(["error.stub_backend"])
	var checked: Dictionary
	match which:
		"coach":
			checked = Contract.validate_coach(raw)
		"blunder":
			checked = Contract.validate_blunder(raw)
		_:
			checked = Contract.validate_policy(raw)
	if not checked["ok"]:
		return _fail(checked["errors"])
	var data: Dictionary = checked["data"]
	if legal_bits.size() == LEGAL_MASK_BYTES \
			and not Contract.actions_are_legal(data.get("actions", []), legal_bits):
		# A response naming an illegal action is unusable: drawing it would point the
		# player at a move the game will reject.
		return _fail(["error.illegal_action"])
	var labels: Dictionary = _last_inputs.get("labels", {})
	if which == "policy" and labels.has("reward_id"):
		data["reward_id"] = labels.reward_id
	if which == "policy" and labels.has("draft_id"):
		data["reward_id"] = labels.draft_id
		data["draft_controls"] = labels.draft_controls
	for entry: Dictionary in data.get("actions", []):
		if labels.has("draft_id"):
			entry["label"] = labels["draft:%d" % entry.action]
		elif str(entry.get("label", "")).is_empty():
			entry["label"] = TutorLabel.action_label(int(entry["action"]), _locale, labels)
	# The principal variation carries the same contract as an action row: an empty label
	# means "fill it from game data", and the strip draws whatever is here.
	for step: Dictionary in data.get("pv", []):
		if str(step.get("label", "")).is_empty():
			step["label"] = TutorLabel.action_label(int(step["action"]), _locale, labels)
	_finish(data)
	return {"ok": true, "errors": [], "data": data}


func _finish(data: Dictionary) -> void:
	data["backend"] = backend_kind
	data["mode"] = "intuition" if data.has("reward_id") else mode
	last_result = data
	last_kind = str(data.get("kind", ""))
	decision_ready.emit(data)


func _fail(errors: Array) -> Dictionary:
	push_warning("AstraTutor: response rejected: %s" % str(errors))
	decision_failed.emit(errors)
	return {"ok": false, "errors": errors, "data": {}}


## --- overlay ---------------------------------------------------------------

func _spawn_overlay() -> void:
	_overlay = TutorOverlay.new()
	_overlay.name = "AstraTutorOverlay"
	get_tree().root.add_child.call_deferred(_overlay)
	await get_tree().process_frame
	if is_instance_valid(_overlay):
		_overlay.bind(self)


func get_overlay() -> CanvasLayer:
	return _overlay


## --- live capture ------------------------------------------------------------

## How often the capture runs. One decision per poll at most, and a decision only
## when the board has actually changed, so an idle battle costs nothing.
const CAPTURE_INTERVAL := 0.35

## Set the whole live-capture path in motion. Called by the bootstrap once the
## backend is initialised, because only the loader knows the simulator's path.
##
## Why this is a poll and not a hook: the game exposes no "a decision is ready"
## signal. `BattleState_Idle` is not an observable state, the event bus fires
## `event_processed_responses` for every skill/turn event, and `Battle.turn_number`
## changes long before the player can act. Polling the *signature* of the position
## (turn, unit healths, recipe) is the only thing that is true in both cases: it
## fires once per distinct decision and not on animation frames.
func start_live_capture(simulator_path: String, model_path: String, critic_path: String = "") -> bool:
	if _native == null:
		_capture_reason = "no native backend; the overlay stays on the labelled mock"
		return false
	if not _native.has_method("tutor_load_simulator"):
		_capture_reason = "the native backend has no tutor_load_simulator"
		return false
	var rc: int = int(_native.call("tutor_load_simulator", simulator_path))
	if rc != 0:
		_capture_reason = "simulator did not load: %s" % simulate_failure(rc)
		push_warning("AstraTutor: %s" % _capture_reason)
		return false
	if not _native.has_method("tutor_observe"):
		_capture_reason = "the native backend has no tutor_observe"
		return false
	# The weights are loaded through the same call the benchmark uses, so the
	# overlay and the benchmark cannot disagree about which graph is live.
	var init: int = init_backend(model_path, critic_path)
	if init != OK:
		_capture_reason = "tutor_init failed (%s)" % error_string(init)
		return false
	_capture_enabled = true
	_capture_reason = ""
	if not _capture_timer.timeout.is_connected(_poll_capture):
		_capture_timer.timeout.connect(_poll_capture)
	if not _capture_timer.is_stopped():
		return true
	_capture_timer.start(CAPTURE_INTERVAL)
	# Printed here, not left implicit: this is the one line that distinguishes
	# "started and polling" from "started but the timer never ran", which two
	# earlier versions of this file made indistinguishable in a log.
	print("[AstraTutor] capture poll running every %.2fs (state_ok=%s, timer=%s)"
		% [CAPTURE_INTERVAL, str(_native.call("tutor_state_ok")),
			"stopped=" + str(_capture_timer.is_stopped())])
	return true


func stop_live_capture() -> void:
	_capture_enabled = false
	_capture_timer.stop()


func is_capturing() -> bool:
	return _capture_enabled and backend_kind == "native"


## Why live capture is not running, as a translated key or a backend detail.
func get_capture_reason() -> String:
	return _capture_reason


## One poll: capture the live board, and if it is a *new* decision, ask for a hint.
##
## Every step is guarded. A capture that refuses is a normal state (no battle, an
## intermission, a unit on a tile the encoding does not know), so it is counted and
## reported rather than logged on every frame. A native failure degrades to the mock
## response the overlay already knows how to label.
func _poll_capture() -> void:
	if not _capture_enabled or _native == null:
		return
	if _native.has_method("tutor_state_ok") and not bool(_native.call("tutor_state_ok")):
		return
	var tree: SceneTree = get_tree()
	if tree == null or tree.root == null:
		return
	var battle_scene: Node = TutorCapture.find_battle_scene(tree.root)
	TutorReward.watch_victory(battle_scene)
	if battle_scene == null:
		var draft := TutorDraft.capture(tree)
		if not draft.is_empty():
			_poll_draft(draft)
			return
	if battle_scene == null or not TutorCapture.is_capturable(battle_scene):
		var reward := TutorReward.visible_screen(battle_scene)
		if reward != null:
			_poll_reward(battle_scene, reward)
			return
		_clear_live_hint()
		# A heartbeat that says *why* there is no hint, at most once every few
		# seconds. Without it "no advice yet" and "the poll is dead" look identical
		# in a log, which is exactly the ambiguity this mod exists to remove.
		_report_absence(tree.root)
		return
	if TutorCapture.decision_pending(battle_scene):
		return
	if not _saw_battle:
		# Says the mod found a live battle, which is otherwise indistinguishable
		# from "the poll never ran" in a log.
		_saw_battle = true
		print("[AstraTutor] live battle found; capturing positions")
	# A live description, not a snapshot: `restore` recomputes the encounter route
	# from the campaign seed and rejects any board that route does not select, and a
	# running game's boards are legitimately not on it. `describe` builds the position
	# dictionary the native live encoder takes, which reports the live scenario in
	# obs[3] rather than substituting the seed's.
	var captured: RefCounted = TutorCapture.describe(battle_scene)
	if not captured.ok:
		_clear_live_hint()
		_capture_refusals += 1
		_capture_reason = captured.reason
		# Reported once per distinct reason rather than per poll: a battle spends most
		# of its time in states the encoding legitimately cannot capture, and a line
		# every 350 ms would bury the one that matters.
		if captured.reason != _last_refusal_reason:
			_last_refusal_reason = captured.reason
			print("[AstraTutor] capture skipped: %s" % captured.reason)
		return
	var description: Dictionary = (captured.description as Dictionary).duplicate(true)
	description["waves"] = TutorWaves.capture(battle_scene)
	if description.waves.is_empty():
		_clear_live_hint()
		_report_refusal("waves", "unsupported minion composition")
		return
	if not captured.script_errors.is_empty():
		_report_refusal("partial capture", "; ".join(captured.script_errors))
	# The run-level fields the encoder needs and the battle does not hold.
	var run: Dictionary = _run_context(battle_scene)
	for key: String in run:
		if key in ["action_count", "last_scroll_code", "party_level", "scroll_codes"] and description.has(key):
			continue
		description[key] = run[key]
	var signature: String = _signature_of_description(description)
	# UI availability can change independently of the board (e.g. end turn).
	# Recheck the original mask so previously filtered actions can return.
	if signature == _last_signature and not _last_sim_mask.is_empty() \
			and _reachable_mask(battle_scene, _last_sim_mask) == _last_inputs.get("bits"):
		return
	_clear_live_hint()
	if not _native.has_method("tutor_observe_live"):
		_capture_refusals += 1
		_capture_reason = "the native backend has no tutor_observe_live"
		_report_refusal("encode", _capture_reason)
		return
	var observed: Variant = _native.call("tutor_observe_live", description)
	if not (observed is Dictionary) or not bool((observed as Dictionary).get("ok", false)):
		_capture_refusals += 1
		_capture_reason = str((observed as Dictionary).get("detail", "unknown")) if observed is Dictionary else "tutor_observe_live returned a non-dictionary"
		_report_refusal("encode", "%s | %s" % [_capture_reason, _describe(description)])
		return
	var data: Dictionary = observed
	if not bool(data.get("preview_ok", true)):
		# A decision with no preview would rank on the policy's priors alone. The
		# answer is still real, so it is used, but the fact is reported: a caller
		# debugging "why does the hint look flat" needs it.
		_report_refusal("preview", "no previews for this position (the encoder answered without them)")
	var labels := _labels_for(battle_scene)
	var sim_mask: PackedByteArray = data["legal_bits"]
	data["legal_bits"] = _reachable_mask(battle_scene, sim_mask)
	var result: Dictionary
	if mode == "coach":
		result = request_coach(data["obs"], data["legal_bits"], data["preview"],
			PackedByteArray(), DEFAULT_COACH_SIMS, labels, description)
	else:
		result = request_intuition(data["obs"], data["legal_bits"], data["preview"], labels, description)
	if not bool(result.get("ok", false)):
		_capture_refusals += 1
		_capture_reason = "%s rejected the response: %s" % [mode, str(result.get("errors", []))]
		_report_refusal("inference", _capture_reason)
		return
	# Only a *successful* decision advances the signature: a transient failure must be
	# retried on the next poll, not silently skipped for the rest of the turn.
	_last_signature = signature
	_last_sim_mask = sim_mask
	_capture_decisions += 1
	_capture_reason = ""
	_last_refusal_reason = ""
	last_capture_obs = data["obs"]
	# One line per decision. This is the evidence that the overlay is showing a
	# real hint: the observation came from the simulator's encoder, the position
	# came from the live board, and the probabilities came from the graph.
	# `result["data"]`, not `data`: the former is the validated policy response and the
	# latter is the encoder's output, which has no `actions` at all. Reading the wrong
	# one produced an empty Top-3 line beside a perfectly good decision.
	var response: Dictionary = result.get("data", {})
	var top: PackedStringArray = []
	for entry: Dictionary in (response.get("actions", []) as Array):
		top.append("%d:%.3f" % [int(entry["action"]), float(entry.get("prob", 0.0))])
	# The legal count is part of the evidence: a decision with zero legal actions
	# encodes fine and produces an empty Top-3, and that looks like a model failure in
	# a log that does not say which it was.
	var bits: PackedByteArray = data.get("legal_bits", PackedByteArray())
	var legal: int = 0
	for action in 592:
		if bits[action >> 3] & (1 << (7 - (action & 7))) != 0:
			legal += 1
	print("[AstraTutor] decision #%d  %s  scenario=%d turn=%d units=%d legal=%d  top3=[%s]  %0.1f ms"
		% [_capture_decisions, backend_kind, int(description.get("scenario", -1)), int(description.get("turn", 0)),
			(description.get("units", []) as Array).size(), legal,
			", ".join(top), float(response.get("latency_ms", 0.0))])
	# And what the overlay actually drew: a hint that is computed but not painted is
	# not a hint, and the two failure modes look identical from the outside.
	if _overlay != null and is_instance_valid(_overlay):
		print("[AstraTutor] drew %d rings, %d labels" % [
			int(_overlay.get("marks_drawn")), int(_overlay.get("labels_drawn"))])


func _poll_draft(draft: Dictionary) -> void:
	if _last_signature == draft.signature:
		return
	_clear_live_hint()
	var preview := PackedInt32Array()
	preview.resize(PREVIEW_ROWS * PREVIEW_DIM)
	draft.labels["draft_controls"] = draft.controls
	var result := request_intuition(draft.obs, draft.mask, preview, draft.labels)
	if not result.ok:
		_last_inputs = {}
		return
	_last_signature = draft.signature
	last_capture_obs = draft.obs
	_capture_decisions += 1
	print("[AstraTutor] draft: Intuition legal=%d top=%s" % [draft.mask.count(1), result.data.actions])


## Filter the simulator mask without touching the skills selected by the player.
static func _reachable_mask(scene: Node, bits: PackedByteArray) -> PackedByteArray:
	var ctx: Object = scene.get("context")
	var team := TutorCapture.live_team(ctx.get("units"))
	var checked := bits.duplicate()
	var state: Variant = TutorCapture.invoke(scene.get("state_machine"), "_get_current_state")
	if TutorCapture.read_prop(state, "_is_next_turn_available") == false:
		checked[0] &= 0x7f
	for action in range(1, Contract.ACTION_SPACE):
		if not Contract.bit_is_set(bits, action):
			continue
		var allowed := false
		if action >= 216 and action < 220:
			allowed = TutorCapture.can_cast_scroll(ctx, action - 216)
		elif action <= 93 or action >= 220:
			var actor: Object = team[TutorLabel.actor_slot(action)]
			var coords := TutorLabel.anchor_tile(action)
			if action >= 220:
				allowed = TutorCapture.can_cast_summon(ctx, actor, ((action - 220) / 31) % 4, coords)
			else:
				allowed = not TutorCapture.basic_used(actor) and not TutorCapture.shift_path(ctx, actor, coords).is_empty()
		if not allowed:
			checked[action >> 3] &= ~(1 << (7 - (action & 7)))
	return checked


func _poll_reward(scene: Node, screen: Control) -> void:
	var run: Variant = read_prop(get_tree().root.get_node_or_null(^"Player"), "run_state")
	var offer := TutorReward.capture(screen, read_prop(run, "inventory"))
	if offer.is_empty():
		_clear_live_hint()
		_report_refusal("reward", "incompatible inventory, offer or controls")
		return
	var obs := TutorReward.observation(scene, run, offer.tail, OBS_SIZE)
	if obs.size() != OBS_SIZE:
		_clear_live_hint()
		_report_refusal("reward", "missing camp board or completed encounter")
		return
	# The hub is reused, and a partial replacement changes only the legal
	# subset. Include the actual controls' labels for in-place locale changes.
	var signature := "reward:%s:%s:%s:%s" % [obs, Contract.pack_bits(offer.mask).bits.hex_encode(),
		offer.labels, _locale.get_locale()]
	if signature == _last_signature:
		return
	_clear_live_hint()
	var preview := PackedInt32Array()
	preview.resize(PREVIEW_ROWS * PREVIEW_DIM)
	var result := request_intuition(obs, offer.mask, preview, offer.labels)
	if not result.ok:
		_last_inputs = {}
		return
	_last_signature = signature
	last_capture_obs = obs
	_capture_decisions += 1
	_capture_reason = ""
	_last_refusal_reason = ""
	print("[AstraTutor] camp %s: Intuition legal=%d top=%s" % [screen.name, offer.mask.count(1), result.data.actions])


## A cheap, throttled description of why there is no hint right now.
func _report_absence(root: Node) -> void:
	var now: int = Time.get_ticks_msec()
	if now - _last_absence_ms < ABSENCE_LOG_INTERVAL_MS:
		return
	_last_absence_ms = now
	var screen: String = "no_state_machine"
	var state_machine: Node = TutorCapture.find_state_machine(root)
	if state_machine != null:
		var current: Variant = read_prop(state_machine, "_current_state")
		if current != null:
			screen = _state_name(int(current))
	var battle_scene: Node = TutorCapture.find_battle_scene(root)
	if battle_scene == null:
		print("[AstraTutor] waiting: screen=%s, no BattleScene in the tree" % screen)
		return
	var context: Variant = battle_scene.get("context")
	if context == null:
		print("[AstraTutor] waiting: screen=%s, BattleScene has no context yet" % screen)
		return
	var battle: Variant = read_prop(context, "battle")
	var running: Variant = null
	if battle != null and (battle as Object).has_method("is_running"):
		running = (battle as Object).call("is_running")
	print("[AstraTutor] waiting: screen=%s, battle present, running=%s" % [screen, str(running)])


## `GameState.StateId` names, in declaration order
## (`src/game_state/GameState.gd:3`). Used only for the log line above, and spelled
## out because an off-by-one here would misreport which screen is waiting -- which
## is exactly what a first version of this file did by omitting MAP_EDITOR.
static func _state_name(value: int) -> String:
	const NAMES: Array[String] = [
		"MAIN_MENU", "MAP_EDITOR", "SCENARIO_EDITOR", "RUN_BUILDER",
		"CHAMPION_SHOWCASE", "SELECTING_DIFFICULTY", "SELECTING_TEAM_MEMBERS",
		"PLANNING_PRE_BATTLE", "FIGHTING_BATTLE", "END_MENU",
	]
	return NAMES[value] if value >= 0 and value < NAMES.size() else "UNKNOWN(%d)" % value


## A one-line description of a position dictionary, for a failure report.
static func _describe(description: Dictionary) -> String:
	var kinds: PackedStringArray = []
	for record: Dictionary in (description.get("units", []) as Array):
		kinds.append("%d@%d=%d/%d" % [int(record["job"]), int(record["tile"]),
			int(record["health"]), int(record["max_health"])])
	return "scenario=%d turn=%d blocked=0x%X units=[%s]" % [
		int(description.get("scenario", -1)), int(description.get("turn", 0)),
		int(description.get("blocked", 0)), ", ".join(kinds)]


## A cheap, stable description of a position. Two polls with the same signature cannot
## produce a different decision, so the model is not asked twice.
##
## Built from the description dictionary rather than a `LiveBattle`, because the
## description is what is encoded: any field that could change obs must be in the key,
## and a field that is not in the key but is in the description would make two
## different positions look identical.
static func _signature_of_description(description: Dictionary) -> String:
	return var_to_str(description)


## Report a capture failure once per distinct (stage, message).
##
## Once per distinct message, not per poll: a battle retries every 350 ms, and the
## same failure fifty times is noise that hides the next one. A *new* failure is
## always printed, which is what makes a broken deployment diagnosable from the log
## alone -- the property this mod is for.
func _report_refusal(stage: String, message: String) -> void:
	var key: String = "%s: %s" % [stage, message]
	if key == _last_refusal_key:
		return
	_last_refusal_key = key
	print("[AstraTutor] capture failed at %s: %s" % [stage, message])


## Campaign-level fields for the snapshot, read from the game's run state.
##
## Every read is optional: a missing run state means the numeric core can still be
## written (the encoder does not read these), and the fields that *must* be right
## for a decision -- scenario, units, party roster -- come from the battle itself.
func _run_context(battle_scene: Node) -> Dictionary:
	var tree: SceneTree = get_tree()
	var player: Node = tree.root.get_node_or_null(^"Player") if tree != null and tree.root != null else null
	var run_state: Variant = null
	if player != null:
		run_state = player.get("run_state")
	var context: Dictionary = {
		"seed": 0,
		"random_roster": false,
		"encounter": 0,
		"xp": 0,
		"battle_rng": 0,
		"battle_rng_global": 0,
		"action_count": 0,
		"last_scroll_code": 0,
		"equipped_upgrades": 0,
		"party_level": 1,
		"party_jobs": [],
		"leader": 0,
		"party_rng": 0,
		"scroll_codes": [],
		"scroll_ids_by_slot": {},
		"camp_level": 0,
		"drafted_level": 0,
	}
	if run_state == null:
		# Without a run state the roster still exists on the battle (the champions
		# were created from it), so the party half is filled from live units.
		context["party_jobs"] = _jobs_from_battle(battle_scene)
		return context

	var rng: Variant = read_prop(run_state, "rng")
	if rng != null:
		var global_seed: Variant = read_prop(rng, "global_seed")
		context["seed"] = int(global_seed) if global_seed != null else 0
		context["party_rng"] = _rng_state(read_prop(rng, "world"))
		context["battle_rng"] = _rng_state(read_prop(rng, "battle"))
		context["battle_rng_global"] = _rng_state(read_prop(rng, "world"))
	context["encounter"] = _encounter_index(run_state)
	var xp: Variant = read_prop(run_state, "exp_total")
	context["xp"] = int(xp) if xp != null else 0
	context["party_jobs"] = _jobs_from_inventory(read_prop(run_state, "inventory"))
	if (context["party_jobs"] as Array).is_empty():
		context["party_jobs"] = _jobs_from_battle(battle_scene)
	var leader := int(read_prop_or_default(read_prop(run_state, "inventory"), "leader_index", -1))
	if leader >= 0 and leader < context["party_jobs"].size():
		var index := TutorCapture.champion_index(context["party_jobs"][leader])
		if index >= 0:
			context["leader"] = TutorCapture.CHAMPION_ROLE[index]
	context["camp_level"] = int(read_prop_or_default(run_state, "level_index", 0))
	var spell_cache: Variant = read_prop(run_state, "inventory")
	if spell_cache != null:
		var spells: Variant = read_prop(spell_cache, "spells")
		if spells is Array:
			# The Rust bridge expects Array<Variant>, not a typed Array[int].
			var codes: Array = [0, 0, 0, 0]
			var ids: Dictionary = {}
			for slot in mini(4, (spells as Array).size()):
				var spell: Variant = (spells as Array)[slot]
				if spell == null:
					continue
				var data: Variant = read_prop(spell, "spell_data")
				if data == null:
					data = read_prop(spell, "data")
				var id: String = str(read_prop_or_default(data, "id", "")) if data != null else ""
				if id.is_empty():
					continue
				ids[slot] = id
				codes[slot] = maxi(0, TutorReward.scroll_code(id))
			context["scroll_codes"] = codes
			context["scroll_ids_by_slot"] = ids
	return context


func _jobs_from_battle(battle_scene: Node) -> Array:
	var context: Variant = battle_scene.get("context") if battle_scene != null else null
	var units: Variant = read_prop(context, "units")
	if units == null or not (units as Object).has_method("get_team_units"):
		return []
	var team: Variant = (units as Object).call("get_team_units", 0, false)
	var jobs: Array = []
	if team is Array:
		for unit: Variant in team:
			var job: Variant = read_prop(unit, "job")
			jobs.append(str(read_prop_or_default(job, "id", "")))
	return jobs


func _jobs_from_inventory(inventory: Variant) -> Array:
	if inventory == null:
		return []
	var members: Variant = read_prop(inventory, "team_members")
	var jobs: Array = []
	if members is Array:
		for member: Variant in members:
			var job: Variant = read_prop(member, "job")
			jobs.append(str(read_prop_or_default(job, "id", "")))
	return jobs


## `region * 3 + encounter` is the simulator's encounter index (SNAPSHOT.md 7).
func _encounter_index(run_state: Variant) -> int:
	var graph_index: int = int(read_prop_or_default(run_state, "graph_index", 0))
	var graph: Variant = read_prop(run_state, "current_graph")
	var node_index: int = 0
	if graph != null and (graph as Object).has_method("get_completed_count"):
		node_index = int((graph as Object).call("get_completed_count"))
	return graph_index * 3 + node_index


func _rng_state(generator: Variant) -> int:
	if generator == null:
		return 0
	var state: Variant = read_prop(generator, "state")
	return int(state) if state != null else 0


func _clear_live_hint() -> void:
	if _last_signature.is_empty():
		return
	_last_signature = ""
	_last_sim_mask = PackedByteArray()
	_last_inputs = {}
	last_result = {}
	if is_instance_valid(_overlay):
		_overlay.clear_hint()


func _labels_for(battle_scene: Node) -> Dictionary:
	var units: Object = read_prop(battle_scene.get("context"), "units")
	var player := get_tree().root.get_node_or_null(^"Player")
	var inventory: Variant = read_prop(read_prop(player, "run_state"), "inventory")
	var spells: Array = read_prop_or_default(inventory, "spells", [])
	return TutorLabel.live_names(TutorCapture.live_team(units), spells)


static func read_prop(object: Variant, property: String) -> Variant:
	if object == null:
		return null
	return (object as Object).get(property)


static func read_prop_or_default(object: Variant, property: String, fallback: Variant) -> Variant:
	var value: Variant = read_prop(object, property)
	return fallback if value == null else value


static func simulate_failure(code: int) -> String:
	return "error %d" % code


## --- mode, locale, hotkeys ---------------------------------------------------

func set_mode(new_mode: String) -> void:
	var wanted: String = new_mode.to_lower()
	if wanted != "intuition" and wanted != "coach":
		return
	if wanted == mode:
		return
	if _live_input_locked():
		return
	mode = wanted
	mode_changed.emit(mode)
	if wanted == "coach":
		rerun_as_coach()
	elif not _last_signature.is_empty():
		_clear_live_hint()
		_poll_capture()


func _live_input_locked() -> bool:
	if last_result.has("reward_id"):
		return true
	if not _capture_enabled or not is_inside_tree():
		return false
	var scene := TutorCapture.find_battle_scene(get_tree().root)
	return scene != null and TutorCapture.decision_pending(scene)


## F7 / Coach on the last decision. Uses the stored inputs, so it can only run once
## a decision exists: coaching a position that has already moved would report a
## result for the wrong board.
##
## The stored description is what makes this a real search rather than a refusal. The
## live capture has no snapshot to give (`restore` rejects a client-written board), so
## without the description Coach was handed an empty `PackedByteArray()` and answered
## "no snapshot supplied" -- a dead feature that looked like a missing artifact.
func rerun_as_coach() -> Dictionary:
	if _last_inputs.is_empty() or _live_input_locked():
		return {"ok": false, "errors": ["error.no_decision"], "data": {}}
	return request_coach(
		_last_inputs["obs"], _last_inputs["bits"], _last_inputs["preview"],
		_last_inputs.get("snapshot", PackedByteArray()),
		int(_last_inputs.get("sims", DEFAULT_COACH_SIMS)),
		_last_inputs.get("labels", {}),
		_last_inputs.get("description", {}))


func has_decision() -> bool:
	return not _last_inputs.is_empty()


func cycle_mode() -> String:
	set_mode("coach" if mode == "intuition" else "intuition")
	return mode


func mode_label() -> String:
	return _locale.text("overlay.mode.%s" % mode)


## Read the locale the game already resolved.
##
## `PlayerPreferences.locale` is the documented source (recovered
## src/player_data/PlayerPreferences.gd) and is the *first* choice, but it is a
## getter over `user://preferences.cfg` and is empty on a first run. So the order is:
##   1. `PlayerPreferences.locale`
##   2. `TranslationServer.get_locale()` -- what the game has actually applied
##   3. `OS.get_locale()` -- the player's OS language
## Step 3 matters: on a fresh install the game itself falls back to the OS locale
## (RootScene.gd does exactly this), so without it the overlay would show English
## while the game shows the player's language.
func _sync_locale() -> void:
	var requested: String = ""
	var prefs: Object = _game_preferences()
	if prefs != null and "locale" in prefs:
		requested = str(prefs.get("locale"))
	if requested.is_empty():
		requested = TranslationServer.get_locale()
	if requested.is_empty() or not _locale.has_locale(requested):
		var os_locale: String = OS.get_locale()
		if _locale.has_locale(os_locale):
			requested = os_locale
	var code: String = _locale.set_locale(requested)
	locale_changed.emit(code)


## `PlayerPreferences` is an autoload in the game, so it is reached through the
## scene tree rather than `Engine.get_singleton`: autoloads are nodes, not engine
## singletons. Returns null when the mod runs outside the game, which is the normal
## case for the headless test.
func _game_preferences() -> Object:
	if not is_inside_tree():
		return null
	var tree: SceneTree = get_tree()
	if tree == null or tree.root == null:
		return null
	return tree.root.get_node_or_null(^"PlayerPreferences")


func _connect_game_locale() -> void:
	var prefs: Object = _game_preferences()
	if prefs == null:
		return
	if prefs.has_signal("locale_changed") \
			and not prefs.locale_changed.is_connected(_on_game_locale_changed):
		prefs.locale_changed.connect(_on_game_locale_changed)


func _on_game_locale_changed() -> void:
	_sync_locale()


func get_locale() -> RefCounted:
	return _locale


func set_locale(code: String) -> String:
	var resolved: String = _locale.set_locale(code)
	locale_changed.emit(resolved)
	return resolved
