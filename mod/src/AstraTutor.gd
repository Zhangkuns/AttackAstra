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
func request_intuition(obs: PackedInt32Array, legal_bits: PackedByteArray,
		preview: PackedInt32Array, labels: Dictionary = {}) -> Dictionary:
	return _request("policy", obs, legal_bits, preview, labels)


## One Coach decision. Degrades to a policy-only result flagged
## `coach_unavailable` when the snapshot bridge is absent, which is the contract's
## documented behaviour rather than an error.
func request_coach(obs: PackedInt32Array, legal_bits: PackedByteArray,
		preview: PackedInt32Array, snapshot: PackedByteArray,
		sims: int, labels: Dictionary = {}) -> Dictionary:
	if _native == null:
		return _degraded_coach(obs, legal_bits, preview, labels)
	if _native.has_method("tutor_snapshot_ok") and not bool(_native.call("tutor_snapshot_ok")):
		return _degraded_coach(obs, legal_bits, preview, labels)
	return _request("coach", obs, legal_bits, preview, labels, snapshot, sims)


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
		preview: PackedInt32Array, labels: Dictionary) -> Dictionary:
	var policy: Dictionary = _request("policy", obs, legal_bits, preview, labels)
	if not policy.get("ok", false):
		return policy
	var data: Dictionary = (policy["data"] as Dictionary).duplicate(true)
	data["kind"] = "coach_unavailable"
	data["coach_unavailable"] = true
	data["sims"] = 0
	data["pv"] = []
	for entry: Dictionary in data["actions"]:
		entry["visits"] = 0.0
		entry["q"] = null
		entry["unsearched"] = true
	_finish(data)
	return {"ok": true, "errors": [], "data": data}


func _request(which: String, obs: PackedInt32Array, legal_bits: PackedByteArray,
		preview: PackedInt32Array, labels: Dictionary,
		snapshot: PackedByteArray = PackedByteArray(), sims: int = 0) -> Dictionary:
	var packed: Dictionary = Contract.pack_bits(legal_bits)
	if not packed["ok"]:
		return _fail(["error.bad_actions"])
	var bits: PackedByteArray = packed["bits"]
	_last_inputs = {
		"obs": obs, "bits": bits, "preview": preview, "labels": labels,
		"snapshot": snapshot, "sims": sims,
	}
	var started: int = Time.get_ticks_usec()
	var raw: Variant
	if _native == null:
		raw = _mock.tutor_coach(bits, labels) if which == "coach" \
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
	for entry: Dictionary in data.get("actions", []):
		if str(entry.get("label", "")).is_empty():
			entry["label"] = TutorLabel.action_label(int(entry["action"]), _locale, labels)
	_finish(data)
	return {"ok": true, "errors": [], "data": data}


func _finish(data: Dictionary) -> void:
	data["backend"] = backend_kind
	data["mode"] = mode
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


## --- mode, locale, hotkeys ---------------------------------------------------

func set_mode(new_mode: String) -> void:
	var wanted: String = new_mode.to_lower()
	if wanted != "intuition" and wanted != "coach":
		return
	if wanted == mode:
		return
	mode = wanted
	mode_changed.emit(mode)
	if wanted == "coach":
		rerun_as_coach()


## F7 / Coach on the last decision. Uses the stored inputs, so it can only run once
## a decision exists: coaching a position that has already moved would report a
## result for the wrong board.
func rerun_as_coach() -> Dictionary:
	if _last_inputs.is_empty():
		return {"ok": false, "errors": ["error.no_decision"], "data": {}}
	return request_coach(
		_last_inputs["obs"], _last_inputs["bits"], _last_inputs["preview"],
		_last_inputs["snapshot"], int(_last_inputs.get("sims", 64)),
		_last_inputs.get("labels", {}))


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
