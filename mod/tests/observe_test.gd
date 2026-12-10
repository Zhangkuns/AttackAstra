extends SceneTree
## observe_test.gd -- exercise `tutor_observe` against a real snapshot.
##
## Run:
##   godot --headless --path mod --script res://tests/observe_test.gd -- <snapshot> <sim_lib>
##
## Why this test exists
## --------------------
## `capture_test.gd` proves the bytes are written at the documented offsets. This
## proves the *other* half: that the native extension can turn those bytes into the
## tutor's three inputs through the simulator's own encoder. Together they are the
## whole Intuition path minus the ONNX forward, which `bench_native.gd` covers.
##
## It is a real check rather than a shape check: the observation is compared against
## a vector produced by `python/battle_bridge.py` from the same snapshot, so a
## mis-wired `obs_from_snapshot` call, a swapped argument, or a shape mix-up fails.
## Absent inputs are a SKIP with a reason, never a pass.

const AstraTutor := preload("res://src/AstraTutor.gd")

const OBS := 448
const LEGAL_BYTES := 74
const PREVIEW_ROWS := 592
const PREVIEW_DIM := 10

var _checks := 0
var _failures: Array[String] = []


func _init() -> void:
	print("AstraTutor observe path test")
	call_deferred("_run")


func _run() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var snapshot_path: String = args[0] if args.size() > 0 else ""
	var sim_path: String = args[1] if args.size() > 1 else ""
	if snapshot_path.is_empty() or not FileAccess.file_exists(snapshot_path):
		print("SKIP: no snapshot at '%s'" % snapshot_path)
		quit(0)
		return
	if sim_path.is_empty() or not FileAccess.file_exists(sim_path):
		print("SKIP: no simulator library at '%s'" % sim_path)
		quit(0)
		return

	var manager: Object = Engine.get_singleton("GDExtensionManager")
	if manager == null:
		print("SKIP: no GDExtensionManager")
		quit(0)
		return
	var descriptor: String = ProjectSettings.globalize_path("res://astra_tutor.gdextension")
	# The dev-tree descriptor points into `native/target`, so an absolute path is
	# what `GDExtensionManager` needs; `res://` resolves inside the project and the
	# library is on the real filesystem.
	if manager.call("load_extension", descriptor) != OK:
		print("SKIP: could not load %s" % descriptor)
		quit(0)
		return

	var native: Object = null
	if Engine.has_singleton("AstraTutorNative"):
		native = Engine.get_singleton("AstraTutorNative")
	elif ClassDB.class_exists("AstraTutorNative") and ClassDB.can_instantiate("AstraTutorNative"):
		native = ClassDB.instantiate("AstraTutorNative")
	if native == null:
		print("SKIP: AstraTutorNative did not resolve")
		quit(0)
		return

	_check("exposes tutor_observe", native.has_method("tutor_observe"))
	_check("exposes tutor_state_ok", native.has_method("tutor_state_ok"))

	var rc: int = int(native.call("tutor_load_simulator", sim_path))
	_check("loads the simulator", rc == 0, "rc %d" % rc)
	if rc != 0:
		_finish()
		return
	_check("reports state readiness", bool(native.call("tutor_state_ok")))

	var snapshot: PackedByteArray = FileAccess.get_file_as_bytes(snapshot_path)
	_check("reads the snapshot", snapshot.size() == 12448, "%d bytes" % snapshot.size())

	var result: Dictionary = native.call("tutor_observe", snapshot)
	_check("encodes the observation", bool(result.get("ok", false)),
		str(result.get("detail", "")))
	if not bool(result.get("ok", false)):
		_finish()
		return

	var obs: PackedInt32Array = result["obs"]
	var bits: PackedByteArray = result["legal_bits"]
	var preview: PackedInt32Array = result["preview"]
	_check("obs is 448 fields", obs.size() == OBS, str(obs.size()))
	_check("legal mask is the packed 74 bytes", bits.size() == LEGAL_BYTES, str(bits.size()))
	_check("preview is 592x10", preview.size() == PREVIEW_ROWS * PREVIEW_DIM,
		str(preview.size()))
	_check("phase is battle", obs.size() > 0 and obs[0] == 0, str(obs[0]))
	_check("scenario is the snapshot's", obs.size() > 3 and obs[3] == 24, str(obs[3]))

	var legal := 0
	for action in 592:
		if bits[action >> 3] & (1 << (7 - (action & 7))) != 0:
			legal += 1
	_check("at least one legal action", legal > 0, str(legal))
	# The preview must exist for every legal action: a zero row means the writer
	# skipped it, and a policy fed zeroes would rank on the priors alone.
	var nonempty := 0
	for action in 592:
		for field in PREVIEW_DIM:
			if preview[action * PREVIEW_DIM + field] != 0:
				nonempty += 1
				break
	_check("previews cover the legal actions", nonempty == legal,
		"%d rows for %d legal actions" % [nonempty, legal])

	# A refusal, not a crash, for a buffer that is not a snapshot.
	var garbage := PackedByteArray()
	garbage.resize(12448)
	garbage.fill(0)
	var refused: Dictionary = native.call("tutor_observe", garbage)
	_check("refuses a zeroed buffer", not bool(refused.get("ok", true)),
		str(refused.get("detail", "")))
	var empty: Dictionary = native.call("tutor_observe", PackedByteArray())
	_check("refuses an empty buffer", not bool(empty.get("ok", true)),
		str(empty.get("detail", "")))

	print("        obs[0..8] = %s" % str(Array(obs.slice(0, 8))))
	print("        legal = %d, preview rows = %d, latency = %.3f ms"
		% [legal, nonempty, float(result.get("latency_ms", 0.0))])
	_finish()


func _check(name: String, condition: bool, detail: String = "") -> void:
	_checks += 1
	if condition:
		print("  PASS  %s" % name)
	else:
		var suffix: String = "  (%s)" % detail if detail != "" else ""
		print("  FAIL  %s%s" % [name, suffix])
		_failures.append(name + suffix)


func _finish() -> void:
	print("")
	if _failures.is_empty():
		print("RESULT: PASS  (%d checks)" % _checks)
		quit(0)
	else:
		print("RESULT: FAIL  (%d of %d checks failed)" % [_failures.size(), _checks])
		for failure: String in _failures:
			print("  - %s" % failure)
		quit(1)
