extends SceneTree
## native_test.gd -- exercise the GDExtension path, including its refusal behaviour.
##
## Run (after `tools/build_gdextension.sh`):
##   godot --headless --path mod --script res://tests/native_test.gd
##
## Skips with exit 0 if the extension has not been built, so it is safe to run in a
## script that also runs on a machine without a C compiler. Prints the reason so a
## skipped run never looks like a pass.
##
## What this proves that the smoke test cannot
## -------------------------------------------
## The smoke test runs without the extension and therefore only ever exercises the
## mock. This one loads the real `.so`, calls every contract method across the FFI
## boundary, and asserts two things that matter:
##
##  1. The binding is complete: the class exists, instantiates, and exposes all
##     five methods with the contract's arities.
##  2. AstraTutor REFUSES the stub's output instead of drawing it. The stub returns
##     a well-formed object with an empty action list and `"stub": true`; a
##     permissive client would accept `{}` and paint nothing quietly, or worse,
##     accept invented numbers. Here the rejection is the expected result, and
##     getting a successful decision out of the stub is a test failure.

const AstraTutor := preload("res://src/AstraTutor.gd")
const Contract := preload("res://src/TutorContract.gd")

const EXTENSION_PATH := "res://astra_tutor.gdextension"

var _checks := 0
var _failures: Array[String] = []


func _init() -> void:
	print("AstraTutor native path test")
	print("  godot: %s" % Engine.get_version_info()["string"])
	print("")
	call_deferred("_run")


func _run() -> void:
	var manager: Object = Engine.get_singleton("GDExtensionManager")
	if manager == null:
		print("SKIP: this build has no GDExtensionManager singleton")
		quit(0)
		return
	var absolute: String = ProjectSettings.globalize_path(EXTENSION_PATH)
	if not FileAccess.file_exists(EXTENSION_PATH) and not FileAccess.file_exists(absolute):
		print("SKIP: %s not found -- run tools/build_gdextension.sh first" % EXTENSION_PATH)
		quit(0)
		return
	# The descriptor exists but the shared object may not: check the library the
	# descriptor names, so a stale descriptor is reported as a skip rather than as
	# a mysterious load failure.
	var library: String = "res://build/gdextension/libastra_tutor.so"
	if OS.get_name() == "Windows":
		library = "res://build/gdextension/astra_tutor.dll"
	elif OS.get_name() == "macOS":
		library = "res://build/gdextension/libastra_tutor.macos.arm64.dylib"
	if not FileAccess.file_exists(library):
		print("SKIP: %s not built -- run tools/build_gdextension.sh first" % library)
		quit(0)
		return

	print("[load]")
	var err: int = manager.load_extension(absolute)
	_check("extension loads", err == OK, error_string(err))
	_check("class registered", ClassDB.class_exists("AstraTutorNative"))
	_check("class is instantiable", ClassDB.can_instantiate("AstraTutorNative"))

	if not ClassDB.can_instantiate("AstraTutorNative"):
		_report()
		return

	# Methods and arities, straight from ClassDB rather than from our assumption.
	var methods: Dictionary = {}
	for entry: Dictionary in ClassDB.class_get_method_list("AstraTutorNative", true):
		if str(entry["name"]).begins_with("tutor_"):
			methods[entry["name"]] = entry
	for name: String in ["tutor_init", "tutor_policy", "tutor_coach", "tutor_blunder",
			"tutor_snapshot_ok"]:
		_check("method %s registered" % name, methods.has(name))
	if methods.has("tutor_policy"):
		_check("tutor_policy takes 3 arguments",
			(methods["tutor_policy"]["args"] as Array).size() == 3,
			str((methods["tutor_policy"]["args"] as Array).size()))
	if methods.has("tutor_coach"):
		_check("tutor_coach takes 5 arguments",
			(methods["tutor_coach"]["args"] as Array).size() == 5,
			str((methods["tutor_coach"]["args"] as Array).size()))

	print("\n[direct calls]")
	var instance: Object = ClassDB.instantiate("AstraTutorNative")
	if instance == null:
		_check("instance created", false)
		_report()
		return
	# CONTRACT 2 was amended to three arguments: (policy_path, critic_path, threads).
	# A nonexistent path is intentional -- this test asserts the *binding*, not
	# inference, and a missing model must fail cleanly rather than throw.
	var init_code: int = int(instance.call(
		"tutor_init", "user://astra_tutor/tutor.onnx", "", 4))
	_check("three-argument init returns a reason code, not an exception",
		init_code != -9999, "code=%d" % init_code)
	_check("missing model reports REASON_BAD_MODEL_PATH", init_code == 1,
		"code=%d" % init_code)
	_check("snapshot_ok is false in the stub", bool(instance.call("tutor_snapshot_ok")) == false)
	var mask: PackedByteArray = _mask()
	var policy: Variant = instance.call("tutor_policy", PackedInt32Array(), mask, PackedInt32Array())
	_check("policy returns a dictionary", policy is Dictionary, str(policy))
	if policy is Dictionary:
		_check("a real backend never marks itself a stub",
			not bool((policy as Dictionary).get("stub", false)), str(policy))
		# Called with empty arrays this must report a reasoned error, not crash and not
		# invent actions.
		_check("empty inputs are refused with a reason",
			(policy as Dictionary).has("error"), str(policy))
		# With no model loaded the backend must refuse rather than invent actions.
		_check("policy without a model carries no invented actions",
			((policy as Dictionary).get("actions", []) as Array).is_empty(), str(policy))
	var coach: Variant = instance.call("tutor_coach", PackedInt32Array(), mask,
		PackedInt32Array(), PackedByteArray(), 32)
	_check("coach reports unavailability",
		coach is Dictionary and bool((coach as Dictionary).get("coach_unavailable", false)),
		str(coach))
	_check("coach refusal is a real refusal, not a stub",
		coach is Dictionary and not bool((coach as Dictionary).get("stub", true)), str(coach))
	_check("coach refusal states a reason",
		coach is Dictionary and (coach as Dictionary).has("unavailable_reason"), str(coach))
	var blunder: Variant = instance.call("tutor_blunder", PackedByteArray(), 0, 32)
	_check("blunder returns a dictionary", blunder is Dictionary, str(blunder))

	print("\n[autoload refuses the stub]")
	var tutor: Node = AstraTutor.new()
	tutor.name = "AstraTutorNativeTest"
	root.add_child(tutor)
	await process_frame
	_check("autoload picked the native backend", tutor.backend_kind == "native",
		tutor.backend_kind)
	_check("native object retained", tutor.get_native() != null)
	var result: Dictionary = tutor.request_intuition(PackedInt32Array(), mask, PackedInt32Array())
	# With no model loaded, `request_intuition` must refuse and publish nothing. The
	# exact reason depends on how the backend failed (missing model, empty inputs), so
	# this asserts the refusal and that a specific reason is carried through.
	_check("response with no model is REJECTED, not displayed", result["ok"] == false,
		str(result))
	_check("rejection carries a specific reason",
		not (result["errors"] as Array).is_empty(), str(result["errors"]))
	_check("nothing was published as a decision", tutor.last_result.is_empty(),
		str(tutor.last_result))

	# The mock path must still be reachable at will: dropping the native handle has
	# to behave like an absent extension, or the labelled-mock fallback would be
	# untestable on a machine where the extension happens to be installed.
	print("\n[fallback still available]")
	tutor.set("_native", null)
	tutor.backend_kind = "mock"
	var mocked: Dictionary = tutor.request_intuition(PackedInt32Array(), mask, PackedInt32Array())
	_check("mock path produces a decision", mocked["ok"] == true, str(mocked))
	_check("mock decision is labelled", mocked["data"]["backend"] == "mock")

	_report()


func _mask() -> PackedByteArray:
	# A plausible battle mask: end turn, three unit actions, and a couple of camp
	# actions, in the contract's MSB-first packed form.
	var actions: Array[int] = [0, 1, 32, 63, 94]
	var out := PackedByteArray()
	out.resize(74)
	out.fill(0)
	for action: int in actions:
		var byte_index: int = action >> 3
		var shift: int = 7 - (action & 7)
		out[byte_index] = out[byte_index] | (1 << shift)
	return out


func _check(name: String, condition: bool, detail: String = "") -> bool:
	_checks += 1
	if condition:
		print("  PASS  %s" % name)
	else:
		var suffix: String = "" if detail.is_empty() else "  (%s)" % detail
		print("  FAIL  %s%s" % [name, suffix])
		_failures.append(name + suffix)
	return condition


func _report() -> void:
	print("")
	if _failures.is_empty():
		print("RESULT: PASS  (%d checks)" % _checks)
		quit(0)
	else:
		print("RESULT: FAIL  (%d of %d checks failed)" % [_failures.size(), _checks])
		for failure: String in _failures:
			print("  - %s" % failure)
		quit(1)
