extends SceneTree
## bench_native.gd -- measure real Intuition latency through the shipped stack.
##
## Run:
##   godot --headless --path mod --script res://tests/bench_native.gd -- \
##       --policy /abs/path/policy.onnx --critic /abs/path/critic.onnx
##
## Why this exists separately from `native_test.gd`: that one asserts *correctness*.
## This one reports *timing*, and CONTRACT section 4 requires the numbers to be
## measured rather than promised. It prints a table and writes nothing.
##
## What it measures, and what it deliberately does not:
##   * one Intuition decision end to end through `AstraTutor.request_intuition`, which
##     is the path the overlay actually takes -- so the number includes the GDScript
##     call, the Variant marshalling of three packed arrays, the forward pass, the
##     softmax, and the dictionary construction. It is the number that matters.
##   * one raw `tutor_policy` call, for comparison, so a regression can be attributed
##     to the graph or to the GDScript layer.
## It does NOT measure Coach: the search is not implemented in this build, and a
## timing for a code path that refuses to run would be meaningless.

const SAMPLE_COUNT := 200

var _policy := ""
var _critic := ""
var _failures := 0


func _init() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	for i: int in args.size():
		if args[i] == "--policy" and i + 1 < args.size():
			_policy = args[i + 1]
		elif args[i] == "--critic" and i + 1 < args.size():
			_critic = args[i + 1]
	call_deferred("_run")


func _run() -> void:
	print("AstraTutor native latency benchmark")
	print("  godot: %s" % Engine.get_version_info()["string"])
	print("  policy: %s" % _policy)
	print("  critic: %s" % (_critic if not _critic.is_empty() else "<none: Intuition only>"))

	if _policy.is_empty() or not FileAccess.file_exists(_policy):
		print("SKIP: --policy not given or not found")
		quit(0)
		return

	# Load the extension the same way the bootstrap does.
	var manager: Object = Engine.get_singleton("GDExtensionManager")
	var descriptor := ProjectSettings.globalize_path("res://astra_tutor.gdextension")
	if manager != null and FileAccess.file_exists(descriptor):
		manager.call("load_extension", descriptor)
	if not ClassDB.class_exists("AstraTutorNative"):
		print("SKIP: AstraTutorNative is not registered -- build it with tools/build_native.sh")
		quit(0)
		return

	var tutor: Node = load("res://src/AstraTutor.gd").new()
	tutor.name = "AstraTutorBench"
	root.add_child(tutor)
	await process_frame
	if not tutor.is_native():
		print("SKIP: the autoload did not resolve the native backend (%s)" % tutor.backend_kind)
		quit(0)
		return
	var code: int = tutor.init_backend(_policy, _critic, 4)
	if code != OK:
		print("SKIP: tutor_init failed (%s): %s"
			% [error_string(code), tutor.get_init_detail()])
		quit(0)
		return

	# A realistic-ish mask: 60 legal actions spread across the action space, matching
	# the density of a real battle row (Track C's fixture had 60 of 592 legal).
	var legal := PackedByteArray()
	legal.resize(74)
	legal.fill(0)
	var legal_actions: Array[int] = []
	var seed_value := 12345
	for _i: int in 60:
		seed_value = (seed_value * 1103515245 + 12345) & 0x7FFFFFFF
		var action: int = seed_value % 592
		if not legal_actions.has(action):
			legal_actions.append(action)
			legal[action >> 3] = legal[action >> 3] | (1 << (7 - (action & 7)))
	print("  legal actions: %d" % legal_actions.size())

	var obs := PackedInt32Array()
	obs.resize(448)
	obs.fill(0)
	var preview := PackedInt32Array()
	preview.resize(5920)
	preview.fill(0)

	print("\n[warm-up]")
	# Three discarded calls: the first forward for a session includes one-time ORT
	# initialisation, and reporting that as a sample would poison p95 for a budget that
	# is per-decision.
	for _i: int in 3:
		var warm: Dictionary = tutor.request_intuition(obs, legal, preview)
		if not warm.get("ok", false):
			print("FAIL: warm-up call rejected: %s" % str(warm.get("errors")))
			_failures += 1

	print("\n[Intuition through AstraTutor.request_intuition, %d samples]" % SAMPLE_COUNT)
	var samples: Array[float] = _measure(func() -> float:
		var before := Time.get_ticks_usec()
		var result: Dictionary = tutor.request_intuition(obs, legal, preview)
		var elapsed := (Time.get_ticks_usec() - before) / 1000.0
		if not result.get("ok", false):
			return -1.0
		return elapsed)

	print("\n[raw tutor_policy, %d samples]" % SAMPLE_COUNT)
	var raw_samples: Array[float] = _measure(func() -> float:
		var before := Time.get_ticks_usec()
		var _result: Variant = tutor.get_native().call("tutor_policy", obs, legal, preview)
		return (Time.get_ticks_usec() - before) / 1000.0)

	_report("request_intuition (end to end)", samples, 30.0)
	_report("raw tutor_policy", raw_samples, 30.0)

	# The contract's Intuition gate, applied to the end-to-end number.
	if not samples.is_empty():
		var p95: float = _percentile(samples, 0.95)
		if p95 < 0.0:
			print("\nNOTE: some calls were rejected; their -1 samples are excluded from the table.")
		var valid: Array[float] = []
		for s: float in samples:
			if s >= 0.0:
				valid.append(s)
		if valid.size() < SAMPLE_COUNT / 2:
			print("FAIL: only %d of %d calls succeeded" % [valid.size(), SAMPLE_COUNT])
			_failures += 1
		elif _percentile(valid, 0.95) > 30.0:
			print("FAIL: Intuition p95 %.3f ms exceeds the 30 ms gate" % _percentile(valid, 0.95))
			_failures += 1
		else:
			print("\nGATE: Intuition p95 %.3f ms <= 30 ms  PASS" % _percentile(valid, 0.95))

	print("")
	print("RESULT: %s" % ("PASS" if _failures == 0 else "FAIL (%d)" % _failures))
	quit(0 if _failures == 0 else 1)


## Run `call_fn` SAMPLE_COUNT times, collecting its returned milliseconds. `Time.get_ticks_usec`
## is used rather than `Time.get_ticks_msec` because a 7 ms operation measured in whole
## milliseconds quantises badly.
func _measure(call_fn: Callable) -> Array[float]:
	var samples: Array[float] = []
	for _i: int in SAMPLE_COUNT:
		samples.append(float(call_fn.call()))
	return samples


func _report(label: String, samples: Array[float], gate_ms: float) -> void:
	var valid: Array[float] = []
	for s: float in samples:
		if s >= 0.0:
			valid.append(s)
	if valid.is_empty():
		print("  %-32s all samples failed" % label)
		return
	valid.sort()
	var sum := 0.0
	for s: float in valid:
		sum += s
	print("  %-32s n=%3d  p50 %7.3f  p95 %7.3f  p99 %7.3f  max %7.3f  mean %7.3f ms"
		% [label, valid.size(), _percentile(valid, 0.50), _percentile(valid, 0.95),
		_percentile(valid, 0.99), valid[valid.size() - 1], sum / valid.size()])


## Nearest-rank percentile over a sorted array.
func _percentile(sorted_values: Array[float], fraction: float) -> float:
	if sorted_values.is_empty():
		return -1.0
	var index: int = clampi(int(ceil(fraction * sorted_values.size())) - 1, 0,
		sorted_values.size() - 1)
	return sorted_values[index]
