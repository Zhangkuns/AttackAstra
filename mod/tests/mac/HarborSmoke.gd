extends Node
## Opt-in smoke check for an isolated exported game, not part of the Mod pack.


func _ready() -> void:
	if OS.get_cmdline_user_args().has("tutor-harbor-smoke"):
		process_mode = Node.PROCESS_MODE_ALWAYS
		_run.call_deferred()


func _fail(reason: String) -> void:
	push_error("[TutorTest] " + reason)
	get_tree().quit(2)


func _press(key: Key) -> void:
	for down in [true, false]:
		var event := InputEventKey.new()
		event.keycode = key
		event.physical_keycode = key
		event.pressed = down
		Input.parse_input_event(event)
		await get_tree().process_frame


func _run() -> void:
	await get_tree().process_frame
	await get_tree().process_frame
	var root := get_tree().root
	var steam = root.get_node("SteamInit")
	if steam.is_steam_running or steam.is_steam_cloud_enabled \
			or not OS.get_user_data_dir().get_file().begins_with("AstraTutor-Test-"):
		return _fail("not an offline test profile")
	var tutor = root.get_node_or_null("AstraTutorAutoload")
	if tutor == null or tutor.backend_kind != "native":
		return _fail("no native tutor")
	var player = root.get_node("Player")
	var data = JSON.parse_string(FileAccess.get_file_as_string(OS.get_environment("TUTOR_FIXTURE")))
	if not data is Dictionary or int(data.get("run_seed", 0)) != 1770850182:
		return _fail("expected Harbor fixture")
	player.reset_run_state()
	if not player.run_state.load_persisted_data_dictionary(data):
		return _fail("could not load fixture")
	var capture = load("res://src/capture/TutorCapture.gd")
	capture.find_state_machine(root).fire(0)
	for attempt in 20:
		await get_tree().create_timer(1.0).timeout
		if tutor.has_decision():
			break
		await _press(KEY_SPACE)
	if not tutor.has_decision() or tutor.last_result.get("kind") != "coach" \
			or tutor._native.tutor_coach_profile() != "deep4x" or tutor.last_result.sims <= 110 \
			or tutor._last_inputs.description.get("scenario") != 10:
		return _fail("missing default Harbor DEEP4X decision")
	await _press(KEY_F8)
	if tutor.mode != "intuition" or tutor.last_result.get("kind") != "policy":
		return _fail("F8 did not switch to Intuition")
	await _press(KEY_F8)
	await get_tree().process_frame
	var result = tutor.last_result
	var overlay = tutor.get_overlay()
	if result.get("kind") != "coach" or result.get("backend") != "native" \
			or result.get("sims", 0) <= 0 or tutor.mode != "coach" \
			or overlay.marks_drawn < 1 or overlay.labels_drawn < 1:
		return _fail("missing native Coach overlay")
	var rows: Array = result.get("actions", [])
	var pv: Array = result.get("pv", [])
	if rows.is_empty() or pv.is_empty() or rows[0].action != pv[0].action:
		return _fail("Coach recommendation disagrees with search line")
	var previous := 1.0
	for row: Dictionary in rows:
		if row.q == null or row.q > previous:
			return _fail("Harbor candidates are not in search order")
		previous = row.q
	print("[TutorTest] Harbor OK: ", overlay.get_strip().get_row_texts())
	get_tree().quit()
