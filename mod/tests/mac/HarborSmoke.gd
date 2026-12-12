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
	var locales := OS.get_cmdline_user_args().has("tutor-locales")
	if locales and not await _cycle_locales(tutor, capture):
		return _fail("locale switch broke the live recommendation")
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
	if locales and (tutor.get_locale().get_locale() != "zh" or overlay.get_strip().get_title_text() != "助手" \
			or tutor._native.tutor_coach_profile() != "deep4x"):
		return _fail("missing Simplified Chinese DEEP4X after F8")
	print("[TutorTest] Harbor OK: ", overlay.get_strip().get_row_texts())
	get_tree().quit()


func _cycle_locales(tutor: Node, capture: Script) -> bool:
	var root := get_tree().root
	var options: Node = capture._find_by_script_class(root, "OptionsBox")
	var loaded := TranslationServer.get_loaded_locales()
	var codes := ["en", "zh", "zh_TW", "ja", "ko", "fr", "de", "en", "zh"]
	print("[TutorTest] game locales: ", loaded)
	if options == null or loaded.size() != 7:
		return false
	var overlay = tutor.get_overlay()
	var strip = overlay.get_strip()
	var locale = tutor.get_locale()
	var labels = load("res://src/TutorLabel.gd")
	var initial: Dictionary = tutor.last_result.duplicate(true)
	var decisions: int = tutor._capture_decisions
	for code: String in codes:
		if not loaded.has(code):
			return false
		options._on_locale_selector_item_selected(loaded.find(code))
		for i in 4:
			await get_tree().process_frame
		var rows: Array = strip.get_row_texts()
		print("[TutorTest] locale=", code, " active=", locale.get_locale(), " rows=", rows,
			" marks=", overlay.marks_drawn, " decisions=", tutor._capture_decisions)
		if locale.get_locale() != code or strip.get_title_text() != locale.text_for("strip.title", code) \
				or tutor._capture_decisions != decisions or overlay.marks_drawn < 1 or overlay.labels_drawn < 1 \
				or rows.is_empty() or not rows.back().contains(locale.text("strip.pv_title")):
			return false
		var names: Dictionary = tutor._labels_for(capture.find_battle_scene(root))
		for field in ["actions", "pv"]:
			var current: Array = tutor.last_result[field]
			if current.size() != initial[field].size():
				return false
			for i in current.size():
				var action: int = initial[field][i].action
				var expected: String = labels.action_label(action, locale, names)
				var line: String = rows[i] if field == "actions" else rows[0 if i == 0 else -1]
				if current[i].action != action or current[i].label != expected or not line.contains(expected):
					return false
		for label: Label in strip.find_children("*", "Label", true, false):
			var font := label.get_theme_font("font")
			for ch in label.text:
				if not font.has_char(ch.unicode_at(0)):
					print("[TutorTest] missing glyph: ", ch)
					return false
	return true
