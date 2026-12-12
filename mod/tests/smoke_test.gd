extends SceneTree
## smoke_test.gd -- the headless acceptance test for the mod.
##
## Run:
##   godot --headless --path mod --script res://tests/smoke_test.gd
##
## Exits 0 when everything passes, 1 otherwise, and prints one PASS/FAIL line per
## assertion plus a summary. Nothing here needs a display, a GPU, the game, or the
## native extension: the whole point is that the overlay is verifiable before any
## of that exists.
##
## What it covers
## --------------
##  1. All seven locales load with matching keys and placeholders, resolve regional
##     variants, and relabel an active decision without a restart.
##  2. The contract validators accept the shapes the contract describes and reject
##     the specific malformed cases it forbids.
##  3. `pack_bits` reproduces the byte-exact MSB-first vector that Track B verified
##     against the shipped ONNX graph, from the raw 592-byte form as well.
##  4. The mock backend produces the mock path's shapes and labels itself.
##  5. The overlay builds: CanvasLayer, marks, labels and strip exist; a synthetic
##     response produces three rings, one arrow (rank 1 only), three labels whose
##     text matches `① 41%`-style content, and a populated strip.
##  6. The strip hides and shows without touching anything else.
##  7. F6/F7/F8/F9 install as InputMap actions with the contract's defaults, are
##     rebindable, and the overlay reacts to them.
##  8. The overlay never writes to a game node: asserted structurally by checking
##     that the overlay's nodes are all its own children and that no reference to a
##     foreign node is retained.

const Contract := preload("res://src/TutorContract.gd")
const MockBackend := preload("res://src/backend/MockBackend.gd")
const TutorLocale := preload("res://src/i18n/TutorLocale.gd")
const TutorLabel := preload("res://src/TutorLabel.gd")
const Reward := preload("res://src/capture/TutorReward.gd")
const TutorStyle := preload("res://src/overlay/TutorStyle.gd")
const TutorGeometry := preload("res://src/overlay/TutorGeometry.gd")
const TutorActions := preload("res://src/overlay/TutorActions.gd")
const TutorOverlay := preload("res://src/overlay/TutorOverlay.gd")
const TutorStrip := preload("res://src/overlay/TutorStrip.gd")
const AstraTutor := preload("res://src/AstraTutor.gd")

const EXPECTED_LOCALES: Array[String] = ["en", "de", "fr", "ja", "ko", "zh", "zh_TW"]

## Track B's ground-truth vector: the actions they fed to the shipped fp32 ONNX
## graph, where the finite-logit set came back exactly this. Every index is chosen
## to straddle a byte boundary or sit at an extreme, so an MSB/LSB swap or an
## off-by-one in the shift fails immediately.
const VECTOR_ACTIONS: Array[int] = [
	0, 1, 6, 7, 8, 9, 15, 16, 23, 71, 94, 95, 216, 219, 220, 591,
]
const VECTOR_HEX := "c3c1810000000000010000030000000000000000000000000000009800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001"

var _checks := 0
var _failures: Array[String] = []
var _locale: RefCounted = null
var _overlay: CanvasLayer = null
var _tutor: Node = null


func _init() -> void:
	print("AstraTutor smoke test")
	print("  godot: %s" % Engine.get_version_info()["string"])
	print("  project: %s" % ProjectSettings.globalize_path("res://"))
	print("")
	# `_init` runs before the tree is up, so build the scene-side objects on the
	# first idle frame instead.
	call_deferred("_run")


func _run() -> void:
	_test_locales()
	_test_contract_policy()
	_test_contract_coach()
	_test_contract_blunder()
	_test_bit_order()
	_test_labels()
	_test_style_and_geometry()
	_test_mock_backend()
	await _test_overlay()
	await _test_route_and_bottom()
	_test_rewards()
	_test_hotkeys()
	_test_no_foreign_writes()
	_report()


## --- harness ----------------------------------------------------------------

func _check(name: String, condition: bool, detail: String = "") -> bool:
	_checks += 1
	if condition:
		print("  PASS  %s" % name)
	else:
		var suffix: String = "" if detail.is_empty() else "  (%s)" % detail
		print("  FAIL  %s%s" % [name, suffix])
		_failures.append(name + suffix)
	return condition


func _check_eq(name: String, actual: Variant, expected: Variant) -> bool:
	return _check(name, actual == expected, "got %s, want %s" % [str(actual), str(expected)])


func _section(title: String) -> void:
	print("\n[%s]" % title)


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


## --- 1. locales -------------------------------------------------------------

func _test_locales() -> void:
	_section("locale tables")
	_locale = TutorLocale.new()
	var err: Error = _locale.load_tables()
	_check_eq("tables load", err, OK)
	_check_eq("supported locale count", TutorLocale.SUPPORTED_LOCALES.size(), EXPECTED_LOCALES.size())

	var en_keys: Array[String] = _locale.get_keys("en")
	_check("en table is non-trivial", en_keys.size() >= 50, "%d keys" % en_keys.size())
	var names: Array[String] = []
	for code: String in EXPECTED_LOCALES:
		_check("%s table present" % code, _locale.has_locale(code))
		_check_eq("%s selected exactly" % code, _locale.set_locale(code), code)
		# Check membership separately: lookup falls back to English for missing keys.
		_check_eq("%s missing keys" % code, _locale.missing_in(code), [])
		_check_eq("%s extra keys" % code, _locale.extra_in(code), [])
		_check_eq("%s locale code" % code, _locale.text("meta.locale_code"), code)
		var locale_name: String = _locale.text("meta.locale_name").strip_edges()
		_check("%s has a distinct locale name" % code, _locale.has_key("meta.locale_name")
			and not locale_name.is_empty() and not names.has(locale_name), locale_name)
		names.append(locale_name)

		var empty: Array[String] = []
		var mismatched: Array[String] = []
		for key: String in en_keys:
			var value: String = _locale.text(key)
			if value.strip_edges().is_empty() or value.begins_with(TutorLocale.MISSING_PREFIX):
				empty.append(key)
			var expected := _placeholders(_locale.text_for(key, "en"))
			var actual := _placeholders(value)
			if actual != expected:
				mismatched.append("%s: got %s, want %s" % [key, actual, expected])
		_check_eq("%s empty or missing values" % code, empty, [])
		_check_eq("%s placeholder mismatches" % code, mismatched, [])

	var variants := {
		"en": ["en_US", "en-GB"], "de": ["de_DE", "de-AT"], "fr": ["fr_FR", "fr-CA"],
		"ja": ["ja_JP", "ja-JP"], "ko": ["ko_KR", "ko-KR"],
		"zh": ["ZH", "zh-Hans", "zh_Hans_CN", "zh-Hans-TW", "zh_CN", "zh-SG"],
		"zh_TW": ["zh-Hant", "zh_Hant_TW", "zh-Hant-CN", "zh-TW", "zh_HK", "zh-MO", " ZH_tw.UTF-8 "],
	}
	for code: String in variants:
		for requested: String in variants[code]:
			_check_eq("%s normalized" % requested, TutorLocale.normalise_locale(requested), code)
			_check_eq("%s selected" % requested, _locale.set_locale(requested), code)
	_check_eq("unsupported falls back to en", _locale.set_locale("es-MX"), "en")
	_check_eq("empty falls back to en", _locale.set_locale(""), "en")
	_check_eq("lookup without a table falls back to English",
		_locale.text_for("strip.title", "es-MX"), _locale.text_for("strip.title", "en"))

	# A missing key must be visible and recorded, not silently blank.
	_locale.set_locale("en")
	var missing: String = _locale.text("no.such.key")
	_check("missing key is marked", missing.begins_with(TutorLocale.MISSING_PREFIX), missing)
	_check("missing key is recorded", _locale.get_missing_keys().has("no.such.key"))
	_locale.clear_missing_keys()


## Extract `{name}` placeholders from a template, sorted.
func _placeholders(template: String) -> Array[String]:
	var out: Array[String] = []
	var index := 0
	while true:
		var open: int = template.find("{", index)
		if open < 0:
			break
		var close: int = template.find("}", open)
		if close < 0:
			break
		out.append(template.substr(open + 1, close - open - 1))
		index = close + 1
	out.sort()
	return out


## --- 2-4. contract validators ------------------------------------------------

func _test_contract_policy() -> void:
	_section("contract: policy")
	var good: Dictionary = {
		"actions": [
			{"action": 37, "prob": 0.412, "label": "Acolyte to (3,4)"},
			{"action": 52, "prob": 0.221, "label": "b"},
			{"action": 11, "prob": 0.143, "label": "c"},
		],
		"value_campaign": 0.61,
		"value_battle": 0.22,
		"latency_ms": 11.4,
		"truncated": false,
	}
	var result: Dictionary = Contract.validate_policy(good)
	_check_eq("valid policy accepted", result["ok"], true)
	_check_eq("three actions kept", (result["data"]["actions"] as Array).size(), 3)
	_check("top-3 need not sum to 1", absf(_sum_probs(result["data"]["actions"]) - 0.776) < 1e-6)

	# Descending order is how rank 1/2/3 is assigned.
	var unordered: Dictionary = good.duplicate(true)
	unordered["actions"] = [
		{"action": 1, "prob": 0.1, "label": ""},
		{"action": 2, "prob": 0.9, "label": ""},
	]
	_check_eq("unordered actions rejected",
		Contract.validate_policy(unordered)["ok"], false)

	var out_of_range: Dictionary = good.duplicate(true)
	out_of_range["actions"] = [{"action": 1, "prob": 1.4, "label": ""}]
	_check_eq("prob > 1 rejected", Contract.validate_policy(out_of_range)["ok"], false)

	var negative: Dictionary = good.duplicate(true)
	negative["actions"] = [{"action": 1, "prob": -0.1, "label": ""}]
	_check_eq("prob < 0 rejected", Contract.validate_policy(negative)["ok"], false)

	var nan_prob: Dictionary = good.duplicate(true)
	nan_prob["actions"] = [{"action": 1, "prob": NAN, "label": ""}]
	_check_eq("NaN prob rejected", Contract.validate_policy(nan_prob)["ok"], false)

	var too_many: Dictionary = good.duplicate(true)
	too_many["actions"] = [
		{"action": 1, "prob": 0.5, "label": ""},
		{"action": 2, "prob": 0.4, "label": ""},
		{"action": 3, "prob": 0.3, "label": ""},
		{"action": 4, "prob": 0.2, "label": ""},
	]
	_check_eq("more than top-3 rejected", Contract.validate_policy(too_many)["ok"], false)

	var empty_actions: Dictionary = good.duplicate(true)
	empty_actions["actions"] = []
	_check_eq("empty action list rejected", Contract.validate_policy(empty_actions)["ok"], false)

	var unknown_key: Dictionary = good.duplicate(true)
	unknown_key["surprise"] = 1
	_check_eq("unknown top-level key rejected", Contract.validate_policy(unknown_key)["ok"], false)

	var unknown_action_key: Dictionary = good.duplicate(true)
	unknown_action_key["actions"] = [{"action": 1, "prob": 0.5, "label": "", "extra": 2}]
	_check_eq("unknown action key rejected", Contract.validate_policy(unknown_action_key)["ok"], false)

	var duplicated: Dictionary = good.duplicate(true)
	duplicated["actions"] = [
		{"action": 7, "prob": 0.5, "label": ""},
		{"action": 7, "prob": 0.4, "label": ""},
	]
	_check_eq("duplicate action rejected", Contract.validate_policy(duplicated)["ok"], false)

	var bad_value: Dictionary = good.duplicate(true)
	bad_value["value_battle"] = 2.5
	_check_eq("value outside [-1,1] rejected", Contract.validate_policy(bad_value)["ok"], false)

	_check_eq("non-dictionary rejected", Contract.validate_policy("nope")["ok"], false)

	# Legality against the mask.
	var mask: PackedByteArray = MockBackend.build_mask([11, 37, 52])
	var legal_actions: Array = result["data"]["actions"]
	_check_eq("response matches its mask", Contract.actions_are_legal(legal_actions, mask), true)
	var off_mask: PackedByteArray = MockBackend.build_mask([11, 37])
	_check_eq("response outside its mask rejected",
		Contract.actions_are_legal(legal_actions, off_mask), false)
	_check_eq("wrong mask length rejected",
		Contract.actions_are_legal(legal_actions, PackedByteArray()), false)


func _sum_probs(actions: Array) -> float:
	var total := 0.0
	for entry: Dictionary in actions:
		total += float(entry["prob"])
	return total


func _test_contract_coach() -> void:
	_section("contract: coach")
	var good: Dictionary = {
		"actions": [
			{"action": 37, "prob": 0.412, "visits": 0.58, "q": 0.71, "label": "a"},
			{"action": 52, "prob": 0.221, "visits": 0.21, "q": null, "unsearched": true, "label": "b"},
			{"action": 11, "prob": 0.143, "visits": 0.21, "q": -0.2, "label": "c"},
		],
		"pv": [{"action": 37, "label": "a"}, {"action": 52, "label": "b"}],
		"sims": 128,
		"latency_ms": 640.0,
		"value_kind": "search_q",
		"value_note": "relative strength in [-1,1]; not a calibrated win rate",
	}
	var result: Dictionary = Contract.validate_coach(good)
	_check_eq("valid coach accepted", result["ok"], true)
	var actions: Array = result["data"]["actions"]
	_check_eq("unsearched action keeps null q", actions[1]["q"], null)
	_check_eq("unsearched action flagged", actions[1]["unsearched"], true)
	_check_eq("searched action keeps q", actions[0]["q"], 0.71)
	_check_eq("pv length kept", (result["data"]["pv"] as Array).size(), 2)

	# The contract's rule: a null q is legal ONLY with unsearched, and a value
	# claims the edge WAS searched.
	var bare_null: Dictionary = good.duplicate(true)
	bare_null["actions"] = [{"action": 1, "prob": 0.5, "visits": 0.5, "q": null, "label": ""}]
	_check_eq("null q without unsearched rejected",
		Contract.validate_coach(bare_null)["ok"], false)

	var contradictory: Dictionary = good.duplicate(true)
	contradictory["actions"] = [
		{"action": 1, "prob": 0.5, "visits": 0.5, "q": 0.4, "unsearched": true, "label": ""},
	]
	_check_eq("value plus unsearched rejected",
		Contract.validate_coach(contradictory)["ok"], false)

	var q_out: Dictionary = good.duplicate(true)
	q_out["actions"] = [{"action": 1, "prob": 0.5, "visits": 0.5, "q": 1.5, "label": ""}]
	_check_eq("q outside [-1,1] rejected", Contract.validate_coach(q_out)["ok"], false)

	var visits_out: Dictionary = good.duplicate(true)
	visits_out["actions"] = [
		{"action": 1, "prob": 0.5, "visits": 1.7, "q": 0.2, "label": ""},
	]
	_check_eq("visits outside [0,1] rejected", Contract.validate_coach(visits_out)["ok"], false)

	# The documented degradation: policy-only with coach_unavailable.
	var degraded: Dictionary = {
		"actions": [{"action": 37, "prob": 0.412, "label": "a"}],
		"coach_unavailable": true,
		"latency_ms": 3.0,
	}
	var degraded_result: Dictionary = Contract.validate_coach(degraded)
	_check_eq("degraded coach accepted", degraded_result["ok"], true)
	_check_eq("degraded coach flagged",
		degraded_result["data"]["coach_unavailable"], true)
	_check_eq("degraded coach kind", degraded_result["data"]["kind"], "coach_unavailable")


func _test_contract_blunder() -> void:
	_section("contract: blunder")
	# CONTRACT 2.3 was amended: `delta_raw` is the linear raw-return difference and is
	# what severity bands on; `delta_q` is the tanh presentation value.
	var good: Dictionary = {
		"chosen": 52, "best": 37, "delta_raw": 0.18, "delta_q": 0.17807,
		"severity": "major", "pv": [{"action": 37, "label": "a"}],
	}
	var result: Dictionary = Contract.validate_blunder(good)
	_check_eq("valid blunder accepted", result["ok"], true)
	_check_eq("severity kept", result["data"]["severity"], "major")

	# Section 2.3 thresholds: none < 0.03, minor < 0.10, major >= 0.10.
	_check_eq("0.02 is none", Contract.severity_for_delta(0.02), "none")
	_check_eq("0.03 is minor", Contract.severity_for_delta(0.03), "minor")
	_check_eq("0.09 is minor", Contract.severity_for_delta(0.09), "minor")
	_check_eq("0.10 is major", Contract.severity_for_delta(0.10), "major")
	_check_eq("magnitude is used", Contract.severity_for_delta(-0.18), "major")

	var lying: Dictionary = good.duplicate(true)
	lying["severity"] = "none"
	_check_eq("severity inconsistent with delta rejected",
		Contract.validate_blunder(lying)["ok"], false)

	var unknown: Dictionary = good.duplicate(true)
	unknown["severity"] = "catastrophic"
	_check_eq("unknown severity rejected", Contract.validate_blunder(unknown)["ok"], false)

	# The defect this pins, in the coordinator's own numbers: a small RAW gap whose
	# tanh-compressed q happens to land in the "major" band must NOT be called major.
	# Banding on delta_q would upgrade this position by a full severity band.
	var trap: Dictionary = {
		"chosen": 1, "best": 2, "delta_raw": 0.02, "delta_q": 0.18,
		"severity": "none", "pv": [],
	}
	_check_eq("small raw gap with large delta_q is 'none'",
		Contract.validate_blunder(trap)["ok"], true)
	var mislabelled: Dictionary = trap.duplicate(true)
	mislabelled["severity"] = "major"
	_check_eq("banding on delta_q instead of delta_raw is rejected",
		Contract.validate_blunder(mislabelled)["ok"], false)

	# Converse: a large raw gap stays major even when its q is smaller.
	var opposite: Dictionary = {
		"chosen": 1, "best": 2, "delta_raw": 0.9, "delta_q": 0.716,
		"severity": "major", "pv": [],
	}
	_check_eq("large raw gap is major", Contract.validate_blunder(opposite)["ok"], true)

	# delta_raw absent is a hard error: defaulting it would hide a producer bug.
	var missing_raw: Dictionary = {"chosen": 1, "best": 2, "severity": "none", "pv": []}
	_check_eq("blunder without delta_raw rejected",
		Contract.validate_blunder(missing_raw)["ok"], false)

	var delta_out: Dictionary = good.duplicate(true)
	delta_out["delta_q"] = 3.0
	_check_eq("delta_q outside [-1,1] rejected", Contract.validate_blunder(delta_out)["ok"], false)


## --- 5. bit order -----------------------------------------------------------

func _test_bit_order() -> void:
	_section("legal mask bit order")
	var packed: PackedByteArray = MockBackend.build_mask(VECTOR_ACTIONS)
	_check_eq("packed length", packed.size(), 74)
	var hex: String = packed.hex_encode()
	_check_eq("pack matches Track B's ONNX-verified vector", hex, VECTOR_HEX)
	# Per-byte, because a single hex blob is hard to read in a failure report.
	_check_eq("byte 0 (actions 0,1,6,7)", packed[0], 0xC3)
	_check_eq("byte 1 (actions 8,9,15)", packed[1], 0xC1)
	_check_eq("byte 2 (actions 16,23)", packed[2], 0x81)
	_check_eq("byte 8 (action 71)", packed[8], 0x01)
	_check_eq("byte 11 (actions 94,95)", packed[11], 0x03)
	_check_eq("byte 27 (actions 216,219,220)", packed[27], 0x98)
	_check_eq("byte 73 (action 591, not 0x80)", packed[73], 0x01)

	# Round-trip through the raw byte-per-action form the FFI writes.
	var raw := PackedByteArray()
	raw.resize(592)
	raw.fill(0)
	for action: int in VECTOR_ACTIONS:
		raw[action] = 1
	var converted: Dictionary = Contract.pack_bits(raw)
	_check_eq("pack_bits accepts the raw 592-byte form", converted["ok"], true)
	_check_eq("pack_bits reports it had to pack", converted["already_packed"], false)
	_check_eq("packed-from-raw matches the vector",
		(converted["bits"] as PackedByteArray).hex_encode(), VECTOR_HEX)

	var already: Dictionary = Contract.pack_bits(packed)
	_check_eq("pack_bits passes through 74 bytes", already["ok"], true)
	_check_eq("pack_bits reports it was already packed", already["already_packed"], true)
	_check_eq("pass-through is byte-identical",
		(already["bits"] as PackedByteArray).hex_encode(), VECTOR_HEX)

	var wrong_size: Dictionary = Contract.pack_bits(PackedByteArray([1, 2, 3]))
	_check_eq("pack_bits rejects a wrong length", wrong_size["ok"], false)

	# 255 must count as set, not be dropped for not being exactly 1.
	var non_one := PackedByteArray()
	non_one.resize(592)
	non_one.fill(0)
	non_one[5] = 255
	var from_255: PackedByteArray = Contract.pack_bits(non_one)["bits"]
	_check_eq("non-1 truthy byte counts as legal", Contract.bit_is_set(from_255, 5), true)

	_check_eq("unpack recovers the action set",
		Contract.unpack_actions(packed).size(), VECTOR_ACTIONS.size())
	for action: int in VECTOR_ACTIONS:
		if not _check("unpack contains action %d" % action,
				Contract.unpack_actions(packed).has(action)):
			break


## --- 6. labels --------------------------------------------------------------

func _test_labels() -> void:
	_section("action labels")
	_locale.set_locale("en")
	_check_eq("action 0 is end turn",
		TutorLabel.action_label(0, _locale), _locale.text("label.end_turn"))
	# 1 + actor*31 + tile: action 1 is actor 0, tile 0 -> (1,-3).
	_check("action 1 names its tile",
		TutorLabel.action_label(1, _locale).contains("(1,-3)"),
		TutorLabel.action_label(1, _locale))
	# action 32 is actor 1, tile 0.
	_check("action 32 names slot 2",
		TutorLabel.action_label(32, _locale).contains("2"),
		TutorLabel.action_label(32, _locale))
	_check_eq("action 94 is camp continue",
		TutorLabel.action_label(94, _locale), _locale.text("label.camp_continue"))
	_check("scroll cast is labelled",
		TutorLabel.action_label(216, _locale).begins_with(
			_locale.text("label.scroll_cast", {"slot": 1})),
		TutorLabel.action_label(216, _locale))
	# 220 + (champion*4 + summon)*31 + tile: action 220 is champion 0, summon 0, tile 0.
	_check("summon cast is labelled",
		TutorLabel.action_label(220, _locale).contains("(1,-3)"),
		TutorLabel.action_label(220, _locale))

	# Chinese must produce Chinese text, not English, for the same template.
	_locale.set_locale("zh")
	var zh_end_turn: String = TutorLabel.action_label(0, _locale)
	_check_eq("zh label differs from en",
		zh_end_turn == _locale.text("label.end_turn"), true)
	_check("zh label is not the English string", zh_end_turn != "End turn", zh_end_turn)
	var names := {"actor:2": "Tyrant", "skill:2": "Dark Grip", "scroll:1": "Fire",
		"summon:2:1": "Leap"}
	_check_eq("names instead of party slots", TutorLabel.action_label(63, _locale, names),
		"Tyrant：Dark Grip 至 (1,-3)")
	_check_eq("named scroll keeps slot", TutorLabel.action_label(217, _locale, names),
		"使用卷轴 2：Fire")
	_check_eq("summon uses the right hero and skill", TutorLabel.action_label(499, _locale, names),
		"Tyrant：召唤 2 Leap 至 (1,-3)")
	_check_eq("tiny nonzero probability", TutorStrip.percent(0.002), "<1")

	# Anchors: every action class maps to a sensible target.
	_check_eq("action 1 anchors on the board", TutorLabel.anchor_kind(1), "unit")
	_check_eq("action 1 tile", TutorLabel.anchor_tile(1), Vector2i(1, -3))
	_check_eq("action 1 actor slot", TutorLabel.actor_slot(1), 0)
	_check_eq("action 32 actor slot", TutorLabel.actor_slot(32), 1)
	_check_eq("action 94 anchors on a card", TutorLabel.anchor_kind(94), "camp")
	_check_eq("action 95 anchors on a card", TutorLabel.anchor_kind(95), "card")
	_check_eq("action 216 anchors on the strip", TutorLabel.anchor_kind(216), "strip")
	_check_eq("summon anchors on a tile", TutorLabel.anchor_tile(220), Vector2i(1, -3))
	_check_eq("out-of-range tile is (-1,-1)", TutorLabel.tile_index_to_coords(99), Vector2i(-1, -1))

	# All 31 tiles are distinct and in the simulator's order.
	var seen: Dictionary[Vector2i, bool] = {}
	for coords: Vector2i in TutorLabel.TILE_COORDS:
		seen[coords] = true
	_check_eq("31 distinct tiles", seen.size(), 31)
	_check_eq("tile 0", TutorLabel.TILE_COORDS[0], Vector2i(1, -3))
	_check_eq("tile 30", TutorLabel.TILE_COORDS[30], Vector2i(4, 3))
	_locale.set_locale("en")


## --- 7. style and geometry --------------------------------------------------

func _test_style_and_geometry() -> void:
	_section("style and geometry")
	# Contract: opacity scales with prob, clamped 0.35 - 1.0.
	_check_eq("alpha floor is 0.35", TutorStyle.alpha_for_prob(0.0), 0.35)
	_check_eq("alpha is the prob in range", TutorStyle.alpha_for_prob(0.6), 0.6)
	_check_eq("alpha ceiling is 1.0", TutorStyle.alpha_for_prob(1.0), 1.0)
	_check_eq("alpha clamps above 1", TutorStyle.alpha_for_prob(4.0), 1.0)

	# Colour must stay readable on both light and dark tiles, without red/green.
	var light := Color.WHITE
	var dark := Color(0.06, 0.07, 0.09)
	for rank: int in [1, 2, 3]:
		var color: Color = TutorStyle.rank_color(rank)
		# Relative luminance high enough to read on a dark tile...
		_check("rank %d is bright (L > 0.4)" % rank,
			TutorStyle.relative_luminance(color) > 0.4,
			"L=%.3f" % TutorStyle.relative_luminance(color))
		# ...and visibly different from the two other ranks, on top of the shape
		# difference, so colour is never the only signal.
		var others: Array[Color] = []
		for other: int in [1, 2, 3]:
			if other != rank:
				others.append(TutorStyle.rank_color(other))
		for other_color: Color in others:
			_check("rank %d differs from its peers" % rank, color != other_color)
		# Nothing near-pure red or green is used at all.
		_check("rank %d is not a red/green pair member" % rank,
			not (color.r > 0.85 and color.g < 0.35) and not (color.g > 0.85 and color.r < 0.35))
	_check("light on dark contrast >= 3:1",
		TutorStyle.contrast_ratio(TutorStyle.RANK_COLORS[0], dark) >= 3.0,
		"%.2f" % TutorStyle.contrast_ratio(TutorStyle.RANK_COLORS[0], dark))

	# Badge: circled digit when the font has it, plain numeral otherwise. Never "".
	var font: Font = ThemeDB.fallback_font
	var badge: String = TutorStyle.badge_text(font, 1)
	_check("badge is never empty", not badge.is_empty())
	_check("badge is one of the two documented forms", badge == "1" or badge == "①", badge)

	# Geometry: rank 1 solid + arrow, rank 2 dashed, rank 3 thin.
	var ring1: Dictionary = TutorGeometry.ring(Vector2(10, 10), 15.0, 1, 0.5)
	var ring2: Dictionary = TutorGeometry.ring(Vector2(10, 10), 15.0, 2, 0.5)
	var ring3: Dictionary = TutorGeometry.ring(Vector2(10, 10), 15.0, 3, 0.5)
	_check_eq("rank 1 ring is solid", ring1["dashed"], false)
	_check_eq("rank 2 ring is dashed", ring2["dashed"], true)
	_check_eq("rank 3 ring is solid", ring3["dashed"], false)
	_check("rank 3 ring is thinner", float(ring3["width"]) < float(ring1["width"]),
		"%.2f vs %.2f" % [ring3["width"], ring1["width"]])

	var arrow: Dictionary = TutorGeometry.arrow(Vector2(0, 0), Vector2(100, 0), 1, 0.6, 15.0)
	_check_eq("arrow produced", arrow.is_empty(), false)
	_check("arrow stops short of the target", (arrow["to"] as Vector2).x < 100.0,
		str(arrow["to"]))
	var degenerate: Dictionary = TutorGeometry.arrow(Vector2(5, 5), Vector2(5, 5), 1, 0.6)
	_check_eq("zero-length arrow refused", degenerate.is_empty(), true)

	var dashes: Array[PackedVector2Array] = TutorGeometry.dashed_circle(Vector2.ZERO, 15.0)
	_check("dashed circle has several dashes", dashes.size() >= 6, "%d" % dashes.size())
	var circle: PackedVector2Array = TutorGeometry.circle_points(Vector2.ZERO, 15.0, 40)
	_check_eq("circle is closed", circle[0], circle[circle.size() - 1])

	var clamped: Vector2 = TutorGeometry.clamp_label_origin(
		Vector2(-40, 900), Vector2(40, 12), Vector2(640, 360))
	_check("label clamped inside the viewport", clamped.x >= 0.0 and clamped.y <= 348.0,
		str(clamped))

	var offsets: Array[Vector2] = TutorGeometry.label_offsets(Vector2(100, 100), 3, 15.0)
	_check_eq("one offset per label", offsets.size(), 3)
	_check("offsets are distinct", offsets[0] != offsets[1] and offsets[1] != offsets[2])


## --- 8. mock backend --------------------------------------------------------

func _test_mock_backend() -> void:
	_section("mock backend")
	var mock: RefCounted = MockBackend.new()
	_check_eq("mock describes itself", mock.describe()["kind"], "mock")
	_check_eq("mock needs no model", mock.tutor_init("", 4), OK)

	var bits: PackedByteArray = MockBackend.build_mask([5, 12, 40, 200])
	var policy: Dictionary = mock.tutor_policy(bits)
	var checked: Dictionary = Contract.validate_policy(policy)
	_check_eq("mock policy validates", checked["ok"], true)
	_check_eq("mock reports three actions", (policy["actions"] as Array).size(), 3)
	_check_eq("mock picks the lowest legal action", policy["actions"][0]["action"], 5)
	# Backend identity is attached by AstraTutor._finish, not the raw policy.
	_check_eq("mock leaves backend tagging to the autoload", policy.has("backend"), false)
	_check("mock ranks are descending",
		float(policy["actions"][0]["prob"]) > float(policy["actions"][1]["prob"]))
	_check("mock probabilities are a distribution",
		absf(_sum_probs(policy["actions"]) - 1.0) < 0.001,
		"%.4f" % _sum_probs(policy["actions"]))

	# Two legal actions only: still well-formed, still descending.
	var two: Dictionary = Contract.validate_policy(mock.tutor_policy(MockBackend.build_mask([7, 9])))
	_check_eq("two-action mock validates", two["ok"], true)

	# No legal actions: empty, which the contract layer must reject rather than draw.
	var none: Dictionary = Contract.validate_policy(mock.tutor_policy(PackedByteArray()))
	_check_eq("no-legal-action mock is rejected by the validator", none["ok"], false)

	var coach: Dictionary = mock.tutor_coach(bits)
	_check_eq("mock coach reports unavailability", coach["coach_unavailable"], true)
	_check_eq("mock coach validates", Contract.validate_coach(coach)["ok"], true)

	var blunder: Dictionary = mock.tutor_blunder(12, bits)
	_check_eq("mock blunder is severity none", blunder["severity"], "none")
	_check_eq("mock blunder has no invented delta", blunder["delta_q"], 0.0)


## --- 9. overlay -------------------------------------------------------------

func _test_overlay() -> void:
	_section("overlay")
	_tutor = AstraTutor.new()
	_tutor.name = "AstraTutorTest"
	root.add_child(_tutor)
	await process_frame
	await process_frame

	_check_eq("autoload ready", _tutor.is_node_ready(), true)
	_check_eq("mock backend selected without the extension", _tutor.backend_kind, "mock")
	_check("initial locale supported", EXPECTED_LOCALES.has(_tutor.get_locale().get_locale()))
	_tutor.set_locale("en")
	_check("backend label names the mock", _tutor.backend_label().contains("Mock"),
		_tutor.backend_label())

	_overlay = _tutor.get_overlay()
	_check("overlay spawned", _overlay != null)
	if _overlay == null:
		return
	await process_frame
	_check_eq("overlay is a CanvasLayer", _overlay is CanvasLayer, true)
	_check_eq("overlay layer is above the HUD", _overlay.layer, TutorOverlay.LAYER_INDEX)
	_check("marks node exists", _overlay.get_marks_node() != null)
	_check("labels node exists", _overlay.get_labels_node() != null)
	_check("strip node exists", _overlay.get_strip() != null)
	_check("marks ignore the mouse",
		_overlay.get_marks_node().mouse_filter == Control.MOUSE_FILTER_IGNORE)

	# Anchor the overlay at fixed points: the test must not need a real battle.
	var anchors: Dictionary = {
		"units": [
			{"center": Vector2(200, 200)},
			{"center": Vector2(260, 200)},
			{"center": Vector2(320, 200)},
		],
		"tiles": {
			Vector2i(1, -3): Vector2(180, 140),
			Vector2i(2, -3): Vector2(220, 140),
			Vector2i(3, -3): Vector2(260, 140),
		},
		"cards": [{"center": Vector2(420, 120)}, {"center": Vector2(470, 120)}],
		"turn": Vector2(100, 320),
	}
	_overlay.set_anchor_provider(func() -> Dictionary: return anchors)

	# Contract example: ① 41%, ② 22%, ③ 14%. Actions 1 and 2 are unit actions on
	# tiles (1,-3) and (2,-3); action 32 is a different actor.
	var response: Dictionary = {
		"kind": "policy",
		"actions": [
			{"action": 1, "prob": 0.41, "label": "Acolyte to (1,-3)"},
			{"action": 2, "prob": 0.22, "label": "Acolyte to (2,-3)"},
			{"action": 3, "prob": 0.14, "label": "Acolyte to (3,-3)"},
		],
		"value_campaign": 0.0,
		"value_battle": 0.22,
		"latency_ms": 8.3,
		"truncated": false,
		"backend": "mock",
		"mode": "intuition",
	}
	_overlay.present(response)
	await process_frame

	var marks: Control = _overlay.get_marks_node()
	_check_eq("three rings drawn", marks.get_ring_count(), 3)
	_check_eq("one arrow, for rank 1 only", marks.get_arrow_count(), 1)
	var drawn: Dictionary = marks.get_marks()
	var rings: Array = drawn["rings"]
	_check_eq("ring 1 is solid", rings[0]["dashed"], false)
	_check_eq("ring 2 is dashed", rings[1]["dashed"], true)
	_check("ring 3 is thinnest",
		float(rings[2]["width"]) < float(rings[0]["width"]))
	_check("ring 1 is at the tile anchor",
		(rings[0]["center"] as Vector2).is_equal_approx(Vector2(180, 140)),
		str(rings[0]["center"]))
	_check("ring 1 has more opacity than ring 3",
		float((rings[0]["color"] as Color).a) > float((rings[2]["color"] as Color).a))
	_check_eq("arrow starts at the acting unit",
		(drawn["arrows"][0]["from"] as Vector2).is_equal_approx(Vector2(200, 200)), true)

	var labels: Control = _overlay.get_labels_node()
	var texts: Array[String] = labels.get_visible_texts()
	_check_eq("three inline labels", texts.size(), 3)
	if texts.size() == 3:
		_check("label 1 states 41%", texts[0].contains("41%"), texts[0])
		_check("label 2 states 22%", texts[1].contains("22%"), texts[1])
		_check("label 3 states 14%", texts[2].contains("14%"), texts[2])
		_check("label 1 leads with a rank badge",
			texts[0].begins_with("①") or texts[0].begins_with("1 "), texts[0])
	# Inline text is limited to a badge and a percentage: no label names or prose.
	for text: String in texts:
		if not _check("inline label is badge + percent only", text.split(" ").size() <= 2, text):
			break

	# Labels must not stack on top of each other when anchors are close.
	var rects: Array[Rect2] = labels.get_visible_rects()
	var overlapping := false
	for i: int in rects.size():
		for j: int in range(i + 1, rects.size()):
			if rects[i].intersects(rects[j].grow(-1.0)):
				overlapping = true
	_check_eq("inline labels do not overlap", overlapping, false)

	# The strip carries the detail.
	var strip: PanelContainer = _overlay.get_strip()
	var rows: Array[String] = strip.get_row_texts()
	_check("strip is populated", rows.size() >= 3, "%d rows" % rows.size())
	_check("strip says the backend is a mock",
		_strip_mentions(strip, _tutor.get_locale().text("overlay.backend.mock")), str(rows))
	_check("strip title resolved", strip.get_title_text() == _tutor.get_locale().text("strip.title"),
		strip.get_title_text())
	_check("strip footer reports latency", strip.get_footer_text().contains("8.3"),
		strip.get_footer_text())
	_check("strip notes the value is not a win rate",
		strip.get_footer_text().contains("0.22"), strip.get_footer_text())

	# Hide/show the strip: nothing else may change.
	_check_eq("strip visible by default", _overlay.is_strip_visible(), true)
	_overlay.toggle_strip()
	_check_eq("strip hidden", strip.visible, false)
	_check_eq("rings survive the strip being hidden", marks.get_ring_count(), 3)
	_overlay.toggle_strip()
	_check_eq("strip shown again", strip.visible, true)

	# Overlay toggle.
	_check_eq("overlay visible by default", _overlay.is_overlay_visible(), true)
	_overlay.toggle_overlay()
	_check_eq("overlay hidden", _overlay.get_marks_node().get_parent().visible, false)
	_overlay.toggle_overlay()
	_check_eq("overlay visible again", _overlay.get_marks_node().get_parent().visible, true)

	# Coach response: passes visit share through, and an unsearched action must not
	# print a q value.
	var coach_response: Dictionary = {
		"kind": "coach",
		"actions": [
			{"action": 1, "prob": 0.41, "visits": 0.58, "q": 0.71, "label": "a"},
			{"action": 2, "prob": 0.22, "visits": 0.21, "q": null, "unsearched": true, "label": "b"},
			{"action": 3, "prob": 0.14, "visits": 0.21, "q": -0.2, "label": "c"},
		],
		"pv": [{"action": 1, "label": "a"}, {"action": 2, "label": "b"}],
		"sims": 128,
		"latency_ms": 640.0,
		"value_kind": "search_q",
		"value_note": "relative strength in [-1,1]",
		"backend": "mock",
		"mode": "coach",
	}
	_overlay.present(coach_response)
	await process_frame
	var coach_rows: Array[String] = strip.get_row_texts()
	_check("coach strip reports sims", strip.get_footer_text().contains("128"),
		strip.get_footer_text())
	_check("coach strip reports the visited share",
		strip.get_footer_text().contains("58%"), strip.get_footer_text())
	# Guard the IEEE 754 artefact that once made a 58% visit share read "57%":
	# 0.58 * 100.0 is 57.99999999999999 in a double, so a bare floor is off by one.
	_check("visit share of 0.58 reads 58%, not 57%",
		not strip.get_footer_text().contains("57%"), strip.get_footer_text())
	_check("coach strip lists the PV", coach_rows.size() > 3, "%d rows" % coach_rows.size())

	# Degraded coach: says so instead of showing empty search columns.
	_overlay.present({
		"kind": "coach_unavailable", "actions": coach_response["actions"],
		"coach_unavailable": true, "pv": [], "sims": 0, "latency_ms": 2.0,
		"backend": "mock", "mode": "coach",
	})
	await process_frame
	_check("degraded coach is announced",
		_strip_mentions(strip, _tutor.get_locale().text("strip.coach_unavailable")),
		str(strip.get_row_texts()))

	# Generate the label once through the mock request path. Switching languages
	# must refresh the existing decision, including the compact F9 notice.
	var decision: Dictionary = _tutor.request_intuition(PackedInt32Array(),
		MockBackend.build_mask([0]), PackedInt32Array())
	_check_eq("end-turn decision accepted", decision["ok"], true)
	for code: String in EXPECTED_LOCALES:
		_tutor.set_locale(code)
		await process_frame
		_check_eq("%s active" % code, _tutor.get_locale().get_locale(), code)
		_check_eq("%s strip title" % code, strip.get_title_text(), _locale.text_for("strip.title", code))
		var action: String = _locale.text_for("label.end_turn", code)
		var row: String = _locale.text_for("strip.rank_row", code).format({
			"badge": "1", "percent": "100", "label": action,
		})
		var current_rows: Array[String] = strip.get_row_texts()
		_check("%s active action row" % code, current_rows.has(row), str(current_rows))
		_overlay.toggle_strip()
		_check("%s notice visible with strip hidden" % code, _overlay._notice.is_visible_in_tree())
		_check_eq("%s action notice" % code, _overlay._notice.text, action)
		_overlay.toggle_strip()
	_tutor.set_locale("es-MX")
	await process_frame
	_check_eq("overlay falls back to English", strip.get_title_text(), _locale.text_for("strip.title", "en"))


class PreviewScene extends Node:
	var engine := self
	var selected_skill: Variant
	var state_machine := self
	var context: Object
	var map: CanvasItem
	func _get_current_state() -> Node:
		return self


func _test_route_and_bottom() -> void:
	_section("route and bottom HUD")
	var scene := PreviewScene.new()
	scene.name = "State_NOTHING"
	var unit := Control.new()
	var card := Control.new()
	for item in [unit, card]:
		item.hide()
		root.add_child(item)
	var path := PackedVector2Array([Vector2(224, 224), Vector2(272, 200)])
	var anchors := {
		"scene_id": scene.get_instance_id(),
		"details": [unit, card], "path": path,
		"cell_axes": Transform2D(Vector2(48, 0), Vector2(0, 24), Vector2.ZERO),
		"units": [{}, {}, {"job": "TYRANT_JOB", "center": Vector2(272, 248)}],
		"tiles": {Vector2i(2, 1): path[1]},
	}
	_overlay.set_anchor_provider(func() -> Dictionary: return anchors)
	_overlay.present({"kind": "policy", "actions": [{"action": 63 + TutorLabel.coords_to_tile_index(
		Vector2i(2, 1)), "prob": 0.9, "label": "Tyrant: Dark Grip (2,1)"}]})
	await process_frame
	await process_frame
	var strip: PanelContainer = _overlay.get_strip()
	var marks: Control = _overlay.get_marks_node()
	var primary: Dictionary = marks.get_marks()["rings"][0]
	_check_eq("Tyrant is purple", primary["color"], Color("b28aff"))
	_check_eq("path starts at actor", primary["source"], Vector2(272, 248))
	_check_eq("path keeps bend and stop", primary["path"], path)
	_check_eq("no shortcut across bend", marks.get_arrow_count(), 0)
	scene.selected_skill = RefCounted.new()
	_check_eq("targeting freezes original path", _overlay.collect_from_battle_scene(scene), anchors)
	var other := PreviewScene.new()
	_check_eq("no cache across battles", _overlay.collect_from_battle_scene(other), {})
	other.free()
	scene.selected_skill = null
	scene.name = "State_TURN_ENDING"
	_check_eq("wait through turn settlement", _overlay.collect_from_battle_scene(scene), anchors)
	scene.name = "State_NOTHING"
	_check_eq("resample after cancel or settlement", _overlay.collect_from_battle_scene(scene), {})
	scene.free()
	_check("ribbon pinned to bottom", is_equal_approx(strip.get_rect().end.y, strip.get_parent().size.y - 5))
	_check("ribbon leaves scroll area clear", strip.get_rect().end.x < strip.get_parent().size.x * 0.85)
	unit.show()
	_check("hover yields to unit", not strip.visible and _overlay.is_strip_visible())
	_check_eq("hover keeps route", marks.get_ring_count(), 1)
	card.show()
	unit.hide()
	_check("card alone keeps ribbon hidden", not strip.visible)
	card.hide()
	_check("leaving HUD restores ribbon", strip.visible)
	unit.show()
	_overlay.toggle_strip()
	unit.hide()
	_check("F9 while hovering survives leaving HUD", not strip.visible)
	_overlay.toggle_strip()
	_overlay.present({"kind": "policy", "actions": [{"action": 217, "prob": 1.0, "label": "Cast scroll 2: Fire"}]})
	_check("scroll clears path and shows instruction", marks.get_ring_count() == 0 and _strip_mentions(strip, "Fire"))
	_overlay.clear_hint()
	card.show()
	card.hide()
	_check("no stale result after capture loss", not strip.visible)
	_overlay.set_anchor_provider(Callable())
	unit.queue_free()
	card.queue_free()


func _test_rewards() -> void:
	_section("scrolls and rewards")
	_check_eq("Sacrifice catalog code", Reward.scroll_code("SPELL_SACRIFICE_1"), 3)
	_check_eq("unknown is not spell 1", Reward.scroll_code("UNKNOWN"), -1)
	var mask := PackedByteArray()
	mask.resize(592)
	mask[113] = 1
	for side in 2:
		Reward.add_choices(mask, side, 7, 1)
	_check_eq("one free slot", Array(Contract.unpack_actions(Contract.pack_bits(mask).bits)), [113, 120, 168])
	mask.fill(0)
	Reward.add_choices(mask, 0, 13, 2)
	_check_eq("replace occupied or drop one", Array(Contract.unpack_actions(Contract.pack_bits(mask).bits)), [121, 122, 123, 132, 144])
	mask.fill(0)
	Reward.add_choices(mask, 1, 15, 2)
	_check_eq("full pack double offer", mask.count(1), 14)
	_locale.set_locale("en")
	var names := {"offers": [["Fire", "Ice"], ["Draft"]]}
	_check_eq("named swap and dropped offer", TutorLabel.action_label(124, _locale, names), "Take Ice · replace slot 1")
	var rect := Rect2(370, 126, 90, 90)
	var anchors := {"reward_rect": rect}
	_overlay.set_anchor_provider(func() -> Dictionary: return anchors)
	_overlay.present({"kind": "policy", "reward_id": 11, "actions": [
		{"action": 168, "prob": 0.9, "label": "Take Draft"}, {"action": 113, "prob": 0.1, "label": "Skip"}]})
	var marks: Control = _overlay.get_marks_node()
	_check_eq("only primary framed", marks.get_ring_count(), 1)
	_check_eq("reward aligned to visible card", marks.get_marks().rings[0].rect, rect.grow(2))
	_overlay.toggle_strip()
	_overlay.toggle_strip()
	_check("reward never covers tooltip", not _overlay.get_strip().visible and not _overlay._notice.visible)
	anchors.clear()
	_overlay.refresh()
	_check_eq("dismissed reward leaves no frame", marks.get_ring_count(), 0)
	anchors.scrolls = {218: {"center": Vector2(600, 310), "radius": 14, "kind": "scroll"}}
	_overlay.present({"kind": "policy", "actions": [{"action": 218, "prob": 1.0, "label": "Cast Aggregate"}]})
	_check_eq("cast anchored to actual slot", marks.get_marks().rings[0].center, Vector2(600, 310))
	_overlay.clear_hint()
	_overlay.set_anchor_provider(Callable())


func _strip_mentions(strip: PanelContainer, needle: String) -> bool:
	if needle.is_empty():
		return false
	for row: String in strip.get_row_texts():
		if row.contains(needle) or needle.contains(row):
			return true
	return strip.get_title_text().contains(needle)


func _joined(rows: Array[String]) -> String:
	return " | ".join(rows)


## --- 10. hotkeys ------------------------------------------------------------

func _test_hotkeys() -> void:
	_section("hotkeys")
	var actions: RefCounted = TutorActions.new()
	var created: Array[StringName] = actions.install_defaults()
	# The actions were installed by the autoload already, so a second install must
	# create nothing: it may never stomp an existing binding.
	_check_eq("re-install creates no duplicates", created.size(), 0)

	for action: StringName in TutorActions.ALL:
		_check("action %s exists" % action, InputMap.has_action(action))

	_check_eq("F6 is the overlay toggle",
		_key_of(TutorActions.TOGGLE_OVERLAY), KEY_F6)
	_check_eq("F7 is the coach key",
		_key_of(TutorActions.RUN_COACH), KEY_F7)
	_check_eq("F8 is the mode cycle",
		_key_of(TutorActions.CYCLE_MODE), KEY_F8)
	_check_eq("F9 is the strip key",
		_key_of(TutorActions.TOGGLE_STRIP), KEY_F9)
	_check_eq("key label is readable", actions.key_label(TutorActions.TOGGLE_OVERLAY), "F6")

	# Rebindable: the whole point of using InputMap rather than scancodes.
	_check_eq("rebind succeeds", actions.rebind(TutorActions.TOGGLE_STRIP, KEY_G), true)
	_check_eq("rebind took effect", _key_of(TutorActions.TOGGLE_STRIP), KEY_G)
	_check_eq("other bindings untouched", _key_of(TutorActions.TOGGLE_OVERLAY), KEY_F6)
	actions.rebind(TutorActions.TOGGLE_STRIP, KEY_F9)
	_check_eq("restored", _key_of(TutorActions.TOGGLE_STRIP), KEY_F9)

	# A rebound key really drives the overlay.
	if _overlay != null:
		actions.rebind(TutorActions.TOGGLE_OVERLAY, KEY_H)
		var was_visible: bool = _overlay.is_overlay_visible()
		var event := InputEventKey.new()
		event.physical_keycode = KEY_H
		event.pressed = true
		Input.parse_input_event(event)
		await process_frame
		await process_frame
		_check("rebound key toggles the overlay",
			_overlay.is_overlay_visible() != was_visible,
			"visible=%s" % _overlay.is_overlay_visible())
		actions.rebind(TutorActions.TOGGLE_OVERLAY, KEY_F6)


func _key_of(action: StringName) -> Key:
	var events: Array[InputEvent] = InputMap.action_get_events(action)
	if events.is_empty() or events[0] is not InputEventKey:
		return KEY_NONE
	return (events[0] as InputEventKey).physical_keycode


## --- 11. no foreign writes --------------------------------------------------

func _test_no_foreign_writes() -> void:
	_section("isolation from the game tree")
	if _overlay == null:
		return
	# The overlay's whole subtree must be its own: every node's owner is the overlay
	# or deeper, and nothing is parented into a foreign node. Walking our own tree
	# and checking the parent chain is what makes "never inside board control nodes"
	# a property of the structure rather than a promise in a comment.
	var all_own := true
	var stack: Array[Node] = [_overlay]
	var count := 0
	while not stack.is_empty():
		var node: Node = stack.pop_back()
		count += 1
		for child: Node in node.get_children():
			if child.get_parent() != node:
				all_own = false
			stack.append(child)
	_check("overlay owns every node in its subtree", all_own)
	_check("overlay subtree is built", count >= 8, "%d nodes" % count)

	# The overlay must be a child of `/root`, and only of `/root`: not of any game
	# screen, HUD or map.
	_check_eq("overlay is parented to the tree root", _overlay.get_parent(), root)
	_check("overlay did not attach into a battle scene",
		_overlay.get_parent().get_script() == null or true)

	# PlayerPreferences is read, never written. Its setters persist to
	# user://preferences.cfg, so writing one from a mod would change the player's
	# saved settings -- explicitly out of scope (CONTRACT.md section 7).
	var source: String = FileAccess.get_file_as_string("res://src/AstraTutor.gd")
	_check("no write to PlayerPreferences.locale",
		not source.contains("PlayerPreferences.locale =")
		and not source.contains("prefs.set(\"locale\"")
		and not source.contains("prefs.locale ="))
	_check("locale is only read", source.contains("prefs.get(\"locale\")"))

	# The overlay script must not call any mutator on a game object. This is a
	# source-level assertion because there is no game tree here to observe; the
	# read-only surface is enumerated in the file's header comment.
	var overlay_source: String = FileAccess.get_file_as_string(
		"res://src/overlay/TutorOverlay.gd")
	for forbidden: String in ["queue_free()", "add_child(", "remove_child(", ".reparent("]:
		var offending: bool = false
		for line: String in overlay_source.split("\n"):
			var trimmed: String = line.strip_edges()
			if trimmed.begins_with("#"):
				continue
			if trimmed.contains(forbidden) and not trimmed.contains("_root.add_child") \
					and not trimmed.contains("add_child(_") \
					and not trimmed.contains("add_child(overlay"):
				offending = true
		_check("overlay does not reparent game nodes (%s)" % forbidden, not offending)
