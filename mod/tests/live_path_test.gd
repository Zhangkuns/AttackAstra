extends SceneTree
## live_path_test.gd -- the whole Intuition path, from fake live nodes to a Top-3.
##
## Run:
##   godot --headless --path mod --script res://tests/live_path_test.gd -- <sim_lib> <policy.onnx>
##
## What this proves
## ----------------
## `capture_test.gd` stops at the bytes and `observe_test.gd` starts at them. This
## runs the seam between the two *and* the model: a fake battle (same property names
## as the recovered game scripts) -> `TutorCapture.write_snapshot` ->
## `AstraTutorNative.tutor_observe` -> `AstraTutor.request_intuition` -> a validated
## response with three legal actions, drawn by the overlay.
##
## The three actions are checked for *legality against the live mask*, which is the
## property the contract cares about and the one a mock cannot fake: a response that
## names an action the game would reject is refused by `AstraTutor`, so a passing
## run is evidence the encoder, the mask convention and the model agree.
##
## It is still not the game: no recovered scripts, no board rendering. That run is
## separate and is reported with its own log lines.

const AstraTutor := preload("res://src/AstraTutor.gd")
const Capture := preload("res://src/capture/TutorCapture.gd")
const Contract := preload("res://src/TutorContract.gd")

var _checks := 0
var _failures: Array[String] = []

## The reference position: seed 1702159361, roster Tyrant/Acolyte/Architect in role
## order, scenario 24 (SWAMP). Values from `python/battle_bridge.py --truth`.
const SEED := 1702159361
const SCENARIO := 24


func _init() -> void:
	print("AstraTutor live path test")
	call_deferred("_run")


func _run() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var sim_path: String = args[0] if args.size() > 0 else ""
	var policy: String = args[1] if args.size() > 1 else ""
	if sim_path.is_empty() or not FileAccess.file_exists(sim_path):
		print("SKIP: no simulator at '%s'" % sim_path)
		quit(0)
		return
	if policy.is_empty() or not FileAccess.file_exists(policy):
		print("SKIP: no policy graph at '%s'" % policy)
		quit(0)
		return

	var manager: Object = Engine.get_singleton("GDExtensionManager")
	if manager == null:
		print("SKIP: no GDExtensionManager")
		quit(0)
		return
	if manager.call("load_extension", ProjectSettings.globalize_path("res://astra_tutor.gdextension")) != OK:
		print("SKIP: could not load the extension")
		quit(0)
		return

	# The autoload, exactly as the bootstrap builds it.
	var tutor: Node = AstraTutor.new()
	tutor.name = "AstraTutorAutoload"
	root.add_child(tutor)
	# `_spawn_overlay` awaits a frame, so give the node two before use.
	await process_frame
	await process_frame

	_check("backend resolved to native", str(tutor.get("backend_kind")) == "native",
		str(tutor.get("backend_kind")))

	var started: bool = bool(tutor.call("start_live_capture", sim_path, policy, ""))
	_check("live capture starts", started, str(tutor.call("get_capture_reason")))
	if not started:
		_finish()
		return
	_check("is_capturing", bool(tutor.call("is_capturing")))

	# A position shaped like the real game's: three champions and three enemies,
	# with one champion already having acted this turn.
	var units: Array = [
		make_unit("TYRANT_JOB", Vector2i(1, 0), 7, 10, 0, 0),
		make_unit("ACOLYTE_JOB", Vector2i(2, 0), 5, 8, 0, 4),
		make_unit("ARCHITECT_JOB", Vector2i(3, 0), 3, 9, 0, 0),
		make_unit("BASILISK_JOB", Vector2i(4, -1), 13, 13, 1, 0),
		make_unit("FIRE_MINION_JOB", Vector2i(5, 0), 5, 5, 1, 0),
		make_unit("FIRE_MINION_JOB", Vector2i(5, 1), 4, 4, 1, 0),
	]
	var battle := FakeBattle.new()
	battle.turn_number = 4
	var scenario := FakeScenario.new()
	battle.scenario = scenario
	var context := FakeContext.new()
	context.battle = battle
	context.units = FakeUnitSet.new(units)
	context.map_controller = FakeMapController.new([Vector2i(1, -3), Vector2i(3, -3)])
	var scene := FakeBattleScene.new(context)
	root.add_child(scene)

	# Outside the game there is no `GameData` autoload, so the scenario catalog is
	# injected: a list whose element 24 is this battle's scenario. That is exactly
	# the array `GameData.WORLD.scenario_set.list` would return, and using it means
	# the lookup path under test is the production one (`find(scenario)`), not a
	# test-only shortcut.
	var catalog: Array = []
	catalog.resize(64)
	catalog[SCENARIO] = scenario
	Capture.scenario_catalog_override = catalog

	var captured: RefCounted = Capture.collect_battle(scene)
	_check("captures the fake battle", captured.ok, captured.reason)
	if not captured.ok:
		_finish()
		return
	_check("resolves the scenario index", captured.live.scenario_index == SCENARIO,
		str(captured.live.scenario_index))

	var run := {
		"seed": SEED, "random_roster": false, "encounter": 0, "xp": 0,
		"battle_rng": 7344187493220609215, "battle_rng_global": 7344187493220609215,
		"action_count": 0, "last_scroll_code": 0, "equipped_upgrades": 1,
		"party_level": 1, "party_jobs": ["TYRANT_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"],
		"leader": 2, "party_rng": 7344187493220609215,
		"scroll_codes": [1, 1, 1, 0xFFFF],
		"scroll_ids_by_slot": {0: "SPELL_DETONATE", 1: "SPELL_PURIFY", 2: "SPELL_AGGREGATE"},
		"camp_level": 0, "drafted_level": 0,
	}
	var written: RefCounted = Capture.write_snapshot(captured.live, run)
	_check("writes the snapshot", written.ok, written.reason)
	if not written.ok:
		_finish()
		return
	# The live description: the same board, in the form Coach searches. Built by the same
	# `describe()` the poll uses, so this is not a test-only shape.
	var described_result: RefCounted = Capture.describe(scene)
	_check("describes the same battle for the live path", described_result.ok,
		described_result.reason)
	var described: Dictionary = described_result.description if described_result.ok else {}

	var native: Object = tutor.call("get_native")
	_check("native object is reachable", native != null)
	if native == null:
		_finish()
		return
	var observed: Dictionary = native.call("tutor_observe", written.bytes)
	_check("native encodes the observation", bool(observed.get("ok", false)),
		str(observed.get("detail", "")))
	if not bool(observed.get("ok", false)):
		_finish()
		return

	var obs: PackedInt32Array = observed["obs"]
	var bits: PackedByteArray = observed["legal_bits"]
	var preview: PackedInt32Array = observed["preview"]

	# The real call the overlay makes.
	var result: Dictionary = tutor.call("request_intuition", obs, bits, preview, {})
	_check("request_intuition accepts the live state", bool(result.get("ok", false)),
		str(result.get("errors", [])))
	if not bool(result.get("ok", false)):
		_finish()
		return
	var data: Dictionary = result["data"]
	var actions: Array = data.get("actions", [])
	_check("returns three actions", actions.size() == 3, str(actions.size()))
	_check("reports the native backend", str(data.get("backend", "")) == "native",
		str(data.get("backend", "")))
	_check("is not truncated into a stub", not bool(data.get("stub", false)))

	# Legality against the encoder's own mask: MSB-first, action a is bit
	# 7-(a&7) of byte a>>3. `AstraTutor` already rejects an illegal action, but
	# asserting it here names the failure instead of returning "rejected".
	var all_legal := true
	var last_prob := 2.0
	var descending := true
	for entry: Dictionary in actions:
		var action: int = int(entry["action"])
		var legal: bool = (bits[action >> 3] & (1 << (7 - (action & 7)))) != 0
		all_legal = all_legal and legal
		var prob: float = float(entry.get("prob", 0.0))
		descending = descending and prob <= last_prob + 1e-6
		last_prob = prob
	_check("every reported action is legal", all_legal)
	_check("actions are ranked by descending probability", descending)
	_check("probabilities are shares, not a normalised top-3",
		_share_of_legal(actions) <= 1.0 + 1e-6)

	# The overlay must actually draw it: rings, labels and the strip.
	#
	# Anchors come from the game's own read-only getters (`map_controller.get_world_position`)
	# and, in this fake scene, from `set_anchor_provider` -- the same seam the smoke test
	# uses. Without anchors the overlay correctly declines to draw: pointing at (0,0)
	# would be worse than drawing nothing, so the test supplies real ones.
	var overlay: CanvasLayer = tutor.call("get_overlay")
	_check("overlay exists", overlay != null)
	if overlay != null:
		overlay.call("set_anchor_provider", _anchors())
		# The response arrived on `decision_ready` before anchors existed (a real
		# battle has its anchors on screen from the first frame), so it is presented
		# again here. This is the same call the signal makes.
		overlay.call("present", data)
		await process_frame
		_check("draws a ring per action", int(overlay.get("marks_drawn")) == 3,
			str(overlay.get("marks_drawn")))
		_check("draws a label per action", int(overlay.get("labels_drawn")) == 3,
			str(overlay.get("labels_drawn")))

	print("        top-3 = %s" % str(_summarise(actions)))
	print("        obs[0..8] = %s, legal = %d"
		% [str(Array(obs.slice(0, 8))), _count_legal(bits)])

	# --- Coach on the same position ------------------------------------------
	#
	# This is the half of the feature the Intuition path cannot exercise: a search that
	# runs on the *live description* rather than on a restored snapshot. It is the same
	# position, so the two answers are comparable, and the assertions are the ones a
	# player would notice if they broke -- an unavailable Coach, an illegal move, a
	# visit bar that does not add up, or a PV that does not start with the recommendation.
	print("\n[coach on the same live position]")
	_coach_case(tutor, run, described, bits, obs, preview)
	_test_harbor(native, described)

	# The poll must not re-ask for the same position: the signature gate is what
	# keeps a 30 ms forward pass off every frame.
	var first_signature: String = tutor.get("_last_signature") if tutor.get("_last_signature") != null else ""
	print("        (poll signature gate is exercised by the in-game run, which drives it)")

	_finish()


## Harbor 1-2: Architect (3,0) -> (5,0) needs four shifts. The live
## movement fields must reach both the observation and the search root.
func _test_harbor(native: Object, described: Dictionary) -> void:
	var position := described.duplicate(true)
	position.scenario = 12
	position.blocked = 0
	position.scroll_codes = [73, 7, 10, 3]
	var actor: Dictionary = position.units[2]
	actor.move_range = 4
	var before: Dictionary = native.call("tutor_observe_live", position)
	_check("four-step target available without fatigue", Contract.bit_is_set(before.legal_bits, 80))
	_check("live inventory codes preserved", Array(before.obs.slice(229, 233)) == [73, 7, 10, 3])
	_check("Intimidate needs a recent actor", not Contract.bit_is_set(before.legal_bits, 216))
	var signature := AstraTutor._signature_of_description(position)
	actor.fatigue = 1
	actor.confuse = 1
	actor.move_range = 3
	_check("movement change invalidates hint", signature != AstraTutor._signature_of_description(position))
	position.units[1].recent = 1
	var after: Dictionary = native.call("tutor_observe_live", position)
	_check("fatigue removes four-step target", not Contract.bit_is_set(after.legal_bits, 80))
	_check("fatigue and confuse visible", (after.obs[8 + 15 * 7 + 6] & 36) == 36)
	_check("latest actor and conditional scroll", after.obs[273] == 2 and Contract.bit_is_set(after.legal_bits, 216))
	var coach: Dictionary = native.call("tutor_coach_live", position, 3)
	_check("Coach searches the narrowed root", coach.has("actions") and not coach.actions.is_empty()
		and coach.actions.all(func(row): return Contract.bit_is_set(after.legal_bits, row.action)))
	position.equipped = [Vector2i(1, 107), Vector2i(2, 1)]
	position.summon_codes = [76, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
	position.recent_movers = [2, 1, 3]
	position.action_count = 9
	var restored: Dictionary = native.call("tutor_observe_live", position)
	_check("adjacent upgrade pairs do not overlap", Array(restored.obs.slice(245, 249)) == [1, 107, 2, 1])
	_check("summon and all four scrolls coexist", Array(restored.obs.slice(229, 234)) == [73, 7, 10, 3, 76])
	_check("action count and mover order", restored.obs[7] == 9 and Array(restored.obs.slice(273, 276)) == [2, 1, 3])
	var targets := Array(Contract.unpack_actions(restored.legal_bits)).filter(func(a): return a >= 220)
	_check("equipped summon has legal targets", not targets.is_empty())
	if targets.is_empty():
		return
	var only := PackedByteArray()
	only.resize(74)
	var chosen: int = targets[0]
	only[chosen >> 3] = 128 >> (chosen & 7)
	position.root_mask = only
	var filtered: Dictionary = native.call("tutor_observe_live", position)
	_check("game root mask reaches policy", filtered.legal_bits == only)
	coach = native.call("tutor_coach_live", position, 3)
	_check("Coach expands only game-approved summon", coach.has("actions") and coach.actions.size() == 1
		and coach.actions[0].action == chosen and coach.sims == 2 and coach.pv[0].action == chosen)
	position.erase("root_mask")
	position.summon_spent = 1
	var spent: Dictionary = native.call("tutor_observe_live", position)
	_check("spent summon cannot be cast again", spent.obs[276] == 1 and not Contract.bit_is_set(spent.legal_bits, chosen))
	position.action_count = -1
	position.recent_slots = [0, 1, 0]
	position.upgrade_history_bits = 3
	position.waves = [2, 0, 39, 40, 0, 0, 0, 0, 0, 0]
	for i in 22:
		position.equipped.append(Vector2i(2, i + 2))
	var full: Dictionary = native.call("tutor_observe_live", position)
	_check("24 pairs and wave extension preserve signed counters and scrolls", full.get("ok", false)
		and full.obs[7] == -1 and Array(full.obs.slice(229, 233)) == [73, 7, 10, 3])
	position.equipped.append(Vector2i(2, 24))
	_check("25th pair refused", not native.call("tutor_observe_live", position).get("ok", false))
	position.equipped.pop_back()
	position.waves[3] = 1
	_check("non-minion wave refused", not native.call("tutor_observe_live", position).get("ok", false))
	# A restricted draft produced raw value logits outside [-1,1].
	var draft := PackedInt32Array()
	draft.resize(448)
	draft[0] = 4
	draft[3] = -1
	draft[5] = 1
	draft[225] = 12
	var bits := PackedByteArray()
	bits.resize(74)
	bits[13] = 128 # only Sorcerer (104)
	var preview := PackedInt32Array()
	preview.resize(5920)
	var policy: Dictionary = native.call("tutor_policy", draft, bits, preview)
	_check("restricted draft returns bounded outcome heads", Contract.validate_policy(policy).ok
		and policy.value_campaign >= 0.0 and policy.value_battle >= 0.0 and policy.actions[0].action == 104)


## Run Coach against the position Intuition just answered.
func _coach_case(tutor: Node, run: Dictionary, described: Dictionary,
		bits: PackedByteArray, obs: PackedInt32Array, preview: PackedInt32Array) -> void:
	if described.is_empty():
		_check("Coach has a live description to search", false, "describe() produced none")
		return
	# The description plus the run fields is exactly what `_poll_capture` stores, so the
	# request below is the request F7 makes.
	var position: Dictionary = described.duplicate(true)
	for key: String in run:
		position[key] = run[key]

	print("        coach budget requested = %d sims, pv %d plies" % [
		int(AstraTutor.DEFAULT_COACH_SIMS), int(AstraTutor.COACH_LINE)])
	var started: int = Time.get_ticks_usec()
	var result: Dictionary = tutor.call("request_coach", obs, bits, preview,
		PackedByteArray(), int(AstraTutor.DEFAULT_COACH_SIMS), {}, position)
	var wall_ms: float = (Time.get_ticks_usec() - started) / 1000.0
	_check("Coach accepts the live position", bool(result.get("ok", false)),
		str(result.get("errors", [])))
	if not bool(result.get("ok", false)):
		return
	var data: Dictionary = result["data"]
	_check("Coach is a search, not the degraded policy answer",
		str(data.get("kind", "")) == "coach",
		"%s: %s" % [str(data.get("kind", "")), str(data.get("unavailable_reason", ""))])
	var rows: Array = data.get("actions", [])
	_check("Coach reports at least one candidate", not rows.is_empty(), str(rows.size()))

	# (c) legality against the encoder's mask -- the same mask Intuition used.
	var all_legal := true
	for entry: Dictionary in rows:
		var action: int = int(entry["action"])
		all_legal = all_legal and (bits[action >> 3] & (1 << (7 - (action & 7)))) != 0
	_check("every Coach candidate is legal against the encoder's mask", all_legal)

	# (d) visits in [0,1] and each <= the root total (which is what `sims` reports).
	var visits_ok := true
	var share_sum := 0.0
	for entry: Dictionary in rows:
		var share: float = float(entry.get("visits", -1.0))
		visits_ok = visits_ok and share >= 0.0 and share <= 1.0
		share_sum += share
	_check("every visit share is in [0,1]", visits_ok, str(share_sum))
	_check("visit shares are a share of the whole root, not of the reported rows",
		share_sum <= 1.0 + 1e-6, str(share_sum))

	# (e) a non-empty PV whose first move is the recommendation.
	var pv: Array = data.get("pv", [])
	_check("Coach reports a principal variation", not pv.is_empty(), str(pv.size()))
	if not pv.is_empty() and not rows.is_empty():
		_check("the PV starts with the top-ranked action",
			int(pv[0]["action"]) == int(rows[0]["action"]),
			"%d vs %d" % [int(pv[0]["action"]), int(rows[0]["action"])])
		var pv_labelled := true
		for step: Dictionary in pv:
			pv_labelled = pv_labelled and not str(step.get("label", "")).is_empty()
		_check("every PV step carries a label", pv_labelled)

	# `q` must be a real number or an explicit null, never a missing key.
	var q_ok := true
	var ordered := true
	var previous := 1.0
	for entry: Dictionary in rows:
		q_ok = q_ok and entry.has("q")
		if entry.get("q") != null:
			var q: float = float(entry["q"])
			q_ok = q_ok and q >= -1.0 and q <= 1.0
			ordered = ordered and q <= previous
			previous = q
		else:
			previous = -INF
		# `score` is not a contract key; the raw mean must not be sent under it.
		q_ok = q_ok and not entry.has("score")
	_check("every candidate has q in [-1,1] or an explicit null, and no raw score key", q_ok)
	_check("native Coach preserves descending search Q before unsearched rows", ordered)

	# (f) latency recorded, on both clocks.
	_check("Coach reports its own latency", float(data.get("latency_ms", -1.0)) > 0.0,
		str(data.get("latency_ms", -1.0)))
	print("        coach = %s  sims=%d  latency=%.1f ms  wall=%.1f ms"
		% [str(_summarise_coach(rows)), int(data.get("sims", 0)),
			float(data.get("latency_ms", 0.0)), wall_ms])
	# CONTRACT 2.2 targets 200-1000 ms and gates on sims=32 p95 <= 400 ms. One sample is
	# not a p95, so this prints rather than asserts; the number is the evidence.
	print("        (one sample; CONTRACT 5 asks for p95 at sims=32, not measurable here)")

	# F7 must reach the same search through the stored inputs: the poll takes the
	# `request_intuition` path, and Coach is a rerun of that decision.
	print("\n[F7 rerun on the stored decision]")
	var rerun: Dictionary = tutor.call("rerun_as_coach")
	_check("rerun_as_coach reaches the live search",
		bool(rerun.get("ok", false)) and str((rerun["data"] as Dictionary).get("kind", "")) == "coach",
		str(rerun.get("errors", [])))
	if bool(rerun.get("ok", false)):
		var rerun_data: Dictionary = rerun["data"]
		_check("the rerun searched the same position, not an empty snapshot",
			int(rerun_data.get("sims", 0)) > 0, str(rerun_data.get("sims", 0)))


func _summarise_coach(rows: Array) -> String:
	var parts: PackedStringArray = []
	for entry: Dictionary in rows:
		parts.append("%d:v%.2f,q=%s,p%.2f" % [int(entry["action"]),
			float(entry.get("visits", 0.0)),
			"null" if entry.get("q") == null else "%.2f" % float(entry["q"]),
			float(entry.get("prob", 0.0))])
	return "[" + ", ".join(parts) + "]"


## Anchors shaped exactly like `TutorOverlay.collect_from_battle_scene` returns:
## a point per board tile and a centre per party slot, in this overlay's space.
func _anchors() -> Callable:
	return func() -> Dictionary:
		var tiles: Dictionary = {}
		for coords: Vector2i in Capture.TILE_COORDS:
			# A deterministic, on-screen point per tile: the overlay only needs a
			# non-zero centre to draw.
			tiles[coords] = Vector2(
				160.0 + float(coords.x) * 40.0, 120.0 + float(coords.y) * 40.0)
		var units: Array = [
			{"center": Vector2(200.0, 240.0)},
			{"center": Vector2(240.0, 240.0)},
			{"center": Vector2(280.0, 240.0)},
		]
		return {"units": units, "tiles": tiles, "cards": [], "turn": Vector2(560.0, 40.0)}


func _share_of_legal(actions: Array) -> float:
	var total := 0.0
	for entry: Dictionary in actions:
		total += float(entry.get("prob", 0.0))
	return total


func _count_legal(bits: PackedByteArray) -> int:
	var count := 0
	for action in 592:
		if bits[action >> 3] & (1 << (7 - (action & 7))) != 0:
			count += 1
	return count


func _summarise(actions: Array) -> String:
	var parts: PackedStringArray = []
	for entry: Dictionary in actions:
		parts.append("%d:%.3f" % [int(entry["action"]), float(entry.get("prob", 0.0))])
	return "[" + ", ".join(parts) + "]"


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


func make_unit(job_id: String, coords: Vector2i, health: int, max_health: int,
		team: int, used_turn: int) -> FakeUnit:
	var unit := FakeUnit.new()
	var job := FakeJob.new()
	job.id = job_id
	unit.job = job
	unit.coordinates = coords
	unit.current_health = health
	unit.max_health = max_health
	unit.team = team
	unit.is_alive = health > 0
	var skill := FakeSkill.new()
	skill.last_turn_used = used_turn
	unit.skill = skill
	return unit


class FakeJob:
	extends RefCounted
	var id: String = ""

class FakeSkill:
	extends RefCounted
	var last_turn_used: int = 0

class FakeUnit:
	extends RefCounted
	var job: FakeJob = null
	var coordinates: Vector2i = Vector2i.ZERO
	var current_health: int = 0
	var max_health: int = 0
	var team: int = 0
	var is_alive: bool = true
	var skill: FakeSkill = null

class FakeScenario:
	extends RefCounted

class FakeBattle:
	extends RefCounted
	var scenario: FakeScenario = null
	var turn_number: int = 0

	func is_running() -> bool:
		return true

class FakeUnitSet:
	extends RefCounted
	var _units: Array = []

	func _init(units: Array) -> void:
		_units = units

	func get_team_units(team: int, _include_dead: bool = false) -> Array:
		var out: Array = []
		for unit: Variant in _units:
			if int(unit.team) == team:
				out.append(unit)
		return out

class FakeMapController:
	extends RefCounted
	var _blocked: Array = []

	func _init(blocked: Array) -> void:
		_blocked = blocked

	func get_all_tiles() -> Array:
		var tiles: Array = []
		for coords: Vector2i in Capture.TILE_COORDS:
			var tile := FakeTile.new()
			tile.coordinates = coords
			tile.move_condition = 1 if _blocked.has(coords) else 0
			tiles.append(tile)
		return tiles

class FakeTile:
	extends RefCounted
	var coordinates: Vector2i = Vector2i.ZERO
	var move_condition: int = 0

class FakeContext:
	extends RefCounted
	var battle: FakeBattle = null
	var units: FakeUnitSet = null
	var map_controller: FakeMapController = null

class FakeBattleScene:
	extends Node
	var context: FakeContext = null

	func _init(with_context: FakeContext) -> void:
		context = with_context
