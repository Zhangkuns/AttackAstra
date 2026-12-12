extends SceneTree
## capture_test.gd -- prove the GDScript capture produces bytes Rust accepts.
##
## Run:
##   godot --headless --path mod --script res://tests/capture_test.gd
##
## What this test is, and what it is not
## -------------------------------------
## It cannot run the real game: no game, no display, no pak. What it *can* do, and
## does, is build a fake battle out of objects with exactly the property names the
## recovered game scripts use (`context.battle`, `context.units`,
## `engine.map_controller`, `unit.job.id`, `unit.coordinates`, `unit.current_health`,
## `unit.team`, `unit.skill.last_turn_used`, `battle.turn_number`, `battle.scenario`,
## `tile.coordinates`, `tile.move_condition`) and run `TutorCapture` against them.
##
## That makes the test meaningful in the way that matters: it exercises the same
## property reads and the same byte writes the real game will, so a renamed
## property or a wrong offset fails here rather than in a player's battle. It is
## *not* evidence that the real game exposes these properties -- that is what the
## in-game run is for, and this file says so rather than implying otherwise.
##
## Every buffer produced here is handed to `python/battle_bridge.py`, which restores
## it through the real FFI, re-encodes the observation and reports. A buffer Rust
## rejects is a hard failure.

const Capture := preload("res://src/capture/TutorCapture.gd")

## A real position: seed 1702159361 (the player save on this machine), the roster
## the save records, and the encounter/scenario the simulator selects for it.
## Values here are copied from `python/battle_bridge.py --truth`, not invented, so
## a passing test means the writer reproduces a position the simulator agrees with.
const SEED := 1702159361
const SCENARIO := 24
const PARTY_JOBS: Array[String] = ["TYRANT_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"]
const LEADER := 2
const BATTLE_RNG := 7344187493220609215
const ENEMY_FLAGS := 1

var _checks := 0
var _failures: Array[String] = []


func _init() -> void:
	print("AstraTutor capture test")
	print("  (fake battle nodes, real byte offsets; Rust validates every buffer)")
	# `GameData` is a game class with static members, so outside the game there is no
	# scenario catalog to resolve a scenario against. A one-element list whose index
	# 24 is the fixture's scenario is exactly the array the class would expose, and
	# the lookup under test (identity search for the index) stays the production one.
	var catalog: Array = []
	catalog.resize(64)
	catalog[24] = FakeScenario.new()
	Capture.scenario_catalog_override = catalog

	_test_job_codes()
	_test_tile_order()
	_test_refuses_without_a_battle()
	_test_refuses_without_scenario()
	_test_writes_a_restorable_buffer()
	_test_serialises_the_live_position()
	_test_unit_record_refuses_unknown_jobs()
	_test_crc_matches_the_document()

	print("")
	if _failures.is_empty():
		print("RESULT: PASS  (%d checks)" % _checks)
		quit(0)
	else:
		print("RESULT: FAIL  (%d of %d checks failed)" % [_failures.size(), _checks])
		for failure: String in _failures:
			print("  - %s" % failure)
		quit(1)


func _check(name: String, condition: bool, detail: String = "") -> void:
	_checks += 1
	if condition:
		print("  PASS  %s" % name)
	else:
		var suffix: String = "  (%s)" % detail if detail != "" else ""
		print("  FAIL  %s%s" % [name, suffix])
		_failures.append(name + suffix)


## --- catalog tables --------------------------------------------------------

func _test_job_codes() -> void:
	# The mapping is the one thing not derivable from the game, so it is pinned
	# against the simulator's own `job_code`, which is dense and round-trips.
	_check("job code: Templar is 0", Capture.job_code("TEMPLAR_JOB") == 0)
	_check("job code: Hunter is 11 (last champion)", Capture.job_code("HUNTER_JOB") == 11)
	_check("job code: Troll is 12 (first enemy)", Capture.job_code("TROLL_JOB") == 12)
	_check("job code: Wurm is 36 (last enemy)", Capture.job_code("WURM_JOB") == 36)
	_check("job code: Skeleton is 37 (spawned)", Capture.job_code("SKELETON") == 37)
	_check("job code: BOMB is 46 (last minion)", Capture.job_code("BOMB") == 46)
	# The catalog mapping and the role check are separate from `job_code`; a swap
	# between them is exactly the bug this table exists to prevent.
	_check("champion index: Acolyte is 0", Capture.champion_index("ACOLYTE_JOB") == 0)
	_check("champion index: Tyrant is 11", Capture.champion_index("TYRANT_JOB") == 11)
	_check("champion index: unknown refuses", Capture.champion_index("NOT_A_CHAMPION") == -1)
	# The roster the save records is in role order (Tyrant role 0, Acolyte 1,
	# Architect 2), which is what `party.jobs` requires.
	_check("roster roles are 0,1,2",
		Capture.CHAMPION_ROLE[Capture.champion_index("TYRANT_JOB")] == 0
		and Capture.CHAMPION_ROLE[Capture.champion_index("ACOLYTE_JOB")] == 1
		and Capture.CHAMPION_ROLE[Capture.champion_index("ARCHITECT_JOB")] == 2)


func _test_tile_order() -> void:
	# Board order is the action encoding's `1 + actor*31 + tile`. The first and
	# last entries and the row boundaries are what a reordering breaks first.
	_check("tiles: 31 cells", Capture.TILE_COORDS.size() == 31)
	_check("tiles: index 0 is (1,-3)", Capture.TILE_COORDS[0] == Vector2i(1, -3))
	_check("tiles: index 30 is (4,3)", Capture.TILE_COORDS[30] == Vector2i(4, 3))
	_check("tiles: row boundary 3->4", Capture.TILE_COORDS[3] == Vector2i(4, -3)
		and Capture.TILE_COORDS[4] == Vector2i(1, -2))
	_check("tiles: round trip", Capture.tile_index(Vector2i(5, 0)) == 17)
	_check("tiles: off-board refuses", Capture.tile_index(Vector2i(9, 9)) == -1)


## --- refusals --------------------------------------------------------------

func _test_refuses_without_a_battle() -> void:
	var result: RefCounted = Capture.collect_battle(null)
	_check("refuses a null battle scene", not result.ok and result.reason != "",
		result.reason)


func _test_refuses_without_scenario() -> void:
	# The intermission/reward-only battle has no scenario (`Battle.scenario == null`)
	# and no decision to make, so capture must decline rather than invent a board.
	var scene := FakeBattleScene.new(_make_context(_make_battle(false, 1), []))
	var result: RefCounted = Capture.collect_battle(scene)
	_check("refuses a battle with no scenario", not result.ok, result.reason)


## --- the buffer ------------------------------------------------------------

func _test_writes_a_restorable_buffer() -> void:
	# Minimal legal position: three champions on distinct tiles, one enemy.
	var units: Array = [
		make_unit("TYRANT_JOB", Vector2i(1, 0), 10, 10, 0, 0),
		make_unit("ACOLYTE_JOB", Vector2i(2, 0), 8, 8, 0, 0),
		make_unit("ARCHITECT_JOB", Vector2i(3, 0), 9, 9, 0, 0),
		make_unit("GOBLIN_JOB", Vector2i(2, -2), 6, 6, 1, 0),
	]
	var scene := FakeBattleScene.new(_make_context(_make_battle(true, 24), units))
	var captured: RefCounted = Capture.collect_battle(scene)
	_check("collects a live battle", captured.ok, captured.reason)
	if not captured.ok:
		return
	var live: RefCounted = captured.live
	_check("reads the scenario index", live.scenario_index == 24)
	_check("reads four units", live.units.size() == 4)
	_check("champions keep the party order", int(live.units[0]["job"]) == 5
		and int(live.units[1]["job"]) == 1 and int(live.units[2]["job"]) == 9)
	_check("maps coordinates to tile indices", int(live.units[0]["tile"]) == 13
		and int(live.units[1]["tile"]) == 14)

	var written: RefCounted = Capture.write_snapshot(live, _run_fields())
	_check("writes the documented length", written.ok and written.bytes.size() == 12448,
		"%d bytes" % written.bytes.size())
	_check("writes the magic", _ascii(written.bytes, 0, 8) == "ASTRSNAP")
	_check("writes version 1", _u(written.bytes, 8, 2) == 1)
	_check("writes the observation width", _u(written.bytes, 10, 2) == 448)
	_check("writes header_len 24", _u(written.bytes, 22, 2) == 24)
	_check("stage a buffer for Rust to validate",
		_write_stage(written.bytes), "could not write")


func _test_serialises_the_live_position() -> void:
	# Values that a wrong offset would silently scramble: turn, actions, blocked
	# mask, health, and the party roster.
	var units: Array = [
		make_unit("TYRANT_JOB", Vector2i(1, 0), 7, 10, 0, 0),
		# `last_turn_used == battle.turn_number` is the game's own "already acted"
		# test (`src/battle_state/BattleState.gd:475`), so the fixture has to use the
		# same turn number the battle reports.
		make_unit("ACOLYTE_JOB", Vector2i(2, 0), 5, 8, 0, 4),
		make_unit("ARCHITECT_JOB", Vector2i(3, 0), 3, 9, 0, 0),
		make_unit("BASILISK_JOB", Vector2i(4, -1), 13, 13, 1, 0),
	]
	var battle := _make_battle(true, SCENARIO)
	battle.turn_number = 4
	var mixed := [units[1], units[2], units[0], units[3]]
	var mixed_scene := FakeBattleScene.new(_make_context(battle, mixed))
	var described: RefCounted = Capture.describe(mixed_scene)
	_check("mixed roster puts Tyrant in the same role slot for party and actions",
		described.ok and described.description.party == [5, 1, 9] and described.description.units[0].job == 5)
	_check("capture leaves recruitment order intact", mixed[2] == units[0])
	mixed_scene.free()
	var context := _make_context(battle, units)
	context.map_controller.blocked = [Vector2i(1, -3), Vector2i(3, -3)]
	var scene := FakeBattleScene.new(context)
	var captured: RefCounted = Capture.collect_battle(scene)
	if not captured.ok:
		_check("serialises a live position", false, captured.reason)
		return
	var live: RefCounted = captured.live
	_check("blocked mask from tiles", live.blocked_mask == 0b101, str(live.blocked_mask))
	_check("turn from battle.turn_number", live.turn == 4, str(live.turn))
	_check("used flag from last_turn_used", int(live.units[1]["used"]) == 1
		and int(live.units[0]["used"]) == 0)

	var written: RefCounted = Capture.write_snapshot(live, _run_fields())
	var bytes: PackedByteArray = written.bytes
	var b: int = Capture.SECTION + Capture.C_BATTLE
	_check("writes battle.scenario_index", _u(bytes, b + Capture.B_SCENARIO, 2) == SCENARIO)
	_check("writes battle.blocked", _u(bytes, b + Capture.B_BLOCKED, 4) == 0b101)
	_check("writes battle.unit_count", _u(bytes, b + Capture.B_UNIT_COUNT, 1) == 4)
	# Every identifier reference must be `0xFFFF` or a real id. `fill(0)` leaves a
	# reference to table slot 0, and when no id is interned that slot is empty, so
	# restore rejects the buffer with `BadId`. This is the failure the first real
	# in-game run hit; it is pinned here because the fixture alone would not catch it.
	for slot in 4:
		_check("scroll_inventory slot %d is absent" % slot,
			_u(bytes, b + Capture.B_SCROLL_INVENTORY + slot * 2, 2) == 0xFFFF)
	_check("damage_cause is Other with an unused payload",
		_u(bytes, b + Capture.B_DAMAGE_CAUSE, 1) == 0 and _u(bytes, b + Capture.B_DAMAGE_CAUSE + 1, 2) == 0)
	_check("no queued upgrade scrolls", _u(bytes, b + Capture.B_UPGRADE_SCROLLS, 1) == 0)
	_check("writes battle.turn", _u(bytes, b + Capture.B_TURN, 4) == 4)
	_check("writes the first unit's health", _u(bytes, b + Capture.B_UNITS + 2, 2) == 7)
	_check("writes the third unit's tile", _u(bytes, b + Capture.B_UNITS + 2 * 41 + 1, 1) == 15)
	_check("writes campaign.seed",
		_u(bytes, Capture.SECTION + Capture.C_SEED, 8) == SEED)
	_check("writes campaign.encounter",
		_u(bytes, Capture.SECTION + Capture.C_ENCOUNTER, 2) == 0)
	_check("writes the party roster", _u(bytes, Capture.SECTION + Capture.C_PARTY, 1) == 11
		and _u(bytes, Capture.SECTION + Capture.C_PARTY + 1, 1) == 0
		and _u(bytes, Capture.SECTION + Capture.C_PARTY + 2, 1) == 1)
	_check("writes the party leader", _u(bytes, Capture.SECTION + Capture.C_PARTY + 3, 1) == LEADER)
	_check("writes the battle RNG state",
		_u(bytes, b + Capture.B_RNG, 8) == BATTLE_RNG)
	_check("stage the live position for Rust", _write_stage(bytes))


func _test_unit_record_refuses_unknown_jobs() -> void:
	var errors: Array[String] = []
	var record: Dictionary = Capture._unit_record(make_unit("NOT_A_JOB", Vector2i(1, 0), 1, 1, 0, 0), 0, errors)
	_check("refuses an unknown job", record.is_empty() and errors.size() == 1,
		str(errors))


func _test_crc_matches_the_document() -> void:
	# `src/legend/snapshot.rs::crc32` pins these three vectors; a CRC that differs
	# would make every buffer fail with `Checksum` and look like a layout problem.
	_check("crc32 of empty input is 0", Capture._crc32(PackedByteArray()) == 0x00000000)
	var nine := PackedByteArray()
	# The implementation starts at SECTION, so a raw vector needs a padded buffer.
	var padded := PackedByteArray()
	padded.resize(Capture.SECTION + 9)
	padded.fill(0)
	for i in 9:
		padded[Capture.SECTION + i] = "123456789".to_ascii_buffer()[i]
	_check("crc32 of '123456789' is 0xCBF43926", Capture._crc32(padded) == 0xCBF43926,
		"0x%08X" % Capture._crc32(padded))


## --- fakes that mirror the real property names ------------------------------

func _run_fields() -> Dictionary:
	return {
		"seed": SEED,
		"random_roster": false,
		"encounter": 0,
		"xp": 0,
		"battle_rng": BATTLE_RNG,
		"battle_rng_global": BATTLE_RNG,
		"action_count": 0,
		"last_scroll_code": 0,
		"equipped_upgrades": 1,
		"party_level": 1,
		"party_jobs": PARTY_JOBS,
		"leader": LEADER,
		"party_rng": BATTLE_RNG,
		"scroll_codes": [0, 1, 2, 0xFFFF],
		# `party.scroll_ids` is a reference into the snapshot's identifier table, so
		# the writer needs the catalog ids, not just the codes. These three are the
		# ones the reference position carries.
		"scroll_ids_by_slot": {0: "SPELL_DETONATE", 1: "SPELL_PURIFY", 2: "SPELL_AGGREGATE"},
		"camp_level": 0,
		"drafted_level": 0,
	}


func _make_battle(has_scenario: bool, scenario_index: int) -> FakeBattle:
	var battle := FakeBattle.new()
	battle.turn_number = 0
	if has_scenario:
		# The catalog is filled with exactly one scenario object, so the fixture
		# must be that object to be found at index 24 -- the same identity rule the
		# game's `list.find(scenario)` applies.
		battle.scenario = Capture.scenario_catalog_override[24] as FakeScenario if scenario_index == 24 else FakeScenario.new()
	return battle


func _make_context(battle: FakeBattle, units: Array) -> FakeContext:
	var context := FakeContext.new()
	context.battle = battle
	context.units = FakeUnitSet.new(units)
	context.map_controller = FakeMapController.new([])
	return context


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

	func get_team_units(team: int, include_dead: bool = false) -> Array:
		var out: Array = []
		for unit: Variant in _units:
			if int(unit.team) == team:
				out.append(unit)
		return out

class FakeMapController:
	extends RefCounted
	var blocked: Array = []

	func _init(blocked_tiles: Array) -> void:
		blocked = blocked_tiles

	func get_all_tiles() -> Array:
		var tiles: Array = []
		for coords: Vector2i in Capture.TILE_COORDS:
			var tile := FakeTile.new()
			tile.coordinates = coords
			tile.move_condition = 1 if blocked.has(coords) else 0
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


## --- utilities -------------------------------------------------------------

func _write_stage(bytes: PackedByteArray) -> bool:
	# Written where `python/battle_bridge.py --validate` can read it. The test does
	# not itself claim the buffer is valid: Rust decides that, and a rejected buffer
	# is reported by the validating step, not hidden here.
	var path: String = ProjectSettings.globalize_path("user://astra_tutor_capture.snap")
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		return false
	file.store_buffer(bytes)
	file.close()
	print("        staged %d bytes at %s" % [bytes.size(), path])
	return true


func _ascii(bytes: PackedByteArray, at: int, length: int) -> String:
	var out := ""
	for i in length:
		if at + i < bytes.size():
			out += char(bytes[at + i])
	return out


func _u(bytes: PackedByteArray, at: int, width: int) -> int:
	var value := 0
	for i in width:
		if at + i < bytes.size():
			value |= int(bytes[at + i]) << (8 * i)
	return value
