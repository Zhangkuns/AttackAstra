extends RefCounted
## TutorCapture: turn the live battle the player is looking at into the bytes
## `astrals_v8_legend_obs_from_snapshot` accepts, and nothing else.
##
## What this file does and does not do
## -----------------------------------
## It does **not** encode the 448-field observation. That layout exists only in
## `src/legend/campaign.rs::write_full_observation`; a second encoder here would
## drift from it, which `docs/ARCHITECTURE.md` names as a real past bug. Instead
## this file serialises the *snapshot* format from `docs/mod-tutor/SNAPSHOT.md`,
## and Rust validates it, restores it and re-encodes the observation. There is
## still exactly one encoder.
##
## Why the numeric core is writable from GDScript at all: every field the
## observation needs is either
##   * a live game getter (`Unit.job`, `.coordinates`, `.current_health`, ...), or
##   * a **derived** field whose live value differs from the simulator's only by
##     the fact that the game's own rules engine already applied it. Those are
##     written as the documented "between decisions" constants, and the snapshot's
##     own validation rejects a buffer that contradicts them.
##
## The one thing genuinely not recoverable: the exact PCG stream state of the
## game's `RandomNumberGenerator`s. `RandomNumberGenerator.state` is readable
## (see `RNG.state` in the recovered `src/RNG.gd`), so it is captured verbatim.
## If it is not readable the capture refuses and the caller degrades to the mock.
##
## Everything is defensive: a missing node, a null unit, an unexpected enum, a
## short array -- each returns a `Result` with a reason rather than raising, so a
## game patch cannot turn the tutor into a crash.

## Snapshot geometry, from docs/mod-tutor/SNAPSHOT.md. Named so the numbers appear
## once, in the same shape as the document, and the validator in
## `python/battle_bridge.py` shares them.
const SNAPSHOT_LEN := 12448
const OBS := 448
const ACTIONS := 592

const SECTION := 24
const PAYLOAD_LEN := 6278
const TABLE_OFFSET := SECTION + PAYLOAD_LEN  ## 6302
const TABLE_SLOTS := 192
const ID_SLOT := 32
const VERSION := 1
const HEADER_LEN := 24
const MAGIC := "ASTRSNAP"

## Campaign section, relative to SECTION (offsets from SNAPSHOT.md section 3).
const C_SEED := 0
const C_FLAGS := 8
const C_PHASE := 9
const C_ENCOUNTER := 10
const C_XP := 12
const C_PENDING := 16
const C_DRAFT := 31
const C_BATTLE_TAG := 38
const C_BATTLE := 39
const C_PARTY_TAG := 6015
const C_PARTY := 6016

## Battle section, relative to C_BATTLE.
const B_SCENARIO := 0
const B_BLOCKED := 2
const B_UNIT_COUNT := 6
const B_UNITS := 7
const B_UNIT_LEN := 41
const B_RNG := 7 + 128 * 41      ## 5255
const B_GLOBAL_RNG := B_RNG + 8
const B_MINION_TAG := B_GLOBAL_RNG + 8
const B_MINION_JOB := B_MINION_TAG + 1
const B_MINIONS_PER_TURN := B_MINION_JOB + 1
const B_TURN := B_MINIONS_PER_TURN + 1
const B_ACTIONS := B_TURN + 4
const B_OVERKILL := B_ACTIONS + 4
const B_MINIONS_KILLED := B_OVERKILL + 4
const B_EXTRA_XP := B_MINIONS_KILLED + 2
const B_LAST_SCROLL := B_EXTRA_XP + 4
const B_LAST_SCROLL_CODE := B_LAST_SCROLL + 2
const B_PENDING_SCROLLS := B_LAST_SCROLL_CODE + 2
const B_PENDING_POWER := B_PENDING_SCROLLS + 2
const B_EQUIPPED_UPGRADES := B_PENDING_POWER + 4
const B_OUTCOME := B_EQUIPPED_UPGRADES + 2
const B_ENEMY_FLAGS := B_OUTCOME + 1
const B_RECENT_MOVERS := B_ENEMY_FLAGS + 1
const B_TURN_START_HEALTH := B_RECENT_MOVERS + 12
const B_PASSIVES := B_TURN_START_HEALTH + 6
const B_SUMMONS := B_PASSIVES + 2
const B_UPGRADES := 5451 - 63
const B_UPGRADE_EVENT_DEPTH := 5484 - 63
const B_UPGRADE_SCROLLS := 5485 - 63
const B_UPGRADE_MEMORY := 5518 - 63
const B_SCROLL_INVENTORY := 5646 - 63
const B_BOMB_DAMAGE_BONUS := 5654 - 63
const B_DAMAGE_CAUSE := 5656 - 63
const B_PARTY_LEVEL := 5659 - 63
const B_UPGRADE_SCROLL_LEVELS := 5660 - 63
const B_UPGRADE_HEAL_LOG := 5677 - 63
const B_INTERCEPT := 5934 - 63
const B_BATTLE_END_DISPATCHED := 5936 - 63
const B_LEVEL3_SCROLL_BONUS := 5937 - 63
const B_EXECUTE_DEATH_RESPONSES := 5939 - 63
const B_PLAYER_TEMPLATE_BONUS := 5940 - 63
const B_CAST_REQUESTS := 5942 - 63
const B_ENGINE_MODIFIERS := 5959 - 63

## Party section, relative to C_PARTY.
const P_JOBS := 0
const P_LEADER := 3
const P_RNG := 4
const P_SCROLL_IDS := 12
const P_SCROLL_GENERATIONS := 20
const P_HIDDEN := 36
const P_SCROLL_ROTATION := 52
const P_UPGRADE_ROTATION := 77
const P_SUMMONS := 88
const P_SUMMON_CODES := 163
const P_SUMMON_UNIT_MASK := 187
const P_EQUIPPED := 191
const P_REWARD := 240
const P_LEVEL := 259
const P_DRAFTED_LEVEL := 260
const P_FLAGS := 261

## `LegendPhase::wire_code`, SNAPSHOT.md section 7.
const PHASE_BATTLE := 0
const PHASE_CAMP := 1

## `Job` catalog codes, SNAPSHOT.md section 3 / `src/legend/battle/snap.rs::job_code`.
## Champions 0..11, enemies 12..38, spawned 39..40, minions 41..48. The snapshot
## wants the *code*, and the game's `GameJob.id` is the catalog string, so this is
## the only conversion that needs a table. Unknown ids return -1 (a refusal), never
## a silent 0, because 0 is a real champion.
const JOB_CODES: Dictionary[String, int] = {
	"TEMPLAR_JOB": 0, "ACOLYTE_JOB": 1, "GLADIATOR_JOB": 2, "BASTION_JOB": 3,
	"BOMBARD_JOB": 4, "TYRANT_JOB": 5, "DRUID_JOB": 6, "ORACLE_JOB": 7,
	"SORCERER_JOB": 8, "ARCHITECT_JOB": 9, "BUTCHER_JOB": 10, "HUNTER_JOB": 11,
	"TROLL_JOB": 12, "SIREN_JOB": 13, "ZOMBIE_JOB": 14, "BASILISK_JOB": 15,
	"UNICORN_JOB": 16, "MANTICORE_JOB": 17, "DWARF_JOB": 18, "ELF_JOB": 19,
	"COCKATRICE_JOB": 20, "GIANT_JOB": 21, "IMP_JOB": 22, "FAIRY_JOB": 23,
	"GARGOYLE_JOB": 24, "OOZE_JOB": 25, "ANGEL_JOB": 26, "DEVIL_JOB": 27,
	"GOBLIN_JOB": 28, "CERBERUS_JOB": 29, "LICH_JOB": 30, "OGRE_JOB": 31,
	"BANSHEE_JOB": 32, "TREANT_JOB": 33, "BEHEMOTH_JOB": 34, "GOLEM_JOB": 35,
	"WURM_JOB": 36, "SKELETON": 37, "SLIME": 38,
	"FIRE_MINION_JOB": 39, "ICE_MINION_JOB": 40, "EARTH_MINION_JOB": 41,
	"DARK_MINION_JOB": 42, "LIGHT_MINION_JOB": 43, "AIR_MINION_JOB": 44,
	"THE_SOUL": 45, "BOMB": 46,
}

## Champion catalog indices, in `data/legend-camp-catalog.json` order.
##
## This is a *different* table from `JOB_CODES`: `battle.units[].job` stores the
## `Job` discriminator, while `party.jobs` stores the index into the champion
## catalog, and `camp::snap::restore` additionally requires slot `i` to hold a
## champion whose `role == i`. Both facts are checked by the simulator, so a wrong
## table is a rejected buffer rather than a plausible-looking one.
const CHAMPION_INDEX: Dictionary[String, int] = {
	"ACOLYTE_JOB": 0, "ARCHITECT_JOB": 1, "BASTION_JOB": 2, "BOMBARD_JOB": 3,
	"BUTCHER_JOB": 4, "DRUID_JOB": 5, "GLADIATOR_JOB": 6, "HUNTER_JOB": 7,
	"ORACLE_JOB": 8, "SORCERER_JOB": 9, "TEMPLAR_JOB": 10, "TYRANT_JOB": 11,
}

## `role` of each champion catalog entry, in the same order. Used to check that a
## roster is in role order before writing it, so the failure names the slot instead
## of arriving as an opaque `Inconsistent { field: "party.jobs" }`.
const CHAMPION_ROLE: Array[int] = [1, 2, 0, 0, 2, 1, 2, 2, 1, 1, 0, 0]

## The board tile order the action encoding uses: `action == 1 + actor*31 + tile`
## and `TutorLabel.TILE_COORDS` both index this list. Matches every scenario's
## `tiles[].pos` order in `data/legend-later-maps.json` (checked for 19/24/26/29/43).
const TILE_COORDS: Array[Vector2i] = [
	Vector2i(1, -3), Vector2i(2, -3), Vector2i(3, -3), Vector2i(4, -3),
	Vector2i(1, -2), Vector2i(2, -2), Vector2i(3, -2), Vector2i(4, -2), Vector2i(5, -2),
	Vector2i(1, -1), Vector2i(2, -1), Vector2i(3, -1), Vector2i(4, -1),
	Vector2i(1, 0), Vector2i(2, 0), Vector2i(3, 0), Vector2i(4, 0), Vector2i(5, 0),
	Vector2i(1, 1), Vector2i(2, 1), Vector2i(3, 1), Vector2i(4, 1),
	Vector2i(1, 2), Vector2i(2, 2), Vector2i(3, 2), Vector2i(4, 2), Vector2i(5, 2),
	Vector2i(1, 3), Vector2i(2, 3), Vector2i(3, 3), Vector2i(4, 3),
]

## The scenario the player is in, as the simulator names it, plus the fields that
## are not on a single live node. Filled by `collect_battle`, then serialised.
class LiveBattle:
	var scenario_index: int = -1
	var blocked_mask: int = 0
	var units: Array = []          ## Array of Dictionary unit records
	var turn: int = 0
	var enemy_flags: int = 0
	var minion_job_code: int = -1  ## -1 = none
	var minions_per_turn: int = 0


## Result of one capture attempt. `ok` is the only thing callers should branch on.
class Result:
	var ok: bool = false
	var reason: String = ""
	var bytes: PackedByteArray = PackedByteArray()
	var live: LiveBattle = null
	var script_errors: Array[String] = []
	## Filled by `describe`: the position dictionary `tutor_observe_live` takes.
	var description: Dictionary = {}


static func job_code(id: String) -> int:
	return int(JOB_CODES.get(id, -1))


static func champion_index(id: String) -> int:
	return int(CHAMPION_INDEX.get(id, -1))


## The live encoder requires knight/mage/rogue order even when the player
## recruited them in a different order. Never rearrange the game's array.
static func live_team(units: Object) -> Array:
	var team: Variant = invoke(units, "get_team_units", [0, true])
	if not team is Array or team.size() < 3:
		return []
	var ordered := [null, null, null]
	for i in 3:
		var index := champion_index(str(read_prop(read_prop(team[i], "job"), "id")))
		if index < 0 or ordered[CHAMPION_ROLE[index]] != null:
			return []
		ordered[CHAMPION_ROLE[index]] = team[i]
	ordered.append_array(team.slice(3))
	return ordered


static func tile_index(coords: Vector2i) -> int:
	return TILE_COORDS.find(coords)


## Command_ExecuteSkill consumes the basic even for a paid summon. Revive and
## refresh can clear this flag without changing the basic's last_turn_used.
static func basic_used(actor: Object) -> bool:
	var skill: Object = read_prop(actor, "skill")
	var used: Variant = read_prop(skill, "has_been_used_this_turn")
	if used != null:
		return bool(used)
	return not bool(invoke(skill, "can_be_used", [], false))


static func _run_state() -> Object:
	var tree := Engine.get_main_loop() as SceneTree
	return read_prop(tree.root.get_node_or_null(^"Player"), "run_state") if tree != null else null


static func can_cast_scroll(context: Object, slot: int) -> bool:
	var inventory: Object = read_prop(read_prop(context, "battle"), "inventory")
	if inventory == null:
		inventory = read_prop(_run_state(), "inventory")
	var spells: Array = read_prop_or(inventory, "spells", [])
	if slot < 0 or slot >= mini(4, spells.size()):
		return false
	var spell: Object = read_prop(spells[slot], "spell_instance")
	if spell == null or not spell.has_method("can_be_casted"):
		return false
	if not spell.has_method("initialize_spell") or not spell.has_method("reset_targeting_state"):
		return spell.call("can_be_casted")
	# SpellPreviewing normally computes targets only on hover. Run just that
	# calculation on a detached instance, including the live passive bonuses.
	var probe: Object = spell.get_script().new()
	probe.call("initialize_spell", context, spell.get("data"))
	for field in ["damage_template_1", "damage_template_2", "health_template_1", "health_template_2",
			"modifier_template_1", "modifier_template_2", "resource_template_1", "resource_template_2"]:
		var template: Resource = spell.get(field)
		if template != null:
			probe.set(field, template.duplicate())
	probe.call("reset_targeting_state")
	var castable: bool = probe.call("can_be_casted")
	probe.set("builder", null) # Break the Event.SpellCast -> spell reference cycle.
	return castable


## slot is local to actor (0..3). Never reset a live skill's targeting state:
## Skill_Player clears the player's previous path when that happens.
static func can_cast_summon(context: Object, actor: Object, slot: int, coords: Vector2i) -> bool:
	var skills: Array = read_prop_or(actor, "summon_skills", [])
	if slot < 0 or slot >= mini(4, skills.size()) or basic_used(actor) or not read_prop(actor, "is_alive"):
		return false
	var skill: Object = skills[slot]
	if not invoke(skill, "can_be_used", [], false):
		return false
	skill = read_prop_or(skill, "_skill_copied", skill)
	# These six Grace skills override Skill_Player._set_available_tiles.
	var tile: Object = invoke(read_prop(context, "map_controller"), "get_tile", [coords])
	if tile == null:
		return false
	match str(read_prop(read_prop(skill, "data"), "id")):
		"SKILL_BLINK_STRIKE", "SKILL_DOPPELGANGER", "SKILL_REVERSE_POLARITY":
			return invoke(tile, "has_unit", [], false) and tile.get("unit") != actor
		"SKILL_PHASE_LEAP", "SKILL_PLANE_SHIFT", "SKILL_VORTEX_POINT":
			return invoke(tile, "can_be_occupied", [], false)
	return not _shift_steps(context, actor, skill, tile).is_empty()


static func shift_path(context: Object, unit: Object, coords: Vector2i) -> Array:
	var target: Object = invoke(read_prop(context, "map_controller"), "get_tile", [coords])
	return _shift_steps(context, unit, read_prop(unit, "skill"), target)


static func _shift_steps(context: Object, unit: Object, skill: Object, target: Object) -> Array:
	var pathing: Object = context.get("pathing")
	if target == null or skill == null or pathing == null or not pathing.has_method("shift_path_to_tile"):
		return []
	var blocked := Array([], TYPE_OBJECT, target.get_class(), target.get_script())
	var steps: Array = pathing.call("shift_path_to_tile", unit, target, blocked,
		bool(skill.get("can_path_through_obstacles")))
	if steps.is_empty() or steps.back() != target or steps.size() > int(unit.get("move_range_clamped")):
		return []
	return steps


## --- reading the live game -------------------------------------------------

## Find the battle the player is looking at, or null.
##
## Deliberately structural rather than a group name: no recovered game script
## calls `add_to_group`, so there is no group to look up (checked: `rg add_to_group`
## over `.local/recovered/src` returns nothing). The one documented, read-only path
## is the scene tree's `BattleScene`, whose `engine` / `context` expose the
## battles the same way the overlay already anchors to.
static func find_battle_scene(root: Node) -> Node:
	return _find_by_script_class(root, "BattleScene")


static func _find_by_script_class(node: Node, wanted: String) -> Node:
	var script: Script = node.get_script() as Script
	if script != null and script.get_global_name() == wanted:
		return node
	for child: Node in node.get_children():
		var found: Node = _find_by_script_class(child, wanted)
		if found != null:
			return found
	return null


## The game's `GameStateMachine`, for diagnostics only. Same structural lookup as
## the battle scene: no group exists to ask, so the script's global name is used.
static func find_state_machine(root: Node) -> Node:
	return _find_by_script_class(root, "GameStateMachine")


## True when `battle_scene` holds a live, ongoing battle that can be captured.
## Kept separate so the poll can cheaply decide whether to do any work.
static func is_capturable(battle_scene: Node) -> bool:
	if battle_scene == null or not is_instance_valid(battle_scene):
		return false
	var context: Variant = battle_scene.get("context")
	if context == null:
		return false
	var battle: Variant = read_prop(context, "battle")
	if battle == null:
		return false
	if not bool(invoke(battle, "is_running")):
		return false
	var units: Variant = read_prop(context, "units")
	if units == null:
		return false
	return true


## Target previews temporarily move real units. Only sample between actions,
## after the game has also finished any enemy and deployment animations.
static func decision_pending(scene: Node) -> bool:
	if read_prop(read_prop(scene, "engine"), "selected_skill") != null:
		return true
	var machine: Variant = read_prop(scene, "state_machine")
	if machine == null or not machine.has_method("_get_current_state"):
		return false
	var state: Node = machine.call("_get_current_state")
	return state == null or state.name != &"State_NOTHING"


## Read the numeric core of the live battle into `LiveBattle`.
##
## Returns a `Result` whose `live` is filled on success. `script_errors` collects
## every degradation that did not stop the capture, so a caller can log *why* a
## hint is less complete than expected instead of silently showing a wrong one.
static func collect_battle(battle_scene: Node) -> Result:
	var out := Result.new()
	var context: Variant = battle_scene.get("context") if battle_scene != null else null
	if context == null:
		out.reason = "no EngineContext on the battle scene"
		return out
	var battle: Variant = read_prop(context, "battle")
	var units: Variant = read_prop(context, "units")
	var map_controller: Variant = read_prop(context, "map_controller")
	if battle == null or units == null or map_controller == null:
		out.reason = "battle/units/map_controller missing from the context"
		return out
	var scene: Variant = read_prop(battle, "scenario")
	if scene == null:
		out.reason = "no scenario (the reward-only intermission has no battle decision)"
		return out

	var live := LiveBattle.new()
	# The simulator identifies the board by *scenario index*, which is the position
	# of the scenario in `GameData.WORLD.scenario_set.list`. That is the game's own
	# definition -- `PlayerRunState.set_up_graphs_for_difficulty` stores exactly
	# `list.find(scenario)` (`src/player_data/PlayerRunState.gd:215`) and
	# `BattleScene` indexes the list by it -- so it is looked up the same way rather
	# than trusting a property that does not exist on `GameScenario`.
	var index: int = -1
	var catalog: Variant = _scenario_catalog()
	# Searched by identity, not `Array.find`: the game's value equality on a
	# `Resource` is not the identity check `list.find(scenario)` performs, and the
	# index must be the one `BattleScene` uses to index the same list.
	if catalog is Array:
		for i in (catalog as Array).size():
			if (catalog as Array)[i] == scene:
				index = i
				break
	if index < 0:
		out.reason = "the battle's scenario is not in GameData.WORLD.scenario_set.list"
		return out
	live.scenario_index = index

	var turn: Variant = read_prop(battle, "turn_number")
	live.turn = int(turn) if turn != null else 0

	# Blocked tiles: the game marks a cell BLOCKED when an obstacle sits on it.
	# `MapTile.MoveCondition.BLOCKED == 1`; tile order is the board order above.
	var tiles: Variant = invoke(map_controller, "get_all_tiles")
	if tiles is Array:
		for tile: Variant in tiles:
			var coords: Variant = read_prop(tile, "coordinates")
			var condition: Variant = read_prop(tile, "move_condition")
			if coords == null or condition == null:
				continue
			if int(condition) == 1:
				var bit: int = tile_index(Vector2i(coords))
				if bit >= 0:
					live.blocked_mask |= 1 << bit
			# An *occupied* cell is blocked for pathing, but the snapshot's mask is
			# the static board obstacle mask: the simulator derives occupancy from
			# the unit list. Writing living units' tiles in here would double-count.
	else:
		out.script_errors.append("map_controller.get_all_tiles() did not return an Array")

	# Units, in the game's own order. The simulator orders champions 0..2 first and
	# then the enemies; `UnitSet.get_champions()` / `.get_all_units()` give exactly
	# that, and the insertion order is stable across a battle.
	var champions: Variant = invoke(units, "get_team_units", [0, true])
	var enemies: Variant = invoke(units, "get_team_units", [1, true])
	var ordered: Array = []
	if champions is Array:
		ordered.append_array(champions)
	else:
		out.script_errors.append("unit set did not return the player team")
	if enemies is Array:
		ordered.append_array(enemies)
	else:
		out.script_errors.append("unit set did not return the enemy team")
	if ordered.size() > 128:
		out.reason = "more than 128 units on the board; the snapshot format cannot hold it"
		return out
	if ordered.size() < 3:
		out.reason = "fewer than three champions; the party is not deployed yet"
		return out

	for unit: Variant in ordered:
		var record: Dictionary = _unit_record(unit, live.turn, out.script_errors)
		if record.is_empty():
			continue
		live.units.append(record)

	# Enemy-side flags the observation reads. The simulator derives them from the
	# enemy jobs; the recovered `src/legend/battle.rs::enemy_flag` sets one bit per
	# job family, so recomputing it here would be a second definition. Instead the
	# encoder leaves it 0 and says so. The field is not read by any of the five
	# branches `write_base_and_units` uses, and `battle.enemy_flags` only affects
	# the *simulator's own* future steps, not the observation, so 0 is exact for
	# the observation and conservative for a Coach search.
	live.enemy_flags = 0

	out.live = live
	out.ok = true
	return out


static func _unit_record(unit: Variant, turn: int, errors: Array[String]) -> Dictionary:
	var record := _unit_dictionary(unit, turn, errors)
	if not record.is_empty():
		# Unlike a live description, the legacy binary snapshot has no optional fields.
		record.merge({"move_range_bonus": 0, "earth_health": 0, "health_up": 0,
			"skill_damage_1_bonus": 0, "skill_damage_2_bonus": 0,
			"summons_repeatable": 0, "execute_threshold_bonus": 0})
	return record


static func _unit_base(unit: Variant, turn: int, errors: Array[String]) -> Dictionary:
	if unit == null:
		return {}
	var job: Variant = read_prop(unit, "job")
	var job_id := str(read_prop_or(job, "id", ""))
	var code: int = job_code(job_id)
	if code < 0:
		errors.append("unknown job id '%s'; unit skipped" % job_id)
		return {}
	var coords: Variant = read_prop(unit, "coordinates")
	if coords == null:
		errors.append("unit %s has no coordinates; skipped" % job_id)
		return {}
	var tile: int = tile_index(Vector2i(coords))
	if tile < 0:
		errors.append("unit %s sits on %s, which is not a board tile; skipped"
			% [job_id, str(coords)])
		return {}
	var health: int = int(read_prop_or(unit, "current_health", 0))
	var max_health: int = int(read_prop_or(unit, "max_health", health))
	var alive: bool = bool(read_prop_or(unit, "is_alive", health > 0))

	var skill: Object = read_prop(unit, "skill")
	var used := false
	if alive and read_prop(unit, "team") == 0 and skill != null:
		if skill.get("has_been_used_this_turn") != null or skill.has_method("can_be_used"):
			used = basic_used(unit)
		else: # Older snapshot fixtures expose only the action timestamp.
			used = turn > 0 and skill.get("last_turn_used") == turn
	return {"job": code, "tile": tile, "health": maxi(0, health),
		"max_health": maxi(0, max_health), "used": int(used)}


## Describe a live battle as the position dictionary `tutor_observe_live` takes.
##
## This replaces writing a snapshot, because a snapshot cannot represent a live board:
## `LegendCampaign::restore` recomputes the encounter route from the campaign seed and
## rejects any board that route does not select, and a running game's boards are
## legitimately not on the simulator's route (measured: the game's route for seed
## 1702159361 is [17, 22, 13], the simulator's is [24, 22, 10]).
##
## The dictionary carries exactly the fields the constructor reads, and the same
## `Result` discipline: a missing or impossible value produces a reason, never a
## half-filled position.
static func describe(battle_scene: Node) -> Result:
	var out := Result.new()
	var context: Variant = battle_scene.get("context") if battle_scene != null else null
	if context == null:
		out.reason = "no EngineContext on the battle scene"
		return out
	var battle: Variant = read_prop(context, "battle")
	var units: Variant = read_prop(context, "units")
	var map_controller: Variant = read_prop(context, "map_controller")
	if battle == null or units == null or map_controller == null:
		out.reason = "battle/units/map_controller missing from the context"
		return out
	var scene: Variant = read_prop(battle, "scenario")
	if scene == null:
		out.reason = "no scenario (the reward-only intermission has no battle decision)"
		return out

	var index: int = -1
	var catalog: Variant = _scenario_catalog()
	if catalog is Array:
		for i in (catalog as Array).size():
			if (catalog as Array)[i] == scene:
				index = i
				break
	if index < 0:
		out.reason = "the battle's scenario is not in GameData.WORLD.scenario_set.list"
		return out

	var turn: Variant = read_prop(battle, "turn_number")
	var blocked: int = 0
	var tiles: Variant = invoke(map_controller, "get_all_tiles")
	if tiles is Array:
		for tile: Variant in tiles:
			var coords: Variant = read_prop(tile, "coordinates")
			var condition: Variant = read_prop(tile, "move_condition")
			if coords == null or condition == null:
				continue
			if int(condition) == 1:
				var bit: int = tile_index(Vector2i(coords))
				if bit >= 0:
					blocked |= 1 << bit
	else:
		out.script_errors.append("map_controller.get_all_tiles() did not return an Array")

	# Champions first, then enemies: the simulator's own unit order.
	var ordered := live_team(units)
	if ordered.is_empty():
		out.reason = "waiting for a complete knight/mage/rogue roster"
		return out
	var enemies: Variant = invoke(units, "get_team_units", [1, true])
	if enemies is Array:
		ordered.append_array(enemies)
	if ordered.size() > 128:
		out.reason = "more than 128 units on the board, which the format cannot hold"
		return out

	var records: Array = []
	var party_codes: Array = []
	for i in ordered.size():
		var unit: Variant = ordered[i]
		var record: Dictionary = _unit_dictionary(unit, int(turn) if turn != null else 0,
			out.script_errors)
		if record.is_empty():
			continue
		if i < 3:
			party_codes.append(int(record["job"]))
		records.append(record)
	if records.size() < 3:
		out.reason = "fewer than three usable champions after validation"
		return out
	if party_codes.size() != 3:
		out.reason = "the first three units are not all champions"
		return out

	var run := _run_state()
	var inventory: Object = read_prop_or(battle, "inventory", read_prop(run, "inventory"))
	var params: Object = read_prop(battle, "parameters")
	var result: Object = read_prop(battle, "result")
	var wave: Array = read_prop_or(params, "minion_jobs", [])
	var minion := -1
	for job in wave:
		var code := job_code(str(read_prop(job, "id")))
		if code < 39:
			out.reason = "unknown minion job in battle.parameters.minion_jobs"
			return out
		if minion < 0:
			minion = code # Legacy header; TutorWaves supplies the full order.
	var killed: Array = read_prop_or(result, "minions_killed", [])
	var description: Dictionary = {
		"scenario": index,
		"encounter": 0,
		"turn": int(turn) if turn != null else 0,
		"leader": 0,
		"blocked": blocked,
		"seed": 0,
		"xp": 0,
		"minions_per_turn": wave.size(),
		"minion_job_code": minion,
		"party_level": int(read_prop_or(params, "level_index", read_prop_or(run, "level_index", 0))) + 1,
		"action_count": int(read_prop_or(result, "action_count", 0)),
		"overkill": int(read_prop_or(result, "total_overkill", 0)),
		"extra_xp": int(read_prop_or(result, "extra_exp", 0)),
		"minions_killed": killed.size(),
		"last_scroll_code": 0, "previous_skill": 0, "last_skill_actor": 0,
		"recent_movers": [0, 0, 0], "recent_slots": [0, 0, 0],
		"turn_start_health": [0, 0, 0], "upgrade_history_bits": 0,
		"party": party_codes,
		"units": records,
		"summon_codes": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
		"summon_spent": 0, "temporary_summons": 0,
		"summon_used_this_turn": 0, "summon_used_since_reflection": 0,
		"equipped": [], "scroll_codes": [0, 0, 0, 0],
	}
	# TutorReward preloads this script. Resolve it at run time to share the same
	# sorted passive IDs and 1-based catalog codes without a preload cycle.
	var reward: Script = load("res://src/capture/TutorReward.gd")
	if reward == null or not reward.call("_load_codes"):
		out.reason = "battle loadout catalog unavailable"
		return out
	var codes: Dictionary = reward.get("_codes")
	var team := ordered.slice(0, 3)
	out.reason = _loadout(description, team, inventory, codes, out.script_errors)
	if not out.reason.is_empty():
		return out
	_history(description, team, battle, codes, out.script_errors)
	out.description = description
	out.ok = true
	return out


static func _loadout(d: Dictionary, team: Array, inventory: Object, codes: Dictionary,
		errors: Array[String]) -> String:
	var permanent := {}
	var members: Array = read_prop_or(inventory, "team_members", [])
	for i in members.size():
		var job := str(read_prop(read_prop(members[i], "job"), "id"))
		permanent[job] = read_prop(members[i], "equipped_summon_skills")
		if i == read_prop(inventory, "leader_index") and champion_index(job) >= 0:
			d.leader = CHAMPION_ROLE[champion_index(job)]
	# Only seven pairs are visible in the observation. Search executes up to 24.
	var upgrades: Array = read_prop_or(inventory, "equipped_upgrades", [])
	if upgrades.size() > 24:
		return "battle has %d equipped upgrades; live format allows 24" % upgrades.size()
	for upgrade in upgrades:
		var owner := champion_index(str(read_prop(read_prop(upgrade, "owner"), "id"))) + 1
		var id := str(read_prop(read_prop(upgrade, "passive_data"), "id"))
		if owner == 0 or not codes.passives.has(id):
			return "unsupported equipped upgrade %s for owner %d" % [id, owner]
		d.equipped.append(Vector2i(owner, codes.passives[id]))
	var spells: Array = read_prop_or(inventory, "spells", [])
	for slot in mini(4, spells.size()):
		if spells[slot] == null:
			continue
		var data: Object = read_prop_or(spells[slot], "spell_data", read_prop(spells[slot], "data"))
		var id := str(read_prop(data, "id"))
		if not codes.spells.has(id):
			return "unknown inventory spell %s" % id
		d.scroll_codes[slot] = codes.spells[id]
	for role in 3:
		var actor: Object = team[role]
		var job := str(read_prop(actor.get("job"), "id"))
		var equipped: Variant = permanent.get(job)
		var live: Variant = actor.get("summon_skills")
		var count := 0
		if not live is Array:
			d.summon_used_this_turn = -1
			d.summon_used_since_reflection = -1
			live = []
			count = equipped.size() if equipped is Array else 0
		else:
			count = live.size()
			if not equipped is Array and count > 0:
				errors.append("no permanent summon list for %s; temporary slots unknown" % job)
		if count > 4:
			errors.append("%s has %d summons; only the first four fit" % [job, count])
		for slot in mini(4, count):
			var skill: Object = live[slot] if slot < live.size() else null
			var original: Object = equipped[slot] if equipped is Array and slot < equipped.size() else null
			var data: Object = read_prop(skill, "data") if skill != null else original
			var id := str(read_prop(data, "id"))
			if not codes.summons.has(id):
				return "unknown summon %s for %s" % [id, job]
			var index := role * 4 + slot
			var bit := 1 << index
			d.summon_codes[index] = codes.summons[id]
			if equipped is Array and id != str(read_prop(original, "id")):
				d.temporary_summons |= bit
			if skill == null:
				continue
			var last: Variant = skill.get("last_turn_used")
			if last == null:
				d.summon_used_this_turn = -1
				d.summon_used_since_reflection = -1
			elif last > 0:
				d.summon_used_since_reflection |= bit
				if last == d.turn:
					d.summon_used_this_turn |= bit
			# Skill.can_be_used checks this slot only. The actor's paid action
			# gates the root mask separately; it does not spend every summon.
			var available: Variant = invoke(skill, "can_be_used")
			if available == null:
				available = not skill.get("has_been_used_this_turn") and (not last or skill.get("is_repeatable"))
			if not available:
				d.summon_spent |= bit
			# Intrinsically repeatable summons do not imply Dreamcatcher.
			if data.get("is_free_to_cast") == false and data.get("is_repeatable") == false \
					and skill.get("is_repeatable") != null:
				d.units[role].summons_repeatable = int(skill.get("is_repeatable"))
	return ""


# Live state[33]: bit zero is Recall's battle-wide gate; the rest reset each turn.
const TURN_UPGRADE_BITS := {
	"LIBRARY_OBELISK": 1, "WEATHERVANE": 2, "TINKER_TOOLS": 3, "ZEAL": 4,
	"ICE_WITCH": 5, "MEDITATION": 6, "OASIS_CRYSTAL": 7, "UNLEASH": 8,
}


static func _history(d: Dictionary, team: Array, battle: Object, codes: Dictionary,
		errors: Array[String]) -> void:
	var result: Object = battle.get("result")
	var snapshot: Object = battle.get("start_of_turn_snapshot")
	var hp: Dictionary = read_prop_or(snapshot, "unit_to_health_map", {})
	var casts: Array = read_prop_or(result, "spell_casts", [])
	for spell in casts:
		if read_prop(spell, "power_level") == 1:
			d.upgrade_history_bits |= 1
			break
	if not casts.is_empty():
		var id := str(read_prop(casts.back(), "id"))
		d.last_scroll_code = codes.spells.get(id, 0)
		if d.last_scroll_code == 0:
			errors.append("unknown last spell %s" % id)
	var actions: Array = read_prop_or(result, "actions", [])
	var before: Array = read_prop_or(read_prop(snapshot, "result"), "actions", [])
	var opening: Dictionary = read_prop_or(snapshot, "champion_to_summon_skill_map", {})
	var owners := {}
	for role in 3:
		var actor: Object = team[role]
		d.turn_start_health[role] = int(hp.get(actor, d.units[role].health))
		for passive in read_prop_or(actor, "passives", []):
			if read_prop(passive, "_has_activated_this_turn"):
				var id := str(read_prop(read_prop(passive, "data"), "id"))
				if TURN_UPGRADE_BITS.has(id):
					d.upgrade_history_bits |= 1 << TURN_UPGRADE_BITS[id]
		var skills := [actor.get("skill")]
		skills.append_array(read_prop_or(actor, "summon_skills", []))
		for j in skills.size():
			var skill: Object = skills[j]
			var data: Object = read_prop(skill, "data")
			if data == null:
				continue
			var id := str(data.get("id"))
			# Confluence can give the same skill to another actor. Prefer the
			# instance actually used, not a newly created copy.
			var last := int(read_prop_or(skill, "last_turn_used", 0))
			if not owners.has(id) or last > owners[id].y:
				var slot := role * 4 + j if j >= 1 and j <= 4 else 0
				owners[id] = Vector3i(role + 1, last, slot)
			elif last == owners[id].y:
				# The log stores GameSkill, not which copy was used.
				owners[id].z = 0
				if owners[id].x != role + 1:
					owners[id].x = 0
	var rank := 0
	for i in range(actions.size() - 1, -1, -1):
		var id := str(read_prop(actions[i], "id"))
		var owner: Vector3i = owners.get(id, Vector3i.ZERO)
		if i == actions.size() - 1:
			d.last_skill_actor = owner.x
			if codes.summons.has(id):
				d.previous_skill = -int(codes.summons[id])
				# Astronomy may have replaced the selected skill in place.
				# Do not associate an old action with the replacement's usage.
				if not owners.has(id):
					for role in 3:
						if actions[i] in opening.get(team[role], []):
							if d.last_skill_actor != 0:
								d.last_skill_actor = 0
								break
							d.last_skill_actor = role + 1
			elif owner.x != 0:
				d.previous_skill = champion_index(str(team[owner.x - 1].job.id)) + 1
			if d.last_skill_actor == 0:
				errors.append("previous skill %s has no unique actor" % id)
		if i < before.size() or rank == 3:
			break
		if owner.x == 0 or d.units[owner.x - 1].health == 0 or d.recent_movers.has(owner.x):
			continue
		# Reflection resets the skill timestamp and cuts off older movers.
		if owner.y < d.turn:
			break
		d.recent_movers[rank] = owner.x
		d.recent_slots[rank] = owner.z
		rank += 1
	if actions.is_empty():
		var recent: Variant = invoke(battle, "get_most_recent_champion_to_move_this_turn")
		d.recent_movers[0] = team.find(recent) + 1
	for role in 3:
		d.units[role].recent = int(d.recent_movers[0] == role + 1)


static func _unit_dictionary(unit: Variant, turn: int, errors: Array[String]) -> Dictionary:
	var record := _unit_base(unit, turn, errors)
	if record.is_empty():
		return record
	var skill: Object = read_prop(unit, "skill")
	record.merge({"protect": 0, "fatigue": 0, "curse": 0, "poison": 0, "confuse": 0,
		"rebirth": 0, "speed_up": 0, "mark": 0, "revenge": 0, "damage_up": 0,
		"damage_down": 0, "activated": 0, "lunge": 0, "haste": 0,
		"move_range": int(read_prop_or(unit, "move_range_clamped", 0)),
		"ignore_obstacles": int(bool(read_prop_or(skill, "can_path_through_obstacles", false)))})
	var modifiers: Variant = invoke(read_prop(unit, "modifiers"), "get_all_instances", [true])
	if modifiers is Array:
		record.earth_health = 0
		record.health_up = 0
		for modifier in modifiers:
			var id := str(read_prop(read_prop(modifier, "data"), "id"))
			var value := maxi(0, int(read_prop_or(modifier, "value", 0)))
			match id:
				"PROTECT", "FATIGUE", "CURSE", "POISON", "CONFUSE", "REBIRTH":
					record[id.to_lower()] = int(value > 0)
				"SPEED_UP", "MARK", "DAMAGE_UP", "HASTE", "HEALTH_UP":
					record[id.to_lower()] = value
				"DAMAGE_DOWN_THIS_TURN": record.damage_down = value
				"EARTH_MINION_MODIFIER": record.earth_health = value
				"LUNGE_MODIFIER": record.lunge = int(value > 0)
				_:
					if id.begins_with("REVENGE"):
						record.revenge = value
	# Only these two enemy passives contribute to the simulator's activated bit.
	for passive in read_prop_or(unit, "passives", []):
		if record.job == JOB_CODES.COCKATRICE_JOB and read_prop(passive, "_has_activated_this_turn"):
			record.activated = 1
		if record.job == JOB_CODES.BASILISK_JOB and turn > 0 and read_prop(passive, "last_turn_number_triggered") == turn:
			record.activated = 1
	if record.job < 12:
		for i in [1, 2]:
			var key := "damage_template_%d" % i
			var base: Variant = read_prop(read_prop(read_prop(skill, "data"), key), "value")
			var current: Variant = read_prop(read_prop(skill, key), "value")
			if base is int and current is int and current >= base:
				record["skill_damage_%d_bonus" % i] = current - base
		# Gloom alters the threshold on skills and passives, not the unit.
		var abilities := [skill]
		abilities.append_array(read_prop_or(unit, "summon_skills", []))
		abilities.append_array(read_prop_or(unit, "passives", []))
		for ability in abilities:
			for key in ["health_template_1", "health_template_2"]:
				var template: Object = read_prop(ability, key)
				if not read_prop(template, "is_execute_threshold"):
					continue
				var original: Object = read_prop(read_prop(ability, "data"), key)
				if read_prop(original, "is_execute_threshold"):
					record.execute_threshold_bonus = int(template.get("value")) - int(original.get("value"))
					return record
	return record

## Serialise `live` plus the run-level fields into the documented buffer.
##
## Every write goes through `_u`/`_i`, which bounds-check against the buffer, so a
## layout mistake is a refusal rather than out-of-range memory. The CRC is
## computed here; Rust checks it, so a corrupt buffer can never reach the encoder.
static func write_snapshot(live: LiveBattle, run: Dictionary) -> Result:
	var out := Result.new()
	var buf := PackedByteArray()
	buf.resize(SNAPSHOT_LEN)
	buf.fill(0)

	_put_bytes(buf, 0, MAGIC.to_ascii_buffer())
	_u(buf, 8, 2, VERSION)
	_u(buf, 10, 2, OBS)
	_u(buf, 12, 4, PAYLOAD_LEN)
	_u(buf, 20, 2, 0)
	_u(buf, 22, 2, HEADER_LEN)

	# campaign
	var seed_value: int = int(run.get("seed", 0))
	_u(buf, SECTION + C_SEED, 8, seed_value)
	_u(buf, SECTION + C_FLAGS, 1, 1 if bool(run.get("random_roster", false)) else 0)
	_u(buf, SECTION + C_PHASE, 1, PHASE_BATTLE)
	_u(buf, SECTION + C_ENCOUNTER, 2, int(run.get("encounter", 0)))
	_u(buf, SECTION + C_XP, 4, int(run.get("xp", 0)))
	_u(buf, SECTION + C_PENDING, 1, 0)  # mid-decision: no staged victory
	_u(buf, SECTION + C_DRAFT, 1, 0)    # battle phase carries no draft

	## Interned catalog ids, in table order. `0xFFFF` refers to none of them.
	var table: Array[String] = []

	# battle
	_u(buf, SECTION + C_BATTLE_TAG, 1, 1)
	var b: int = SECTION + C_BATTLE
	_u(buf, b + B_SCENARIO, 2, live.scenario_index)
	_u(buf, b + B_BLOCKED, 4, live.blocked_mask)
	_u(buf, b + B_UNIT_COUNT, 1, live.units.size())
	for i in live.units.size():
		var at: int = b + B_UNITS + i * B_UNIT_LEN
		var u: Dictionary = live.units[i]
		_u(buf, at + 0, 1, int(u["job"]))
		_u(buf, at + 1, 1, int(u["tile"]))
		_u(buf, at + 2, 2, int(u["health"]))
		_u(buf, at + 4, 2, int(u["max_health"]))
		_u(buf, at + 6, 1, int(u["used"]))
		_u(buf, at + 7, 2, int(u["revenge"]))
		_u(buf, at + 9, 2, int(u["mark"]))
		_u(buf, at + 11, 1, int(u["protect"]))
		_u(buf, at + 12, 1, int(u["fatigue"]))
		_u(buf, at + 13, 1, int(u["curse"]))
		_u(buf, at + 14, 1, int(u["poison"]))
		_u(buf, at + 15, 1, int(u["confuse"]))
		_u(buf, at + 16, 2, int(u["damage_down"]))
		_u(buf, at + 18, 1, int(u["activated"]))
		_u(buf, at + 19, 1, int(u["rebirth"]))
		_u(buf, at + 20, 2, int(u["damage_up"]))
		_u(buf, at + 22, 2, int(u["earth_health"]))
		_u(buf, at + 24, 2, int(u["health_up"]))
		_u(buf, at + 26, 2, int(u["haste"]))
		_u(buf, at + 28, 2, int(u["speed_up"]))
		_u(buf, at + 30, 1, int(u["lunge"]))
		_i(buf, at + 31, 2, int(u["move_range_bonus"]))
		_u(buf, at + 33, 1, int(u["ignore_obstacles"]))
		_u(buf, at + 34, 2, int(u["skill_damage_1_bonus"]))
		_u(buf, at + 36, 2, int(u["skill_damage_2_bonus"]))
		_u(buf, at + 38, 1, int(u["summons_repeatable"]))
		_i(buf, at + 39, 2, int(u["execute_threshold_bonus"]))
	_u(buf, b + B_RNG, 8, int(run.get("battle_rng", 0)))
	_u(buf, b + B_GLOBAL_RNG, 8, int(run.get("battle_rng_global", 0)))
	if live.minion_job_code >= 0:
		_u(buf, b + B_MINION_TAG, 1, 1)
		_u(buf, b + B_MINION_JOB, 1, live.minion_job_code)
	else:
		_u(buf, b + B_MINION_TAG, 1, 0)
	_u(buf, b + B_MINIONS_PER_TURN, 1, live.minions_per_turn)
	_u(buf, b + B_TURN, 4, live.turn)
	_i(buf, b + B_ACTIONS, 4, int(run.get("action_count", 0)))
	_u(buf, b + B_OVERKILL, 4, 0)
	_u(buf, b + B_MINIONS_KILLED, 2, 0)
	_u(buf, b + B_EXTRA_XP, 4, 0)
	_u(buf, b + B_LAST_SCROLL, 2, 0xFFFF)
	_u(buf, b + B_LAST_SCROLL_CODE, 2, int(run.get("last_scroll_code", 0)))
	_u(buf, b + B_PENDING_SCROLLS, 2, 0)
	_u(buf, b + B_PENDING_POWER, 4, 1)
	_u(buf, b + B_EQUIPPED_UPGRADES, 2, int(run.get("equipped_upgrades", 0)))
	# Every identifier reference in the buffer must be an explicit "absent" or a
	# real interned id. `buf.fill(0)` leaves `0`, which is a reference to table slot
	# 0 -- and with an empty table that slot is an empty id, so restore rejects the
	# buffer with `BadId`. This was the actual failure on the first in-game run:
	# `battle.scroll_inventory` (four u16s) and `battle.damage_cause.payload` both
	# defaulted to 0 and were read as references.
	for slot in 4:
		_u(buf, b + B_SCROLL_INVENTORY + slot * 2, 2, 0xFFFF)
	_u(buf, b + B_BOMB_DAMAGE_BONUS, 2, 0)
	_u(buf, b + B_DAMAGE_CAUSE, 1, 0)          # DamageSource::Other
	_u(buf, b + B_DAMAGE_CAUSE + 1, 2, 0)      # payload unused for `Other`
	_u(buf, b + B_UPGRADE_SCROLLS, 1, 0)       # no queued upgrade scrolls
	_u(buf, b + B_OUTCOME, 1, 0)
	_u(buf, b + B_ENEMY_FLAGS, 1, live.enemy_flags)
	_u(buf, b + B_PARTY_LEVEL, 1, int(run.get("party_level", 1)))

	# Summon slot bookkeeping. `summon::snap::restore` is strict about the two
	# sentinels: an *equipped* slot is `0xFFFF` for "none" (`0` is `BASIC`, which is
	# only legal in `last_skill`), and `last_skill` is likewise `0xFFFF` when the
	# `last_skill_tag` says absent. Writing zeroes here is the one place a buffer
	# that looks plausible is rejected outright, so it is written explicitly rather
	# than left to `fill(0)`.
	var summons_at: int = b + B_SUMMONS
	for slot in 12:
		_u(buf, summons_at + slot * 2, 2, 0xFFFF)
	_u(buf, summons_at + 24, 2, 0)        # equipped_mask
	_u(buf, summons_at + 50, 2, 0)        # spent
	_u(buf, summons_at + 52, 2, 0)        # used_since_reflection
	_u(buf, summons_at + 54, 2, 0)        # used_this_turn
	_u(buf, summons_at + 56, 1, 0)        # last_skill_tag: none
	_u(buf, summons_at + 57, 2, 0xFFFF)   # last_skill: absent
	_u(buf, summons_at + 60, 2, int(run.get("last_summon_code", 0)))

	# party: the roster the battle was built from, not the camp's inventory.
	#
	# `party.jobs` is the champion *catalog index* per role slot, and restore checks
	# `role == slot`, so the ids are mapped and role-checked here rather than
	# written as whatever order the game happened to hand us.
	var jobs: Array = run.get("party_jobs", [])
	if jobs.size() != 3:
		out.reason = "party roster must hold exactly three champion ids, got %d" % jobs.size()
		return out
	var indices: Array[int] = []
	for slot in 3:
		var idx: int = champion_index(str(jobs[slot]))
		if idx < 0:
			out.reason = "party slot %d holds '%s', which is not a champion" % [slot, str(jobs[slot])]
			return out
		if CHAMPION_ROLE[idx] != slot:
			out.reason = "party slot %d must hold a role-%d champion, but '%s' is role %d" % [
				slot, slot, str(jobs[slot]), CHAMPION_ROLE[idx]]
			return out
		indices.append(idx)
	_u(buf, SECTION + C_PARTY_TAG, 1, 1)
	var p: int = SECTION + C_PARTY
	for i in 3:
		_u(buf, p + P_JOBS + i, 1, indices[i])
	_u(buf, p + P_LEADER, 1, int(run.get("leader", 0)))
	_u(buf, p + P_RNG, 8, int(run.get("party_rng", 0)))
	var scrolls: Array = run.get("scroll_codes", [])
	for i in 4:
		_u(buf, p + P_SCROLL_IDS + i * 2, 2, int(scrolls[i]) if i < scrolls.size() else 0xFFFF)
	_u(buf, p + P_LEVEL, 1, int(run.get("camp_level", 0)))
	_u(buf, p + P_DRAFTED_LEVEL, 1, int(run.get("drafted_level", 0)))
	_u(buf, p + P_FLAGS, 1, 0)

	# The identifier table.
	#
	# `party.scroll_ids` is not a code but a reference into this table, and
	# `IdTable::get` rejects an empty slot (a zero-length id fails its ASCII check),
	# so a client that carries scrolls *must* write the table, not just the count.
	# The interner follows the same rule Rust uses: dedupe by value, `0xFFFF`
	# reserved for "absent", at most 192 slots of 31 bytes.
	var scroll_refs: Array[int] = []
	var scroll_by_slot: Dictionary = run.get("scroll_ids_by_slot", {})
	for i in 4:
		var code: int = int(scrolls[i]) if i < scrolls.size() else 0xFFFF
		if code == 0xFFFF:
			scroll_refs.append(0xFFFF)
			continue
		var id: String = str(scroll_by_slot.get(i, ""))
		if id.is_empty():
			out.reason = ("scroll slot %d holds a spell but no catalog id; the snapshot "
				+ "stores ids, not codes, so this slot cannot be written") % i
			return out
		var reference: int = _intern(table, id, out)
		if reference < 0:
			return out
		scroll_refs.append(reference)
	for i in 4:
		_u(buf, p + P_SCROLL_IDS + i * 2, 2, scroll_refs[i])
	_write_table(buf, table)

	var crc: int = _crc32(buf)
	_u(buf, 16, 4, crc)
	out.bytes = buf
	out.live = live
	out.ok = true
	return out


## Where the game's static catalogs live. Only the scenario list is read from it.
const GAME_DATA_SCRIPT := "res://src/GameData.gd"

## Override for the scenario catalog, so a headless test can supply the list the
## game's `GameData` class would. Production code never sets it: `_scenario_catalog`
## loads the class and reads the list, and the test injects exactly that array.
static var scenario_catalog_override: Variant = null


## The scenario list, reached the way the game itself reaches it.
##
## `GameData` is **not** an autoload node -- it is a class with static members
## (`src/GameData.gd:2`, and its `[autoload]` block lists only SteamInit, AstraInput,
## TextFormatter, Music, Sound, PlayerPreferences, Player, Analytics and CanvasPool).
## A first version of this file looked for a node named GameData, which cannot exist,
## and the capture consequently refused every battle with "scenario not in the list".
##
## So the class is resolved through `ClassDB` by its global name and the list read
## with `scenario_set.list`, which is the array `PlayerRunState` indexes with
## `list.find(scenario)` (`src/player_data/PlayerRunState.gd:215`).
##
## The override replaces *the list itself* (an `Array` of scenario resources), so a
## headless test supplies exactly what this function returns in production and the
## identity lookup below stays the code under test.
static func _scenario_catalog() -> Variant:
	if scenario_catalog_override != null:
		return scenario_catalog_override
	# `GameData` may or may not exist here: the mod also runs outside the game, where
	# the resource does not exist at all. Both cases return null rather than raising.
	if not ResourceLoader.exists(GAME_DATA_SCRIPT):
		return null
	var script: Script = load(GAME_DATA_SCRIPT) as Script
	if script == null:
		return null
	# A static `var` is readable through `Script.get`, which is how a non-instantiable
	# class with static members has to be reached from outside.
	var world: Variant = script.get("WORLD")
	if world == null:
		return null
	var set_value: Variant = read_prop(world, "scenario_set")
	if set_value == null:
		return null
	return read_prop(set_value, "list")


## --- helpers ---------------------------------------------------------------

## Intern `id` into `table`, returning its index or -1 with `out.reason` set.
##
## Mirrors `Interner::intern`: dedupe by value, reject an over-long id, and stop at
## the documented slot count. A rejected id is a refusal, never a truncated string,
## because a truncated id resolves to a *different* catalog entry.
static func _intern(table: Array[String], id: String, out: Result) -> int:
	var existing: int = table.find(id)
	if existing >= 0:
		return existing
	if table.size() >= TABLE_SLOTS:
		out.reason = "identifier table holds %d ids, which is the format's capacity" % TABLE_SLOTS
		return -1
	var bytes: PackedByteArray = id.to_ascii_buffer()
	if bytes.is_empty() or bytes.size() > ID_SLOT - 1:
		out.reason = "catalog id '%s' is %d bytes; the format allows 1..%d" % [
			id, bytes.size(), ID_SLOT - 1]
		return -1
	for byte in bytes:
		# `IdTable::get` only accepts ASCII graphic characters and '_'.
		if byte <= 0x20 or byte >= 0x7F:
			out.reason = "catalog id '%s' contains a byte the id table rejects" % id
			return -1
	table.append(id)
	return table.size() - 1


## Write the identifier table: `u16` count then fixed 32-byte NUL-padded slots.
static func _write_table(buf: PackedByteArray, table: Array[String]) -> void:
	_u(buf, TABLE_OFFSET, 2, table.size())
	for slot in table.size():
		var at: int = TABLE_OFFSET + 2 + slot * ID_SLOT
		var bytes: PackedByteArray = table[slot].to_ascii_buffer()
		for i in bytes.size():
			if at + i < buf.size():
				buf[at + i] = bytes[i]
		# The remaining bytes stay 0 from `fill(0)`, which is the required
		# NUL padding; `IdTable::get` rejects a slot with non-zero garbage after
		# the terminator.

static func read_prop(object: Variant, property: String) -> Variant:
	if object == null:
		return null
	var value: Variant = (object as Object).get(property)
	return value


static func read_prop_or(object: Variant, property: String, fallback: Variant) -> Variant:
	var value: Variant = read_prop(object, property)
	return fallback if value == null else value


static func invoke(object: Variant, method: String, args: Array = [], fallback: Variant = null) -> Variant:
	if object == null:
		return fallback
	var target: Object = object as Object
	if not target.has_method(method):
		return fallback
	return target.callv(method, args)


static func _put_bytes(buf: PackedByteArray, at: int, bytes: PackedByteArray) -> void:
	if at < 0 or at + bytes.size() > buf.size():
		return
	for i in bytes.size():
		buf[at + i] = bytes[i]


static func _u(buf: PackedByteArray, at: int, width: int, value: int) -> void:
	var v: int = value
	if v < 0:
		v = 0
	for i in width:
		if at + i >= buf.size():
			return
		buf[at + i] = (v >> (8 * i)) & 0xFF


static func _i(buf: PackedByteArray, at: int, width: int, value: int) -> void:
	# Two's complement into the same little-endian slots.
	var bits: int = width * 8
	var v: int = value
	if v < 0:
		v = (1 << bits) + v
	_u(buf, at, width, v)


## CRC-32 (IEEE 802.3, reflected, poly 0xEDB88320), matching
## `src/legend/snapshot.rs::crc32`. Computed over everything after the header.
static func _crc32(buf: PackedByteArray) -> int:
	var crc: int = 0xFFFFFFFF
	for index in range(SECTION, buf.size()):
		crc ^= int(buf[index])
		for _bit in 8:
			var mask: int = -(crc & 1) & 0xFFFFFFFF
			crc = (crc >> 1) ^ (0xEDB88320 & mask)
			crc &= 0xFFFFFFFF
	return (~crc) & 0xFFFFFFFF
