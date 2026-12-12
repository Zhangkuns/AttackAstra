extends SceneTree
## godot --headless --path mod --script res://tests/draft_test.gd

const Draft := preload("res://src/capture/TutorDraft.gd")

class Job:
	var id: String
	var title: String

	func tr_name() -> String:
		return title

class Unit:
	var job := Job.new()

class Portrait extends Control:
	var is_enabled := true

class Column extends Node2D:
	var unit_list: Array[Unit] = []
	var champion_buttons: Array[Portrait] = []
	var selected_unit: Unit
	var is_selected := false
	var allow_changes := true

	func _init(jobs: Array, selected: int) -> void:
		for title: String in jobs:
			var unit := Unit.new()
			unit.job.id = title.to_upper() + "_JOB"
			unit.job.title = "Localized " + title
			unit_list.append(unit)
			var portrait := Portrait.new()
			add_child(portrait)
			champion_buttons.push_front(portrait) # Reverse child order as in the game.
		selected_unit = unit_list[selected]

class Team extends Node2D:
	var role_columns: Array[Column] = []
	var _is_initialized := true
	var _is_selecting_leader := false
	var _is_confirming := false

class State:
	var _team_member_select_scene: Team

class Machine:
	var _states := {6: State.new()}
	var _current_state := 6

class Game extends Node:
	var game_state_machine := Machine.new()

var checks := 0
var failures := 0


func _init() -> void:
	_run.call_deferred()


func _check(ok: bool, description: String) -> void:
	checks += 1
	if not ok:
		failures += 1
		push_error(description)


func _expect(row: Dictionary, roster: Array, actions: Array) -> void:
	var obs := PackedInt32Array()
	obs.resize(448)
	obs[0] = 4
	obs[3] = -1
	obs[5] = 1
	for i in 3:
		obs[225 + i] = roster[i]
	var mask := PackedByteArray()
	mask.resize(592)
	for action in actions:
		mask[action] = 1
	_check(row.get("obs") == obs, "draft observation %s" % str(roster))
	_check(row.get("mask") == mask, "legal mask %s" % str(actions))
	var controls: Dictionary = row.get("controls", {})
	_check(controls.keys() == actions, "frame targets %s" % str(actions))


func _run() -> void:
	_check(Draft.capture(self).is_empty(), "no current scene")
	var game := Game.new()
	root.add_child(game)
	current_scene = game
	var team := Team.new()
	game.add_child(team)
	game.game_state_machine._states[6]._team_member_select_scene = team
	var knight := Column.new(["Tyrant", "Bastion", "Bombard", "Templar"], 2)
	var mage := Column.new(["Sorcerer", "Druid", "Acolyte", "Oracle"], 3)
	var rogue := Column.new(["Gladiator", "Butcher", "Hunter", "Architect"], 3)
	team.role_columns.assign([rogue, knight, mage]) # Must map by role, not UI order.
	for column in team.role_columns:
		team.add_child(column)
	_check(Draft.capture(self).is_empty(), "missing focus")
	knight.is_selected = true
	var first := Draft.capture(self)
	_expect(first, [0, 0, 0], [106, 97, 98, 105])
	_check(first.labels.draft_id == team.get_instance_id(), "screen identity")
	_check(first.controls[98] == knight.champion_buttons[2], "portrait by unit index")
	_check(first.labels["draft:98"] == "Localized Bombard", "translated name")
	_check(first.signature == Draft.capture(self).signature, "stable repeated capture")
	knight.selected_unit.job.title = "Renamed"
	_check(first.signature != Draft.capture(self).signature, "translated names invalidate cache")
	knight.champion_buttons[0].is_enabled = false
	knight.champion_buttons[1].hide()
	var limited := Draft.capture(self)
	_expect(limited, [0, 0, 0], [98, 105])
	_check(not knight.champion_buttons[0].is_enabled and not knight.champion_buttons[1].visible,
		"capture did not mutate buttons")
	mage.is_selected = true
	_check(Draft.capture(self).is_empty(), "ambiguous focus")
	knight.is_selected = false
	_expect(Draft.capture(self), [4, 0, 0], [104, 100, 95, 103])
	knight.selected_unit = knight.unit_list[0]
	_check(Draft.capture(self).is_empty(), "locked prefix will be randomized")
	knight.selected_unit = knight.unit_list[2]
	mage.is_selected = false
	rogue.is_selected = true
	_expect(Draft.capture(self), [4, 9, 0], [101, 99, 102, 96])
	rogue.unit_list[0].job.id = "UNKNOWN_JOB"
	_check(Draft.capture(self).is_empty(), "unknown option")
	rogue.unit_list[0].job.id = "GLADIATOR_JOB"
	team._is_selecting_leader = true
	_check(Draft.capture(self).is_empty(), "incomplete phase transition")
	for column in team.role_columns:
		column.allow_changes = false
		for i in column.unit_list.size():
			column.champion_buttons[i].visible = column.unit_list[i] == column.selected_unit
	var leader := Draft.capture(self)
	_expect(leader, [4, 9, 2], [107, 108, 109])
	_check(leader.controls[107] == knight.champion_buttons[2] and leader.controls[108] == mage.champion_buttons[3]
		and leader.controls[109] == rogue.champion_buttons[3], "leader anchors in training order")
	_check(leader.labels["draft:108"] == "Localized Oracle", "leader name")
	team._is_confirming = true
	_check(Draft.capture(self).is_empty(), "confirming or shuffling")
	team._is_confirming = false
	game.game_state_machine._current_state = 7
	_check(Draft.capture(self).is_empty(), "inactive state")
	game.game_state_machine._current_state = 6
	mage.champion_buttons[3].queue_free()
	_check(Draft.capture(self).is_empty(), "retiring leader control")
	print("Draft: %d checks, %d failures" % [checks, failures])
	quit(int(failures != 0))
