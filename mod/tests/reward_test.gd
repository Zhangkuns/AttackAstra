extends SceneTree
## godot --headless --path mod --script res://tests/reward_test.gd

const Reward := preload("res://src/capture/TutorReward.gd")
const Labels := preload("res://src/TutorLabel.gd")
const Locale := preload("res://src/i18n/TutorLocale.gd")
const Contract := preload("res://src/TutorContract.gd")

class Data:
	var id: String
	func _init(value: String): id = value
	func tr_name(): return id.trim_suffix("_JOB").trim_prefix("SKILL_").trim_prefix("SPELL_").capitalize()

class Member:
	var job: Data
	var current_health := 4
	var max_health := 12
	var coordinates: Vector2i
	var team := 0
	var skill: Object
	var modifiers: Object
	var equipped_summon_skills := []
	var summon_skills := []
	func _init(id: String): job = Data.new(id)

class Upgrade:
	var owner: Data
	var passive_data: Data
	func _init(member: Member, id: String):
		owner = member.job
		passive_data = Data.new(id)

class Spell:
	var spell_data: Data
	func _init(id: String): spell_data = Data.new(id)

class Inventory:
	var team_members := [Member.new("ARCHITECT_JOB"), Member.new("TEMPLAR_JOB"), Member.new("ACOLYTE_JOB")]
	var leader_index := 1
	var spells := [Spell.new("SPELL_INTIMIDATE"), Spell.new("SPELL_PENANCE"), Spell.new("SPELL_AGGREGATE"), null]
	var equipped_upgrades := [Upgrade.new(team_members[1], "INQUISITION")]

class Scene extends Node:
	signal entering(state: int)
	var context: Object
	var state_machine: Object = self
	var _camp_screen: Control
	var _level_up_screen: Control
	var _summon_reward_screen: Control
	var _reward_screen: Control
	func _get_current_state(): return self

class Board extends Node:
	var battle: Object = self
	var result: Object = self
	var units: Object = self
	var map_controller: Object = self
	var current_graph: Object = self
	var graph_index := 0
	var scenario_index := 19
	var exp_total := 13
	var level_index := 1
	var action_count := 8
	var turn_number := 2
	var victory := true
	var teams := [[], []]
	var has_been_used_this_turn := true
	var data := Data.new("SPEED_UP")
	var value := 3
	var move_condition := 1
	var coordinates: Vector2i
	func get_all_instances(_all): return [self]
	func is_victory(): return victory
	func get_last_completed_node(): return self
	func get_completed_count(): return 1
	func get_team_units(side, _dead): return teams[side]
	func get_all_tiles(): return [self]

class Choice extends Control:
	var is_enabled := true
	var upgrade: Upgrade
	var spell_data: Data
	var label: Label
	func _init(parent: Node, spell: Spell = null):
		parent.add_child(self)
		if spell != null: spell_data = spell.spell_data

class Hub extends Control:
	var scroll_reward_button := Choice.new(self)
	var summon_reward_button := Choice.new(self)
	var level_up_button := Choice.new(self)
	var leave_button := Choice.new(self)
	var _enabled_buttons := [scroll_reward_button, summon_reward_button, level_up_button]

class Level extends Control:
	var upgrade_buttons := [Choice.new(self), Choice.new(self), Choice.new(self)]
	var _is_confirming := false

class Summons extends Control:
	var reward_buttons := [Choice.new(self), Choice.new(self), Choice.new(self)]
	var _skill_rewards := [Data.new("SKILL_BLOODLUST"), Data.new("SKILL_TEMPEST_COIL"), Data.new("SKILL_EARTHSHAKER")]
	var _reward_unit: Member
	var _is_initialized := false

class Scrolls extends Control:
	var _has_popped_rewards_once := true
	var _is_exiting := false
	var reward_container := Choice.new(self)
	var skip_button := Choice.new(self)
	var reward_options_left := [Spell.new("SPELL_SACRIFICE_1")]
	var reward_options_right := [Spell.new("SPELL_SECOND_DRAFT"), Spell.new("SPELL_GUARD")]
	var reward_buttons_left := [Choice.new(self, reward_options_left[0])]
	var reward_buttons_right := [Choice.new(self, reward_options_right[0]), Choice.new(self, reward_options_right[1])]
	var single_reward_bg_left := Choice.new(self)
	var double_reward_bg_right := Choice.new(self)
	var _selected_rewards := []
	var _replacement_modal: Control

class Modal extends Control:
	var _replace_count := 2
	var _is_confirming := false
	var _replaced_inventory_indices := []
	var _dropped_reward_indices := []
	var inventory_spell_buttons := []
	var selected_spell_buttons := []

var scene := Scene.new()
var inventory := Inventory.new()
var locale := Locale.new()
var failures := 0
var checks := 0

func _init():
	_run.call_deferred()

func check(ok: bool, message: String):
	checks += 1
	if not ok:
		failures += 1
		printerr("FAIL: ", message)

func expect(page: Control, actions: Array) -> Dictionary:
	check(Reward.visible_screen(scene) == page, "active page")
	var captured := Reward.capture(page, inventory)
	var legal := Array(Contract.unpack_actions(Contract.pack_bits(captured.mask).bits))
	check(legal == actions, "expected %s, saw %s" % [actions, legal])
	check(captured.labels.reward_id == page.get_instance_id(), "screen identity")
	for action in legal:
		check(Reward.choice_control(page, action) != null, "missing anchor %d" % action)
	return captured

func _run():
	root.add_child(scene)
	locale.load_tables()
	locale.set_locale("en")
	var team := inventory.team_members
	team[1].equipped_summon_skills.append(Data.new("SKILL_JUDGEMENT"))
	var hub := Hub.new()
	scene.add_child(hub)
	scene._camp_screen = hub
	hub.summon_reward_button.label = Label.new()
	hub.summon_reward_button.add_child(hub.summon_reward_button.label)
	hub.summon_reward_button.label.text = "Zodiac"
	var c := expect(hub, [110, 111, 112])
	_terminal_board(c.tail.duplicate())
	check(Labels.action_label(111, locale, c.labels) == "Zodiac", "hub button name")
	check(Array(c.tail.slice(0, 9)) == [11, 1, 2, 1, 73, 7, 10, 0, 76], "role order and leader")
	check(Array(c.tail.slice(20, 22)) == [11, 107] and c.tail[34] == 0, "leader passive, no offer")
	hub.scroll_reward_button.hide()
	hub.level_up_button.is_enabled = false
	expect(hub, [111])
	hub._enabled_buttons = [hub.leave_button]
	expect(hub, [94])
	check(Reward.choice_control(hub, 94) == hub.leave_button, "continue")
	hub.hide()
	var level := Level.new()
	scene.add_child(level)
	scene._level_up_screen = level
	for i in 3:
		level.upgrade_buttons[i].upgrade = Upgrade.new(team[i], ["SKEPTICISM", "PEARLESCENT_ARMOR", "IMMOLATE"][i])
	level.upgrade_buttons[0].move_to_front()
	level.upgrade_buttons[2].modulate.a = 0
	check(Reward.visible_screen(scene) == null, "no partial row while fading in")
	level.upgrade_buttons[2].modulate.a = 1
	c = expect(level, [117, 118, 119])
	check(Array(c.tail.slice(34)) == [3, 0, 2, 187, 11, 139, 1, 103], "button order, not tree order")
	for i in 6:
		inventory.equipped_upgrades.append(level.upgrade_buttons[i % 3].upgrade)
	inventory.equipped_upgrades.append(Upgrade.new(team[0], "UNKNOWN_EIGHTH"))
	var projected := Reward.capture(level, inventory)
	check(Array(projected.tail.slice(20, 34)) == [11, 107, 2, 187, 11, 139, 1, 103, 2, 187, 11, 139, 1, 103], "first seven pairs in order")
	check(projected.tail.slice(34) == c.tail.slice(34), "eighth upgrade cannot overwrite offer")
	inventory.equipped_upgrades.resize(1)
	check(Labels.action_label(119, locale, c.labels) == "Acolyte: Immolate", "named passive")
	check(c.tail[22] == 0, "no preview passive")
	level.upgrade_buttons[1].hide()
	expect(level, [117, 119])
	level._is_confirming = true
	check(Reward.visible_screen(scene) == null, "no confirmation frame")
	level.hide()
	inventory.equipped_upgrades.append(level.upgrade_buttons[2].upgrade)
	var summons := Summons.new()
	scene.add_child(summons)
	scene._summon_reward_screen = summons
	summons._reward_unit = team[0]
	check(Reward.visible_screen(scene) == null, "no entrance frame")
	summons._is_initialized = true
	team[0].summon_skills.append(summons._skill_rewards[1])
	c = expect(summons, [114, 115, 116])
	check(Array(c.tail.slice(34)) == [2, 3, 18, 5, 44, 0, 0, 0], "summon owner is role + 1")
	check(c.tail[16] == 0 and c.tail[23] == 103, "only committed inventory")
	check(Labels.action_label(115, locale, c.labels) == "Architect: Tempest Coil", "named summon")
	summons._skill_rewards[0].id = "UNKNOWN"
	check(Reward.capture(summons, inventory).is_empty(), "unknown is not empty")
	summons.hide()
	_scrolls()
	scene.free()
	print("REWARD: %d checks, %d failures" % [checks, failures])
	quit(int(failures != 0))

func _terminal_board(tail: PackedInt32Array):
	var board := Board.new()
	scene.context = board
	var team := inventory.team_members
	var tiles := Reward.Capture.TILE_COORDS
	board.coordinates = tiles[4]
	board.teams = [team, [Member.new("FIRE_MINION_JOB")]]
	board.teams[1][0].coordinates = tiles[3]
	board.teams[1][0].team = 1
	for i in 3: team[i].coordinates = tiles[i]
	team[1].skill = board
	team[1].modifiers = board
	team[2].current_health = 0
	Reward.watch_victory(scene)
	Reward.watch_victory(scene)
	check(scene.entering.get_connections().size() == 1, "single synchronous hook")
	scene.entering.emit(1)
	team[1].coordinates = tiles[5]
	team[1].current_health = 12
	team[2].current_health = 12
	board.teams[1].clear()
	board.move_condition = 0
	board.has_been_used_this_turn = false
	board.value = 0
	board.turn_number = 0
	board.exp_total = 42
	var obs := Reward.observation(scene, board, tail, 436)
	check(Array(obs.slice(4, 8)) == [42, 2, 2, 8], "fresh XP and terminal counters")
	check(Array(obs.slice(18, 22)) == [1, 4, 12, 897], "terminal HP, used and speed flags")
	check(obs[25] == 0 and obs[32] == 40 and obs[38] == 1, "dead omitted, minion and obstacle retained")
	tail[34] = 3
	obs = Reward.observation(scene, board, tail, 436)
	check(obs[259] == 3 and obs[19] == 4 and obs[267] == 0, "fresh offer, stable board")
	board.victory = false
	scene.entering.emit(1)
	obs = Reward.observation(scene, board, tail, 436)
	check(obs[18] == 0 and obs[47] == 12 and obs[32] == 0, "resume keeps advice without stale terminal board")
	team[1].skill = null
	team[1].modifiers = null
	scene.context = null
	board.free()

func _scrolls():
	var page := Scrolls.new()
	scene._reward_screen = page
	scene.add_child(page)
	var c := expect(page, [113, 120, 169, 170, 171, 174, 180])
	check(Reward.choice_control(page, 169) == page.double_reward_bg_right, "right group")
	check(Labels.action_label(169, locale, c.labels) == "Take Guard", "drop first")
	inventory.spells[3] = Spell.new("SPELL_EVOKE")
	page.reward_container.hide()
	page._selected_rewards = page.reward_options_right
	var modal := Modal.new()
	page.add_child(modal)
	page._replacement_modal = modal
	for spell in inventory.spells: modal.inventory_spell_buttons.append(Choice.new(modal, spell))
	for spell in page._selected_rewards: modal.selected_spell_buttons.append(Choice.new(modal, spell))
	c = expect(modal, [172, 173, 175, 176, 177, 181, 182, 183, 186, 193, 194, 195, 198, 204])
	check(Reward.choice_control(page, 113) == null, "no underlying skip")
	check(Reward.choice_control(modal, 177) == modal.inventory_spell_buttons[0], "first discard")
	modal._replaced_inventory_indices = [0]
	modal.inventory_spell_buttons[0].hide()
	c = expect(modal, [172, 173, 177, 183, 195])
	check(Reward.choice_control(modal, 177) == modal.inventory_spell_buttons[1], "second discard")
	check(Reward.choice_control(modal, 173) == modal.selected_spell_buttons[1], "drop new after old")
	check(Labels.action_label(173, locale, c.labels) == "× Guard", "label names discarded spell")
	modal._replaced_inventory_indices.clear()
	modal.inventory_spell_buttons[0].show()
	modal._dropped_reward_indices = [1]
	modal.selected_spell_buttons[1].hide()
	expect(modal, [173, 176, 182, 194])
	modal._is_confirming = true
	check(Reward.visible_screen(scene) == null, "cancel clears")
	modal.queue_free()
	page.reward_container.show()
	check(Reward.visible_screen(scene) == page, "reopened")
	page._is_exiting = true
	check(Reward.visible_screen(scene) == null, "exit clears")
