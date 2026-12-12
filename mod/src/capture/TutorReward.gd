extends RefCounted
## Read-only victory UI -> LegendParty::write_observation and campaign::camp_mask.

const Capture := preload("res://src/capture/TutorCapture.gd")
const Contract := preload("res://src/TutorContract.gd")
const LabelText := preload("res://src/TutorLabel.gd")
const HUB := {94: "leave_button", 110: "scroll_reward_button", 111: "summon_reward_button", 112: "level_up_button"}
const SKIP := 113
const SUMMON := 114
const UPGRADE := 117
const LEFT := 120
const RIGHT := 168
const SIDES := ["left", "right"]
const CATALOG := "res://src/capture/legend-camp-catalog.json"
static var _codes := {}
static var _terminal := PackedInt32Array()
static var _terminal_battle := 0
static var _fallback_reported := 0


static func visible_screen(scene: Node) -> Control:
	var state: Variant = Capture.invoke(Capture.read_prop(scene, "state_machine"), "_get_current_state")
	for key in ["_reward_screen", "_summon_reward_screen", "_level_up_screen", "_camp_screen"]:
		var screen: Variant = Capture.read_prop(state, key)
		if not _visible(screen):
			continue
		# Use the modal's own instance ID: opening/canceling must invalidate the
		# underlying card frame, even when the same side still ranks first.
		var modal: Variant = screen.get("_replacement_modal")
		if _visible(modal):
			return modal if not modal.get("_is_confirming") and not screen.get("_is_exiting") else null
		if screen.get("_is_exiting") or screen.get("_is_confirming"):
			return null
		# The game staggers alpha tweens. Never price the first card as the
		# only choice while the rest of the row is still transparent.
		var row: Array = []
		match key:
			"_reward_screen":
				if not screen.get("_has_popped_rewards_once") or not _visible(screen.get("reward_container")):
					return null
				row = [screen.get("skip_button")] # last to fade in
			"_summon_reward_screen":
				if not screen.get("_is_initialized"):
					return null
				row = screen.get("reward_buttons")
			"_level_up_screen":
				row = screen.get("upgrade_buttons")
			"_camp_screen":
				row = screen.get("_enabled_buttons")
		for button: Control in row:
			if button.visible and button.modulate.a <= 0.0:
				return null
		var panel: Variant = screen.get("action_panel")
		if panel == null:
			panel = Capture.read_prop(screen.get("hud"), "action_panel")
		if Capture.invoke(Capture.read_prop(panel, "player_hud"), "has_spell_hovered"):
			return null
		return screen
	return null


static func _visible(control: Variant) -> bool:
	return is_instance_valid(control) and control is Control and not control.is_queued_for_deletion() \
		and control.is_visible_in_tree() and control.modulate.a > 0.0


static func _enabled(button: Variant) -> bool:
	return _visible(button) and button.get("is_enabled") == true


static func choice_control(screen: Control, action: int) -> Control:
	if not _visible(screen) or screen.get("_is_exiting") or screen.get("_is_confirming"):
		return null
	if HUB.has(action):
		var button: Variant = screen.get(HUB[action])
		return button if _enabled(button) and button in screen.get("_enabled_buttons") else null
	if action >= SUMMON and action < LEFT:
		var summon := action < UPGRADE
		var buttons: Variant = screen.get("reward_buttons" if summon else "upgrade_buttons")
		var index := action - (SUMMON if summon else UPGRADE)
		if not buttons is Array or index >= buttons.size() or not _enabled(buttons[index]):
			return null
		if summon:
			return buttons[index] if screen.get("_is_initialized") and index < screen.get("_skill_rewards").size() else null
		return buttons[index] if buttons[index].get("upgrade") != null else null
	if action >= LEFT and action < 216 and "_replace_count" in screen:
		return _next_discard(screen, action)
	if not _visible(screen.get("reward_container")) or _visible(screen.get("_replacement_modal")):
		return null
	if action == SKIP:
		return screen.get("skip_button") if _enabled(screen.get("skip_button")) else null
	if action < LEFT or action > 215:
		return null
	var side: String = SIDES[int(action >= RIGHT)]
	var group: Array = screen.get("reward_options_" + side)
	var buttons: Array = screen.get("reward_buttons_" + side)
	if group.is_empty() or group.size() > buttons.size():
		return null
	for i in group.size():
		if not _enabled(buttons[i]) or buttons[i].spell_data != group[i].spell_data:
			return null
	var bg: Variant = screen.get(("single_reward_bg_" if group.size() == 1 else "double_reward_bg_") + side)
	return bg if _visible(bg) else null


## One Legend action describes the entire swap. The game asks for one burn
## at a time. Require every prior burn and all remaining buttons to match.
static func _next_discard(modal: Control, action: int) -> Control:
	var parent := modal.get_parent()
	var side: String = SIDES[int(action >= RIGHT)]
	var selected: Array = parent.get("_selected_rewards")
	if selected.is_empty() or selected != parent.get("reward_options_" + side):
		return null
	var replace := ((action - LEFT) / 3) & 15
	var drop := (action - LEFT) % 3
	if _bits(replace) + _bits(drop) != modal.get("_replace_count") or drop >> selected.size():
		return null
	var first: Control = null
	for row in 2:
		var remaining := replace if row == 0 else drop
		var done: Array = modal.get("_replaced_inventory_indices" if row == 0 else "_dropped_reward_indices")
		var buttons: Array = modal.get("inventory_spell_buttons" if row == 0 else "selected_spell_buttons")
		for i: int in done:
			if i < 0 or i >= buttons.size() or not (remaining & (1 << i)):
				return null
			remaining &= ~(1 << i)
		if remaining >> buttons.size():
			return null
		for i in buttons.size():
			if remaining & (1 << i):
				if not _enabled(buttons[i]) or buttons[i].spell_data == null:
					return null
				if first == null:
					first = buttons[i]
	return first


static func _load_codes() -> bool:
	if not _codes.is_empty():
		return true
	var path := CATALOG
	if not FileAccess.file_exists(path):
		path = ProjectSettings.globalize_path("res://").path_join("../data/legend-camp-catalog.json").simplify_path()
	if not FileAccess.file_exists(path):
		return false
	var catalog: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	if not catalog is Dictionary:
		return false
	var codes := {}
	for kind in ["champions", "summons", "spells", "passives"]:
		codes[kind] = {}
		var rows: Array = catalog[kind].keys() if kind == "passives" else catalog[kind]
		if kind == "passives":
			rows.sort() # Rust's BTreeMap order
		for i in rows.size():
			var id: String = rows[i] if kind == "passives" else rows[i].id
			codes[kind][id] = i + 1
	_codes = codes
	return true


static func _code(kind: String, data: Object) -> int:
	return _codes[kind].get(str(Capture.read_prop(data, "id")), -1)


static func scroll_code(id: String) -> int:
	return _codes.spells.get(id, -1) if _load_codes() else -1


## BattleStateMachine emits entering after switching states but before enter()
## resets skill usage, moves and heals champions, and removes obstacles.
static func watch_victory(scene: Node) -> void:
	var machine: Object = Capture.read_prop(scene, "state_machine")
	if machine == null or not machine.has_signal("entering"):
		return
	var callback := _on_entering.bind(scene)
	if not machine.is_connected("entering", callback):
		machine.connect("entering", callback)


static func _on_entering(_state: int, scene: Node) -> void:
	_terminal.clear()
	_terminal_battle = 0
	_fallback_reported = 0
	var state: Object = Capture.invoke(scene.state_machine, "_get_current_state")
	if state == null or not "_camp_screen" in state:
		return
	var battle: Object = scene.context.battle
	if not Capture.invoke(battle, "is_victory"):
		return # Region-end resume also enters this state.
	_terminal = _board(scene.context, battle)
	if not _terminal.is_empty():
		_terminal_battle = battle.get_instance_id()
		print("[AstraTutor] cached terminal camp board before victory cleanup")


## Only obs[6:225] is frozen. XP, level, inventory and offers keep changing.
static func observation(scene: Node, run: Object, tail: PackedInt32Array, width: int) -> PackedInt32Array:
	var ctx: Object = scene.get("context")
	var battle: Object = Capture.read_prop(ctx, "battle")
	var graph: Object = run.get("current_graph")
	var node: Object = Capture.invoke(graph, "get_last_completed_node")
	if battle == null or node == null:
		return PackedInt32Array()
	var team := Capture.live_team(Capture.read_prop(ctx, "units"))
	if team.size() < 3:
		return PackedInt32Array()
	for role in 3:
		if _code("champions", team[role].job) != tail[role]:
			return PackedInt32Array()
	var obs := _terminal.duplicate()
	if _terminal_battle != battle.get_instance_id():
		if _fallback_reported != battle.get_instance_id():
			_fallback_reported = battle.get_instance_id()
			print("[AstraTutor] camp: terminal board unavailable (resume or missed victory); advice uses approximate current board")
		obs = _board(ctx, battle)
	if obs.is_empty():
		return obs
	obs[0] = 1
	obs[1] = run.graph_index
	obs[2] = graph.get_completed_count() - 1
	obs[3] = node.scenario_index
	obs[4] = mini(run.exp_total, 32767)
	obs[5] = run.level_index + 1
	obs.append_array(tail)
	obs.resize(width)
	return obs


static func _board(ctx: Object, battle: Object) -> PackedInt32Array:
	var tiles: Variant = Capture.invoke(ctx.map_controller, "get_all_tiles")
	if not tiles is Array:
		return PackedInt32Array()
	var obs := PackedInt32Array()
	obs.resize(225)
	obs[6] = mini(battle.turn_number, 32767)
	obs[7] = clampi(Capture.read_prop_or(battle.result, "action_count", 0), -32768, 32767)
	for i in Capture.TILE_COORDS.size():
		obs[8 + i * 7] = Capture.TILE_COORDS[i].x
		obs[9 + i * 7] = Capture.TILE_COORDS[i].y
	for tile in tiles:
		var i := Capture.tile_index(tile.coordinates)
		if i >= 0:
			obs[10 + i * 7] = int(tile.move_condition == 1)
	# LegendCampaign::write_base_and_units retains all living occupants,
	# including surviving minions. Camp has no extended modifier block.
	var errors: Array[String] = []
	for side in 2:
		var units: Variant = Capture.invoke(ctx.units, "get_team_units", [side, true])
		if not units is Array:
			return PackedInt32Array()
		for unit in units:
			if unit.current_health <= 0:
				continue
			var u := Capture._unit_dictionary(unit, obs[6], errors)
			if u.is_empty() or obs[11 + u.tile * 7] != 0:
				return PackedInt32Array()
			var base: int = 11 + u.tile * 7
			obs[base] = u.job + 1
			obs[base + 1] = mini(u.health, 32767)
			obs[base + 2] = mini(u.max_health, 32767)
			obs[base + 3] = u.used | (u.protect << 1) | (u.fatigue << 2) | (u.curse << 3) \
				| (u.poison << 4) | (u.confuse << 5) | (u.rebirth << 6) \
				| (int(u.speed_up > 0) << 7) | (mini(u.speed_up, 127) << 8)
	return obs


## Tail starts at obs[225]. Zero is reserved for an empty slot, never an
## unknown ID. Return nothing on an incompatible inventory or catalog.
static func capture(screen: Control, inventory: Object) -> Dictionary:
	if not _visible(screen) or inventory == null or not _load_codes():
		return {}
	# The summon preview appends to unit.summon_skills, and all upgrade
	# candidates are sandboxed on units. Only inventory is committed.
	var members: Variant = inventory.get("team_members")
	var spells: Variant = inventory.get("spells")
	var upgrades: Variant = inventory.get("equipped_upgrades")
	var leader: Variant = inventory.get("leader_index")
	if not members is Array or not spells is Array or not upgrades is Array or not leader is int:
		return {}
	if members.size() != 3 or spells.size() != 4 or leader < 0 or leader >= 3:
		return {}
	var tail := PackedInt32Array()
	tail.resize(42)
	for i in members.size():
		var champion := _code("champions", Capture.read_prop(members[i], "job"))
		if champion <= 0 or champion > Capture.CHAMPION_ROLE.size():
			return {}
		var role := Capture.CHAMPION_ROLE[champion - 1]
		if tail[role] != 0:
			return {}
		tail[role] = champion
		if i == leader:
			tail[3] = role + 1
		var summons: Variant = members[i].get("equipped_summon_skills")
		if not summons is Array or summons.size() > 4:
			return {}
		for j in summons.size():
			tail[8 + role * 4 + j] = _code("summons", summons[j])
	var occupied := 0
	for i in spells.size():
		if spells[i] != null:
			occupied |= 1 << i
			tail[4 + i] = _code("spells", spells[i].spell_data)
	# LegendParty::write_observation projects only the first seven pairs.
	for i in mini(7, upgrades.size()):
		if upgrades[i] == null:
			return {}
		tail[20 + i * 2] = _code("champions", upgrades[i].owner)
		tail[21 + i * 2] = _code("passives", upgrades[i].passive_data)
		if not tail.slice(0, 3).has(tail[20 + i * 2]):
			return {}
	var mask := PackedByteArray()
	mask.resize(Contract.ACTION_SPACE)
	var names := {"reward_id": screen.get_instance_id(), "camp": {}}
	if "leave_button" in screen:
		for action: int in HUB:
			var button := choice_control(screen, action)
			if button != null:
				mask[action] = 1
				var label := button.get("label") as Label
				if label != null:
					names.camp[action] = label.tr(label.text, label.translation_context)
		if mask[94] and mask.count(1) != 1:
			return {}
	elif "upgrade_buttons" in screen:
		tail[34] = 3
		for i in 3:
			var button := choice_control(screen, UPGRADE + i)
			if button == null:
				continue
			var upgrade: Object = button.get("upgrade")
			tail[36 + 2 * i] = _code("champions", upgrade.owner)
			tail[37 + 2 * i] = _code("passives", upgrade.passive_data)
			if not tail.slice(0, 3).has(tail[36 + 2 * i]):
				return {}
			mask[UPGRADE + i] = 1
			names.camp[UPGRADE + i] = [LabelText.display_name(upgrade.owner), LabelText.display_name(upgrade.passive_data)]
	elif "_skill_rewards" in screen:
		var job: Object = Capture.read_prop(screen.get("_reward_unit"), "job")
		tail[34] = 2
		tail[35] = tail.slice(0, 3).find(_code("champions", job)) + 1
		if tail[35] == 0 or screen.get("_skill_rewards").size() > 3:
			return {}
		for i in 3:
			if choice_control(screen, SUMMON + i) == null:
				continue
			var skill: Object = screen.get("_skill_rewards")[i]
			tail[36 + i] = _code("summons", skill)
			mask[SUMMON + i] = 1
			names.camp[SUMMON + i] = [LabelText.display_name(job), LabelText.display_name(skill)]
	elif "reward_options_left" in screen or "_replace_count" in screen:
		if not _scrolls(screen, spells, occupied, tail, mask, names):
			return {}
	if tail.has(-1) or not mask.has(1):
		return {}
	return {"tail": tail, "mask": mask, "labels": names}


static func _scrolls(screen: Control, spells: Array, occupied: int, tail: PackedInt32Array,
		mask: PackedByteArray, names: Dictionary) -> bool:
	var replacing := "_replace_count" in screen
	var page := screen.get_parent() if replacing else screen
	if replacing:
		var slots: Array = screen.get("inventory_spell_buttons")
		var rewards: Array = screen.get("selected_spell_buttons")
		var selected: Array = page.get("_selected_rewards")
		if slots.size() != 4 or rewards.size() < selected.size():
			return false
		for i in 4:
			if slots[i].spell_data != Capture.read_prop(spells[i], "spell_data"):
				return false
		for i in selected.size():
			if rewards[i].spell_data != selected[i].spell_data:
				return false
	elif choice_control(screen, SKIP) != null:
		mask[SKIP] = 1
	tail[34] = 1
	names.offers = [[], []]
	for side in 2:
		var group: Array = page.get("reward_options_" + SIDES[side])
		if group.size() > 2:
			return false
		for i in group.size():
			var spell: Object = Capture.read_prop(group[i], "spell_data")
			if spell == null:
				return false
			tail[36 + side * 2 + i] = _code("spells", spell)
			names.offers[side].append(LabelText.display_name(spell))
		add_choices(mask, side, occupied, group.size())
	for action in range(LEFT, 216):
		if not mask[action]:
			continue
		var target := choice_control(screen, action)
		if target == null:
			mask[action] = 0
		elif replacing:
			names.camp[action] = LabelText.display_name(target.get("spell_data"))
	return true


static func add_choices(mask: PackedByteArray, side: int, occupied: int, count: int) -> void:
	if count < 1 or count > 2:
		return
	var excess := maxi(0, count + _bits(occupied) - 4)
	for replace in 16:
		if replace & ~occupied:
			continue
		# Drop is a bit mask over at most two new scrolls, at most one dropped.
		for drop in count + 1:
			if _bits(replace) + int(drop != 0) == excess:
				mask[LEFT + (side * 16 + replace) * 3 + drop] = 1


static func _bits(value: int) -> int:
	var count := 0
	while value:
		value &= value - 1
		count += 1
	return count
