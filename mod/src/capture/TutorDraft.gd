extends RefCounted
## Read-only TeamBuildingScene adapter. The UI preselects every column, but
## LegendCampaign drafts in role order: only roles BEFORE the focus are fixed.

const Capture := preload("res://src/capture/TutorCapture.gd")
const LabelText := preload("res://src/TutorLabel.gd")
const PICK_CHAMPION := 95
const PICK_LEADER := 107
const ROSTER := 225
const ROLE_COUNT := 3


static func capture(tree: SceneTree) -> Dictionary:
	if tree == null or tree.paused or tree.current_scene == null:
		return {}
	# RootScene's GameStateMachine has no BattleStateMachine._get_current_state().
	var machine: Variant = tree.current_scene.get("game_state_machine")
	if not is_instance_valid(machine):
		return {}
	var states: Variant = machine.get("_states")
	if not states is Dictionary:
		return {}
	var state: Variant = states.get(machine.get("_current_state"))
	if not is_instance_valid(state):
		return {}
	var scene: Variant = state.get("_team_member_select_scene")
	if not _visible(scene) or scene.get("_is_initialized") != true or scene.get("_is_confirming") != false:
		return {}
	if Capture.read_prop(state.get("_tutorial_view"), "is_showing") \
			or Capture.invoke(tree.root.get_node_or_null("AstraInput"), "is_input_paused"):
		return {}
	var columns: Variant = scene.get("role_columns")
	var leader: Variant = scene.get("_is_selecting_leader")
	if not columns is Array or columns.size() != ROLE_COUNT or not leader is bool:
		return {}
	var focus := -1
	var ordered := [null, null, null]
	for column in columns:
		if not _visible(column) or column.get("allow_changes") != (not leader):
			return {}
		var selected: Variant = column.get("selected_unit")
		var index := _index(selected)
		if index < 0:
			return {}
		var role := Capture.CHAMPION_ROLE[index]
		if ordered[role] != null:
			return {}
		ordered[role] = column
		if column.get("is_selected"):
			if focus != -1:
				return {}
			focus = role
	if not leader and focus < 0:
		return {}
	return _encode(scene.get_instance_id(), ordered, ROLE_COUNT if leader else focus)


static func _visible(item: Variant) -> bool:
	return is_instance_valid(item) and item is CanvasItem \
		and not item.is_queued_for_deletion() and item.is_visible_in_tree()


static func _index(unit: Variant) -> int:
	if not is_instance_valid(unit):
		return -1
	var job: Variant = unit.get("job")
	return Capture.champion_index(str(job.get("id"))) if is_instance_valid(job) else -1


static func _encode(scene_id: int, columns: Array, pick: int) -> Dictionary:
	# campaign.rs::write_base_and_units + write_v4_tail: no board, no leader
	# or loadout yet. Draft champion codes are catalog indices PLUS one.
	var obs := PackedInt32Array()
	obs.resize(Capture.OBS)
	obs[0] = 4
	obs[3] = -1
	obs[5] = 1
	var mask := PackedByteArray()
	mask.resize(Capture.ACTIONS)
	var controls := {}
	var labels := {"draft_id": scene_id}
	var anchors := {}
	for role in mini(pick + 1, ROLE_COUNT):
		var column: Node = columns[role]
		var units: Variant = column.get("unit_list")
		var buttons: Variant = column.get("champion_buttons")
		if not units is Array or not buttons is Array or units.size() > buttons.size():
			return {}
		var selected: int = units.find(column.get("selected_unit"))
		if selected < 0:
			return {}
		# RoleSelectionColumn pairs these arrays by index, not child order.
		# Leader mode hides all portraits except the selected one in each column.
		for i in units.size():
			if role < pick and i != selected:
				continue
			var button: Variant = buttons[i]
			if not _visible(button) or not button is Control or button.get("is_enabled") != true:
				if role < pick:
					return {} # A locked earlier choice will be randomized on confirm.
				continue
			var index := _index(units[i])
			if index < 0 or Capture.CHAMPION_ROLE[index] != role:
				return {}
			if role < pick:
				obs[ROSTER + role] = index + 1
				if pick != ROLE_COUNT:
					continue
			var action := PICK_LEADER + role if pick == ROLE_COUNT else PICK_CHAMPION + index
			if mask[action] or controls.values().has(button):
				return {}
			mask[action] = 1
			controls[action] = button
			anchors[action] = button.get_instance_id()
			labels["draft:%d" % action] = LabelText.display_name(units[i].job)
	if controls.is_empty():
		return {}
	var signature := "draft:%s:%s:%s" % [obs.slice(ROSTER, ROSTER + ROLE_COUNT), labels, anchors]
	return {"obs": obs, "mask": mask, "labels": labels, "controls": controls, "signature": signature}
