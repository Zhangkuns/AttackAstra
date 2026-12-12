extends RefCounted
## Read-only adapter for the victory screen's scroll choice. See LegendParty's
## write_observation and scroll_choice_valid in src/legend/camp.rs.

const Capture := preload("res://src/capture/TutorCapture.gd")
const Contract := preload("res://src/TutorContract.gd")
const LabelText := preload("res://src/TutorLabel.gd")
const SKIP := 113
const LEFT := 120
const RIGHT := 168
const CATALOG := "res://src/capture/legend-camp-catalog.json"
static var _codes := {}


static func visible_screen(scene: Node) -> Control:
	var state: Variant = Capture.invoke(Capture.read_prop(scene, "state_machine"), "_get_current_state")
	var screen: Variant = Capture.read_prop(state, "_reward_screen")
	if not is_instance_valid(screen) or not screen is Control or not screen.is_visible_in_tree():
		return null
	if screen.get("_is_exiting") or not screen.get("_has_popped_rewards_once"):
		return null
	for key in ["reward_container", "skip_button"]:
		var control := screen.get(key) as Control
		if control == null or not control.is_visible_in_tree():
			return null
	return screen


static func choice_control(screen: Control, action: int) -> Control:
	if action == SKIP:
		return screen.get("skip_button") as Control
	if action < LEFT or action > 215:
		return null
	var side := "left" if action < RIGHT else "right"
	for prefix in ["single_reward_bg_", "double_reward_bg_"]:
		var bg := screen.get(prefix + side) as Control
		if bg != null and bg.is_visible_in_tree():
			return bg
	return null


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


## Tail starts at obs[225]. Zero is reserved for an empty slot, never an
## unknown ID. Return nothing on an incompatible inventory or catalog.
static func capture(screen: Control, inventory: Object) -> Dictionary:
	if inventory == null or not _load_codes():
		return {}
	var members: Array = inventory.get("team_members")
	var spells: Array = inventory.get("spells")
	var leader: int = inventory.get("leader_index")
	if members.size() != 3 or spells.size() != 4 or leader < 0 or leader >= 3:
		return {}
	var tail := PackedInt32Array()
	tail.resize(42)
	for i in members.size():
		var champion := _code("champions", members[i].job)
		if champion <= 0 or champion > Capture.CHAMPION_ROLE.size():
			return {}
		var role := Capture.CHAMPION_ROLE[champion - 1]
		if tail[role] != 0:
			return {}
		tail[role] = champion
		if i == leader:
			tail[3] = role + 1
		var summons: Array = members[i].equipped_summon_skills
		for j in mini(4, summons.size()):
			tail[8 + role * 4 + j] = _code("summons", summons[j])
	var occupied := 0
	for i in spells.size():
		if spells[i] != null:
			occupied |= 1 << i
			tail[4 + i] = _code("spells", spells[i].spell_data)
	var upgrades: Array = inventory.get("equipped_upgrades")
	for i in mini(7, upgrades.size()):
		tail[20 + i * 2] = _code("champions", upgrades[i].owner)
		tail[21 + i * 2] = _code("passives", upgrades[i].passive_data)
	tail[34] = 1
	var mask := PackedByteArray()
	mask.resize(Contract.ACTION_SPACE)
	mask[SKIP] = 1
	var names := {"reward_id": screen.get_instance_id(), "offers": [[], []]}
	var sides := [screen.get("reward_options_left"), screen.get("reward_options_right")]
	for side in 2:
		var group: Array = sides[side]
		if group.size() > 2:
			return {}
		for i in group.size():
			var spell: Object = group[i].spell_data
			tail[36 + side * 2 + i] = _code("spells", spell)
			names.offers[side].append(LabelText.display_name(spell))
		add_choices(mask, side, occupied, group.size())
	if tail.has(-1) or mask.count(1) == 1:
		return {}
	return {"tail": tail, "mask": mask, "labels": names}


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
