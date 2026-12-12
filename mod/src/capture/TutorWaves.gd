extends RefCounted

const Capture := preload("res://src/capture/TutorCapture.gd")
const EXTRA := "res://content/difficulties/DifficultyScriptExtraMinionInAstra.gd"


## Ten i32s: base count, one-based rotating node (zero for fixed), eight jobs.
## An empty array signals an unsupported wave, not a wave with zero spawns.
static func capture(scene: Node) -> Array:
	var battle: Object = Capture.read_prop(Capture.read_prop(scene, "context"), "battle")
	if battle == null:
		return []
	var params: Object = Capture.read_prop(battle, "parameters")
	var jobs: Variant = Capture.read_prop_or(params, "minion_jobs", [])
	if not jobs is Array or jobs.size() > 8:
		return []
	var row := [jobs.size(), 0, 0, 0, 0, 0, 0, 0, 0, 0]
	for i in jobs.size():
		var code := Capture.job_code(str(Capture.read_prop(jobs[i], "id")))
		if code < 39 or code > 44:
			return []
		row[2 + i] = code
	var biome: Object = Capture.read_prop(Capture.read_prop(battle, "graph"), "biome")
	if jobs.is_empty() or str(Capture.read_prop(biome, "id")) != "BOSS_BIOME":
		return row
	var difficulty: Object = Capture.invoke(Capture._run_state(), "get_difficulty")
	var scripts: Variant = Capture.read_prop(difficulty, "difficulty_scripts")
	if not scripts is Array:
		return []
	for script: Script in scripts:
		if script == null or script.resource_path != EXTRA:
			continue
		# PreMinionSpawn replaces the fourth slot on every turn. Only the
		# first three jobs are persistent; don't append the current extra twice.
		var node: int = Capture.read_prop_or(params, "graph_node_index", -1)
		if node < 0 or jobs.size() != 4:
			return []
		row[0] = 3
		row[1] = node + 1
		row[5] = 0
		break
	return row
