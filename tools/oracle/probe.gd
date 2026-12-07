extends Node

var context: EngineContext
var inventory: PlayerInventory
var actors: Array[Unit] = []
var starts: Array[Vector2i] = []
var rng := RNG.new()
var waves := false
var legend_replay := false
var legend_scroll_replay := false
var legend_scroll_fixture := false
var damage_scroll_fixture := false
var channel_scroll_fixture := 0
var tempo_scroll_fixture := 0
var board_scroll_fixture := ""
var settlement_only := false
var passive_name := ""
var legend_upgrade := ""
var linked_upgrade := false
var full_campaign := false
var campaign_bench := false
var campaign_steps := 0
var campaign_digest := 0
var campaign_combat_usec := 0
var campaign_camps: Array[String] = []
var legend_earthshaker := false
var legend_open_gate := false
var free_summon_fixture := false
var signature_summon_fixture := false
var contextual_summon_fixture := ""
var inventory_summon_fixture := ""
var detail_fixture := false
var legend_warcry := false
var legend_inquisition := false
var captain_fixture := ""
var campaign_map: GameScenario
var campaign_run: PlayerRunState
var campaign_jobs: Array[String] = []
var campaign_leader := -1
var campaign_adapt := false
var campaign_stop_on_end := false
var campaign_smart_policy := false
var campaign_battle_start := false
var forced_upgrade_index := 0
var growth_fixture := false

func _ready() -> void:
	_run.call_deferred()

func _run() -> void:
	var args := OS.get_cmdline_user_args()
	var mode: String = args[0] if not args.is_empty() else "export"
	if mode == "legend-captain-fixture":
		captain_fixture = args[1]
		assert(captain_fixture in ["bombard", "hunter", "butcher", "bastion", "oracle", "architect", "architect_epiphany", "bastion_siphon", "tyrant", "druid", "sorcerer", "sorcerer_final"])
		legend_scroll_replay = true
		var scripts: Array[String] = []
		if args.size() > 3:
			scripts.append(args[3])
		await _legend_training([int(args[2])], false, false, false, Vector2i.ZERO, scripts, true)
		get_tree().quit()
		return
	if mode == "legend-inquisition-fixture":
		legend_inquisition = true
		var scripts: Array[String] = []
		if args.size() > 2:
			scripts.append(args[2])
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, scripts, false)
		get_tree().quit()
		return
	if mode == "legend-inventory-summon-fixture":
		contextual_summon_fixture = args[1]
		inventory_summon_fixture = args[3] if args.size() > 3 else "default"
		await _legend_training([42], false, false, false, Vector2i.ZERO, [args[2]], false)
		get_tree().quit()
		return
	if mode == "legend-summon-detail-fixture":
		contextual_summon_fixture = args[1]
		inventory_summon_fixture = args[3] if args.size() > 3 else "default"
		detail_fixture = true
		await _legend_training([42], false, false, false, Vector2i.ZERO, [args[2]], false)
		get_tree().quit()
		return
	if mode in ["legend-contextual-summon-fixture", "legend-contextual-summon-detail-fixture"]:
		contextual_summon_fixture = args[1]
		detail_fixture = mode == "legend-contextual-summon-detail-fixture"
		await _legend_training([42], false, false, false, Vector2i.ZERO, [args[2]], false)
		get_tree().quit()
		return
	if mode in ["legend-free-summon-fixture", "legend-signature-summon-fixture"]:
		free_summon_fixture = mode == "legend-free-summon-fixture"
		signature_summon_fixture = mode == "legend-signature-summon-fixture"
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, [args[2]], false)
		get_tree().quit()
		return
	if mode == "legend-board-scroll-detail-fixture":
		board_scroll_fixture = args[1]
		legend_scroll_replay = true
		legend_scroll_fixture = true
		detail_fixture = true
		await _legend_training([42], false, false, false, Vector2i.ZERO, [args[2]], true)
		get_tree().quit()
		return
	if mode == "legend-board-scroll-fixture":
		board_scroll_fixture = args[1]
		assert(board_scroll_fixture in ["parity", "field", "raze", "mending", "frost", "target", "shock", "soul", "bombs", "finishers", "drain", "mirror", "draw", "cast_chain", "draw_chain", "bomb_sweep", "challenge2"])
		legend_scroll_replay = true
		legend_scroll_fixture = true
		await _legend_training([42], false, false, false, Vector2i.ZERO, [args[2]], true)
		get_tree().quit()
		return
	if mode in ["legend-scroll-replay", "legend-scroll-fixture", "legend-damage-scroll-fixture", "legend-channel-scroll-fixture", "legend-upgraded-scroll-fixture", "legend-tempo-scroll-fixture", "legend-whip-scroll-fixture", "legend-recovery-scroll-fixture", "legend-upgraded-target-scroll-fixture", "legend-execution-scroll-fixture", "legend-aggregate-scroll-fixture", "legend-detonate-scroll-fixture", "legend-xp-scroll-fixture"]:
		var scripts: Array[String] = []
		for script in args.slice(2):
			scripts.append(script)
		legend_scroll_replay = true
		legend_scroll_fixture = mode != "legend-scroll-replay"
		damage_scroll_fixture = mode == "legend-damage-scroll-fixture"
		if mode == "legend-channel-scroll-fixture":
			channel_scroll_fixture = 1
		elif mode == "legend-upgraded-scroll-fixture":
			channel_scroll_fixture = 2
		elif mode == "legend-tempo-scroll-fixture":
			tempo_scroll_fixture = 1
		elif mode == "legend-whip-scroll-fixture":
			tempo_scroll_fixture = 2
		elif mode == "legend-recovery-scroll-fixture":
			tempo_scroll_fixture = 3
		elif mode == "legend-upgraded-target-scroll-fixture":
			tempo_scroll_fixture = 4
		elif mode == "legend-execution-scroll-fixture":
			tempo_scroll_fixture = 5
		elif mode == "legend-aggregate-scroll-fixture":
			tempo_scroll_fixture = 6
		elif mode == "legend-detonate-scroll-fixture":
			tempo_scroll_fixture = 7
		elif mode == "legend-xp-scroll-fixture":
			tempo_scroll_fixture = 8
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, scripts, true)
		get_tree().quit()
		return
	if mode in ["legend-earthshaker-fixture", "legend-warcry-fixture", "legend-open-gate-fixture"]:
		assert(args.size() >= 2 and args.size() <= 3)
		legend_open_gate = mode == "legend-open-gate-fixture"
		legend_earthshaker = not legend_open_gate
		legend_warcry = mode == "legend-warcry-fixture"
		var scripts: Array[String] = []
		if args.size() > 2:
			scripts.append(args[2])
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, scripts, false, false, false, legend_open_gate)
		get_tree().quit()
		return
	if mode in ["legend-full-scripted", "legend-full-bench"]:
		assert(args.size() >= 3 and args.size() <= 14)
		full_campaign = true
		campaign_bench = mode == "legend-full-bench"
		assert(not campaign_bench or args.size() == 14)
		legend_scroll_replay = true
		var scripts: Array[String] = []
		for script in args.slice(2):
			var pair := script.split(":")
			assert(pair.size() == 2 and not pair[0].is_empty())
			scripts.append(pair[0])
			campaign_camps.append(pair[1])
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, scripts, true, false, false, true)
		get_tree().quit()
		return
	if mode == "legend-roster-campaign":
		# legend-roster-campaign <seed> <job0> <job1> <job2> <leader> [action:camp ...]
		# With no scripted battles the whole run is played with the greedy adaptive
		# policy (action -1) and the default camp flow, stopping on defeat or when
		# the campaign ends.
		assert(args.size() >= 6)
		full_campaign = true
		legend_scroll_replay = true
		campaign_adapt = true
		campaign_battle_start = true
		campaign_jobs = [args[2], args[3], args[4]]
		campaign_leader = int(args[5])
		var scripts: Array[String] = []
		for value in args.slice(6):
			var pair := value.split(":")
			assert(pair.size() == 2 and not pair[0].is_empty())
			scripts.append(pair[0])
			campaign_camps.append(pair[1])
		if scripts.is_empty():
			var greedy: Array[String] = []
			for step in 96:
				greedy.append("-1")
			var greedy_script := ",".join(greedy)
			for battle in 16:
				scripts.append(greedy_script)
				campaign_camps.append("94")
			campaign_stop_on_end = true
			campaign_smart_policy = true
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, scripts, true, false, false, false)
		get_tree().quit()
		return
	if mode == "legend-linked-roster":
		assert(args.size() == 9)
		linked_upgrade = true
		legend_scroll_replay = true
		campaign_adapt = true
		campaign_jobs = [args[2], args[3], args[4]]
		campaign_leader = int(args[5])
		forced_upgrade_index = int(args[6])
		growth_fixture = true
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, [args[7], args[8]], true, false, false, true)
		get_tree().quit()
		return
	if mode == "legend-linked-roster-detail":
		assert(args.size() == 9)
		linked_upgrade = true
		legend_scroll_replay = true
		campaign_adapt = true
		detail_fixture = true
		campaign_jobs = [args[2], args[3], args[4]]
		campaign_leader = int(args[5])
		forced_upgrade_index = int(args[6])
		growth_fixture = true
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, [args[7], args[8]], true, false, false, true)
		get_tree().quit()
		return
	if mode == "legend-linked-upgrade":
		assert(args.size() == 4)
		linked_upgrade = true
		legend_scroll_replay = true
		var battle_scripts: Array[String] = [args[2], args[3]]
		await _legend_training([int(args[1])], false, false, false, Vector2i.ZERO, battle_scripts, true, false, false, true)
		get_tree().quit()
		return
	if mode == "legend-upgrade-fixture":
		assert(args.size() >= 3)
		legend_upgrade = args[1]
		assert(legend_upgrade in ["pathos", "last_rites", "axe_boomerang"])
		var seeds: Array[int] = []
		for argument in args.slice(2):
			seeds.append(int(argument))
		await _legend_training(seeds)
		get_tree().quit()
		return
	if mode == "legend-shibboleth-replay":
		var passive_seeds: Array[int] = []
		for argument in args.slice(1):
			passive_seeds.append(int(argument))
		await _legend_training(passive_seeds, false, false, false, Vector2i.ZERO, [], false, false, false, true)
		get_tree().quit()
		return
	if mode == "legend-roster-replay":
		var roster_seeds: Array[int] = []
		for argument in args.slice(1):
			roster_seeds.append(int(argument))
		await _legend_training(roster_seeds, false, false, false, Vector2i.ZERO, [], false, true)
		get_tree().quit()
		return
	if mode == "legend-camp-catalog" or mode == "legend-camp-replay":
		_legend_camp_probe(mode, args)
		get_tree().quit()
		return
	if mode == "legend-upgrade-catalog-dump":
		_legend_upgrade_catalog_dump(args)
		get_tree().quit()
		return
	if mode == "legend-upgrade-scenario":
		assert(args.size() >= 2)
		await _legend_upgrade_scenario(args[1])
		get_tree().quit()
		return
	if mode == "legend-upgrade-camp-offers":
		_legend_upgrade_camp_offers(args)
		get_tree().quit()
		return
	if mode == "squire-maps":
		_squire_maps()
		get_tree().quit()
		return
	if mode == "squire-route":
		_squire_route()
		get_tree().quit()
		return
	if mode in ["legend-training", "legend-maps"]:
		await _legend_training([], mode == "legend-maps")
		get_tree().quit()
		return
	if mode in ["legend-campaign", "legend-campaign-maps"]:
		await _legend_training([], false, mode == "legend-campaign", mode == "legend-campaign-maps")
		get_tree().quit()
		return
	if mode in ["legend-scripted", "legend-linked", "legend-linked-camp"]:
		assert(args.size() >= 5)
		var action_scripts: Array[String] = []
		for script in args.slice(4):
			action_scripts.append(script)
		await _legend_training([int(args[3])], false, false, false, Vector2i(int(args[1]), int(args[2])), action_scripts, mode != "legend-scripted", false, mode == "legend-linked-camp")
		get_tree().quit()
		return
	if mode == "legend-encounter-replay":
		assert(args.size() >= 4)
		var replay_seeds: Array[int] = []
		for value in args.slice(3):
			replay_seeds.append(int(value))
		await _legend_training(replay_seeds, false, false, false, Vector2i(int(args[1]), int(args[2])))
		get_tree().quit()
		return
	if mode == "legend-replay":
		var replay_seeds: Array[int] = []
		for value in args.slice(1):
			replay_seeds.append(int(value))
		await _legend_training(replay_seeds if not replay_seeds.is_empty() else [45])
		get_tree().quit()
		return
	rng.battle.seed = 42
	context = EngineContext.build_for_simulation(self, rng, null)
	var map := load("res://content/biomes/ruins/map/ruins_map.tscn").instantiate() as Map
	add_child(map)
	var base := MapController.new(map, context.units)
	var scenarios := load("res://content/scenarios/scenario_set.tres") as ScenarioSet
	var scenario: GameScenario
	if mode in ["map-replay", "map-bench"]:
		scenario = scenarios.get_scenarios_for_progress(0)[int(args[3])]
		campaign_map = scenario
		campaign_run = _squire_run(load("res://content/biomes/ruins/ruins_biome.tres") as GameBiome)
	else:
		for candidate in scenarios.list:
			if candidate.id == "SCENARIO_SIMPLE_ARENA":
				scenario = candidate
				break
	assert(scenario != null)
	base.initialize_map(scenario.map)
	context.map_controller.copy(base)
	waves = mode in ["fire-replay", "fire-xp", "fire-bench", "fire-passive-replay", "map-replay", "map-bench"]
	settlement_only = mode in ["xp", "fire-xp"]
	if mode in ["passive-replay", "fire-passive-replay"]:
		passive_name = args[3]
		assert(passive_name in ["pathos", "last_rites", "axe_boomerang"])
	if mode in ["upgrade-export", "upgrade-replay"]:
		_upgrade_probe(mode, args)
		get_tree().quit()
		return
	if waves:
		if campaign_run != null:
			for i in campaign_run.get_minion_spawn_count_for_battle():
				context.battle.parameters.minion_jobs.append(campaign_run.current_graph.biome.minion_job)
		else:
			context.battle.parameters.minion_jobs.append(load("res://content/biomes/ruins/fire_minion/fire_minion_job.tres") as GameEnemyJob)
	var result: Dictionary = {"scenario": scenario.id, "tiles": [], "units": []}
	var ctl := context.map_controller
	var tiles: Array = ctl.get_all_tiles()
	if mode == "export":
		result.tiles = _export_tiles()
	inventory = PlayerInventory.new()
	for job_name: String in ["templar", "acolyte", "gladiator"]:
		var job := load("res://content/champions/%s/%s_job.tres" % [job_name, job_name]) as GameChampionJob
		var loc := scenario.map.get_role_starting_coordinates(job.role)
		var member := PlayerTeamMember.create_from_job(job)
		inventory.team_members.append(member)
		var passive_owner := "gladiator" if passive_name == "axe_boomerang" else "acolyte"
		if job_name == passive_owner and not passive_name.is_empty():
			var passive := load("res://content/champions/%s/upgrades/%s/%s.tres" % [job_name, passive_name, passive_name]) as GameChampionPassive
			inventory.add_upgrade(passive, job)
		var unit := context.factory.create_champion(member, loc, inventory)
		actors.append(unit)
		starts.append(loc)
		result.units.append([job.id, _coord(loc), unit.current_health, unit.move_range_clamped])
	var goblin := campaign_run.get_astral_spawn_jobs(0, 0)[0] if campaign_run != null else load("res://content/enemies/goblin/goblin_job.tres") as GameEnemyJob
	var entry := scenario.map.get_enemy_spawn_coordinates(0)[0]
	var enemy := context.factory.create_enemy(goblin, entry)
	actors.append(enemy)
	starts.append(entry)
	result.units.append([goblin.id, _coord(entry), enemy.current_health, enemy.move_range_clamped])
	if mode == "export":
		var rng_samples: Array[int] = []
		for i in 12:
			rng_samples.append(rng.battle.randi())
		result.rng_samples = rng_samples
		print("ASTRALS ", JSON.stringify(result))
	elif mode in ["replay", "bench", "passive-replay"] or waves or settlement_only:
		var episodes := int(args[1]) if args.size() > 1 else 1
		var seed := int(args[2]) if args.size() > 2 else 42
		if mode.ends_with("bench"):
			await _rollouts(1, seed, false)
		await _rollouts(episodes, seed, not mode.ends_with("bench"))
	else:
		get_tree().quit(2)
		return
	get_tree().quit()

func _export_tiles() -> Array:
	var ctl := context.map_controller
	var tiles: Array = ctl.get_all_tiles()
	var result: Array = []
	for tile: MapTile in tiles:
		var neighbors: Array = []
		for coords in ctl.get_coords_within_distance(tile.coordinates, 1):
			neighbors.append(_coord(coords))
		var rays: Array = []
		for dir in Game.directions:
			rays.append(ctl.get_tiles_in_line_at_direction(tile, dir).slice(1).map(func(t): return _coord(t.coordinates)))
		var distances: Array = []
		var paths: Array = []
		for other: MapTile in tiles:
			distances.append(ctl.distance_between_tiles(tile, other))
			paths.append(context.pathing._astar_path(tile.coordinates, other.coordinates, 0, true).map(func(t): return tiles.find(t)))
		result.append({"pos": _coord(tile.coordinates), "blocked": tile.move_condition == MapTile.MoveCondition.BLOCKED, "neighbors": neighbors, "rays": rays, "distance": distances, "paths": paths})
	return result

func _squire_run(biome: GameBiome) -> PlayerRunState:
	var run := PlayerRunState.new()
	run.difficulty_index = 1
	run.rng = rng
	var graph := PlayerGraph.new()
	graph.biome = biome
	run.graphs.append(graph)
	run.common_enemy_pool.assign(run.get_difficulty().common_enemy_jobs)
	return run

func _squire_route() -> void:
	# Fixed non-tutorial unlock input, in the shipped world's biome order.
	var biomes: Array[GameBiome] = []
	for biome: GameBiome in GameData.WORLD.biomes:
		if biome.id in ["MOUNTAIN_BIOME", "RUINS_BIOME", "HARBOR_BIOME"]:
			biomes.append(biome)
	assert(biomes.size() == 3)
	for seed in range(42, 106):
		var run := _squire_run(biomes[0])
		rng.global_seed = seed
		rng.world.seed = seed
		run.set_up_graphs_for_difficulty(biomes, [])
		var first := run.graphs[0]
		var maps := first.nodes.map(func(node: PlayerGraphNode) -> int: return node.scenario_index)
		print("ASTRALS ", JSON.stringify([seed, first.biome.id, maps]))

func _unlock_in_memory(content: GameGatedResource) -> void:
	if content == null or not content.is_real:
		return
	var key := content.unlock_override
	if key.is_empty() and content.unlock_achievement != null:
		key = content.unlock_achievement.id
	if not key.is_empty():
		Player.profile.past_achievements[key] = true
	assert(Player.has_unlocked(content))

func _legend_camp_probe(mode: String, args: PackedStringArray) -> void:
	assert(not SteamInit.is_steam_running and not SteamInit.is_steam_cloud_enabled)
	Player.profile = PlayerProfile.new()
	for item in GameData.get_all_unlockable_content():
		_unlock_in_memory(item)
	var jobs := GameData.get_all_champion_jobs().filter(func(job): return Player.has_unlocked(job))
	var spells := GameData.get_all_spells().filter(func(spell): return spell.is_real)
	var common := GameData.get_common_spells().filter(func(spell): return Player.has_unlocked(spell) and not spell.excluded_from_pool_by_default)
	var summons := GameData.get_all_summon_skills().filter(func(skill): return Player.has_unlocked(skill) and Player.has_unlocked(skill.summon) and skill.role_restriction != null)
	if mode == "legend-camp-catalog":
		var champions := []
		for job: GameChampionJob in jobs:
			var config: ChampionConfig = GameData.CONFIG.champion_to_config_map[job]
			champions.append({
				"id": job.id, "role": GameData.CHAMPION_ROLES.find(job.role),
				"health": job.base_max_health, "skill": job.skill_data.id,
				"starter": _camp_id(job.spell_pool[0] if not job.spell_pool.is_empty() else job.signature_spell),
				"pool": job.spell_pool.filter(func(spell): return Player.has_unlocked(spell) and not spell.excluded_from_pool_by_default).map(_camp_id),
				"empty_pool": job.spell_pool.is_empty(),
				"signature": _camp_id(job.signature_summon_skill),
				"leader": _camp_id(config.leader_upgrade),
				"upgrades": (config.solo_upgrades + config.pair_upgrades).filter(Player.has_unlocked).map(_camp_id),
			})
		var passives := {}
		for passive: GameChampionPassive in GameData.get_all_champion_passives():
			_camp_catalog_passive(passives, passive)
		for job: GameChampionJob in jobs:
			if job.signature_summon_skill != null and not summons.has(job.signature_summon_skill):
				summons.append(job.signature_summon_skill)
		print("ASTRALS ", JSON.stringify({
			"champions": champions,
			"spells": spells.map(func(spell): return {"id": spell.id, "power": spell.power_level, "once": spell.limited_to_once_per_run}),
			"common": common.map(func(spell): return [spell.id, spell.hidden_at_level]),
			"summons": summons.map(func(skill): return {"id": skill.id, "unit": skill.summon.id,
				"role": GameData.CHAMPION_ROLES.find(skill.role_restriction), "draftable": Player.has_unlocked(skill) and Player.has_unlocked(skill.summon) and skill.role_restriction != null}),
			"passives": passives,
		}))
		return
	var count := int(args[1]) if args.size() > 1 else 32
	var first := int(args[2]) if args.size() > 2 else 42
	var selector := GameState_SelectingTeamMembers.new()
	for n in count:
		var run := PlayerRunState.new()
		Player.run_state = run
		run.difficulty_index = 7
		run.inventory = PlayerInventory.new()
		run.rng = RNG.new()
		run.rng.reward.seed = first + n
		seed(first + n)
		Player.profile.metrics[GameData.METRIC_BIOME_WINS.id] = int(n % 8 != 0)
		var roster: Array[GameChampionJob] = []
		var roster_policy := n
		for role in GameData.CHAMPION_ROLES:
			var candidates := jobs.filter(func(job): return job.role == role)
			roster.append(candidates[roster_policy % candidates.size()])
			@warning_ignore("integer_division")
			roster_policy /= candidates.size()
		var leader := n % roster.size()
		selector._set_team_members(roster, leader)
		print("ASTRALS ", JSON.stringify(["start", first + n, roster.map(_camp_id), leader,
			Player.get_metric_value(GameData.METRIC_BIOME_WINS), _camp_state(run.inventory)]))
		for level in range(1, 8):
			for spell in common:
				if spell.hidden_at_level > 0 and level >= spell.hidden_at_level and not run.inventory.hidden_spells.has(spell):
					run.inventory.hidden_spells.append(spell)
			if level > 1 and (n + level) % 2 == 0:
				_camp_probe_upgrade(run, level, n)
			_camp_probe_scrolls(run, level, n)
			if level in [2, 4, 6]:
				_camp_probe_summons(run, summons, n + level)
			if level > 1 and (n + level) % 2 != 0:
				_camp_probe_upgrade(run, level, n)
	selector.free()
	Player.run_state = null

func _camp_id(item: GameDataResource) -> Variant:
	return item.id if item != null else null

func _camp_catalog_passive(catalog: Dictionary, passive: GameChampionPassive) -> void:
	if passive == null or catalog.has(passive.id):
		return
	catalog[passive.id] = {"min": passive.level_min, "max": passive.level_max,
		"pair": _camp_id(passive.pair_champion_job), "requires": passive.prerequisites.map(_camp_id),
		"remove": passive.spells_to_remove_from_pool.map(_camp_id), "add": passive.spells_to_add_to_pool.map(_camp_id),
		"grant": passive.grants_added_spell,
		"replace": _camp_id(passive.passive_to_replace), "replacement": _camp_id(passive.passive_replacement)}
	_camp_catalog_passive(catalog, passive.passive_replacement)

func _camp_state(party: PlayerInventory) -> Array:
	return [party.spells.map(func(spell): return _camp_id(spell.spell_data) if spell != null else null),
		party.equipped_upgrades.map(func(upgrade): return [upgrade.owner.id, upgrade.passive_data.id]),
		party.team_members.map(func(member): return member.equipped_summon_skills.map(_camp_id))]

func _camp_probe_scrolls(run: PlayerRunState, level: int, policy: int, action := -1) -> void:
	var levels := [[1], [1]] if level < 3 else ([[1, 1], [3]] if level < 5 else ([[3, 1], [5]] if level < 7 else [[3, 3], [5, 1]]))
	var offers := [[], []]
	var selected: Array[GameSpell] = []
	for side in 2:
		for power: int in levels[side]:
			var spell := Player.get_spell_at_level(power, selected)
			if spell != null:
				offers[side].append(spell)
				selected.append(spell.spell_data)
				run.inventory.rotate_out_spell(spell.spell_data)
	var side := (policy + level) % 3 - 1
	var removed := 0
	var dropped := 0
	if action >= 0:
		side = -1 if action == 113 else (action - 120) / 48
		if side >= 0:
			removed = ((action - 120) / 3) % 16
			dropped = (action - 120) % 3
	elif side >= 0:
		var empty := run.inventory.get_spell_empty_slot_indices().size()
		var excess: int = maxi(0, offers[side].size() - empty)
		if excess > 0 and offers[side].size() > 1 and (policy + level) % 2 == 0:
			dropped = 1
			excess -= 1
		for slot in range(run.inventory.spells.size() - 1, -1, -1):
			if excess > 0 and run.inventory.spells[slot] != null:
				run.inventory.spells[slot] = null
				removed |= 1 << slot
				excess -= 1
	if side >= 0:
		for slot in run.inventory.spells.size():
			if (removed & (1 << slot)) != 0:
				run.inventory.spells[slot] = null
		for i in offers[side].size():
			if (dropped & (1 << i)) == 0:
				run.inventory.add_spell(offers[side][i])
	if campaign_bench:
		return
	print("ASTRALS ", JSON.stringify(["scroll", level, offers.map(func(group): return group.map(func(spell): return spell.spell_data.id)), side, removed, dropped, _camp_state(run.inventory)]))

func _camp_probe_upgrade(run: PlayerRunState, level: int, policy: int, first_offer := false, choice_index := 0) -> void:
	var offers := Player.get_team_upgrades_at_level(level)
	for choice in offers:
		run.inventory.rotate_out_upgrade(choice)
	var sorted := offers.duplicate()
	sorted.sort_custom(func(a, b): return a.passive_data.id < b.passive_data.id)
	assert(not sorted.is_empty())
	var chosen: PlayerTeamMemberUpgrade = offers[choice_index] if first_offer else sorted[(policy + level) % sorted.size()]
	var data := chosen.passive_data
	run.inventory.add_upgrade(data, chosen.owner)
	if data.grants_added_spell and not data.spells_to_add_to_pool.is_empty() and run.inventory.has_empty_spell_slot():
		run.inventory.add_spell_from_data(data.spells_to_add_to_pool[0])
	if campaign_bench:
		return
	print("ASTRALS ", JSON.stringify(["upgrade", level, offers.map(func(choice): return [choice.owner.id, choice.passive_data.id]), chosen.passive_data.id, _camp_state(run.inventory)]))

# The victory screen nests this draft in its animation handler. Drive the same
# selection rules without the UI. Champion, pool and RNG objects are original.
func _camp_probe_summons(run: PlayerRunState, skills: Array, policy: int) -> void:
	var party := run.inventory
	var counts := party.team_members.map(func(member): return member.equipped_summon_skills.size())
	var owners: Array[int] = []
	var seen: Array[GameSummon] = []
	for i in party.team_members.size():
		if counts[i] == counts.min():
			owners.append(i)
		for skill in party.team_members[i].equipped_summon_skills:
			if not seen.has(skill.summon):
				seen.append(skill.summon)
	var index: int = party.leader_index if owners.size() == party.team_members.size() else run.rng.pick_random(owners, run.rng.reward)
	var member := party.team_members[index]
	var available := skills.filter(func(skill): return skill.role_restriction == member.job.role)
	var unused := available.filter(func(skill): return not seen.has(skill.summon))
	var distinct: Array[GameSummon] = []
	for skill in unused:
		if not distinct.has(skill.summon):
			distinct.append(skill.summon)
	if distinct.size() >= party.team_members.size():
		available = unused
	var offers: Array[GameSkill] = []
	for i in party.team_members.size():
		var picked: GameSkill = run.rng.pick_random(available, run.rng.reward)
		offers.append(picked)
		var remaining := available.filter(func(skill): return skill.summon != picked.summon)
		if remaining.is_empty():
			available.erase(picked)
		else:
			available = remaining
	var choice := policy % offers.size()
	member.equipped_summon_skills.append(offers[choice])
	if campaign_bench:
		return
	print("ASTRALS ", JSON.stringify(["summon", index, offers.map(_camp_id), choice, _camp_state(party)]))

func _legend_training(replay_seeds: Array[int] = [], export_maps := false, campaign := false, campaign_maps := false, replay_at := Vector2i.ZERO, action_scripts: Array[String] = [], linked := false, custom_roster := false, linked_camp := false, shibboleth := false) -> void:
	var replay := not replay_seeds.is_empty()
	# Only the isolated oracle gets a synthetic profile; do not persist it.
	assert(not SteamInit.is_steam_running and not SteamInit.is_steam_cloud_enabled)
	Player.profile = PlayerProfile.new()
	for content in GameData.get_all_unlockable_content():
		_unlock_in_memory(content)
	for job in GameData.get_all_enemy_jobs():
		_unlock_in_memory(job)
	var biomes: Array[GameBiome] = []
	for biome: GameBiome in GameData.WORLD.biomes:
		_unlock_in_memory(biome)
		if Player.has_unlocked(biome):
			biomes.append(biome)
	assert(biomes.size() == 6)

	var run := PlayerRunState.new()
	run.difficulty_index = 7
	var difficulty := run.get_difficulty()
	assert(difficulty.id == "DIFFICULTY_7" and Player.has_unlocked(difficulty))
	var boss_indices: Array[int] = []
	for i in difficulty.boss_encounters.size():
		if difficulty.boss_encounters[i].spawn_structures.all(func(spawn: SpawnStructure) -> bool: return Player.has_unlocked(spawn.forced_job)):
			boss_indices.append(i)
	assert(boss_indices.size() == 3)

	var common_jobs: Array[GameEnemyJob] = []
	var registered_jobs := GameData.get_common_enemy_jobs()
	for candidate in difficulty.common_enemy_jobs:
		for job in registered_jobs:
			if job.id == candidate.id:
				if Player.has_unlocked(job):
					common_jobs.append(job)
				break
	assert(common_jobs.size() == 8)
	var scenarios := GameData.WORLD.scenario_set
	if campaign_maps:
		for progress in range(4):
			var map_biomes: Array[GameBiome] = biomes.duplicate()
			if progress == 3:
				map_biomes.assign([GameData.WORLD.boss_biome])
			for biome in map_biomes:
				for scenario in scenarios.get_scenarios_for_progress(progress):
					context = _legend_first_battle(run, biome, scenario, progress)
					var starts := context.units.get_champions().map(func(unit: Unit) -> Array[int]: return _coord(unit.coordinates))
					print("ASTRALS_CAMPAIGN_MAP ", JSON.stringify([biome.id, scenarios.list.find(scenario), starts, _legend_spawn_candidates(context, scenario), _export_tiles()]))
					context._parent.free()
		return
	# Spawn candidates are captured separately from the per-seed expected states.
	if not replay and not campaign:
		for biome in biomes:
			for scenario in scenarios.get_scenarios_for_progress(0):
				var probe := _legend_first_battle(run, biome, scenario)
				if export_maps:
					context = probe
					print("ASTRALS_MAP ", JSON.stringify([biome.id, scenarios.list.find(scenario), _export_tiles()]))
					probe._parent.queue_free()
					continue
				print("ASTRALS_SPAWNS ", JSON.stringify([biome.id, scenarios.list.find(scenario), _legend_spawn_candidates(probe, scenario)]))
				probe._parent.queue_free()
		if export_maps:
			return
		var scenario_pools: Array = []
		for i in range(4):
			scenario_pools.append(scenarios.get_scenarios_for_progress(i).map(func(scenario: GameScenario) -> int: return scenarios.list.find(scenario)))
		print("ASTRALS_POOLS ", JSON.stringify(scenario_pools))
	var campaign_start := Time.get_ticks_usec()
	for seed in (replay_seeds if replay else range(42, 106)):
		rng.global_seed = seed
		rng.world.seed = seed
		rng.battle.seed = seed
		rng.reward.seed = seed
		var initial_rng := rng.create_copy()
		run.rng = rng
		run.set_up_graphs_for_difficulty(biomes, boss_indices.duplicate())
		run.rng.copy_from(initial_rng)
		run.common_enemy_pool.clear()
		run.add_singles_to_common_enemy_pool_for_difficulty(common_jobs, initial_rng.create_copy())
		run.add_globals_to_common_enemy_pool_for_difficulty(common_jobs, initial_rng.create_copy())
		run.common_enemy_pool.assign(run.common_enemy_pool.filter(func(job: GameEnemyJob) -> bool: return job != null))
		var regions: Array = []
		for graph in run.graphs:
			regions.append([graph.biome.id, graph.nodes.map(func(node: PlayerGraphNode) -> int: return node.scenario_index)])
		var pool := run.common_enemy_pool.map(func(job: GameEnemyJob) -> String: return job.id)
		var first_jobs := run.get_astral_spawn_jobs(0, 0).map(func(job: GameEnemyJob) -> String: return job.id)
		if not campaign_bench:
			print("ASTRALS ", JSON.stringify([seed, regions, run.boss_encounter_index_pool, pool, first_jobs]))
		if campaign:
			_legend_campaign_starts(run, seed, scenarios)
			continue
		run.graph_index = replay_at.x
		for region in range(replay_at.x + 1):
			var completed := run.graphs[region].nodes.size() if region < replay_at.x else replay_at.y
			for index in range(completed):
				run.graphs[region].nodes[index].is_completed = true
		var selected_jobs: Array[GameChampionJob] = []
		if legend_scroll_replay:
			var roster := ["templar" if linked_upgrade or full_campaign else "bastion", "acolyte", "gladiator"]
			var leader := 1 if linked_upgrade or full_campaign else 2
			if not campaign_jobs.is_empty():
				roster.assign(campaign_jobs)
				leader = campaign_leader
			if not captain_fixture.is_empty():
				if captain_fixture in ["bombard", "bastion", "bastion_siphon", "tyrant"]:
					leader = 0
				elif captain_fixture in ["oracle", "druid", "sorcerer", "sorcerer_final"]:
					leader = 1
				else:
					leader = 2
				roster[leader] = captain_fixture.get_slice("_", 0)
				if captain_fixture == "tyrant":
					roster[2] = "architect"
				elif captain_fixture in ["sorcerer", "sorcerer_final"]:
					roster[2] = "butcher"
			for job_name: String in roster:
				selected_jobs.append(load("res://content/champions/%s/%s_job.tres" % [job_name, job_name]) as GameChampionJob)
			Player.run_state = run
			run.inventory = PlayerInventory.new()
			Player.profile.metrics[GameData.METRIC_BIOME_WINS.id] = 1
			var selector := GameState_SelectingTeamMembers.new()
			selector._set_team_members(selected_jobs, leader)
			selector.free()
			if captain_fixture == "bastion_siphon":
				run.inventory.team_members[0].equipped_summon_skills.append(load("res://content/summons/greed/siphon/siphon.tres") as GameSkill)
			if legend_scroll_fixture:
				var fixture_paths := ["bastion/spells/guard/guard_2", "bastion/spells/heroize/heroize",
					"templar/spells/lunge/lunge", "gladiator/spells/rush/rush"]
				if damage_scroll_fixture:
					fixture_paths = ["acolyte/spells/penance/penance", "oracle/spells/chill/chill",
						"tyrant/spells/repulse/repulse", "sorcerer/spells/lightning_bolt/lightning_bolt"]
				if channel_scroll_fixture != 0:
					fixture_paths = ["templar/spells/intimidate/intimidate%s" % ("_2" if channel_scroll_fixture == 2 else ""),
						"acolyte/spells/evoke/evoke%s" % ("_2" if channel_scroll_fixture == 2 else ""),
						"templar/spells/enflame/enflame", "gladiator/spells/earthquake/earthquake"]
				if tempo_scroll_fixture == 1:
					fixture_paths = ["gladiator/spells/applause/applause", "gladiator/spells/whirlwind/whirlwind",
						"gladiator/spells/fissure/fissure", "bastion/spells/inspire/inspire"]
				elif tempo_scroll_fixture == 2:
					fixture_paths = ["acolyte/spells/psychic_whip/psychic_whip", "acolyte/spells/penance/penance",
						"gladiator/spells/rush/rush"]
				elif tempo_scroll_fixture == 3:
					fixture_paths = ["druid/spells/regenerate/regenerate", "druid/spells/regenerate/regenerate_2",
						"oracle/spells/foresight/foresight", "oracle/spells/crystallize/crystallize"]
				elif tempo_scroll_fixture == 4:
					fixture_paths = ["tyrant/spells/repulse/repulse_2", "sorcerer/spells/lightning_bolt/lightning_bolt_2",
						"tyrant/spells/repulse/repulse", "sorcerer/spells/lightning_bolt/lightning_bolt"]
				elif tempo_scroll_fixture == 5:
					fixture_paths = ["butcher/spells/consume/consume", "butcher/spells/consume/consume_2",
						"druid/spells/purify/purify", "hunter/spells/aim/aim"]
				elif tempo_scroll_fixture == 6:
					fixture_paths = ["architect/spells/aggregate/aggregate", "architect/spells/aggregate/aggregate_2",
						"bastion/spells/guard/guard", "gladiator/spells/rush/rush"]
				elif tempo_scroll_fixture == 7:
					fixture_paths = ["bombard/spells/detonate/detonate", "bombard/spells/detonate/detonate_2",
						"bombard/spells/detonate/detonate", "bombard/spells/detonate/detonate_2"]
				elif tempo_scroll_fixture == 8:
					fixture_paths = ["bastion/spells/calm/calm", "oracle/spells/count_fates/count_fates",
						"bastion/spells/guard/guard", "bastion/spells/calm/calm"]
				match board_scroll_fixture:
					"parity":
						fixture_paths = ["architect/spells/cube/cube", "architect/spells/cube/cube_2",
							"architect/spells/square/square", "architect/spells/square/square_2"]
					"field":
						fixture_paths = ["hunter/spells/sneak/sneak", "hunter/spells/shelter/shelter",
							"tyrant/spells/miasma/miasma", "oracle/spells/white_wind/white_wind"]
					"raze":
						fixture_paths = ["tyrant/spells/raze/raze", "butcher/spells/shadow_wave/shadow_wave"]
					"mending":
						fixture_paths = ["architect/spells/second_draft/second_draft", "architect/spells/final_draft/final_draft",
							"butcher/spells/insanity/insanity", "bastion/spells/aegis/aegis"]
					"frost":
						fixture_paths = ["oracle/spells/freeze/freeze", "tyrant/spells/distortion/distortion",
							"hunter/spells/trap/trap", "druid/spells/panacea/panacea"]
					"target":
						fixture_paths = ["hunter/spells/deadeye/deadeye", "sorcerer/spells/incinerate/incinerate",
							"sorcerer/spells/chaos_bolt/chaos_bolt", "sorcerer/spells/double_shock/double_shock"]
					"shock":
						fixture_paths = ["sorcerer/spells/lightning_blast/lightning_blast",
							"sorcerer/spells/lightning_blast/lightning_blast_2"]
					"soul":
						fixture_paths = ["acolyte/spells/reckoning/reckoning", "/spells/common/sacrifice/sacrifice_1",
							"bombard/spells/smokescreen/smokescreen", "sorcerer/spells/barrage/barrage"]
					"bombs":
						fixture_paths = ["bombard/spells/salvo/salvo", "bombard/spells/eruption/eruption",
							"gladiator/spells/earth_spike/earth_spike", "druid/spells/proliferate/proliferate"]
					"finishers":
						fixture_paths = ["butcher/spells/terrify/terrify", "bombard/spells/demolish/demolish",
							"templar/spells/inferno/inferno", "templar/spells/smite/smite"]
					"drain":
						fixture_paths = ["acolyte/spells/communion/communion", "druid/spells/equinox/equinox",
							"tyrant/spells/call_to_arms/call_to_arms", "butcher/spells/soul_cleave/soul_cleave"]
					"mirror":
						fixture_paths = ["oracle/spells/reflection/reflection", "templar/spells/inner_fire/inner_fire",
							"hunter/spells/hunt/hunt", "hunter/spells/hunt/hunt"]
					"draw":
						fixture_paths = ["architect/spells/eureka/eureka", "bastion/spells/guard/guard"]
					"draw_chain":
						fixture_paths = ["architect/spells/eureka/eureka", "bastion/spells/guard/guard", "gladiator/spells/rush/rush"]
					"cast_chain":
						fixture_paths = ["templar/spells/inner_fire/inner_fire", "templar/spells/inner_fire/inner_fire",
							"hunter/spells/hunt/hunt", "hunter/spells/hunt/hunt"]
					"bomb_sweep":
						fixture_paths = ["bombard/spells/eruption/eruption", "oracle/spells/freeze/freeze",
							"tyrant/spells/distortion/distortion"]
					"challenge2":
						fixture_paths = ["/spells/common/challenge/challenge_2", "tyrant/spells/miasma/miasma"]
				if tempo_scroll_fixture != 0 or not board_scroll_fixture.is_empty():
					for member in run.inventory.team_members:
						member.equipped_summon_skills.clear()
					if tempo_scroll_fixture == 2:
						run.inventory.team_members[2].equipped_summon_skills.append(load("res://content/summons/wrath/sacred_flame/sacred_flame.tres") as GameSkill)
					if board_scroll_fixture == "mirror":
						run.inventory.team_members[0].equipped_summon_skills.append(load("res://content/summons/grace/glide/glide.tres") as GameSkill)
				for slot in fixture_paths.size():
					var source: String = fixture_paths[slot]
					var path := "res://content%s.tres" % source if source.begins_with("/") else "res://content/champions/%s.tres" % source
					var spell := load(path) as GameSpell
					run.inventory.spells[slot] = PlayerSpell.create_from_data(spell)
		if custom_roster:
			var roster_policy: int = replay_seeds.find(seed)
			for role in GameData.CHAMPION_ROLES:
				var candidates := GameData.get_all_champion_jobs().filter(func(job): return Player.has_unlocked(job) and job.role == role)
				selected_jobs.append(candidates[roster_policy % candidates.size()])
				@warning_ignore("integer_division")
				roster_policy /= candidates.size()
			print("ASTRALS_ROSTER ", JSON.stringify([seed, selected_jobs.map(_camp_id)]))
		if linked_camp:
			# Keep the combat probe on its verified basic-skill ruleset while
			# driving the original persistent inventory with the live run RNG.
			Player.run_state = run
			run.inventory = PlayerInventory.new()
			Player.profile.metrics[GameData.METRIC_BIOME_WINS.id] = 1
			for job_name: String in ["templar", "acolyte", "gladiator"]:
				selected_jobs.append(load("res://content/champions/%s/%s_job.tres" % [job_name, job_name]) as GameChampionJob)
			var selector := GameState_SelectingTeamMembers.new()
			selector._set_team_members(selected_jobs, 2)
			selector.free()
			print("ASTRALS_PARTY ", JSON.stringify(_camp_state(run.inventory)))
		for i in maxi(1, action_scripts.size()):
			if campaign_stop_on_end and run.graph_index >= run.graphs.size():
				break
			var graph := run.current_graph
			var node := graph.get_current_node()
			assert(node != null)
			var scenario := scenarios.list[node.scenario_index]
			if full_campaign and not campaign_bench:
				print("ASTRALS_ENCOUNTER ", JSON.stringify([run.graph_index, graph.get_completed_count(), node.scenario_index, _camp_state(run.inventory)]))
			var persistent_inventory := run.inventory if legend_scroll_replay else null
			var probe := _legend_first_battle(run, graph.biome, scenario, run.graph_index, selected_jobs, shibboleth, persistent_inventory)
			if legend_scroll_replay:
				for player_spell in run.inventory.spells:
					if player_spell != null:
						probe.factory.create_spell_instance(player_spell)
			probe.battle.graph = graph
			var enemies: Array = []
			for spawn in run.get_spawn_events(probe.map_controller, scenario, run.get_astral_spawn_jobs()):
				var enemy := probe.factory.create_enemy(spawn.enemy_job, spawn.spawn_tile.coordinates)
				enemies.append([enemy.job.id, _coord(enemy.coordinates), enemy.current_health])
			if not campaign_bench:
				print("ASTRALS_START ", JSON.stringify([seed, enemies]))
			if replay:
				var actions := action_scripts[i].split(",", false) if not action_scripts.is_empty() else PackedStringArray()
				await _legend_replay(run, probe, seed, actions, i == 0, shibboleth, campaign_adapt)
			if linked and probe.battle.is_victory():
				run.unclaimed_battle_result = probe.battle.result.create_copy()
				run.claim_battle_result()
				node.is_completed = true
				if growth_fixture:
					print("ASTRALS_PROGRESS ", JSON.stringify([run.exp_total, run.level_index + 1]))
				if linked_camp:
					var level := run.level_index + 1
					assert(run.graph_index == 0 and graph.get_completed_count() == 1 and level == 1)
					_camp_probe_scrolls(run, level, 0)
				if full_campaign:
					if not campaign_bench:
						print("ASTRALS_PROGRESS ", JSON.stringify([run.exp_total, run.level_index + 1]))
					if i + 1 < action_scripts.size():
						_replay_campaign_camp(run, campaign_camps[i])
				elif legend_scroll_replay and i + 1 < action_scripts.size():
					var level := run.level_index + 1
					var scroll_policy := ((4 if linked_upgrade else 3) - level % 3) % 3
					_camp_probe_scrolls(run, level, scroll_policy)
					for upgrade_level in range(2, level + 1):
						_camp_probe_upgrade(run, upgrade_level, 0, true, forced_upgrade_index)
				if graph.get_current_node() == null:
					run.complete_current_graph()
			elif full_campaign and (campaign_bench or i + 1 < action_scripts.size()):
				printerr("Campaign battle %s did not end in victory. Stopping replay." % i)
				probe._parent.free()
				return
			probe._parent.free()
		if full_campaign and run.graph_index == run.graphs.size():
			if campaign_bench:
				print("ASTRALS_BENCH ", JSON.stringify({"steps": campaign_steps, "digest": campaign_digest, "xp": run.exp_total, "level": run.level_index + 1, "combat_seconds": campaign_combat_usec / 1000000.0, "campaign_seconds": (Time.get_ticks_usec() - campaign_start) / 1000000.0}))
			else:
				print("ASTRALS_CAMPAIGN_VICTORY ", JSON.stringify([run.graph_index, run.exp_total, run.level_index + 1]))
		run.graph_index = 0

# Each reward occupies an open/choose pair. Continue ends the camp.
func _replay_campaign_camp(run: PlayerRunState, script: String) -> void:
	var level := run.level_index + 1
	var upgrade_level := run.inventory.equipped_upgrades.size() + 1
	for spell in GameData.get_common_spells():
		if spell.hidden_at_level > 0 and level >= spell.hidden_at_level and not run.inventory.hidden_spells.has(spell):
			run.inventory.hidden_spells.append(spell)
	var actions := script.split(",", false)
	assert(not actions.is_empty() and actions[-1] == "94" and actions.size() % 2 == 1)
	for i in range(0, actions.size() - 1, 2):
		var choice := int(actions[i + 1])
		match int(actions[i]):
			110:
				assert(choice == 113 or (choice >= 120 and choice < 216))
				_camp_probe_scrolls(run, level, 0, choice)
			111:
				assert(choice >= 114 and choice < 117)
				var skills := GameData.get_all_summon_skills().filter(func(skill): return Player.has_unlocked(skill) and Player.has_unlocked(skill.summon) and skill.role_restriction != null)
				_camp_probe_summons(run, skills, choice - 114)
			112:
				assert(choice >= 117 and choice < 120 and upgrade_level <= level)
				_camp_probe_upgrade(run, upgrade_level, 0, true, choice - 117)
				upgrade_level += 1
			_:
				assert(false, "invalid camp action")

func _legend_replay(run: PlayerRunState, probe: EngineContext, seed: int, actions := PackedStringArray(), reseed := true, shibboleth := false, adaptive := false) -> void:
	context = probe
	legend_replay = true
	inventory = probe.battle.inventory
	actors.assign(probe.units.get_champions())
	actors.append_array(probe.units.get_astrals())
	# Banshee uses Array.pick_random(), a separate Godot global stream.
	if reseed:
		seed_global_for_legend_replay(seed)
	var wave_size := run.get_minion_spawn_count_for_battle()
	waves = wave_size > 0
	for i in wave_size:
		probe.battle.parameters.minion_jobs.append(run.current_graph.biome.minion_job)
	probe.battle.start(inventory)
	if shibboleth or campaign_battle_start or captain_fixture in ["bastion", "oracle", "architect", "architect_epiphany", "bastion_siphon"]:
		await probe.event_bus.process_event_responses(Event.BattleStart.new())
		if shibboleth and not campaign_bench:
			_record_rebirth(seed, -1)
	probe.battle.turn_number = 1
	var turn_start := Event.TurnStart.new()
	await probe.event_bus.process_event_responses(Event.PreMinionSpawn.new().triggered_by(turn_start))
	await BattleActions.spawn_minion_wave(probe, null, turn_start)
	await probe.battle.start_current_turn(turn_start, probe.map_controller)
	if contextual_summon_fixture == "grace/doppelganger":
		actors[3].current_health = actors[2].current_health
	elif contextual_summon_fixture == "greed/bloodlust" or contextual_summon_fixture == "invention/capitalize":
		actors[2].current_health -= 4
	elif contextual_summon_fixture == "wrath/martyrdom":
		actors[0].current_health -= 4
	elif contextual_summon_fixture == "greed/aberrant_growth":
		actors[0].current_health -= 5
	elif contextual_summon_fixture == "wit/breakthrough":
		actors[3].current_health = 2
	elif contextual_summon_fixture in ["spite/razor_wing", "memory/transfigure"]:
		actors[3].current_health = 2
	elif contextual_summon_fixture == "memory/void_link":
		actors[2].current_health -= 4
		probe.event_bus.recalculate_all_stats(inventory.spells)
	elif contextual_summon_fixture == "might/circle_of_life":
		actors[3].current_health = 2
		actors[4].current_health = 4
	elif contextual_summon_fixture == "solitude/cull_the_weak":
		actors[0].current_health -= 3
		actors[1].current_health -= 3
		actors[2].current_health -= 3
	elif contextual_summon_fixture == "solitude/gauntlet":
		actors[3].current_health = 2
		actors[4].current_health = 3
		probe.event_bus.recalculate_all_stats(inventory.spells)
	elif contextual_summon_fixture == "solitude/silent_call":
		actors[3].current_health = 5
		actors[4].current_health = 6
	if not inventory_summon_fixture.is_empty():
		if contextual_summon_fixture == "vision/duplicate":
			actors[0].current_health -= 3
			actors[3].current_health -= 3
		elif contextual_summon_fixture == "vision/mana_rift":
			actors[3].current_health = 2
			if inventory_summon_fixture == "rebirth":
				actors[3].modifiers.get_instance(GameData.REBIRTH_MODIFIER).value = 1
		elif contextual_summon_fixture in ["vision/reincarnate", "wit/slight_of_hand"] and inventory_summon_fixture == "reflection":
			probe.battle.result.spell_casts.append(load("res://content/champions/oracle/spells/reflection/reflection.tres"))
		elif contextual_summon_fixture == "vision/reincarnate" and inventory_summon_fixture == "whip":
			probe.battle.result.spell_casts.append(load("res://content/champions/acolyte/spells/psychic_whip/psychic_whip.tres"))
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if captain_fixture == "tyrant":
		for minion in probe.units.get_minions():
			minion.current_health = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if captain_fixture in ["sorcerer", "sorcerer_final"]:
		actors[3].current_health = 1
		if captain_fixture == "sorcerer_final":
			for index in [4, 5]:
				actors[index].current_health = 0
				actors[index].status = Unit.Status.DEAD
			probe.map_controller.rebuild_map_state_from_unit_coordinates()
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if captain_fixture == "architect_epiphany":
		actors[4].current_health = 2
		inventory.spells[0] = null
		inventory.spells[1] = null
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if captain_fixture == "bastion_siphon":
		actors[0].current_health = 5
		actors[3].current_health = 2
		actors[3].modifiers.get_instance(GameData.PROTECT_MODIFIER).value = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if tempo_scroll_fixture == 5:
		# Seed a compact execution boundary after normal turn setup.
		actors[1].current_health -= 3
		for i in range(3, 5):
			actors[i].current_health = i - 1
		actors[4].modifiers.get_instance(GameData.PROTECT_MODIFIER).value = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if captain_fixture == "butcher":
		# Exactly one HP qualifies, even when the target has Protect.
		actors[3].current_health = 1
		actors[3].modifiers.get_instance(GameData.PROTECT_MODIFIER).value = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if tempo_scroll_fixture == 8:
		actors[0].modifiers.get_instance(GameData.FATIGUE_MODIFIER).value = 1
		actors[0].modifiers.get_instance(GameData.PROTECT_MODIFIER).value = 1
		actors[1].modifiers.get_instance(GameData.CONFUSE_MODIFIER).value = 1
		actors[1].modifiers.get_instance(GameData.POISON_MODIFIER).value = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if board_scroll_fixture == "mending":
		actors[0].current_health -= 3
		actors[1].current_health -= 5
		actors[3].current_health -= 1
		actors[0].modifiers.get_instance(GameData.POISON_MODIFIER).value = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	elif board_scroll_fixture == "frost":
		actors[0].current_health = 6
		actors[3].current_health = 3
		actors[3].modifiers.get_instance(GameData.PROTECT_MODIFIER).value = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	elif board_scroll_fixture == "target":
		actors[3].current_health = 5
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if board_scroll_fixture == "finishers":
		actors[0].current_health = 4
		actors[1].current_health = 3
		actors[3].current_health = 1
		probe.event_bus.recalculate_all_stats(inventory.spells)
	elif board_scroll_fixture == "drain":
		actors[1].current_health = 4
		probe.event_bus.recalculate_all_stats(inventory.spells)
	elif board_scroll_fixture == "mirror":
		actors[0].current_health = 7
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if campaign_bench:
		var combat_start := Time.get_ticks_usec()
		for action_text in actions:
			assert(probe.battle.is_running())
			var legal := _legal()
			var action := int(action_text)
			assert(legal.has(action))
			await _step(action)
			_fold_campaign_combat(action, legal)
			campaign_steps += 1
		campaign_combat_usec += Time.get_ticks_usec() - combat_start
		_legend_record_victory(probe)
		return
	print("ASTRALS_FRAME ", JSON.stringify([seed, -1, [], null, _state(), _minions(), _blocked_tiles(), probe.map_controller.map_data.get_all_obstacle_tile_data().size()]))
	if legend_inquisition:
		_record_champion_revenge(-1)
	if free_summon_fixture or signature_summon_fixture or not contextual_summon_fixture.is_empty():
		_record_free_summon(seed, -1)
	if legend_earthshaker or legend_open_gate:
		print("ASTRALS_SUMMON ", JSON.stringify([seed, -1, _legal()]))
	if legend_warcry or full_campaign or tempo_scroll_fixture != 0 or not board_scroll_fixture.is_empty():
		_record_speed(seed, -1)
	if legend_scroll_replay:
		_record_scroll(seed, -1)
	if detail_fixture:
		var tiles: Array = probe.map_controller.get_all_tiles()
		print("ASTRALS_DETAIL_TILES ", JSON.stringify(tiles.map(func(tile): return _coord(tile.coordinates))))
		print("ASTRALS_DETAIL_START ", JSON.stringify(_detail_units()))
		probe.event_bus.event_sent_for_response.connect(_detail_event)
	var policy := seed & 0xffffffff
	var chosen: Array = []
	for i in (256 if actions.is_empty() or adaptive else actions.size()):
		if not probe.battle.is_running():
			break
		var legal := _legal()
		policy = (policy * 1664525 + 1013904223) & 0xffffffff
		var action: int = legal[policy % legal.size()] if actions.is_empty() else (int(actions[i]) if i < actions.size() else -1)
		if actions.is_empty() and ((legend_earthshaker and probe.battle.turn_number == 2) or (legend_open_gate and i == 0)):
			var summon_actions := legal.filter(func(a): return a >= 220)
			if not summon_actions.is_empty():
				action = summon_actions[policy % summon_actions.size()]
		if adaptive and not legal.has(action):
			action = _adapt_action(action, legal)
		assert(legal.has(action), "action %s outside %s" % [action, legal])
		if adaptive:
			chosen.append(action)
		if detail_fixture:
			print("ASTRALS_DETAIL_ACTION ", JSON.stringify([i, action]))
		var casts_before: int = probe.battle.result.spell_casts.size()
		await _step(action)
		if detail_fixture:
			var new_casts: Array = probe.battle.result.spell_casts.slice(casts_before).map(func(spell): return spell.id)
			var last_cast: String = probe.battle.result.spell_casts[-1].id if not probe.battle.result.spell_casts.is_empty() else ""
			print("ASTRALS_DETAIL_CASTS ", JSON.stringify([i, action, new_casts, last_cast]))
			print("ASTRALS_DETAIL_AFTER ", JSON.stringify([i, action, _detail_units()]))
		print("ASTRALS_FRAME ", JSON.stringify([seed, i, legal, action, _state(), _minions(), _blocked_tiles()]))
		if legend_inquisition:
			_record_champion_revenge(i)
		if free_summon_fixture or signature_summon_fixture or not contextual_summon_fixture.is_empty():
			_record_free_summon(seed, i)
		if legend_earthshaker or legend_open_gate:
			print("ASTRALS_SUMMON ", JSON.stringify([seed, i, _legal() if probe.battle.is_running() else []]))
		if legend_warcry or full_campaign or tempo_scroll_fixture != 0 or not board_scroll_fixture.is_empty():
			_record_speed(seed, i)
		if shibboleth:
			_record_rebirth(seed, i)
		if legend_scroll_replay:
			_record_scroll(seed, i)
	if adaptive:
		print("ASTRALS_ACTIONS ", JSON.stringify([seed, chosen]))
	_legend_record_victory(probe)

func _adapt_action(desired: int, legal: Array) -> int:
	var candidates := legal.filter(func(a: int) -> bool: return a != 0)
	var basics := candidates.filter(func(a: int) -> bool: return a >= 1 and a < 94)
	var summons := candidates.filter(func(a: int) -> bool: return a >= 220)
	if desired == -1:
		if campaign_smart_policy:
			return _campaign_adapt_action(legal)
		# Past the recorded script: cast scrolls, otherwise close on the nearest Astral.
		var scrolls := candidates.filter(func(a: int) -> bool: return a >= 216 and a < 220)
		if not scrolls.is_empty():
			return scrolls[0]
		if not summons.is_empty():
			return summons[0]
		var greedy := _greedy_basic(basics)
		if greedy != -1:
			return greedy
		return 0
	if desired >= 220:
		var slot := (desired - 220) / 31
		var tile := (desired - 220) % 31
		var exact := summons.filter(func(a: int) -> bool: return (a - 220) / 31 == slot and (a - 220) % 31 == tile)
		if not exact.is_empty():
			return exact[0]
		var same_slot := summons.filter(func(a: int) -> bool: return (a - 220) / 31 == slot)
		if not same_slot.is_empty():
			return same_slot[0]
		if not summons.is_empty():
			return summons[0]
		if not basics.is_empty():
			return basics[-1]
		return 0
	if desired >= 94:
		var scrolls := candidates.filter(func(a: int) -> bool: return a >= 216 and a < 220)
		if not scrolls.is_empty():
			return scrolls[0]
		if not summons.is_empty():
			return summons[0]
		if not basics.is_empty():
			return basics[0]
		return 0
	var tile := (desired - 1) % 31
	var champion := (desired - 1) / 31
	var exact := basics.filter(func(a: int) -> bool: return (a - 1) / 31 == champion and (a - 1) % 31 == tile)
	if not exact.is_empty():
		return exact[0]
	var same := basics.filter(func(a: int) -> bool: return (a - 1) % 31 == tile)
	if not same.is_empty():
		return same[0]
	if not basics.is_empty():
		return _greedy_basic(basics)
	return 0

# Campaign-only policy for adaptive runs: score every legal basic action by the
# damage it applies, the kills it secures and the return fire it invites, instead
# of only walking toward the nearest Astral. Existing modes never set
# campaign_smart_policy, so their behaviour is untouched.
func _campaign_adapt_action(legal: Array) -> int:
	var candidates := legal.filter(func(a: int) -> bool: return a != 0)
	if candidates.is_empty():
		return 0
	var scrolls := candidates.filter(func(a: int) -> bool: return a >= 216 and a < 220)
	if not scrolls.is_empty():
		return scrolls[0]
	var summons := candidates.filter(func(a: int) -> bool: return a >= 220)
	if not summons.is_empty():
		return summons[0]
	var basics := candidates.filter(func(a: int) -> bool: return a >= 1 and a < 94)
	if basics.is_empty():
		return 0
	var tiles: Array = context.map_controller.get_all_tiles()
	var best := 0
	var best_score := -1000000.0
	for action: int in basics:
		var score := _campaign_action_score(action, tiles)
		if score > best_score:
			best_score = score
			best = action
	return best

func _campaign_action_score(action: int, tiles: Array) -> float:
	var target_index := action - 1
	@warning_ignore("integer_division")
	var actor_index: int = target_index / tiles.size()
	var unit := actors[actor_index] as UnitChampion
	if unit == null or unit.skill == null:
		return -1000000.0
	var tile: MapTile = tiles[target_index % tiles.size()]
	var skill := unit.skill as Skill_Player
	skill.reset_targeting_state()
	skill.update_movement(tile)
	if skill.movement_event == null:
		return -1000000.0
	skill.update_impacts(tile)
	var score := 0.0
	var damage := 0
	var kills := 0
	var allies_hit := 0
	for target in skill.impacted_units:
		if target.team == Game.Team.ENEMY:
			var value: int = skill._get_damage_value_for_target(target)
			var applied: int = mini(value, target.current_health)
			damage += applied
			if applied >= target.current_health:
				kills += 1
		else:
			allies_hit += 1
	score += float(damage) * 3.0 + float(kills) * 40.0 - float(allies_hit) * 30.0
	score -= float(skill.movement_event.path.size()) * 0.3
	var destination: MapTile = skill.movement_event.to_tile
	var enemies := context.units.get_astrals()
	var nearest := 99
	for enemy in enemies:
		var enemy_tile: MapTile = context.map_controller.get_unit_tile(enemy)
		if enemy_tile == null:
			continue
		var distance := context.map_controller.distance_between_tiles(destination, enemy_tile)
		nearest = mini(nearest, distance)
		if distance <= 1:
			score -= 2.0 if skill.impacted_units.has(enemy) else 7.0
		elif distance == 2:
			score -= 1.0
	if damage == 0:
		score -= float(nearest) * 2.0
	return score

func _greedy_basic(basics: Array) -> int:
	var tiles: Array = context.map_controller.get_all_tiles()
	var enemies: Array = context.units.get_astrals()
	if enemies.is_empty():
		return -1
	var best := -1
	var best_score := 1 << 30
	for action: int in basics:
		var tile: MapTile = tiles[(action - 1) % 31]
		var closest := 99
		for enemy: Unit in enemies:
			var enemy_tile: MapTile = context.map_controller.get_unit_tile(enemy)
			if enemy_tile == null:
				continue
			closest = mini(closest, context.map_controller.distance_between_tiles(tile, enemy_tile))
		var score := closest * 32 + (action - 1) / 31
		if score < best_score:
			best_score = score
			best = action
	return best

func _legend_record_victory(probe: EngineContext) -> void:
	if probe.battle.is_victory():
		var result := probe.battle.result
		for i in 3:
			if actors[i].is_alive:
				result.survivor_indices.append(i)
		if not campaign_bench:
			print("ASTRALS_LEGEND_XP ", JSON.stringify([result.get_astral_exp(), result.get_minion_exp(), result.total_overkill, result.get_survivor_exp(), result.get_efficiency_exp()]))

func _fold_campaign_combat(action: int, legal: Array) -> void:
	var state := _state()
	var minions := _minions()
	var values: Array = [action, legal.size()]
	values.append_array(legal)
	values.append_array(state.slice(0, 4))
	for unit in state[4]:
		values.append_array(unit)
	values.append(_blocked_tiles())
	values.append(minions.size())
	for unit in minions:
		values.append(unit[0])
		values.append(unit[1])
	for value in values:
		campaign_digest = (campaign_digest * 31 + int(value)) & 0xffffffff

func _record_speed(seed: int, frame: int) -> void:
	var speed := actors.slice(0, 3).map(func(champion): return champion.modifiers.get_value(GameData.SPEED_UP_MODIFIER))
	print("ASTRALS_SPEED ", JSON.stringify([seed, frame, speed]))

func _record_rebirth(seed: int, frame: int) -> void:
	print("ASTRALS_REBIRTH ", JSON.stringify([seed, frame, actors.slice(0, 3).map(func(champion): return champion.modifiers.has_value(GameData.REBIRTH_MODIFIER))]))

func _record_champion_revenge(frame: int) -> void:
	print("ASTRALS_REVENGE ", JSON.stringify([frame, actors.slice(0, 3).map(func(u): return u.modifiers.get_value(GameData.REVENGE_MODIFIER))]))

func _record_free_summon(seed: int, frame: int) -> void:
	var champions := actors.slice(0, 3)
	print("ASTRALS_FREE_SUMMON ", JSON.stringify([seed, frame, _legal() if context.battle.is_running() else [],
		champions.map(func(c): return c.modifiers.has_value(GameData.PROTECT_MODIFIER)),
		champions.map(func(c): return c.modifiers.get_value(GameData.REVENGE_MODIFIER)),
		champions.map(func(c): return c.modifiers.get_value(GameData.HASTE_MODIFIER)),
		champions.map(func(c): return c.modifiers.get_value(GameData.SPEED_UP_MODIFIER)),
		[] if contextual_summon_fixture.is_empty() else probe_enemy_mark(),
		_camp_state(inventory)[0],
		champions.map(func(c): return c.modifiers.has_value(GameData.REBIRTH_MODIFIER)),
		context.units.get_minions().filter(func(u): return u.job == GameData.SOUL_MINION_JOB).map(func(u): return [context.map_controller.get_all_tiles().find(context.map_controller.get_unit_tile(u)), u.current_health, u.max_health]),
		context.battle.result.extra_exp,
		context.battle.result.spell_casts.map(_camp_id) if not inventory_summon_fixture.is_empty() else [],
		champions.map(func(c): return c.modifiers.has_value(GameData.FATIGUE_MODIFIER))]))

func probe_enemy_mark() -> Array:
	var result := context.units.get_enemies().map(func(u): return [context.map_controller.get_all_tiles().find(context.map_controller.get_unit_tile(u)), u.modifiers.get_value(GameData.MARK_MODIFIER)])
	result.sort_custom(func(a, b): return a[0] < b[0])
	return result

func _record_scroll(seed: int, frame: int) -> void:
	if not captain_fixture.is_empty():
		print("ASTRALS_CAPTAIN_SUMMON ", JSON.stringify([frame, actors.slice(0, 3).map(func(c: UnitChampion): return c.summon_skills.map(func(skill): return skill.data.id)), _legal() if context.battle.is_running() else []]))
	print("ASTRALS_SCROLL ", JSON.stringify([seed, frame, _camp_state(inventory)[0],
		actors.slice(0, 3).map(func(c): return c.modifiers.has_value(GameData.PROTECT_MODIFIER)),
		actors.slice(0, 3).map(func(c): return c.modifiers.get_value(GameData.HASTE_MODIFIER))]))
	if channel_scroll_fixture != 0:
		print("ASTRALS_REVENGE ", JSON.stringify([frame, actors.map(func(u): return u.modifiers.get_value(GameData.REVENGE_MODIFIER))]))
	if legend_scroll_fixture:
		var lunge := load("res://content/champions/templar/spells/lunge/lunge_modifier.tres") as GameModifier
		var recent := context.battle.get_most_recent_champion_to_move_this_turn()
		print("ASTRALS_SCROLL_DETAIL ", JSON.stringify([frame, actors.find(recent) + 1,
			actors.slice(0, 3).map(func(c): return c.modifiers.has_value(lunge)),
			actors.slice(0, 3).map(func(c): return c.modifiers.has_value(GameData.FATIGUE_MODIFIER))]))
	if tempo_scroll_fixture == 5 or not captain_fixture.is_empty() or board_scroll_fixture in ["target", "mirror", "cast_chain"]:
		print("ASTRALS_MARK ", JSON.stringify([frame, actors.map(func(u): return u.modifiers.get_value(GameData.MARK_MODIFIER))]))
	if board_scroll_fixture in ["soul", "drain", "challenge2", "mirror", "cast_chain"]:
		print("ASTRALS_STATUS ", JSON.stringify([frame, actors.map(func(u): return [u.modifiers.get_value(GameData.REVENGE_MODIFIER), u.modifiers.has_value(GameData.POISON_MODIFIER), u.modifiers.has_value(GameData.PROTECT_MODIFIER)]),
			context.units.get_minions().filter(func(u): return u.job == GameData.SOUL_MINION_JOB).map(func(u): return [u.modifiers.get_value(GameData.MARK_MODIFIER), u.modifiers.has_value(GameData.REBIRTH_MODIFIER)])]))
	if tempo_scroll_fixture == 8 or not board_scroll_fixture.is_empty():
		print("ASTRALS_EXTRA_XP ", JSON.stringify([frame, context.battle.result.extra_exp]))
	if tempo_scroll_fixture == 8:
		print("ASTRALS_CONFUSE ", JSON.stringify([frame, actors.slice(0, 3).map(func(c): return c.modifiers.has_value(GameData.CONFUSE_MODIFIER))]))
	if tempo_scroll_fixture == 3 or board_scroll_fixture == "mending":
		print("ASTRALS_CONFUSE ", JSON.stringify([frame, actors.slice(0, 3).map(func(c): return c.modifiers.has_value(GameData.CONFUSE_MODIFIER))]))

func seed_global_for_legend_replay(replay_seed: int) -> void:
	seed(replay_seed)

func _blocked_tiles() -> int:
	var blocked := 0
	var tiles := context.map_controller.get_all_tiles()
	for i in tiles.size():
		if tiles[i].move_condition == MapTile.MoveCondition.BLOCKED:
			blocked |= 1 << i
	return blocked

func _legend_spawn_candidates(probe: EngineContext, scenario: GameScenario) -> Array:
	var candidates: Array = []
	for slot in range(3):
		candidates.append(probe.map_controller.get_spawn_tiles_at_enemy_index(slot, scenario).map(func(tile: MapTile) -> Array[int]: return _coord(tile.coordinates)))
	return candidates

func _legend_campaign_starts(run: PlayerRunState, seed: int, scenarios: ScenarioSet) -> void:
	for region in range(run.graphs.size()):
		run.graph_index = region
		var graph := run.current_graph
		for encounter in range(graph.nodes.size()):
			var node: PlayerGraphNode = graph.nodes[encounter]
			var scenario := scenarios.list[node.scenario_index]
			var probe := _legend_first_battle(run, graph.biome, scenario, region)
			var jobs := run.get_astral_spawn_jobs()
			var spawns := run.get_spawn_events(probe.map_controller, scenario, jobs)
			var enemies: Array = []
			for spawn in spawns:
				var enemy := probe.factory.create_enemy(spawn.enemy_job, spawn.spawn_tile.coordinates)
				enemies.append([enemy.job.id, _coord(enemy.coordinates), enemy.current_health])
			print("ASTRALS_CAMPAIGN_START ", JSON.stringify([seed, region, encounter, node.scenario_index, run.get_minion_spawn_count_for_battle(), jobs.map(func(job: GameEnemyJob) -> String: return job.id), enemies]))
			node.is_completed = true
			probe._parent.free()
	run.graph_index = 0

func _legend_first_battle(run: PlayerRunState, biome: GameBiome, scenario: GameScenario, region := 0, jobs: Array[GameChampionJob] = [], shibboleth := false, persistent_inventory: PlayerInventory = null) -> EngineContext:
	# Fixed champion deployments for the first training fixture.
	var parent := Node.new()
	add_child(parent)
	var probe := EngineContext.build_for_simulation(parent, rng, scenario)
	var map := biome.map_prefab.instantiate() as Map
	parent.add_child(map)
	var base := MapController.new(map, probe.units)
	base.initialize_map(scenario.map)
	probe.map_controller.copy(base)
	probe.battle.parameters.difficulty_index = run.difficulty_index
	probe.battle.parameters.graph_index = region
	BattleActions.attach_difficulty_scripts(probe, null, run.get_difficulty())
	if persistent_inventory != null:
		for member in persistent_inventory.team_members:
			probe.factory.create_champion(member, scenario.map.get_role_starting_coordinates(member.job.role), persistent_inventory)
		probe.battle.inventory = persistent_inventory
		return probe
	var party := PlayerInventory.new()
	if jobs.is_empty():
		jobs = []
		for job_name: String in ["templar", "acolyte", "gladiator"]:
			jobs.append(load("res://content/champions/%s/%s_job.tres" % [job_name, job_name]) as GameChampionJob)
	if shibboleth:
		var acolyte := jobs[1]
		party.add_upgrade(GameData.CONFIG.get_champion_leader_upgrade(acolyte), acolyte)
	if contextual_summon_fixture == "focus/solar_blade":
		for index in [0, 1]:
			party.add_upgrade(GameData.CONFIG.get_champion_leader_upgrade(jobs[index]), jobs[index])
	if legend_inquisition:
		var templar := jobs[0]
		party.add_upgrade(GameData.CONFIG.get_champion_leader_upgrade(templar), templar)
	if legend_warcry:
		var gladiator := jobs[2]
		party.add_upgrade(GameData.CONFIG.get_champion_leader_upgrade(gladiator), gladiator)
	for job in jobs:
		var member := PlayerTeamMember.create_from_job(job)
		party.team_members.append(member)
		if legend_open_gate and job.id == "ACOLYTE_JOB":
			member.equipped_summon_skills.append(load("res://content/summons/memory/open_the_gate/open_the_gate.tres") as GameSkill)
		if legend_earthshaker and job.id == "GLADIATOR_JOB":
			member.equipped_summon_skills.append(load("res://content/summons/might/earthshaker/earthshaker.tres") as GameSkill)
		if free_summon_fixture:
			if job.id == "TEMPLAR_JOB":
				member.equipped_summon_skills.append(load("res://content/summons/honor/rescue/rescue.tres") as GameSkill)
			elif job.id == "GLADIATOR_JOB":
				member.equipped_summon_skills.append(load("res://content/summons/wrath/sacred_flame/sacred_flame.tres") as GameSkill)
		if signature_summon_fixture:
			var signatures: Array[String] = []
			if job.id == "TEMPLAR_JOB":
				signatures.assign(["wrath/judgement/judgement", "honor/blinding_light/blinding_light"])
			elif job.id == "ACOLYTE_JOB":
				signatures.assign(["focus/heavens_spear/heavens_spear", "grace/plane_shift/plane_shift"])
			for path in signatures:
				member.equipped_summon_skills.append(load("res://content/summons/%s.tres" % path) as GameSkill)
		if inventory_summon_fixture == "nest" and job.id == "TEMPLAR_JOB":
			member.equipped_summon_skills.append(load("res://content/summons/honor/rescue/rescue.tres") as GameSkill)
			member.equipped_summon_skills.append(load("res://content/summons/vision/stutter_step/stutter_step.tres") as GameSkill)
		if not contextual_summon_fixture.is_empty():
			var skill_name := "sleight_of_hand" if contextual_summon_fixture == "wit/slight_of_hand" else contextual_summon_fixture.get_file()
			var skill := load("res://content/summons/%s/%s.tres" % [contextual_summon_fixture, skill_name]) as GameSkill
			if job.role == skill.role_restriction:
				member.equipped_summon_skills.append(skill)
			if inventory_summon_fixture == "copies" and job.id == "TEMPLAR_JOB":
				member.equipped_summon_skills.append(load("res://content/summons/vision/stutter_step/stutter_step.tres") as GameSkill)
		if not legend_upgrade.is_empty():
			var owner := "gladiator" if legend_upgrade == "axe_boomerang" else "acolyte"
			if job.id == owner.to_upper() + "_JOB":
				var passive := load("res://content/champions/%s/upgrades/%s/%s.tres" % [owner, legend_upgrade, legend_upgrade]) as GameChampionPassive
				party.add_upgrade(passive, job)
		probe.factory.create_champion(member, scenario.map.get_role_starting_coordinates(job.role), party)
	probe.battle.inventory = party
	if contextual_summon_fixture.begins_with("wit/"):
		Player.run_state = run
		run.inventory = party
		if contextual_summon_fixture == "wit/breakthrough":
			var spell := PlayerSpell.create_from_data(load("res://content/champions/acolyte/spells/reckoning/reckoning.tres") as GameSpell)
			party.add_spell(spell)
			probe.factory.create_spell_instance(spell)
	if not inventory_summon_fixture.is_empty():
		Player.run_state = run
		run.inventory = party
		var paths: Array[String] = []
		if inventory_summon_fixture == "full":
			paths = ["acolyte/spells/reckoning/reckoning", "templar/spells/intimidate/intimidate", "gladiator/spells/rush/rush", "bastion/spells/guard/guard"]
		elif contextual_summon_fixture == "vision/mana_rift":
			paths = ["acolyte/spells/reckoning/reckoning"]
		elif contextual_summon_fixture in ["vision/duplicate", "vision/reincarnate", "wit/slight_of_hand"]:
			if inventory_summon_fixture == "reflection" and contextual_summon_fixture == "wit/slight_of_hand":
				paths = ["oracle/spells/reflection/reflection"]
			elif inventory_summon_fixture in ["default", "multiple"]:
				paths = ["bastion/spells/guard/guard"]
				if inventory_summon_fixture == "multiple":
					paths.append("gladiator/spells/rush/rush")
		for path in paths:
			var spell := PlayerSpell.create_from_data(load("res://content/champions/%s.tres" % path) as GameSpell)
			party.add_spell(spell)
			probe.factory.create_spell_instance(spell)
		if inventory_summon_fixture == "full":
			probe.battle.result.spell_casts.append(load("res://content/champions/acolyte/spells/reckoning/reckoning.tres") as GameSpell)
	return probe

func _squire_maps() -> void:
	context = EngineContext.build_for_simulation(self, rng, null)
	var biome := load("res://content/biomes/ruins/ruins_biome.tres") as GameBiome
	var map := biome.map_prefab.instantiate() as Map
	add_child(map)
	var base := MapController.new(map, context.units)
	var run := _squire_run(biome)
	var jobs := run.get_astral_spawn_jobs(0, 0)
	assert(jobs.size() == 1 and jobs[0].id == "GOBLIN_JOB")
	var scenarios := GameData.WORLD.scenario_set
	for scenario: GameScenario in scenarios.get_scenarios_for_progress(0):
		base.initialize_map(scenario.map)
		context.map_controller.copy(base)
		var roster: Array = []
		for job_name: String in ["templar", "acolyte", "gladiator"]:
			var job := load("res://content/champions/%s/%s_job.tres" % [job_name, job_name]) as GameChampionJob
			roster.append([job.id, _coord(scenario.map.get_role_starting_coordinates(job.role)), job.base_max_health, clampi(job.move_range, 1, 9)])
		var spawn_tiles := context.map_controller.get_spawn_tiles_at_enemy_index(0, scenario)
		roster.append([jobs[0].id, _coord(spawn_tiles[0].coordinates), jobs[0].base_max_health, clampi(jobs[0].move_range, 1, 9)])
		print("ASTRALS ", JSON.stringify({"index": scenarios.list.find(scenario), "scenario": scenario.id, "units": roster, "tiles": _export_tiles(), "spawns": spawn_tiles.map(func(tile): return _coord(tile.coordinates))}))

func _upgrade_probe(mode: String, args: PackedStringArray) -> void:
	Player.profile = PlayerProfile.new()
	var jobs: Array[GameChampionJob] = []
	for job_name: String in ["templar", "acolyte", "gladiator"]:
		jobs.append(load("res://content/champions/%s/%s_job.tres" % [job_name, job_name]) as GameChampionJob)
	if mode == "upgrade-export":
		var catalog: Array = []
		for job in jobs:
			var config: ChampionConfig = GameData.CONFIG.champion_to_config_map[job]
			var entries: Array = []
			for u: GameChampionPassive in config.solo_upgrades + config.pair_upgrades:
				entries.append({
					"id": u.id, "open": Player.has_unlocked(u), "min": u.level_min, "max": u.level_max,
					"pair": u.pair_champion_job.id if u.pair_champion_job != null else null,
					"requires": u.prerequisites.map(func(x): return x.id),
					"removed_spells": u.spells_to_remove_from_pool.map(func(x): return x.id),
					"replace": u.passive_to_replace.id if u.passive_to_replace != null else null,
					"replacement": u.passive_replacement.id if u.passive_replacement != null else null,
				})
			catalog.append({"job": job.id, "entries": entries})
		print("ASTRALS ", JSON.stringify(catalog))
		return
	var count := int(args[1]) if args.size() > 1 else 1
	var start_seed := int(args[2]) if args.size() > 2 else 42
	for i in count:
		var seed := start_seed + i
		var run := PlayerRunState.new()
		run.difficulty_index = 1
		run.inventory = PlayerInventory.new()
		run.rng = RNG.new()
		run.rng.reward.seed = seed
		for job in jobs:
			run.inventory.team_members.append(PlayerTeamMember.create_from_job(job))
		Player.run_state = run
		var policy := seed & 0xffffffff
		for level in range(2, 8):
			var options := Player.get_team_upgrades_at_level(level)
			for option in options:
				run.inventory.rotate_out_upgrade(option)
			options.sort_custom(func(a, b): return a.passive_data.id < b.passive_data.id)
			assert(not options.is_empty())
			policy = (policy * 1664525 + 1013904223) & 0xffffffff
			var chosen := options[policy % options.size()]
			run.inventory.add_upgrade(chosen.passive_data, chosen.owner)
			print("ASTRALS ", JSON.stringify([seed, level, options.map(func(o): return o.passive_data.id), chosen.passive_data.id, run.inventory.equipped_upgrades.map(func(u): return u.passive_data.id)]))
	Player.run_state = null

func _coord(c: Vector2i) -> Array[int]:
	return [c.x, c.y]

func _reset(seed: int) -> void:
	if waves:
		for unit in context.units.get_minions(true):
			context.units.remove_unit(unit)
		for modifier in actors[3].modifiers.get_all_instances():
			modifier.value = 0
	rng.battle.seed = seed
	context.battle.start(inventory)
	context.battle.turn_number = 1
	context.battle.result = PlayerBattleResult.new()
	for i in actors.size():
		var unit := actors[i]
		unit.status = Unit.Status.LIVING
		unit.coordinates = starts[i]
		unit.current_health = unit.max_health
		unit.skill.last_turn_used = 0
		unit.skill.has_been_used_this_turn = false
	if campaign_run != null:
		rng.global_seed = seed
		# Remove the old Astral slot from occupancy while selecting its new spawn.
		actors[3].coordinates = Vector2i(-999, -999)
		context.map_controller.rebuild_map_state_from_unit_coordinates()
		var spawns := campaign_run.get_spawn_events(context.map_controller, campaign_map, campaign_run.get_astral_spawn_jobs(0, 0))
		actors[3].coordinates = spawns[0].spawn_tile.coordinates
	context.map_controller.rebuild_map_state_from_unit_coordinates()
	var turn_start := Event.TurnStart.new()
	if waves:
		await BattleActions.spawn_minion_wave(context, null, turn_start)
	await context.battle.start_current_turn(turn_start, context.map_controller)

func _legal() -> Array:
	var actions := [0]
	var tiles: Array = context.map_controller.get_all_tiles()
	for i in 3:
		var unit := actors[i]
		if not unit.is_alive or not unit.skill.can_be_used():
			continue
		unit.skill.reset_targeting_state()
		for tile in unit.skill.available_tiles:
			if unit.skill.can_select_tile(tile):
				actions.append(1 + i * tiles.size() + tiles.find(tile))
	if legend_scroll_replay or not inventory_summon_fixture.is_empty() or scenario_allow_scrolls:
		for slot in inventory.spells.size():
			var player_spell := inventory.spells[slot]
			if player_spell == null or player_spell.spell_instance == null:
				continue
			if not scenario_allow_scrolls and player_spell.spell_data.id not in ["SPELL_GUARD", "SPELL_RUSH", "SPELL_GUARD_2", "SPELL_HEROIZE", "SPELL_LUNGE",
				"SPELL_PENANCE", "SPELL_CHILL", "SPELL_REPULSE", "SPELL_LIGHTNING_BOLT", "SPELL_INTIMIDATE", "SPELL_INTIMIDATE_2",
				"SPELL_ENFLAME", "SPELL_EVOKE", "SPELL_EVOKE_2", "SPELL_EARTHQUAKE", "SPELL_APPLAUSE",
				"SPELL_WHIRLWIND", "SPELL_FISSURE", "SPELL_PSYCHIC_WHIP", "SPELL_INSPIRE", "SPELL_FORESIGHT",
				"SPELL_CRYSTALLIZE", "SPELL_REGENERATE", "SPELL_REGENERATE_2", "SPELL_LIGHTNING_BOLT_2", "SPELL_REPULSE_2",
				"SPELL_AIM", "SPELL_CONSUME", "SPELL_CONSUME_2", "SPELL_PURIFY", "SPELL_AGGREGATE", "SPELL_AGGREGATE_2", "SPELL_DETONATE", "SPELL_DETONATE_2", "SPELL_CALM", "SPELL_COUNT_FATES", "SPELL_ECLIPSE", "SPELL_QUELL", "SPELL_CHALLENGE_1", "SPELL_CHALLENGE_2",
				"SPELL_CUBE", "SPELL_CUBE_2", "SPELL_SQUARE", "SPELL_SQUARE_2", "SPELL_MIASMA",
				"SPELL_SHADOW_WAVE", "SPELL_WHITE_WIND", "SPELL_RAZE", "SPELL_SHELTER", "SPELL_SNEAK",
				"SPELL_AEGIS", "SPELL_PANACEA", "SPELL_INSANITY", "SPELL_FINAL_DRAFT", "SPELL_SECOND_DRAFT",
				"SPELL_CHAOS_BOLT", "SPELL_DOUBLE_SHOCK", "SPELL_TRAP", "SPELL_INCINERATE", "SPELL_DEADEYE",
				"SPELL_LIGHTNING_BLAST", "SPELL_LIGHTNING_BLAST_2", "SPELL_FREEZE", "SPELL_DISTORTION",
				"SPELL_SACRIFICE_1", "SPELL_COMMUNION", "SPELL_RECKONING", "SPELL_EUREKA", "SPELL_DEMOLISH",
				"SPELL_ERUPTION", "SPELL_SALVO", "SPELL_SMOKESCREEN", "SPELL_SOUL_CLEAVE", "SPELL_TERRIFY",
				"SPELL_EQUINOX", "SPELL_PROLIFERATE", "SPELL_EARTH_SPIKE", "SPELL_HUNT", "SPELL_REFLECTION",
				"SPELL_BARRAGE", "SPELL_INFERNO", "SPELL_INNER_FIRE", "SPELL_SMITE", "SPELL_CALL_TO_ARMS"]:
				continue
			player_spell.spell_instance.reset_targeting_state()
			if player_spell.spell_instance.can_be_casted():
				actions.append(216 + slot)
	if legend_earthshaker or legend_open_gate or free_summon_fixture or signature_summon_fixture or not contextual_summon_fixture.is_empty() or (legend_scroll_replay and channel_scroll_fixture == 0) or scenario_allow_summons:
		for i in 3:
			var unit := actors[i] as UnitChampion
			if not unit.is_alive or not unit.has_usable_skill():
				continue
			for slot in unit.summon_skills.size():
				var skill := unit.summon_skills[slot]
				if not skill.can_be_used():
					continue
				skill.reset_targeting_state()
				for tile in skill.available_tiles:
					if skill.can_select_tile(tile):
						actions.append(220 + (i * 4 + slot) * tiles.size() + tiles.find(tile))
	return actions

func _step(action: int) -> void:
	if (legend_scroll_replay or not inventory_summon_fixture.is_empty() or scenario_allow_scrolls) and action >= 216 and action < 220:
		var player_spell := inventory.spells[action - 216]
		await context.command.cast_spell(Event.SpellCast.new(player_spell.spell_instance), player_spell)
		context.event_bus.recalculate_all_stats(inventory.spells)
		return
	if action != 0:
		var tiles: Array = context.map_controller.get_all_tiles()
		var is_summon := action >= 220
		var target_index := action - (220 if is_summon else 1)
		@warning_ignore("integer_division")
		var skill_index: int = target_index / tiles.size()
		@warning_ignore("integer_division")
		var actor_index: int = skill_index / 4 if is_summon else skill_index
		var unit := actors[actor_index] as UnitChampion
		var tile: MapTile = tiles[target_index % tiles.size()]
		var skill := (unit.summon_skills[skill_index % 4] if is_summon else unit.skill) as Skill_Player
		# _legal initialized each usable skill; the canonical RL action has no hover history.
		skill.update_movement(tile)
		assert(skill.movement_event != null)
		var movement := skill.movement_event
		var swaps: Array[Event.Movement] = []
		if movement is Event.Shift:
			swaps = movement.swap_events
		elif movement is Event.Teleport and movement.swap_event != null:
			swaps.append(movement.swap_event)
		unit.coordinates = tile.coordinates
		for swap in swaps:
			swap.unit.coordinates = swap.to_tile.coordinates
		context.map_controller.rebuild_map_state_from_unit_coordinates()
		skill.update_impacts(tile)
		if detail_fixture:
			var impact_tiles: Array = skill.impacted_tiles.map(func(t): return tiles.find(t))
			var impact_units: Array = skill.impacted_units.map(func(u):
				return [_coord(u.coordinates), u.current_health, u.job.id,
					skill._get_damage_value_for_target(u)])
			print("ASTRALS_DETAIL_IMPACT ", JSON.stringify([action, actor_index, _coord(movement.from_tile.coordinates),
				_coord(movement.to_tile.coordinates), movement.path.map(func(t): return _coord(t.coordinates)),
				impact_tiles, impact_units,
				skill.health_template_2.value if skill.health_template_2 != null else null,
				skill.damage_template_1.value if skill.damage_template_1 != null else null,
				skill.impacted_tiles.filter(func(t): return t.has_unit()).size()]))
		unit.coordinates = movement.from_tile.coordinates
		for swap in swaps:
			swap.unit.coordinates = swap.from_tile.coordinates
		context.map_controller.rebuild_map_state_from_unit_coordinates()
		context.battle.result.actions.append(skill.data)
		var skill_event := Event.SkillExecution.new(skill)
		await context.command.execute_skill(null, skill_event)
		if not skill_event.skill_data.is_free_to_cast:
			context.battle.result.action_count += 1
		return
	var turn_end := Event.TurnEnd.new()
	await context.battle.end_current_turn(turn_end)
	if not context.battle.is_running():
		return
	context.event_bus.recalculate_all_stats(inventory.spells)
	var astrals := context.units.get_astrals()
	astrals.sort_custom(func(a, b): return GameData.ENEMY_SET.get_order_value(a.job) < GameData.ENEMY_SET.get_order_value(b.job))
	for enemy in astrals:
		if enemy.is_alive and enemy.skill != null:
			await BattleActions.execute_astral_skill(context, null, enemy, enemy.skill, turn_end)
		if not context.battle.is_running():
			break
	await BattleActions.teleport_astrals(context, turn_end)
	context.event_bus.recalculate_all_stats(inventory.spells)
	if not context.battle.is_running():
		return
	context.battle.turn_number += 1
	var turn_start := Event.TurnStart.new()
	await context.event_bus.process_event_responses(Event.PreMinionSpawn.new().triggered_by(turn_start))
	if waves or legend_replay:
		await BattleActions.spawn_minion_wave(context, null, turn_start)
	for unit in context.units.get_all_units():
		for skill in unit.get_all_skills():
			skill.has_been_used_this_turn = false
	context.event_bus.recalculate_all_stats(inventory.spells)
	await context.battle.start_current_turn(turn_start, context.map_controller)

func _detail_units() -> Array:
	var tiles: Array = context.map_controller.get_all_tiles()
	var rows: Array = []
	for unit in context.units.get_all_units():
		var tile: int = tiles.find(context.map_controller.get_unit_tile(unit))
		rows.append([unit.job.id, tile, unit.current_health, unit.max_health, str(unit.coordinates), 1 if unit.team == Game.Team.ENEMY else 0, unit.status])
	rows.sort_custom(func(a, b): return a[1] < b[1] or (a[1] == b[1] and a[0] < b[0]))
	return rows

func _detail_event(event: Event) -> void:
	var detail: Array = []
	if event is Event.Damage:
		detail = [event.amount, event.source_unit.job.id if event.source_unit != null else "", event.is_piercing]
	elif event is Event.Death:
		detail = [event.overkill_amount]
	var unit: Unit = null
	if event is Event.Damage or event is Event.Heal:
		unit = event.target
	elif event is Event.Death:
		unit = event.unit
	elif event is Event.SpellGain:
		detail = [event.spell_gained.spell_data.id, event.slot_index]
	var unit_state: Array = []
	if unit != null:
		var tiles: Array = context.map_controller.get_all_tiles()
		unit_state = [unit.job.id, tiles.find(context.map_controller.get_unit_tile(unit)), unit.current_health]
	var parent_name: String = event.previous_event.get_type_name() if event.previous_event != null else ""
	print("ASTRALS_DETAIL_EVENT ", JSON.stringify([event.get_type_name(), parent_name, unit_state, detail]))

func _state() -> Array:
	var units: Array = []
	for unit in actors:
		units.append([unit.coordinates.x, unit.coordinates.y, unit.current_health, int(unit.skill != null and unit.skill.has_been_used_this_turn)])
	var battle := context.battle
	return [battle.turn_number, 0 if battle.is_running() else (1 if battle.is_victory() else 2), battle.result.action_count, battle.result.total_overkill, units]

func _minions() -> Array:
	var tiles: Array = context.map_controller.get_all_tiles()
	var live: Array = []
	if legend_replay:
		for astral in context.units.get_astrals():
			if astral not in actors:
				live.append([tiles.find(context.map_controller.get_unit_tile(astral)), astral.current_health, astral.job.id])
	for unit in context.units.get_minions():
		var row: Array = [tiles.find(context.map_controller.get_unit_tile(unit)), unit.current_health]
		if (legend_open_gate or legend_scroll_replay) and unit.job == GameData.SOUL_MINION_JOB:
			row.append(unit.job.id)
			row.append(unit.max_health)
		if unit.job == GameData.BOMB_MINION_JOB:
			row.append(unit.job.id)
		live.append(row)
	live.sort_custom(func(a, b): return a[0] < b[0])
	return live

func _rollouts(episodes: int, seed: int, trace: bool) -> void:
	var start := Time.get_ticks_usec()
	var steps := 0
	var digest := 0
	for episode in episodes:
		await _reset(seed + episode)
		var policy := (seed + episode) & 0xffffffff
		for i in 256:
			if not context.battle.is_running():
				break
			var legal := _legal()
			policy = (policy * 1664525 + 1013904223) & 0xffffffff
			var action: int = legal[policy % legal.size()]
			await _step(action)
			steps += 1
			var state := _state()
			digest = (digest * 31 + action) & 0xffffffff
			for n in state.slice(0, 4):
				digest = (digest * 31 + n) & 0xffffffff
			for unit in state[4]:
				for n in unit:
					digest = (digest * 31 + n) & 0xffffffff
			var minions: Array = _minions() if waves else []
			if waves:
				digest = (digest * 31 + minions.size()) & 0xffffffff
				for wisp in minions:
					for n in wisp:
						digest = (digest * 31 + n) & 0xffffffff
			if trace and not settlement_only:
				var row := [episode, i, legal, action, state]
				if waves:
					row.append(minions)
				print("ASTRALS ", JSON.stringify(row))
		if settlement_only and context.battle.is_victory() and not context.battle.is_running():
			var result := context.battle.result.create_copy()
			for index in 3:
				if actors[index].is_alive:
					result.survivor_indices.append(index)
			for prior_xp in [0, 43, 141, 289, 489, 685, 999, 1234]:
				var run := PlayerRunState.new()
				run.exp_total = prior_xp
				while run.get_next_level() != null and prior_xp >= run.get_next_level().required_xp:
					run.level_index += 1
				run.unclaimed_battle_result = result
				var gain := run.get_unclaimed_xp_gain()
				run.claim_battle_result()
				print("ASTRALS ", JSON.stringify([seed + episode, prior_xp, result.get_astral_exp(), result.get_minion_exp(), result.total_overkill, result.get_survivor_exp(), result.get_efficiency_exp(), gain, run.exp_total, run.level_index + 1]))
	print("ASTRALS ", JSON.stringify({"steps": steps, "digest": digest, "seconds": (Time.get_ticks_usec() - start) / 1000000.0}))

func _legend_repo_dir() -> String:
	return ProjectSettings.globalize_path("res://").simplify_path().path_join("..").path_join("..").simplify_path()

# --- Authoritative champion-upgrade catalog dump ---------------------------
#
# Enumerates every champion config's solo + pair upgrades from the shipped
# build (216 entries for build 27106769). Data only; no gameplay state is
# mutated and nothing is hand-edited. Regenerate with:
#   flock .local/oracle.lock bash tools/run-oracle.sh legend-upgrade-catalog-dump
#
# Writes data/legend-upgrade-catalog-dump.json (JSON array sorted by id) and
# data/legend-upgrade-catalog-dump.meta.json.
func _legend_upgrade_catalog_dump(args: PackedStringArray) -> void:
	Player.profile = PlayerProfile.new()
	for item in GameData.get_all_unlockable_content():
		_unlock_in_memory(item)
	var jobs := GameData.get_all_champion_jobs()
	jobs.sort_custom(func(a: GameChampionJob, b: GameChampionJob) -> bool: return a.id < b.id)
	var rows: Array = []
	var seen := {}
	for job: GameChampionJob in jobs:
		var config: ChampionConfig = GameData.CONFIG.champion_to_config_map.get(job)
		assert(config != null, "champion %s has no config" % job.id)
		for entry in [["solo", config.solo_upgrades], ["pair", config.pair_upgrades]]:
			for passive: GameChampionPassive in entry[1]:
				assert(passive != null and not passive.id.is_empty())
				assert(not seen.has(passive.id), "duplicate upgrade %s" % passive.id)
				seen[passive.id] = true
				rows.append(_upgrade_catalog_row(passive, job, entry[0]))
	rows.sort_custom(func(a, b): return a["id"] < b["id"])
	assert(rows.size() == 216, "expected 216 champion upgrades, found %d" % rows.size())
	var repo_dir := _legend_repo_dir()
	var output := repo_dir.path_join("data").path_join("legend-upgrade-catalog-dump.json")
	var meta_output := repo_dir.path_join("data").path_join("legend-upgrade-catalog-dump.meta.json")
	if args.size() > 1:
		output = args[1] if args[1].is_absolute_path() else repo_dir.path_join(args[1])
		meta_output = output.get_basename() + ".meta.json"
	DirAccess.make_dir_recursive_absolute(output.get_base_dir())
	var text := JSON.stringify(rows, "  ", true, true) + "\n"
	var file := FileAccess.open(output, FileAccess.WRITE)
	assert(file != null, "cannot write %s" % output)
	file.store_string(text)
	file.close()
	# Cross-check against the previously collected camp catalog (same build).
	var ids := rows.map(func(row): return row["id"])
	var catalog_path := repo_dir.path_join("data").path_join("legend-camp-catalog.json")
	var missing: Array = []
	var extra: Array = []
	if FileAccess.file_exists(catalog_path):
		var catalog: Variant = JSON.parse_string(FileAccess.get_file_as_string(catalog_path))
		if catalog is Dictionary:
			var known := {}
			for champion in catalog.get("champions", []):
				for upgrade_id in champion.get("upgrades", []):
					known[upgrade_id] = true
			for upgrade_id in known:
				if not seen.has(upgrade_id):
					missing.append(upgrade_id)
			for upgrade_id in ids:
				if not known.has(upgrade_id):
					extra.append(upgrade_id)
			missing.sort()
			extra.sort()
	var meta := {
		"schema": 1,
		"build": "27106769",
		"generated_by": "tools/oracle/probe.gd legend-upgrade-catalog-dump",
		"regeneration_command": "flock .local/oracle.lock bash tools/run-oracle.sh legend-upgrade-catalog-dump",
		"count": rows.size(),
		"ids_sha256": ", ".join(ids).sha256_text(),
		"dump_sha256": text.sha256_text(),
		"dump_bytes": text.to_utf8_buffer().size(),
		"catalog_cross_check": {"catalog": "data/legend-camp-catalog.json", "matched": missing.is_empty() and extra.is_empty(),
			"missing_from_dump": missing, "extra_in_dump": extra},
		"notes": [
			"templates[].value is the effective AbilityValueTemplate.value; the engine default is 1 when a .tres omits value.",
			"templates_detail[] carries the same effective value plus is_constant/is_contextual and type-specific flags.",
			"kind is solo|pair as listed by the champion config; owner is the config champion job.",
		],
	}
	var meta_text := JSON.stringify(meta, "  ", true, true) + "\n"
	var meta_file := FileAccess.open(meta_output, FileAccess.WRITE)
	assert(meta_file != null, "cannot write %s" % meta_output)
	meta_file.store_string(meta_text)
	meta_file.close()
	print("ASTRALS_UPGRADE_CATALOG ", JSON.stringify({"count": rows.size(), "path": output,
		"bytes": text.to_utf8_buffer().size(), "sha256": text.sha256_text(),
		"meta": meta_output, "catalog_matched": missing.is_empty() and extra.is_empty(),
		"missing": missing.size(), "extra": extra.size()}))

func _upgrade_catalog_row(passive: GameChampionPassive, job: GameChampionJob, kind: String) -> Dictionary:
	var templates := {}
	var details := {}
	var modifier_templates := {}
	for slot in ["damage_template_1", "damage_template_2", "health_template_1", "health_template_2",
			"modifier_template_1", "modifier_template_2", "resource_template_1", "resource_template_2"]:
		var template: AbilityValueTemplate = passive.get(slot)
		var detail: Variant = _upgrade_catalog_template(template)
		details[slot] = detail
		if detail == null:
			templates[slot] = null
		elif template is AbilityModifierChangeTemplate:
			templates[slot] = {"modifier": detail["modifier"], "value": detail["value"]}
			modifier_templates[slot] = detail["modifier"]
		elif template is AbilityResourceChangeTemplate:
			templates[slot] = {"resource": detail["resource"], "value": detail["value"]}
		else:
			templates[slot] = detail["value"]
	return {
		"id": passive.id,
		"name": passive.name,
		"description": passive.description,
		"owner": job.id,
		"champions": job.id,
		"kind": kind,
		"path": passive.resource_path,
		"logic_script": passive.logic_script.resource_path if passive.logic_script != null else "",
		"level_min": passive.level_min,
		"level_max": passive.level_max,
		"pair_champion_job": _camp_id(passive.pair_champion_job),
		"prerequisites": passive.prerequisites.map(func(item): return _camp_id(item)),
		"spells_to_remove_from_pool": passive.spells_to_remove_from_pool.map(func(item): return _camp_id(item)),
		"spells_to_add_to_pool": passive.spells_to_add_to_pool.map(func(item): return _camp_id(item)),
		"grants_added_spell": passive.grants_added_spell,
		"passive_to_replace": _camp_id(passive.passive_to_replace),
		"passive_replacement": _camp_id(passive.passive_replacement),
		"skill_replacement": _camp_id(passive.skill_replacement),
		"referenced_skill_1": _camp_id(passive.referenced_skill_1),
		"referenced_upgrade_1": _camp_id(passive.referenced_upgrade_1),
		"spell_1": _camp_id(passive.spell_1),
		"spell_2": _camp_id(passive.spell_2),
		"spell_3": _camp_id(passive.spell_3),
		"is_real": passive.is_real,
		"is_invisible": passive.is_invisible,
		"unlock_achievement": _camp_id(passive.unlock_achievement),
		"acquisition_line": passive.acquisition_line,
		"response_line": passive.response_line,
		"templates": templates,
		"modifier_templates": modifier_templates,
		"templates_detail": details,
	}

# AbilityValueTemplate.value defaults to 1 when a .tres sub-resource omits it,
# so the recorded value is always the effective value the original game reads.
func _upgrade_catalog_template(template: AbilityValueTemplate) -> Variant:
	if template == null:
		return null
	var row := {"value": template.value, "is_constant": template.is_constant, "is_contextual": template.is_contextual}
	if template is AbilityDamageTemplate:
		row["is_piercing"] = template.is_piercing
	elif template is AbilityHealthTemplate:
		row["is_execute_threshold"] = template.is_execute_threshold
		row["is_health_steal"] = template.is_health_steal
	elif template is AbilityModifierChangeTemplate:
		row["modifier"] = _camp_id(template.modifier_data)
	elif template is AbilityResourceChangeTemplate:
		row["resource"] = _camp_id(template.resource)
	return row

# --- Generic JSON scenario mode -------------------------------------------
#
#   flock .local/oracle.lock bash tools/run-oracle.sh legend-upgrade-scenario <scenario.json>
#
# The scenario file is written by the caller (batch agents); probe.gd stays
# oracle-owned. See .local/legend-upgrades/README.md for the full schema.
# Existing modes are untouched: every hook below is gated on scenario_mode.
var scenario_mode := false
var scenario_spec: Dictionary = {}
var scenario_battle_index := 0
var scenario_seed := 42
var scenario_record_types: Array[String] = []
var scenario_event_seq := 0
var scenario_track_heals := false
var scenario_heals: Array = []
var scenario_allow_scrolls := false
var scenario_allow_summons := false
var scenario_rec_responses := false
var scenario_rec_deaths := false
var scenario_rec_spell_cast := false
var scenario_minion_ids: Array = []

func _legend_upgrade_scenario(path: String) -> void:
	scenario_mode = true
	var resolved := path if path.is_absolute_path() else _legend_repo_dir().path_join(path)
	var text := FileAccess.get_file_as_string(resolved)
	assert(not text.is_empty(), "cannot read scenario %s" % resolved)
	var parsed: Variant = JSON.parse_string(text)
	assert(parsed is Dictionary, "scenario must be a JSON object: %s" % resolved)
	scenario_spec = parsed
	scenario_seed = int(scenario_spec.get("seed", 42))
	# Deterministic global RNG for camp offer shuffles before the battle starts.
	seed(scenario_seed)
	scenario_allow_scrolls = bool(scenario_spec.get("allow_scrolls", scenario_spec.get("scroll_actions", false)))
	var declared_spells: Variant = scenario_spec.get("spells", [])
	if declared_spells is Array and not (declared_spells as Array).is_empty():
		scenario_allow_scrolls = true
	var declared_summons: Variant = scenario_spec.get("summons", [])
	scenario_allow_summons = declared_summons is Array and not (declared_summons as Array).is_empty()
	assert(not SteamInit.is_steam_running and not SteamInit.is_steam_cloud_enabled)
	Player.profile = PlayerProfile.new()
	for content in GameData.get_all_unlockable_content():
		_unlock_in_memory(content)
	for job in GameData.get_all_enemy_jobs():
		_unlock_in_memory(job)
	var biomes: Array[GameBiome] = []
	for biome: GameBiome in GameData.WORLD.biomes:
		_unlock_in_memory(biome)
		if Player.has_unlocked(biome):
			biomes.append(biome)
	assert(biomes.size() == 6)
	var run := PlayerRunState.new()
	run.difficulty_index = int(scenario_spec.get("difficulty", 7))
	var difficulty := run.get_difficulty()
	var boss_indices: Array[int] = []
	for i in difficulty.boss_encounters.size():
		if difficulty.boss_encounters[i].spawn_structures.all(func(spawn: SpawnStructure) -> bool: return Player.has_unlocked(spawn.forced_job)):
			boss_indices.append(i)
	var common_jobs: Array[GameEnemyJob] = []
	var registered_jobs := GameData.get_common_enemy_jobs()
	for candidate in difficulty.common_enemy_jobs:
		for job in registered_jobs:
			if job.id == candidate.id:
				if Player.has_unlocked(job):
					common_jobs.append(job)
				break
	rng.global_seed = scenario_seed
	rng.world.seed = scenario_seed
	rng.battle.seed = scenario_seed
	rng.reward.seed = scenario_seed
	var initial_rng := rng.create_copy()
	run.rng = rng
	run.set_up_graphs_for_difficulty(biomes, boss_indices.duplicate())
	run.rng.copy_from(initial_rng)
	run.common_enemy_pool.clear()
	run.add_singles_to_common_enemy_pool_for_difficulty(common_jobs, initial_rng.create_copy())
	run.add_globals_to_common_enemy_pool_for_difficulty(common_jobs, initial_rng.create_copy())
	run.common_enemy_pool.assign(run.common_enemy_pool.filter(func(job: GameEnemyJob) -> bool: return job != null))
	var roster: Array[String] = []
	var raw_roster: Variant = scenario_spec.get("roster", ["templar", "acolyte", "gladiator"])
	for name in raw_roster:
		roster.append(str(name))
	assert(roster.size() == 3, "roster must have exactly 3 champion job names")
	var jobs: Array[GameChampionJob] = []
	for name in roster:
		var job := load("res://content/champions/%s/%s_job.tres" % [name, name]) as GameChampionJob
		assert(job != null, "unknown champion %s" % name)
		jobs.append(job)
	Player.run_state = run
	run.inventory = PlayerInventory.new()
	Player.profile.metrics[GameData.METRIC_BIOME_WINS.id] = 1
	var selector := GameState_SelectingTeamMembers.new()
	selector._set_team_members(jobs, int(scenario_spec.get("leader", 1)))
	selector.free()
	_scenario_apply_spells(run, scenario_spec.get("spells", []))
	if scenario_allow_summons:
		_scenario_apply_summons(run, scenario_spec.get("summons", []))
	var top_record: Dictionary = scenario_spec.get("record", {})
	if bool(top_record.get("spell_defs", false)):
		print("ASTRALS_UPGRADE_SPELL_DEFS ", JSON.stringify([scenario_seed, -1, -1, _scenario_spell_defs()]))
	_scenario_apply_equips(scenario_spec)
	if bool(top_record.get("scrolls", top_record.get("inventory", false))):
		print("ASTRALS_UPGRADE_SCROLLS ", JSON.stringify([scenario_seed, -1, -1, _scenario_scrolls()]))
	print("ASTRALS_UPGRADE_SCENARIO ", JSON.stringify([scenario_seed, roster, int(scenario_spec.get("leader", 1)),
		_scenario_equipped(), run.level_index + 1, run.exp_total]))
	var battles: Array = scenario_spec.get("battles", [])
	if battles.is_empty():
		battles = [scenario_spec]
	for index in battles.size():
		var battle_spec: Dictionary = battles[index]
		await _scenario_battle(run, battle_spec, index)
		_scenario_apply_camps(run, index)
	Player.run_state = null

# Offers search helper: prints the real level-N camp offer list for each seed
# without running a battle.
func _legend_upgrade_camp_offers(args: PackedStringArray) -> void:
	assert(args.size() >= 2)
	var level := int(args[1])
	var roster: Array[String] = []
	for name in args[2].split(",", false):
		roster.append(name)
	var seeds: Array[int] = []
	for value in args.slice(3):
		seeds.append(int(value))
	if seeds.is_empty():
		seeds = [42]
	Player.profile = PlayerProfile.new()
	for item in GameData.get_all_unlockable_content():
		_unlock_in_memory(item)
	for job in GameData.get_all_enemy_jobs():
		_unlock_in_memory(job)
	for seed_value in seeds:
		Player.profile.metrics[GameData.METRIC_BIOME_WINS.id] = 1
		var run := PlayerRunState.new()
		run.difficulty_index = 7
		run.rng = RNG.new()
		run.rng.reward.seed = seed_value
		run.inventory = PlayerInventory.new()
		for name in roster:
			var job := load("res://content/champions/%s/%s_job.tres" % [name, name]) as GameChampionJob
			run.inventory.team_members.append(PlayerTeamMember.create_from_job(job))
		Player.run_state = run
		var offers := Player.get_team_upgrades_at_level(level)
		print("ASTRALS_CAMP_OFFERS ", JSON.stringify([level, seed_value,
			offers.map(func(choice): return [choice.owner.id, choice.passive_data.id])]))
	Player.run_state = null

func _scenario_equipped() -> Array:
	var bag: PlayerInventory = inventory
	if bag == null and Player.run_state != null:
		bag = Player.run_state.inventory
	if bag == null:
		return []
	return bag.equipped_upgrades.map(func(upgrade): return [upgrade.owner.id, upgrade.passive_data.id])

func _scenario_apply_spells(run: PlayerRunState, raw_spells: Variant) -> void:
	for slot in raw_spells.size():
		var source := str(raw_spells[slot])
		var path := "res://content%s.tres" % source if source.begins_with("/") else "res://content/champions/%s.tres" % source
		var spell := load(path) as GameSpell
		assert(spell != null, "cannot load spell %s" % path)
		run.inventory.spells[slot] = PlayerSpell.create_from_data(spell)

# Optional scenario field:
#   "summons": [["tyrant", "SKILL_CLUSTER_BOMB"], [2, "SKILL_..."], ...]
# The owner is a roster job name (with or without the _JOB suffix) or an index.
func _scenario_apply_summons(run: PlayerRunState, raw_summons: Variant) -> void:
	if not (raw_summons is Array):
		return
	var applied: Array = []
	for entry in raw_summons:
		var pair: Array = entry
		assert(pair.size() == 2, "summons entry must be [owner, skill_id]")
		var member: PlayerTeamMember = null
		var owner: Variant = pair[0]
		if owner is int or owner is float:
			var index := int(owner)
			assert(index >= 0 and index < run.inventory.team_members.size(), "summon owner index %d out of range" % index)
			member = run.inventory.team_members[index]
		else:
			var owner_name := str(owner).to_lower()
			if not owner_name.ends_with("_job"):
				owner_name += "_job"
			for candidate in run.inventory.team_members:
				if candidate.job.id.to_lower() == owner_name:
					member = candidate
					break
		assert(member != null, "summon owner %s is not in the roster" % str(owner))
		var skill_id := str(pair[1])
		var skill: GameSkill = null
		for candidate in GameData.get_all_summon_skills():
			if candidate.id == skill_id:
				skill = candidate
				break
		assert(skill != null, "unknown summon skill %s" % skill_id)
		assert(skill.role_restriction == null or skill.role_restriction == member.job.role,
			"summon %s does not match %s role" % [skill_id, member.job.id])
		member.equipped_summon_skills.append(skill)
		applied.append([member.job.id, skill_id])
	if not applied.is_empty():
		print("ASTRALS_UPGRADE_SUMMONS ", JSON.stringify([applied]))

func _scenario_find_upgrade(upgrade_id: String) -> Array:
	for job in GameData.get_all_champion_jobs():
		var config: ChampionConfig = GameData.CONFIG.champion_to_config_map.get(job)
		if config == null:
			continue
		for passive: GameChampionPassive in config.solo_upgrades + config.pair_upgrades:
			if passive.id == upgrade_id:
				return [passive, job]
	assert(false, "unknown champion upgrade %s" % upgrade_id)
	return []

func _scenario_equip(upgrade_id: String) -> void:
	var found := _scenario_find_upgrade(upgrade_id)
	assert(found.size() == 2)
	var bag: PlayerInventory = Player.run_state.inventory
	bag.add_upgrade(found[0], found[1])
	if found[0].grants_added_spell and not found[0].spells_to_add_to_pool.is_empty() and bag.has_empty_spell_slot():
		bag.add_spell_from_data(found[0].spells_to_add_to_pool[0])
	print("ASTRALS_UPGRADE_EQUIP ", JSON.stringify([upgrade_id, found[1].id, _scenario_equipped()]))

# Mirrors BattleState_ViewingVictory._show_level_up + _claim_upgrade: offers
# come from the original level pool, every offer is rotated out, and the pick
# goes through PlayerInventory.add_upgrade.
func _scenario_camp_pick(level: int, upgrade_ids: Array) -> void:
	var bag: PlayerInventory = Player.run_state.inventory
	var offers := Player.get_team_upgrades_at_level(level)
	var offered: Array = []
	for choice in offers:
		bag.rotate_out_upgrade(choice)
		offered.append([choice.owner.id, choice.passive_data.id])
	print("ASTRALS_UPGRADE_CAMP ", JSON.stringify([level, offered, upgrade_ids]))
	for upgrade_id in upgrade_ids:
		var chosen: PlayerTeamMemberUpgrade = null
		for choice in offers:
			if choice.passive_data.id == str(upgrade_id):
				chosen = choice
				break
		assert(chosen != null, "upgrade %s is not offered at camp level %d: %s" % [upgrade_id, level, offered])
		bag.add_upgrade(chosen.passive_data, chosen.owner)
		if chosen.passive_data.grants_added_spell and not chosen.passive_data.spells_to_add_to_pool.is_empty() and bag.has_empty_spell_slot():
			bag.add_spell_from_data(chosen.passive_data.spells_to_add_to_pool[0])
	print("ASTRALS_UPGRADE_EQUIP ", JSON.stringify([upgrade_ids, "camp", _scenario_equipped()]))

func _scenario_apply_equips(spec: Dictionary) -> void:
	if spec.has("equip"):
		for upgrade_id in spec["equip"]:
			_scenario_equip(str(upgrade_id))
	if spec.has("camp_pick"):
		var pick: Dictionary = spec["camp_pick"]
		_scenario_camp_pick(int(pick.get("level", 1)), pick.get("ids", []))

func _scenario_apply_camps(run: PlayerRunState, after_battle: int) -> void:
	var camps: Array = scenario_spec.get("camps", [])
	for camp in camps:
		var entry: Dictionary = camp
		if int(entry.get("after_battle", -1)) != after_battle:
			continue
		_scenario_camp_pick(int(entry.get("level", run.level_index + 1)), entry.get("ids", []))

func _scenario_battle(run: PlayerRunState, spec: Dictionary, index: int) -> void:
	scenario_battle_index = index
	var region := int(spec.get("region", scenario_spec.get("region", 0)))
	var encounter := int(spec.get("encounter", scenario_spec.get("encounter", 0)))
	run.graph_index = region
	for r in range(region + 1):
		var completed: int = run.graphs[r].nodes.size() if r < region else encounter
		for n in range(completed):
			run.graphs[r].nodes[n].is_completed = true
	var graph := run.current_graph
	assert(graph != null, "no graph for region %d" % region)
	var node: PlayerGraphNode = graph.get_current_node()
	assert(node != null, "no encounter at region %d encounter %d" % [region, encounter])
	var scenarios := GameData.WORLD.scenario_set
	var scenario: GameScenario = scenarios.list[node.scenario_index]
	var battle_seed := int(spec.get("battle_seed", scenario_seed))
	rng.battle.seed = battle_seed
	var probe := _legend_first_battle(run, graph.biome, scenario, region, [], false, run.inventory)
	for player_spell in run.inventory.spells:
		if player_spell != null:
			probe.factory.create_spell_instance(player_spell)
	probe.battle.graph = graph
	var enemies: Array = []
	for spawn in run.get_spawn_events(probe.map_controller, scenario, run.get_astral_spawn_jobs()):
		var enemy := probe.factory.create_enemy(spawn.enemy_job, spawn.spawn_tile.coordinates)
		# Same bookkeeping as BattleState_EnemiesSpawning: upgrades such as
		# CELESTIAL_BEACON compare an Astral's index against this setup count.
		probe.battle.parameters.enemies[enemy.coordinates] = enemy.job
		enemies.append([enemy.job.id, _coord(enemy.coordinates), enemy.current_health])
	print("ASTRALS_START ", JSON.stringify([scenario_seed, index, region, encounter, node.scenario_index,
		graph.biome.id, enemies, _scenario_equipped()]))
	await _scenario_run_battle(run, probe, spec, index)
	var victory := probe.battle.is_victory()
	var action_count := probe.battle.result.action_count
	var status_code := 0
	if victory:
		status_code = 1
	elif not probe.battle.is_running():
		status_code = 2
	var end_result: PlayerBattleResult = probe.battle.result.create_copy()
	var claimed_gain := 0
	if victory:
		# Mirror GameState_FightingBattle.gd: the original appends every living
		# champion's index (in get_champions(true) order) before the result is
		# claimed, which is where survivor XP comes from.
		var champions: Array[Unit] = probe.units.get_champions(true)
		for i in champions.size():
			if champions[i].is_alive:
				probe.battle.result.survivor_indices.append(i)
		end_result = probe.battle.result.create_copy()
		run.unclaimed_battle_result = end_result
		claimed_gain = run.get_unclaimed_xp_gain()
		run.claim_battle_result()
		node.is_completed = true
		if graph.get_current_node() == null:
			run.complete_current_graph()
	print("ASTRALS_BATTLE_END ", JSON.stringify([index, status_code,
		action_count, run.exp_total, run.level_index + 1, _scenario_equipped()]))
	var end_record: Dictionary = spec.get("record", scenario_spec.get("record", {}))
	if bool(end_record.get("battle_end_xp", end_record.get("battle_end_components", false))):
		print("ASTRALS_BATTLE_END_XP ", JSON.stringify([index, status_code,
			end_result.get_astral_exp(), end_result.get_minion_exp(), end_result.total_overkill,
			end_result.extra_exp, end_result.get_pre_end_of_battle_exp(),
			end_result.get_survivor_exp(), end_result.get_efficiency_exp(), end_result.get_post_battle_exp(),
			claimed_gain, run.exp_total, run.level_index + 1,
			end_result.survivor_indices,
			end_result.astrals_killed.map(func(job): return job.id),
			end_result.minions_killed.map(func(job): return job.id),
			_scenario_scrolls(), _scenario_equipped()]))
	context = probe
	probe._parent.free()
	context = null

func _scenario_run_battle(run: PlayerRunState, probe: EngineContext, spec: Dictionary, index: int) -> void:
	context = probe
	legend_replay = true
	inventory = probe.battle.inventory
	actors.assign(probe.units.get_champions())
	actors.append_array(probe.units.get_astrals())
	var battle_seed := int(spec.get("battle_seed", scenario_seed))
	seed_global_for_legend_replay(battle_seed)
	var wave_size := run.get_minion_spawn_count_for_battle()
	waves = wave_size > 0
	if spec.has("waves"):
		waves = bool(spec["waves"])
	for i in wave_size:
		probe.battle.parameters.minion_jobs.append(run.current_graph.biome.minion_job)
	var record: Dictionary = spec.get("record", scenario_spec.get("record", {}))
	var rec := {
		"frames": bool(record.get("frames", true)),
		"state": bool(record.get("upgrade_state", true)),
		"detail": bool(record.get("detail_units", false)),
		"turn_start": bool(record.get("turn_start", false)),
		"scrolls": bool(record.get("scrolls", record.get("inventory", false))),
		"summons": bool(record.get("summons", false)),
		"spell_defs": bool(record.get("spell_defs", false)),
		"unit_modifiers": bool(record.get("unit_modifiers", false)),
		"moved": bool(record.get("moved", false)),
		"minion_wave": bool(record.get("minion_wave", false)),
	}
	scenario_rec_responses = bool(record.get("responses", false))
	scenario_rec_deaths = bool(record.get("deaths", false))
	scenario_rec_spell_cast = bool(record.get("spell_cast", false))
	scenario_record_types = []
	for value in record.get("events", []):
		scenario_record_types.append(str(value))
	scenario_event_seq = 0
	scenario_heals = []
	scenario_track_heals = bool(rec["turn_start"])
	scenario_minion_ids = []
	probe.event_bus.event_sent_for_response.connect(_scenario_event)
	probe.battle.start(inventory)
	if bool(spec.get("battle_start", false)):
		await probe.event_bus.process_event_responses(Event.BattleStart.new())
	probe.battle.turn_number = 1
	var turn_start := Event.TurnStart.new()
	await probe.event_bus.process_event_responses(Event.PreMinionSpawn.new().triggered_by(turn_start))
	if waves:
		await BattleActions.spawn_minion_wave(probe, null, turn_start)
	await _scenario_apply_presets(probe, spec)
	if bool(spec.get("recalc_before_turn_start", false)):
		probe.event_bus.recalculate_all_stats(inventory.spells)
	if bool(rec["turn_start"]):
		print("ASTRALS_UPGRADE_PRESTART ", JSON.stringify([scenario_seed, index, _scenario_equipped(),
			_scenario_units(), _scenario_champion_health()]))
	var health_before := _scenario_champion_health()
	await probe.battle.start_current_turn(turn_start, probe.map_controller)
	scenario_track_heals = false
	if bool(rec["turn_start"]):
		print("ASTRALS_UPGRADE_TURNSTART ", JSON.stringify([scenario_seed, index, health_before,
			_scenario_champion_health(), scenario_heals]))
	if bool(rec["frames"]):
		print("ASTRALS_FRAME ", JSON.stringify([scenario_seed, -1, [], null, _state(), _minions(),
			_blocked_tiles(), probe.map_controller.map_data.get_all_obstacle_tile_data().size()]))
	_scenario_record(-1, rec)
	_scenario_minion_wave(-1, rec)
	if bool(record.get("tiles", false)):
		var all_tiles: Array = probe.map_controller.get_all_tiles()
		print("ASTRALS_TILES ", JSON.stringify([scenario_seed, index, all_tiles.map(func(tile): return _coord(tile.coordinates))]))
	var actions: Array = spec.get("actions", scenario_spec.get("actions", []))
	var action_limit := 256
	if actions.is_empty():
		action_limit = int(spec.get("max_actions", scenario_spec.get("max_actions", 256)))
	var policy := battle_seed & 0xffffffff
	for i in (action_limit if actions.is_empty() else actions.size()):
		if not probe.battle.is_running():
			break
		var legal := _legal()
		policy = (policy * 1664525 + 1013904223) & 0xffffffff
		var action: int = legal[policy % legal.size()] if actions.is_empty() else int(actions[i])
		if bool(spec.get("adaptive", scenario_spec.get("adaptive", false))) and not legal.has(action):
			action = _adapt_action(action, legal)
		assert(legal.has(action), "action %s outside %s at frame %d" % [action, legal, i])
		if bool(record.get("impact", false)):
			_scenario_print_impact(action)
		var positions_before: Array = actors.map(func(unit): return unit.coordinates)
		var summon_before := _scenario_summon_slot(action)
		await _step(action)
		if bool(rec["summons"]):
			_scenario_summon_use(i, action, summon_before)
		if bool(rec["moved"]):
			var moved: Array = []
			for unit_index in actors.size():
				if actors[unit_index].coordinates != positions_before[unit_index]:
					moved.append([actors[unit_index].job.id, _coord(positions_before[unit_index]),
						_coord(actors[unit_index].coordinates)])
			if not moved.is_empty():
				print("ASTRALS_UPGRADE_MOVED ", JSON.stringify([scenario_seed, index, i, moved]))
		if bool(rec["frames"]):
			print("ASTRALS_FRAME ", JSON.stringify([scenario_seed, i, legal, action, _state(), _minions(), _blocked_tiles()]))
		_scenario_record(i, rec)
		_scenario_minion_wave(i, rec)
	probe.event_bus.event_sent_for_response.disconnect(_scenario_event)

func _scenario_print_impact(action: int) -> void:
	if action <= 0 or action >= 216:
		return
	var tiles: Array = context.map_controller.get_all_tiles()
	var target_index := action - 1
	@warning_ignore("integer_division")
	var actor_index: int = target_index / tiles.size()
	if actor_index >= actors.size():
		return
	var unit := actors[actor_index] as UnitChampion
	if unit == null or unit.skill == null:
		return
	var tile: MapTile = tiles[target_index % tiles.size()]
	var skill := unit.skill as Skill_Player
	skill.reset_targeting_state()
	skill.update_movement(tile)
	if skill.movement_event == null:
		return
	skill.update_impacts(tile)
	skill._execute_setup()
	print("ASTRALS_IMPACT ", JSON.stringify([action, actor_index,
		_coord(skill.movement_event.from_tile.coordinates), _coord(skill.movement_event.to_tile.coordinates),
		skill.movement_event.path.map(func(tile_in_path): return _coord(tile_in_path.coordinates)),
		skill.impacted_units.map(func(target): return [target.job.id, _coord(target.coordinates),
			target.current_health, skill._get_damage_value_for_target(target)])]))

func _scenario_record(frame: int, rec: Dictionary) -> void:
	if bool(rec["scrolls"]):
		print("ASTRALS_UPGRADE_SCROLLS ", JSON.stringify([scenario_seed, scenario_battle_index, frame, _scenario_scrolls()]))
	if bool(rec["summons"]):
		print("ASTRALS_UPGRADE_SUMMON_STATE ", JSON.stringify([scenario_battle_index, frame, _scenario_summons_state()]))
	if bool(rec["spell_defs"]):
		print("ASTRALS_UPGRADE_SPELL_DEFS ", JSON.stringify([scenario_battle_index, frame, _scenario_spell_defs()]))
	if bool(rec["unit_modifiers"]):
		print("ASTRALS_UPGRADE_UNIT_MODIFIERS ", JSON.stringify([scenario_battle_index, frame, _scenario_unit_modifiers()]))
	if bool(rec["state"]):
		print("ASTRALS_UPGRADE_STATE ", JSON.stringify([scenario_seed, scenario_battle_index, frame,
			_scenario_equipped(), _scenario_units()]))
	if bool(rec["detail"]):
		print("ASTRALS_DETAIL_UNITS ", JSON.stringify([scenario_seed, scenario_battle_index, frame, _detail_units()]))

func _scenario_units() -> Array:
	var rows: Array = []
	for unit in actors:
		var modifiers: Array = []
		for modifier in unit.modifiers.get_all_instances():
			if modifier.value != 0:
				modifiers.append([modifier.data.id, modifier.value])
		modifiers.sort_custom(func(a, b): return a[0] < b[0])
		var skill_id := ""
		var used := 0
		var damage_1: Variant = null
		var damage_2: Variant = null
		var health_1: Variant = null
		var health_2: Variant = null
		if unit.skill != null:
			skill_id = unit.skill.data.id
			used = int(unit.skill.has_been_used_this_turn)
			damage_1 = unit.skill.damage_template_1.value if unit.skill.damage_template_1 != null else null
			damage_2 = unit.skill.damage_template_2.value if unit.skill.damage_template_2 != null else null
			health_1 = unit.skill.health_template_1.value if unit.skill.health_template_1 != null else null
			health_2 = unit.skill.health_template_2.value if unit.skill.health_template_2 != null else null
		rows.append([unit.job.id, unit.coordinates.x, unit.coordinates.y, unit.current_health, unit.max_health,
			unit.move_range_clamped, skill_id, used, damage_1, damage_2, health_1, health_2, modifiers,
			unit.status, unit.passives.map(func(passive): return passive.data.id)])
	return rows

func _scenario_scrolls() -> Array:
	var slots: Array = []
	var bag: PlayerInventory = inventory
	if bag == null and Player.run_state != null:
		bag = Player.run_state.inventory
	if bag == null:
		return slots
	for player_spell in bag.spells:
		if player_spell != null and player_spell.spell_data != null:
			slots.append(player_spell.spell_data.id)
		else:
			slots.append(null)
	return slots

func _scenario_summons_state() -> Array:
	var rows: Array = []
	for unit in actors:
		var champion := unit as UnitChampion
		if champion == null:
			continue
		var slots: Array = []
		for slot in champion.summon_skills.size():
			var skill := champion.summon_skills[slot]
			if skill == null or skill.data == null:
				slots.append(["", slot, 0, 0, 0])
			else:
				slots.append([skill.data.id, slot, int(skill.has_been_used_this_turn),
					int(not skill.can_be_used()), int(skill.is_repeatable)])
		rows.append([unit.job.id, slots])
	return rows

func _scenario_summon_slot(action: int) -> Dictionary:
	if action < 220:
		return {}
	var tiles: Array = context.map_controller.get_all_tiles()
	var target_index := action - 220
	@warning_ignore("integer_division")
	var skill_index: int = target_index / tiles.size()
	@warning_ignore("integer_division")
	var actor_index: int = skill_index / 4
	var slot: int = skill_index % 4
	if actor_index >= actors.size():
		return {}
	var champion := actors[actor_index] as UnitChampion
	if champion == null:
		return {}
	var before := ""
	if slot < champion.summon_skills.size() and champion.summon_skills[slot] != null and champion.summon_skills[slot].data != null:
		before = champion.summon_skills[slot].data.id
	return {"actor": actor_index, "slot": slot, "before": before, "count": champion.summon_skills.size()}

func _scenario_summon_use(frame: int, action: int, before: Dictionary) -> void:
	if before.is_empty():
		return
	var champion := actors[int(before["actor"])] as UnitChampion
	var after := ""
	var count := 0
	if champion != null:
		count = champion.summon_skills.size()
		var slot := int(before["slot"])
		if slot < count and champion.summon_skills[slot] != null and champion.summon_skills[slot].data != null:
			after = champion.summon_skills[slot].data.id
	print("ASTRALS_UPGRADE_SUMMON_USE ", JSON.stringify([scenario_seed, scenario_battle_index, frame, action,
		int(before["actor"]), int(before["slot"]), str(before["before"]), after, int(before["count"]), count]))

func _scenario_ability_row(ability, kind: String) -> Array:
	var ability_id := ""
	var power: Variant = null
	if ability is Ability:
		ability_id = ability.data.id if ability.data != null else ""
		power = ability.data.get("power_level") if ability.data != null else null
	else:
		ability_id = ability.id
		power = ability.get("power_level")
	var d1: AbilityValueTemplate = ability.damage_template_1
	var d2: AbilityValueTemplate = ability.damage_template_2
	var h1: AbilityValueTemplate = ability.health_template_1
	var h2: AbilityValueTemplate = ability.health_template_2
	var m1: AbilityValueTemplate = ability.modifier_template_1
	var m2: AbilityValueTemplate = ability.modifier_template_2
	var r1: AbilityValueTemplate = ability.resource_template_1
	var r2: AbilityValueTemplate = ability.resource_template_2
	return [kind, ability_id, power,
		d1.value if d1 != null else null, int(d1.is_contextual) if d1 != null else null,
		d2.value if d2 != null else null, int(d2.is_contextual) if d2 != null else null,
		h1.value if h1 != null else null, int(h1.is_contextual) if h1 != null else null,
		h2.value if h2 != null else null,
		m1.value if m1 != null else null, _camp_id(m1.get("modifier_data")) if m1 != null else null,
		int(m1.is_contextual) if m1 != null else null,
		m2.value if m2 != null else null,
		r1.value if r1 != null else null, _camp_id(r1.get("resource")) if r1 != null else null,
		int(r1.is_contextual) if r1 != null else null,
		r2.value if r2 != null else null]

func _scenario_spell_defs() -> Array:
	var rows: Array = []
	var bag: PlayerInventory = inventory
	if bag == null and Player.run_state != null:
		bag = Player.run_state.inventory
	if bag != null:
		for slot in bag.spells.size():
			var player_spell := bag.spells[slot]
			if player_spell == null or player_spell.spell_data == null:
				continue
			if player_spell.spell_instance != null:
				var instance_row := _scenario_ability_row(player_spell.spell_instance, "spell_instance")
				instance_row.append(slot)
				rows.append(instance_row)
			else:
				var data_row := _scenario_ability_row(player_spell.spell_data, "spell_data")
				data_row.append(slot)
				rows.append(data_row)
	for unit in actors:
		if unit.skill != null and unit.skill.data != null:
			rows.append(_scenario_ability_row(unit.skill, "skill_instance"))
	return rows

func _scenario_unit_modifiers() -> Array:
	var rows: Array = []
	var tiles: Array = context.map_controller.get_all_tiles()
	for unit in context.units.get_all_units():
		var modifiers: Array = []
		for modifier in unit.modifiers.get_all_instances():
			modifiers.append([modifier.data.id, modifier.value])
		modifiers.sort_custom(func(a, b): return a[0] < b[0])
		rows.append([unit.job.id, tiles.find(context.map_controller.get_unit_tile(unit)),
			unit.max_health, int(unit.is_minion), unit.current_health, modifiers])
	return rows

func _scenario_minion_wave(frame: int, rec: Dictionary) -> void:
	if not bool(rec.get("minion_wave", false)):
		return
	var ids: Array = []
	for minion in context.units.get_minions():
		ids.append(minion.job.id)
	if ids == scenario_minion_ids:
		return
	scenario_minion_ids = ids.duplicate()
	print("ASTRALS_MINION_WAVE ", JSON.stringify([scenario_seed, scenario_battle_index, frame, ids.size(), ids]))

func _scenario_champion_health() -> Array:
	var rows: Array = []
	for champion in context.units.get_champions(true):
		rows.append([champion.job.id, champion.current_health, champion.max_health])
	rows.sort_custom(func(a, b): return a[0] < b[0])
	return rows

func _scenario_apply_presets(probe: EngineContext, spec: Dictionary) -> void:
	var presets: Array = spec.get("presets", scenario_spec.get("presets", []))
	for preset in presets:
		var entry: Dictionary = preset
		var targets := _scenario_targets(probe, str(entry.get("target", "all_champions")))
		assert(not targets.is_empty(), "preset target %s matched no unit" % entry.get("target"))
		var kills: Array[Event.Death] = []
		for unit in targets:
			var kill := bool(entry.get("dead", false))
			if entry.has("hp"):
				var hp := int(entry["hp"])
				if hp <= 0:
					kill = true
				else:
					unit.current_health = clampi(hp, 1, unit.max_health)
			if kill:
				kills.append(Event.Death.new(unit, 0))
				continue
			if entry.has("max_health"):
				unit.max_health = int(entry["max_health"])
			if entry.has("modifiers"):
				var values: Dictionary = entry["modifiers"]
				for modifier_id in values:
					var modifier_data := _scenario_modifier(str(modifier_id))
					assert(modifier_data != null, "unknown modifier %s" % modifier_id)
					var instance: Modifier = unit.modifiers.get_instance(modifier_data)
					assert(instance != null, "modifier %s has no instance" % modifier_id)
					instance.value = int(values[modifier_id])
		if not kills.is_empty():
			await probe.command.kill_units(kills)
		if bool(entry.get("recalc", false)):
			probe.event_bus.recalculate_all_stats(probe.battle.inventory.spells)

func _scenario_targets(probe: EngineContext, target: String) -> Array:
	var result: Array = []
	if target == "all_champions":
		result.assign(probe.units.get_champions())
	elif target == "all_astrals":
		result.assign(probe.units.get_astrals())
	elif target == "all_units":
		result.assign(probe.units.get_all_units())
	elif target.begins_with("champion:"):
		result.append(probe.units.get_champions()[int(target.get_slice(":", 1))])
	elif target.begins_with("enemy:"):
		result.append(probe.units.get_astrals()[int(target.get_slice(":", 1))])
	elif target.begins_with("minion:"):
		result.append(probe.units.get_minions()[int(target.get_slice(":", 1))])
	else:
		for unit in probe.units.get_all_units():
			if unit.job.id == target:
				result.append(unit)
	return result

func _scenario_modifier(modifier_id: String) -> GameModifier:
	for modifier in GameData.get_all_modifiers():
		if modifier.id == modifier_id:
			return modifier
	return null

func _scenario_event(event: Event) -> void:
	var type := event.get_type_name()
	var parent_type := event.previous_event.get_type_name() if event.previous_event != null else ""
	if scenario_rec_responses:
		if event is Event.PassiveResponse:
			var passive_id := ""
			if event.passive != null and event.passive.data != null:
				passive_id = event.passive.data.id
			print("ASTRALS_RESPONSE ", JSON.stringify([scenario_battle_index, scenario_event_seq, "response",
				passive_id, passive_id, event.actor.job.id if event.actor != null else "", "", parent_type, 0]))
		elif event is Event.ModifierChange:
			var responder := ""
			if event.previous_event is Event.PassiveResponse and event.previous_event.passive != null and event.previous_event.passive.data != null:
				responder = event.previous_event.passive.data.id
			print("ASTRALS_RESPONSE ", JSON.stringify([scenario_battle_index, scenario_event_seq, "modifier",
				event.modifier_data.id if event.modifier_data != null else "", responder, "",
				event.target.job.id if event.target != null else "", parent_type, event.change]))
	if scenario_rec_deaths and event is Event.Death:
		var death_tile := -1
		var death_hp := 0
		var death_max := 0
		var death_minion := 0
		if event.unit != null:
			death_tile = context.map_controller.get_all_tiles().find(context.map_controller.get_unit_tile(event.unit))
			death_hp = event.unit.current_health
			death_max = event.unit.max_health
			death_minion = int(event.unit.is_minion)
		print("ASTRALS_DEATH ", JSON.stringify([scenario_battle_index, scenario_event_seq,
			event.unit.job.id if event.unit != null else "", death_tile, event.overkill_amount,
			death_hp, death_max, death_minion, parent_type]))
	if scenario_rec_spell_cast and event is Event.SpellCast:
		var cast_id := ""
		var cast_power: Variant = null
		if event.spell != null and event.spell.data != null:
			cast_id = event.spell.data.id
			cast_power = event.spell.data.power_level
		print("ASTRALS_SPELL_CAST ", JSON.stringify([scenario_battle_index, scenario_event_seq,
			cast_id, cast_power, parent_type, _scenario_scrolls()]))
	var target: Unit = null
	var amount := 0
	var extra := ""
	if event is Event.Damage:
		target = event.target
		amount = event.amount
		extra = event.source_unit.job.id if event.source_unit != null else ""
	elif event is Event.Heal:
		target = event.target
		amount = event.amount
		if scenario_track_heals and target != null:
			scenario_heals.append([target.job.id, amount, event.overheal_amount, target.current_health])
	elif event is Event.UnitExecution:
		target = event.target
		amount = event.overkill_amount
		extra = event.source_unit.job.id if event.source_unit != null else ""
	elif event is Event.EnemySpawn:
		var spawned: Unit = event.enemy_spawned
		if spawned != null:
			target = spawned
			amount = spawned.current_health
		extra = event.enemy_job.id if event.enemy_job != null else ""
	elif event is Event.Death:
		target = event.unit
		amount = event.overkill_amount
	elif event is Event.HealthSteal:
		target = event.target
		amount = event.amount
		extra = event.stealer.job.id if event.stealer != null else ""
	elif event is Event.ModifierChange:
		target = event.target
		amount = event.change
		extra = event.modifier_data.id if event.modifier_data != null else ""
	if not scenario_record_types.is_empty():
		var short_type := type.get_slice(".", 1)
		if scenario_record_types.has(short_type) or scenario_record_types.has(type):
			var tile := -1
			var hp := -1
			if target != null:
				hp = target.current_health
				tile = context.map_controller.get_all_tiles().find(context.map_controller.get_unit_tile(target))
			print("ASTRALS_EVENT ", JSON.stringify([scenario_battle_index, scenario_event_seq, type,
				target.job.id if target != null else "", tile, amount, hp, extra]))
	scenario_event_seq += 1
