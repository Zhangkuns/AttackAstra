extends CanvasLayer
## TutorOverlay: the `CanvasLayer` above the board.
##
## Contract section 3, first bullet: "Anchors: unit tokens, target tiles, camp
## cards, draft cards. Draw in a `CanvasLayer` above the board, never inside board
## control nodes, so layout code is untouched."
##
## What "read-only" means concretely here. This class may:
##   * find the live battle objects through documented scene structure
##     (`BattleScene.engine`, `BattleEngine.map_controller` / `.map` /
##     `.unit_set` / `.hud`),
##   * call read-only getters on them (`map_controller.get_world_position`,
##     `map_controller.get_tile`, `unit.coordinates`, `unit.world_position_center`),
##   * read `Battle.turn_number`.
## It may not write any property, call any mutator, add/remove a child of theirs,
## or reorder anything. There is no `set_*` call in this file that targets a game
## node. Anchoring is therefore purely additive: with the overlay freed, the game
## is bit-identical.
##
## Fallback for headless/tests: `set_anchor_provider` accepts a callable that
## returns the same shape as `_collect_anchors` without any game at all, which is
## what the smoke test uses.

const Style := preload("res://src/overlay/TutorStyle.gd")
const Geometry := preload("res://src/overlay/TutorGeometry.gd")
const TutorMarks := preload("res://src/overlay/TutorMarks.gd")
const TutorLabels := preload("res://src/overlay/TutorLabels.gd")
const TutorStrip := preload("res://src/overlay/TutorStrip.gd")
const TutorActions := preload("res://src/overlay/TutorActions.gd")
const TutorLabel := preload("res://src/TutorLabel.gd")

## Above the game's HUD. The recovered HUD is a CanvasLayer with no explicit
## layer set (default 1), and the game's own overlays/cinematics sit in the
## single digits, so 100 keeps the tutor on top without touching their values.
const LAYER_INDEX := 100

## Anchors are re-resolved this often while the battle screen is up. Cheap: it
## reads a handful of vectors.
const POLL_INTERVAL := 0.1

var _root: Control = null
var _marks: Control = null
var _labels: Control = null
var _strip: PanelContainer = null

var _tutor: Node = null
var _locale: RefCounted = null
var _actions: RefCounted = null

var _overlay_visible: bool = true
var _strip_visible: bool = true
var _anchor_provider: Callable = Callable()
var _last_poll_ms: int = 0
var _current_anchors: Dictionary = {}

## The response this overlay last rendered. Kept so a locale change can repaint
## the existing picture instead of waiting for the next decision -- otherwise
## switching language would leave the previous language's text on screen until the
## player happens to move again.
var _last_presented: Dictionary = {}

## Diagnostics for the smoke test and for a user report.
var marks_drawn: int = 0
var labels_drawn: int = 0


func _ready() -> void:
	layer = LAYER_INDEX
	name = "AstraTutorOverlay"
	process_mode = Node.PROCESS_MODE_ALWAYS
	_actions = TutorActions.new()
	_actions.install_defaults()
	_build()


func _build() -> void:
	_root = Control.new()
	_root.name = "Root"
	_root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_root.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(_root)

	_marks = TutorMarks.new()
	_marks.name = "Marks"
	_root.add_child(_marks)

	_labels = TutorLabels.new()
	_labels.name = "Labels"
	_root.add_child(_labels)

	_strip = TutorStrip.new()
	_strip.name = "Strip"
	_root.add_child(_strip)

	_strip.visible = _strip_visible
	_root.visible = _overlay_visible


## Bind to the autoload. Kept explicit rather than reached for by name so the
## overlay also works when mounted under a different autoload name.
func bind(tutor: Node) -> void:
	_tutor = tutor
	if tutor == null:
		return
	_locale = tutor.get_locale()
	_strip.bind_locale(_locale)
	if not tutor.decision_ready.is_connected(_on_decision_ready):
		tutor.decision_ready.connect(_on_decision_ready)
	if not tutor.locale_changed.is_connected(_on_locale_changed):
		tutor.locale_changed.connect(_on_locale_changed)
	if not tutor.mode_changed.is_connected(_on_mode_changed):
		tutor.mode_changed.connect(_on_mode_changed)


## Test/CI hook: replace game introspection with a fixed set of anchors.
## Shape: {"units": Array[{center: Vector2, label: Vector2}],
##         "tiles": Dictionary[Vector2i, Vector2],
##         "cards": Array[{center: Vector2}]}
func set_anchor_provider(provider: Callable) -> void:
	_anchor_provider = provider


func _process(_delta: float) -> void:
	var now: int = Time.get_ticks_msec()
	if now - _last_poll_ms < int(POLL_INTERVAL * 1000.0):
		return
	_last_poll_ms = now
	_current_anchors = _collect_anchors()


func _unhandled_input(event: InputEvent) -> void:
	if _actions == null:
		return
	if _actions.is_action_event(event, TutorActions.TOGGLE_OVERLAY):
		toggle_overlay()
		get_viewport().set_input_as_handled()
	elif _actions.is_action_event(event, TutorActions.TOGGLE_STRIP):
		toggle_strip()
		get_viewport().set_input_as_handled()
	elif _actions.is_action_event(event, TutorActions.CYCLE_MODE):
		_cycle_mode()
		get_viewport().set_input_as_handled()
	elif _actions.is_action_event(event, TutorActions.RUN_COACH):
		_run_coach()
		get_viewport().set_input_as_handled()


## --- public toggles ----------------------------------------------------------

func toggle_overlay() -> void:
	_overlay_visible = not _overlay_visible
	_root.visible = _overlay_visible


func set_overlay_visible(value: bool) -> void:
	_overlay_visible = value
	if _root != null:
		_root.visible = value


func toggle_strip() -> void:
	_strip_visible = not _strip_visible
	_strip.visible = _strip_visible


func set_strip_visible(value: bool) -> void:
	_strip_visible = value
	if _strip != null:
		_strip.visible = value


func is_overlay_visible() -> bool:
	return _overlay_visible


func is_strip_visible() -> bool:
	return _strip_visible


func _cycle_mode() -> void:
	if _tutor != null:
		_tutor.cycle_mode()


func _run_coach() -> void:
	if _tutor == null:
		return
	# F7 means "run Coach on the decision I am looking at". `AstraTutor` keeps the
	# inputs of the last request precisely so this can re-run the *same* position;
	# building a fresh request here from stale or partial state would report a result
	# for a board that has already moved on. If there is no decision yet there is
	# nothing to coach.
	if not _tutor.has_decision():
		return
	# `set_mode` already reruns the last decision when the mode actually changes
	# (`AstraTutor.set_mode` -> `rerun_as_coach`), so calling `rerun_as_coach` here
	# unconditionally searched the same board twice and printed two identical Coach
	# lines per keypress. Switching first and only rerunning when the mode did *not*
	# change keeps one keypress = one search.
	var was_coach: bool = str(_tutor.get("mode")) == "coach"
	_tutor.set_mode("coach")
	if was_coach:
		_tutor.rerun_as_coach()


## --- drawing ----------------------------------------------------------------

func _on_decision_ready(result: Dictionary) -> void:
	present(result)


## Convert a validated response into rings, arrows and labels. Split out from the
## signal so the smoke test can drive it directly with a synthetic response.
func present(result: Dictionary) -> void:
	if result.is_empty() or _marks == null:
		return
	_last_presented = result
	var anchors: Dictionary = _current_anchors
	if anchors.is_empty():
		anchors = _collect_anchors()
	var rings: Array[Dictionary] = []
	var arrows: Array[Dictionary] = []
	var entries: Array[Dictionary] = []
	var actions: Array = result.get("actions", [])
	var best_center := Vector2.ZERO
	var best_rank := 0
	for entry: Dictionary in actions:
		var rank: int = actions.find(entry) + 1
		var action: int = int(entry["action"])
		var prob: float = float(entry.get("prob", 0.0))
		var anchor: Dictionary = _anchor_for(action, anchors)
		var center: Vector2 = anchor.get("center", Vector2.ZERO)
		var radius: float = float(anchor.get("radius", Style.TILE_RING_RADIUS))
		if center == Vector2.ZERO:
			# No resolvable anchor (e.g. a scroll swap with no card on screen):
			# the response still belongs in the strip, but drawing it over the
			# origin would point at nothing.
			continue
		rings.append(Geometry.ring(center, radius, rank, prob))
		if rank == 1:
			best_center = center
			best_rank = 1
			var source: Vector2 = anchor.get("from", Vector2.ZERO)
			if source != Vector2.ZERO:
				var arrow: Dictionary = Geometry.arrow(source, center, rank, prob,
					radius + Style.ARROW_HEAD * 0.5)
				if not arrow.is_empty():
					arrows.append(arrow)
		var font: Font = _labels.get_theme_default_font() if _labels != null else null
		var badge: String = Style.badge_text(font, rank)
		entries.append({
			"center": center,
			"rank": rank,
			"prob": prob,
			"text": "%s %s" % [badge, _percent_text(prob)],
		})
	_marks.set_marks(rings, arrows)
	marks_drawn = rings.size()
	var viewport_size: Vector2 = _viewport_size()
	_labels.render(entries, viewport_size)
	labels_drawn = entries.size()
	if _strip != null:
		var context: Dictionary = {
			"mode": str(result.get("mode", "intuition")),
			"backend": str(result.get("backend", "mock")),
			"coach_unavailable": bool(result.get("coach_unavailable", false)),
		}
		_strip.present(result, context)
		_strip.place(viewport_size)


static func _percent_text(fraction: float) -> String:
	# The epsilon absorbs IEEE 754 representation error: `0.41 * 100.0` can land at
	# 40.999999999999996 and a bare floor would print 40% for 41%.
	return "%d%%" % int(floor(clampf(fraction, 0.0, 1.0) * 100.0 + 1e-6))


## The overlay's own drawable area. A `CanvasLayer` has no rect of its own, so
## this is the viewport's visible rect -- the same space `_root` fills.
func _viewport_size() -> Vector2:
	if _root != null and _root.size.x > 0.0 and _root.size.y > 0.0:
		return _root.size
	var viewport: Viewport = get_viewport()
	if viewport != null:
		return viewport.get_visible_rect().size
	return Vector2(640, 360)


## Where to draw for `action`, in this overlay's local space.
func _anchor_for(action: int, anchors: Dictionary) -> Dictionary:
	var kind: String = TutorLabel.anchor_kind(action)
	var tile: Vector2i = TutorLabel.anchor_tile(action)
	if tile.x >= 0 and anchors.has("tiles") and (anchors["tiles"] as Dictionary).has(tile):
		var point: Vector2 = anchors["tiles"][tile]
		var source := Vector2.ZERO
		var slot: int = TutorLabel.actor_slot(action)
		var units: Array = anchors.get("units", [])
		if slot >= 0 and slot < units.size():
			source = (units[slot] as Dictionary).get("center", Vector2.ZERO)
		return {"center": point, "radius": Style.TILE_RING_RADIUS, "from": source, "kind": kind}
	if kind == "unit" and not anchors.get("units", []).is_empty():
		var slot: int = maxi(0, TutorLabel.actor_slot(action))
		var units: Array = anchors["units"]
		var unit_anchor: Dictionary = units[clampi(slot, 0, units.size() - 1)]
		return {
			"center": unit_anchor.get("center", Vector2.ZERO),
			"radius": Style.UNIT_RING_RADIUS,
			"from": Vector2.ZERO,
			"kind": kind,
		}
	if kind == "card" and not anchors.get("cards", []).is_empty():
		var cards: Array = anchors["cards"]
		var index: int = clampi(action % cards.size(), 0, cards.size() - 1)
		return {
			"center": (cards[index] as Dictionary).get("center", Vector2.ZERO),
			"radius": Style.CARD_RING_RADIUS,
			"from": Vector2.ZERO,
			"kind": kind,
		}
	if kind == "turn":
		return {
			"center": anchors.get("turn", Vector2.ZERO),
			"radius": Style.TILE_RING_RADIUS,
			"from": Vector2.ZERO,
			"kind": kind,
		}
	return {"center": Vector2.ZERO, "radius": Style.TILE_RING_RADIUS, "from": Vector2.ZERO, "kind": kind}


## --- reading the live game, read-only ---------------------------------------

## Resolve anchors from whatever battle is on screen. Returns {} when there is
## no battle, which leaves the previous picture alone instead of drawing at (0,0).
func _collect_anchors() -> Dictionary:
	if _anchor_provider.is_valid():
		return _anchor_provider.call()
	if not is_instance_valid(_tutor):
		return {}
	var battle_scene: Node = _find_battle_scene()
	if battle_scene == null:
		return {}
	return collect_from_battle_scene(battle_scene)


static func _find_battle_scene() -> Node:
	var tree: SceneTree = Engine.get_main_loop() as SceneTree
	if tree == null:
		return null
	var root: Window = tree.root
	if root == null:
		return null
	return _find_by_script_class(root, "BattleScene")


## Depth-first search for a node whose script declares `class_name <wanted>`.
## Uses the script's global name, not a hard-coded node path, so a scene rename in
## a game patch does not silently break anchoring.
static func _find_by_script_class(node: Node, wanted: String) -> Node:
	var script: Script = node.get_script() as Script
	if script != null:
		var global_name: String = script.get_global_name()
		if global_name == wanted:
			return node
	for child: Node in node.get_children():
		var found: Node = _find_by_script_class(child, wanted)
		if found != null:
			return found
	return null


## All reads below are getters on the game's own objects. `engine.map_controller`
## exposes `get_world_position(Vector2i) -> Vector2` (a straight `Map.map_to_local`)
## and `get_tile(coords) -> MapTile`; `Unit.world_position_center` is the sprite's
## visual centre. Those four getters are the entire coupling surface.
func collect_from_battle_scene(battle_scene: Node) -> Dictionary:
	var engine: Node = battle_scene.get("engine")
	if engine == null:
		return {}
	var map_controller: Object = engine.get("map_controller")
	var unit_set: Object = engine.get("unit_set")
	if map_controller == null:
		return {}
	var anchors: Dictionary = {
		"units": [],
		"tiles": {},
		"cards": [],
		"turn": Vector2.ZERO,
	}
	# Tiles: the 31 board cells the action encoding uses.
	var tiles: Dictionary = {}
	for coords: Vector2i in TutorLabel.TILE_COORDS:
		tiles[coords] = to_local_from_world(map_controller.call("get_world_position", coords))
	anchors["tiles"] = tiles
	# Player units in champion order: the action encoding's actor slot indexes the
	# player's team, and `UnitSet.get_team_units(Game.Team.PLAYER)` returns them in
	# insertion order, which is deployment order.
	if unit_set != null and unit_set.has_method("get_team_units"):
		var units: Array = unit_set.call("get_team_units", 0, false)
		var unit_anchors: Array[Dictionary] = []
		for unit: Object in units:
			var center: Vector2 = unit.get("world_position_center")
			unit_anchors.append({"center": to_local_from_world(center)})
		anchors["units"] = unit_anchors
	return anchors


## World (map-space) point to this Control's local space.
## The overlay's CanvasLayer ignores `Viewport.canvas_transform`, so a world point
## maps to the same number here that `Control.position` uses for a full-rect child.
## Verified experimentally: with a 3x canvas scale and a Node2D at (100, 50), the
## node's `global_transform_with_canvas.origin` is (300, 150), and a Control at
## (300, 150) inside a CanvasLayer reports the same screen origin.
func to_local_from_world(world_point: Vector2) -> Vector2:
	var viewport: Viewport = get_viewport()
	if viewport == null:
		return world_point
	return viewport.get_canvas_transform() * world_point


## Rebuild the picture from the last response, e.g. after a resize or a language
## change.
func refresh() -> void:
	if not _last_presented.is_empty():
		present(_last_presented)
	elif _tutor != null and not _tutor.last_result.is_empty():
		present(_tutor.last_result)


func _on_locale_changed(_code: String) -> void:
	if _tutor != null:
		_locale = _tutor.get_locale()
		_strip.bind_locale(_locale)
	# Repaint even with no live response, so the strip's own chrome (title, mode,
	# footer labels) follows the language immediately.
	if not _last_presented.is_empty():
		present(_last_presented)
	else:
		_strip.bind_locale(_locale)
		_current_anchors = _collect_anchors()
		_marks.set_marks([], [])
		_labels.clear_labels()


func _on_mode_changed(_mode: String) -> void:
	refresh()


func get_strip() -> PanelContainer:
	return _strip


func get_labels_node() -> Control:
	return _labels


func get_marks_node() -> Control:
	return _marks
