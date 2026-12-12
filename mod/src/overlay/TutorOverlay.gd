extends CanvasLayer
## TutorOverlay: the `CanvasLayer` above the board.
##
## Contract section 3, first bullet: "Anchors: unit tokens, target tiles, camp
## cards, draft cards. Draw in a `CanvasLayer` above the board, never inside board
## control nodes, so layout code is untouched."
##
## What "read-only" means concretely here. This class may:
##   * find the live battle objects through documented scene structure
##     (`BattleScene.context`, `.map`, `.hud`),
##   * call read-only getters on them (`map_controller.get_world_position`,
##     `map.get_screen_transform`, `pathing.shift_path_to_tile`, `unit.job`).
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
const TutorCapture := preload("res://src/capture/TutorCapture.gd")
const TutorReward := preload("res://src/capture/TutorReward.gd")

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
var _notice: Label = null
var _hud_details: Array[CanvasItem] = []

var _tutor: Node = null
var _locale: RefCounted = null
var _actions: RefCounted = null

var _overlay_visible: bool = true
var _strip_visible: bool = true
var _anchor_provider: Callable = Callable()
var _last_poll_ms: int = 0
var _current_anchors: Dictionary = {}
var _last_size := Vector2.ZERO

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
	# Labels already contain final translations, including the game's own names.
	_root.auto_translate_mode = Node.AUTO_TRANSLATE_MODE_DISABLED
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

	_strip.hide()
	_notice = Label.new()
	_notice.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_notice.add_theme_font_size_override("font_size", 11)
	_notice.add_theme_constant_override("outline_size", 4)
	_notice.add_theme_color_override("font_outline_color", Style.TEXT_SHADOW)
	_notice.hide()
	_root.add_child(_notice)
	_root.visible = _overlay_visible


## Bind to the autoload. Kept explicit rather than reached for by name so the
## overlay also works when mounted under a different autoload name.
func bind(tutor: Node) -> void:
	_tutor = tutor
	if tutor == null:
		return
	_locale = tutor.get_locale()
	_apply_font(_locale.get_locale())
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
	if _last_presented.is_empty():
		return
	var now: int = Time.get_ticks_msec()
	if now - _last_poll_ms < int(POLL_INTERVAL * 1000.0):
		return
	_last_poll_ms = now
	var anchors := _collect_anchors()
	if anchors != _current_anchors or _last_size != _viewport_size():
		_render_marks(anchors)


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
	set_strip_visible(not _strip_visible)


func set_strip_visible(value: bool) -> void:
	_strip_visible = value
	_sync_bottom()


## The game can open its detail HUD without changing the decision (mouse,
## controller, or keyboard). Yield immediately without changing the F9 setting.
func _sync_bottom() -> void:
	if _strip == null:
		return
	var free := not _last_presented.is_empty() and not _last_presented.has("reward_id")
	for detail in _hud_details:
		if is_instance_valid(detail) and detail.is_visible_in_tree():
			free = false
			break
	_strip.visible = free and _strip_visible
	_notice.visible = free and not _strip_visible and not _notice.text.is_empty()


func _watch_details(details: Array) -> void:
	if details == _hud_details:
		return
	for detail in _hud_details:
		if is_instance_valid(detail):
			detail.visibility_changed.disconnect(_sync_bottom)
	_hud_details.assign(details)
	for detail in _hud_details:
		detail.visibility_changed.connect(_sync_bottom)
	_sync_bottom()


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
	var anchors := _collect_anchors()
	var rows: Array = result.get("actions", [])
	var first: int = int(rows[0]["action"]) if not rows.is_empty() else -1
	_notice.text = str(rows[0].get("label", "")) if first >= 0 and TutorLabel.actor_slot(first) < 0 else ""
	_sync_bottom()
	_strip.present(result, {"mode": result.get("mode", "intuition"),
		"coach_unavailable": result.get("coach_unavailable", false),
		"accent": _accent_for(first, anchors)})
	_render_marks(anchors)


func clear_hint() -> void:
	_last_presented = {}
	_watch_details([])
	_current_anchors = {}
	_marks.clear_marks()
	_labels.clear_labels()
	marks_drawn = 0
	labels_drawn = 0
	_strip.hide()
	_notice.text = ""
	_notice.hide()


static func _accent_for(action: int, anchors: Dictionary) -> Color:
	var slot := TutorLabel.actor_slot(action)
	var units: Array = anchors.get("units", [])
	if slot >= 0 and slot < units.size():
		return Style.HERO_COLORS.get(units[slot].get("job", ""), Style.rank_color(1))
	return Style.rank_color(1)


func _render_marks(anchors: Dictionary) -> void:
	_watch_details(anchors.get("details", []))
	_current_anchors = anchors
	_last_size = _viewport_size()
	var rings: Array[Dictionary] = []
	var arrows: Array[Dictionary] = []
	var entries: Array[Dictionary] = []
	var actions: Array = _last_presented.get("actions", [])
	for entry: Dictionary in actions:
		var rank: int = actions.find(entry) + 1
		var action: int = int(entry["action"])
		var prob: float = float(entry.get("prob", 0.0))
		if _last_presented.has("reward_id"):
			var rect: Rect2 = anchors.get("reward_rect", Rect2())
			if rect.has_area():
				var mint := Color("71ffb3")
				rings.append({"rect": rect.grow(2), "color": mint})
				var label_y := rect.end.y + 12 if TutorReward.HUB.has(action) else rect.position.y - 12
				entries.append({"center": Vector2(rect.get_center().x, label_y),
					"rank": 1, "text": "%s  %s%%" % [entry.label, TutorStrip.percent(prob)], "color": mint})
			break
		var anchor: Dictionary = _anchor_for(action, anchors)
		var center: Vector2 = anchor.get("center", Vector2.ZERO)
		var radius: float = float(anchor.get("radius", Style.TILE_RING_RADIUS))
		if center == Vector2.ZERO:
			# No resolvable anchor (e.g. a scroll swap with no card on screen):
			# the response still belongs in the strip, but drawing it over the
			# origin would point at nothing.
			continue
		var ring := Geometry.ring(center, radius, rank, prob)
		var color: Color = ring["color"]
		color.a = maxf(color.a, 0.66)
		if rank == 1:
			color = _accent_for(action, anchors)
			var source: Vector2 = anchor.get("from", Vector2.ZERO)
			if anchors.has("cell_axes") and anchor["kind"] == "unit":
				ring["cell_axes"] = anchors["cell_axes"]
				ring["path"] = anchors.get("path", PackedVector2Array())
				ring["source"] = source
			elif source != Vector2.ZERO:
				ring["source"] = source
				var arrow := Geometry.arrow(source, center, rank, prob, radius + 1.0)
				if not arrow.is_empty():
					arrow["color"] = color
					arrows.append(arrow)
		ring["color"] = color
		rings.append(ring)
		var font: Font = _labels.get_theme_default_font() if _labels != null else null
		var badge: String = Style.badge_text(font, rank)
		entries.append({
			"center": center + Vector2(0, -radius - 6),
			"color": color,
			"rank": rank,
			"prob": prob,
			"text": "%s %s%%" % [badge, TutorStrip.percent(prob)],
		})
	_marks.set_marks(rings, arrows)
	marks_drawn = rings.size()
	_labels.render(entries, _last_size)
	labels_drawn = entries.size()
	_strip.place(_last_size)
	_notice.position = Vector2(8, _last_size.y - 24)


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
	if action >= 216 and action <= 219 and anchors.get("scrolls", {}).has(action):
		return anchors.scrolls[action]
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
	if _last_presented.has("draft_controls") and not _last_presented.actions.is_empty():
		var button: Variant = _last_presented.draft_controls.get(_last_presented.actions[0].action)
		if is_instance_valid(button) and button is Control and button.is_visible_in_tree():
			return {"reward_rect": _control_rect(button)}
		return {}
	var battle_scene: Node = _find_battle_scene()
	if battle_scene == null:
		return {}
	if _last_presented.has("reward_id"):
		var screen := TutorReward.visible_screen(battle_scene)
		if screen == null or screen.get_instance_id() != _last_presented.reward_id or _last_presented.actions.is_empty():
			return {}
		var control := TutorReward.choice_control(screen, _last_presented.actions[0].action)
		return {"reward_rect": _control_rect(control)} if control != null else {}
	return collect_from_battle_scene(battle_scene)


func _control_rect(control: Control) -> Rect2:
	var transform := _root.get_screen_transform().affine_inverse() * control.get_screen_transform()
	return transform * Rect2(Vector2.ZERO, control.size)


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


## Despite its name, get_world_position returns Map.map_to_local. Convert once
## from map space to the overlay canvas; neither coordinate is a window pixel.
func collect_from_battle_scene(battle_scene: Node) -> Dictionary:
	if TutorCapture.decision_pending(battle_scene):
		return _current_anchors if _current_anchors.get("scene_id") == battle_scene.get_instance_id() else {}
	var context: Object = battle_scene.get("context")
	var board: CanvasItem = battle_scene.get("map")
	if context == null or board == null or not board.is_inside_tree():
		return {}
	var map_controller: Object = context.get("map_controller")
	var unit_set: Object = context.get("units")
	if map_controller == null:
		return {}
	var anchors: Dictionary = {
		"scene_id": battle_scene.get_instance_id(),
		"units": [],
		"tiles": {},
		"cards": [],
		"turn": Vector2.ZERO,
		"details": [],
	}
	var hud: Object = battle_scene.get("hud")
	var panel: Object = hud.get("action_panel") if hud != null else null
	if panel != null:
		var player_hud: Object = panel.get("player_hud")
		var buttons: Variant = TutorCapture.read_prop(player_hud, "spell_buttons")
		if buttons is Array:
			anchors["scrolls"] = {}
			for i in mini(4, buttons.size()):
				var button := buttons[i] as Control
				if button != null and button.is_visible_in_tree():
					var rect := _control_rect(button)
					anchors.scrolls[216 + i] = {"center": rect.get_center(), "kind": "scroll",
						"radius": minf(rect.size.x, rect.size.y) * 0.48}
		for key in ["unit_hud", "description_card", "tooltip_background"]:
			var detail := panel.get(key) as CanvasItem
			if detail != null:
				anchors["details"].append(detail)
	# Tiles: the 31 board cells the action encoding uses.
	var tiles: Dictionary = {}
	var projection := _root.get_screen_transform().affine_inverse() * board.get_screen_transform()
	for coords: Vector2i in TutorLabel.TILE_COORDS:
		var point: Vector2 = map_controller.call("get_world_position", coords)
		tiles[coords] = projection * point
	anchors["tiles"] = tiles
	# Half-diagonals in overlay pixels, including the map's own scaling.
	if board is TileMapLayer and board.tile_set != null:
		var half := Vector2(board.tile_set.tile_size) * 0.5
		anchors["cell_axes"] = Transform2D(projection.x * half.x, projection.y * half.y, Vector2.ZERO)
	if unit_set != null and unit_set.has_method("get_team_units"):
		# Same order as TutorCapture.describe, even if a previous actor died.
		var units := TutorCapture.live_team(unit_set)
		var unit_anchors: Array[Dictionary] = []
		for unit: Object in units:
			var job: Object = unit.get("job")
			unit_anchors.append({"center": tiles.get(unit.get("coordinates"), Vector2.ZERO),
				"job": str(job.get("id")) if job != null else ""})
		anchors["units"] = unit_anchors
		var actions: Array = _last_presented.get("actions", [])
		if not actions.is_empty():
			anchors["path"] = _shift_path(context, units, int(actions[0]["action"]), tiles)
	return anchors


## Basic moves use the game's default shift path. Don't reuse a cursor-drawn
## detour or call shift_event_to_tile, which changes preview state. Summons can
## teleport, so without a known shift only the destination is highlighted.
static func _shift_path(context: Object, units: Array, action: int, tiles: Dictionary) -> PackedVector2Array:
	var points := PackedVector2Array()
	var slot := TutorLabel.actor_slot(action)
	if action > 93 or slot < 0 or slot >= units.size():
		return points
	var unit: Object = units[slot]
	if not tiles.has(unit.get("coordinates")):
		return points
	for step: Object in TutorCapture.shift_path(context, unit, TutorLabel.anchor_tile(action)):
		var coords: Vector2i = step.get("coordinates")
		if not tiles.has(coords):
			return PackedVector2Array()
		points.append(tiles[coords])
	return points


## Rebuild the picture from the last response, e.g. after a resize or a language
## change.
func refresh() -> void:
	if not _last_presented.is_empty():
		present(_last_presented)
	elif _tutor != null and not _tutor.last_result.is_empty():
		present(_tutor.last_result)


## The overlay is a sibling of RootScene, outside its font update traversal.
## Use the game's compact faces when mounted, never bundle or edit them.
func _apply_font(code: String) -> void:
	var path := ""
	match code:
		"zh", "zh_TW": path = "res://assets/fonts/chinese/ChillDuanHeiSong_CondensedRegular.otf"
		"ja": path = "res://assets/fonts/japanese/JF-Dot-Shinonome12.ttf"
		"ko": path = "res://assets/fonts/korean/Galmuri11-Condensed.ttf"
	if path.is_empty() or not ResourceLoader.exists(path):
		_root.theme = null
		return
	var face := Theme.new()
	face.default_font = load(path) as Font
	_root.theme = face


func _on_locale_changed(code: String) -> void:
	_apply_font(code)
	if _tutor != null:
		_locale = _tutor.get_locale()
		_strip.bind_locale(_locale)
	# Repaint even with no live response, so the strip's own chrome (title, mode,
	# footer labels) follows the language immediately.
	if not _last_presented.is_empty():
		present(_last_presented)
	else:
		_current_anchors = _collect_anchors()
		_marks.clear_marks()
		_labels.clear_labels()


func _on_mode_changed(_mode: String) -> void:
	refresh()


func get_strip() -> PanelContainer:
	return _strip


func get_labels_node() -> Control:
	return _labels


func get_marks_node() -> Control:
	return _marks
