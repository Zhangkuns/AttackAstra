extends Control
## TutorMarks: draws the primary path and alternate destinations.
##
## This node is a plain `Control` inside the overlay's `CanvasLayer`. It never
## parents itself to a board control, never reads a board node's rect, and never
## writes a property on anything the game owns. It is told where to draw by
## `set_marks`, and it draws in its own canvas. That is the whole point of the
## contract's "Draw in a CanvasLayer above the board, never inside board control
## nodes, so layout code is untouched": if this node were inside the board's tree
## it could perturb a container's layout, and a `CanvasLayer` cannot.
##
## Coordinates handed in are already in this Control's local space (the overlay
## resolves world/tile positions to screen space before calling), so drawing is
## independent of the map camera and survives camera pans without us tracking it.

const Style := preload("res://src/overlay/TutorStyle.gd")
const Geometry := preload("res://src/overlay/TutorGeometry.gd")

var _rings: Array[Dictionary] = []
var _arrows: Array[Dictionary] = []
var _visible_marks: bool = true


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	set_anchors_preset(Control.PRESET_FULL_RECT)
	# The overlay must not eat input: the game's own `_unhandled_input` and
	# Map/MapController hover handling depend on receiving these events.
	set_process_unhandled_input(false)


func set_visible_marks(value: bool) -> void:
	_visible_marks = value
	queue_redraw()


## `rings` and `arrows` are the dictionaries produced by TutorGeometry.
func set_marks(rings: Array[Dictionary], arrows: Array[Dictionary]) -> void:
	_rings = rings
	_arrows = arrows
	queue_redraw()


func clear_marks() -> void:
	_rings.clear()
	_arrows.clear()
	queue_redraw()


func get_ring_count() -> int:
	return _rings.size()


func get_arrow_count() -> int:
	return _arrows.size()


## Exposed so the smoke test can assert the order and colours actually drawn.
func get_marks() -> Dictionary:
	return {"rings": _rings.duplicate(true), "arrows": _arrows.duplicate(true)}


func _draw() -> void:
	if not _visible_marks:
		return
	# Several actors can share a target. Paint the recommendation last.
	for i in range(_rings.size() - 1, -1, -1):
		_draw_ring(_rings[i])
	for arrow: Dictionary in _arrows:
		_draw_arrow(arrow)


func _draw_ring(ring: Dictionary) -> void:
	if ring.has("rect"):
		draw_rect(ring.rect, Style.HALO_COLOR, false, 4.0)
		draw_rect(ring.rect, ring.color, false, 2.0)
		return
	if ring.has("cell_axes"):
		_draw_route(ring)
		return
	var center: Vector2 = ring["center"]
	var radius: float = ring["radius"]
	var color: Color = ring["color"]
	var width: float = ring["width"]
	var halo := Style.HALO_COLOR
	if ring.has("source"):
		var source: Vector2 = ring["source"]
		var glow := Color(color, 0.22)
		draw_circle(center, radius, glow)
		draw_set_transform(source, 0, Vector2(1, 0.56))
		draw_circle(Vector2.ZERO, 21, halo, false, 4, true)
		draw_circle(Vector2.ZERO, 21, color, false, 2, true)
		draw_set_transform(Vector2.ZERO)
	halo.a = Style.HALO_COLOR.a * clampf(color.a / Style.MAX_ALPHA, 0.0, 1.0)
	if bool(ring.get("dashed", false)):
		var segments: Array[PackedVector2Array] = Geometry.dashed_circle(center, radius)
		for segment: PackedVector2Array in segments:
			draw_polyline(segment, halo, width + Style.HALO_EXTRA, true)
		for segment: PackedVector2Array in segments:
			draw_polyline(segment, color, width, true)
		return
	var points: PackedVector2Array = Geometry.circle_points(center, radius, int(ring.get("sides", 40)))
	draw_polyline(points, halo, width + Style.HALO_EXTRA, true)
	draw_polyline(points, color, width, true)


func _draw_route(mark: Dictionary) -> void:
	var axes: Transform2D = mark["cell_axes"]
	var color: Color = mark["color"]
	var source: Vector2 = mark["source"]
	var path: PackedVector2Array = mark["path"]
	if source != Vector2.ZERO:
		_draw_cell(source, axes, color, false)
	for point in path:
		if point != mark["center"]:
			_draw_cell(point, axes, color, false)
	_draw_cell(mark["center"], axes, color, true)
	# One small direction marker per shared edge, leaving unit sprites clear.
	for point in path:
		var mid := source.lerp(point, 0.5)
		var dir := source.direction_to(point)
		var side := dir.orthogonal() * 4.0
		var chevron := PackedVector2Array([mid - dir * 3 + side, mid + dir * 3, mid - dir * 3 - side])
		draw_polyline(chevron, Style.HALO_COLOR, 5.0, true)
		draw_polyline(chevron, Color.WHITE, 2.0, true)
		source = point


func _draw_cell(center: Vector2, axes: Transform2D, color: Color, stop: bool) -> void:
	var x := axes.x * 0.91
	var y := axes.y * 0.91
	var outline := PackedVector2Array([center - y, center + x, center + y, center - x, center - y])
	var width := 2.6 if stop else 1.5
	draw_colored_polygon(outline.slice(0, 4), Color(color, 0.24 if stop else 0.08))
	draw_polyline(outline, Style.HALO_COLOR, width + Style.HALO_EXTRA, true)
	draw_polyline(outline, color, width, true)
	if stop:
		for i in outline.size():
			outline[i] = center.lerp(outline[i], 0.79)
		draw_polyline(outline, color.lightened(0.35), 1.0, true)


func _draw_arrow(arrow: Dictionary) -> void:
	var from: Vector2 = arrow["from"]
	var to: Vector2 = arrow["to"]
	var color: Color = arrow["color"]
	var shaft: float = arrow["shaft"]
	var head: float = arrow["head"]
	var halo := Style.HALO_COLOR
	halo.a = Style.HALO_COLOR.a * clampf(color.a / Style.MAX_ALPHA, 0.0, 1.0)
	var direction: Vector2 = (to - from).normalized()
	if direction.is_zero_approx():
		return
	var side := Vector2(-direction.y, direction.x)
	# Stop the shaft where the head begins so the join stays clean at low alpha.
	var shaft_end: Vector2 = to - direction * head
	draw_line(from, shaft_end, halo, shaft + Style.HALO_EXTRA, true)
	draw_line(from, shaft_end, color, shaft, true)
	var triangle := PackedVector2Array([
		to,
		shaft_end + side * head * 0.62,
		shaft_end - side * head * 0.62,
	])
	draw_colored_polygon(_grown_triangle(triangle, side, direction, Style.HALO_EXTRA * 0.5), halo)
	draw_colored_polygon(triangle, color)


## A slightly enlarged copy of the head, used as its halo.
static func _grown_triangle(triangle: PackedVector2Array, side: Vector2, direction: Vector2,
		grow: float) -> PackedVector2Array:
	var centroid: Vector2 = (triangle[0] + triangle[1] + triangle[2]) / 3.0
	var out := PackedVector2Array()
	for point: Vector2 in triangle:
		out.append(point + (point - centroid).normalized() * grow)
	return out
