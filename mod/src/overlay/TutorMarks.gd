extends Control
## TutorMarks: draws the rank rings and the rank-1 arrow.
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
	for ring: Dictionary in _rings:
		_draw_ring(ring)
	for arrow: Dictionary in _arrows:
		_draw_arrow(arrow)


func _draw_ring(ring: Dictionary) -> void:
	var center: Vector2 = ring["center"]
	var radius: float = ring["radius"]
	var color: Color = ring["color"]
	var width: float = ring["width"]
	var halo := Style.HALO_COLOR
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
