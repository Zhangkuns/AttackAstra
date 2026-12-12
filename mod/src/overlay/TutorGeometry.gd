extends RefCounted
## TutorGeometry: pure maths for the overlay's marks.
##
## Kept free of Node access so the smoke test can assert exact numbers without a
## running game: every function takes plain values and returns plain values.
##
## The marks are the contract's "rank rings + arrows":
##   rank 1 -> solid ring, plus a filled arrow from the acting unit to the tile
##   rank 2 -> dashed ring
##   rank 3 -> thin ring
## A ring on a card or on a tile that has no acting unit still gets a ring; only
## rank 1 draws the arrow, and only when a source point is known.

const Style := preload("res://src/overlay/TutorStyle.gd")


## A single ring: centre, radius, width, dashed?, colour.
static func ring(center: Vector2, radius: float, rank: int, prob: float,
		dashed: bool = false) -> Dictionary:
	var width: float = Style.RING_WIDTH_THIN if rank >= 3 else Style.RING_WIDTH
	return {
		"type": "ring",
		"center": center,
		"radius": radius,
		"width": width,
		"color": Style.color_for(rank, prob),
		"dashed": dashed or rank == 2,
		"sides": 40 if ring_is_circular(radius) else 18,
	}


static func ring_is_circular(_radius: float) -> bool:
	return true


## Rank 1's arrow: a filled head plus a shaft, drawn from `from` to `to`, stopping
## `offset` short of the target so the ring is not covered.
static func arrow(from: Vector2, to: Vector2, rank: int, prob: float,
		offset: float = 0.0) -> Dictionary:
	var direction: Vector2 = to - from
	var length: float = direction.length()
	if length <= offset + 1.0:
		return {}
	var unit: Vector2 = direction / length
	var tip: Vector2 = to - unit * offset
	if (tip - from).length() <= 1.0:
		return {}
	return {
		"type": "arrow",
		"from": from,
		"to": tip,
		"head": Style.ARROW_HEAD,
		"shaft": Style.ARROW_SHAFT,
		"color": Style.color_for(rank, prob),
	}


## Break a segment into dash runs: an Array of [start, end] pairs.
static func dash_segments(from: Vector2, to: Vector2, dash: float = Style.DASH_LENGTH,
		gap: float = Style.DASH_GAP) -> Array[PackedVector2Array]:
	var out: Array[PackedVector2Array] = []
	var total: float = from.distance_to(to)
	if total <= 0.001 or dash <= 0.0:
		return out
	var direction: Vector2 = (to - from) / total
	var travelled := 0.0
	while travelled < total:
		var run_end: float = minf(travelled + dash, total)
		out.append(PackedVector2Array([
			from + direction * travelled,
			from + direction * run_end,
		]))
		travelled = run_end + gap
	return out


## Approximate a circle as a closed polyline. Enough precision at these radii;
## using explicit points instead of draw_arc keeps the geometry testable.
static func circle_points(center: Vector2, radius: float, sides: int = 40) -> PackedVector2Array:
	var points := PackedVector2Array()
	var count: int = maxi(8, sides)
	for i: int in count + 1:
		var angle: float = TAU * float(i) / float(count)
		points.append(center + Vector2(cos(angle), sin(angle)) * radius)
	# Close the loop exactly rather than relying on sin(TAU) == sin(0): the two are
	# equal in theory but come out as 0.0 and -0.0 in practice, and a `draw_polyline`
	# that ends on -0.0 against a start of 0.0 is a hairline seam at these radii.
	points[points.size() - 1] = points[0]
	return points


## Dashes around a circle, returned as separate 2-point segments.
static func dashed_circle(center: Vector2, radius: float) -> Array[PackedVector2Array]:
	var out: Array[PackedVector2Array] = []
	var circumference: float = TAU * radius
	var dashes: int = maxi(6, int(circumference / (Style.DASH_LENGTH + Style.DASH_GAP)))
	var step: float = TAU / float(dashes)
	var arc: float = step * (Style.DASH_LENGTH / (Style.DASH_LENGTH + Style.DASH_GAP))
	for i: int in dashes:
		var start_angle: float = step * float(i)
		var points := PackedVector2Array()
		var pieces: int = 4
		for p: int in pieces + 1:
			var angle: float = start_angle + arc * float(p) / float(pieces)
			points.append(center + Vector2(cos(angle), sin(angle)) * radius)
		out.append(points)
	return out


## Place `count` labels around `center` so that two near-identical anchors do not
## print on top of each other. Returns offsets in pixels; rank 1 keeps the
## primary position (up and to the right, where the HUD leaves room).
static func label_offsets(center: Vector2, count: int, radius: float) -> Array[Vector2]:
	var out: Array[Vector2] = []
	if count <= 0:
		return out
	# Start above the ring and step clockwise. 45 degrees keeps labels off the
	# top edge of a sprite and readable left-to-right for LTR scripts.
	var start_angle := -PI / 2.0
	var step: float = TAU / float(maxi(count, 3))
	for i: int in count:
		var angle: float = start_angle + step * float(i)
		out.append(center + Vector2(cos(angle), sin(angle)) * (radius + 9.0))
	return out


## Keep a label's rect inside the viewport. `size` is the label's measured size;
## the returned origin is the top-left to use.
static func clamp_label_origin(origin: Vector2, size: Vector2, viewport: Vector2,
		margin: float = 2.0) -> Vector2:
	var max_x: float = maxf(margin, viewport.x - size.x - margin)
	var max_y: float = maxf(margin, viewport.y - size.y - margin)
	return Vector2(clampf(origin.x, margin, max_x), clampf(origin.y, margin, max_y))


## A label's top-left for a centred anchor at `center`.
static func centered_origin(center: Vector2, size: Vector2) -> Vector2:
	return center - size * 0.5


## True when two rects overlap by more than `tolerance`, used to nudge labels
## apart rather than letting them stack.
static func rects_collide(a: Rect2, b: Rect2, tolerance: float = 1.0) -> bool:
	return a.grow(-tolerance).intersects(b.grow(-tolerance))
