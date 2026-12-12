extends Control
## TutorLabels: the inline ① 41% labels, drawn as real Controls.
##
## Contract section 3: "Inline text is limited to ① 41%, ② 22%, ③ 14% next to the
## anchor. Full detail lives in a compact side strip."
##
## Why Controls rather than `draw_string`: a Label measures itself, so the overlay
## can clamp it inside the viewport and nudge it off its neighbours without
## guessing glyph widths. The text is a single pre-translated template filled by
## `TutorLocale`, never assembled from pieces.
##
## Font: the game switches to a CJK face for `zh` (RootScene.gd's
## LANGUAGE_TO_SIZE_OVERRIDE), and its Latin face has no ①②③. So the badge
## character is chosen per rank from what the active font can actually draw
## (`TutorStyle.badge_text`), which keeps the label intact in both locales.

const Style := preload("res://src/overlay/TutorStyle.gd")
const Geometry := preload("res://src/overlay/TutorGeometry.gd")

const FONT_SIZE := 10
const OUTLINE_SIZE := 3

var _labels: Array[Label] = []
var _pool: Array[Label] = []


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	set_anchors_preset(Control.PRESET_FULL_RECT)
	set_process_unhandled_input(false)


func _make_label() -> Label:
	var label := Label.new()
	label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	label.add_theme_font_size_override("font_size", FONT_SIZE)
	label.add_theme_color_override("font_color", Style.TEXT_COLOR)
	label.add_theme_color_override("font_outline_color", Style.TEXT_SHADOW)
	label.add_theme_constant_override("outline_size", OUTLINE_SIZE)
	label.add_theme_constant_override("shadow_offset_x", 0)
	label.add_theme_constant_override("shadow_offset_y", 1)
	label.add_theme_color_override("font_shadow_color", Style.TEXT_SHADOW)
	add_child(label)
	return label


func _acquire(index: int) -> Label:
	if index < _pool.size():
		return _pool[index]
	var label: Label = _make_label()
	_pool.append(label)
	return label


## Render `entries` (each {center, rank, prob, text}) as inline labels.
## `viewport_size` is this Control's size; labels are clamped inside it.
func render(entries: Array[Dictionary], viewport_size: Vector2) -> void:
	_labels.clear()
	var used := 0
	var placed: Array[Rect2] = []
	for entry: Dictionary in entries:
		var center: Vector2 = entry["center"]
		var text: String = str(entry["text"])
		if text.is_empty():
			continue
		var label: Label = _acquire(used)
		used += 1
		label.text = text
		label.visible = true
		var rank: int = int(entry["rank"])
		# Rank colour on the numeral, white body: the rank is readable without
		# relying on hue alone, and the percentage stays legible on any tile.
		label.modulate = entry.get("color", Style.rank_color(rank))
		label.modulate.a = 1.0
		label.reset_size()
		var measured: Vector2 = label.get_minimum_size()
		var origin: Vector2 = Geometry.centered_origin(center, measured)
		var rect := Rect2(origin, measured)
		# Nudge upward until this label clears the ones already placed, so two
		# suggestions anchored on the same tile stay both readable.
		var attempts := 0
		while _collides(rect, placed) and attempts < 6:
			origin.y -= measured.y + 1.0
			rect = Rect2(origin, measured)
			attempts += 1
		origin = Geometry.clamp_label_origin(origin, measured, viewport_size)
		label.position = origin
		placed.append(Rect2(origin, measured))
		_labels.append(label)
	# Park any surplus labels off-screen rather than freeing them: the overlay
	# redraws on every decision and reusing the nodes avoids churn.
	for i: int in range(used, _pool.size()):
		_pool[i].visible = false


static func _collides(rect: Rect2, placed: Array[Rect2]) -> bool:
	for other: Rect2 in placed:
		if Geometry.rects_collide(rect, other, 1.0):
			return true
	return false


func clear_labels() -> void:
	for label: Label in _pool:
		label.visible = false
	_labels.clear()


func get_visible_texts() -> Array[String]:
	var out: Array[String] = []
	for label: Label in _labels:
		if label.visible:
			out.append(label.text)
	return out


func get_visible_rects() -> Array[Rect2]:
	var out: Array[Rect2] = []
	for label: Label in _labels:
		if label.visible:
			out.append(Rect2(label.position, label.get_minimum_size()))
	return out
