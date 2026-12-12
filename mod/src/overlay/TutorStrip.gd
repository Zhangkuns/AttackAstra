extends PanelContainer
## TutorStrip: a bottom ribbon leaving the game's scroll slots on the right clear.
##
## Contract section 3: "Full detail lives in a compact side strip that can be
## hidden." Hiding is `visible = false` on this node alone, so nothing about the
## board or the labels changes when it goes away.
##
## Everything is rebuilt from a validated response: this node never formats a raw
## native dictionary. When the backend is the mock, the first line says so
## (`overlay.backend.mock`), and when Coach had no snapshot it says
## `strip.coach_unavailable` instead of showing an empty visit/q column that
## would read as "the search found nothing".

const Style := preload("res://src/overlay/TutorStyle.gd")

const PADDING := 4
const FONT_SIZE := 9
const TITLE_SIZE := 10
const ROW_GAP := 1

var _locale: RefCounted = null
var _body: VBoxContainer = null
var _title_row: HBoxContainer = null
var _title_label: Label = null
var _mode_label: Label = null
var _rows: HBoxContainer = null
var _footer: Label = null
var _detail: Label = null


func _ready() -> void:
	set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	grow_vertical = Control.GROW_DIRECTION_BEGIN
	resized.connect(_pin_bottom)
	minimum_size_changed.connect(reset_size, CONNECT_DEFERRED)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	var background := StyleBoxFlat.new()
	background.bg_color = Style.STRIP_BACKGROUND
	background.border_color = Style.STRIP_BORDER
	background.set_border_width_all(1)
	background.set_corner_radius_all(4)
	background.content_margin_left = PADDING
	background.content_margin_right = PADDING
	background.content_margin_top = PADDING
	background.content_margin_bottom = PADDING
	add_theme_stylebox_override("panel", background)
	_build()
	# The overlay binds the locale before this node has been added to the tree (it
	# constructs the node, then parents it), so `_build` runs after `bind_locale`.
	# Without this the strip would render its chrome empty until the next decision.
	_refresh_chrome()


func _build() -> void:
	_body = VBoxContainer.new()
	_body.add_theme_constant_override("separation", ROW_GAP)
	_body.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_body)

	_title_row = HBoxContainer.new()
	_title_row.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_title_row.add_theme_constant_override("separation", 4)
	_body.add_child(_title_row)

	_title_label = _make_label(TITLE_SIZE, Style.TEXT_COLOR)
	_title_row.add_child(_title_label)

	_mode_label = _make_label(FONT_SIZE, Style.RANK_COLORS[0])
	_mode_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_title_row.add_child(_mode_label)

	_footer = _make_label(FONT_SIZE, Style.TEXT_COLOR)
	_footer.modulate.a = 0.85
	_footer.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_footer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_footer.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_title_row.add_child(_footer)

	_rows = HBoxContainer.new()
	_rows.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_rows.add_theme_constant_override("separation", 6)
	_body.add_child(_rows)

	_detail = _make_label(FONT_SIZE, Style.TEXT_COLOR)
	_detail.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_body.add_child(_detail)


func _make_label(size: int, color: Color) -> Label:
	var label := Label.new()
	label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	label.add_theme_font_size_override("font_size", size)
	label.add_theme_color_override("font_color", color)
	label.add_theme_color_override("font_outline_color", Style.TEXT_SHADOW)
	label.add_theme_constant_override("outline_size", 2)
	return label


func bind_locale(locale: RefCounted) -> void:
	_locale = locale
	_refresh_chrome()


## Fill the parts of the strip that exist without a decision: the title, the mode
## chip, and the key hints. Safe to call before `_build()`; it does nothing then.
func _refresh_chrome() -> void:
	if _locale == null or _title_label == null:
		return
	_title_label.text = _locale.text("strip.title")
	if _mode_label != null:
		_mode_label.text = _locale.text("strip.empty")
		_mode_label.modulate = Style.TEXT_COLOR
		_mode_label.modulate.a = 0.6
	if _footer != null and _footer.text.is_empty():
		_footer.text = _locale.text("strip.hint.hidden")


## Populate from a validated response (AstraTutor.last_result) plus context.
## `context` keys: mode ("intuition"/"coach"), backend ("native"/"mock"),
## backend_label (already translated), coach_unavailable (bool).
func present(result: Dictionary, context: Dictionary) -> void:
	if _locale == null:
		return
	_title_label.text = _locale.text("strip.title")
	_mode_label.text = _locale.text("overlay.mode.%s" % str(context.get("mode", "intuition")))
	_mode_label.modulate = Style.RANK_COLORS[0] if str(context.get("mode", "")) == "coach" \
		else Style.RANK_COLORS[1]
	for child: Node in _rows.get_children():
		_rows.remove_child(child)
		child.queue_free()
	var kind: String = str(result.get("kind", ""))
	var details: PackedStringArray = []
	if str(result.get("backend", "mock")) == "mock":
		details.append(_locale.text("overlay.backend.mock"))
	if kind == "coach_unavailable":
		details.append(_locale.text("strip.coach_unavailable"))
	if result.get("actions", []).is_empty():
		_add_line(_locale.text("strip.empty"), Style.TEXT_COLOR, 0.7)
	var is_coach: bool = kind == "coach"
	var visits: PackedStringArray = []
	for entry: Dictionary in result.get("actions", []):
		var rank: int = result["actions"].find(entry) + 1
		var args: Dictionary = {
			"badge": str(rank),
			"percent": percent(float(entry.get("prob", 0.0))),
			"label": str(entry.get("label", "")),
		}
		if is_coach:
			visits.append(percent(float(entry.get("visits", 0.0))) + "%" if entry.get("q") != null else "-")
		var color: Color = context.get("accent", Style.rank_color(1)) if rank == 1 else Style.rank_color(rank)
		_add_line(_locale.text("strip.rank_row", args), color, 1.0)
	_footer.text = _footer_text(result, context)
	if not visits.is_empty():
		var equal := visits.count(visits[0]) == visits.size() and visits[0] != "-"
		var key := "strip.visits_each" if equal else "strip.visits"
		_footer.text = _locale.text(key, {"values": visits[0] if equal else " / ".join(visits)}) + "    " + _footer.text
	var pv: Array = result.get("pv", [])
	# The first step is already the first row.
	if pv.size() > 1:
		details.append(_locale.text("strip.pv_title"))
		for i: int in range(1, pv.size()):
			details.append(_locale.text("strip.pv_step", {
				"index": i + 1, "label": str(pv[i].get("label", "")),
			}))
	_detail.text = "    ".join(details)
	_detail.visible = not details.is_empty()


func _footer_text(result: Dictionary, context: Dictionary) -> String:
	var parts: Array[String] = []
	if result.has("value_battle") and str(result.get("kind", "")) == "policy":
		parts.append(_locale.text("strip.value_battle", {
			"value": "%.2f" % float(result["value_battle"]),
		}))
	if str(result.get("kind", "")) == "coach" and int(result.get("sims", 0)) > 0:
		parts.append(_locale.text("strip.sims", {"sims": int(result["sims"])}))
	var latency: float = float(result.get("latency_ms", 0.0))
	if latency > 0.0:
		parts.append(_locale.text("strip.latency", {"milliseconds": "%.1f" % latency}))
	if bool(result.get("truncated", false)):
		parts.append(_locale.text("strip.truncated"))
	if bool(context.get("coach_unavailable", false)) and str(result.get("kind", "")) != "coach_unavailable":
		parts.append(_locale.text("strip.coach_unavailable"))
	return "  ".join(parts)


## Percentages are display-only integers.
##
## The epsilon is not cosmetic: `0.58 * 100.0` is `57.99999999999999` in IEEE 754,
## so a bare `floor` prints "57%" for a 58% visit share. Movies fix the artefact,
## then floor, so the displayed value never overstates the model's confidence --
## 0.999 still reads 99%, not 100%.
static func percent(fraction: float) -> String:
	if fraction > 0.0 and fraction < 0.01:
		return "<1"
	return str(int(floor(clampf(fraction, 0.0, 1.0) * 100.0 + 1e-6)))


func _add_line(text: String, color: Color, alpha: float) -> void:
	var label: Label = _make_label(FONT_SIZE, color)
	label.text = text
	label.modulate.a = alpha
	label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	label.max_lines_visible = 2
	label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_rows.add_child(label)


func get_row_texts() -> Array[String]:
	var out: Array[String] = []
	for child: Node in _rows.get_children():
		if child is Label:
			out.append((child as Label).text)
	if _detail.visible:
		out.append(_detail.text)
	return out


func get_title_text() -> String:
	return _title_label.text if _title_label != null else ""


func get_footer_text() -> String:
	return _footer.text if _footer != null else ""


## Use the empty band below the last rank, reserving the right-hand scroll HUD.
func _pin_bottom() -> void:
	position = Vector2(6, get_parent().size.y - size.y - 5)


func place(viewport_size: Vector2) -> void:
	custom_minimum_size.x = minf(580, floorf(viewport_size.x * 0.82))
	reset_size()
	_pin_bottom()
