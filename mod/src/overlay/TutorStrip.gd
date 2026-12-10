extends PanelContainer
## TutorStrip: the compact side strip with the full detail.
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

const WIDTH := 208
const PADDING := 7
const FONT_SIZE := 11
const TITLE_SIZE := 12
const ROW_GAP := 2

var _locale: RefCounted = null
var _body: VBoxContainer = null
var _title_row: HBoxContainer = null
var _title_label: Label = null
var _mode_label: Label = null
var _rows: VBoxContainer = null
var _footer: Label = null


func _ready() -> void:
	custom_minimum_size = Vector2(WIDTH, 0)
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
	_title_row.add_theme_constant_override("separation", 4)
	_body.add_child(_title_row)

	_title_label = _make_label(TITLE_SIZE, Style.TEXT_COLOR)
	_title_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_title_row.add_child(_title_label)

	_mode_label = _make_label(FONT_SIZE, Style.RANK_COLORS[0])
	_mode_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_title_row.add_child(_mode_label)

	_rows = VBoxContainer.new()
	_rows.add_theme_constant_override("separation", ROW_GAP)
	_body.add_child(_rows)

	_footer = _make_label(FONT_SIZE, Style.TEXT_COLOR)
	_footer.modulate.a = 0.75
	_footer.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_body.add_child(_footer)


func _make_label(size: int, color: Color) -> Label:
	var label := Label.new()
	label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	label.add_theme_font_size_override("font_size", size)
	label.add_theme_color_override("font_color", color)
	label.add_theme_color_override("font_outline_color", Style.TEXT_SHADOW)
	label.add_theme_constant_override("outline_size", 3)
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
		child.queue_free()
	var kind: String = str(result.get("kind", ""))
	if str(result.get("backend", "mock")) == "mock":
		_add_line(_locale.text("overlay.backend.mock"), Style.RANK_COLORS[2], 0.85)
	if kind == "coach_unavailable":
		_add_line(_locale.text("strip.coach_unavailable"), Style.TEXT_COLOR, 0.8)
	if result.get("actions", []).is_empty():
		_add_line(_locale.text("strip.empty"), Style.TEXT_COLOR, 0.7)
		_footer.text = ""
		return
	var is_coach: bool = kind == "coach"
	for entry: Dictionary in result["actions"]:
		var rank: int = result["actions"].find(entry) + 1
		var badge: String = str(rank)
		var template: String = "strip.rank_row_coach" if is_coach and entry.get("q") != null \
			else "strip.rank_row"
		var args: Dictionary = {
			"badge": badge,
			"percent": _percent(float(entry.get("prob", 0.0))),
			"label": str(entry.get("label", "")),
		}
		if is_coach and entry.get("q") != null:
			args["visits"] = _percent(float(entry.get("visits", 0.0)))
		_add_line(_locale.text(template, args), Style.rank_color(rank), 1.0)
	# Unexpanded Coach actions: say so rather than printing a fake q.
	if is_coach:
		var unsearched: Array[String] = []
		for entry: Dictionary in result["actions"]:
			if bool(entry.get("unsearched", false)):
				unsearched.append(str(result["actions"].find(entry) + 1))
		if not unsearched.is_empty() and unsearched.size() < result["actions"].size():
			_add_line(_locale.text("strip.truncated"), Style.TEXT_COLOR, 0.7)
	var pv: Array = result.get("pv", [])
	if not pv.is_empty():
		_add_line(_locale.text("strip.pv_title"), Style.TEXT_COLOR, 0.8)
		for i: int in pv.size():
			_add_line(_locale.text("strip.pv_step", {
				"index": i + 1, "label": str(pv[i].get("label", "")),
			}), Style.TEXT_COLOR, 0.85)
	_footer.text = _footer_text(result, context)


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
static func _percent(fraction: float) -> String:
	return str(int(floor(clampf(fraction, 0.0, 1.0) * 100.0 + 1e-6)))


func _add_line(text: String, color: Color, alpha: float) -> void:
	var label: Label = _make_label(FONT_SIZE, color)
	label.text = text
	label.modulate.a = alpha
	label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_rows.add_child(label)


func get_row_texts() -> Array[String]:
	var out: Array[String] = []
	for child: Node in _rows.get_children():
		if child is Label:
			out.append((child as Label).text)
	return out


func get_title_text() -> String:
	return _title_label.text if _title_label != null else ""


func get_footer_text() -> String:
	return _footer.text if _footer != null else ""


## Position pinned to the right edge, vertically centred, and kept clear of the
## top-right corner where the game puts its own HUD chrome.
func place(viewport_size: Vector2, top_margin: float = 56.0) -> void:
	# `PanelContainer` sizes to content; measuring first keeps the placement
	# stable for a given string table.
	var measured: Vector2 = get_combined_minimum_size()
	reset_size()
	var size_now: Vector2 = size if size.y > 0.0 else measured
	var y: float = clampf((viewport_size.y - size_now.y) * 0.5, top_margin, maxf(top_margin,
		viewport_size.y - size_now.y - 8.0))
	position = Vector2(viewport_size.x - measured.x - 8.0, y)
