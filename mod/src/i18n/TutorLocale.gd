extends RefCounted
## TutorLocale: dictionary-backed string table for the overlay's own UI.
##
## The game's own translations come from its `localization/*.po` files and the
## `TranslationServer`. This class deliberately does NOT register a translation
## resource and does NOT touch `TranslationServer`: writing into the game's
## locale state from a resource pack would change game behaviour, and the
## contract forbids that (section 3: "Text follows the game locale"). It only
## *reads* the locale the game already resolved.
##
## Rules enforced here (contract section 3):
##
## 1. Every visible string is a whole, pre-translated template stored in
##    `res://src/i18n/<locale>.json`. Nothing is built by concatenating
##    translated fragments at runtime: a template may contain `{placeholders}`,
##    but the placeholders are filled with untranslated literals (numbers, unit
##    names from game data, formatted coordinates), never with another
##    translated string.
## 2. Lookup falls back to `en` for a missing key in any other locale.
## 3. A missing key in `en` is a hard error: `tr()` returns a visible marker and
##    records the key, so the smoke test can fail on it instead of shipping
##    half-translated UI.

const FALLBACK_LOCALE := "en"
const SUPPORTED_LOCALES: Array[String] = ["en", "zh"]

## Marker wrappers, so an unresolved key is visible in game and greppable in logs.
const MISSING_PREFIX := "<missing:"
const MISSING_SUFFIX := ">"

var _tables: Dictionary[String, Dictionary] = {}
var _missing_keys: Dictionary[String, bool] = {}
var _active_locale: String = FALLBACK_LOCALE
var _source: String = ""

## Load every shipped locale. `paths` maps a locale code to its JSON path so the
## same code works from `res://` here and from a test that wants to point at
## another table.
func load_tables(paths: Dictionary = {}) -> Error:
	var use: Dictionary = paths
	if use.is_empty():
		for code: String in SUPPORTED_LOCALES:
			use[code] = "res://src/i18n/%s.json" % code
	_tables.clear()
	_source = ""
	var problems: Array[String] = []
	for code: String in use.keys():
		var path: String = use[code]
		var parsed: Variant = _read_json(path)
		if parsed is not Dictionary:
			problems.append("%s (%s)" % [path, error_string(ERR_FILE_CORRUPT)])
			continue
		var table: Dictionary = parsed
		# Normalise to String keys: JSON gives us those already, but a caller may
		# hand-build a table in code.
		var flat: Dictionary = {}
		for k: Variant in table.keys():
			flat[str(k)] = str(table[k])
		_tables[code] = flat
		if _source.is_empty():
			_source = path.get_base_dir()
	if not problems.is_empty():
		push_error("AstraTutor i18n: unreadable locale table(s): %s" % ", ".join(problems))
		return ERR_FILE_CORRUPT
	if not _tables.has(FALLBACK_LOCALE):
		push_error("AstraTutor i18n: fallback locale '%s' is missing" % FALLBACK_LOCALE)
		return ERR_FILE_MISSING_DEPENDENCIES
	return OK

func _read_json(path: String) -> Variant:
	if not FileAccess.file_exists(path):
		return null
	var file: FileAccess = FileAccess.open(path, FileAccess.READ)
	if file == null:
		return null
	var text: String = file.get_as_text()
	file.close()
	var json := JSON.new()
	if json.parse(text) != OK:
		push_error("AstraTutor i18n: %s is not valid JSON: %s (line %d)"
			% [path, json.get_error_message(), json.get_error_line()])
		return null
	return json.data

## Choose the locale for the overlay. `requested` comes from the game
## (`PlayerPreferences.locale`, else `TranslationServer.get_locale()`).
## Accepts exact codes and region variants ("zh_CN", "zh-Hans", "zh_TW").
## Anything unsupported collapses to `en`, which is the contract's rule.
func set_locale(requested: String) -> String:
	var code: String = normalise_locale(requested)
	if not _tables.has(code):
		code = FALLBACK_LOCALE
	_active_locale = code
	return _active_locale

func get_locale() -> String:
	return _active_locale

func has_locale(code: String) -> bool:
	return _tables.has(normalise_locale(code))

## Region variants collapse to their base language: `zh_CN` and `zh_TW` both map
## to the shipped `zh` table. This is a deliberate v1 limitation (CONTRACT.md
## section 7 keeps non-English locales out of scope beyond `zh`), not an
## accident: we do not claim to distinguish simplified from traditional.
static func normalise_locale(requested: String) -> String:
	var raw: String = requested.strip_edges().to_lower()
	if raw.is_empty():
		return FALLBACK_LOCALE
	for separator: String in ["-", "_", ".", "@"]:
		var cut: int = raw.find(separator)
		if cut > 0:
			raw = raw.substr(0, cut)
	return raw

## Translate a whole template and fill its placeholders.
## `args` values are inserted as literals; they are never looked up again.
##
## Named `text()` rather than `tr()` on purpose: `Object.tr()` already exists with
## the signature `tr(StringName, StringName) -> String` (a `tr_n` shim), and
## shadowing it both warns and invites a call site that means one and gets the
## other. A distinct name makes the intent unambiguous at every call.
func text(key: String, args: Dictionary = {}) -> String:
	var template: String = _lookup(key)
	if template.is_empty():
		_missing_keys[key] = true
		return MISSING_PREFIX + key + MISSING_SUFFIX
	if args.is_empty():
		return template
	return template.format(args)

## Look up a key without formatting. Returns "" when unresolved.
func _lookup(key: String) -> String:
	var table: Dictionary = _tables.get(_active_locale, {})
	if table.has(key):
		return str(table[key])
	var fallback: Dictionary = _tables.get(FALLBACK_LOCALE, {})
	if fallback.has(key):
		return str(fallback[key])
	return ""

func has_key(key: String, locale: String = "") -> bool:
	var code: String = locale if not locale.is_empty() else _active_locale
	var table: Dictionary = _tables.get(normalise_locale(code), {})
	return table.has(key)

## Look up one key in one specific locale, without changing the active locale.
## Needed by the smoke test to compare placeholder sets across locales.
func text_for(key: String, locale: String) -> String:
	var table: Dictionary = _tables.get(normalise_locale(locale), {})
	if table.has(key):
		return str(table[key])
	var fallback: Dictionary = _tables.get(FALLBACK_LOCALE, {})
	if fallback.has(key):
		return str(fallback[key])
	return ""

func get_keys(locale: String = "") -> Array[String]:
	var code: String = locale if not locale.is_empty() else _active_locale
	var table: Dictionary = _tables.get(normalise_locale(code), {})
	var keys: Array[String] = []
	for k: Variant in table.keys():
		keys.append(str(k))
	keys.sort()
	return keys

func get_missing_keys() -> Array[String]:
	var keys: Array[String] = []
	for k: String in _missing_keys.keys():
		keys.append(k)
	keys.sort()
	return keys

func clear_missing_keys() -> void:
	_missing_keys.clear()

## Keys that exist in the fallback table but not in `locale`. This is what makes
## a half-finished translation fail the smoke test instead of silently showing
## English inside a Chinese UI.
func missing_in(locale: String) -> Array[String]:
	var code: String = normalise_locale(locale)
	var fallback: Dictionary = _tables.get(FALLBACK_LOCALE, {})
	var table: Dictionary = _tables.get(code, {})
	var out: Array[String] = []
	for k: Variant in fallback.keys():
		var key: String = str(k)
		if not table.has(key):
			out.append(key)
	out.sort()
	return out

## Keys present in `locale` but not in the fallback: dead weight or a typo.
func extra_in(locale: String) -> Array[String]:
	var code: String = normalise_locale(locale)
	var fallback: Dictionary = _tables.get(FALLBACK_LOCALE, {})
	var table: Dictionary = _tables.get(code, {})
	var out: Array[String] = []
	for k: Variant in table.keys():
		var key: String = str(k)
		if not fallback.has(key):
			out.append(key)
	out.sort()
	return out

func get_source_dir() -> String:
	return _source
