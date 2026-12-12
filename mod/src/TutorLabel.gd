extends RefCounted
## TutorLabel: turn a contract action id into a whole, translated label.
##
## Contract section 3 forbids building a visible string by concatenating
## translated fragments at runtime. The pattern followed here is the one that
## satisfies it: pick ONE whole template per action class from the table
## (`label.use_skill`, `label.summon_cast`, ...), then fill its placeholders with
## literals that are not translated at all -- numbers from game data, formatted
## coordinates, and job names that come from the game's own data files.
##
## Action encoding (README.md, "Legend actions"):
##   0            end turn
##   1..93        1 + actor*31 + tile  -> use basic skill on a tile
##   94           continue camp
##   95..106      draft champion
##   107..109     draft leader
##   110..113     camp reward open/skip
##   114..116     summon picks
##   117..119     upgrade picks
##   120..215     scroll replacement: 120 + (side*16 + replace)*3 + discard
##   216..219     scroll casts: 216 + scroll_slot
##   220..591     summon casts: 220 + (champion_slot*4 + summon_slot)*31 + tile

const TILE_COUNT := 31

## Same 31 tiles, same order the simulator uses (`data/legend-later-maps.json`
## `tiles[].pos`, which is also the tile order in the 448-field observation).
## Board coordinates are (x, y) where y runs negative-to-positive from the top
## rank; the game's `Map` is a TileMapLayer using the same (x, y) pair, so this
## table is what lets an action id point at a real `MapTile`.
const TILE_COORDS: Array[Vector2i] = [
	Vector2i(1, -3), Vector2i(2, -3), Vector2i(3, -3), Vector2i(4, -3),
	Vector2i(1, -2), Vector2i(2, -2), Vector2i(3, -2), Vector2i(4, -2), Vector2i(5, -2),
	Vector2i(1, -1), Vector2i(2, -1), Vector2i(3, -1), Vector2i(4, -1),
	Vector2i(1, 0), Vector2i(2, 0), Vector2i(3, 0), Vector2i(4, 0), Vector2i(5, 0),
	Vector2i(1, 1), Vector2i(2, 1), Vector2i(3, 1), Vector2i(4, 1),
	Vector2i(1, 2), Vector2i(2, 2), Vector2i(3, 2), Vector2i(4, 2), Vector2i(5, 2),
	Vector2i(1, 3), Vector2i(2, 3), Vector2i(3, 3), Vector2i(4, 3),
]

## Acting-unit slots are 0..2 in the action encoding (1 + actor*31 + tile has a
## range of 93 = 3 * 31). The observation orders the party's champions first, so
## slot i is champion i of the player's team.
const ACTOR_SLOTS := 3


static func tile_index_to_coords(tile_index: int) -> Vector2i:
	if tile_index < 0 or tile_index >= TILE_COORDS.size():
		return Vector2i(-1, -1)
	return TILE_COORDS[tile_index]


static func coords_to_tile_index(coords: Vector2i) -> int:
	return TILE_COORDS.find(coords)


## True when this action id addresses a board tile (a basic skill or a summon),
## which is what the overlay needs to know to anchor a ring on the board rather
## than on a card.
static func anchor_kind(action: int) -> String:
	if action == 0:
		return "turn"
	if action >= 1 and action <= 93:
		return "unit"
	if action == 94:
		return "camp"
	if action >= 95 and action <= 119:
		return "card"
	if action >= 120 and action <= 215:
		return "card"
	if action >= 216 and action <= 219:
		return "strip"
	if action >= 220 and action <= 591:
		return "unit"
	return "unknown"


## The tile an action points at, or Vector2i(-1, -1) when it points at no tile.
static func anchor_tile(action: int) -> Vector2i:
	if action >= 1 and action <= 93:
		return tile_index_to_coords((action - 1) % TILE_COUNT)
	if action >= 220 and action <= 591:
		return tile_index_to_coords((action - 220) % TILE_COUNT)
	return Vector2i(-1, -1)


## The acting unit's slot for unit actions, else -1.
static func actor_slot(action: int) -> int:
	if action >= 1 and action <= 93:
		return (action - 1) / TILE_COUNT
	if action >= 220 and action <= 591:
		return (action - 220) / TILE_COUNT / 4
	return -1


## Prefer the active game's translation (including renamed abilities).
static func display_name(data: Object) -> String:
	if data == null:
		return ""
	var value: Variant = data.call("tr_name") if data.has_method("tr_name") else data.get("name")
	if value != null and not str(value).strip_edges().is_empty():
		return str(value).strip_edges()
	var id: Variant = data.get("id")
	return str(id).trim_suffix("_JOB").capitalize() if id != null else ""


static func live_names(units: Array, spells: Array) -> Dictionary:
	var names := {}
	for slot in mini(ACTOR_SLOTS, units.size()):
		var unit: Object = units[slot]
		var job: Object = unit.get("job")
		if job == null:
			continue
		names["actor:%d" % slot] = display_name(job)
		var skill: Object = unit.get("skill")
		var data: Object = skill.get("data") if skill != null else null
		names["skill:%d" % slot] = display_name(data if data != null else job.get("skill_data"))
		var summons: Variant = unit.get("summon_skills")
		if summons is Array:
			for i in mini(4, summons.size()):
				if summons[i] != null:
					names["summon:%d:%d" % [slot, i]] = display_name(summons[i].get("data"))
	for i in mini(4, spells.size()):
		if spells[i] != null:
			names["scroll:%d" % i] = display_name(spells[i].get("spell_data"))
	return names


## Build the label through whole templates. Slots are zero-based internally.
static func action_label(action: int, locale: RefCounted, names: Dictionary = {}) -> String:
	if locale == null:
		return str(action)
	var camp: Variant = names.get("camp", {}).get(action)
	if camp is Array:
		return "%s: %s" % camp # translated owner and passive / summon
	if camp is String and not camp.is_empty():
		# The replacement modal asks what to discard, not what to keep.
		return "× %s" % camp if action >= 120 else camp
	if names.has("offers"):
		if action == 113:
			return locale.text("label.reward_skip")
		if action >= 120 and action < 216:
			var side := int(action >= 168)
			var group: Array = names.offers[side]
			var replace := ((action - 120) / 3) & 15
			var drop := (action - 120) % 3
			var keep: Array[String] = []
			var slots: Array[String] = []
			for i in group.size():
				if not (drop & (1 << i)):
					keep.append(group[i])
			for i in 4:
				if replace & (1 << i):
					slots.append(str(i + 1))
			if keep.is_empty():
				return locale.text("label.reward_skip")
			return locale.text("label.reward_take" if slots.is_empty() else "label.reward_swap",
				{"scroll": " + ".join(keep), "slot": ",".join(slots)})
	if action == 0:
		return locale.text("label.end_turn")
	if action >= 1 and action <= 93:
		var tile: int = (action - 1) % TILE_COUNT
		var coords: Vector2i = tile_index_to_coords(tile)
		var slot: int = actor_slot(action)
		var actor: String = _actor(slot, locale, names)
		var skill: String = names.get("skill:%d" % slot, "")
		return locale.text("label.use_skill", {
			"actor": actor, "skill": skill if not skill.is_empty() else locale.text("label.skill"),
			"x": coords.x, "y": coords.y,
		})
	if action == 94:
		return locale.text("label.camp_continue")
	if action >= 95 and action <= 106:
		return locale.text("label.draft_pick", {"slot": action - 94})
	if action >= 107 and action <= 109:
		return locale.text("label.draft_pick", {"slot": action - 106})
	if action >= 110 and action <= 113:
		return locale.text("label.camp_option", {"slot": action - 109})
	if action >= 114 and action <= 116:
		return locale.text("label.summon_pick", {"slot": action - 113})
	if action >= 117 and action <= 119:
		return locale.text("label.upgrade_pick", {"slot": action - 116})
	if action >= 120 and action <= 215:
		return locale.text("label.scroll_replace", {"slot": action - 119})
	if action >= 216 and action <= 219:
		var scroll: String = names.get("scroll:%d" % (action - 216), "")
		if not scroll.is_empty():
			return locale.text("label.named_scroll", {"slot": action - 215, "scroll": scroll})
		return locale.text("label.scroll_cast", {"slot": action - 215})
	if action >= 220 and action <= 591:
		var offset: int = action - 220
		var tile: int = offset % TILE_COUNT
		var coords: Vector2i = tile_index_to_coords(tile)
		var slot: int = actor_slot(action)
		var index: int = (offset / TILE_COUNT) % 4
		var summon: String = names.get("summon:%d:%d" % [slot, index], "")
		return locale.text("label.summon_cast", {
			"actor": _actor(slot, locale, names), "slot": index + 1,
			"summon": summon, "x": coords.x, "y": coords.y,
		})
	return locale.text("label.unknown", {"action": action})


static func _actor(slot: int, locale: RefCounted, names: Dictionary) -> String:
	var actor: String = names.get("actor:%d" % slot, "")
	return actor if not actor.is_empty() else locale.text("label.hero", {"slot": slot + 1})
