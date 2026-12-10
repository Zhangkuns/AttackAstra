extends RefCounted
## TutorActions: the four rebindable actions the overlay owns.
##
## Contract section 3 requires F6/F7/F8/F9 to be rebindable through
## `AstraInput`-style actions rather than hard-coded scancodes. Concretely:
##
## * The actions are ordinary Godot InputMap actions with stable names.
## * Defaults are installed only when the action does not already exist, so a
##   player (or a `[input]` block in the host project's `project.godot`) can bind
##   its own keys and we never stomp it. We also never remove or rebind an action
##   we did not create.
## * Nothing in this file reads a scancode at event time; the overlay asks
##   `InputMap.event_is_action(event, action)`, which is what makes rebinding work
##   without reloading the mod.
##
## The names are prefixed so they cannot collide with the game's own actions
## (`Confirm`, `Cancel`, `Move`, ... in src/input/AstraInput.gd).

const TOGGLE_OVERLAY := &"astra_tutor_toggle_overlay"
const RUN_COACH := &"astra_tutor_run_coach"
const CYCLE_MODE := &"astra_tutor_cycle_mode"
const TOGGLE_STRIP := &"astra_tutor_toggle_strip"

## F6 toggles the overlay, F7 runs Coach, F8 cycles the default mode, F9 hides
## the side strip -- the contract's assignments.
const DEFAULTS: Dictionary[StringName, Key] = {
	TOGGLE_OVERLAY: KEY_F6,
	RUN_COACH: KEY_F7,
	CYCLE_MODE: KEY_F8,
	TOGGLE_STRIP: KEY_F9,
}

const ALL: Array[StringName] = [TOGGLE_OVERLAY, RUN_COACH, CYCLE_MODE, TOGGLE_STRIP]

var _installed: Array[StringName] = []


## Install defaults for any action that is not already defined. Returns the
## names of the actions this call created, so the caller can report (and the
## smoke test can assert) that it does not overwrite existing bindings.
func install_defaults() -> Array[StringName]:
	_installed.clear()
	for action: StringName in ALL:
		if InputMap.has_action(action):
			continue
		InputMap.add_action(action, 0.2)
		var event := InputEventKey.new()
		event.physical_keycode = DEFAULTS[action]
		InputMap.action_add_event(action, event)
		_installed.append(action)
	return _installed.duplicate()


## Human-readable key label for the side strip, e.g. "F6".
## `event.as_text()` is locale-independent; we never build key names ourselves
## beyond hyphenating the modifier text Godot already produced.
func key_label(action: StringName) -> String:
	if not InputMap.has_action(action):
		return "?"
	var events: Array[InputEvent] = InputMap.action_get_events(action)
	if events.is_empty():
		return "?"
	return events[0].as_text()


func is_action_event(event: InputEvent, action: StringName) -> bool:
	if not InputMap.has_action(action) or event == null:
		return false
	if event is InputEventKey and event.echo:
		return false
	return event.is_action_pressed(action)


## Rebind at runtime, used by the smoke test and available for a future options
## UI. Kept explicit rather than automatic so nothing rebinds keys behind the
## player's back.
func rebind(action: StringName, key: Key) -> bool:
	if not InputMap.has_action(action):
		return false
	InputMap.action_erase_events(action)
	var event := InputEventKey.new()
	event.physical_keycode = key
	InputMap.action_add_event(action, event)
	return true


## Give back only what we created; leave the game's config untouched.
func uninstall() -> void:
	for action: StringName in _installed:
		if InputMap.has_action(action):
			InputMap.erase_action(action)
	_installed.clear()
