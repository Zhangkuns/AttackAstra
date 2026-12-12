extends Node
## TutorBootstrap: the one script that has to sit on disk next to the game binary.
##
## Why this file exists at all
## ---------------------------
## A resource pack cannot add an autoload to a running project. An autoload lives
## in the project's own `[autoload]` block, and a pack mounted with `--main-pack`
## does not merge its `project.godot` into the host's (verified: the host's
## `application/config/name` still wins with a pack mounted, and a pack-provided
## `[autoload]` is ignored). What does work is `[autoload]` in `override.cfg`:
## the ProjectSettings documentation says `override.cfg` overrides any project
## setting and is read from the executable's directory in an exported project.
## Verified against a deployed binary here: with the file, the declared autoload
## appears; remove the file, it does not. So the installer writes:
##
##   <game>/override.cfg
##     [autoload]
##     AstraTutorBootstrap="*res://astra_tutor/bootstrap/TutorBootstrap.gd"
##
##   <game>/astra_tutor/astra_tutor.pck
##   <game>/astra_tutor/astra_tutor.gdextension + libastra_tutor.so
##
## and this script does the rest.
##
## Two things it does NOT rely on, both verified not to work here:
##   1. The engine does not auto-scan for `.gdextension` files in a deployed build.
##      A `.gdextension` sitting in the game directory -- root or subdirectory -- is
##      never loaded on its own; `get_loaded_extensions()` comes back empty. It has
##      to be loaded explicitly through `GDExtensionManager`.
##   2. The native library cannot live inside the pack. `GDExtensionManager` ends up
##      in `dlopen`, which needs a real filesystem path; a library that exists only
##      inside a mounted pack fails with "Can't open dynamic library, file not
##      found". The `.so` therefore ships beside the `.gdextension`.
##
## No access control is bypassed by any of this. `override.cfg` and
## `load_resource_pack` are documented engine features, and loading an extension is
## a documented API call. A build that refuses either simply does not run the mod --
## that is a limitation, and it is described in README.md rather than worked around.

const SETTINGS_SECTION := "astra_tutor"
const DEFAULT_INSTALL_DIR := "astra_tutor"


func _enter_tree() -> void:
	# Nothing here may block startup. If any piece is missing we log once and get
	# out of the way so the game runs exactly as it would without the mod.
	var dir: String = OS.get_executable_path().get_base_dir()
	var install_dir: String = str(ProjectSettings.get_setting(
		"%s/install_dir" % SETTINGS_SECTION, DEFAULT_INSTALL_DIR))
	var root: String = dir.path_join(install_dir)

	var loaded_native: bool = _load_extension(root.path_join("astra_tutor.gdextension"))
	if not _mount_pack(root.path_join("astra_tutor.pck")):
		print("[AstraTutor] mod inactive: no pack at %s"
			% root.path_join("astra_tutor.pck"))
		return
	_install_autoload(loaded_native)


## Load the GDExtension if it is installed. Returns whether it is now loaded.
##
## The path passed to `load_extension` must be an absolute OS path. `res://` is not
## enough: in a deployed build `res://` resolves inside the pack, and `dlopen`
## cannot open a member of a pack. `globalize_path("res://x")` for a file that
## exists only inside a pack returns a path that does not exist on disk -- which is
## the exact failure this avoids by starting from `OS.get_executable_path()`.
func _load_extension(descriptor_path: String) -> bool:
	if not FileAccess.file_exists(descriptor_path):
		# Not an error: the mod is designed to run on the labelled mock without any
		# native code, which is what makes it testable on a machine with no compiler.
		print("[AstraTutor] no GDExtension at %s; running script-only" % descriptor_path)
		return false
	var manager: Object = Engine.get_singleton("GDExtensionManager")
	if manager == null:
		push_warning("AstraTutor: this build has no GDExtensionManager; running script-only")
		return false
	if bool(manager.call("is_extension_loaded", descriptor_path)):
		return true
	var result: int = manager.call("load_extension", descriptor_path)
	if result != OK:
		push_warning("AstraTutor: loading %s failed (%s); running script-only"
			% [descriptor_path, error_string(result)])
		return false
	print("[AstraTutor] GDExtension loaded from %s" % descriptor_path)
	return true


## Mount the pack over `res://`.
##
## `replace_files = false` keeps the game's own resources winning on any accidental
## path collision, which matters because this pack lands in the same `res://`
## namespace as the game.
func _mount_pack(pack_path: String) -> bool:
	if not FileAccess.file_exists(pack_path):
		return false
	var ok: bool = ProjectSettings.load_resource_pack(pack_path, false)
	if not ok:
		push_error("[AstraTutor] could not mount %s" % pack_path)
		return false
	print("[AstraTutor] mounted %s" % pack_path)
	return true


## Instantiate the tutor autoload from the mounted pack.
func _install_autoload(native_available: bool) -> void:
	var script_path := "res://src/AstraTutor.gd"
	if not ResourceLoader.exists(script_path):
		push_error("[AstraTutor] pack mounted but %s is missing from it" % script_path)
		return
	var script: Script = load(script_path) as Script
	if script == null:
		push_error("[AstraTutor] could not load %s" % script_path)
		return
	var tutor: Node = script.new()
	# Deliberately NOT named "AstraTutor": the contract's own class is
	# `AstraTutorNative`, and leaving the plain name free means an extension that
	# registers a singleton called `AstraTutor` stays resolvable. See the
	# backend-resolution comment in src/AstraTutor.gd.
	tutor.name = "AstraTutorAutoload"
	tutor.set("native_expected", native_available)
	# Deferred: the game's autoloads are still being added while we are in
	# `_enter_tree`, and the overlay wants a complete tree to attach to.
	get_tree().root.add_child.call_deferred(tutor)
	# Live capture is started from here because this is the only script that knows
	# where the installed artifacts are. Deferred for the same reason as the node
	# itself: `_ready` (which builds the overlay and resolves the backend) has not
	# run yet.
	_start_capture_when_ready.call_deferred(tutor, native_available)


## Start the live path after the autoload has finished `_ready`.
##
## Three things have to be true and each is reported separately, because "no hint
## appeared" is otherwise indistinguishable from "the model failed" or "the game was
## not in a battle":
##   1. a native backend resolved   (`native_available`)
##   2. a simulator library exists (`libastrals_sim.so` or `libastrals_sim.dylib`)
##   3. a policy graph exists       (`astra_tutor/tutor.onnx`)
## Any failure leaves the overlay on the labelled mock, which is the documented
## degradation -- nothing here can stop the game.
func _start_capture_when_ready(tutor: Node, native_available: bool) -> void:
	if tutor == null or not is_instance_valid(tutor):
		return
	var root: String = OS.get_executable_path().get_base_dir().path_join(
		str(ProjectSettings.get_setting("%s/install_dir" % SETTINGS_SECTION, DEFAULT_INSTALL_DIR)))
	if not native_available:
		print("[AstraTutor] live capture unavailable: no GDExtension (mock overlay)")
		return
	var library := "libastrals_sim.so"
	if OS.get_name() == "macOS":
		library = "libastrals_sim.dylib"
		# Resolve the bundled runtime before the first native ONNX session.
		var runtime := root.path_join("libonnxruntime.dylib")
		if OS.get_environment("ORT_DYLIB_PATH").is_empty() and FileAccess.file_exists(runtime):
			OS.set_environment("ORT_DYLIB_PATH", runtime)
	var simulator: String = str(ProjectSettings.get_setting(
		"%s/simulator_path" % SETTINGS_SECTION, root.path_join(library)))
	var policy: String = str(ProjectSettings.get_setting(
		"%s/policy_path" % SETTINGS_SECTION, root.path_join("tutor.onnx")))
	var critic: String = str(ProjectSettings.get_setting(
		"%s/critic_path" % SETTINGS_SECTION, root.path_join("tutor_critic.onnx")))
	if not FileAccess.file_exists(simulator):
		print("[AstraTutor] live capture unavailable: no simulator at %s" % simulator)
		return
	if not FileAccess.file_exists(policy):
		print("[AstraTutor] live capture unavailable: no policy graph at %s" % policy)
		return
	if not FileAccess.file_exists(critic):
		# Not a failure and not a limitation on Coach: v1 Coach's value comes from the
		# search's own hand-written leaf, not from a net, so a missing critic graph
		# changes what `q` would mean in a future version and nothing about whether the
		# search runs today. Saying so plainly stops a working feature from being read as
		# broken, which is what the old wording ("Coach stays unavailable") did.
		# The path is printed before it is cleared: the previous version cleared first and
		# printed an empty `%s`, which hid which artifact was missing.
		print("[AstraTutor] no critic graph at %s; Coach uses the search's own leaf value" % critic)
		critic = ""
	var started: bool = bool(tutor.call("start_live_capture", simulator, policy, critic))
	if started:
		print("[AstraTutor] live capture started: sim=%s policy=%s" % [simulator, policy])
	else:
		print("[AstraTutor] live capture refused: %s" % str(tutor.call("get_capture_reason")))


func _ready() -> void:
	var size: Variant = ProjectSettings.get_setting("astra_tutor/startup_window_size", null)
	if size is Vector2i and size.x > 0 and size.y > 0 and DisplayServer.get_name() != "headless":
		# RootScene applies the game's preset in _ready. Override it only once.
		await get_tree().process_frame
		var window := get_window()
		var usable := DisplayServer.screen_get_usable_rect(window.current_screen)
		if window.mode == Window.MODE_WINDOWED and usable.size.x >= size.x and usable.size.y >= size.y:
			window.content_scale_stretch = Window.CONTENT_SCALE_STRETCH_FRACTIONAL
			window.size = size
			window.position = usable.get_center() - window.size / 2
	queue_free()
