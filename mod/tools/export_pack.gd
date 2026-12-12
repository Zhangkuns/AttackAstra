extends SceneTree
## export_pack.gd -- write astra_tutor.pck from the files listed in project.godot.
##
## Run it with:
##   godot --headless --path mod --script res://tools/export_pack.gd -- --out build/astra_tutor.pck
##
## `PCKPacker` is a documented engine class (`pck_start`, `add_file`, `flush`). It
## writes a pack that the engine mounts with `ProjectSettings.load_resource_pack`
## and with `--main-pack`.
##
## Every file is read with `FileAccess` first: `add_file` reports OK even when the
## source is empty, so a typo in the list would otherwise ship a pack with a
## missing script and the failure would surface as a confusing runtime error in
## the game. This script fails loudly instead.

const MIN_PLAUSIBLE_BYTES := 32
const CAMP_CATALOG := "res://src/capture/legend-camp-catalog.json"


func _source(path: String) -> String:
	if path == CAMP_CATALOG:
		return ProjectSettings.globalize_path("res://").path_join("../data/legend-camp-catalog.json").simplify_path()
	return path


func _init() -> void:
	var out_path: String = "res://build/astra_tutor.pck"
	var args: PackedStringArray = OS.get_cmdline_user_args()
	for i: int in args.size():
		if args[i] == "--out" and i + 1 < args.size():
			out_path = args[i + 1]
	if out_path.begins_with("res://") or out_path.begins_with("user://"):
		out_path = ProjectSettings.globalize_path(out_path)
	elif out_path.is_absolute_path():
		pass
	else:
		# A bare relative path is resolved against the project root, which is what
		# a caller typing `--out build/x.pck` expects.
		out_path = ProjectSettings.globalize_path("res://").path_join(out_path)
	# `globalize_path` already returns an absolute path for res://, so the old
	# unconditional path_join produced `<project>//<project>/build/...` -- a doubled
	# path that still happened to work because `DirAccess.make_dir_recursive_absolute`
	# created it. Fixed, and the pack is now written where `--out` says.

	var files: PackedStringArray = _pack_files()
	if files.is_empty():
		_fail("no pack_files configured in project.godot under [astra_tutor]")
		return

	var missing: Array[String] = []
	var total_bytes := 0
	for path: String in files:
		if not FileAccess.file_exists(_source(path)):
			missing.append("%s (missing)" % path)
			continue
		var size: int = FileAccess.get_file_as_bytes(_source(path)).size()
		if size < MIN_PLAUSIBLE_BYTES:
			missing.append("%s (%d bytes, suspiciously small)" % [path, size])
			continue
		total_bytes += size
	if not missing.is_empty():
		_fail("pack cannot be built:\n  " + "\n  ".join(missing))
		return

	DirAccess.make_dir_recursive_absolute(out_path.get_base_dir())
	var packer := PCKPacker.new()
	var err: Error = packer.pck_start(out_path)
	if err != OK:
		_fail("pck_start(%s) failed: %s" % [out_path, error_string(err)])
		return
	for path: String in files:
		err = packer.add_file(path, _source(path))
		if err != OK:
			_fail("add_file(%s) failed: %s" % [path, error_string(err)])
			return
	err = packer.flush()
	if err != OK:
		_fail("flush() failed: %s" % error_string(err))
		return

	var written: int = FileAccess.get_file_as_bytes(out_path).size()
	print("ASTRA_TUTOR_PACK_OK")
	print("  path: %s" % out_path)
	print("  files: %d" % files.size())
	print("  source bytes: %d" % total_bytes)
	print("  pack bytes: %d" % written)
	for path: String in files:
		print("  + %s" % path)
	quit(0)


func _pack_files() -> PackedStringArray:
	if not ProjectSettings.has_setting("astra_tutor/pack_files"):
		return PackedStringArray()
	var setting: Variant = ProjectSettings.get_setting("astra_tutor/pack_files")
	if setting is PackedStringArray:
		return setting
	if setting is Array:
		var out := PackedStringArray()
		for item: Variant in setting:
			out.append(str(item))
		return out
	return PackedStringArray()


func _fail(message: String) -> void:
	printerr("ASTRA_TUTOR_PACK_FAILED")
	printerr(message)
	quit(1)
