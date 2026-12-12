extends Node
## Test copy only. Player reads these flags before accessing Steam saves.

var is_steam_running := false
var is_steam_cloud_enabled := false


func _enter_tree() -> void:
	print("[TutorTest] offline user_dir=", OS.get_user_data_dir())


func set_achievement(_achievement: Variant) -> void:
	pass
