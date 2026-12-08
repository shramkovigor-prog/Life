extends SceneTree
# Runs in the extracted, original Life_Motor_AI_Predictive_002 project.
const Angelina = preload("res://angelina.gd")
class MeasuredAvatar extends "res://physical_avatar.gd":
	var ground_lift: float = 0.0
	func reset_body() -> void:
		ground_lift = initial[feet[0]].origin.y - bodies[feet[0]].global_position.y
		super.reset_body()

func _initialize() -> void:
	call_deferred("_export")

func _vec(v: Vector3) -> Array[float]:
	return [v.x, v.y, v.z]

func _quat(b: Basis) -> Array[float]:
	var q := b.get_rotation_quaternion().normalized()
	return [q.w, q.x, q.y, q.z]

func _export() -> void:
	var destination := OS.get_cmdline_user_args()
	if destination.size() != 1:
		printerr("Usage: --script res://export_rig.gd -- /absolute/path/rig.json")
		quit(2)
		return
	var avatar := Angelina.new()
	root.add_child(avatar)
	var physical := MeasuredAvatar.new()
	root.add_child(physical)
	physical.build(avatar)
	var bodies := []
	var joints := []
	var anchors: Array[Vector3] = []
	for child in physical.get_children():
		if child is Generic6DOFJoint3D:
			anchors.append(child.global_position)
	assert(anchors.size() == physical.joints.size())
	for i in range(physical.bodies.size()):
		var body := physical.bodies[i]
		var collider := body.get_child(0) as CollisionShape3D
		var shape := collider.shape
		var geo := {"pos": _vec(collider.position), "quat": _quat(collider.basis)}
		if shape is BoxShape3D:
			geo.merge({"type": "box", "size": _vec(shape.size * 0.5)})
		elif shape is CapsuleShape3D:
			geo.merge({"type": "capsule", "size": [shape.radius, maxf(0.00001, (shape.height - 2.0*shape.radius) * 0.5)]})
		else:
			printerr("Unsupported collider: ", shape)
			quit(3)
			return
		bodies.append({"id": i, "name": str(body.name), "mass": body.mass, "pos": _vec(physical.initial[i].origin), "quat": _quat(physical.initial[i].basis), "geom": geo})
	for i in range(physical.joints.size()):
		var j: Dictionary = physical.joints[i]
		# Source bodies were lifted together after the joints were installed.
		# Derive their neutral anchor with the same common shift.
		var lift: float = physical.ground_lift
		joints.append({"a": j.a, "b": j.b, "anchor": _vec(anchors[i] + Vector3.UP * lift), "lo": _vec(j.lo), "hi": _vec(j.hi), "effort": _vec(j.effort)})
	var data := {"schema": 1, "coordinates": "godot_y_up", "visual_bones": avatar.rig.skeleton.get_bone_count(), "root": physical.pelvis_id, "feet": physical.feet, "motor_count": physical.outputs, "bodies": bodies, "joints": joints}
	var output := FileAccess.open(destination[0], FileAccess.WRITE)
	if output == null:
		printerr("Could not open export destination")
		quit(4)
		return
	output.store_string(JSON.stringify(data, "  ", true, true) + "\n")
	output.close()
	quit()

