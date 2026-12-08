"""Build and check the actuated, unanimated Life body using Godot's Y-up coordinates."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def vals(x):
    return " ".join(f"{v:.10g}" for v in x)


def build(data):
    if data["schema"] != 1 or data["coordinates"] != "godot_y_up":
        raise ValueError("Expected the version 1 Godot Y-up rig")
    scene = ET.Element("mujoco", model="life_angelina_body")
    ET.SubElement(scene, "compiler", angle="degree")
    ET.SubElement(scene, "option", timestep="0.004", gravity="0 -9.81 0", integrator="implicitfast")
    world = ET.SubElement(scene, "worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 .1",
                  quat="0.7071067812 -0.7071067812 0 0", contype="1", conaffinity="2",
                  friction=".98 .01 .001")
    motors = ET.SubElement(scene, "actuator")
    lookup = {b["id"]: b for b in data["bodies"]}
    children = {i: [] for i in lookup}
    for link in data["joints"]:
        children[link["a"]].append(link)
    seen = []

    def add_body(parent, idx, link=None):
        if idx in seen:
            raise ValueError("Body has more than one parent")
        seen.append(idx)
        src = lookup[idx]
        pos = np.array(src["pos"])
        # The Godot builder initializes all body frames unrotated; geometry has its own rotation.
        if not np.allclose(src["quat"], [1, 0, 0, 0]):
            raise ValueError("Non-identity body frame needs an explicit basis transform")
        rel = pos if link is None else pos - lookup[link["a"]]["pos"]
        node = ET.SubElement(parent, "body", name=src["name"], pos=vals(rel))
        if link is None:
            ET.SubElement(node, "freejoint", name="free_pelvis")
        else:
            anchor = np.array(link["anchor"]) - pos
            for axis, (low, high, effort) in enumerate(zip(link["lo"], link["hi"], link["effort"])):
                if effort <= 0:
                    if low != 0 or high != 0:
                        raise ValueError("Passive unlocked axis cannot be omitted")
                    continue
                name = f"{src['name']}_{'xyz'[axis]}"
                ET.SubElement(node, "joint", name=name, type="hinge", pos=vals(anchor),
                              axis=vals(np.eye(3)[axis]), range=vals([low, high]),
                              limited="true", damping=".35", armature=".009")
                ET.SubElement(motors, "motor", name=f"{name}_motor", joint=name, gear=vals([effort]),
                              ctrllimited="true", ctrlrange="-1 1")
        geo = src["geom"]
        # Existing Godot prototype collides with floor only, not with itself.
        ET.SubElement(node, "geom", name=f"{src['name']}_collider", type=geo["type"], pos=vals(geo["pos"]),
                      quat=vals(geo["quat"]), size=vals(geo["size"]), mass=vals([src["mass"]]),
                      contype="2", conaffinity="1", friction=".95 .01 .001")
        for child in children[idx]:
            add_body(node, child["b"], child)

    add_body(world, data["root"])
    if set(seen) != set(lookup):
        raise ValueError("Disconnected physical body")
    # Traversal order can differ from Godot's insertion order; keep controller channels explicit.
    by_joint = {m.get("joint"): m for m in motors}
    motors[:] = [by_joint[f"{lookup[j['b']]['name']}_{'xyz'[axis]}"]
                 for j in data["joints"] for axis, effort in enumerate(j["effort"]) if effort > 0]
    return ET.tostring(scene, encoding="unicode")


def verify(data, xml):
    model = mujoco.MjModel.from_xml_string(xml)
    state = mujoco.MjData(model)
    expected_dofs = 6 + data["motor_count"]
    if (model.nbody, model.nv, model.nu) != (len(data["bodies"]) + 1, expected_dofs, data["motor_count"]):
        raise AssertionError("Wrong number of parts or controls")
    mujoco.mj_forward(model, state)
    error = max(np.linalg.norm(state.body(b["name"]).xpos - b["pos"]) for b in data["bodies"])
    if error > 1e-7:
        raise AssertionError(f"Neutral geometry shifted: {error} m")
    # Free body movement, actual contacts, no standing aid; deterministic commands for this check.
    rng = np.random.default_rng(4621)
    sole_ids = {model.geom(f"{data['bodies'][i]['name']}_collider").id for i in data["feet"]}
    ground = model.geom("ground").id
    contacts = set()
    for _ in range(1200):
        state.ctrl[:] = rng.uniform(-.04, .04, model.nu)
        mujoco.mj_step(model, state)
        if not np.all(np.isfinite(state.qpos)) or not np.all(np.isfinite(state.qvel)):
            raise AssertionError("Simulation produced non-finite states")
        for c in state.contact:
            pair = {c.geom1, c.geom2}
            if ground in pair:
                contacts |= pair & sole_ids
    if contacts != sole_ids:
        raise AssertionError("Both feet must register floor contact")
    if any(w.number for w in state.warning):
        raise AssertionError("MuJoCo reported numerical warnings")
    return {"visual_bones": data["visual_bones"], "physical_bodies": model.nbody - 1,
            "powered_axes": model.nu, "unpowered_root_dofs": model.nv - model.nu,
            "neutral_position_max_error_m": float(error), "foot_colliders_contacted": len(contacts),
            "steps_checked": 1200, "training_run": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rig", type=Path)
    parser.add_argument("--xml", type=Path)
    args = parser.parse_args()
    description = json.loads(args.rig.read_text())
    result = build(description)
    report = verify(description, result)
    if args.xml:
        args.xml.write_text(result + "\n")
    print(json.dumps(report, indent=2))
