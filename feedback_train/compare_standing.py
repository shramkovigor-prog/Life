"""Paired ten-second standing trials on both published bodies, with frozen actors."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO

import train_still as t

SEEDS = tuple(range(135000, 135020))
Q = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
AXES = "xyz"


def a_motor_order(model):
    return tuple(model.joint(j).name for j in model.actuator_trnid[:, 0])


def key(motor_id):
    a, i = motor_id.rsplit("/", 1)
    return a.rsplit("/", 1)[-1] + "_" + AXES[int(i)]


def vals(v):
    return " ".join(f"{x:.15g}" for x in v)


def numbers(s):
    return np.fromstring(s, sep=" ")


def b_xml_to_y_up(xml, a_order):
    """Rotate XML (including joint directions) and normalize actuator interface."""
    root = ET.fromstring(xml)
    option = root.find("option")
    option.set("gravity", vals(Q.T @ numbers(option.get("gravity"))))
    for body in root.findall(".//body"):
        body.set("pos", vals(Q.T @ numbers(body.get("pos"))))
    root.find(".//freejoint").set("name", "free_pelvis")
    for j in root.findall(".//joint"):
        src, idx = j.get("name").rsplit("_", 1)
        j.set("name", src + "_" + AXES[int(idx)])
        j.set("axis", vals(Q.T @ numbers(j.get("axis"))))
    for geo in root.findall(".//geom"):
        kind = geo.get("type")
        if kind == "plane":
            geo.set("name", "ground")
            geo.set("quat", vals([np.sqrt(.5), -np.sqrt(.5), 0, 0]))
        elif kind == "capsule":
            geo.set("fromto", vals((numbers(geo.get("fromto")).reshape(2, 3) @ Q).ravel()))
        elif kind == "box":
            geo.set("pos", vals(Q.T @ numbers(geo.get("pos"))))
            geo.set("size", vals(np.abs(Q.T) @ numbers(geo.get("size"))))
        else:
            raise ValueError(kind)
    for body in root.findall(".//body"):
        body.find("geom").set("name", body.get("name") + "_collider")
    actuators = root.find("actuator")
    by_joint = {}
    for motor in actuators:
        src, idx = motor.get("joint").rsplit("_", 1)
        name = src + "_" + AXES[int(idx)]
        lo, hi = numbers(motor.get("ctrlrange"))
        assert lo == -hi and hi > 0 and float(motor.get("gear")) == 1
        motor.set("joint", name)
        motor.set("name", name + "_motor")
        motor.set("gear", vals([hi]))
        motor.set("ctrlrange", "-1 1")
        by_joint[name] = motor
    assert set(by_joint) == set(a_order)
    actuators[:] = [by_joint[name] for name in a_order]
    return ET.tostring(root, encoding="unicode")


class ActorB:
    def __init__(self, directory):
        raw = json.loads((directory / "actor_weights.json").read_text())
        self.order = tuple(key(x) for x in raw["motor_ids"])
        self.layers = [(np.asarray(x["weight"], dtype=np.float32), np.asarray(x["bias"], dtype=np.float32))
                       for x in raw["layers"]]
        self.limits = np.asarray(raw["torque_limits"])
        # Verify the JSON actor against the published checkpoint, without training.
        saved = PPO.load(directory / "best_policy.zip", device="cpu")
        rng = np.random.default_rng(9924)
        obs = rng.normal(0., .35, (32, 142)).astype(np.float32)
        np.testing.assert_allclose(np.stack([self.raw(x) for x in obs]), saved.predict(obs, deterministic=True)[0],
                                   atol=2e-6, rtol=2e-6)

    def raw(self, x):
        x = np.asarray(x, dtype=np.float32)
        assert x.shape == (142,)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i != len(self.layers) - 1:
                x = np.tanh(x)
        return np.clip(x, -1., 1.)

    def bind(self, env):
        # All BODY hinge angles refer to the same named anatomical axis; only the
        # root/COM vectors and quaternion vector rotate between world bases.
        a_order = a_motor_order(env.model)
        if len(set(self.order)) != 39 or set(a_order) != set(self.order):
            raise ValueError("The motor contracts do not match")
        a2b = np.array([a_order.index(n) for n in self.order])
        q = env.qidx[a2b]
        v = env.vidx[a2b]
        np.testing.assert_allclose(env.model.actuator_gear[a2b, 0], self.limits, rtol=0, atol=1e-8)

        def observe():
            d = env.state
            mj.mj_subtreeVel(env.model, d)
            com = Q @ d.subtree_com[env.body]
            velocity = Q @ d.subtree_linvel[env.body]
            feet = d.geom_xpos[list(env.soles)] @ Q.T
            center = feet[:, :2].mean(axis=0)
            cap = com[:2] + velocity[:2] / np.sqrt(9.81 / max(com[2], .3))
            root = np.r_[0., 0., d.qpos[1] - env.height, d.qpos[3], Q @ d.qpos[4:7]]
            dq = np.r_[Q @ d.qvel[:3], Q @ d.qvel[3:6]]
            contact, _ = env._contacts()
            return np.clip(np.r_[root, dq*.25, d.qpos[q], d.qvel[v]*.15, env.previous[a2b],
                                 com[:2]-center, com[2]-env.height, velocity*.4, (cap-center)*3,
                                 feet[:,2]-.045, contact], -10., 10.).astype(np.float32)

        def control(_):
            # Both actors use the same available torque envelope; each retains its
            # own inference gain. B may use the full 100% vs A's trained 75%.
            actions = np.empty(39, dtype=np.float32)
            actions[a2b] = self.raw(observe())
            return actions
        return control


def evaluate(xml, actor, regime):
    # Same data reset, floor friction, optional impulse, success rule, and runtime
    # for A/B on each physical body. These are never-used test seeds.
    env = t.Balance(xml, regime)
    env.push_start = 75
    if isinstance(actor, ActorB):
        act = actor.bind(env)
        t.ACTION_SCALE = 1.
    else:
        t.ACTION_SCALE = .75
        act = lambda obs: actor.predict(obs, deterministic=True)[0]
    rows = []
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        for step in range(1, 501):
            obs, _, terminated, truncated, info = env.step(act(obs))
            if terminated or truncated:
                break
        rows.append({"seed": seed, "seconds": round(step*env.dt, 4), "success": not terminated and truncated,
                     "reason": info["reason"], "peak_foot_m": info["peak_foot_m"],
                     "peak_pelvis_m": info["peak_drift_m"], "reached_push": bool(env.push_applied)})
    return {"successes": sum(x["success"] for x in rows), "trials": len(rows),
            "avg_seconds": float(np.mean([x["seconds"] for x in rows])),
            "avg_peak_foot_cm": float(np.mean([x["peak_foot_m"] for x in rows])*100),
            "reached_push": sum(x["reached_push"] for x in rows), "rows": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--out", default=Path("comparison.json"), type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    t.HORIZON = 500
    a_xml = (args.a / "angelina.xml").read_text()
    raw_b = (args.b / "angelina_physics.xml").read_text()
    b_xml = b_xml_to_y_up(raw_b, a_motor_order(mj.MjModel.from_xml_string(a_xml)))
    # Pure coordinate change: all published neutral body centers must agree.
    old = mj.MjModel.from_xml_string(raw_b); new = mj.MjModel.from_xml_string(b_xml)
    z = mj.MjData(old); y = mj.MjData(new)
    mj.mj_forward(old, z); mj.mj_forward(new, y)
    np.testing.assert_allclose(z.xpos[1:], y.xpos[1:] @ Q.T, atol=1e-9, rtol=0)
    np.testing.assert_allclose(z.geom_xpos[1:], y.geom_xpos[1:] @ Q.T, atol=1e-9, rtol=0)
    np.testing.assert_allclose(old.body_mass, new.body_mass, atol=1e-9, rtol=0)
    a = PPO.load(args.a / "balance_policy.zip", device="cpu")
    b = ActorB(args.b)
    result = {"held_out_seeds": list(SEEDS), "duration_s": 10, "max_foot_cm": 8, "max_pelvis_cm": 15,
              "push": {"force_n": 30, "start_s": 1.5, "duration_s": .1},
              "original_xml_sha256": {k: hashlib.sha256(x.encode()).hexdigest()
                                       for k,x in (("godot",a_xml),("approximate",raw_b))},
              "evaluation": {}}
    for name, xml in (("godot", a_xml), ("approximate", b_xml)):
        result["evaluation"][name] = {}
        for mode in ("quiet", "push"):
            scores = {n: evaluate(xml, actor, mode) for n, actor in (("A",a),("B",b))}
            result["evaluation"][name][mode] = scores
            print(name, mode, json.dumps({k: {i:j for i,j in v.items() if i!="rows"}
                                          for k,v in scores.items()}), flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
