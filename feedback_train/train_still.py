"""PPO standing curriculum: no stepping, no root support, actual foot contacts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "motor_cloud_support"))
from mujoco_rig import build  # noqa: E402

FRAME_SKIP = 5
HORIZON = 250
MAX_FOOT_TRAVEL = .08
MAX_PELVIS_TRAVEL = .15
ACTION_SCALE = .75
VALIDATION = tuple(range(75000, 75008))
HOLDOUT = tuple(range(91000, 91020))
FEEDBACK_FILE = Path(__file__).with_name("feedback_still.json")
WEIGHTS = json.loads(FEEDBACK_FILE.read_text())


class Balance(gym.Env):
    """Controller only sends normalized torques to actuators; pelvis is free."""

    def __init__(self, xml, regime="train"):
        super().__init__()
        self.regime = regime
        self.model = m = mujoco.MjModel.from_xml_string(xml)
        self.state = mujoco.MjData(m)
        self.body = m.body("Pelvis").id
        self.ground = m.geom("ground").id
        self.soles = tuple(m.geom(f"Foot{s}_collider").id for s in "LR")
        self.hinges = m.actuator_trnid[:, 0]
        self.qidx = m.jnt_qposadr[self.hinges]
        self.vidx = m.jnt_dofadr[self.hinges]
        self.dt = m.opt.timestep * FRAME_SKIP
        self.height = float(m.qpos0[1])
        self.head = m.body("Head").id
        self.action_space = spaces.Box(-1.0, 1.0, shape=(m.nu,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(22 + m.nu * 3,), dtype=np.float32)
        self.previous = np.zeros(m.nu, dtype=np.float32)
        self.neutral_friction = m.geom_friction[self.ground, 0]
        self.count = 0
        self.base = np.zeros(2)
        self.sole_start = np.zeros((2, 2))
        self.difficulty = 0.0
        self.push_start = 75

    def _contacts(self):
        grounded = np.zeros(2, dtype=np.float32)
        other = False
        for c in self.state.contact:
            if c.geom1 != self.ground and c.geom2 != self.ground:
                continue
            g = c.geom1 if c.geom2 == self.ground else c.geom2
            if g in self.soles:
                grounded[self.soles.index(g)] = 1
            else:
                other = True
        return grounded, other

    def _upright(self):
        return self.state.xmat[self.body].reshape(3, 3)[:, 1]

    def _sole_xy(self):
        return self.state.geom_xpos[list(self.soles)][:, [0, 2]]

    def _capture_offset(self, feet):
        d = self.state
        sole_xy = self._sole_xy()
        grounded = feet.astype(bool)
        support = sole_xy[grounded].mean(axis=0) if np.any(grounded) else sole_xy.mean(axis=0)
        mujoco.mj_subtreeVel(self.model, d)
        com = d.subtree_com[self.body]
        planar_vel = d.subtree_linvel[self.body, [0, 2]]
        return com[[0, 2]] + planar_vel * np.sqrt(max(.25, com[1]) / 9.81) - support

    def _observe(self, feet):
        d = self.state
        return np.concatenate((
            [d.qpos[1] - self.height], d.qpos[[0, 2]] - self.base,
            self._upright(), d.qvel[:3], d.qvel[3:6] * .25,
            [float(feet.sum()) * .5], feet,
            5 * (self._sole_xy() - self.sole_start).reshape(-1),
            5 * self._capture_offset(feet), [np.hypot(d.qvel[0], d.qvel[2])],
            d.qpos[self.qidx], d.qvel[self.vidx] * .15, self.previous,
        )).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        d, m = self.state, self.model
        mujoco.mj_resetData(m, d)
        self.count = 0
        self.previous.fill(0)
        self.base = d.qpos[[0, 2]].copy()
        sigma = .003 + .009 * self.difficulty if self.regime == "train" else .012
        low, high = m.jnt_range[self.hinges].T
        d.qpos[self.qidx] = np.clip(self.np_random.normal(0, sigma, m.nu), low + .0001, high - .0001)
        d.qvel[self.vidx] = self.np_random.normal(0, sigma * 3, m.nu)
        m.geom_friction[self.ground, 0] = self.neutral_friction * self.np_random.uniform(.9, 1.1)
        self.push_applied = False
        self.push_direction = self.np_random.normal(size=2)
        self.push_direction *= 1 / max(1e-8, np.linalg.norm(self.push_direction))
        mujoco.mj_forward(m, d)
        # Start with soles 1 mm above the floor, not dropped from 25 mm.
        # Compute the actual lowest corner after reset perturbations. No support after reset.
        bottom = min(d.geom_xpos[g, 1] - np.dot(np.abs(d.geom_xmat[g].reshape(3, 3)[1]),
                                               m.geom_size[g]) for g in self.soles)
        d.qpos[1] += .001 - bottom
        mujoco.mj_forward(m, d)
        self.sole_start = self._sole_xy().copy()
        self.peak_drift = self.peak_foot = 0.0
        return self._observe(self._contacts()[0]), {}

    def step(self, action):
        d, m = self.state, self.model
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        delta = action - self.previous
        d.ctrl[:] = action * ACTION_SCALE
        force = d.xfrc_applied[self.body]
        force[:] = 0
        # Held-out push is a disturbance, not support; no external forces during learning.
        if self.regime == "push" and 75 <= self.count < 80:
            force[[0, 2]] = 30.0 * self.push_direction
            self.push_applied = True
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(m, d)
        force[:] = 0
        mujoco.mj_forward(m, d)
        self.count += 1
        feet, body_touch = self._contacts()
        upright = float(self._upright()[1])
        height_error = float(d.qpos[1] - self.height)
        drift = float(np.linalg.norm(d.qpos[[0, 2]] - self.base))
        fallen = bool(body_touch or upright < .75 or height_error < -.26 or d.xpos[self.head, 1] < .9)
        foot = float(np.linalg.norm(self._sole_xy() - self.sole_start, axis=1).max())
        self.peak_drift = max(self.peak_drift, drift)
        self.peak_foot = max(self.peak_foot, foot)
        # Relax the enclosure early only during learning, never for scoring.
        slack = (1.0 - self.difficulty) if self.regime == "train" else 0.0
        left_stance = drift > MAX_PELVIS_TRAVEL + .12 * slack or foot > MAX_FOOT_TRAVEL + .07 * slack
        unstable = fallen or left_stance
        effort = float(np.mean(action**2))
        shake = float(np.mean(delta**2))
        speed = float(np.linalg.norm(d.qvel[:3]))
        reward = (
            WEIGHTS["upright"] * upright + WEIGHTS["feet_on_floor"] * float(feet.sum())
            + WEIGHTS["height"] * np.exp(-28 * height_error**2)
            - WEIGHTS["drift"] * drift - WEIGHTS["base_speed"] * speed
            - WEIGHTS["foot_travel"] * foot
            - WEIGHTS["capture"] * np.linalg.norm(self._capture_offset(feet))
            - WEIGHTS["effort"] * effort - WEIGHTS["jerk"] * shake
            - WEIGHTS["joint_deviation"] * float(np.mean(d.qpos[self.qidx]**2))
            - (WEIGHTS["fall"] if unstable else 0.0)
        )
        self.previous[:] = action
        return self._observe(feet), float(reward), unstable, self.count >= HORIZON, {
            "peak_drift_m": self.peak_drift, "peak_foot_m": self.peak_foot, "effort": effort,
            "reason": "fall" if fallen else "left_stance" if left_stance else "none",
        }


def evaluate(xml, policy, seeds, regime):
    env = Balance(xml, regime)
    trials = []
    reasons = {"fall": 0, "left_stance": 0, "none": 0}
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        reward_sum, effort_sum = 0., 0.
        for step in range(1, HORIZON + 1):
            a = np.zeros(env.model.nu, dtype=np.float32) if policy is None else policy.predict(obs, deterministic=True)[0]
            obs, reward, fell, done, info = env.step(a)
            reward_sum += reward
            effort_sum += info["effort"]
            if fell or done:
                break
        reasons[info["reason"]] += 1
        trials.append((step * env.dt, not fell and done, info["peak_drift_m"], effort_sum / step,
                       reward_sum, env.push_applied, info["peak_foot_m"]))
    result = np.asarray(trials)
    return {"trials": len(seeds), "passed_5s": int(result[:, 1].sum()),
            "mean_upright_s": float(result[:, 0].mean()), "mean_peak_pelvis_travel_m": float(result[:, 2].mean()),
            "mean_effort": float(result[:, 3].mean()), "mean_return": float(result[:, 4].mean()),
            "trials_reaching_push": int(result[:, 5].sum()),
            "mean_peak_foot_travel_m": float(result[:, 6].mean()), "ends": reasons}


class SaveBest(BaseCallback):
    def __init__(self, xml, output, interval, training_steps):
        super().__init__()
        self.xml, self.output, self.interval = xml, output, interval
        self.score = (-1, -1., -np.inf)
        self.horizon = 0
        self.training_steps = training_steps

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        difficulty = min(1.0, self.num_timesteps / max(1, self.training_steps * .55))
        self.training_env.set_attr("difficulty", difficulty)
        if self.num_timesteps >= self.horizon:
            self.horizon = self.num_timesteps + self.interval
            self.assess()

    def assess(self):
        stats = evaluate(self.xml, self.model, VALIDATION, "validation")
        key = (stats["passed_5s"], stats["mean_upright_s"], -stats["mean_peak_foot_travel_m"])
        print(json.dumps({"trained_steps": self.num_timesteps, "validation": stats}), flush=True)
        if key > self.score:
            self.score = key
            self.model.save(self.output / "balance_policy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=550000)
    p.add_argument("--eval-every", type=int, default=32768)
    p.add_argument("--out", type=Path, default=Path("feedback_results"))
    args = p.parse_args()
    if args.steps < 1 or args.eval_every < 1:
        p.error("steps and eval-every must be positive")
    torch.set_num_threads(1)
    rig = ROOT / "motor_cloud_support/rig.json"
    raw = rig.read_bytes()
    xml = build(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    check_env(Balance(xml), warn=True)
    env = DummyVecEnv([lambda: Balance(xml) for _ in range(8)])
    policy = PPO("MlpPolicy", env, n_steps=256, batch_size=256, learning_rate=3e-4,
                 gamma=.99, gae_lambda=.95, ent_coef=.001, n_epochs=6,
                 policy_kwargs={"net_arch": [128, 128], "log_std_init": -1.8},
                 seed=123, device="cpu")
    callback = SaveBest(xml, args.out, args.eval_every, args.steps)
    policy.learn(args.steps, callback=callback)
    callback.assess()
    # Reload from disk, then test with seeds never used to select or train the policy.
    chosen = PPO.load(args.out / "balance_policy.zip", device="cpu")
    result = {"rig_sha256": hashlib.sha256(raw).hexdigest(),
              "feedback": WEIGHTS, "trained_steps": policy.num_timesteps, "seconds_per_trial": HORIZON * FRAME_SKIP * .004,
              "model": "PPO v2, no teacher, no motion clips, no root support",
              "standing_limits_m": {"pelvis": MAX_PELVIS_TRAVEL, "either_foot": MAX_FOOT_TRAVEL}}
    for test in ("quiet", "push"):
        result[test] = {"zero_torque": evaluate(xml, None, HOLDOUT, test),
                        "network_only": evaluate(xml, chosen, HOLDOUT, test)}
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out / "angelina.xml").write_text(xml + "\n")
    print("HOLDOUT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
