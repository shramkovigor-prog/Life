"""Transfer a trained standing actor to a contact-verified single step."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from gymnasium import spaces
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

import train_still as base

EXTRA = 10
HORIZON = 225
TARGET_M = .14
MIN_LIFT = .025
MAX_SUPPORT_SLIP = .055
TOLERANCE_M = .035
HOLD_SECONDS = .6
# Foot targets point in the same -Z direction as the toe offset in the Godot body.


class FirstStep(base.Balance):
    def __init__(self, xml, train=False):
        super().__init__(xml, "train" if train else "quiet")
        self.training_mode = train
        self.obs_v1 = self.observation_space.shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_v1 + EXTRA,), dtype=np.float32)
        self.side = 0
        self.distance = TARGET_M
        self.width = TOLERANCE_M
        self.pose = np.zeros((2, 2))
        self.cleared = False
        self.held = 0
        self.peak_height = 0.
        self.support_travel = 0.
        self.zero_height = np.zeros(2)
        self.force = np.zeros(6)
        self.previous_score = 0.
        self.ever_landed = False

    def _sole_bottom(self):
        d = self.state
        return np.asarray([d.geom_xpos[g, 1] - np.dot(np.abs(d.geom_xmat[g].reshape(3, 3)[1]),
                                                    self.model.geom_size[g]) for g in self.soles])

    def _load(self):
        load = np.zeros(2)
        for idx, c in enumerate(self.state.contact):
            if self.ground not in (c.geom1, c.geom2):
                continue
            foot = c.geom1 if c.geom2 == self.ground else c.geom2
            if foot in self.soles:
                mj.mj_contactForce(self.model, self.state, idx, self.force)
                load[self.soles.index(foot)] += self.force[0]
        return load / (self.model.body_mass.sum() * 9.81)

    def _observe(self, feet):
        initial = super()._observe(feet)
        goal = self._sole_xy()[self.side] - self.pose[self.side]
        clearance = max(0., self._sole_bottom()[self.side] - self.zero_height[self.side])
        x = np.r_[self.side * 2 - 1, float(self.count*self.dt >= .32),
                    5 * goal, 5 * clearance, float(self.cleared), min(1., self.held*self.dt/HOLD_SECONDS),
                    5 * self.distance, self._load()].astype(np.float32)
        return np.concatenate((initial, x))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        side = (options or {}).get("side")
        self.side = int(self.np_random.integers(2) if side is None else side)
        self.cleared = False
        self.held = 0
        self.peak_height = 0.
        self.support_travel = 0.
        self.previous_score = 0.
        self.ever_landed = False
        self.distance = .065 + (TARGET_M - .065) * self.difficulty if self.training_mode else TARGET_M
        self.width = .045 - .01 * self.difficulty if self.training_mode else TOLERANCE_M
        self.pose = self._sole_xy().copy()
        self.zero_height = self._sole_bottom()
        return self._observe(self._contacts()[0]), {}

    def step(self, action):
        d, m = self.state, self.model
        a = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        diff = a - self.previous
        d.ctrl[:] = a * base.ACTION_SCALE
        for _ in range(base.FRAME_SKIP):
            mj.mj_step(m,d)
        mj.mj_forward(m,d)
        self.count += 1
        self.previous[:] = a
        feet, hit_body = self._contacts()
        loaded = self._load()
        moving, support = self.side, 1-self.side
        xy = self._sole_xy()
        delta = xy[moving] - self.pose[moving]
        forward = float(-delta[1])
        lift = float(max(0., self._sole_bottom()[moving] - self.zero_height[moving]))
        active = self.count*self.dt >= .32
        event = active and not self.cleared and lift >= MIN_LIFT and not feet[moving] and feet[support] and loaded[support] >= .42
        if event:
            self.cleared = True
        self.peak_height = max(self.peak_height, lift)
        self.support_travel = max(self.support_travel, float(np.linalg.norm(xy[support] - self.pose[support])))
        landed = (self.cleared and feet.all() and loaded.min() >= .08
                  and abs(forward-self.distance) <= self.width and abs(delta[0]) <= .04)
        first_landing = bool(landed and not self.ever_landed)
        self.ever_landed = bool(self.ever_landed or landed)
        self.held = self.held + 1 if landed else 0
        fallen = (hit_body or self._upright()[1] < .71 or d.qpos[1] < self.height-.26
                  or not np.isfinite(d.qpos).all())
        off = self.support_travel > MAX_SUPPORT_SLIP + (.045*(1.-self.difficulty) if self.training_mode else 0.)
        completed = self.held*self.dt + 1e-6 >= HOLD_SECONDS and not (fallen or off)
        timed_out = self.count >= HORIZON
        target_error = np.hypot(self.distance-forward, delta[0])
        goal = max(-.75, 1-target_error/self.distance)
        support_x = xy[support,0]
        com_x = d.subtree_com[self.body,0]
        transfer = (max(0., loaded[support] - .45) - 3.5*abs(com_x-support_x)) if not self.cleared else 0.
        # Shaping uses outcome measurements only, not pose references or assistance.
        score = (1.2 * goal + 1.6 * min(lift/MIN_LIFT, 1.) * bool(feet[support])
                 + 1.5 * self.cleared + 1.8 * float(landed)) if active else 0.
        reward = (.30 + .38 * self._upright()[1] - 8*self.support_travel
                  - .19*np.mean(a*a) - .22*np.mean(diff*diff))
        if active:
            reward += .45*goal + .45*transfer + 3*(score-self.previous_score)
            reward += 3*float(event) + 4*float(first_landing) + .65*float(landed) + 12*float(completed)
        if fallen or off:
            reward -= 6
        self.previous_score = score
        why = "success" if completed else "fell" if fallen else "support_moved" if off else "timeout" if timed_out else ""
        return self._observe(feet), float(reward), bool(completed or fallen or off), bool(timed_out and not completed), {
            "success": bool(completed), "reason": why, "clearance_m": self.peak_height,
            "cleared_on_support": bool(self.cleared), "landed_in_target": self.ever_landed,
            "support_travel_m": self.support_travel, "forward_m": forward, "elapsed_s": self.count*self.dt,
        }


def evaluate(xml, policy, seeds, trace=False):
    env = FirstStep(xml)
    rows, replays = [], {}
    sliced = int(np.prod(policy.observation_space.shape)) == env.obs_v1
    for i, seed in enumerate(seeds):
        side = i % 2
        obs, _ = env.reset(seed=seed, options={"side":side})
        states = []
        while True:
            if trace:
                states.append({"t":env.count*env.dt, "qpos":env.state.qpos.tolist()})
            a = policy.predict(obs[:env.obs_v1] if sliced else obs, deterministic=True)[0]
            obs, _, end, cut, info = env.step(a)
            if end or cut:
                break
        if trace and info["success"] and str(side) not in replays:
            states.append({"t":env.count*env.dt, "qpos":env.state.qpos.tolist()})
            replays[str(side)] = states
        rows.append({"seed":seed,"side":side,**info})
    return {
        "trials":len(rows), "successes":sum(x["success"] for x in rows),
        "left":sum(x["success"] and x["side"]==0 for x in rows),
        "right":sum(x["success"] and x["side"]==1 for x in rows),
        "cleared_on_support":sum(x["cleared_on_support"] for x in rows),
        "landed_in_target":sum(x["landed_in_target"] for x in rows),
        "mean_clearance_cm":100*float(np.mean([x["clearance_m"] for x in rows])),
        "rows":rows, "replays":replays
    }


def summary(record):
    return {k:v for k,v in record.items() if k not in ("rows","replays")}


def graft_actor(source, target):
    # Preserve exactly the pretrained actor initially. Additional sensor columns
    # start at zero, critic is new because the objective changed.
    src, dst = source.policy.state_dict(), target.policy.state_dict()
    for k, v in src.items():
        if not (k.startswith("mlp_extractor.policy_net.") or k.startswith("action_net.")):
            continue
        if dst[k].shape == v.shape:
            dst[k] = v.clone()
        else:
            assert k == "mlp_extractor.policy_net.0.weight" and dst[k].shape[1] == v.shape[1] + EXTRA
            dst[k] = torch.cat((v, v.new_zeros((v.shape[0], EXTRA))), dim=1)
    target.policy.load_state_dict(dst)
    rng = np.random.default_rng(9920)
    obs = rng.uniform(-1,1,(8,int(np.prod(target.observation_space.shape)))).astype(np.float32)
    np.testing.assert_allclose(source.predict(obs[:,:-EXTRA], deterministic=True)[0],
                               target.predict(obs, deterministic=True)[0], atol=1e-6, rtol=1e-6)


class Curriculum(BaseCallback):
    def __init__(self, xml, out, maximum, interval):
        super().__init__()
        self.xml, self.out, self.maximum, self.interval = xml, out, maximum, interval
        self.best = (-1,-1,-1,-1.)
        self.next = 0

    def _on_rollout_start(self):
        self.training_env.set_attr("difficulty", min(1.,self.num_timesteps/(.55*self.maximum)))
        if self.num_timesteps >= self.next:
            self.next = self.num_timesteps + self.interval
            self.check()

    def _on_step(self):
        return True

    def check(self):
        x = evaluate(self.xml,self.model,range(181000,181008))
        rank = (x["successes"],x["landed_in_target"],x["cleared_on_support"],x["mean_clearance_cm"])
        if rank>self.best:
            self.best=rank
            self.model.save(self.out / "step_policy")
        print("STEP_VALIDATION",self.num_timesteps,json.dumps(summary(x)),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("standing",type=Path)
    parser.add_argument("--out",type=Path,default=Path("step_results"))
    parser.add_argument("--steps",type=int,default=720000)
    parser.add_argument("--eval-every",type=int,default=49152)
    args=parser.parse_args()
    torch.set_num_threads(1)
    rig=base.ROOT/"motor_cloud_support/rig.json"
    xml=base.build(json.loads(rig.read_text()))
    args.out.mkdir(exist_ok=True,parents=True)
    check_env(FirstStep(xml,True),warn=True)
    source=PPO.load(args.standing,device="cpu")
    env=DummyVecEnv([lambda:FirstStep(xml,True) for _ in range(8)])
    ppo=PPO("MlpPolicy",env,device="cpu",seed=8021,learning_rate=2.3e-4,
            n_steps=256,batch_size=256,n_epochs=6,gamma=.994,gae_lambda=.95,ent_coef=.002,
            policy_kwargs={"net_arch":[128,128],"log_std_init":-1.55})
    graft_actor(source, ppo)
    before=evaluate(xml,source,range(182000,182020))
    print("STEP_BASELINE",json.dumps(summary(before)),flush=True)
    check=Curriculum(xml,args.out,args.steps,args.eval_every)
    ppo.learn(args.steps,callback=check)
    check.check()
    learned=PPO.load(args.out/"step_policy.zip",device="cpu")
    after=evaluate(xml,learned,range(182000,182020),trace=True)
    result={"trained_steps":ppo.num_timesteps,"target_m":TARGET_M,"tolerance_m":TOLERANCE_M,
            "minimum_lift_m":MIN_LIFT,"hold_after_landing_s":HOLD_SECONDS,
            "baseline":before,"trained":after}
    (args.out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    (args.out/"angelina.xml").write_text(xml+"\n")
    print("STEP_HOLDOUT",json.dumps({"baseline":summary(before),"trained":summary(after),
                                   "trained_steps":ppo.num_timesteps}),flush=True)

if __name__=="__main__":
    main()
