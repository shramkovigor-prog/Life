"""Coach via pressure feedback: transfer weight, then lift the free sole."""
import argparse
from collections import Counter
from pathlib import Path
import json
import time

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from train_one_step import FirstStep, graft_actor, base

VALID = tuple(range(213000, 213024))
HELD_OUT = tuple(range(214000, 214100))
COURSE = (.65, .75, .82)
LOAD_GOAL = .82
TIME_STEPS = 145
STANCE_LIMIT = .055
LIFT_M = .025


class Coach(FirstStep):
    def __init__(self, xml, phase, training=False):
        super().__init__(xml, training)
        self.phase = phase
        self.transfer_streak = 0
        self.best_share = 0.
        self.charge_goal = float(LOAD_GOAL)
        self.feedback_potential = 0.

    def _observe(self, feet):
        x = super()._observe(feet)
        # In the old observation the distance field signalled the forward step.
        # It now carries the lift-stage cue, zero throughout weight transfer.
        x[-3] = float(self.phase == "lift") if self.phase == "lift" else (self.charge_goal-.82)*5
        return x

    def reset(self, *, seed=None, options=None):
        obs, _ = super().reset(seed=seed, options=options)
        self.transfer_streak = 0
        self.best_share = 0.
        self.feedback_potential = 0.
        return obs, {}

    def step(self, action):
        d, m = self.state, self.model
        a = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        diff = a - self.previous
        d.ctrl[:] = base.ACTION_SCALE * a
        mj.mj_step(m, d, nstep=base.FRAME_SKIP)
        mj.mj_forward(m, d)
        self.count += 1
        self.previous[:] = a

        active = self.count*self.dt >= .20
        feet, hit = self._contacts()
        force = self._load()
        moving, stance = self.side, 1-self.side
        # Fraction of the actual floor reaction, plus an absolute floor to
        # reject a jump or free fall reported as a high fraction on one foot.
        share = float(force[stance]/max(.01,force.sum()))
        supporting = bool(active and feet[stance] and force[stance] >= max(.52, self.charge_goal-.10) and share >= self.charge_goal)
        was_transferred = self.cleared
        self.transfer_streak = self.transfer_streak + 1 if supporting else 0
        self.cleared = self.cleared or self.transfer_streak*self.dt >= .10 - 1e-8
        if active and force.sum() >= .70:
            self.best_share = max(self.best_share, share)
        xy = self._sole_xy()
        moving_offset = float(np.linalg.norm(xy[moving] - self.pose[moving]))
        self.support_travel = max(self.support_travel, float(np.linalg.norm(xy[stance]-self.pose[stance])))
        lift = float(max(0., self._sole_bottom()[moving] - self.zero_height[moving]))
        if not feet[moving] and feet[stance]:
            self.peak_height = max(self.peak_height,lift)
        threshold = LIFT_M if not self.training_mode else .010 + .015*self.difficulty
        lifted = bool(supporting and not feet[moving] and lift >= threshold)
        self.held = self.held + 1 if lifted else 0
        fall = bool(hit or self._upright()[1] < .72 or d.qpos[1] < self.height-.25 or not np.isfinite(d.qpos).all())
        slip = self.support_travel > STANCE_LIMIT or moving_offset > .085
        done = self.cleared if self.phase=="shift" else self.held*self.dt >= .12 - 1e-8
        success = bool(done and not (fall or slip))
        timeout = self.count >= TIME_STEPS
        # Dense correction for "weight is still on the wrong leg". A failure
        # at the lift gate cannot hide a useful partial weight transfer.
        score = (-.035 - .22*(1-self._upright()[1]) - 1.7*self.support_travel
                 - .45*moving_offset - .07*np.mean(a*a) - .12*np.mean(diff*diff))
        if active:
            com = d.subtree_com[self.body]
            load_score = np.clip((share-.46)/max(.08,self.charge_goal-.46),0.,1.)*min(1.,force.sum())
            # Pay for progress and dwell, not just surviving until timeout.
            dwell = min(1., self.transfer_streak*self.dt/.10)
            potential = 2.4*load_score + .9*dwell - 1.6*abs(com[0]-xy[stance,0])
            if self.phase=="lift":
                potential += 2.6*min(1.,lift/threshold)*float(feet[stance]) + min(1.,self.held*self.dt/.12)
            score += 1.25*(potential - self.feedback_potential) + .025*load_score
            self.feedback_potential = potential
            score += 2*float(self.cleared and not was_transferred) + 18*float(success)
        if fall or slip:
            score -= 10
        note = ("success" if success else "fall" if fall else "slip" if slip else
                "not_unloaded" if not self.cleared else "no_lift" if not lifted else "not_held")
        return self._observe(feet), float(score), bool(success or fall or slip), bool(timeout and not success), {
            "success":success, "transferred":bool(self.cleared), "lift_m":self.peak_height, "cause":note,
            "support_share":self.best_share, "seconds":self.count*self.dt,
        }


def evaluate(xml, phase, policy, seeds, goal=None):
    e=Coach(xml, phase)
    if goal is not None: e.charge_goal=float(goal)
    rows=[]
    n=int(np.prod(policy.observation_space.shape))
    for i, seed in enumerate(seeds):
        side=i%2
        obs,_=e.reset(seed=seed,options={"side":side})
        while True:
            obs,_,end,trunc,detail=e.step(policy.predict(obs[:n],deterministic=True)[0])
            if end or trunc:break
        rows.append({"side":side,"seed":seed,**detail})
    return {"trials":len(rows), "success":sum(x["success"] for x in rows),
            "left":sum(x["success"] and x["side"]==0 for x in rows),
            "right":sum(x["success"] and x["side"]==1 for x in rows),
            "transferred":sum(x["transferred"] for x in rows),
            "mean_peak_lift_cm":100*float(np.mean([x["lift_m"] for x in rows])),
            "mean_peak_support_share":float(np.mean([x["support_share"] for x in rows])),
            "failures":dict(Counter(x["cause"] for x in rows if not x["success"])), "rows":rows}


def brief(data):
    return {k:v for k,v in data.items() if k!="rows"}


class Watch(BaseCallback):
    def __init__(self,xml,phase,limit,path):
        super().__init__()
        self.xml=xml;self.phase=phase;self.limit=limit;self.path=path
        self.next=0;self.best=(-1,-1,-1.);self.gate=False

    def _on_rollout_start(self):
        self.training_env.set_attr("difficulty", min(1.,self.num_timesteps/max(1,self.limit*.6)))
        if self.num_timesteps>=self.next:
            self.next=self.num_timesteps+16384
            self.check()

    def _on_step(self):
        return not self.gate

    def check(self):
        q=evaluate(self.xml,self.phase,self.model,VALID)
        r=(q["success"], min(q["left"],q["right"]),
           q["mean_peak_lift_cm"] if self.phase=="lift" else q["mean_peak_support_share"])
        if r>self.best:
            self.best=r
            self.model.save(self.path)
        self.gate=q["success"]>=20 and min(q["left"],q["right"])>=9
        print("STAGE_PROGRESS", self.phase, LOAD_GOAL, self.num_timesteps, json.dumps(brief(q)), flush=True)
        return q


def train(xml, phase, source, cap, out):
    env=DummyVecEnv([lambda:Coach(xml,phase,True) for _ in range(8)])
    model=PPO("MlpPolicy",env,device="cpu",seed=1604 if phase=="shift" else 1605,
              learning_rate=1.8e-4,n_steps=256,batch_size=256,n_epochs=5,gamma=.99,
              gae_lambda=.95,ent_coef=.0025,policy_kwargs={"net_arch":[128,128],"log_std_init":-1.55})
    if source.observation_space.shape!=model.observation_space.shape:
        graft_actor(source,model)
    else:
        old=source.policy.state_dict(); new=model.policy.state_dict()
        for key,v in old.items():
            if key.startswith(("mlp_extractor.policy_net.","action_net.")):
                new[key]=v.clone()
        model.policy.load_state_dict(new)
    p=out/f"{phase}_{round(100*LOAD_GOAL)}_policy.zip"
    cb=Watch(xml,phase,cap,p)
    start=time.monotonic()
    model.learn(cap,callback=cb)
    cb.check()
    trained=PPO.load(p,device="cpu")
    result=evaluate(xml,phase,trained,HELD_OUT)
    result.update(learned_steps=model.num_timesteps, train_wall_s=time.monotonic()-start)
    print("COACH_HOLDOUT",phase,json.dumps(brief(result)),flush=True)
    return trained,result


def pass_gate(result):
    return result["success"]>=20 and min(result["left"],result["right"])>=9


def main():
    global LOAD_GOAL
    p=argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("--steps",type=int,default=196608)
    p.add_argument("--lift-steps",type=int,default=350000)
    p.add_argument("--out",type=Path,default=Path("staged_results"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    xml=base.build(json.loads((base.ROOT/"motor_cloud_support/rig.json").read_text()))
    source=PPO.load(a.previous,device="cpu")
    LOAD_GOAL=.65
    check_env(Coach(xml,"shift",True))
    if a.smoke:
        q=evaluate(xml,"shift",source,range(212000,212004))
        print("STAGE_SMOKE",json.dumps(brief(q)),flush=True)
        return
    a.out.mkdir(exist_ok=True,parents=True)
    before=evaluate(xml,"shift",source,HELD_OUT,goal=.82)
    level=[]
    learner=source
    for LOAD_GOAL in COURSE:
        initial=evaluate(xml,"shift",learner,VALID)
        if pass_gate(initial):
            validation=initial
            used=0
            learner.save(a.out/f"shift_{round(100*LOAD_GOAL)}_policy.zip")
        else:
            learner,record=train(xml,"shift",learner,a.steps,a.out)
            used=record["learned_steps"]
            validation=evaluate(xml,"shift",learner,VALID)
        passed=pass_gate(validation)
        level.append(dict(goal=LOAD_GOAL, passed=passed, trained_steps=used, validation=brief(validation)))
        print("STAGE_GATE",json.dumps(level[-1]),flush=True)
        if not passed:
            break
    LOAD_GOAL=.82
    after=evaluate(xml,"shift",learner,HELD_OUT)
    gate=level[-1]["goal"]==.82 and level[-1]["passed"] and after["success"]>=75 and min(after["left"],after["right"])>=35
    report={"levels":level,"before":before,"after":after,"lift_unlocked":gate,"lift":None}
    if gate:
        _,report["lift"]=train(xml,"lift",learner,a.lift_steps,a.out)
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    (a.out/"angelina.xml").write_text(xml+"\n")
    print("STAGE_FINAL",json.dumps({k:brief(v) if isinstance(v,dict) else v for k,v in report.items()}),flush=True)


if __name__=="__main__":
    main()
