"""Train balance after real foot placement, then verify the entire motion."""
import argparse,json
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import train_still as still
import train_one_step as first
from night_locomotion import Course,FrozenLift

VAL=tuple(range(274000,274024))
TEST=tuple(range(275000,275100))


def find_touch(env,approach):
    for _ in range(201):
        obs=env.task_obs(env._contacts()[0])
        _,_,done,cut,z=Course.step(env,approach.predict(obs,deterministic=True)[0])
        if done or cut:return None
        if env.goal_mark:
            return dict(side=env.side,qpos=env.state.qpos.copy(),qvel=env.state.qvel.copy(),
                        previous=env.previous.copy(),pose=env.pose.copy(),base=env.base.copy(),
                        distance=env.distance,friction=env.model.geom_friction[env.ground,0])
    return None


class Recovery(Course):
    def __init__(self,xml,guide,bank,training):
        super().__init__(xml,"place",guide,training)
        self.bank=bank
        self.recover_count=0;self.recover_hold=0;self.rc_potential=0.
        self.touch_goal=np.zeros(2);self.anchor_foot=np.zeros(2);self.original_base=np.zeros(2)

    def arm(self,sample,restore=False):
        if restore:
            mj.mj_resetData(self.model,self.state)
            self.state.qpos[:]=sample["qpos"]
            self.state.qvel[:]=sample["qvel"]
            self.state.ctrl[:]=sample["previous"]*still.ACTION_SCALE
            self.previous[:]=sample["previous"]
            self.side=sample["side"]
            self.pose=sample["pose"].copy()
            self.distance=sample["distance"]
            self.model.geom_friction[self.ground,0]=sample["friction"]
            mj.mj_forward(self.model,self.state)
        self.original_base=sample["base"].copy()
        self.sole_start=self._sole_xy().copy()
        self.base=self.state.qpos[[0,2]].copy()
        self.anchor_foot=self.pose[1-self.side].copy()
        self.touch_goal=self.pose[self.side].copy()+[0.,-self.distance]
        self.recover_count=0;self.recover_hold=0;self.rc_potential=0.
        self.cleared=True;self.held=0;self.goal_mark=True;self.foot_lifted=True
        self.zero_height=self._sole_bottom()
        return self.task_obs(self._contacts()[0])

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed,options=options)
        row=self.bank[int(self.np_random.integers(len(self.bank)))]
        return self.arm(row,True),{}

    def step(self,a):
        d,m=self.state,self.model
        a=np.clip(np.asarray(a,np.float32),-1.,1.)
        a=self.mirror_motor(a) if self.side else a
        diff=a-self.previous
        d.ctrl[:]=still.ACTION_SCALE*a
        mj.mj_step(m,d,nstep=still.FRAME_SKIP)
        mj.mj_forward(m,d)
        self.previous[:]=a;self.recover_count+=1
        feet,hit=self._contacts()
        force=self._load()
        xy=self._sole_xy()
        move=xy[self.side]-self.touch_goal
        anchor=float(np.linalg.norm(xy[1-self.side]-self.anchor_foot))
        forward=float(self.original_base[1]-d.qpos[2])
        on_mark=abs(move[1])<=.035 and abs(move[0])<=.045 and anchor<=.075
        placed=on_mark and bool(feet.all()) and force.min()>=.10
        strict=placed and forward>=.025
        self.recover_hold=self.recover_hold+1 if strict else 0
        required=.60 if not self.training_mode else (.18+.42*self.difficulty)
        done=self.recover_hold*self.dt>=required-1e-7
        upright=self._upright()[1]
        fall=bool(hit or upright<.72 or d.qpos[1]<self.height-.26)
        lost=bool(anchor>.09 or abs(move[1])>.16 or abs(move[0])>.13 or not np.isfinite(d.qpos).all())
        timeout=self.recover_count>=110
        mj.mj_subtreeVel(m,d)
        com=d.subtree_com[self.body,[0,2]]
        midpoint=(self.anchor_foot+self.touch_goal)/2
        score=3.3*float(placed)+1.0*np.clip(forward/.04,-1.,1.)+2.5*self.recover_hold*self.dt-5*np.linalg.norm(com-midpoint)
        reward=.9*(score-self.rc_potential)+.06*float(strict)-.05-.20*(1-upright)-.09*np.mean(diff*diff)
        self.rc_potential=score
        success=bool(done and not (fall or lost))
        if success:reward+=16.
        if fall or lost:reward-=12.
        status="success" if success else "fall" if fall else "slip" if lost else "held_not_long_enough"
        return self.task_obs(feet),float(reward),bool(success or fall or lost),bool(timeout and not success),{
            "success":success,"status":status,"hold_s":self.recover_hold*self.dt,"forward_cm":100*forward,
        }


def make_bank(xml,guide,approach):
    env=Course(xml,"place",guide)
    rows=[]
    for i in range(100):
        env.reset(seed=273000+i,options={"side":i%2})
        z=find_touch(env,approach)
        if z is not None: rows.append(z)
    return rows


def assess(xml,guide,approach,policy,bank,seeds,count=1,trace=False):
    e=Recovery(xml,guide,bank,False)
    rows=[];replays={}
    for i,seed in enumerate(seeds):
        side=i%2
        Course.reset(e,seed=seed,options={"side":side})
        n=0;touches=0;states=[];z={"status":"no_touch","hold_s":0.,"forward_cm":0.}
        for k in range(count):
            start=find_touch(e,approach)
            if start is None: break
            touches+=1
            obs=e.arm(start)
            while True:
                if trace:states.append({"substep":k,"t":e.count*e.dt+e.recover_count*e.dt,"qpos":e.state.qpos.tolist()})
                obs,_,end,cut,z=e.step(policy.predict(obs,deterministic=True)[0])
                if end or cut:break
            if not z["success"]:break
            n+=1
            if n<count:
                e.side=1-e.side
                e.count=0
                e.base=e.state.qpos[[0,2]].copy()
                e.sole_start=e._sole_xy().copy()
                e.setup_target(first=False)
        if trace and n==count and str(side) not in replays:replays[str(side)]=states
        rows.append({"success": n==count,"completed":n,"touchdowns":touches,"side":side,**{k:v for k,v in z.items() if k!="success"}})
    return {"trials":len(rows),"success":sum(a["success"] for a in rows),
            "left":sum(a["success"] and a["side"]==0 for a in rows),
            "right":sum(a["success"] and a["side"]==1 for a in rows),
            "touched":sum(a["touchdowns"]>0 for a in rows),
            "mean_hold_s":float(np.mean([a["hold_s"] for a in rows])),
            "max_steps":max(a["completed"] for a in rows),"rows":rows,"replays":replays}

def brief(r): return {k:v for k,v in r.items() if k not in ("rows","replays")}
def rank(r): return (r["success"],min(r["left"],r["right"]),r["mean_hold_s"])


class Watch(BaseCallback):
    def __init__(self,xml,guide,approach,bank,path,before):
        super().__init__()
        self.xml=xml;self.guide=guide;self.approach=approach;self.bank=bank
        self.path=path;self.best=rank(before);self.next=0;self.done=False
    def _on_rollout_start(self):
        self.training_env.set_attr("difficulty",min(1.,self.num_timesteps/200000.))
        if self.num_timesteps>=self.next:
            self.next=self.num_timesteps+32768;self.assess()
    def _on_step(self):return not self.done
    def assess(self):
        r=assess(self.xml,self.guide,self.approach,self.model,self.bank,VAL)
        if rank(r)>self.best:
            self.best=rank(r);self.model.save(self.path)
        self.done=r["success"]>=20 and min(r["left"],r["right"])>=9
        print("LAND_PROGRESS",self.num_timesteps,json.dumps(brief(r)),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("corrected",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("stand",type=Path)
    p.add_argument("lift",type=Path)
    p.add_argument("--out",type=Path,default=Path("landing_results"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args();torch.set_num_threads(1)
    approach=PPO.load(a.previous/"place_retained_policy.zip",device="cpu")
    standing=PPO.load(a.stand,device="cpu")
    guide=FrozenLift(PPO.load(a.lift,device="cpu"))
    xml=a.corrected.read_text();bank=make_bank(xml,guide,approach)
    geometry="corrected"
    print("LAND_BANK",geometry,len(bank),flush=True)
    if min(sum(x["side"]==i for x in bank) for i in range(2))<15:
        xml=(a.previous/"angelina.xml").read_text();bank=make_bank(xml,guide,approach);geometry="legacy"
        print("LAND_BANK",geometry,len(bank),flush=True)
    if not bank:raise RuntimeError("No real placement states recorded")
    if a.smoke:return
    a.out.mkdir(exist_ok=True,parents=True)
    env=SubprocVecEnv([partial(Recovery,xml,guide,bank,True) for _ in range(4)],start_method="spawn")
    agent=PPO("MlpPolicy",env,device="cpu",seed=498054,learning_rate=2e-4,n_steps=256,
              batch_size=256,n_epochs=6,gamma=.992,gae_lambda=.95,ent_coef=.002,
              policy_kwargs={"net_arch":[128,128],"log_std_init":-1.7})
    first.graft_actor(standing,agent)
    baseline=assess(xml,guide,approach,agent,bank,VAL)
    agent.save(a.out/"recovery.zip")
    callback=Watch(xml,guide,approach,bank,a.out/"recovery.zip",baseline)
    agent.learn(380928,callback=callback)
    callback.assess()
    env.close()
    trained=PPO.load(a.out/"recovery.zip",device="cpu")
    single=assess(xml,guide,approach,trained,bank,TEST,trace=True)
    walk=None
    if single["success"]>=75 and min(single["left"],single["right"])>=35:
        walk=assess(xml,guide,approach,trained,bank,TEST,4,trace=True)
    report={"geometry":geometry,"recovery_bank":len(bank),"single_step":single,"four_steps":walk,"learning_steps":agent.num_timesteps}
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    (a.out/"angelina.xml").write_text(xml+"\n")
    print("LAND_FINAL",json.dumps({k:brief(v) if isinstance(v,dict) else v for k,v in report.items()}),flush=True)
if __name__=="__main__":main()
