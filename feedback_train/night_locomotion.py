"""Night locomotion course: a verified lift, then landing, walking and running."""
import argparse, json, time
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from train_one_step import FirstStep, base
from train_fast_lift import MirrorCoach
from auto_develop import copy_actor

VALID=tuple(range(253000,253024))
TEST=tuple(range(254000,254100))
MODES=("place","walk","run")
RULES={"place":{"steps":1,"seconds":4.,"hold":.60,"target":.14},
       "walk":{"steps":4,"seconds":11.,"hold":.18,"target":.14},
       "run":{"steps":6,"seconds":8.,"hold":.06,"target":.22}}


class FrozenLift:
    def __init__(self,policy):
        p=policy.policy
        layers=[x for x in p.mlp_extractor.policy_net if isinstance(x,torch.nn.Linear)]+[p.action_net]
        self.layers=[(x.weight.detach().cpu().numpy().copy(),x.bias.detach().cpu().numpy().copy()) for x in layers]
        x=np.random.default_rng(682).normal(0.,.4,(8,149)).astype(np.float32)
        self.ref=lambda obs: policy.predict(obs,deterministic=True)[0]
        np.testing.assert_allclose([self(z) for z in x],self.ref(x),atol=2e-6,rtol=2e-6)
        del self.ref

    def __call__(self,x):
        x=np.asarray(x,dtype=np.float32)
        for i,(w,b) in enumerate(self.layers):
            x=w@x+b
            if i<len(self.layers)-1:x=np.tanh(x)
        return np.clip(x,-1,1)


class Course(MirrorCoach):
    def __init__(self,xml,mode,guide,training=False,variant=0):
        super().__init__(xml,training=training,mirror=True)
        self.mode=mode;self.rule=RULES[mode];self.guide=guide;self.variant=variant
        self.foot_lifted=False;self.goal_mark=False;self.transfer_ticks=0
        self.phase_start=0;self.progress_count=0
        self.best_flight=0.;self.flight_ticks=0;self.flights=0
        self.peak_height=0.;self.min_error=1.;self.potential=0.
        self.initial_side=0
        self.trace_foot=[]
        self.started=False

    def setup_target(self,first=False):
        self.pose=self._sole_xy().copy()
        self.zero_height=self._sole_bottom()
        # The first target is relative to the lifted foot; subsequent targets lead
        # the current front foot, so alternating steps actually move the body.
        stride=self.rule["target"]
        if self.training_mode and self.mode=="place":
            stride=.045+(stride-.045)*self.difficulty
        lead=float(self.pose[self.side,1]-self.pose[1-self.side,1])
        self.distance=max(stride,lead+stride) if not first else stride
        self.distance=float(np.clip(self.distance,.045,.47))
        self.foot_lifted=False;self.cleared=False;self.transfer_ticks=0;self.held=0
        self.goal_mark=False;self.potential=0.;self.phase_start=self.count

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed,options=options)
        self.progress_count=0;self.initial_side=self.side
        self.best_flight=0.;self.flight_ticks=0;self.flights=0
        self.peak_height=0.;self.min_error=1.;self.trace_foot=[]
        self.started=False
        self.setup_target(first=True)
        return self.task_obs(self._contacts()[0]),{}

    def task_obs(self,feet):
        return super()._observe(feet)

    def guide_obs(self,feet):
        x=self.task_obs(feet)
        x[-3]=1.
        return x

    def step(self,act):
        d,m=self.state,self.model
        feet,_=self._contacts()
        use_guide=not self.foot_lifted and (self.mode!="run" or self.progress_count==0)
        a=self.guide(self.guide_obs(feet)) if use_guide else np.clip(np.asarray(act,dtype=np.float32),-1,1)
        phys=self.mirror_motor(a) if self.side else a
        diff=phys-self.previous
        d.ctrl[:]=base.ACTION_SCALE*phys
        mj.mj_step(m,d,nstep=base.FRAME_SKIP)
        mj.mj_forward(m,d)
        self.count+=1;self.previous[:]=phys
        feet,hit=self._contacts()
        pressure=self._load()
        swing,stance=self.side,1-self.side
        fraction=pressure[stance]/max(.05,pressure.sum())
        supporting=bool(feet[stance] and fraction>=.82 and pressure[stance]>=.6)
        self.transfer_ticks=self.transfer_ticks+1 if supporting else 0
        self.cleared=self.cleared or self.transfer_ticks*self.dt>=.10-1e-7
        bottom=self._sole_bottom()
        clearance=max(0.,float(bottom[swing]-self.zero_height[swing]))
        self.peak_height=max(self.peak_height,clearance)
        if not feet[swing] and clearance>=.025 and feet[stance]:
            self.foot_lifted=True;self.started=True
        if self.mode=="run" and self.progress_count>=1 and not feet[swing] and clearance>=.025:
            self.foot_lifted=True
        xy=self._sole_xy()
        q=xy[swing]-self.pose[swing]
        ahead=-float(q[1])
        lateral=abs(float(q[0]))
        self.min_error=min(self.min_error,abs(ahead-self.distance)) if self.foot_lifted else self.min_error
        target_ok=abs(ahead-self.distance)<=.035 and lateral<=.045
        supports=bool(feet[swing] and pressure[swing]>=.16 and
                      (self.mode=="run" or (feet[stance] and pressure[stance]>=.10)))
        on_mark=self.foot_lifted and target_ok and supports
        first_mark=on_mark and not self.goal_mark
        self.goal_mark=self.goal_mark or on_mark
        self.held=self.held+1 if on_mark else 0
        step_ok=self.held*self.dt>=self.rule["hold"]-1e-7
        upright=float(self._upright()[1])
        fall=bool(hit or upright<.72 or d.qpos[1]<self.height-.27 or not np.isfinite(d.qpos).all())
        stance_drift=float(np.linalg.norm(xy[stance]-self.pose[stance]))
        slip=stance_drift>.075 if self.mode=="place" else self.mode=="walk" and stance_drift>.12
        if not feet.any() and self.started:
            self.flight_ticks+=1
            self.best_flight=max(self.best_flight,self.flight_ticks*self.dt)
        else:
            if self.flight_ticks*self.dt>=.04-1e-8:self.flights+=1
            self.flight_ticks=0
        total_time=self.count*self.dt
        phase_time=(self.count-self.phase_start)*self.dt
        avg_speed=max(0.,float(self.base[1]-d.qpos[2]))/max(.25,total_time)
        target_error=float(np.hypot(ahead-self.distance,lateral))
        # Stop rewarding high lifts: after a real lift, value moves to position,
        # lowering the sole, and loading it without losing the other contact.
        pace=.8 if self.mode=="run" else .32
        position=np.exp(-target_error/(.06 if self.variant==0 else .04))
        low_hover=np.exp(-abs(float(bottom[swing]) - min(.034,max(.004,target_error*.4)))/.045)
        shaped=2.5*position+.45*low_hover+.5*float(on_mark)
        if self.mode=="run":
            shaped+=.30*min(self.flights,3)+.45*np.clip(avg_speed/pace,0,1)
        reward=-.025-.35*(1-upright)-.14*abs(float(d.qvel[0]))-.13*np.mean(diff**2)
        if self.foot_lifted:
            reward+=1.5*(shaped-self.potential)+.045*position+.045*float(on_mark)
            self.potential=shaped
        if first_mark:reward+=3.
        if step_ok and not (fall or slip):
            self.progress_count+=1
            self.trace_foot.append({"side":swing,"seconds":total_time,"forward_m":ahead,"lateral_m":lateral})
            reward+=14.
            if self.progress_count<self.rule["steps"]:
                self.side=stance
                self.setup_target()
        moved=self.progress_count>=self.rule["steps"]
        success=bool(moved and not (fall or slip)
                     and (self.mode!="run" or (self.flights>=2 and avg_speed>=.65)))
        if fall or slip:reward-=10.
        dead=bool(fall or slip or success or moved)
        timeout=bool(total_time>=self.rule["seconds"] or phase_time>(4. if self.mode=="place" else 3.5))
        reason=("success" if success else "fall" if fall else "support_slide" if slip else
                "no_running_flight" if moved else "target_not_held" if self.goal_mark else
                "target_not_reached" if self.started else "not_lifted")
        return self.task_obs(self._contacts()[0]),float(reward),dead,timeout and not dead,{
            "success":success,"reason":reason,"completed_steps":self.progress_count,
            "lifted":self.started,"landed":self.goal_mark or bool(self.progress_count),
            "time_s":total_time,"speed_m_s":avg_speed,"flights":self.flights,
            "largest_flight_s":self.best_flight,"footfalls":list(self.trace_foot)}


def evaluate(xml,mode,guide,policy,seeds,trace=False):
    e=Course(xml,mode,guide)
    rows=[]; replays={}
    for i,seed in enumerate(seeds):
        side=i%2
        obs,_=e.reset(seed=seed,options={"side":side})
        trajectory=[]
        while True:
            if trace:trajectory.append({"t":e.count*e.dt,"qpos":e.state.qpos.tolist()})
            obs,_,done,cut,z=e.step(policy.predict(obs,deterministic=True)[0])
            if done or cut:break
        if trace and z["success"] and str(side) not in replays:
            replays[str(side)]=trajectory
        rows.append(dict(seed=seed,side=side,**z))
    return {
        "trials":len(rows),"success":sum(x["success"] for x in rows),
        "left":sum(x["success"] and x["side"]==0 for x in rows),
        "right":sum(x["success"] and x["side"]==1 for x in rows),
        "lifted":sum(x["lifted"] for x in rows),"landed":sum(x["landed"] for x in rows),
        "mean_steps":float(np.mean([x["completed_steps"] for x in rows])),
        "mean_speed_m_s":float(np.mean([x["speed_m_s"] for x in rows])),
        "max_steps":max(x["completed_steps"] for x in rows),
        "rows":rows,"replays":replays,
    }


def brief(r):return {k:v for k,v in r.items() if k not in ("rows","replays")}
def rank(q):return (q["success"],min(q["left"],q["right"]),q["mean_steps"],q["landed"])
def gate(q,n): return q["success"]>=int(.75*n) and min(q["left"],q["right"])>=int(.35*n)


class Review(BaseCallback):
    def __init__(self,xml,mode,guide,folder,round_id,baseline):
        super().__init__()
        self.xml=xml;self.mode=mode;self.guide=guide;self.folder=folder
        self.next=0;self.best=rank(baseline);self.seen=baseline;self.done=gate(baseline,len(VALID))
        self.round_id=round_id

    def check(self):
        q=evaluate(self.xml,self.mode,self.guide,self.model,VALID)
        if rank(q)>self.best:
            self.model.save(self.folder/"best.zip")
            self.best=rank(q);self.seen=q
        self.done=gate(self.seen,len(VALID))
        print("NIGHT_PROGRESS",self.mode,self.round_id,self.num_timesteps,json.dumps(brief(q)),flush=True)

    def _on_rollout_start(self):
        self.training_env.set_attr("difficulty",min(1.,self.num_timesteps/140000.))
        if self.num_timesteps>=self.next:
            self.next=self.num_timesteps+49152;self.check()

    def _on_step(self):
        return not self.done


def train_round(xml,mode,guide,old,folder,budget,i):
    folder.mkdir(exist_ok=True)
    baseline=evaluate(xml,mode,guide,old,VALID)
    old.save(folder/"best.zip")
    env=SubprocVecEnv([partial(Course,xml,mode,guide,True,i) for _ in range(4)],start_method="spawn")
    p=PPO("MlpPolicy",env,device="cpu",seed=99140+i,learning_rate=2.2e-4,n_steps=256,
          batch_size=256,n_epochs=6,gamma=.994,gae_lambda=.95,ent_coef=.002,
          policy_kwargs={"net_arch":[128,128],"log_std_init":-1.4})
    copy_actor(old,p)
    check=Review(xml,mode,guide,folder,i,baseline)
    t=time.monotonic()
    p.learn(budget,callback=check)
    check.check()
    return PPO.load(folder/"best.zip",device="cpu"),{"before":brief(baseline),"after":brief(check.seen),
            "steps":p.num_timesteps,"train_wall_s":time.monotonic()-t}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("lift_path",type=Path)
    p.add_argument("xml",type=Path)
    p.add_argument("--out",type=Path,default=Path("night_results"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    xml=a.xml.read_text()
    net=PPO.load(a.lift_path,device="cpu")
    guide=FrozenLift(net)
    if a.smoke:
        for mode in MODES:
            q=evaluate(xml,mode,guide,net,range(252000,252004))
            print("NIGHT_SMOKE",mode,json.dumps(brief(q)),flush=True)
        return
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"angelina.xml").write_text(xml)
    report={"steps":[]}
    for mode in MODES:
        rounds=[]
        for i in range(2):
            net,res=train_round(xml,mode,guide,net,a.out/f"{mode}_{i}",270336 if mode=="place" else 320256,i)
            rounds.append(res)
            if gate(res["after"],len(VALID)):
                break
        q=evaluate(xml,mode,guide,net,TEST,trace=True)
        ok=gate(q,len(TEST))
        net.save(a.out/f"{mode}_retained_policy.zip")
        report["steps"].append({"mode":mode,"passed":ok,"rounds":rounds,"holdout":q})
        (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        print("NIGHT_HOLDOUT",mode,json.dumps({"passed":ok,**brief(q)}),flush=True)
        if not ok:
            break
    print("NIGHT_FINAL",json.dumps([{"mode":x["mode"],"passed":x["passed"],"holdout":brief(x["holdout"])}
                                  for x in report["steps"]]),flush=True)


if __name__=="__main__":
    main()
