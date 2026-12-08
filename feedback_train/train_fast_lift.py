"""Compare a mirrored controller and plain control on the same physical task."""
import argparse,json,os,time,re
from functools import partial
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv

import train_weight_staged as w
from auto_develop import copy_actor

VAL=tuple(range(243000,243024))
TEST=tuple(range(244000,244100))
PHASE="lift"


class MirrorCoach(w.Coach):
    def __init__(self,xml,training=False,mirror=False):
        super().__init__(xml,PHASE,training)
        self.mirror=mirror
        m=self.model
        names=[m.joint(i).name for i in m.actuator_trnid[:,0]]
        order=[]; signs=[]
        for name in names:
            match=re.fullmatch(r"(.*?)([LR])_([xyz])",name)
            other=(match[1]+("L" if match[2]=="R" else "R")+"_"+match[3]) if match else name
            order.append(names.index(other))
            signs.append(1. if name.endswith("_x") else -1.)
        self.order=np.array(order)
        self.sign=np.array(signs,np.float32)
        assert self.observation_space.shape==(149,) and len(self.order)==39
        np.testing.assert_array_equal(self.order[self.order],np.arange(39))
        np.testing.assert_array_equal(self.sign*self.sign[self.order],1.)

    def mirror_motor(self,x):
        return np.asarray(x)[self.order]*self.sign

    def reflect(self,x):
        y=x.copy()
        y[[1,3,6,10,11,19,139,141]]*=-1
        y[13:15]=x[[14,13]]
        y[15:19]=x[[17,18,15,16]]*[-1,1,-1,1]
        for i in (22,61,100):
            y[i:i+39]=self.mirror_motor(x[i:i+39])
        y[-2:]=x[[-1,-2]]
        return y

    def _observe(self,feet):
        x=super()._observe(feet)
        return self.reflect(x) if self.mirror and self.side==1 else x

    def step(self,a):
        if self.mirror and self.side==1:
            a=self.mirror_motor(a)
        return super().step(a)


def make_env(xml,mode,n,mirror=False):
    factories=[partial(MirrorCoach,xml,True,mirror) for _ in range(n)]
    return (SubprocVecEnv(factories,start_method="spawn") if mode=="process" else DummyVecEnv(factories))


def benchmark(xml,out):
    cpu=len(os.sched_getaffinity(0))
    n=max(2,min(4,cpu))
    rows=[]
    for mode,count in (("single",8),("single",n),("process",n)):
        env=None
        try:
            env=make_env(xml,mode,count)
            for rep in range(3):
                env.seed(301+rep)
                env.reset()
                zeros=np.zeros((count,39),np.float32)
                for _ in range(32): env.step(zeros)
                begin=time.perf_counter()
                for _ in range(320): env.step(zeros)
                rows.append({"mode":mode,"envs":count,"steps_s":320*count/(time.perf_counter()-begin)})
        except (OSError, RuntimeError) as error:
            if mode!="process": raise
            print("FAST_BENCHMARK_PROCESS_ERROR", repr(error), flush=True)
        finally:
            if env is not None: env.close()
    combos=list(dict.fromkeys((r["mode"],r["envs"]) for r in rows))
    agg=[{"mode":m,"envs":n,"steps_s":float(np.median([r["steps_s"] for r in rows if r["mode"]==m and r["envs"]==n]))}
         for m,n in combos]
    best=max(agg,key=lambda r:r["steps_s"])
    result={"cpu_affinity":cpu,"single_vs_parallel":agg,"chosen":best,"runs":rows}
    out.write_text(json.dumps(result,indent=2)+"\n")
    print("FAST_BENCHMARK",json.dumps(result),flush=True)


def measure(xml,model,seeds,mirror):
    e=MirrorCoach(xml,False,mirror)
    v=np.random.default_rng(17).normal(size=149).astype(np.float32)
    np.testing.assert_array_equal(e.reflect(e.reflect(v)),v)
    rows=[]
    for i,seed in enumerate(seeds):
        obs,_=e.reset(seed=seed,options={"side":i%2})
        while True:
            obs,_,end,cut,info=e.step(model.predict(obs,deterministic=True)[0])
            if end or cut:break
        rows.append({"seed":seed,"side":i%2,**info})
    return {"trials":len(rows),"success":int(sum(x["success"] for x in rows)),
            "left":int(sum(x["success"] and x["side"]==0 for x in rows)),
            "right":int(sum(x["success"] and x["side"]==1 for x in rows)),
            "mean_lift_cm":100*float(np.mean([x["lift_m"] for x in rows])), "rows":rows}


def brief(q):
    return {k:v for k,v in q.items() if k!="rows"}


class Check(BaseCallback):
    def __init__(self,xml,mirror,path):
        super().__init__()
        self.xml=xml; self.mirror=mirror; self.path=path; self.next=0; self.best=(-1,-1,-1.)
        self.done=False

    def assess(self):
        q=measure(self.xml,self.model,VAL,self.mirror)
        rank=(q["success"],min(q["left"],q["right"]),q["mean_lift_cm"])
        if rank>self.best:
            self.best=rank;self.model.save(self.path)
        self.done=q["success"]>=22 and min(q["left"],q["right"])>=10
        print("FAST_VALID",self.mirror,self.num_timesteps,json.dumps(brief(q)),flush=True)

    def _on_rollout_start(self):
        self.training_env.set_attr("difficulty",min(1.,self.num_timesteps/65000))
        if self.num_timesteps>=self.next:
            self.next=self.num_timesteps+16384;self.assess()

    def _on_step(self):
        return not self.done


def main():
    p=argparse.ArgumentParser()
    p.add_argument("artifact",type=Path)
    p.add_argument("--bench",type=Path)
    p.add_argument("--timing",type=Path)
    p.add_argument("--mode",choices=("plain","mirror"))
    p.add_argument("--out",type=Path,default=Path("fast_results"))
    a=p.parse_args()
    torch.set_num_threads(1)
    xml=(a.artifact/"angelina.xml").read_text()
    if a.bench:
        benchmark(xml,a.bench)
        return
    a.out.mkdir(exist_ok=True,parents=True)
    raw=PPO.load(a.artifact/"lift_82_policy.zip",device="cpu")
    mirror=a.mode=="mirror"
    start=measure(xml,raw,TEST,mirror)
    print("FAST_BASE",a.mode,json.dumps(brief(start)),flush=True)
    best=json.loads(a.timing.read_text())["chosen"]
    env=make_env(xml,best["mode"],best["envs"],mirror)
    ppo=PPO("MlpPolicy",env,device="cpu",seed=55102,learning_rate=1.7e-4,
            n_steps=256,batch_size=256,n_epochs=5,gamma=.99,gae_lambda=.95,ent_coef=.002,
            policy_kwargs={"net_arch":[128,128],"log_std_init":-1.55})
    copy_actor(raw,ppo)
    cb=Check(xml,mirror,a.out/"lift_policy.zip")
    begin=time.perf_counter()
    ppo.learn(165888,callback=cb)
    cb.assess()
    elapsed=time.perf_counter()-begin
    env.close()
    learned=PPO.load(a.out/"lift_policy.zip",device="cpu")
    end=measure(xml,learned,TEST,mirror)
    q={"mode":a.mode,"baseline":start,"after":end,"train_steps":ppo.num_timesteps,
       "train_wall_s":elapsed,"cpu_mode":best,"mirrored_inputs_and_torques":mirror}
    (a.out/"report.json").write_text(json.dumps(q,indent=2)+"\n")
    print("FAST_FINAL",json.dumps({**q,"baseline":brief(start),"after":brief(end)}),flush=True)


if __name__=="__main__":
    main()
