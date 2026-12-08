"""Bounded autonomous coaching cycle; only evaluated progress promotes a skill."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import train_weight_staged as w
import train_one_step as step
import auto_develop as previous

VAL=tuple(range(233000,233024))
AUX=tuple(range(233100,233120))
TEST=tuple(range(234000,234100))
LEVELS=(("shift",.65),("shift",.75),("shift",.82),("lift",.82),("step",.82))


def lite(x):
    return {k:v for k,v in x.items() if k not in ("rows","replays")}


def measure(xml, net, level, seeds):
    skill,goal=level
    if skill=="step":
        q=step.evaluate(xml,net,seeds,trace=seeds==TEST)
        return {**q,"success":q["successes"]}
    return w.evaluate(xml,skill,net,seeds,goal=goal)


def rank(x):
    return (x["success"], min(x["left"],x["right"]),
            x.get("landed_in_target",0), x.get("cleared_on_support",0),
            x.get("mean_peak_lift_cm",x.get("mean_clearance_cm",0.)),
            x.get("mean_peak_support_share",0.))


def passed(x,seeds):
    if seeds==VAL:
        return x["success"]>=20 and min(x["left"],x["right"])>=9
    return x["success"]>=75 and min(x["left"],x["right"])>=35


def train_at(xml, net, target, folder, iterations):
    skill,goal=target
    w.LOAD_GOAL=goal
    if skill=="step":
        env=DummyVecEnv([lambda:step.FirstStep(xml,True) for _ in range(8)])
        ppo=PPO("MlpPolicy",env,device="cpu",seed=33100+iterations,learning_rate=1.8e-4,
                n_steps=256,batch_size=256,n_epochs=5,gamma=.994,gae_lambda=.95,ent_coef=.002,
                policy_kwargs={"net_arch":[128,128],"log_std_init":-1.50})
        previous.copy_actor(net,ppo)
        callback=step.Curriculum(xml,folder,180224,32768)
        ppo.learn(180224,callback=callback)
        callback.check()
        return PPO.load(folder/"step_policy.zip",device="cpu")
    previous.focus_from(skill,xml,net)
    model,_=w.train(xml,skill,net,140288,folder)
    return model


def main():
    p=argparse.ArgumentParser()
    p.add_argument("original",type=Path)
    p.add_argument("staged",type=Path)
    p.add_argument("development",type=Path)
    p.add_argument("--out",type=Path,default=Path("cycle_results"))
    a=p.parse_args()
    torch.set_num_threads(1)
    old_report=json.loads((a.staged/"report.json").read_text())
    if not old_report.get("levels"):
        raise ValueError("Missing checked support report")
    xml=(a.staged/"angelina.xml").read_text()
    a.out.mkdir(exist_ok=True,parents=True)
    w.VALID=VAL
    w.HELD_OUT=AUX
    w.Coach=previous.FocusCoach
    previous.DEVELOP_VALID=VAL
    pool=[p for d in (a.original,a.staged,a.development) for p in sorted(d.glob("*policy.zip"))]
    if not pool:
        raise ValueError("No checked checkpoint from prior jobs")
    def select():
        # Sorting on validation starts only. Final test starts are never used to tune.
        best=None
        for path in pool:
            network=PPO.load(path,device="cpu")
            stage=0; score={}
            while stage<len(LEVELS):
                score=measure(xml,network,LEVELS[stage],VAL)
                if not passed(score,VAL):
                    break
                stage+=1
            key=(stage,rank(score))
            if best is None or key>best[0]:
                best=(key,network,stage,path.name)
        return best[1:]
    net,cursor,origin=select()
    completed=[]
    stagnant=0
    stop="budget"
    for i in range(1,5):
        if cursor>=len(LEVELS):
            stop="validation_goal"
            break
        level=LEVELS[cursor]
        start=measure(xml,net,level,VAL)
        folder=a.out/f"cycle_{i}"
        folder.mkdir()
        trial=train_at(xml,net,level,folder,i)
        result=measure(xml,trial,level,VAL)
        accepted=rank(result)>rank(start)
        if accepted:
            net=trial
        keep=result if accepted else start
        advanced=passed(keep,VAL)
        completed.append({"cycle":i,"skill":level[0],"goal":level[1],"accepted":accepted,
                          "validation_before":lite(start),"validation_after":lite(keep),"advanced":advanced})
        print("CYCLE_TRAIN",json.dumps(completed[-1]),flush=True)
        substantial=advanced or keep["success"]>start["success"]
        stagnant=0 if substantial else stagnant+1
        if advanced:
            cursor+=1
        if stagnant>=2:
            stop="plateau"
            break
    if cursor>=len(LEVELS):
        stop="validation_goal"
    level=LEVELS[min(cursor,len(LEVELS)-1)]
    final=measure(xml,net,level,TEST)
    net.save(a.out/"retained_policy.zip")
    with (a.out/"report.json").open("w") as f:
        json.dump({"origin":origin,"rounds":completed,"stop":stop,
                   "current_skill":level,"holdout":final,"holdout_passed":passed(final,TEST)},f,indent=2)
    print("CYCLE_FINAL",json.dumps({"rounds":len(completed),"stop":stop,"skill":level,
                                   "holdout":lite(final),"passed":passed(final,TEST)}),flush=True)


if __name__=="__main__":
    main()
