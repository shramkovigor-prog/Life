"""One automatic continuation; choose the next skill from a verified report."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
import train_weight_staged as course
import train_one_step as step

ORIGINAL_COACH = course.Coach
DEVELOP_TEST = tuple(range(224000,224100))
DEVELOP_VALID = tuple(range(223010,223034))
FOCUS = None


class FocusCoach(ORIGINAL_COACH):
    def reset(self, *, seed=None, options=None):
        if self.training_mode and options is None and FOCUS is not None:
            rng = np.random.default_rng(seed) if seed is not None else self.np_random
            options = {"side":FOCUS if rng.random() < .70 else 1-FOCUS}
        return super().reset(seed=seed, options=options)


def meets(r):
    return r is not None and r["success"]>=75 and min(r["left"],r["right"])>=35


def compare_rank(r):
    return (r["success"], min(r["left"],r["right"]),r["mean_peak_support_share"])


def focus_from(phase, xml, policy):
    global FOCUS
    q=course.evaluate(xml,phase,policy,DEVELOP_VALID)
    FOCUS = None if q["left"]==q["right"] else int(q["right"]<q["left"])
    print("DEVELOP_FOCUS",phase,json.dumps({"left":q["left"],"right":q["right"],"focus":FOCUS}),flush=True)


def copy_actor(source, target):
    if source.observation_space.shape!=target.observation_space.shape:
        raise ValueError("Expected equal input layouts for the one-step transfer")
    s,n=source.policy.state_dict(),target.policy.state_dict()
    for k in list(n):
        if k.startswith(("mlp_extractor.policy_net.","action_net.")):
            n[k]=s[k].clone()
    target.policy.load_state_dict(n)


def main():
    a=argparse.ArgumentParser()
    a.add_argument("staged",type=Path)
    a.add_argument("initial",type=Path)
    a.add_argument("--out",type=Path,default=Path("develop_results"))
    p=a.parse_args()
    torch.set_num_threads(1)
    r=json.loads((p.staged/"report.json").read_text())
    if not r.get("levels"):
        raise ValueError("Predecessor did not produce an evaluated checkpoint")
    p.out.mkdir(exist_ok=True,parents=True)
    phase="step" if meets(r.get("lift")) else "lift" if r.get("lift_unlocked") else "shift"
    print("DEVELOP_SELECTED",phase,flush=True)
    if phase=="step":
        path=p.staged/"lift_82_policy.zip"
        step.graft_actor=copy_actor
        sys.argv=["train_one_step",str(path),"--steps","500000","--out",str(p.out)]
        step.main()
        return

    original=PPO.load(p.initial/"shift_policy.zip",device="cpu")
    last=r["levels"][-1]["goal"]
    path=p.staged/f"shift_{round(100*last)}_policy.zip"
    if phase=="lift" and (p.staged/"lift_82_policy.zip").exists():
        path=p.staged/"lift_82_policy.zip"
    learned=PPO.load(path,device="cpu")
    xml=(p.staged/"angelina.xml").read_text()
    course.Coach=FocusCoach
    course.VALID=DEVELOP_VALID
    course.HELD_OUT=DEVELOP_TEST
    course.LOAD_GOAL=.82
    if phase=="shift":
        if compare_rank(course.evaluate(xml,"shift",original,DEVELOP_VALID)) > compare_rank(course.evaluate(xml,"shift",learned,DEVELOP_VALID)):
            learned=original
        before=course.evaluate(xml,"shift",learned,DEVELOP_TEST)
        stages=[x for x in course.COURSE if x >= last-.001]
        if r["levels"][-1]["passed"] and len(stages)>1:
            stages=stages[1:]
        levels=[]
        for target in stages:
            course.LOAD_GOAL=target
            focus_from("shift",xml,learned)
            fresh,result=course.train(xml,"shift",learned,180224,p.out)
            v0=course.evaluate(xml,"shift",learned,DEVELOP_VALID)
            v1=course.evaluate(xml,"shift",fresh,DEVELOP_VALID)
            if compare_rank(v1) >= compare_rank(v0):
                learned,check=fresh,v1
            else:
                check=v0
            levels.append({"goal":target,"validation":course.brief(check)})
            if not course.pass_gate(check):
                break
        course.LOAD_GOAL=.82
        after=course.evaluate(xml,"shift",learned,DEVELOP_TEST)
        report={"phase":"shift","before":before,"after":after,"levels":levels,"lift":None}
        if meets(after):
            focus_from("lift",xml,learned)
            _,report["lift"]=course.train(xml,"lift",learned,350000,p.out)
    else:
        focus_from("lift",xml,learned)
        before=course.evaluate(xml,"lift",learned,DEVELOP_TEST)
        _,after=course.train(xml,"lift",learned,360448,p.out)
        report={"phase":"lift","before":before,"after":after,"levels":[]}
    (p.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("DEVELOP_FINAL",json.dumps({k:course.brief(v) if isinstance(v,dict) else v for k,v in report.items()}),flush=True)


if __name__=="__main__":
    main()
