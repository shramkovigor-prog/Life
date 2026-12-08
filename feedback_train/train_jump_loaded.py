"""Learn an additive torque policy for a physically gated jump, no pose playback."""
import argparse
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO

import train_still as stand

N = 112
CHANNELS = (
    ("ThighL_x","ThighR_x"),
    ("ShinL_x","ShinR_x"),
    ("FootL_x","FootR_x"),
    ("LowerTorso_x",),
    ("Chest_x",),
    ("UpperArmL_x","UpperArmR_x"),
)


class GroundJump(stand.Balance):
    def __init__(self, xml):
        super().__init__(xml, "quiet")
        self.indices = []
        names = [self.model.joint(j).name for j in self.hinges]
        for family in CHANNELS:
            self.indices.append(np.array([names.index(n) for n in family]))
        assert self.model.nv-self.model.nu == 6 and self.model.nu==39

    def clearances(self):
        d=self.state
        return np.array([d.geom_xpos[g,1] - np.dot(np.abs(d.geom_xmat[g].reshape(3,3)[1]),self.model.geom_size[g]) for g in self.soles])

    def actuator_step(self, action):
        self.state.ctrl[:] = np.clip(action,-1,1)
        mj.mj_step(self.model,self.state,nstep=stand.FRAME_SKIP)
        mj.mj_forward(self.model,self.state)
        self.count+=1
        self.previous[:] = np.clip(action,-1,1)/.75

    def body_info(self):
        d=self.state
        feet,hit=self._contacts()
        return (feet,bool(hit),float(self._upright()[1]),float(d.qpos[1]),
                float(np.linalg.norm(d.qpos[[0,2]]-self.base)),
                float(np.linalg.norm(d.qvel[:3])),float(min(self.clearances())))


def sigmoid(x):
    return 1/(1+np.exp(-x))


def pulse(theta,k,start=.16):
    # Search timing and torque amplitudes from physics; no joint positions are prescribed.
    durations=.11+.36*sigmoid(theta[-4:])
    switches=start+np.cumsum(durations)
    pos=int(np.searchsorted(switches,k))
    if k<start or pos>=4:
        return None
    return .95*np.tanh(theta[:24].reshape(4,6)[pos])


def rollout(xml, actor, weights, seeds, coach, crouch_only=False):
    envs=[GroundJump(xml) for _ in seeds]
    obs=np.stack([e.reset(seed=s)[0] for e,s in zip(envs,seeds)])
    marks=[dict(dip=0.,air=0,run=0,rise=0.,clearance=0.,takeoff_height=e.height,
                takeoff_velocity=0.,grounded=False,landed=False,land_streak=0,
                stable=0,fallen=False,success=False,ended=False,drift=0.,launch_at=-1,peak_up=0.,launch_gain=0.,launch_height=0.,land_on=-1,crouch_quality=0.,crouch_streak=0) for e in envs]
    for k in range(N):
        alive=[i for i,x in enumerate(marks) if not x["ended"]]
        if not alive:
            break
        with torch.inference_mode():
            batch=actor.predict(obs[alive],deterministic=True)[0]
        for i,a in zip(alive,batch):
            e=envs[i]; x=marks[i]
            a=np.asarray(a,dtype=np.float32)*.75
            if x["launch_at"]<0:
                p=pulse(coach[i] if coach.ndim==2 else coach,k*e.dt)
            elif x["landed"]:
                p=.6*np.tanh(weights[i][18:24]) if k-x["land_on"]<13 else None
            else:
                tick=(k-x["launch_at"])*e.dt
                # Only search flight control torques here. Prior crouch is reused.
                p=pulse(weights[i],tick,start=0.)
            if p is not None:
                for dst,b in zip(e.indices,p):
                    a[dst]+=b
            e.actuator_step(a)
            feet,hit,up,h,drift,speed,clearance=e.body_info()
            x["drift"]=max(x["drift"],drift)
            if feet.all() and x["air"]==0:
                x["grounded"]=True
                x["dip"]=max(x["dip"],e.height-h)
            depth=e.height-h
            if x["launch_at"]<0 and k>=8:
                smooth=float(np.exp(-((depth-.066)/.038)**2))*float(np.exp(-(e.state.qvel[1]/.8)**2))
                x["crouch_quality"]=max(x["crouch_quality"],smooth*max(0.,up)**3*(.2+.4*feet.sum()))
                candidate=feet.all() and .035<=depth<=.15 and up>.88 and abs(e.state.qvel[1])<.6
                x["crouch_streak"]=x["crouch_streak"]+1 if candidate else 0
                if x["crouch_streak"]>=3:
                    x["launch_at"]=k+1;x["launch_height"]=h
                    if crouch_only:
                        x["ended"]=True
                        continue
            if x["launch_at"]>=0 and not x["landed"]:
                x["peak_up"]=max(x["peak_up"],float(e.state.qvel[1]))
                x["launch_gain"]=max(x["launch_gain"],h-x["launch_height"])
            airborne=bool(x["launch_at"]>=0 and not feet.any() and clearance>.003 and x["grounded"] and not x["landed"])
            if airborne:
                if x["run"]==0:
                    x["takeoff_height"]=h
                    x["takeoff_velocity"]=float(e.state.qvel[1])
                x["run"]+=1
                x["air"]=max(x["air"],x["run"])
                x["rise"]=max(x["rise"],h-x["takeoff_height"])
                x["clearance"]=max(x["clearance"],clearance)
            else:
                if x["air"]>=3 and feet.any() and not x["landed"]:
                    x["landed"]=True;x["land_on"]=k
                x["run"]=0
            if x["landed"] and feet.all() and up>.94 and abs(h-e.height)<.16 and speed<.32:
                x["land_streak"]+=1
                x["stable"]=max(x["stable"],x["land_streak"])
            elif x["landed"]:
                x["land_streak"]=0
            x["fallen"]=bool(hit or up<.65 or h<e.height-.37 or drift>.32 or not np.isfinite(e.state.qpos).all())
            x["success"]=bool(x["dip"]>=.035 and x["air"]>=4 and x["rise"]>=.04 and x["clearance"]>=.055
                               and x["takeoff_velocity"]>.24 and x["stable"]>=25 and drift<=.20 and not x["fallen"])
            x["ended"]=x["fallen"] or x["success"]
            obs[i]=e._observe(feet)
    scores=[]
    for x in marks:
        quality=(1.5*min(x["dip"]/.055,1)+2.5*min(x["air"]/5,1)+5.*min(x["rise"]/.07,1)
                 +2.*min(x["clearance"]/.08,1)+1.*float(x["landed"])
                 +2.*min(x["stable"]/25,1)+max(0.,min(1.,x["takeoff_velocity"]/.6))
                 -2.*x["fallen"]-4.*x["drift"]+4.*min(x["peak_up"]/.95,1.)+4.*min(x["launch_gain"]/.19,1.))
        scores.append(5.*x["crouch_quality"]+9.*(x["launch_at"]>=0)-2.*x["fallen"]-3.*x["drift"] if crouch_only else quality+18.*x["success"])
    return np.asarray(scores),marks


def summarize(marks):
    return {
       "trials":len(marks),
       "crouched":sum(x["dip"]>=.035 for x in marks),
       "airborne":sum(x["air"]>=4 and x["rise"]>=.04 and x["clearance"]>=.055 for x in marks),
       "loaded":sum(x["launch_at"]>=0 for x in marks),
       "landed_after_qualified_air":sum(x["landed"] and x["air"]>=4 and x["rise"]>=.04 and x["clearance"]>=.055 for x in marks),
       "median_upward_m_s":round(float(np.median([x["peak_up"] for x in marks])),3),
       "stable":sum(x["stable"]>=25 for x in marks),
       "success":sum(x["success"] for x in marks),
       "median_height_cm":round(100*float(np.median([x["rise"] for x in marks])),2),
    }


def evaluate(xml,net,theta,seeds,coach):
    return rollout(xml,net,np.repeat(theta[None,:],len(seeds),axis=0),seeds,coach)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stand",type=Path)
    p.add_argument("crouch",type=Path)
    p.add_argument("--out",default=Path("jump_results"),type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    t0=time.monotonic()
    xml=stand.build(json.loads((stand.ROOT/"motor_cloud_support/rig.json").read_text()))
    actor=PPO.load(a.stand,device="cpu")
    coach=np.asarray(json.loads(a.crouch.read_text())["theta"])
    if a.smoke:
        _,rows=evaluate(xml,actor,np.zeros(28),range(415000,415004),coach)
        assert not any(x["success"] for x in rows)
        print("JUMP_SMOKE",json.dumps(summarize(rows)),flush=True)
        return
    a.out.mkdir(parents=True,exist_ok=True)
    rg=np.random.default_rng(16120)
    # First optimize stable loaded crouch. A fast dip without sustained stance
    # is explicitly not good enough to enter the takeoff training.
    center=coach.copy()
    spread=np.full(28,.72)
    crouch_val=range(427500,427512)
    crouch_best=(-1,-999.)
    for g in range(36):
        trials=np.clip(center+rg.normal(0.,1.,(36,28))*spread,-3.,3.)
        trials[0]=coach
        args=np.repeat(trials,2,axis=0)
        rs,_=rollout(xml,actor,np.zeros_like(args),[426800+g*2,426801+g*2]*len(trials),args,True)
        ranks=rs.reshape(-1,2).mean(axis=1)
        elite=np.argsort(ranks)[-8:]
        attempt=trials[elite[-1]]
        vs,rows=rollout(xml,actor,np.zeros((len(crouch_val),28)),crouch_val,attempt,True)
        ck=(sum(q["launch_at"]>=0 for q in rows),float(vs.mean()))
        if ck>crouch_best:
            crouch_best=ck
            coach=attempt.copy()
        center=.23*center+.77*trials[elite].mean(axis=0)
        spread=np.maximum(.13,.3*spread+.7*trials[elite].std(axis=0))
        print("CROUCH_PROGRESS",g+1,json.dumps({"loaded":ck[0],"trials":len(rows),"score":ck[1]}),flush=True)
        if g>=10 and ck[0]>=11:
            break
    print("CROUCH_SELECTED",json.dumps({"loaded":crouch_best[0],"trials":len(crouch_val)}),flush=True)
    mu=np.zeros(28)
    # Prefer roughly quarter-second phases, with variance allowing large timing changes.
    mu[-4:]=-.6
    mu[1]=1.5 # Bias first exploration toward knee extension, not a prescribed motion.
    mu[0]=-.4
    mu[2]=-.4
    sd=np.full(28,.85); sd[-4:]=.9
    valid=tuple(range(427000,427010))
    test=tuple(range(428000,428050))
    champion=mu.copy(); best=(-1,-1,-999.)
    hist=[]
    for g in range(78):
        perturb=rg.normal(0.,1.,(24,28))
        bank=np.clip(mu+np.vstack((np.zeros((1,28)),perturb,-perturb))*sd,-3.0,3.0)
        train_seeds=range(426000+2*g,426002+2*g)
        jobs=np.repeat(bank,2,axis=0)
        score,_=rollout(xml,actor,jobs,list(train_seeds)*len(bank),coach)
        earned=score.reshape(-1,2).mean(axis=1)
        elite=np.argsort(earned)[-8:]
        contender=bank[elite[-1]]
        check,rows=evaluate(xml,actor,contender,valid,coach)
        q=summarize(rows)
        candidate=(q["success"],q["airborne"],float(check.mean()))
        if candidate>best:
            best=candidate
            champion=contender.copy()
            (a.out/"jump_policy.json").write_text(json.dumps({
              "standing_artifact_run":48121018181,"theta":champion.tolist(),
              "channels":CHANNELS,"control_hz":50,"relative_torque_limit":1.0,"crouch_theta":coach.tolist(),"mode":"crouch-triggered takeoff"
            },indent=2)+"\n")
        hist.append({"generation":g+1,"validation":q,"score":round(float(check.mean()),4)})
        print("JUMP_PROGRESS",json.dumps(hist[-1]),flush=True)
        mu=.25*mu+.75*bank[elite].mean(axis=0)
        sd=np.maximum(.12,.3*sd+.7*bank[elite].std(axis=0))
        if q["success"]>=9 and g>=7:
            break
    _,rows=evaluate(xml,actor,champion,test,coach)
    _,baseline=evaluate(xml,actor,np.zeros(28),test,coach)
    result={"crouch_validation_loaded":crouch_best[0],"before":summarize(baseline),"after":summarize(rows),"test_rows":rows,
            "generations":len(hist),"seconds":round(time.monotonic()-t0,2),"progress":hist}
    (a.out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    (a.out/"angelina.xml").write_text(xml+"\n")
    print("JUMP_FINAL",json.dumps({k:v for k,v in result.items() if k not in ("progress","test_rows")}),flush=True)


if __name__=="__main__":
    main()
