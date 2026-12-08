"""Standing Angelina, frozen balance checkpoint + torque-controlled right arm."""
import argparse
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as E

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"feedback_train"))
import train_still as stand
from arm_grasp import ARM, TOP, collision_quat, ik, node, smooth, vec

CAP=39
MOVING=("UpperArmR","ForearmR","HandR")
MODES={
    "native":(False,.62,1.0,.045),
    "masked":(True,.62,1.0,.045),
    "slow":(True,.75,1.25,.06),
    "small":(True,.70,1.08,.035),
    "slow_near":(False,.68,1.22,.025),
}
ARM_TUNED=(.012899167102413026,.2033127396025926,.4600413471460791,.048878266034907546)


def scene(standing_xml,rig,width,depth,mass,friction,top,center):
    root=E.fromstring(standing_xml)
    world=root.find("worldbody"); motors=root.find("actuator")
    defaults=node(root,"default")
    node(defaults,"geom",solref=".012 1",solimp=".9 .95 .002",condim=4)
    # The torso is free. Only the right-arm capsule axes are corrected in this
    # test; leg geometry is exactly the frozen standing checkpoint's geometry.
    # The table is collidable; any body/table contact is a gate failure.
    floor=world.find("geom[@name='ground']")
    floor.set("conaffinity","18")
    node(world,"geom",name="table",type="box",pos=vec([center[0],top-.018,center[2]]),size=".067 .018 .066",
         friction="1 .01 .001",contype=4,conaffinity=26)
    obj=node(world,"body",name="object",pos=vec(center))
    node(obj,"freejoint",name="payload")
    node(obj,"geom",name="block",type="box",size=vec([width/2,.025,depth/2]),mass=mass,
         friction=f"{friction} .012 .001",contype=8,conaffinity=20)
    source={b["name"]:b for b in rig["bodies"]}
    for name in MOVING:
        g=root.find(f".//geom[@name='{name}_collider']")
        g.set("quat",vec(collision_quat(source[name]["geom"])))
    hand=root.find(".//body[@name='HandR']")
    node(hand,"site",name="grasp",pos="0 -.081 0",size=.005)
    for suffix,x,axis in (("L",-.049,"1 0 0"),("R",.049,"-1 0 0")):
        pad=node(hand,"body",name="pad_"+suffix,pos=f"{x} -.081 0")
        j="closure_"+suffix
        node(pad,"joint",name=j,type="slide",axis=axis,range="0 .034",damping=.35,armature=.003)
        node(pad,"geom",name="pad"+suffix,type="box",size=".007 .017 .021",mass=.03,
             friction=f"{friction} .018 .001",contype=16,conaffinity=13)
        node(motors,"position",name=j,joint=j,kp=1250,kv=9,ctrlrange="0 .034",forcerange="-7 7")
    return E.tostring(root,encoding="unicode")


class Body(stand.Balance):
    def __init__(self,xml):
        super().__init__(xml,"quiet")
        self.hinges=self.hinges[:CAP]
        self.qidx=self.qidx[:CAP]; self.vidx=self.vidx[:CAP]
        self.previous=np.zeros(CAP,dtype=np.float32)
        names=[self.model.joint(i).name for i in self.hinges]
        self.arm=np.array([i for i,n in enumerate(names) if n.startswith(MOVING)])
        assert len(self.arm)==8 and self.model.nv==53 and self.model.nu==41
        assert all(self.model.actuator_trnid[:CAP,0]!=self.model.joint("free_pelvis").id)

    def reset_body(self,seed):
        m,d=self.model,self.state
        rng=np.random.default_rng(seed)
        mj.mj_resetData(m,d)
        lo,hi=m.jnt_range[self.hinges].T
        d.qpos[self.qidx]=np.clip(rng.normal(0,.012,CAP),lo+.0001,hi-.0001)
        d.qvel[self.vidx]=rng.normal(0,.036,CAP)
        self.base=d.qpos[[0,2]].copy()
        m.geom_friction[self.ground,0]=self.neutral_friction*rng.uniform(.9,1.1)
        mj.mj_forward(m,d)
        bottom=min(d.geom_xpos[g,1]-np.dot(np.abs(d.geom_xmat[g].reshape(3,3)[1]),m.geom_size[g])
                   for g in self.soles)
        d.qpos[1]+=.001-bottom
        mj.mj_forward(m,d)
        self.sole_start=self._sole_xy().copy()
        self.previous.fill(0.)


def play(standing_xml,rig,policy,seed,mode,control=True,grip=True,record=False):
    rng=np.random.default_rng(seed+12000)
    wx,wz,mass,mu=rng.uniform([.040,.039,.045,.49],[.056,.054,.164,.84])
    top=TOP+rng.uniform(-.008,.008)
    center=np.array([rng.uniform(.294,.343),top+.026,rng.uniform(-.223,-.192)])
    estimate=center+rng.normal(0,[.0016,0,.0016]); estimate[1]=top+.043
    xml=scene(standing_xml,rig,wx,wz,mass,mu,top,center)
    env=Body(xml);env.reset_body(seed)
    d,m=env.state,env.model
    helper=mj.MjData(m)
    mask,begin,pace,orientation=MODES[mode]
    qa=env.qidx[env.arm]; va=env.vidx[env.arm]; al,ah=m.jnt_range[env.hinges[env.arm]].T
    cap=m.actuator_gear[env.arm,0]
    site=m.site("grasp").id; oid=m.body("object").id; bid=m.geom("block").id
    table=m.geom("table").id; fingers={m.geom("padL").id,m.geom("padR").id}
    q0=d.qpos[qa].copy()
    point0=d.site_xpos[site].copy()
    cache=q0.copy(); weak=0.; max_foot=0.; max_drift=0.; max_lift=0.; hold=0.; best_hold=0.
    touched=False; reason="timeout"; stable=False; traces=[]
    phase=0; phase_start=0.; contact_time=0.; settled=None
    target_close=np.clip(.042-wx/2+ARM_TUNED[0],0,.034)
    pre=point0.copy();pre[1]=estimate[1]+.145;pre[2]=-.030
    high=estimate+np.array([0,.115,0])
    bottom=lambda g: d.geom_xpos[g,1]-np.dot(np.abs(d.geom_xmat[g].reshape(3,3)[1]),m.geom_size[g])
    end=5.25
    for i in range(round(end/.02)):
        t=i*.02
        feet,hit=env._contacts()
        obs=env._observe(feet)
        if mask:
            # Neutral proxy for manually controlled joints; COM, feet, and pelvis are measured.
            for offset in (22,61,100): obs[offset+env.arm]=0.
        a=policy.predict(obs,deterministic=True)[0] if control else np.zeros(CAP)
        d.ctrl[:CAP]=stand.ACTION_SCALE*np.clip(a,-1,1)
        if phase==0 and t>=.22:
            phase=1;phase_start=t
        dt=t-phase_start
        palm=d.site_xpos[site].copy()
        clearance=min(bottom(g) for g in fingers)-top
        if phase==1 and dt>=.37 and clearance>.045:
            phase=2;phase_start=t;dt=0.
        if phase==2 and dt>=.35 and np.linalg.norm((palm-estimate)[[0,2]])<.047:
            phase=3;phase_start=t;dt=0.
        if phase==3 and dt>=.30 and np.linalg.norm(palm-estimate)<.033:
            phase=4;phase_start=t;dt=0.
        if phase==4 and contact_time>=.06:
            phase=5;phase_start=t;dt=0.
        if phase==5 and settled is None and dt>=ARM_TUNED[2]+.17:
            settled=t
        target=None
        if phase==1:
            target=point0+(pre-point0)*smooth(dt/(.72*pace))
        elif phase==2:
            target=pre+(high-pre)*smooth(dt/(.56*pace))
        elif phase in (3,4):
            target=high+(estimate-high)*smooth(dt/(.64*pace)) if phase==3 else estimate.copy()
            if clearance<.012:
                target[1]+=.009
        elif phase==5:
            target=estimate+np.array([0,.096*smooth(dt/ARM_TUNED[2]),0])
        if target is not None and i%5==0:
            helper.qpos[:]=d.qpos
            arm_orient=max(.045,orientation) if phase<3 else max(.095,orientation)
            cache,weak=ik(m,helper,site,qa,va,al,ah,target,cache,arm_orient)
        kp=np.array([112.,75.,85.,103.,70.,44.,35.,38.])
        kd=2.2*np.sqrt(kp/30.)
        desired=np.clip((kp*(cache-d.qpos[qa])-kd*d.qvel[va]+d.qfrc_bias[va])/cap,-1,1)
        d.ctrl[env.arm]=desired
        close=target_close*(smooth(dt/.12) if phase==4 else 1.) if grip and phase>=4 else 0.
        d.ctrl[-2:]=close
        env.previous[:]=np.clip(d.ctrl[:CAP]/stand.ACTION_SCALE,-1,1)
        mj.mj_step(m,d,nstep=5)
        mj.mj_forward(m,d)
        assert not np.any(d.xfrc_applied)
        hit=env._contacts()[1]
        max_foot=max(max_foot,float(np.linalg.norm(env._sole_xy()-env.sole_start,axis=1).max()))
        max_drift=max(max_drift,float(np.linalg.norm(d.qpos[[0,2]]-env.base)))
        if hit or env._upright()[1]<.75 or d.qpos[1]<env.height-.26:
            reason="fell";break
        if max_foot>.08 or max_drift>.15:
            reason="left_stance";break
        touch=set(); on_table=False; brace=None
        for c in d.contact:
            pair={c.geom1,c.geom2}
            if bid in pair:
                touch|=pair&fingers
                if table in pair:on_table=True
            elif table in pair:
                brace=m.geom(next(iter(pair-{table}))).name
        if brace:
            reason="braced_on_table_"+brace;break
        p=d.xpos[oid].copy()
        max_lift=max(max_lift,float(p[1]-top-.025))
        touched=touched or len(touch)==2
        contact_time=contact_time+.02 if len(touch)==2 else 0.
        if settled is not None:
            ok=len(touch)==2 and not on_table and p[1]>=top+.080 and np.linalg.norm(p[[0,2]]-center[[0,2]])<.10
            hold=hold+.02 if ok else 0.
            best_hold=max(hold,best_hold)
        if best_hold>=.54:
            stable=True;reason="success";break
        if record:
            traces.append({"t":float(t),"qpos":d.qpos.tolist(),"object":p.tolist(),
                           "site":d.site_xpos[site].tolist(),"phase":phase,"actual_bilateral_contact":len(touch)==2})
    else:
        stable=True
        reason="success" if best_hold>=.50 else f"stalled_phase_{phase}" if not touched else "released_or_low"
    return {"success":stable and best_hold>=.5,"upright_to_end":stable,"touched_both":touched,
            "hold_s":best_hold,"max_lift_m":max_lift,"foot_drift_m":max_foot,"pelvis_drift_m":max_drift,
            "elapsed_s":float(t),"ik_last_error_m":weak,"reason":reason,"phase_reached":phase,"trace":traces,"xml":xml if record else ""}


def measure(standing_xml,rig,ppo,seeds,mode,control=True,grip=True):
    cases=[play(standing_xml,rig,ppo,i,mode,control,grip) for i in seeds]
    reasons={}
    for r in cases: reasons[r["reason"]]=reasons.get(r["reason"],0)+1
    return {"trials":len(cases),"successes":sum(r["success"] for r in cases),
            "upright_to_end":sum(r["upright_to_end"] for r in cases),
            "both_pads_contact":sum(r["touched_both"] for r in cases),
            "average_lift_m":float(np.mean([r["max_lift_m"] for r in cases])),
            "average_hold_s":float(np.mean([r["hold_s"] for r in cases])),
            "reasons":reasons}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("standing",type=Path)
    p.add_argument("--out",type=Path,default=Path("whole_grasp_results"))
    p.add_argument("--quick",action="store_true")
    q=p.parse_args()
    torch.set_num_threads(1)
    xml=(q.standing/"angelina.xml").read_text()
    ppo=PPO.load(q.standing/"balance_policy.zip",device="cpu")
    rig=json.loads(Path("motor_cloud_support/rig.json").read_text())
    q.out.mkdir(exist_ok=True,parents=True)
    tune=range(6200,6204 if q.quick else 6212)
    candidate=[]
    for mode in MODES:
        result=measure(xml,rig,ppo,tune,mode,True,True)
        print("WHOLE_GRASP_TUNE",mode,json.dumps(result),flush=True)
        candidate.append((result["successes"],result["upright_to_end"],result["both_pads_contact"],result["average_lift_m"],mode))
    mode=max(candidate)[-1]
    fresh=range(7300,7310 if q.quick else 7400)
    full=measure(xml,rig,ppo,fresh,mode,True,True)
    no_balance=measure(xml,rig,ppo,fresh,mode,False,True)
    open_pad=measure(xml,rig,ppo,fresh,mode,True,False)
    if open_pad["successes"]!=0: raise RuntimeError("Open-pad negative control is invalid")
    pick=next((i for i in fresh if play(xml,rig,ppo,i,mode)["success"]),fresh.start)
    ex=play(xml,rig,ppo,pick,mode,record=True)
    (q.out/"whole_body_model.xml").write_text(ex.pop("xml"))
    (q.out/"trace.json").write_text(json.dumps(ex,indent=2))
    report={"scope":"free-base Angelina in MuJoCo; frozen balance PPO and calibrated arm with two pads",
            "main":full,"balance_off":no_balance,"open_pads":open_pad,
            "chosen_settings":mode,"tuning_seed_count":len(tune),"trace_seed":pick}
    (q.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("WHOLE_GRASP_FINAL",json.dumps(report),flush=True)


if __name__=="__main__":
    main()
