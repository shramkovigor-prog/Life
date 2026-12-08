"""Fixed-torso extraction of Angelina's exported shoulder, elbow and wrist."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as E

import mujoco as mj
import numpy as np

TOP=.79
LIFT=.09
ARM=("UpperArmR","ForearmR","HandR")

def vec(a): return " ".join(f"{float(x):.9g}" for x in a)
def node(parent,tag,**kw): return E.SubElement(parent,tag,{k:str(v) for k,v in kw.items()})

def collision_quat(geo):
    if geo["type"]!="capsule":
        return geo["quat"]
    # Godot CapsuleShape3D has a Y axis; MuJoCo capsule has a Z axis.
    w,x,y,z=geo["quat"]
    return np.array([w+x,x-w,y-z,z+y])*np.sqrt(.5)

def scene(rig,width,depth,mass,friction):
    root=E.Element("mujoco",model="Life Angelina shoulder-elbow-wrist grasp")
    node(root,"compiler",angle="degree",autolimits="true")
    node(root,"option",timestep=".004",gravity="0 -9.81 0",integrator="implicitfast",cone="elliptic")
    default=node(root,"default")
    node(default,"geom",solref=".012 1",solimp=".9 .95 .002",condim=4)
    world=node(root,"worldbody")
    actuators=node(root,"actuator")
    node(world,"geom",name="table",type="box",pos=vec([.34,TOP-.04,-.26]),size=".34 .04 .32",friction="1 .01 .001")
    obj=node(world,"body",name="object",pos=vec([.30,TOP+.025,-.20]))
    node(obj,"freejoint",name="payload")
    node(obj,"geom",name="block",type="box",size=vec([width/2,.025,depth/2]),mass=mass,friction=f"{friction} .01 .001")
    source={b["name"]:b for b in rig["bodies"]}
    bychild={j["b"]:j for j in rig["joints"]}
    chest=source["Chest"]
    parent=node(world,"body",name="FixedChest",pos=vec(chest["pos"]))
    last=np.array(chest["pos"])
    node(parent,"geom",name="chest",type="box",size=vec(chest["geom"]["size"]),mass=chest["mass"],contype=0,conaffinity=0)
    motors=[]
    for name in ARM:
        src=source[name]; pos=np.array(src["pos"]); g=src["geom"]
        parent=node(parent,"body",name=name,pos=vec(pos-last))
        j=bychild[src["id"]]
        anchor=np.asarray(j["anchor"])-pos
        for k,axis in enumerate("xyz"):
            if j["effort"][k]<=0: continue
            joint=f"{name}_{axis}"; motors.append(joint)
            node(parent,"joint",name=joint,type="hinge",axis=vec(np.eye(3)[k]),pos=vec(anchor),
                 range=vec([j["lo"][k],j["hi"][k]]),damping=.24,armature=.012)
            limit=j["effort"][k]
            node(actuators,"motor",name=joint,joint=joint,ctrlrange=vec([-limit,limit]))
        node(parent,"geom",name=name+"_collider",type=g["type"],pos=vec(g["pos"]),quat=vec(collision_quat(g)),
             size=vec(g["size"]),mass=src["mass"],friction=".5 .01 .001",contype=2,conaffinity=1)
        last=pos
    node(parent,"site",name="grasp",pos="0 -.081 0",size=.005)
    for suffix,x,axis in (("L",-.049,"1 0 0"),("R",.049,"-1 0 0")):
        finger=node(parent,"body",name="pad_"+suffix,pos=f"{x} -.081 0")
        j="closure_"+suffix
        node(finger,"joint",name=j,type="slide",axis=axis,range="0 .034",damping=.35,armature=.003)
        node(finger,"geom",name="pad"+suffix,type="box",size=".007 .017 .021",mass=.03,friction=f"{friction} .018 .002",contype=2,conaffinity=1)
        node(actuators,"position",name=j,joint=j,kp=1250,kv=9,ctrlrange="0 .034",forcerange="-7 7")
    # Only payload/table contacts with the physical arm; do not let overlapping
    # adjacent arm collision volumes collide with each other.
    return E.tostring(root,encoding="unicode"), motors


def smooth(x):
    x=np.clip(x,0.,1.)
    return float(x*x*(3.-2.*x))


def ik(model,source,site,qa,va,low,hi,target,seed,orient):
    q=np.array(seed)
    pos_j=np.zeros((3,model.nv)); rot_j=np.zeros((3,model.nv))
    err3=np.zeros(3); iq=np.zeros(4); desired=np.array([1.,0.,0.,0.])
    for _ in range(48):
        source.qpos[qa]=q
        mj.mj_forward(model,source)
        dx=target-source.site_xpos[site]
        mj.mju_mat2Quat(iq,source.site_xmat[site])
        mj.mju_subQuat(err3,desired,iq)
        rot=np.asarray(source.site_xmat[site]).reshape(3,3)@err3
        if np.linalg.norm(dx)<.0008 and np.linalg.norm(rot)<.10: break
        mj.mj_jacSite(model,source,pos_j,rot_j,site)
        j=np.vstack([pos_j[:,va],orient*rot_j[:,va]])
        bias=.001*np.eye(6)
        dq=j.T@np.linalg.solve(j@j.T+bias,np.r_[dx,orient*rot])
        q=np.clip(q+.80*np.clip(dq,-.15,.15),low+.002,hi-.002)
    return q,float(np.linalg.norm(dx))


def attempt(rig,seed,settings,grip=True,record=False):
    rng=np.random.default_rng(seed)
    wx, wz,mass,mu=rng.uniform([.040,.038,.045,.45],[.057,.054,.175,.85])
    center=np.array([rng.uniform(.285,.345),TOP+.026,rng.uniform(-.227,-.187)])
    estimate=center+rng.normal(0,[.0015,0,.0015])
    estimate[1]=TOP+.032
    parsed,names=scene(rig,wx,wz,mass,mu)
    model=mj.MjModel.from_xml_string(parsed)
    sim=mj.MjData(model); helper=mj.MjData(model)
    ix=np.array([model.joint(n).id for n in names]); qa=model.jnt_qposadr[ix]; va=model.jnt_dofadr[ix]
    low,hi=model.jnt_range[ix].T
    aid=np.array([model.actuator(n).id for n in names]); torque_max=model.actuator_ctrlrange[aid,1]
    squeeze,dwell,ascend,orient=settings
    site=model.site("grasp").id; obj=model.body("object").id
    block=model.geom("block").id; table=model.geom("table").id
    pads={model.geom("padL").id,model.geom("padR").id}
    root=model.jnt_qposadr[model.joint("payload").id]
    sim.qpos[root:root+3]=center
    base=np.zeros(len(names));base[names.index("ForearmR_x")]=.47
    p0,p1,p2=estimate+[0,.113,.045],estimate,estimate+[0,LIFT,0]
    q0,e0=ik(model,helper,site,qa,va,low,hi,p0,base,orient)
    q1,e1=ik(model,helper,site,qa,va,low,hi,p1,q0,orient)
    q2,e2=ik(model,helper,site,qa,va,low,hi,p2,q1,orient)
    sim.qpos[qa]=q0
    mj.mj_forward(model,sim)
    dt=model.opt.timestep
    t_close=1.06
    t_raise=t_close+dwell
    hold_start=t_raise+ascend+.11
    finger_target=np.clip(.042-wx/2+squeeze,0,.034)
    best_hold=held=max_h=0.0
    trace=[]
    kp=np.array([112.,75.,85.,103.,70.,44.,35.,38.])
    kd=2.2*np.sqrt(kp/30.)
    for i in range(round((hold_start+.68)/dt)):
        t=i*dt
        if t<t_raise:
            q=q0+(q1-q0)*smooth((t-.14)/.81)
        else:
            q=q1+(q2-q1)*smooth((t-t_raise)/ascend)
        raw=kp*(q-sim.qpos[qa])-kd*sim.qvel[va]+sim.qfrc_bias[va]
        sim.ctrl[aid]=np.clip(raw,-torque_max,torque_max)
        close=finger_target*smooth((t-t_close)/.10) if grip else 0.
        sim.ctrl[-2:]=close
        mj.mj_step(model,sim)
        p=sim.xpos[obj].copy()
        touches=set()
        on_table=False
        for c in sim.contact:
            if block not in (c.geom1,c.geom2):continue
            o=c.geom2 if c.geom1==block else c.geom1
            if o in pads: touches.add(o)
            if o==table:on_table=True
        max_h=max(max_h,float(p[1]-TOP-.025))
        if t>=hold_start:
            ok=len(touches)==2 and not on_table and p[1]>=TOP+.080 and np.linalg.norm(p[[0,2]]-center[[0,2]])<.10
            held=held+dt if ok else 0.
            best_hold=max(best_hold,held)
        if record and i%5==0:
            trace.append({"t":float(t),"qpos":sim.qpos.tolist(),"object":p.tolist(),"site":sim.site_xpos[site].tolist(),
                          "both_pad_contacts":len(touches)==2})
    return {"success":best_hold>=.5,"hold_s":best_hold,"lift_m":max_h,
            "ik_error_m":[e0,e1,e2],"trace":trace,"xml":parsed if record else ""}


def measure(rig,parameters,seeds,grip=True):
    rows=[attempt(rig,i,parameters,grip) for i in seeds]
    return {"trials":len(rows),"successes":sum(x["success"] for x in rows),
            "mean_hold_s":float(np.mean([x["hold_s"] for x in rows])),
            "mean_lift_m":float(np.mean([x["lift_m"] for x in rows])),
            "mean_ik_error_m":np.mean([x["ik_error_m"] for x in rows],axis=0).tolist()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("arm_grasp_results"))
    parser.add_argument("--quick",action="store_true")
    a=parser.parse_args()
    rig=json.loads(Path("motor_cloud_support/rig.json").read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(721)
    params=[np.array([.0088325,.218516,.16098,.10])]
    for i in range(6 if a.quick else 16):
        params.append(rng.uniform([.005,.18,.23,.045],[.018,.48,.70,.22]))
    grid=range(3200,3208 if a.quick else 3216)
    ranked=[]
    for x in params:
        score=measure(rig,x,grid)
        print("ARM_TUNE",json.dumps({"parameters":x.tolist(),**score}),flush=True)
        ranked.append((score["successes"],score["mean_hold_s"],score["mean_lift_m"],x))
    best=max(ranked,key=lambda x:x[:3])[3]
    fresh=range(4400,4412 if a.quick else 4500)
    before=measure(rig,params[0],fresh)
    after=measure(rig,best,fresh)
    open_grip=measure(rig,best,fresh,False)
    if open_grip["successes"]!=0:raise RuntimeError("Open pads invalidated grasp control")
    example=next((i for i in fresh if attempt(rig,i,best)["success"]),None)
    if example is not None:
        r=attempt(rig,example,best,record=True)
        (a.out/"arm_model.xml").write_text(r.pop("xml"))
        (a.out/"trace.json").write_text(json.dumps(r,indent=2))
    report={"scope":"Angelina's exported right arm with fixed chest, added two physical pads; not a whole-body or Godot test",
            "strategy":"torque-limited shoulder/elbow/wrist with physics tuning; no Cartesian carriage or neural policy",
            "capsule_Y_to_Z_corrected":True,"baseline":before,"tuned":after,"negative_open_pads":open_grip,
            "train_episodes":len(params)*len(grid),"parameters":best.tolist(),"example_seed":example}
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("ARM_GRASP_FINAL",json.dumps(report),flush=True)


if __name__=="__main__":
    main()
