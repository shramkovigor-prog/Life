"""Cloud experiment: 16 rigid segments, 39 driven axes from Angelina physical_avatar.gd.
MuJoCo approximation of Godot morphology, not a byte-identical Godot physics model.
Coordinates: Godot (x,y,z) -> MuJoCo (x,-z,y). No external forces or root motors.
"""
import json, math, os, time
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import torch
from torch import nn

torch.set_num_threads(2)
torch.manual_seed(42)
rng=np.random.default_rng(42)
os.makedirs("full_body_results",exist_ok=True)
S=1.75/(.108+.845+.533+.127+.163)
def g(x,y,z): return np.array([x,-z,y],float)
def p(x,y,z): return S*g(x,y,z)
def fmt(x): return " ".join(str(float(a)) for a in x)
P={}
def segment(name,parent,a,b,mass,radius,box=None,offset=None,lo=None,hi=None,eff=None):
    P[name]=dict(parent=parent,a=a,b=b,mass=mass,radius=radius,box=box,offset=np.zeros(3) if offset is None else offset,lo=lo,hi=hi,eff=eff)
hp=p(0,.958,0); sp=hp+p(0,.055,0); ch=sp+p(0,.205,0); nk=ch+p(0,.273,0); hd=nk+p(0,.127,.012)
segment("Pelvis",None,hp,sp,10,.13,(.30,.19,.20))
segment("LowerTorso","Pelvis",sp,ch,8,.12,(.26,.19,.18),lo=(-24,-22,-19),hi=(30,22,19),eff=(38,18,28))
segment("Chest","LowerTorso",ch,nk,12,.14,(.31,.25,.21),lo=(-20,-20,-17),hi=(20,20,17),eff=(32,18,25))
# Head anchor at neck; its mass center corresponds to the original head collision.
segment("Head","Chest",nk,nk,4,.12,(.22,.25,.22),offset=hd-nk+g(0,.025,0),lo=(-35,-55,-25),hi=(35,55,25),eff=(8,5,6))
for side,sign in [("L",-1),("R",1)]:
    th=hp+p(sign*.102,-.035,0); sh=th+p(0,-.43,0); ft=sh+p(0,-.43,0)
    segment("Thigh"+side,"Pelvis",th,sh,7,.07,lo=(-55,-30,-30),hi=(85,30,30),eff=(65,22,45))
    segment("Shin"+side,"Thigh"+side,sh,ft,3.4,.045,lo=(-130,0,0),hi=(5,0,0),eff=(60,0,0))
    segment("Foot"+side,"Shin"+side,ft,ft,1,.05,(.12,.09,.23),offset=g(0,-.035,-.048),lo=(-32,-12,-20),hi=(45,12,20),eff=(34,7,18))
    ua=ch+p(sign*.185,.188,0)
    v=np.array([sign*.29,-.957,0]); v=v/np.linalg.norm(v)
    fa=ua+p(*(v*.295))
    v=np.array([sign*.12,-.99,-.04]); v=v/np.linalg.norm(v)
    ha=fa+p(*(v*.265))
    segment("UpperArm"+side,"Chest",ua,fa,1.8,.043,lo=(-75,-65,-65),hi=(100,65,65),eff=(17,10,13))
    segment("Forearm"+side,"UpperArm"+side,fa,ha,1.2,.034,lo=(-5,-25,0),hi=(135,25,0),eff=(12,6,0))
    segment("Hand"+side,"Forearm"+side,ha,ha,.45,.035,(.07,.11,.05),offset=g(0,-.045,0),lo=(-35,-25,-25),hi=(35,25,25),eff=(4,3,3))
lift=.002-min(P["Foot"+s]["a"][2]-.035-.045 for s in ["L","R"])
axes=[(1,0,0),(0,0,1),(0,-1,0)]
motors=[]
for name,d in P.items():
    if d["parent"]:
        for i in range(3):
            if d["eff"][i]>0: motors.append((d["parent"]+"/"+name+"/"+str(i),name+"_"+str(i),d["eff"][i],d["lo"][i],d["hi"][i]))
assert len(P)==16 and len(motors)==39
def build(free):
    root=ET.Element("mujoco",model="Angelina cloud physical adapter")
    ET.SubElement(root,"compiler",angle="degree",autolimits="true")
    ET.SubElement(root,"option",timestep=".004",gravity="0 0 -9.81",integrator="implicitfast",iterations="50")
    w=ET.SubElement(root,"worldbody")
    if free: ET.SubElement(w,"geom",name="floor",type="plane",size="10 10 .1",contype="1",conaffinity="2",friction=".95 .02 .002")
    def add(name,parent):
        d=P[name]; pa=P[d["parent"]]["a"] if d["parent"] else np.zeros(3)
        pos=d["a"]-pa
        if not d["parent"]: pos=pos+np.array([0,0,lift])
        b=ET.SubElement(parent,"body",name=name,pos=fmt(pos))
        if not d["parent"] and free: ET.SubElement(b,"freejoint",name="root")
        if d["parent"]:
            for i in range(3):
                if d["eff"][i]>0:
                    ET.SubElement(b,"joint",name=name+"_"+str(i),type="hinge",axis=fmt(axes[i]),range=fmt([d["lo"][i],d["hi"][i]]),damping=".6",armature=".025")
        c=(d["b"]-d["a"])*.5+d["offset"]
        attrs=dict(mass=str(d["mass"]),contype="2",conaffinity="1" if free else "0",friction=".95 .02 .002")
        if d["box"]:
            x,y,z=d["box"]
            ET.SubElement(b,"geom",type="box",pos=fmt(c),size=fmt([x/2,z/2,y/2]),**attrs)
        else:
            v=d["b"]-d["a"]; length=np.linalg.norm(v); unit=v/length
            half=max(.001,(max(2*d["radius"],.85*length)-2*d["radius"])/2)
            ET.SubElement(b,"geom",type="capsule",fromto=fmt(np.r_[c-unit*half,c+unit*half]),size=str(d["radius"]),**attrs)
        for child,info in P.items():
            if info["parent"]==name: add(child,b)
    add("Pelvis",w)
    a=ET.SubElement(root,"actuator")
    for label,j,eff,lo,hi in motors:
        ET.SubElement(a,"motor",name=j,joint=j,gear="1",ctrllimited="true",ctrlrange=fmt([-eff,eff]))
    return ET.tostring(root,encoding="unicode")
xml=build(True); fixed_xml=build(False)
open("full_body_results/angelina_physics.xml","w").write(xml)
open("full_body_results/angelina_fixed.xml","w").write(fixed_xml)
m=mj.MjModel.from_xml_string(xml); f=mj.MjModel.from_xml_string(fixed_xml)
d=mj.MjData(m); fd=mj.MjData(f)
N=len(motors)
def indices(model):
    ids=np.array([mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,j) for _,j,*_ in motors])
    return model.jnt_qposadr[ids],model.jnt_dofadr[ids]
fq,fv=indices(f); q,v=indices(m)
lim=np.array([x[2] for x in motors]); low=np.deg2rad([x[3] for x in motors]); high=np.deg2rad([x[4] for x in motors])
assert m.nu==f.nu==N and m.nbody-1==16
def tt(a): return torch.as_tensor(np.asarray(a),dtype=torch.float32)
def fit(x,y,epochs=60,seed=42):
    torch.manual_seed(seed)
    x,y=tt(x),tt(y)
    mean,std=x.mean(0),x.std(0).clamp_min(.03)
    ym,ys=y.mean(0),y.std(0).clamp_min(.03)
    net=nn.Sequential(nn.Linear(x.shape[1],128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,y.shape[1]))
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    def predict(a): return net((a-mean)/std)*ys+ym
    for ep in range(epochs):
        for ix in torch.randperm(len(x)).split(512):
            loss=(net((x[ix]-mean)/std)-(y[ix]-ym)/ys).square().mean()
            opt.zero_grad();loss.backward();opt.step()
    return net,predict,(mean,std,ym,ys)
def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))

# Alena feedback teacher, v1. Predict actual contacts and compare outcomes.
# All torques are internal motor actions. No applied external forces, root actuator
# or kinematic pose override during rollouts. Fixed model is used only by source setup.
from collections import Counter
import shutil
out="feedback_results"
os.makedirs(out,exist_ok=True)
open(out+"/angelina.xml","w").write(xml)
names={j:i for i,(_,j,*_) in enumerate(motors)}
root_id=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"Pelvis")
feet=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"Foot"+s) for s in ["L","R"]])
floor=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"floor")
foot_geoms=[int(m.body_geomadr[b]) for b in feet]
kp=np.clip(lim*2.5,8,160)
kd=np.clip(np.sqrt(kp)*1.0,2,14)
DT=.04
SUB=int(round(DT/m.opt.timestep))
neutral=np.zeros(N)
for s in ["L","R"]:
    neutral[names["Thigh"+s+"_0"]]=.08
    neutral[names["Shin"+s+"_0"]]=-.16
    neutral[names["Foot"+s+"_0"]]=.08
def goal(task,t):
    z=neutral.copy()
    u=.5-.5*np.cos(2*np.pi*min(t,3)/3)
    if task=="reach":
        z[names["UpperArmR_0"]]=-.55*u
        z[names["ForearmR_0"]]=.60*u
    if task=="squat":
        for s in ["L","R"]:
            z[names["Thigh"+s+"_0"]]+=.16*u
            z[names["Shin"+s+"_0"]]-=.32*u
            z[names["Foot"+s+"_0"]]+=.16*u
    return z
def reset(data,seed,noise):
    rr=np.random.default_rng(seed)
    mj.mj_resetData(m,data)
    # Same neutral initialization as previous experiment, no holding or support.
    data.qpos[q]=np.clip(rr.normal(0,noise,N),low+.001,high-.001)
    data.qvel[v]=rr.normal(0,noise*.4,N)
    mj.mj_forward(m,data)
def support(data):
    # Foot contact points and actual centre of mass velocity.
    mj.mj_subtreeVel(m,data)
    com=data.subtree_com[root_id].copy()
    vel=data.subtree_linvel[root_id].copy()
    pts=[]
    for i in range(data.ncon):
        c=data.contact[i]
        if floor in (c.geom1,c.geom2) and (c.geom1 in foot_geoms or c.geom2 in foot_geoms):
            pts.append(c.pos[:2].copy())
    centers=data.geom_xpos[foot_geoms,:2]
    center=centers.mean(0)
    # Use both feet geometric footprints as a target, and actual contact count as a sensor.
    # Foot rotations are included in prediction through the full contact simulation.
    if pts:
        points=np.asarray(pts)
        center=.75*center+.25*(points.min(0)+points.max(0))*.5
    capture=com[:2]+vel[:2]/np.sqrt(9.81/max(com[2],.25))
    return com,vel,center,capture,len(pts)
def obs(data,z):
    com,vel,center,cap,nc=support(data)
    return np.r_[data.qpos[:7],data.qvel[:6],data.qpos[q],data.qvel[v],z,com[:2]-center,vel[:2],cap-center,min(nc,8)/8].astype(np.float32)
def fallen(data):
    return bool(data.qpos[2]<hp[2]+lift-.30 or data.xmat[root_id,8]<.55 or not np.isfinite(data.qpos).all())
def feedback_target(data,z):
    # Lean/ankle/hip feedback using capture point and body tilt; signs are
    # also tested and corrected by the physics search below.
    com,vel,center,cap,nc=support(data)
    err=np.clip(cap-center,-.15,.15)
    pitch=float(data.xmat[root_id,5])
    roll=float(data.xmat[root_id,2])
    adj=z.copy()
    for s in ["L","R"]:
        adj[names["Foot"+s+"_0"]]+=np.clip(2.2*err[1]+.45*pitch,-.30,.30)
        adj[names["Thigh"+s+"_0"]]+=np.clip(-1.2*err[1]-.25*pitch,-.25,.25)
        adj[names["Foot"+s+"_2"]]+=np.clip(-2.2*err[0]-.45*roll,-.30,.30)
        adj[names["Thigh"+s+"_2"]]+=np.clip(1.2*err[0]+.25*roll,-.25,.25)
    return np.clip(adj,low+.001,high-.001)
def pd(data,z,bias=None):
    force=kp*(z-data.qpos[q])-kd*data.qvel[v]+.5*data.qfrc_bias[v]
    if bias is not None: force=force+bias*lim
    return np.clip(force,-lim,lim)
# Search 10 coordinated residuals, distributed into the real 39 motor axes.
B=np.zeros((N,10))
for s in ["L","R"]:
    sign=1 if s=="R" else -1
    for j,k,a in [("Foot",0,0),("Thigh",0,1),("Shin",0,2),("Foot",2,3),("Thigh",2,4)]:
        B[names[j+s+"_"+str(k)],a]=1
    B[names["Foot"+s+"_0"],5]=sign
    B[names["Thigh"+s+"_2"],6]=sign
    B[names["Shin"+s+"_0"],7]=sign
B[names["LowerTorso_0"],8]=1
B[names["Chest_0"],8]=.65
B[names["LowerTorso_2"],9]=1
B[names["Chest_2"],9]=.65
def loss(data,z,u):
    com,vel,center,cap,nc=support(data)
    e=cap-center
    tilt=1-data.xmat[root_id,8]
    h=max(0,hp[2]+lift-data.qpos[2]-.06)
    # Continuous feedback from physics, not a scripted success flag.
    return float(220*np.dot(e,e)+20*tilt+25*h*h+
        1.8*np.mean((data.qpos[q]-z)**2)+.018*np.mean((u/lim)**2)
        +.30*(nc==0)+.20*np.dot(vel[:2],vel[:2]))
scratch=mj.MjData(m)
state_spec=mj.mjtState.mjSTATE_INTEGRATION
state=np.empty(mj.mj_stateSize(m,state_spec))
def advance(data,u):
    data.ctrl[:]=np.clip(u,-lim,lim)
    for _ in range(SUB):
        mj.mj_step(m,data)
    mj.mj_forward(m,data)
def candidate_score(data,task,t,vec):
    mj.mj_setState(m,scratch,state,state_spec)
    mj.mj_forward(m,scratch)
    val=0.
    for k in range(7):
        z=goal(task,t+k*DT)
        u=pd(scratch,feedback_target(scratch,z),B@vec)
        advance(scratch,u)
        val+=loss(scratch,z,u)
        if fallen(scratch): return val+120+10*(7-k)
    return val+3*loss(scratch,z,u)
def coach(data,task,t,prev,rr):
    mj.mj_getState(m,data,state,state_spec)
    mean=prev*.75
    std=np.full(10,.20)
    best=mean.copy()
    bestval=float("inf")
    for it in range(2):
        cand=np.clip(mean+rr.normal(size=(12,10))*std,-.8,.8)
        cand[0]=best
        cand[1]=0
        vals=np.array([candidate_score(data,task,t,c) for c in cand])
        ix=np.argsort(vals)[:4]
        if vals[ix[0]]<bestval:
            best=cand[ix[0]].copy();bestval=float(vals[ix[0]])
        mean=cand[ix].mean(0)
        std=np.maximum(.045,cand[ix].std(0)*.85)
    z=goal(task,t)
    return pd(data,feedback_target(data,z),B@best),best
def diagnostic(data):
    com,vel,center,cap,nc=support(data)
    return dict(com_error_cm=float(np.linalg.norm(com[:2]-center)*100),
        capture_error_cm=float(np.linalg.norm(cap-center)*100),
        tilt_deg=float(np.degrees(np.arccos(np.clip(data.xmat[root_id,8],-1,1)))),
        foot_contacts=nc,pelvis_height_m=float(data.qpos[2]))
def rollout(task,seed,mode,predict=None,collect=None,trace=None,duration=5,noise=.012):
    reset(d,seed,noise)
    rr=np.random.default_rng(seed+112)
    last=np.zeros(10); err=[]; cap=[]; history=[]; steps=0
    for k in range(int(round(duration/DT))):
        t=k*DT;z=goal(task,t);x=obs(d,z)
        if mode=="coach" or collect is not None:
            target,last=coach(d,task,t,last,rr)
            if collect is not None: collect.append((x,target/lim))
        if mode=="coach": u=target
        elif mode=="baseline": u=np.clip(kp*(z-d.qpos[q])-kd*d.qvel[v]+.65*d.qfrc_bias[v],-lim,lim)
        elif mode=="zero": u=np.zeros(N)
        else:
            with torch.no_grad(): u=predict(tt(x[None]))[0].numpy()*lim
        advance(d,u)
        steps+=1
        err.append(np.mean((d.qpos[q]-z)**2))
        di=diagnostic(d);cap.append(di["capture_error_cm"]);history.append(di)
        if trace is not None:
            trace.append(dict(t=steps*DT,qpos=d.qpos.tolist(),torque=np.asarray(u).tolist(),**di))
        if fallen(d):break
    last_di=history[-1]
    causes=[]
    if last_di["capture_error_cm"]>12: causes.append("capture_point_outside_target")
    if last_di["tilt_deg"]>20: causes.append("torso_tilt")
    if last_di["foot_contacts"]==0: causes.append("lost_foot_contact")
    if last_di["pelvis_height_m"]<hp[2]+lift-.2: causes.append("pelvis_collapse")
    return dict(seconds=steps*DT,completed=steps==int(round(duration/DT)) and not fallen(d),
        angle_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(err)))),
        mean_capture_error_cm=float(np.mean(cap)),causes=causes,last=last_di)
tasks=["stand","reach","squat"]
samples=[]
teacher_train=[]
# Each task gets independent model-predictive demonstrations. No physical support.
for k in range(12):
    a=rollout(tasks[k%3],1000+k,"coach",collect=samples,noise=.004+.003*(k%4))
    teacher_train.append(a)
    print("COACH_DEMO",k,tasks[k%3],json.dumps(a),flush=True)
def fit_samples(ep,seed):
    a,b=map(np.asarray,zip(*samples))
    return fit(a,b,ep,seed)
def evaluate(predict,base=7000,number=4):
    return {task:[rollout(task,base+i,"neural",predict) for i in range(number)] for task in tasks}
def rank(e):
    rows=[a for arr in e.values() for a in arr]
    return (sum(a["completed"] for a in rows),float(np.mean([a["seconds"] for a in rows])),-float(np.mean([a["mean_capture_error_cm"] for a in rows])))
policy,predict,norm=fit_samples(100,51)
valid=evaluate(predict)
best=(policy,predict,norm,rank(valid))
feedback=[dict(round=0,validation_rank=best[3],samples=len(samples))]
# Feedback on states the neural controller really visits; label with the planner.
for it in range(3):
    for k in range(6):
        a=rollout(tasks[k%3],3000+100*it+k,"neural",predict,collect=samples,noise=.008+.003*(k%3))
        print("CORRECTION",it,k,json.dumps(a),flush=True)
    policy,predict,norm=fit_samples(90,52+it)
    val=evaluate(predict)
    score=rank(val)
    if score>best[3]:best=(policy,predict,norm,score)
    feedback.append(dict(round=it+1,validation_rank=score,samples=len(samples)))
    print("FEEDBACK_ROUND",json.dumps(feedback[-1]),flush=True)
policy,predict,norm,_=best
# Fresh independent seeds, not used for training or model selection.
evaluation={}
for task in tasks:
    evaluation[task]={}
    for mode in ["zero","baseline","coach","neural"]:
        rows=[]
        for i in range(5):
            trace=[] if i==0 and mode in ("coach","neural") else None
            rows.append(rollout(task,9000+i,mode,predict,trace=trace))
            if trace is not None:
                with open(out+"/"+task+"_"+mode+"_trace.json","w") as f: json.dump(trace,f)
        evaluation[task][mode]=dict(trials=len(rows),successes=sum(a["completed"] for a in rows),
            mean_upright_seconds=float(np.mean([a["seconds"] for a in rows])),
            mean_angle_rmse_deg=float(np.mean([a["angle_rmse_deg"] for a in rows])),
            mean_capture_error_cm=float(np.mean([a["mean_capture_error_cm"] for a in rows])),
            failure_causes=dict(Counter(c for a in rows if not a["completed"] for c in a["causes"])))
report=dict(scope="MuJoCo 16-segment Angelina approximation, no Godot integration",axes=N,training_samples=len(samples),
    training_coach_success=sum(a["completed"] for a in teacher_train),training_coach_trials=len(teacher_train),
    feedback_rounds=feedback,evaluation=evaluation,
    feedback="capture point, body tilt, contacts, height, joint errors; receding horizon physics and corrective demonstrations",
    assistant="Algorithmic feedback designed in chat; no live ChatGPT process inside GitHub runner")
print("ALENA_FEEDBACK_REPORT",json.dumps(report),flush=True)
with open(out+"/report.json","w") as f:json.dump(report,f,indent=2)
torch.save(dict(weights=policy.state_dict(),normalization=norm,motor_ids=[x[0] for x in motors]),out+"/policy.pt")
with open(out+"/policy_weights.json","w") as f:
    json.dump(dict(layers=[dict(weight=l.weight.detach().tolist(),bias=l.bias.detach().tolist()) for l in policy if isinstance(l,nn.Linear)],
        normalization=[a.tolist() for a in norm],motor_ids=[x[0] for x in motors],
        feature_order="root qpos7, root qvel6, q39, dq39, goal39, COM horizontal offset2, COM horizontal velocity2, capture offset2, contact count normalized1",
        action="39 normalized torques"),f)
print("NEURAL_5_SECOND_GATE",sum(evaluation[t]["neural"]["successes"] for t in tasks),"/15",flush=True)
