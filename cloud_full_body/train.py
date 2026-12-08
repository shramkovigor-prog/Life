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
# 39-axis inverse dynamics diagnostic on fixed pelvis, all joints coupled.
# The separate free-base experiment below tests actual unsupported motion.
count=14000
pos=rng.uniform(low*.65,high*.65,(count,N))
vel=rng.uniform(-1.8,1.8,(count,N)); acc=rng.uniform(-7,7,(count,N))
X=np.concatenate((pos,vel,acc),axis=1).astype(np.float32); Y=np.empty((count,N),np.float32)
for i in range(count):
    fd.qpos[fq]=pos[i]; fd.qvel[fv]=vel[i]; fd.qacc[fv]=acc[i]
    mj.mj_inverse(f,fd); Y[i]=fd.qfrc_inverse[fv]
net,inv,norm=fit(X[:12000],Y[:12000],100)
with torch.no_grad(): pred=inv(tt(X[12000:])).numpy()
inv_rmse=rmse(pred,Y[12000:])
baseline_rmse=rmse(np.broadcast_to(Y[:12000].mean(0),Y[12000:].shape),Y[12000:])
torch.save(dict(weights=net.state_dict(),normalization=norm,motor_ids=[x[0] for x in motors]),"full_body_results/inverse_dynamics.pt")
print("FULL_BODY_INVERSE",json.dumps(dict(rmse=inv_rmse,mean_baseline=baseline_rmse)),flush=True)
# Learn a closed-loop teacher in actual free-body contact simulation. Teacher uses joint
# PD and gravity compensation, not an external pelvis force. It is not used in neural evaluation.
kp=np.clip(lim*2.3,7,160); kd=np.clip(np.sqrt(kp)*.9,2,13)
neutral=np.zeros(N)
names={j:i for i,(_,j,*_) in enumerate(motors)}
def goal(task,t):
    z=neutral.copy()
    if task=="reach":
        u=.5-.5*np.cos(2*np.pi*min(t,3)/3)
        z[names["UpperArmR_0"]]=-.65*u
        z[names["ForearmR_0"]]=.72*u
    elif task=="squat":
        u=.5-.5*np.cos(2*np.pi*min(t,3)/3)
        for s in ["L","R"]:
            z[names["Thigh"+s+"_0"]]=.24*u
            z[names["Shin"+s+"_0"]]=-.48*u
            z[names["Foot"+s+"_0"]]=.24*u
    return z
def reset(seed,noise):
    rr=np.random.default_rng(seed)
    mj.mj_resetData(m,d)
    d.qpos[q]=np.clip(rr.normal(0,noise,N),low+.001,high-.001)
    d.qvel[v]=rr.normal(0,noise*.4,N)
    mj.mj_forward(m,d)
def obs(z):
    return np.r_[d.qpos[:7],d.qvel[:6],d.qpos[q],d.qvel[v],z].astype(np.float32)
def teacher(z):
    return np.clip(kp*(z-d.qpos[q])-kd*d.qvel[v]+d.qfrc_bias[v]*.65,-lim,lim)
def fallen():
    return d.qpos[2]<hp[2]+lift-.30 or abs(d.qpos[4])>.55 or abs(d.qpos[5])>.55 or not np.isfinite(d.qpos).all()
def rollout(task,seed,noise,mode,policy=None,collect=None,duration=5):
    reset(seed,noise); err=[]; steps=0
    for k in range(int(duration/.02)):
        z=goal(task,k*.02); x=obs(z); torque=teacher(z)
        if collect is not None: collect.append((x,torque/lim))
        if mode=="zero": u=np.zeros(N)
        elif mode=="teacher": u=torque
        else:
            with torch.no_grad(): u=policy(tt(x[None]))[0].numpy()*lim
        d.ctrl[:]=np.clip(u,-lim,lim)
        for _ in range(5): mj.mj_step(m,d)
        steps+=1; err.append(np.mean((z-d.qpos[q])**2))
        if fallen(): break
    return dict(seconds=steps*.02,completed=steps==int(duration/.02) and not fallen(),angle_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(err)))),height=float(d.qpos[2]))
tasks=["stand","reach","squat"]
samples=[]
for k in range(105):
    rollout(tasks[k%3],1000+k,.005+.025*(k%5)/4,"teacher",collect=samples)
def train_policy(epochs,seed):
    a,b=map(np.asarray,zip(*samples))
    return fit(a,b,epochs,seed)
policy,predict,stats=train_policy(65,43)
# DAgger: label states actually visited by the neural-only controller.
for iteration in range(2):
    for k in range(30):
        rollout(tasks[k%3],3000+iteration*100+k,.005+.02*(k%3)/2,"neural",predict,collect=samples)
    policy,predict,stats=train_policy(50,44+iteration)
torch.save(dict(weights=policy.state_dict(),normalization=stats,motor_ids=[x[0] for x in motors],feature_order="root qpos7, root qvel6, joint qpos39, joint qvel39, goal39",action="normalized torque"),"full_body_results/free_body_policy.pt")
report=dict(scope="Angelina-derived full-body MuJoCo approximation; not yet Godot integration",bodies=16,actuated_axes=N,total_mass_kg=float(m.body_mass.sum()),inverse_train=12000,inverse_holdout=2000,inverse_torque_rmse_Nm=inv_rmse,mean_torque_baseline_rmse_Nm=baseline_rmse,policy_samples=len(samples),evaluation={})
for task in tasks:
    report["evaluation"][task]={}
    for mode in ["zero","teacher","neural"]:
        results=[rollout(task,9000+i,.012,mode,predict) for i in range(10)]
        report["evaluation"][task][mode]=dict(mean_upright_seconds=float(np.mean([a["seconds"] for a in results])),completed=sum(a["completed"] for a in results),trials=10,mean_joint_rmse_deg=float(np.mean([a["angle_rmse_deg"] for a in results])))
print("FULL_BODY_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
with open("full_body_results/report.json","w") as out: json.dump(report,out,indent=2)
# Portable weights for future GDScript adapter; evaluation was on MuJoCo only.
with open("full_body_results/policy_weights.json","w") as out:
    json.dump(dict(layers=[dict(weight=layer.weight.detach().tolist(),bias=layer.bias.detach().tolist()) for layer in policy if isinstance(layer,nn.Linear)],normalization=[x.tolist() for x in stats],motor_ids=[x[0] for x in motors],units="radians, metres, normalized motor torques",feature_order="root qpos7, root qvel6, joint qpos39, joint qvel39, goal39"),out)
assert np.isfinite(inv_rmse)
