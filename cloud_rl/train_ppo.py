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

# Alena RL: direct torque PPO, trained on actual outcomes, no imitation or PD.
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from collections import Counter

OUT="rl_results"
os.makedirs(OUT,exist_ok=True)
open(OUT+"/angelina_physics.xml","w").write(xml)
DT=.02
SUB=int(round(DT/m.opt.timestep))
ROOT=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"Pelvis")
FEET=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"Foot"+s) for s in ["L","R"]]
FGEOM=[int(m.body_geomadr[b]) for b in FEET]
FLOOR=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"floor")
H0=float(m.qpos0[2])
assert m.nu==39 and m.nv==45
# Only the 39 hinge motors may exert commanded force.
assert np.all(m.actuator_trnid[:,0] != mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,"root"))
class Balance(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,noise=.012,seconds=10,train=False):
        super().__init__()
        self.d=mj.MjData(m)
        self.noise=noise
        self.seconds=seconds
        self.train=train
        self.action_space=spaces.Box(-1.,1.,(N,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(7+6+3*N+3+3+4+2,),dtype=np.float32)
        self.last=np.zeros(N,dtype=np.float32)
        self.steps=0
    def sensors(self):
        d=self.d
        mj.mj_subtreeVel(m,d)
        com=d.subtree_com[ROOT].copy()
        vel=d.subtree_linvel[ROOT].copy()
        center=d.geom_xpos[FGEOM,:2].mean(0)
        cap=com[:2]+vel[:2]/np.sqrt(9.81/max(com[2],.3))
        contacts=np.zeros(2)
        for i in range(d.ncon):
            c=d.contact[i]
            if FLOOR in (c.geom1,c.geom2):
                for j,gid in enumerate(FGEOM):
                    if gid in (c.geom1,c.geom2): contacts[j]=1
        return com,vel,center,cap,contacts
    def obs(self):
        d=self.d
        com,vel,center,cap,contacts=self.sensors()
        root=d.qpos[:7].copy()
        root[:2]=0 # translation invariance
        root[2]-=H0
        return np.clip(np.r_[root,d.qvel[:6]*.25,d.qpos[q],d.qvel[v]*.15,self.last,
                  com[:2]-center,com[2]-H0,vel*.4,
                  (cap-center)*3,d.geom_xpos[FGEOM,2]-.045,contacts],-10,10).astype(np.float32)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        d=self.d
        mj.mj_resetData(m,d)
        noise=self.noise
        d.qpos[q]=np.clip(self.np_random.normal(0,noise,N),low+.001,high-.001)
        d.qvel[v]=self.np_random.normal(0,noise*.4,N)
        self.last[:]=0
        self.steps=0
        mj.mj_forward(m,d)
        return self.obs(),{}
    def step(self,action):
        d=self.d
        a=np.clip(np.asarray(action,dtype=np.float32),-1,1)
        diff=a-self.last
        d.ctrl[:]=a*lim
        # No root force, external assistance, pose clamping or teacher motor output.
        for _ in range(SUB): mj.mj_step(m,d)
        mj.mj_forward(m,d)
        self.steps+=1
        self.last=a.copy()
        com,vel,center,cap,contacts=self.sensors()
        up=float(d.xmat[ROOT,8])
        h=float(d.qpos[2])
        finite=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        fallen=not finite or h<H0-.30 or up<.55
        cap_error=float(np.linalg.norm(cap-center))
        height_error=max(0.,H0-h)
        # Graded feedback for balance, vertical posture, leg extension, stable feet,
        # low velocity, smooth and economical muscle torques. Survival alone is insufficient.
        reward=(1.0+1.5*np.exp(-35*height_error**2)
                +1.5*np.exp(-8*(1-up))
                +1.2*np.exp(-40*min(cap_error,2)**2)
                +.35*contacts.sum()
                +.4*np.exp(-4*float(np.dot(d.qvel[:3],d.qvel[:3])))
                +.25*np.exp(-3*np.mean(d.qpos[q]**2))
                -.08*np.mean(a*a)-.15*np.mean(diff*diff)
                -.025*np.mean(np.minimum(d.qvel[v]**2,100)))
        if fallen: reward-=20
        info=dict(height=h,up=up,capture_cm=cap_error*100,contacts=int(contacts.sum()),fallen=fallen)
        return self.obs(),float(reward) if np.isfinite(reward) else -20.,bool(fallen),self.steps>=round(self.seconds/DT),info

def evaluate(model,base,number,seconds=5,noise=.012,trace_path=None):
    env=Balance(noise=noise,seconds=seconds)
    rows=[]
    for i in range(number):
        obs,_=env.reset(seed=base+i)
        trace=[]; errs=[]; tilts=[]; heights=[];contacts=[];ret=0.
        while True:
            action=np.zeros(N,np.float32) if model is None else model.predict(obs,deterministic=True)[0]
            obs,reward,done,trunc,info=env.step(action)
            ret+=reward;errs.append(info["capture_cm"]);tilts.append(float(np.degrees(np.arccos(np.clip(info["up"],-1,1)))))
            heights.append(info["height"]);contacts.append(info["contacts"])
            if trace_path and i==0:trace.append(dict(t=env.steps*DT,qpos=env.d.qpos.tolist(),torques=env.d.ctrl.tolist(),**info))
            if done or trunc:break
        if trace_path and i==0:
            with open(trace_path,"w") as f:json.dump(trace,f)
        rows.append(dict(seconds=env.steps*DT,success=bool(trunc and not done),reward=ret,mean_capture_cm=float(np.mean(errs)),mean_tilt_deg=float(np.mean(tilts)),mean_height=float(np.mean(heights)),mean_foot_contacts=float(np.mean(contacts))))
    return dict(trials=number,successes=sum(a["success"] for a in rows),mean_upright_seconds=float(np.mean([a["seconds"] for a in rows])),mean_capture_cm=float(np.mean([a["mean_capture_cm"] for a in rows])),mean_tilt_deg=float(np.mean([a["mean_tilt_deg"] for a in rows])),mean_height=float(np.mean([a["mean_height"] for a in rows])),mean_foot_contacts=float(np.mean([a["mean_foot_contacts"] for a in rows])),rows=rows)

class Feedback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.best=(-1,-1.,-1e9)
        self.next_eval=32768
        self.history=[]
    def _on_step(self):
        if self.num_timesteps>=self.next_eval:
            res=evaluate(self.model,7000,6,5)
            rank=(res["successes"],res["mean_upright_seconds"],-res["mean_capture_cm"])
            self.history.append(dict(steps=self.num_timesteps,**{k:v for k,v in res.items() if k!="rows"}))
            print("PPO_FEEDBACK",json.dumps(self.history[-1]),flush=True)
            if rank>self.best:
                self.best=rank
                self.model.save(OUT+"/best_policy")
            with open(OUT+"/progress.json","w") as f:json.dump(self.history,f,indent=2)
            self.next_eval+=32768
            # Auto-stop only on repeated 5s success and a fresh longer test.
            if res["successes"]==6 and self.num_timesteps>=262144:
                long=evaluate(self.model,8100,6,10)
                print("PPO_LONG_VALIDATION",json.dumps(long),flush=True)
                if long["successes"]==6:return False
        return True

set_random_seed(42)
baseline=evaluate(None,9000,20,5)
print("PPO_ZERO_BASELINE",json.dumps({k:v for k,v in baseline.items() if k!="rows"}),flush=True)
env=DummyVecEnv([lambda:Monitor(Balance(noise=.012,seconds=10,train=True)) for _ in range(8)])
env.seed(42)
agent=PPO("MlpPolicy",env,learning_rate=lambda p:2.5e-4*p+5e-5,n_steps=512,batch_size=256,n_epochs=8,gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=.001,vf_coef=.5,max_grad_norm=.5,
          policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=nn.Tanh,log_std_init=-1.5,ortho_init=True),
          device="cpu",seed=42,verbose=0)
callback=Feedback()
agent.learn(total_timesteps=1000000,callback=callback)
agent.save(OUT+"/last_policy")
best=PPO.load(OUT+"/best_policy",device="cpu") if os.path.exists(OUT+"/best_policy.zip") else agent
report=dict(scope="16 segment, 39 motor Angelina MuJoCo approximation; no external support or teacher; Godot transfer untested",
    training_steps=agent.num_timesteps,zero_baseline=baseline,
    test_5s=evaluate(best,9000,20,5,trace_path=OUT+"/stand_trace.json"),
    test_10s=evaluate(best,19000,20,10),
    noise_test_5s=evaluate(best,29000,20,5,noise=.025))
print("PPO_FINAL_REPORT",json.dumps({k:({kk:vv for kk,vv in v.items() if kk!="rows"} if isinstance(v,dict) else v) for k,v in report.items()}),flush=True)
with open(OUT+"/report.json","w") as f:json.dump(report,f,indent=2)
# Export the actual deterministic SB3 actor, no hidden control law.
policy=best.policy
layers=[l for l in policy.mlp_extractor.policy_net if isinstance(l,nn.Linear)]+[policy.action_net]
with open(OUT+"/actor_weights.json","w") as f:json.dump(dict(layers=[dict(weight=l.weight.detach().cpu().tolist(),bias=l.bias.detach().cpu().tolist()) for l in layers],hidden_activation="tanh",output="clip linear output to [-1,1] times motor torque limit",motor_ids=[x[0] for x in motors],torque_limits=lim.tolist(),observation="see Balance.obs in train_ppo.py"),f)
print("PPO_5_SECOND_GATE",report["test_5s"]["successes"],"/20",flush=True)
