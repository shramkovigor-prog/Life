"""Life: independent two-finger contact-grasp experiment (not Angelina's arm)."""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco as mj

def xml(width, depth, mass, friction):
    return f"""<mujoco model="Life contact-grasp bench">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
    <default><geom solref=".012 1" solimp=".9 .95 .002" condim="4"/><joint damping="2"/></default>
    <worldbody>
      <geom name="table" type="plane" size="2 2 .1" friction="1 .01 .001"/>
      <body name="object" pos="0 0 .028">
        <freejoint name="payload"/>
        <geom name="block" type="box" size="{width/2} {depth/2} .025" mass="{mass}" friction="{friction} .015 .002"/>
      </body>
      <body name="carriage">
        <joint name="x" type="slide" axis="1 0 0" range="-.24 .24"/>
        <joint name="y" type="slide" axis="0 1 0" range="-.24 .24"/>
        <joint name="z" type="slide" axis="0 0 1" range=".069 .40"/>
        <geom type="box" name="palm" size=".076 .034 .009" mass=".35"/>
        <body name="left" pos="-.053 0 -.043">
          <joint name="a" type="slide" axis="1 0 0" range="0 .040"/>
          <geom name="padL" type="box" size=".008 .026 .022" mass=".045" friction="{friction} .015 .002"/>
        </body>
        <body name="right" pos=".053 0 -.043">
          <joint name="b" type="slide" axis="-1 0 0" range="0 .040"/>
          <geom name="padR" type="box" size=".008 .026 .022" mass=".045" friction="{friction} .015 .002"/>
        </body>
      </body>
    </worldbody>
    <actuator>
      <position name="go_x" joint="x" kp="700" kv="30" ctrlrange="-.24 .24"/>
      <position name="go_y" joint="y" kp="700" kv="30" ctrlrange="-.24 .24"/>
      <position name="go_z" joint="z" kp="950" kv="38" ctrlrange=".069 .40"/>
      <position name="close_left" joint="a" kp="1600" kv="11" ctrlrange="0 .04" forcerange="-8 8"/>
      <position name="close_right" joint="b" kp="1600" kv="11" ctrlrange="0 .04" forcerange="-8 8"/>
    </actuator>
    </mujoco>"""

def smooth(u):
    u = min(1., max(0., u))
    return u*u*(3.-2.*u)

def episode(seed, params, grip=True, collect=False):
    rng = np.random.default_rng(seed)
    width, depth, mass, friction = rng.uniform([.040,.040,.050,.40],[.060,.056,.220,.80])
    xy = rng.uniform(-.085,.085,2)
    # Perfect scene observation is not assumed: pose readout has fixed error this trial.
    observed = xy + rng.normal(0,.003,2)
    width_readout = width + rng.normal(0,.002)
    model = mj.MjModel.from_xml_string(xml(width,depth,mass,friction))
    data = mj.MjData(model)
    oid = model.body("object").id
    bid = model.geom("block").id
    table = model.geom("table").id
    fingers = (model.geom("padL").id, model.geom("padR").id)
    root = model.jnt_qposadr[model.joint("payload").id]
    data.qpos[root:root+2] = xy
    addr = [model.jnt_qposadr[model.joint(n).id] for n in ("x","y","z","a","b")]
    initial = np.array([-.14,.095,.185])
    data.qpos[addr] = np.r_[initial,0.,0.]
    mj.mj_forward(model,data)
    squeeze,dwell,ascend=params
    t_close=1.04
    t_raise=t_close+dwell
    t_hold=t_raise+ascend+.12
    contact_window=0.
    max_window=0.
    both_steps=0
    high=0.
    max_slip=0.
    frames=[]
    dt=float(model.opt.timestep)
    for i in range(round((t_hold+.65)/dt)):
        t=i*dt
        goal=np.r_[initial[:2]+(observed-initial[:2])*smooth(t/.55),
                   initial[2]+(.080-initial[2])*smooth((t-.55)/.43)]
        goal[2] += .14*smooth((t-t_raise)/ascend)
        close=np.clip(.045-width_readout/2+squeeze,0,.040)*smooth((t-t_close)/.085)
        data.ctrl[:]=np.r_[goal,close,close] if grip else np.r_[goal,0.,0.]
        mj.mj_step(model,data)
        p=data.xpos[oid].copy()
        touches=set()
        table_touch=False
        for c in data.contact:
            if bid not in (c.geom1,c.geom2):
                continue
            other=c.geom2 if c.geom1==bid else c.geom1
            if other in fingers: touches.add(other)
            if other==table: table_touch=True
        high=max(high,float(p[2])-.025)
        both=len(touches)==2
        if t>=t_hold:
            both_steps+=both
            slip=float(np.linalg.norm(p[:2]-xy))
            max_slip=max(max_slip,slip)
            contact_window=contact_window+dt if both and not table_touch and p[2]>.105 and slip<.045 else 0.
            max_window=max(max_window,contact_window)
        if collect and i%5==0:
            frames.append({"t":t,"object_xyz":p.tolist(),"grip_xyz":data.qpos[addr[:3]].tolist(),
                           "closure":data.qpos[addr[3:]].tolist(),"both":both})
    return {"success":max_window>=.50, "hold_s":max_window, "lift_m":high, "bilateral_frames":both_steps,
            "drift_m":max_slip,"mass_kg":mass,"friction":friction,"frames":frames}

def measure(params, seeds, grip=True):
    rows=[episode(s,params,grip) for s in seeds]
    return {"trials":len(rows),"successes":sum(r["success"] for r in rows),
            "mean_hold_s":float(np.mean([r["hold_s"] for r in rows])),
            "mean_lift_m":float(np.mean([r["lift_m"] for r in rows]))}

def train(n=20):
    initial=np.array([.0004,.11,.20])
    rng=np.random.default_rng(13)
    seeds=range(1100,1116)
    options=[initial]
    for _ in range(n):
        options.append(rng.uniform([.001,.10,.16],[.015,.37,.75]))
    scored=[]
    for option in options:
        q=measure(option,seeds)
        scored.append((q["successes"],q["mean_hold_s"],q["mean_lift_m"],option))
    return initial, max(scored,key=lambda x:x[:3])[3],len(options)*len(seeds)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("grasp_results"))
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    initial,learned,trials=train(5 if a.quick else 20)
    tests=range(2100,2112 if a.quick else 2200)
    baseline=measure(initial,tests)
    learned_stats=measure(learned,tests)
    ablated=measure(learned,tests,False)
    assert ablated["successes"]==0,"Object moved without closing grip"
    example=next((s for s in tests if episode(s,learned)["success"]),None)
    if example is not None:
        r=episode(example,learned,collect=True)
        (a.out/"trace.json").write_text(json.dumps(r,indent=2))
    report={"scope":"separate carriage with two physical pads; not Angelina or Godot",
            "method":"simulation-based calibration, not pretrained neural arm",
            "training_trials":trials,"baseline":baseline,"trained":learned_stats,"open_grip_control":ablated,
            "learned_parameters":learned.tolist(),"example_seed":example}
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("GRASP_FINAL",json.dumps(report),flush=True)

if __name__=="__main__":
    main()
