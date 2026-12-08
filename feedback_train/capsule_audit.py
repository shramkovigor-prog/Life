"""Audit the Godot capsule axis in the exported MuJoCo body."""
import argparse,json,xml.etree.ElementTree as ET
from pathlib import Path
import mujoco as m
import numpy as np
import torch
from stable_baselines3 import PPO
import train_still as stand
import train_fast_lift as lift

def v(s): return np.fromstring(s,sep=" ")
def fmt(x): return " ".join(f"{z:.12g}" for z in x)

def corrected(xml):
    root=ET.fromstring(xml)
    changed=0
    # Godot's local Y is the cylinder direction. Explicit endpoints avoid
    # any MuJoCo primitive-axis/quaternion ambiguity.
    for g in root.findall('.//geom[@type="capsule"]'):
        c=v(g.attrib.pop("pos"))
        q=v(g.attrib.pop("quat"))
        r,h=v(g.attrib.pop("size"))
        axis=np.zeros(3)
        m.mju_rotVecQuat(axis,np.array([0.,1.,0.]),q)
        g.set("fromto",fmt(np.r_[c-axis*h,c+axis*h]))
        g.set("size",fmt([r]))
        changed+=1
    assert changed==8, changed
    return ET.tostring(root,encoding="unicode")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("xml",type=Path)
    p.add_argument("stand",type=Path)
    p.add_argument("lift",type=Path)
    p.add_argument("--out",type=Path,default=Path("axis_results"))
    a=p.parse_args()
    torch.set_num_threads(1)
    old=a.xml.read_text();new=corrected(old)
    a.out.mkdir(exist_ok=True)
    (a.out/"angelina_capsule_corrected.xml").write_text(new+"\n")
    stand_model=PPO.load(a.stand,device="cpu");lift_model=PPO.load(a.lift,device="cpu")
    result={}
    for label,xml in (("previous",old),("corrected",new)):
        result[label]={
            "stand":stand.evaluate(xml,stand_model,range(264000,264040),"quiet"),
            "stand_push":stand.evaluate(xml,stand_model,range(264000,264040),"push"),
            "lift":lift.brief(lift.measure(xml,lift_model,range(265000,265100),True)),
        }
        print("AXIS_AUDIT",label,json.dumps(result[label]),flush=True)
    (a.out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
