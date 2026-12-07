"""Reproducible experimental refinement of Life Character 135 Lite."""
import json, struct, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags

def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)

def refine(raw):
    size=struct.unpack_from('<I',raw,12)[0]
    g=json.loads(raw[20:20+size]); data=bytearray(raw[size+28:])
    p=g['meshes'][0]['primitives'][0]; attrs=p['attributes']
    def read(i):
        a=g['accessors'][i]; b=g['bufferViews'][a['bufferView']]
        return np.frombuffer(data,dtype={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']],count=a['count']*{'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']],offset=b.get('byteOffset',0)+a.get('byteOffset',0)).reshape(a['count'],-1).copy()
    def put(i,v):
        a=g['accessors'][i]; b=g['bufferViews'][a['bufferView']]; off=b.get('byteOffset',0)+a.get('byteOffset',0); data[off:off+v.nbytes]=v.tobytes()
        if 'min' in a: a['min']=v.min(0).tolist(); a['max']=v.max(0).tolist()
    v=read(attrs['POSITION']); n=read(attrs['NORMAL']); c=read(attrs['COLOR_0']); f=read(p['indices']).reshape(-1,3); original=v.copy(); oldc=c.copy()
    x,y,z=v.T.copy(); rgb=c[:,:3].astype(np.float32)
    # Coordinates manually estimated from front and three-quarter references.
    def gauss(cx,cy,sx,sy): return np.exp(-.5*((x-cx)/sx)**2-.5*((y-cy)/sy)**2)
    front=smooth(.045,.075,z)*smooth(.15,.65,n[:,2]); skin=smooth(65,135,rgb[:,0])*smooth(7,30,rgb[:,0]-rgb[:,2])
    mask=front*skin*smooth(1.475,1.50,y)*(1-smooth(1.625,1.649,y))*(1-smooth(.047,.068,abs(x+.008)))
    dz=(.0045*gauss(-.012,1.566,.009,.025)+.004*gauss(-.013,1.546,.010,.009)-.003*gauss(-.036,1.584,.015,.009)-.003*gauss(.017,1.584,.015,.009)+.0015*gauss(-.009,1.519,.020,.007)+.0025*gauss(-.008,1.494,.023,.010))
    v[:,2]+=mask*dz
    v[:,0]-=(x+.008)*mask*.045*gauss(-.008,1.50,.060,.022)
    j=read(attrs['JOINTS_0']); w=read(attrs['WEIGHTS_0']).astype(np.float32)/65535
    names=[g['nodes'][k]['name'] for k in g['skins'][0]['joints']]
    W=np.zeros((len(v),len(names)),np.float32); np.add.at(W,(np.arange(len(v))[:,None],j),w)
    arm_mask=np.zeros(len(v),np.float32)
    for side,sgn in [('L',1),('R',-1)]:
        ids=[i for i,nm in enumerate(names) if nm.endswith('_'+side) and any(t in nm for t in ('Arm','Forearm','Hand'))]
        arm=W[:,ids].sum(1); a=smooth(.60,.92,arm)*smooth(.70,.85,y)*(1-smooth(1.23,1.34,y))*smooth(.13,.18,sgn*x)*skin; arm_mask=np.maximum(arm_mask,a)
        donor=(arm>.92)&(n[:,2]>.55)&(y>.77)&(y<1.30)&(sgn*x>.16)&(rgb[:,0]>110)&(rgb[:,0]-rgb[:,2]>30)
        if donor.sum()>100:
            from scipy.ndimage import gaussian_filter1d
            centers=np.linspace(.76,1.31,55); fallback=np.median(rgb[donor],axis=0)
            cols=np.array([np.median(rgb[donor&(abs(y-k)<.024)],axis=0) if (donor&(abs(y-k)<.024)).sum()>10 else fallback for k in centers]); cols=gaussian_filter1d(cols,2,axis=0)
            target=np.column_stack([np.interp(y,centers,cols[:,k]) for k in range(3)])
            b=a*(1-smooth(0,.65,n[:,2]))*.78; rgb+=b[:,None]*(target-rgb)
    rear=smooth(.025,.10,-z); hair=W[:,[i for i,nm in enumerate(names) if 'Hair' in nm]].sum(1)
    hm=rear*smooth(.91,1.08,y)*(1-smooth(1.63,1.675,y))*smooth(.15,.70,hair)*(1-smooth(68,115,rgb[:,0]))
    donor=(hair>.5)&(rgb[:,0]<95)&(z>-.07)&(y>1.05)&(y<1.57); base=np.median(rgb[donor],axis=0) if donor.sum()>20 else np.array([61.,48.,44.])
    strand=2.5*np.sin(185*x+1.8*y+1.2*np.sin(10*y))+1.7*np.sin(371*x-3*y)+2*np.sin(48*x+1.5*y)
    rgb+=hm[:,None]*.72*(base[None,:]+strand[:,None]-rgb)
    cloth=rear*smooth(.12,.23,y)*(1-smooth(.78,.87,y))*smooth(4,16,rgb[:,1]-rgb[:,2])*(1-smooth(25,53,rgb[:,0]-rgb[:,1]))*smooth(40,80,rgb[:,1]); donor=(z>.035)&(y>.3)&(y<.77)&(rgb[:,1]>55)&(rgb[:,1]-rgb[:,2]>15)&(rgb[:,0]-rgb[:,1]<25)
    olive=np.median(rgb[donor],axis=0) if donor.sum()>50 else np.array([111.,105.,81.]); rgb+=cloth[:,None]*.44*(olive-rgb)
    e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); A=coo_matrix((np.ones(2*len(e),np.float32),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(v),len(v))).tocsr(); A.data[:]=1; A=diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
    strength=np.maximum(arm_mask*.22,hm*.30).astype(np.float32)
    for _ in range(9):
        d=A@v-v; d-=n*(d*n).sum(1)[:,None]*.35; v+=strength[:,None]*d
    d=v-original; length=np.linalg.norm(d,axis=1); v=original+d*np.minimum(1,.006/np.maximum(length,1e-9))[:,None]
    fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); oldfn=np.cross(original[f[:,1]]-original[f[:,0]],original[f[:,2]]-original[f[:,0]])
    assert np.isfinite(v).all() and not ((np.linalg.norm(fn,axis=1)<1e-13)&(np.linalg.norm(oldfn,axis=1)>=1e-13)).any()
    nn=np.zeros_like(v)
    for k in range(3): np.add.at(nn,f[:,k],fn)
    length=np.linalg.norm(nn,axis=1); good=length>1e-12; n[good]=nn[good]/length[good,None]
    c[:,:3]=np.clip(np.rint(rgb),0,255).astype(np.uint8)
    put(attrs['POSITION'],v); put(attrs['NORMAL'],n); put(attrs['COLOR_0'],c)
    data.extend(b'\0'*((-len(data))%4)); g['buffers'][0]['byteLength']=len(data); s=json.dumps(g,separators=(',',':')).encode(); s+=b' '*((-len(s))%4)
    result=struct.pack('<4sII',b'glTF',2,28+len(s)+len(data))+struct.pack('<I4s',len(s),b'JSON')+s+struct.pack('<I4s',len(data),b'BIN\0')+data
    report={'triangles':len(f),'vertices':len(v),'bones':len(names),'animations':len(g.get('animations',[])),'positions_changed':int((np.linalg.norm(v-original,axis=1)>1e-6).sum()),'colors_changed':int((c!=oldc).any(1).sum()),'max_displacement_m':float(np.linalg.norm(v-original,axis=1).max()),'godot_runtime_tested':False}
    return result,report,(v,c,f)

def main():
    src=Path(sys.argv[1]); dst=Path(sys.argv[2]); asset='assets/Angelina_135.glb'
    with zipfile.ZipFile(src) as z:
        raw=z.read(asset); model,report,arrays=refine(raw)
        with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as out:
            for entry in z.infolist():
                out.writestr(entry.filename,model if entry.filename==asset else z.read(entry))
            out.writestr('REFINEMENT_136.json',json.dumps(report,indent=2))
    with zipfile.ZipFile(dst) as z: assert z.testzip() is None and 'project.godot' in z.namelist()
    print(json.dumps(report,indent=2))
    if len(sys.argv)>3: np.savez(sys.argv[3],v=arrays[0],c=arrays[1],f=arrays[2])
if __name__=='__main__': main()
