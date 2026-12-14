"""Explicit offline generation only. Reference labels are simulations."""
import json, argparse, hashlib
import numpy as np
from backend.model import ROOT,VERSION
from backend.placement import CELLS,encode
from backend.simulation import feature_rows,grid,baseline,reference,inside

def home(rng):
    w,h=map(int,rng.integers(8,17,2))
    edge=[[0,0],[w,0],[w,h],[0,h]]
    if rng.random()<.35:
        edge=[[0,0],[w,0],[w,h-3],[w-3,h-3],[w-3,h],[0,h]]
    walls=[]
    for vert in (True,False):
        for offset in rng.choice(np.arange(2,(w if vert else h)-1),size=2,replace=False):
            length=h if vert else w
            gap=rng.uniform(1,length-2)
            def pt(t):return [int(offset),t] if vert else [t,int(offset)]
            for a,b in [(0,gap),(gap+1,length)]:
                walls.append(dict(a=pt(a),b=pt(b),material=str(rng.choice(["brick","wood","concrete","glass"])),thickness=float(rng.uniform(.07,.3))))
    return dict(width=w,height=h,boundary=edge,walls=walls,priority=[],excluded=[],tx_power=20,frequency=5,gain=3)

def cases(rng,p,n):
    pts,indoor=grid(p,24)
    pts=pts[indoor]
    # Geometry shared by all radio configurations of one house.
    features=np.stack([feature_rows(p,c,pts) for c in CELLS])
    for j in range(n):
        a,b=rng.uniform([0,0],[p["width"]-4,p["height"]-4])
        rect=[[a,b],[a+4,b],[a+4,b+4],[a,b+4]]
        p.update(priority=rect if j%3 else [],excluded=[rect] if j%4==0 else [],
                 tx_power=float(rng.uniform(10,30)),gain=float(rng.uniform(0,10)),frequency=[2.4,5.,6.][j%3])
        x,m=encode(p)
        features[:,:,1:4]=[p["frequency"],p["tx_power"],p["gain"]]
        pr=inside(pts,p["priority"]) if p["priority"] else np.ones(len(pts),bool)
        if not pr.any():pr[:]=True
        def quality(fn):
            v=fn(features.reshape(-1,10)).reshape(256,-1)
            return (.5*(v>=-67).mean(1)+.3*(v[:,pr]>=-67).mean(1)+.2*(v>=-80).mean(1)).astype("f")
        centre=np.linalg.norm(CELLS-pts.mean(0),axis=1)
        yield x,m,quality(reference),quality(baseline),np.where(m,centre,np.inf).argmin()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    rng=np.random.default_rng(41 if args.pilot else 42)
    dest=ROOT/"data"/("pilot" if args.pilot else "study")
    dest.mkdir(exist_ok=True)
    seen=set()
    for split,count in zip(("train","validation","test"),(8,1,1) if args.pilot else (160,20,20)):
        records=[]
        for _ in range(count):
            p=home(rng)
            key=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
            if key in seen:raise ValueError("Duplicate home")
            seen.add(key)
            records.extend((*r,key) for r in cases(rng,p,6 if args.pilot else 12))
        arrays=dict(zip(("x","mask","target","physics","centre","home"),map(np.asarray,zip(*records))))
        np.savez_compressed(dest/(split+".npz"),version=VERSION,**arrays)
        print(split,count,len(records))
if __name__=="__main__":main()
