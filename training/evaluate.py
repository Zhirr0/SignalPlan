"""Evaluate the explicitly selected study checkpoint on withheld simulation homes."""
import json,time
import numpy as np
import torch
from backend.model import ROOT,VERSION,load_predictor
from backend.placement import rank

def main():
    torch.set_num_threads(2)
    net=load_predictor()
    if net is None:raise SystemExit("Select a study checkpoint first.")
    rows=[]
    with np.load(ROOT/"data/study/test.npz") as d:
        if str(d["version"])!=VERSION:raise ValueError("Wrong dataset")
        for x,m,y,b,c,h in zip(*(d[k] for k in ("x","mask","target","physics","centre","home"))):
            t=time.perf_counter()
            with torch.inference_mode():scores=net(torch.from_numpy(x[None]))[0].numpy()
            picks=rank(scores,m)
            elapsed=(time.perf_counter()-t)*1000
            best=y[m].max()
            rows.append(dict(home=str(h),inference_ms=elapsed,regret=float(best-y[picks[0]]),
                        top3_regret=float(best-y[picks].max()),centre_regret=float(best-y[c]),
                        physics_regret=float(best-y[np.where(m,b,-np.inf).argmax()]),invalid=int(not m[picks[0]])))
    homes=sorted({r["home"] for r in rows})
    result={"source":"simulation only","homes":len(homes),"cases":len(rows),"p95_ms":float(np.percentile([r["inference_ms"] for r in rows],95))}
    for k in rows[0]:
        if k!="home":result[k]=float(np.mean([np.mean([r[k] for r in rows if r["home"]==h]) for h in homes]))
    print(result)
    (ROOT/"results/placement.json").write_text(json.dumps(dict(summary=result,results=rows),indent=2))
if __name__=="__main__":main()
