"""Sensitivity of calibrated placement to the receiver sample, with UV and KAU fixed."""
import json
import numpy as np
from scipy.spatial import cKDTree
from training import local_calibration as lc, campus
from backend.link_model import coverage_scores


def estimate(points, geometry, reference, levels):
    nearest = cKDTree(reference).query(points)[0]
    if nearest.min() == 0:
        raise ValueError("Receiver overlap")
    method = "soft" if np.median(nearest)<=.5 else "anchored"
    if method=="anchored":
        return method,lc.blend(points,geometry,reference,levels)
    dist = np.linalg.norm(points[:,None]-reference,axis=2)
    width = max(1.5*np.median(nearest),.5)
    w = np.exp(-.5*(dist**2-nearest[:,None]**2)/width**2)
    w /= w.sum(axis=1,keepdims=True)
    soft = 1/(1+np.exp(-(levels[:,:,None]+[67.,80.])/3.))
    return method,(w@soft.reshape(len(reference),-1)).reshape(geometry.shape)


def trial(s,base,reference,seed,random_subset=False):
    keep = np.ones(len(base),bool)
    if reference is None:
        method,pred = "geometry",base
    else:
        pts,levels,_ = reference
        if not s.day:
            chosen = lc.campus_sample(s,pts,512,seed,random_subset)
            keep[chosen] = False
            pts,levels = pts[chosen],levels[chosen]
        method,pred = estimate(s.points[keep],base[keep],pts,levels)
    for zone,mask in lc.focus_masks(s):
        assert mask[keep].any()
        y = coverage_scores(campus.measured(s.levels[keep]),mask[keep])
        winners = np.flatnonzero(y>=y.max()-1e-6).tolist()
        i = int(coverage_scores(pred,mask[keep]).argmax())
        yield dict(site=s.site,day=s.day,phone=s.phone,zone=zone,method=method,
                   pick=i,winners=winners,hit=i in winners,gap=float(y.max()-y[i]))


def main():
    data = list(lc.inputs())
    fixed = [r for a in data if not a[0].site.startswith("campus/") for r in trial(*a,None)]
    results = {}
    for seed,random_subset in [(None,False)]+[(i,r) for r in (True,False) for i in range(20)]:
        rows = fixed+[r for a in data if a[0].site.startswith("campus/") for r in trial(*a,seed,random_subset)]
        assert len(rows)==208
        unique = [r for r in rows if len(r["winners"])==1]
        results[("random-" if random_subset else "")+str(seed)] = dict(hits=sum(r["hit"] for r in rows),unique=len(unique),
                                  unique_hits=sum(r["hit"] for r in unique),rows=rows)
    print({k:v["hits"] for k,v in results.items()})
    print({k:v for k,v in results["None"].items() if k!="rows"})
    (campus.ROOT/"logs/density-transfer.json").write_text(json.dumps(results))


if __name__=="__main__":
    main()
