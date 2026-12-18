"""Local RSSI regression on the existing 512-point spatial holdout."""
import json
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from backend.link_model import coverage_scores
from backend.calibration import blend
from training import local_calibration as lc, campus, uv_transfer as uv


def regression(points, x, ref, rx, levels):
    if set(map(tuple, points)).intersection(map(tuple, ref)):
        raise ValueError("Calibration and test locations overlap")
    # Common path loss and obstruction terms, plus a per-transmitter intercept.
    def design(a):
        ids = np.broadcast_to(np.eye(a.shape[1]), (*a.shape[:2],a.shape[1]))
        return np.concatenate([a[:,:,:5],ids],axis=2)
    train, test = design(rx), design(x)
    y = np.maximum(levels,-100.)
    z = train.reshape(y.size,-1)
    penalty = np.diag([0.,2.,2.,2.,2.]+[4.]*y.shape[1])
    coef = np.linalg.solve(z.T@z+penalty,z.T@y.ravel())
    residual = y-train@coef
    mean = test@coef
    scale = np.clip(np.sqrt(np.mean(residual**2,axis=0)),2.,12.)
    def prob(mu):
        return ndtr((mu[:,:,None]+[67.,80.])/scale[:,None])
    def kernel(a,b):
        return np.exp(-cdist(a,b)/2.)
    correction = solve(kernel(ref,ref)+.4*np.eye(len(ref)),residual,assume_a="pos")
    return prob(mean),prob(mean+kernel(points,ref)@correction)


def main():
    raw = uv.load(raw_levels=True)
    rows = []
    for s,base,reference in lc.inputs():
        controls = list(lc.evaluate(s,base,reference,512,disjoint=True))
        keep = np.ones(len(s.points),bool)
        if reference is None:
            methods = dict.fromkeys(["ridge","spatial","mixed"],base)
        else:
            pts,levels,_ = reference
            if s.day:
                rx = raw[int(s.site[-1]),0,s.phone][1]
            else:
                chosen = lc.campus_sample(s,pts,512)
                keep[chosen] = False
                pts,levels,rx = pts[chosen],levels[chosen],s.x[chosen]
            ridge,spatial = regression(s.points[keep],s.x[keep],pts,rx,levels)
            prior = blend(s.points[keep],base[keep],pts,levels)
            methods = dict(ridge=ridge,spatial=spatial,mixed=(prior+spatial)/2)
        for row,(zone,mask) in zip(controls,lc.focus_masks(s),strict=True):
            truth = coverage_scores(campus.measured(s.levels[keep]),mask[keep])
            assert zone==row["zone"] and row["winners"]==np.flatnonzero(truth>=truth.max()-1e-6).tolist()
            for name,v in methods.items():
                i = int(coverage_scores(v,mask[keep]).argmax())
                row["picks"][name] = i
                row["gap"][name] = float(truth.max()-truth[i])
            rows.append(row)
    assert len(rows)==208
    for site in ("campus","uv","kau",""):
        print(site,lc.summarize([r for r in rows if r["site"].startswith(site)]))
    (campus.ROOT/"logs/spatial-regression.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
