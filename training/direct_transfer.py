"""Compare direct placement ranking across measured environments."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from backend.link_model import coverage_scores, probabilities
from training import campus, uv_transfer as uv, kau_transfer as kau
from training.link_placement import ensemble


@dataclass
class Decision:
    site: str
    split: str
    zone: int
    features: np.ndarray
    scores: np.ndarray
    priors: dict

    def winners(self):
        return np.flatnonzero(self.scores >= self.scores.max()-1e-6)


def design(points, ap, walls):
    d,w = campus.features(points,ap,walls).transpose(2,0,1)
    z = np.zeros_like(d)
    return np.stack([z+1,d,np.expm1(d)/10,w==1,w>=2,z,z],axis=-1)


def decisions(site, split, points, x, truth, weights, size=None):
    if size is None:
        scaled = (points-points.min(0))/np.maximum(np.ptp(points,axis=0),1e-6)
    else:
        scaled = points/size
    zones = np.minimum((3*scaled).astype(int),2) @ [1,3]
    x = x.copy()
    x[:,:,5:] = 0
    priors = {key:probabilities(x,w) for key,w in weights.items()}
    # Physical range and obstruction bases only. No site, device, AP index
    # or measured power enters the conditional logit model.
    d = x[:,:,2]*10
    ranges = np.exp(-d[:,:,None]/[2,5,10,20])
    clear = 1-x[:,:,3]-x[:,:,4]
    links = np.concatenate([ranges, x[:,:,3:5], ranges*clear[:,:,None],
                            ranges*x[:,:,3:4]],axis=2)
    whole = links.mean(0)
    for zone in [-1,*np.unique(zones)]:
        focus = np.ones(len(points),bool) if zone==-1 else zones==zone
        feat = np.concatenate([whole,links[focus].mean(0)],axis=1)
        feat -= feat.mean(0)
        yield Decision(site,split,int(zone),feat,coverage_scores(truth,focus),
                       {k:coverage_scores(v,focus) for k,v in priors.items()})


def load():
    data = uv.load()
    def prior_models(own):
        # Exclude the outer test scene and the scene that supplies this
        # example. Thus even the training offsets are out of sample.
        return {key:ensemble({k:v for k,v in data.items() if k[0]!=own},outer)
                for key,outer in [("other",None),("uv/1",1),("uv/2",2),("uv/3",3)]}
    weights = prior_models(None)
    cases = []
    for scene in (1,2,3):
        held = prior_models(scene)
        for (s,day,phone),(points,x,y) in data.items():
            if scene == s:
                cases.extend(decisions(f"uv/{s}","train" if day==0 else "test",points,x,y,held))
    for r in campus.load():
        x = design(r.points,r.ap,campus.WALLS[r.name])
        cases.extend(decisions("campus/"+r.name,"both",r.points,x,campus.measured(r.levels),
                               weights,r.size))
    points,rows = kau.read()
    scale = [8.125,9.34]
    ap = np.array(list(kau.SITES.values()))/scale
    x = design(points/scale,ap,np.array(list(kau.partitions()))/(scale*2))
    for group in (0,1):
        levels = np.array([[np.median(row.get((s,group),[-200])) for s in kau.SITES] for row in rows])
        cases.extend(decisions("kau/floor4","both",points/scale,x,campus.measured(levels),weights))
    return cases


def fit(cases, prior_key=None):
    # Optimize exact first choice, sharing target weight between tied sites.
    # Equal total weight per training environment.
    if not cases or any(c.split=="test" for c in cases):
        raise ValueError("Invalid training split")
    batches = []
    for site in sorted({c.site for c in cases}):
        rows = [c for c in cases if c.site==site]
        X = np.stack([c.features for c in rows])
        y = np.zeros(X.shape[:2])
        for labels,c in zip(y,rows):
            winners = c.winners()
            labels[winners] = 1/len(winners)
        offset = np.zeros_like(y) if prior_key is None else np.stack(
            [c.priors[prior_key] for c in rows]) * 30
        batches.append((X,y,offset))

    def objective(w):
        loss, grad = .005*(w@w), .01*w
        for X,y,offset in batches:
            logits = X@w + offset
            loss += np.mean(logsumexp(logits,axis=1)-(y*logits).sum(1))
            grad += np.einsum("ij,ijk->k",softmax(logits,axis=1)-y,X)/len(y)
        return loss,grad
    result = minimize(objective,np.zeros(cases[0].features.shape[1]),jac=True,method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def evaluate(cases):
    rows = []
    for site in sorted({c.site for c in cases}):
        source = site.split("/")[0]
        train = [c for c in cases if c.site!=site and c.split!="test"]
        w = fit(train)
        key = site if source=="uv" else "other"
        correction = fit(train,key)
        external = fit([c for c in train if c.site.split("/")[0]!=source])
        test = [c for c in cases if c.site==site and c.split!="train"]
        for c in test:
            prior = c.priors[key]
            picks = dict(geometry=int(prior.argmax()), direct=int((c.features@w).argmax()),
                         adjusted=int((30*prior+c.features@correction).argmax()),
                         external=int((c.features@external).argmax()))
            rows.append(dict(site=site,zone=c.zone,winners=c.winners().tolist(),picks=picks,
                             gap={k:float(c.scores.max()-c.scores[i]) for k,i in picks.items()}))
    return rows


def summary(rows):
    # Best possible fixed choice per geometry, allowing hindsight.
    ceiling = conflicts = 0
    for site,zone in sorted({(r["site"],r["zone"]) for r in rows}):
        group = [r for r in rows if r["site"]==site and r["zone"]==zone]
        conflicts += not set.intersection(*(set(r["winners"]) for r in group))
        ceiling += max(sum(i in r["winners"] for r in group)
                       for i in {v for r in group for v in r["winners"]})
    result = dict(cases=len(rows),ceiling=ceiling,conflicts=conflicts)
    for key in rows[0]["picks"]:
        hits = sum(r["picks"][key] in r["winners"] for r in rows)
        result[key] = dict(hits=hits,accuracy=hits/len(rows),
                           mean_gap=float(np.mean([r["gap"][key] for r in rows])))
    return result


def check_protocol(cases):
    counts = {}
    for case in cases:
        if case.split == "train":
            continue
        key = case.site,case.zone
        counts[key] = counts.get(key,0)+1
    for source,layouts,repeats in [("uv",26,6),("campus",38,1),("kau",7,2)]:
        actual = [n for (site,_),n in counts.items() if site.startswith(source+"/")]
        if len(actual)!=layouts or set(actual)!={repeats}:
            raise ValueError(f"Unexpected {source} test coverage")


if __name__ == "__main__":
    cases = load()
    check_protocol(cases)
    rows = evaluate(cases)
    stats = {}
    print(f"{'Source':10} {'Cases':>6} {'Geometry':>10} {'Direct':>10} {'Adjusted':>10} {'External':>10}")
    for name in ["campus","uv","kau","all"]:
        s = summary([r for r in rows if name=="all" or r["site"].startswith(name+"/")])
        stats[name] = s
        print(f"{name:10} {s['cases']:6}",*(f"{s[k]['accuracy']:10.1%}" for k in
              ("geometry","direct","adjusted","external")))
    print("Pass 75%    Goal 80%    Metric exact first choice")
    path = campus.ROOT/"logs/direct-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(summary=stats,rows=rows),indent=2))
