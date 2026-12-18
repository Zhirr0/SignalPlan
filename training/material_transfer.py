"""Measured material and pillar sensitivity, keeping all 208 decisions."""
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from backend.link_model import coverage_scores, probabilities, material_design
from backend.simulation import MATERIALS
from training import campus, radio_transfer, uv_transfer as uv
from training.link_placement import ensemble
from training.winner_probability import focus_masks


def partitions(room):
    # CampusRSSI README and figure 1. Concrete separates the top room in
    # medium and the side corridor in high. Glass for other office partitions.
    for i,line in enumerate(campus.WALLS[room]):
        if room=="low":
            yield line,"wood",.5
        elif (room=="medium" and i==0) or (room=="high" and i==0):
            yield line,"concrete",1.
        else:
            yield line,"glass",1.


def pillars(points, sites, name):
    # Count a solid column once, regardless of the number of sides crossed.
    delta = points[:,None]-sites
    hits = np.zeros(delta.shape[:2])
    if name=="free":
        t = (([1.8,8.1]-sites)*delta).sum(2)/np.maximum((delta**2).sum(2),1e-12)
        nearest = sites+delta*t.clip(0,1)[:,:,None]
        hits += np.linalg.norm(nearest-[1.8,8.1],axis=-1)<=.6
    if name=="medium":
        for x,y,w,h in [(0,8.4,.9,1.5),(3.9,0,1.2,.9),(6.9,0,1.8,.9)]:
            edges = [(x,y,x+w,y),(x+w,y,x+w,y+h),(x+w,y+h,x,y+h),(x,y+h,x,y)]
            hits += campus.features(points,sites,edges)[:,:,1]>0
    return hits


def attributes(room):
    pts,ap = room.points,room.ap
    walls = list(partitions(room.name))
    columns = pillars(pts,ap,room.name)
    losses = np.zeros_like(columns)
    for line,material,height in walls:
        losses += campus.features(pts,ap,[line])[:,:,1]*MATERIALS[material]*height
    depth = (losses+columns*MATERIALS["concrete"])/MATERIALS["brick"]
    d = np.linalg.norm(pts[:,None]-ap,axis=2)
    return np.stack([np.ones_like(d),np.log1p(d),d/10,losses/10,columns,depth],axis=-1)


def fractional(x,weights,include_columns=True):
    # Blend probabilities at adjacent obstruction classes. Cap the loss at
    # category two, the most obstructed class present in the UV training set.
    depth = (x[:,:,5] if include_columns else x[:,:,3]).clip(0,2)
    design = np.zeros((*depth.shape,7))
    design[:,:,:3] = x[:,:,:3]
    result = np.zeros((*depth.shape,2))
    for level in (0,1,2):
        design[:,:,3] = level==1
        design[:,:,4] = level==2
        result += np.maximum(1-np.abs(depth-level),0)[:,:,None]*probabilities(design,weights)
    return result


def material_fit(train):
    # Fit a monotone decline with range and nominal obstacle loss. Each
    # training room contributes equal total weight to the likelihood.
    batches = []
    for features,levels in train:
        x = features.reshape(-1,4)
        y = campus.measured(levels).reshape(-1,2)
        batches.append((x,y))
    def objective(w):
        loss = .0001*(w@w)
        grad = .0002*w.reshape(4,2)
        for x,y in batches:
            z = x@w.reshape(4,2)
            loss += np.sum(np.logaddexp(0,z)-y*z)/len(x)
            grad += x.T@(expit(z)-y)/len(x)
        return loss,grad.ravel()
    opt = minimize(objective,np.zeros(8),jac=True,method="L-BFGS-B",
                   bounds=[(None,None)]*2+[(None,0)]*6)
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.reshape(4,2)


def editor_inputs(room):
    walls,materials,_ = zip(*partitions(room.name)) if campus.WALLS[room.name] else ([],[],[])
    return material_design(room.ap,room.points,walls,materials)


def evaluate():
    raw = uv.load(raw_levels=True)
    train = {k:(p,x,campus.measured(y)) for k,(p,x,y) in raw.items() if k[1]==0}
    weights = {i:ensemble(train,i) for i in (1,2,3,None)}
    source = campus.load()
    rooms = {"campus/"+r.name:(attributes(r),r.levels) for r in source}
    editor = {"campus/"+r.name:(editor_inputs(r),r.levels) for r in source}
    rows = []
    for s in radio_transfer.load(raw):
        if s.day==0:
            continue
        w = weights[int(s.site[-1]) if s.day else None]
        x = s.x.copy()
        x[:,:,5:] = 0
        baseline = probabilities(x,w)
        pred = dict.fromkeys(["geometry","material","columns","trained","editor"],baseline)
        if s.site in rooms:
            features = rooms[s.site][0]
            pred["material"] = fractional(features,w,False)
            pred["columns"] = fractional(features,w)
            fitted = material_fit([(a[:,:,[0,1,2,5]],b) for name,(a,b) in rooms.items() if name!=s.site])
            pred["trained"] = probabilities(features[:,:,[0,1,2,5]],fitted)
            model = material_fit([v for name,v in editor.items() if name!=s.site])
            pred["editor"] = probabilities(editor[s.site][0],model)
        for zone,focus in focus_masks(s):
            truth = coverage_scores(campus.measured(s.levels),focus)
            winners = np.flatnonzero(truth>=truth.max()-1e-6).tolist()
            picks = {k:int(coverage_scores(v,focus).argmax()) for k,v in pred.items()}
            rows.append(dict(site=s.site,zone=zone,picks=picks,winners=winners,
                             gaps={k:float(truth.max()-truth[i]) for k,i in picks.items()}))
    return rows


if __name__=="__main__":
    rows = evaluate()
    if len(rows)!=208:
        raise ValueError("Incomplete evaluation")
    for site in [*sorted({r["site"] for r in rows}),"all"]:
        group = [r for r in rows if site=="all" or r["site"]==site]
        print(site,len(group),{k:sum(r["picks"][k] in r["winners"] for r in group)
                               for k in rows[0]["picks"]})
    path = campus.ROOT/"logs/material-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows,indent=2))
