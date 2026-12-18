"""Measured-only tree models for link coverage and direct site ranking."""
import csv
import argparse
from pathlib import Path
import io
import json
import zipfile
from collections import Counter
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import torch

from backend.link_model import centre_design, coverage_scores, probabilities, wall_depth
from backend.placement import CELLS, allowed, rank
from backend.simulation import grid, inside
from training import campus, feng_transfer as feng, kau_transfer as kau
from training import public_surveys, radio_transfer, uv_transfer as uv
from training.material_transfer import editor_inputs
from training.link_placement import ensemble
from training.winner_probability import focus_masks


@dataclass
class Block:
    name: str
    train: bool
    test: bool
    features: np.ndarray
    levels: np.ndarray
    masks: list
    band: float | None = None
    centre: np.ndarray | None = None


def features(aps, points, depth, band):
    delta = points[:,None]-aps
    d = np.linalg.norm(delta,axis=2)
    projection = centre_design(aps,points,np.minimum(np.rint(depth),2))[:,:,5]
    extent = np.linalg.norm(np.ptp(points,axis=0))
    dist = np.log1p(d)
    # No source identifier, record index or local RSSI in the feature set.
    return np.stack(np.broadcast_arrays(dist,depth,dist+depth*.35,projection,
                    d/max(extent,1e-8),float(band==2.4),extent),axis=-1)


def extra_blocks():
    sites,links = public_surveys.obsnet()
    ids = sorted(sites)
    points = sorted(links)
    levels = np.full((len(points),len(ids)),np.nan)
    depth = np.zeros_like(levels)
    for i,p in enumerate(points):
        for name,(walls,level) in links[p].items():
            depth[i,ids.index(name)] = walls
            levels[i,ids.index(name)] = level
    x = features(np.array([sites[k] for k in ids]),np.array(points),depth,5.)
    yield Block("obsnet",True,False,x,levels,[])
    for name,(ids,step,coords,*_) in feng.ROOMS.items():
        points,rtt,los = feng.read(name,False)
        aps = np.array(coords)*step
        feng.assignment(points,aps,rtt)
        filename = "rtt-building-train.csv" if name=="building" else f"rtt-{name}.csv"
        with (feng.BASE/filename).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        xy = np.array([[r["X"],r["Y"]] for r in rows],float)
        pts,idx = np.unique(xy,axis=0,return_inverse=True)
        np.testing.assert_allclose(pts*step,points)
        raw = np.array([[r[f"AP{i} RSS(dBm)"] for i in ids] for r in rows],float)
        y = np.median(raw[idx.argsort()].reshape(len(points),120,len(ids)),axis=1)
        x = features(aps,points,(~los).astype(float),None)
        survey = radio_transfer.Survey(name,None,points,x,y)
        yield Block("feng/"+name,True,False,x,y,list(focus_masks(survey)))


def blocks(data):
    with zipfile.ZipFile(uv.SOURCE) as archive:
        raw = np.array(list(csv.reader(io.TextIOWrapper(archive.open("00_aps.csv"))))[1:],float)
    sites = {f"uv/{i}":raw[raw[:,1]==i,2:4] for i in (1,2,3)}
    sites["kau/floor4"] = np.array(list(kau.SITES.values()))/[8.125,9.34]
    rooms = {"campus/"+r.name:r for r in campus.load()}
    for key,r in rooms.items():
        sites[key] = r.ap
    for s in radio_transfer.load(data):
        depth = s.x[:,:,3]+2*s.x[:,:,4]
        if s.site in rooms:
            depth = editor_inputs(rooms[s.site])[:,:,3]
        x = features(sites[s.site],s.points,depth,s.band)
        centre = centre_design(sites[s.site],s.points,s.x[:,:,3]+2*s.x[:,:,4])
        yield Block(s.site,s.day in (None,0),s.day!=0,x,s.levels,list(focus_masks(s)),s.band,centre)
    yield from extra_blocks()


PARAMS = dict(num_threads=2,deterministic=True,force_col_wise=True,verbosity=-1,
              learning_rate=.06,num_leaves=12,min_data_in_leaf=25,lambda_l2=2.,seed=733)


def split(data,held):
    train = [b for b in data if b.train and b.name!=held]
    test = [b for b in data if b.test and b.name==held]
    if not test or not train:
        raise ValueError("Empty split")
    return train,test


def fit_links(train):
    counts = Counter(b.name for b in train)
    parts = []
    for b in train:
        known = np.isfinite(b.levels)
        size = int(known.sum())
        parts.append((b.features[known],b.levels[known],np.full(size,1/(counts[b.name]*size))))
    x,y,w = map(np.concatenate,zip(*parts))
    w /= w.mean()
    params = dict(PARAMS,objective="binary",monotone_constraints=[-1,-1,-1,0,0,0,0])
    return [lgb.train(params,lgb.Dataset(x,label=(y>=cut).astype(float),weight=w),
                      num_boost_round=75) for cut in (-67.,-80.)]


def aggregate(x,mask):
    def stats(z):
        return np.column_stack([z.mean(0),z.std(0),z.max(0),np.quantile(z,.90,axis=0)])
    a = np.column_stack([stats(x),stats(x[mask])])
    return np.column_stack([a,a-a.mean(0)])


def fit_rank(train):
    groups = []
    for b in train:
        for _,mask in b.masks:
            if not np.isfinite(b.levels).all():
                raise ValueError("Ranking requires complete links")
            actual = coverage_scores(campus.measured(b.levels),mask)
            labels = (actual>=actual.max()-1e-6).astype(int)
            if labels.min()!=labels.max():
                groups.append((aggregate(b.features,mask),labels))
    x,y = map(np.concatenate,zip(*groups))
    params = dict(PARAMS,objective="lambdarank",min_data_in_leaf=10,lambdarank_truncation_level=3)
    return lgb.train(params,lgb.Dataset(x,label=y,group=[len(group[1]) for group in groups]),
                     num_boost_round=60)


def predict(models,x):
    flat = x.reshape(-1,x.shape[-1])
    p = np.stack([m.predict(flat,num_threads=2) for m in models],axis=1).reshape(*x.shape[:2],2)
    p[:,:,1] = np.maximum(p[:,:,0],p[:,:,1])
    return p


def evaluate(data,uv_train):
    rows = []
    for site in sorted({b.name for b in data if b.test}):
        train,test = split(data,site)
        model = fit_links(train)
        control = fit_links([b for b in train if b.name!="obsnet"])
        rank = fit_rank(train)
        weights = ensemble(uv_train,int(site[-1]) if site.startswith("uv/") else None)
        for b in test:
            pred = predict(model,b.features)
            no_obs = predict(control,b.features)
            hybrid = pred if b.band==2.4 else probabilities(b.centre,weights)
            for zone,mask in b.masks:
                truth = coverage_scores(campus.measured(b.levels),mask)
                scores = dict(tree=coverage_scores(pred,mask),
                              hybrid=coverage_scores(hybrid,mask),
                              without_obsnet=coverage_scores(no_obs,mask),
                              rank=rank.predict(aggregate(b.features,mask),num_threads=2))
                winners = np.flatnonzero(truth>=truth.max()-1e-6).tolist()
                picks = {k:int(v.argmax()) for k,v in scores.items()}
                rows.append(dict(site=site,zone=zone,picks=picks,winners=winners,
                                 gaps={k:float(truth.max()-truth[i]) for k,i in picks.items()}))
    return rows


def export(data,uv_train):
    fits = fit_links([b for b in data if b.train])
    weights = ensemble(uv_train,None)
    path = campus.ROOT/"checkpoints/tree-transfer.pt"
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save(dict(version="tree-transfer-1",centre=torch.from_numpy(weights),
                    trees=[fit.model_to_string() for fit in fits]),temp)
    restored = torch.load(temp,weights_only=True,map_location="cpu")
    reloaded = [lgb.Booster(model_str=t) for t in restored["trees"]]
    for b in data:
        if b.band==2.4:
            np.testing.assert_allclose(predict(fits,b.features),predict(reloaded,b.features))
    temp.replace(path)


def recommend(plan):
    """Offline evaluation of a plan without supplying any local measurements."""
    band = plan["frequency"]
    if band not in (2.4,5.):
        raise ValueError("No 6 GHz training measurements")
    path = campus.ROOT/"checkpoints/tree-transfer.pt"
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state["version"]!="tree-transfer-1":
        raise ValueError("Unknown checkpoint")
    legal = allowed(plan)
    sites = CELLS[legal]
    pts,mask = grid(plan,32)
    points = pts[mask]
    if not len(sites) or not len(points):
        raise ValueError("Plan requires indoor receiver points and legal sites")
    walls = [(*w["a"],*w["b"]) for w in plan["walls"]]
    if band==2.4:
        depth = wall_depth(sites,points,walls,[w["material"] for w in plan["walls"]])
        fits = [lgb.Booster(model_str=t) for t in state["trees"]]
        pred = predict(fits,features(sites,points,depth,band))
    else:
        depth = wall_depth(sites,points,walls).clip(max=2)
        pred = probabilities(centre_design(sites,points,depth),state["centre"].numpy())
    focus = inside(points,plan["priority"]) if plan["priority"] else np.ones(len(points),bool)
    scores = np.zeros(len(CELLS))
    scores[legal] = coverage_scores(pred,focus)
    return dict(source="Experimental band model, power and gain unverified and ignored",
                candidates=len(sites),results=[CELLS[i].tolist() for i in rank(scores,legal)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan",type=Path)
    args = parser.parse_args()
    if args.plan:
        from backend.main import Plan
        plan = Plan.model_validate_json(args.plan.read_text(encoding="utf-8-sig"))
        print(json.dumps(recommend(plan.model_dump()),indent=2))
        return
    raw = uv.load(raw_levels=True)
    uv_train = {k:(p,x,campus.measured(y)) for k,(p,x,y) in raw.items() if k[1]==0}
    data = list(blocks(raw))
    rows = evaluate(data,uv_train)
    for source,n in (("uv",156),("campus",38),("kau",14),("all",208)):
        group = [r for r in rows if source=="all" or r["site"].startswith(source+"/")]
        if len(group)!=n:
            raise ValueError("Incomplete evaluation")
        print(source,n,{k:sum(r["picks"][k] in r["winners"] for r in group)
                        for k in group[0]["picks"]})
    path = campus.ROOT/"logs/tree-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows,indent=2))
    export(data,uv_train)


if __name__=="__main__":
    main()
