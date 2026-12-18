"""Transfer Feng training-grid measurements into the original measured evaluation."""
import csv
import io
import json
import zipfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from backend.link_model import centre_design, coverage_scores, probabilities
from training import campus, feng_transfer as feng, kau_transfer, radio_transfer, uv_transfer as uv
from training.link_placement import ensemble
from training.material_transfer import editor_inputs, material_fit
from training.winner_probability import focus_masks


def training():
    blocks = []
    for name,(ids,step,coords,*_) in feng.ROOMS.items():
        points,rtt,los = feng.read(name,False)
        sites = np.array(coords)*step
        feng.assignment(points,sites,rtt)
        filename = "rtt-building-train.csv" if name=="building" else f"rtt-{name}.csv"
        with (feng.BASE/filename).open(newline="") as f:
            rows = list(csv.DictReader(f))
        xy = np.array([[r["X"],r["Y"]] for r in rows],float)
        pts,idx = np.unique(xy,axis=0,return_inverse=True)
        np.testing.assert_allclose(pts*step,points)
        rssi = np.array([[r[f"AP{i} RSS(dBm)"] for i in ids] for r in rows],float)
        levels = np.median(rssi[idx.argsort()].reshape(len(points),120,len(ids)),axis=1)
        x = centre_design(sites,points,(~los).astype(int))
        blocks.append((x.reshape(-1,7),campus.measured(levels).reshape(-1,2)))
    return blocks


def update(w,blocks,strength):
    # Equal weight per source environment. Feng distinguishes only clear
    # and obstructed links, so retain the UV model's extra penalty for
    # severe obstructions by applying the same change to both categories.
    def objective(params):
        delta = params.reshape(7,2)
        loss = .5*strength*np.sum(delta**2)
        grad = strength*delta
        for x,y in blocks:
            z = x@(w+delta)
            loss += np.sum(np.logaddexp(0,z)-y*z)/len(y)
            grad += x.T@(expit(z)-y)/len(y)
        return loss,grad.ravel()
    result = minimize(objective,np.zeros(14),jac=True,method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    shift = result.x.reshape(7,2)
    shift[4] = shift[3]
    return w+shift


def evaluate():
    blocks = training()
    data = uv.load(raw_levels=True)
    train = {k:(p,x,campus.measured(y)) for k,(p,x,y) in data.items() if k[1]==0}
    with zipfile.ZipFile(uv.SOURCE) as archive:
        table = np.array(list(csv.reader(io.TextIOWrapper(archive.open("00_aps.csv"))))[1:],float)
    sites = {f"uv/{i}":table[table[:,1]==i,2:4] for i in (1,2,3)}
    sites["kau/floor4"] = np.array(list(kau_transfer.SITES.values()))/[8.125,9.34]
    rooms = {"campus/"+r.name:(editor_inputs(r),r.levels) for r in campus.load()}
    models = {}
    for i in (None,1,2,3):
        prior = ensemble(train,i)
        models[i] = dict(original=prior,weak=update(prior,blocks,1.),
                         medium=update(prior,blocks,.1),strong=update(prior,blocks,.01))
    rows = []
    for s in radio_transfer.load(data):
        if s.day==0:
            continue
        if s.site in rooms:
            w = material_fit([v for name,v in rooms.items() if name!=s.site])
            preds = dict.fromkeys(models[None],probabilities(rooms[s.site][0],w))
        else:
            x = centre_design(sites[s.site],s.points,s.x[:,:,3]+2*s.x[:,:,4])
            weights = models[int(s.site[-1]) if s.day else None]
            preds = {key:probabilities(x,w) for key,w in weights.items()}
        for zone,focus in focus_masks(s):
            truth = coverage_scores(campus.measured(s.levels),focus)
            winners = np.flatnonzero(truth>=truth.max()-1e-6).tolist()
            picks = {k:int(coverage_scores(p,focus).argmax()) for k,p in preds.items()}
            rows.append(dict(site=s.site,zone=zone,winners=winners,picks=picks,
                             gap={k:float(truth.max()-truth[i]) for k,i in picks.items()}))
    return rows


if __name__=="__main__":
    rows = evaluate()
    if len(rows)!=208:
        raise ValueError("Incomplete test")
    for key in rows[0]["picks"]:
        hits = [sum(r["picks"][key] in r["winners"] for r in rows if r["site"].startswith(s))
                for s in ["uv","kau","campus"]]
        print(key,hits,sum(hits),np.mean([r["gap"][key] for r in rows]))
    path = campus.ROOT/"logs/feng-adaptation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows,indent=2))
