"""Estimate likely endpoint facing from spatial layout only."""
import csv
import io
import json
import zipfile

import numpy as np
import torch

from backend.link_model import (probabilities, coverage_scores, centre_design, transfer_prediction,
                                TRANSFER_VERSION, TRANSFER_CHECKPOINT)
from training import campus, uv_transfer as uv, kau_transfer as kau, radio_transfer
from training.link_placement import ensemble
from training.material_transfer import attributes, material_fit, editor_inputs, partitions
from training.winner_probability import focus_masks


def directions(points, sites, x):
    # Each candidate faces toward the centroid of its clear receiver area.
    # A symmetric area has no preferred direction. Receivers can face
    # toward that same area's centre, or their direction can be unknown.
    delta = points[:,None]-sites
    d = np.linalg.norm(delta,axis=2,keepdims=True)
    unit = delta/np.maximum(d,1e-8)
    visible = 1-x[:,:,3]-x[:,:,4]
    def normalize(v):
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
    whole = normalize(points.mean(0)-sites)
    direct = normalize((delta*visible[:,:,None]).sum(0))
    receiver = normalize(points.mean(0)-points)
    return (unit*whole).sum(2),(unit*direct).sum(2),-(unit*receiver[:,None]).sum(2)


def export(rooms, editor, weights):
    trained = material_fit(list(editor.values()))
    path = TRANSFER_CHECKPOINT
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save(dict(version=TRANSFER_VERSION,material=torch.from_numpy(trained),
                    centre=torch.from_numpy(weights)),temp)
    for r in rooms:
        parts = list(partitions(r.name))
        walls = [line for line,_,_ in parts]
        materials = [m for _,m,_ in parts]
        pred = transfer_prediction(r.ap,r.points,walls,materials,2.4,temp)
        np.testing.assert_allclose(pred,probabilities(editor_inputs(r),trained))
    temp.replace(path)


def evaluate(save=False):
    data = uv.load(raw_levels=True)
    train = {k:(p,x,campus.measured(levels)) for k,(p,x,levels) in data.items() if k[1]==0}
    weights = {i:ensemble(train,i) for i in (1,2,3,None)}
    rooms = campus.load()
    editor = {"campus/"+r.name:(editor_inputs(r),r.levels) for r in rooms}
    with zipfile.ZipFile(uv.SOURCE) as z:
        aps = np.array(list(csv.reader(io.TextIOWrapper(z.open("00_aps.csv"))))[1:],float)
    sites = {f"uv/{i}":aps[aps[:,1]==i,2:4] for i in (1,2,3)}
    sites["kau/floor4"] = np.array(list(kau.SITES.values()))/[8.125,9.34]
    sites.update({"campus/"+r.name:r.ap for r in rooms})
    room_data = {"campus/"+r.name:(attributes(r)[:,:,[0,1,2,5]],r.levels) for r in rooms}
    rows = []
    for s in radio_transfer.load(data):
        if s.day==0:
            continue
        w = weights[int(s.site[-1]) if s.day else None]
        x = s.x.copy()
        x[:,:,5:] = 0
        a,b,c = directions(s.points,sites[s.site],x)
        preds = {}
        for name,tx,rx in [("geometry",0,0),("centre",a,0),("visible",b,0),
                           ("both",a,c),("receiver",0,c)]:
            x[:,:,5] = tx
            x[:,:,6] = rx
            preds[name] = probabilities(x,w)
        if s.site in room_data:
            model = material_fit([v for k,v in room_data.items() if k!=s.site])
            for name in list(preds):
                preds[name+"_materials"] = probabilities(room_data[s.site][0],model)
            fitted = material_fit([v for k,v in editor.items() if k!=s.site])
            preds["planar"] = probabilities(editor[s.site][0],fitted)
        else:
            for name in list(preds):
                preds[name+"_materials"] = preds[name]
            obstruction = x[:,:,3]+2*x[:,:,4]
            preds["planar"] = probabilities(centre_design(sites[s.site],s.points,obstruction),w)
        for zone,focus in focus_masks(s):
            truth = coverage_scores(campus.measured(s.levels),focus)
            winners = np.flatnonzero(truth>=truth.max()-1e-6).tolist()
            picks = {k:int(coverage_scores(v,focus).argmax()) for k,v in preds.items()}
            rows.append(dict(site=s.site,zone=zone,picks=picks,winners=winners,
                             gaps={k:float(truth.max()-truth[i]) for k,i in picks.items()}))
    if save:
        export(rooms,editor,weights[None])
    return rows


if __name__=="__main__":
    rows = evaluate(save=True)
    if len(rows)!=208:
        raise ValueError("Unexpected cases")
    for key in rows[0]["picks"]:
        hits = [sum(r["picks"][key] in r["winners"] for r in rows if r["site"].startswith(s))
                for s in ["uv","kau","campus"]]
        print(f"{key:23} {hits}  {sum(hits)}/208   loss {100*np.mean([r['gaps'][key] for r in rows]):.2f}")
    path = campus.ROOT/"logs/facing-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows,indent=2))
