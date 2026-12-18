"""Feng, Nguyen & Luo (2024), doi:10.5281/zenodo.11558192.

Use only training-grid RTT to check site assignment. Test-grid RSSI is
reserved for evaluation. This is a small external diagnostic.
"""
import csv
import hashlib
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.link_model import centre_design, probabilities, TRANSFER_CHECKPOINT, TRANSFER_VERSION
from training import campus, uv_transfer
import torch


BASE = campus.ROOT/"data/research/rtt-github"
ROOMS = {
    "building": (list(range(1,14)),.6,
               [[132,1],[126.2,14.6],[115,6],[88.2,11.2],[83,2.3],[72.8,19],
                [67.6,17.5],[53.4,12],[42.2,1],[31,9.3],[13,14],[3.3,-1.2],[-6,12]],
               "6db4850991f904fbae01941a87f8f99e0526ff03b0b2251cb3af93f7927a02d2",
               "d81a27966a2b63b445904b0e10bb4f7bd0ee9f3283bd134c515de23488761af2"),
    "office": ([1,6,7],.455,[[0,-4],[5,-2.3],[1.5,3.2]],
               "27e1bf4eb1fb99a5655ebc7689df39d3514c223c8b0d12192db3e895685aed61",
               "6f21472c25d53b7e13470197aa35dade47d1cedb932dea6ec9a0cb56b23a0eef"),
    "apartment": ([2,3,4,5],.48,[[6.9,3],[7,11],[17.8,12.3],[13.4,6]],
               "7319414fbb6aea66c27d06df6638c0eaceca7eabe84591103444140da644d63a",
               "ade355c12d3c4abed8446c75bd5f67e41cd393a8cb318d74b5ff87b0a4dcaec2")
}


def read(name,test):
    ids,step,_,train_hash,test_hash = ROOMS[name]
    suffix = "-test" if test else ("-train" if name=="building" else "")
    path = BASE/("rtt-"+name+suffix+".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=(test_hash if test else train_hash):
        raise ValueError("Unexpected measurement file")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    xy = np.array([[r["X"],r["Y"]] for r in rows],float)
    points,inv,count = np.unique(xy,axis=0,return_inverse=True,return_counts=True)
    if not np.all(count==120):
        raise ValueError("Unexpected number of samples")
    field = "RSS(dBm)" if test else "RTT(mm)"
    values = np.array([[r[f"AP{i} {field}"] for i in ids] for r in rows],float)
    los = np.array([[str(i) in r["LOS APs"].split() for i in ids] for r in rows])
    groups = np.split(inv.argsort(),np.cumsum(count)[:-1])
    if any(not np.all(los[g]==los[g[0]]) for g in groups):
        raise ValueError("Inconsistent line-of-sight label")
    return points*step,np.stack([np.median(values[g],axis=0) for g in groups]),los[[g[0] for g in groups]]


def assignment(points,sites,rtt):
    distance = np.linalg.norm(points[:,None]-sites,axis=2)
    n = len(sites)
    corr = np.zeros((n,n))
    for i in range(n):
        heard = rtt[:,i]<100000
        if heard.sum()<3:
            raise ValueError("Insufficient training RTT")
        corr[i] = np.corrcoef(rtt[heard,i],distance[heard].T)[0,1:]
    if not np.isfinite(corr).all() or np.any(corr.argmax(1)!=np.arange(n)):
        raise ValueError("Unconfirmed coordinate ordering")
    # The best distinct permutation must omit at least one matched pair.
    scores = []
    for i in range(n):
        cost = -corr
        cost[i,i] = np.inf
        scores.append(float(corr[linear_sum_assignment(cost)].mean()))
    return dict(correlation=corr.diagonal().tolist(),mean=float(corr.trace()/n),runner_up=max(scores))


def evaluate(name,weights):
    ids,step,coords,*_ = ROOMS[name]
    sites = np.array(coords)*step
    train,rtt,_ = read(name,False)
    mapping = assignment(train,sites,rtt)
    points,levels,los = read(name,True)
    overlap = set(map(tuple,train))&set(map(tuple,points))
    if overlap:
        raise ValueError(f"Training/test overlap {overlap}")
    truth = campus.measured(levels)
    # Use the published visibility flags. One obstruction is the primary
    # assumption for NLOS, with two as a separate sensitivity check.
    result = dict(mapping=mapping,ids=ids,receivers=len(points),methods={})
    for label,depth in [("primary",1),("blocked",2),("distance",0),("centroid",0)]:
        x = centre_design(sites,points,(~los)*depth)
        pred = probabilities(x,weights)
        if label=="centroid":
            cost = -np.linalg.norm(points.mean(0)-sites,axis=1)
            pred = np.broadcast_to(cost[None,:,None],pred.shape)
        rows = uv_transfer.assess(points,pred,truth)
        unique = [r for r in rows if len(r["winners"])==1]
        result["methods"][label] = dict(hits=sum(r["hit"] for r in rows),cases=len(rows),
                                         unique_hits=sum(r["hit"] for r in unique),
                                         unique_cases=len(unique),rows=rows)
    return result


if __name__=="__main__":
    state = torch.load(TRANSFER_CHECKPOINT,map_location="cpu",weights_only=True)
    if state["version"]!=TRANSFER_VERSION:
        raise ValueError("Unexpected transfer checkpoint")
    report = {name:evaluate(name,state["centre"].numpy()) for name in ROOMS}
    for name,room in report.items():
        print(name,room["receivers"],room["mapping"])
        for label,entry in room["methods"].items():
            print(label,entry["hits"],entry["cases"],entry["unique_hits"],entry["unique_cases"])
    path = campus.ROOT/"logs/feng-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))
