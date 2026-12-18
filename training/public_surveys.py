"""New public survey checks. Never impute unobserved transmitter links."""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter,defaultdict

import numpy as np
import torch
from scipy.io import loadmat

from backend.link_model import TRANSFER_CHECKPOINT, TRANSFER_VERSION, centre_design, probabilities
from training import campus,uv_transfer
from training.link_placement import summarize

BASE = campus.ROOT/"data/research"


def kadir():
    # DOI 10.17632/dh7j28t5kg.2, test bed 1 only.
    with zipfile.ZipFile(BASE/"kadir.zip") as archive:
        raw = archive.read("all trajectory RSSI data.mat")
    manifest = json.loads((BASE/"kadir-files.json").read_bytes())
    entry = next(f for f in manifest if f["filename"]=="all trajectory RSSI data.mat")
    if hashlib.sha256(raw).hexdigest()!=entry["content_details"]["sha256_hash"]:
        raise ValueError("Unexpected Kadir survey")
    samples = loadmat(io.BytesIO(raw))["rss_AP_all"][0]
    levels = np.stack([np.median(s,axis=0) for s in samples])
    if levels.shape!=(54,4):
        raise ValueError("Unexpected trajectory")
    return dict(points=len(samples),scans=sum(map(len,samples)),minimum=float(levels.min()),
                maximum=float(levels.max()),saturated=bool(campus.measured(levels).all()))


def obsnet():
    # DOI 10.17632/5s2hwchxrs.2. CSV from the verified publisher RAR.
    path = BASE/"obsnet.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest()!="ddc76eed207147bd163c409e82fcf46461791f602609f33aff7fb6fd5c8252e4":
        raise ValueError("Unexpected ObsNet file")
    positions = {}
    links = defaultdict(dict)
    with path.open(newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header[12]!="Average_RSS (dBm)":
            raise ValueError("Wrong target")
        for row in rows:
            site = row[1]
            tx = tuple(map(float,row[2:4]))
            rx = tuple(map(float,row[5:7]))
            if positions.setdefault(site,tx)!=tx or site in links[rx]:
                raise ValueError("Unstable site coordinates or duplicate link")
            if abs(np.linalg.norm(np.subtract(tx,rx))-float(row[7]))>.02:
                raise ValueError("Unverified transmitter position")
            links[rx][site] = (sum(map(int,row[8:12])),float(row[12]))
    return positions,links


def common(positions,links):
    # Largest jointly observed set. Select solely by availability.
    sets = Counter(tuple(sorted(d)) for d in links.values())
    ids = max(sets,key=lambda k:(len(k),sets[k]))
    points = sorted(p for p,ds in links.items() if set(ids)<=ds.keys())
    values = np.array([[links[p][k] for k in ids] for p in points])
    return ids,np.array([positions[k] for k in ids]),np.array(points),values[:,:,0],values[:,:,1]


def evaluate():
    state = torch.load(TRANSFER_CHECKPOINT,map_location="cpu",weights_only=True)
    if state["version"]!=TRANSFER_VERSION:
        raise ValueError("Incompatible model")
    positions,links = obsnet()
    ids,sites,points,depth,levels = common(positions,links)
    pred = probabilities(centre_design(sites,points,depth.clip(max=2)),state["centre"].numpy())
    centre = -np.linalg.norm(sites-points.mean(0),axis=1)
    results = dict(sites=ids,shared_points=len(points),total_sites=len(positions),
                   total_points=len(links),links=sum(map(len,links.values())))
    for name,p in [("model",pred),("centroid",np.broadcast_to(centre[None,:,None],pred.shape))]:
        rows = uv_transfer.assess(points,p,campus.measured(levels))
        results[name] = dict(summary=summarize(rows),rows=rows)
    # Omit each receiver in turn, recomputing geometry as well as truth.
    # This probes stability and does not supply independent test buildings.
    omitted = []
    for i in range(len(points)):
        keep = np.arange(len(points))!=i
        x = centre_design(sites,points[keep],depth[keep].clip(max=2))
        scores = probabilities(x,state["centre"].numpy())
        cases = uv_transfer.assess(points[keep],scores,campus.measured(levels[keep]))
        omitted.append(summarize(cases))
    results["omission"] = dict(minimum=min(s["accuracy"] for s in omitted),
                               maximum=max(s["accuracy"] for s in omitted),
                               passes=sum(s["accuracy"]>=.75 for s in omitted),runs=len(points))
    return results


if __name__=="__main__":
    report = dict(kadir=kadir(),obsnet=evaluate())
    path = campus.ROOT/"logs/public-surveys.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))
    print(report["kadir"])
    print(report["obsnet"]["omission"])
    for label in ("model","centroid"):
        print(label,report["obsnet"][label]["summary"])
