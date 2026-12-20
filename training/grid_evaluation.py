"""Validate a measured grid against the actual direct placement endpoint."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

import backend.research as api
from backend.link_model import coverage_scores
from backend.model import WEIGHTS,load_predictor
from backend.placement import CELLS,allowed
from backend.simulation import inside

FIELDS = ["tx_x","tx_y","rx_x","rx_y","frequency","tx_power","gain","rssi_dbm"]


def plan(path):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not {"frequency","tx_power","gain"} <= raw.keys():
        raise ValueError("Measured radio settings are required")
    raw["router"] = None
    p = api.Plan.model_validate(raw).model_dump()
    if allowed(p).sum()<2:
        raise ValueError("Need at least two legal grid locations")
    return p


def template(p, receivers, destination):
    if not receivers or len(set(receivers))!=len(receivers) or not inside(receivers,p["boundary"]).all():
        raise ValueError("Use unique indoor receiver coordinates")
    with destination.open("x",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for tx in CELLS[allowed(p)]:
            for rx in receivers:
                writer.writerow([*tx,*rx,p["frequency"],p["tx_power"],p["gain"],""])


def measured_scores(p, csv_path):
    candidates = np.flatnonzero(allowed(p))
    index = {tuple(CELLS[cell]):cell for cell in candidates}
    samples = defaultdict(list)
    with csv_path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames!=FIELDS:
            raise ValueError("Wrong grid survey header")
        for row in reader:
            values = [float(row[k]) for k in FIELDS]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite survey value")
            tx,rx = tuple(values[:2]),tuple(values[2:4])
            if tx not in index:
                raise ValueError(f"Transmitter {tx} is off-grid or illegal")
            if values[4:7]!=[p["frequency"],p["tx_power"],p["gain"]]:
                raise ValueError("Survey radio settings do not match plan")
            db = values[-1]
            if db!=-200 and not -130<=db<0:
                raise ValueError("Use negative RSSI or -200 for explicit nondetection")
            samples[index[tx],rx].append(db)
    receivers = sorted({rx for _,rx in samples})
    if not receivers or not inside(receivers,p["boundary"]).all():
        raise ValueError("Expected indoor receiver locations")
    if len(samples)!=len(receivers)*len(index):
        raise ValueError(f"Incomplete grid, {len(samples)} of {len(receivers)*len(index)} links")
    levels = np.array([[np.median(samples[i,rx]) for i in candidates] for rx in receivers])
    focus = inside(receivers,p["priority"]) if p["priority"] else np.ones(len(receivers),bool)
    if not focus.any():
        raise ValueError("No receiver in priority area")
    scores = coverage_scores(levels[:,:,None]>=[-67.,-80.],focus)
    return {int(i):float(v) for i,v in zip(candidates,scores)}


@contextmanager
def isolated_client(checkpoint):
    # In this standalone process, never replace the installed weights.
    model = load_predictor(checkpoint)
    if model is None:
        raise FileNotFoundError(checkpoint)
    previous = api.predictor
    try:
        with TestClient(api.app) as client:
            api.predictor = model
            yield client
    finally:
        api.predictor = previous


def evaluate(client,p,scores):
    response = client.post("/recommend",json=p)
    response.raise_for_status()
    result = response.json()
    first = result["results"][0]
    cell = first["cell"]
    if cell not in scores or first["router"]!=CELLS[cell].tolist() or result["candidates"]!=len(scores):
        raise ValueError("Prediction and measurement grid disagree")
    best = max(scores.values())
    winners = [i for i,v in scores.items() if v>=best-1e-6]
    return dict(cell=cell,router=first["router"],candidates=len(scores),winners=winners,
                hit=cell in winners,gap=best-scores[cell])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan",type=Path)
    parser.add_argument("survey",type=Path)
    parser.add_argument("--checkpoint",type=Path,default=WEIGHTS)
    parser.add_argument("--receiver",action="append",type=float,nargs=2)
    args = parser.parse_args()
    p = plan(args.plan)
    if args.receiver:
        template(p,list(map(tuple,args.receiver)),args.survey)
        print("Wrote blank measurement rows to",args.survey)
    else:
        scores = measured_scores(p,args.survey)
        with isolated_client(args.checkpoint) as client:
            result = evaluate(client,p,scores)
        result["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        print(json.dumps(result,indent=2))
