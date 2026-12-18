"""SIT relocated transmitter. Restrict to raw RSSI with unambiguous raster alignment."""
import csv
import hashlib
import io
import json
import zipfile

import numpy as np
from training import campus

ROOT = campus.ROOT/"data/research"


def align(raw, compiled):
    """Bound each ordered subsequence match from both ends."""
    def indices(seq, target):
        remaining = iter(enumerate(target))
        for v in seq:
            i = next((j for j,t in remaining if t==v),None)
            if i is None:
                raise ValueError("Raw RSSI order inconsistent with compiled map")
            yield i
    left = list(indices(raw,compiled))
    right = [len(compiled)-1-j for j in indices(raw[::-1],compiled[::-1])][::-1]
    return {i:v for i,j,v in zip(left,right,raw,strict=True) if i==j}


def load():
    path = ROOT/"zenodo-indoor/pcd_rssi_toolbox.zip"
    raster = ROOT/"inspection/sit_compiled_raster_observations.csv"
    if hashlib.md5(path.read_bytes()).hexdigest()!="1c0051fc9ade3639db9396ab1ab72794":
        raise ValueError("Unexpected SIT release")
    if hashlib.sha256(raster.read_bytes()).hexdigest()!="7cb8564c86551aed5fd1aa53c7d9db26e1252451820a2d529872d4fcc0ada776":
        raise ValueError("Unexpected compiled raster export")
    with zipfile.ZipFile(path) as z:
        def read(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode())))
        raw = read("data - RSSI/RSSI_raw_data.csv")
        setups = read("metadata/setups_metadata.csv")
    with raster.open() as f:
        rows = list(csv.DictReader(f))
    if len({r["BSSID"] for r in raw})!=1:
        raise ValueError("Inconsistent transmitter")
    levels = np.full((53,20),np.nan)
    points = None
    sites = []
    for j,s in enumerate(setups):
        values = [int(r["Strength"].removesuffix("dBm")) for r in raw if r["Setup"]==s["setup"]]
        group = sorted([r for r in rows if r["setup"]==s["setup"]],key=lambda r:int(r["receiver_point_id"]))
        if [int(r["receiver_point_id"]) for r in group]!=list(range(1,54)):
            raise ValueError("Incomplete point IDs")
        xy = np.array([[r["rx_column"],r["rx_row"]] for r in group],float)
        if points is None:
            points = xy
        np.testing.assert_array_equal(xy,points)
        site = int(s["ap_location"])-1
        sites.append(site)
        for r in group:
            np.testing.assert_array_equal(np.array([r["tx_column"],r["tx_row"]],float),points[site])
        for i,v in align(values,[float(r["rssi_dbm"]) for r in group]).items():
            levels[i,j] = v
    for condition in ("empty","occupied"):
        mask = np.array([r["occupancy"]==condition for r in setups])
        ap = points[np.array(sites)[mask]]
        # Approximate a single partition between office and corridor.
        depth = (points[:,None,1]<9)!=(ap[None,:,1]<9)
        yield condition,ap,points,depth.astype(float),levels[:,mask]


def main():
    from training import tree_transfer as t
    path = campus.ROOT/"checkpoints/tree-transfer.pt"
    state = t.torch.load(path,weights_only=True,map_location="cpu")
    trees = [t.lgb.Booster(model_str=m) for m in state["trees"]]
    rows = []
    for name,ap,pts,depth,y in load():
        keep = np.isfinite(y).all(1)
        x = t.features(ap,pts[keep],depth[keep],2.4)
        pred = t.predict(trees,x)
        survey = t.radio_transfer.Survey(name,2.4,pts[keep],x,y[keep])
        print(name,np.isfinite(y).sum(),keep.sum(),len(ap))
        for zone,mask in t.focus_masks(survey):
            truth = t.coverage_scores(campus.measured(y[keep]),mask)
            winners = np.flatnonzero(truth>=truth.max()-1e-6).tolist()
            pick = int(t.coverage_scores(pred,mask).argmax())
            rows.append(dict(condition=name,zone=zone,pick=pick,winners=winners,
                             gap=float(truth.max()-truth[pick]),sites=ap.tolist()))
    for group in (rows,[r for r in rows if len(r["winners"])==1]):
        print(sum(r["pick"] in r["winners"] for r in group),len(group))
    (campus.ROOT/"logs/sit-transfer.json").write_text(json.dumps(dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=rows),indent=2))


if __name__=="__main__":
    main()
