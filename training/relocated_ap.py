"""SIT repeated-router test. Train on empty room, test on occupied room."""
import csv
import hashlib
import io
import json
import zipfile
import numpy as np
from training.campus import ROOT, measured, utilities


def ordered_subset(raw, compiled):
    cursor = 0
    for value in compiled:
        if cursor < len(raw) and raw[cursor] == value:
            cursor += 1
    return cursor == len(raw)


def load():
    base = ROOT / "data/research"
    path = base / "zenodo-indoor/pcd_rssi_toolbox.zip"
    release = json.loads((path.parent/"record.json").read_bytes())
    checksum = next(f["checksum"] for f in release["files"] if f["key"] == path.name)
    if "md5:" + hashlib.md5(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("SIT checksum mismatch")
    with zipfile.ZipFile(path) as archive:
        raw = list(csv.DictReader(io.StringIO(archive.read("data - RSSI/RSSI_raw_data.csv").decode())))
        meta = list(csv.DictReader(io.StringIO(archive.read("metadata/setups_metadata.csv").decode())))
    with (base/"inspection/sit_compiled_raster_observations.csv").open() as f:
        compiled = list(csv.DictReader(f))
    maps = {}
    for setup in meta:
        key = setup["setup"]
        trace = [int(r["Strength"].removesuffix("dBm")) for r in raw if r["Setup"] == key]
        table = sorted([r for r in compiled if r["setup"] == key], key=lambda r:int(r["receiver_point_id"]))
        values = [float(r["rssi_dbm"]) for r in table]
        if not ordered_subset(trace, values) or len(table) != 53:
            raise ValueError(f"Unreconciled setup {key}")
        # Omit every cell whose deletion still reproduces the recorded sequence.
        # This also excludes ambiguous runs of equal adjacent readings.
        supported = {}
        for i, row in enumerate(table):
            if not ordered_subset(trace, values[:i]+values[i+1:]):
                supported[int(row["receiver_point_id"])] = (int(row["rx_column"]),int(row["rx_row"]),values[i])
        maps[setup["occupancy"],int(setup["ap_location"])] = supported
    return maps


def main():
    maps = load()
    sites = sorted({s for state,s in maps if state=="empty"} & {s for state,s in maps if state=="occupied"})
    traces = [maps[state,s] for state in ("empty","occupied") for s in sites]
    common = sorted(set.intersection(*(set(t) for t in traces)))
    coords = np.array([traces[0][k][:2] for k in common])
    for t in traces:
        np.testing.assert_array_equal(coords,[t[k][:2] for k in common])
    early, late = np.split(np.array([[t[k][2] for k in common] for t in traces]),2)
    # One whole-building decision plus one priority decision per shared receiver.
    report = []
    for k in [None,*common]:
        mask = np.ones(len(common),bool) if k is None else np.array(common)==k
        guess = utilities(measured(early.T),mask)
        truth = utilities(measured(late.T),mask)
        winner = int(guess.argmax())
        report.append(dict(priority=k, predicted=sites[winner],
                           winners=[sites[i] for i in np.flatnonzero(truth>=truth.max()-1e-6)],
                           gap=float(truth.max()-truth[winner])))
    totals = dict(sites=sites, shared_receivers=common, exact=sum(r["gap"]<=1e-6 for r in report),
                  cases=len(report), unique_winners=sum(len(r["winners"])==1 for r in report))
    print(totals)
    (ROOT/"logs/relocated-ap.json").write_text(json.dumps(dict(**totals,details=report),indent=2))


if __name__ == "__main__":
    main()
