"""Predict each original placement label from other routes and query geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from backend.survey import placement_scores
from training.diagonal2 import DATA, ROOT, examples, measurements
from training.survey_field import SURVEYS


def read_route(name):
    cache = DATA / (name + "-v6.npz")
    if not cache.exists():
        xyz, db = measurements(name)
        np.savez(cache, xy=xyz[:, :2], db=db)
    with np.load(cache) as d:
        return d["xy"], d["db"]


def geometry(xy, heading_weight):
    # Heading approximated from a local displacement. It is a property
    # of the survey robot and is unavailable for a static router.
    padded = np.pad(xy, ((50,50),(0,0)), mode="edge")
    delta = padded[100:] - padded[:-100]
    unit = delta / np.maximum(.001, np.linalg.norm(delta, axis=1, keepdims=True))
    return np.column_stack((xy, heading_weight * unit))


def estimate(training, query_xy, heading_weight):
    coords = np.concatenate([geometry(x, heading_weight) for x,_ in training])
    levels = np.concatenate([db for _,db in training])
    # Group repeated packets before constructing the spatial index.
    keys, inverse = np.unique(np.rint(coords/.005).astype(int), axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    centers = np.stack([np.bincount(inverse, v)/counts for v in levels.T],axis=1)
    tree = cKDTree(keys*.005)
    queries, restore = np.unique(geometry(query_xy,heading_weight), axis=0, return_inverse=True)
    dist, idx = tree.query(queries, k=32, workers=2)
    weights = 1/(dist**2 + .01**2)
    weights /= weights.sum(1, keepdims=True)
    predictions = np.einsum("ij,ijk->ik", weights, centers[idx])
    return predictions[restore]


def evaluate(training, test_xy, truth, rx):
    estimates = {mode: estimate(training,test_xy,w) for mode,w in
                 (("position",0.), ("motion",.12))}
    report = {}
    for key, prediction in estimates.items():
        report[key] = dict(hits=0, cases=0, mae_db=float(np.abs(prediction-truth).mean()))
    windows = {}
    for _, target, valid, sites, priority in examples(test_xy,rx,truth,2.462,registered=True):
        for site in sites:
            key = tuple(site.round(7))
            if key not in windows:
                ids = np.sum((test_xy-site)**2,axis=1) <= .36**2
                windows[key] = {k: np.median(values[ids],axis=0) for k,values in estimates.items()}
        for mode,stats in report.items():
            values = np.stack([windows[tuple(site.round(7))][mode] for site in sites])
            choice = placement_scores(values,priority).argmax()
            stats["hits"] += int(target.max()-target[valid][choice] <= 1e-6)
            stats["cases"] += 1
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", nargs="*", default=[])
    args = parser.parse_args()
    meta = json.loads((DATA/"research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    available = {Path(r["filename"]).stem.removeprefix("espargos-0001-") for r in meta["tfrecords"]}
    if set(args.extra) - available or set(args.extra).intersection(SURVEYS):
        parser.error("Extra routes must be separate recordings in the release.")
    rx = np.array([a["location"][:2] for a in meta["antennas"]])
    routes = {name: read_route(name) for name in [*SURVEYS, *args.extra]}
    report = {}
    for held in SURVEYS:
        training = [v for k,v in routes.items() if k != held]
        report[held] = evaluate(training,*routes[held],rx)
        print(held,report[held],flush=True)
    suffix = "-expanded" if args.extra else ""
    path = ROOT / "logs" / f"route-transfer{suffix}.json"
    path.write_text(json.dumps(dict(extra=args.extra,folds=report),indent=2))


if __name__ == "__main__":
    main()
