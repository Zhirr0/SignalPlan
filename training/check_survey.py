"""Compare cross-route transfer and within-route calibration on real RSSI."""
import csv
import json
import numpy as np

from backend.survey import survey_scores
from training.diagonal2 import DATA, ROOT, examples, measurements
from training.survey_field import SURVEYS


def split_positions(xy):
    # Alternate complete positions in acquisition order. Never split duplicates.
    _, first, inverse = np.unique(xy, axis=0, return_index=True, return_inverse=True)
    return first.argsort().argsort()[inverse] % 2 == 0


def position_masks(xy):
    blocks = np.floor(xy * 10).astype(int)
    positions = split_positions(xy)
    return {"alternating_positions": positions, "reversed_positions": ~positions,
            "spatial_blocks": blocks.sum(1) % 2 == 0,
            "alternating_packets": np.arange(len(xy)) % 2 == 0}


def evaluate(surveys, name, rx):
    xy, db = surveys[name]
    splits = position_masks(xy)
    results = {k: [] for k in [*splits, "cross_route"]}
    other_xy, other_db = [np.concatenate(v) for v in zip(*(s for n,s in surveys.items() if n != name))]
    cache = {}

    def samples(center):
        key = tuple(center.round(7))
        if key not in cache:
            nearby = np.sum((xy-center)**2, axis=1) <= .36**2
            pairs = {k: (db[nearby & mask], db[nearby & ~mask]) for k,mask in splits.items()}
            # A user may measure a site once and return later. Withhold the
            # entire later half of each site's trace, grouped by position.
            positions = xy[nearby]
            _, first, inverse = np.unique(positions, axis=0, return_index=True, return_inverse=True)
            early = first.argsort().argsort()[inverse] < len(first)//2
            pairs["early_to_late"] = db[nearby][early], db[nearby][~early]
            distances = np.sum((other_xy-center)**2, axis=1)
            use = distances <= .36**2
            if use.sum() < 20:
                use = np.argpartition(distances, 19)[:20]
            pairs["cross_route"] = other_db[use], db[nearby]
            cache[key] = pairs
        return cache[key]

    results["early_to_late"] = []
    for _, y, mask, centers, priority in examples(xy, rx, db, 2.462, registered=True):
        sites = [samples(c) for c in centers]
        for method in results:
            inputs, reference = zip(*(s[method] for s in sites))
            if min(map(len, inputs + reference)) == 0:
                results[method].append(False)
                continue
            predicted = survey_scores(inputs, priority)
            truth = survey_scores(reference, priority)
            if method == "cross_route":
                np.testing.assert_allclose(truth, y[mask], atol=1e-6)
            results[method].append(bool(truth.max() - truth[predicted.argmax()] <= 1e-6))
    return {k: dict(hits=sum(v), cases=len(v)) for k,v in results.items()}


def fingerprints(scene, suffix):
    grouped = {}
    path = DATA / "research/rtt-github" / f"rtt-{scene}{suffix}.csv"
    with path.open() as f:
        for row in csv.DictReader(f):
            point = float(row["X"]), float(row["Y"])
            grouped.setdefault(point, []).append([float(v) for k,v in row.items() if "RSS" in k])
    levels = []
    for group in grouped.values():
        values = np.array(group)
        values[(values <= -200) | (values >= 0)] = np.nan
        levels.append([np.nanmedian(col) if np.isfinite(col).any() else -110 for col in values.T])
    return np.array(list(grouped)), np.array(levels)


def coverage(scene):
    x, db = fingerprints(scene, "")
    test, truth = fingerprints(scene, "-test")
    distances = np.linalg.norm(test[:, None] - x, axis=2)
    assert distances.min() > 0
    weights = np.exp(-distances**2 / 2)
    estimate = (weights @ db) / weights.sum(1, keepdims=True)
    def correct(picks):
        return int(np.sum(truth[np.arange(len(test)), picks] == truth.max(1)))
    return dict(points=len(test), strongest_ap=correct(estimate.argmax(1)),
                fixed_ap=correct(db.mean(0).argmax()), mae_db=float(np.abs(estimate-truth).mean()))


def main():
    meta = json.loads((DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    rx = np.array([a["location"][:2] for a in meta["antennas"]])
    surveys = {}
    for name in SURVEYS:
        cache = DATA / (name + "-v6.npz")
        if cache.exists():
            with np.load(cache) as data:
                surveys[name] = data["xy"], data["db"]
        else:
            xyz, db = measurements(name)
            surveys[name] = xyz[:, :2], db
    report = {n: evaluate(surveys, n, rx) for n in surveys}
    report["coverage"] = {s: coverage(s) for s in ("apartment", "office")}
    print(json.dumps(report))
    (ROOT / "logs/survey-check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
