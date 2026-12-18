"""Read-only diagnostics for the three ESPARGOS survey splits."""
import json
from itertools import combinations
import numpy as np
import torch
from backend.model import load_predictor
from backend.placement import CELLS
from training.diagonal2 import DATA, ROOT, examples, measurements, placement_scores
from training.survey_field import SURVEYS


def winners(scores):
    return scores >= scores.max() - 1e-6


def audit():
    torch.set_num_threads(2)
    meta = json.loads((DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    rx = np.array([a["location"][:2] for a in meta["antennas"]])
    surveys = []
    rows = []
    for name in SURVEYS:
        cache = DATA / (name + "-v6.npz")
        if cache.exists():
            with np.load(cache) as d:
                xy, db = d["xy"], d["db"]
        else:
            xyz, db = measurements(name)
            xy = xyz[:, :2]
        surveys.append((xy, db))
        rows.extend(examples(xy, rx, db, meta["frequency"]/1e9, registered=True))
        print(name, len(xy), "unique positions", len(np.unique(xy, axis=0)))
    x, y, mask = [np.stack(col) for col in list(zip(*rows))[:3]]
    target = np.where(mask, y, -np.inf)
    best = target.max(1)
    gaps = best - np.sort(target, axis=1)[:, -2]
    print("winner margins", np.percentile(gaps, [25, 50, 75]), "within .05", (gaps <= .050001).sum())
    print("random expected", ((target >= best[:, None]-1e-6).sum(1)/mask.sum(1)).mean())
    print("unique physical candidate sets with priority", len({
        (tuple(sorted(map(tuple, centers.round(5)))), p) for _, _, _, centers, p in rows}))

    def evaluate(label, logits):
        picks = np.where(mask, logits, -np.inf).argmax(1)
        gap = best - y[np.arange(len(y)), picks]
        print(label, "exact by survey", (gap <= 1e-6).reshape(3,-1).sum(1),
              "total", (gap <= 1e-6).sum(), "mean gap", gap.mean())

    centre = (mask @ CELLS) / mask.sum(1, keepdims=True)
    evaluate("centre", -np.linalg.norm(CELLS - centre[:, None], axis=2))
    with torch.inference_mode():
        for name in ("placement-v6", "placement-v6-307"):
            model = load_predictor(ROOT / "checkpoints" / (name+".pt"))
            evaluate(name+" in-sample", torch.cat([model(b) for b in torch.from_numpy(x).split(64)]).numpy())

    # Hold candidate positions fixed across all surveys. Remove integer translations.
    rng = np.random.default_rng(42)
    agreement, ceiling, repeated, sizes = [], [], [], []
    bins = []
    for xy, db in surveys:
        keys, inverse = np.unique(np.floor(xy*10).astype(int), axis=0, return_inverse=True)
        groups = np.split(np.argsort(inverse), np.cumsum(np.bincount(inverse))[:-1])
        bins.append({tuple(k): np.median(db[g],0) for k,g in zip(keys,groups)})
    shared = sorted(set.intersection(*(set(b) for b in bins)))
    grid = (np.array(shared)+.5)/10
    signals = np.array([[b[k] for k in shared] for b in bins])
    matched, original = [], []
    for _, _, _, centers, priority in examples(surveys[0][0], rx, surveys[0][1], 2.462,
                                                registered=True, shifts=[0, .5]):
        if priority:
            continue
        readings = [[db[((xy-c)**2).sum(1) <= .36**2] for c in centers] for xy, db in surveys]
        common = [i for i in range(len(centers)) if all(len(r[i]) >= 20 for r in readings)]
        if len(common) < 2:
            continue
        sizes.append(len(common))
        windows = [((grid-c)**2).sum(1) <= .36**2 for c in centers]
        subset = [k for k in common if windows[k].sum() >= 3]
        if len(subset) >= 3:
            for output, values in [
                (original, [np.stack([np.median(r[k],0) for k in subset]) for r in readings]),
                (matched, [np.stack([np.median(s[windows[k]],0) for k in subset]) for s in signals])
            ]:
                for p in range(5):
                    wins = [winners(placement_scores(v,p)) for v in values]
                    output.extend(np.any(a & b) for a,b in combinations(wins,2))
        levels = [np.stack([np.median(r[i], axis=0) for i in common]) for r in readings]
        for p in range(5):
            wins = [winners(placement_scores(v,p)) for v in levels]
            agreement.extend(np.any(a & b) for a,b in combinations(wins,2))
            ceiling.append(np.stack(wins).sum(0).max()/3)
        for r in readings:
            halves = [np.array_split(rng.permutation(r[i]),2) for i in common]
            a,b = [np.stack([np.median(pair[k],axis=0) for pair in halves]) for k in range(2)]
            for p in range(5):
                repeated.append(np.any(winners(placement_scores(a,p)) & winners(placement_scores(b,p))))
    print("shared sites", sizes, "pair agreement", sum(agreement), len(agreement),
          "same-choice oracle", np.mean(ceiling), "random halves", sum(repeated), len(repeated))
    print("10cm shared bins", len(shared), "raw agreement",sum(original),
          "matched agreement",sum(matched),"out of",len(matched))


if __name__ == "__main__":
    audit()
