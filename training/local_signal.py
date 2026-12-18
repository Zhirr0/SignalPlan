"""A spatial kernel regression model for the registered ESPARGOS lab."""
import json
from functools import lru_cache
import numpy as np
import torch
from training.survey_field import SURVEYS, ROOT, DATA, measurements, evaluate, placement_scores


def fit(surveys):
    xy, db = [np.concatenate(parts) for parts in zip(*surveys)]
    cells, inverse = np.unique(np.floor(xy / .05).astype(int), axis=0, return_inverse=True)
    order = np.argsort(inverse)
    groups = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    return (cells + .5) * .05, np.stack([np.median(db[group], axis=0) for group in groups])


def predictor(model):
    xy, db = model

    @lru_cache(maxsize=8192)
    def estimate(x, y):
        distances = ((xy - [x, y])**2).sum(1)
        weights = np.exp(-(distances - distances.min()) / (2 * .22**2))
        return weights @ db / weights.sum()

    def score(_, centers, rx, priority):
        levels = np.stack([estimate(*point) for point in centers.round(6)])
        return placement_scores(levels, priority)
    return score


def main():
    torch.set_num_threads(2)
    meta = json.loads((DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    rx = torch.tensor([a["location"][:2] for a in meta["antennas"]], dtype=torch.float32)
    surveys = {}
    for name in SURVEYS:
        xyz, db = measurements(name)
        surveys[name] = xyz[:, :2], db
    folds = {}
    for held, survey in surveys.items():
        model = fit([s for name, s in surveys.items() if name != held])
        folds[held] = evaluate(model, survey, rx, meta["frequency"]/1e9, predictor=predictor(model))
    xy, levels = fit(list(surveys.values()))
    torch.save(dict(xy=torch.from_numpy(xy), levels=torch.from_numpy(levels), bandwidth=.22,
                    surveys=SURVEYS), ROOT / "checkpoints/local-signal-v4.pt")
    exact = sum(row["exact"] for row in folds.values())
    cases = sum(row["cases"] for row in folds.values())
    accuracy = exact / cases
    report = dict(exact=exact, cases=cases, accuracy=accuracy, passed=accuracy >= .75,
                  goal_met=accuracy >= .80, held_out_surveys=folds)
    (ROOT / "logs/local-signal-v4.json").write_text(json.dumps(report, indent=2))
    print(f"Finished: {exact}/{cases} ({accuracy:.1%})")


if __name__ == "__main__":
    main()
