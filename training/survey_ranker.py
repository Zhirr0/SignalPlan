"""Fit on diagonal2 and evaluate once on the separate north-south survey."""
import argparse
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from backend.model import ROOT, PlacementCNN
from backend.placement import CELLS, PIXELS, rank
from training.diagonal2 import DATA, MD5, examples, measurements, read
from training.train import loss

CHECKPOINT = ROOT / "checkpoints/survey-ranker-v2.pt"
SEEDS = (17, 31, 47, 59)


def patches(x, mask, geometry=False):
    sites = mask.sum(1).max().item()
    ids = torch.arange(256).expand_as(mask).masked_fill(~mask, 256)
    ids = ids.sort(1).values[:, :sites]
    safe = ids.clamp_max(255)
    if geometry:
        # Distances are invariant to grid translations and quarter turns.
        sites_xy = torch.tensor(CELLS, dtype=x.dtype)[safe]
        pixels = torch.tensor(PIXELS, dtype=x.dtype)
        features = []
        for channel in (0, 6, 7):
            weights = x[:, channel].flatten(1)
            weights = weights / weights.sum(1, keepdim=True)
            center = weights @ pixels
            delta = (sites_xy - center[:, None]).abs()
            radius = delta.norm(dim=-1)
            spread = (weights @ pixels.square() - center.square()).clamp_min(0).sqrt()
            along = (delta * spread[:, None]).sum(-1)
            features.extend([radius, radius.square()/4, delta.amax(-1), along])
        return torch.stack(features, dim=-1), safe, ids < 256
    fields = x[:, [0, 6, 7]]
    windows = F.pad(fields, (6, 6, 6, 6)).unfold(2, 14, 2).unfold(3, 14, 2)
    windows = windows.permute(0, 2, 3, 1, 4, 5)
    features = windows[torch.arange(len(x))[:, None], safe // 16, safe % 16]
    return features.flatten(2), safe, ids < 256


def scorer(size):
    return nn.Sequential(nn.Linear(size, 96), nn.SiLU(), nn.Dropout(.15),
                         nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))


def fit(features, targets, valid, seed, epochs, validation=None):
    torch.manual_seed(seed)
    net = scorer(features.size(-1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.02)
    history = []
    for _ in range(epochs):
        net.train()
        for ids in torch.randperm(len(features)).split(32):
            optimizer.zero_grad()
            logits = net(features[ids]).squeeze(-1)
            objective = loss(logits, targets[ids], valid[ids])
            objective.backward()
            optimizer.step()
        if validation is not None:
            net.eval()
            with torch.inference_mode():
                vx, vy, vm = validation
                history.append(loss(net(vx).squeeze(-1), vy, vm).item())
    return net.state_dict(), history


def tune(x, y, mask, geometry):
    features, ids, valid = patches(x, mask, geometry)
    targets = y.gather(1, ids)
    # Each consecutive block is a rotation of the same lab. Use these folds
    # only for tuning. No north-south measurements are used in this function.
    if len(x) != 320:
        raise ValueError("Expected four complete diagonal2 rotations")
    folds = torch.arange(len(x)) // 80
    curves = []
    for fold, seed in enumerate(SEEDS):
        train_ids = folds != fold
        val_ids = folds == fold
        _, curve = fit(features[train_ids], targets[train_ids], valid[train_ids],
                       seed, 40, (features[val_ids], targets[val_ids], valid[val_ids]))
        curves.append(curve)
    epochs = int(np.argmin(np.mean(curves, axis=0))) + 1
    score = np.mean(curves, 0)[epochs-1]
    print("Geometry", geometry, "selected epochs", epochs, "mean tuning loss", score)
    return score, epochs, geometry


def train():
    x, y, mask = read()
    _, epochs, geometry = min(tune(x, y, mask, mode) for mode in (False, True))
    features, ids, valid = patches(x, mask, geometry)
    targets = y.gather(1, ids)
    states = [fit(features, targets, valid, seed, epochs)[0] for seed in SEEDS]
    torch.save(dict(states=states, epochs=epochs, source=MD5, version="survey-v2",
                    geometry=geometry), CHECKPOINT)


def metrics(scores, y, mask):
    if not torch.isfinite(scores[mask]).all():
        raise ValueError("Nonfinite score")
    picks = [rank(row.numpy(), allowed.numpy()) for row, allowed in zip(scores, mask)]
    chosen = torch.tensor([p[0] for p in picks])
    best = y.masked_fill(~mask, -torch.inf).amax(1)
    gap = best - y.gather(1, chosen[:, None]).flatten()
    shortlist = torch.stack([row[p].max() for row, p in zip(y, picks)])
    return dict(exact=int((gap <= 1e-6).sum()),
                shortlist_hits=int((best - shortlist <= 1e-6).sum()),
                within_005=int((gap <= .050001).sum()),
                mean_gap=gap.mean().item())


@torch.inference_mode()
def evaluate():
    ck = torch.load(CHECKPOINT, weights_only=True)
    spec = (DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes()
    if hashlib.md5(spec).hexdigest() != "b1b113ef5db710b6c0cf3731923a0d61":
        raise ValueError("Unexpected metadata")
    meta = json.loads(spec)
    rx = np.array([a["location"][:2] for a in meta["antennas"]])
    xyz, db = measurements("meanders_ns1")
    rows = list(examples(xyz[:, :2], rx, db, meta["frequency"]/1e9))
    x, y, mask = [torch.from_numpy(np.stack(col)) for col in list(zip(*rows))[:3]]
    features, ids, valid = patches(x, mask, ck["geometry"])
    model = scorer(features.size(-1)).eval()
    outputs = []
    for state in ck["states"]:
        model.load_state_dict(state)
        outputs.append(model(features).squeeze(-1))
    scores = torch.zeros_like(y)
    scores[mask] = torch.stack(outputs).mean(0)[valid]
    old = torch.load(ROOT / "checkpoints/diagonal2-128.pt", weights_only=True)
    cnn = PlacementCNN(old["width"]).eval()
    cnn.load_state_dict(old["state"])
    locations = torch.tensor(CELLS, dtype=torch.float32)
    centre = mask.float() @ locations / mask.sum(1, keepdim=True)
    distance = torch.cdist(centre, locations)
    result = dict(test="meanders_ns1", measurements=len(xyz), cases=len(x),
                  geometry=ck["geometry"], training="diagonal2",
                  unique_inputs=len(torch.unique(x, dim=0)), epochs=ck["epochs"],
                  candidates=[int(mask.sum(1).min()), int(mask.sum(1).max())],
                  survey_v2=metrics(scores, y, mask), previous=metrics(cnn(x), y, mask),
                  nearest_centre=metrics(-distance, y, mask))
    report = json.dumps(result, indent=2)
    (ROOT / "logs/survey-v2.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "evaluate"])
    torch.set_num_threads(2)
    (train if parser.parse_args().action == "train" else evaluate)()
