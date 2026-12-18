"""Position-conditioned ESPARGOS signal model for the registered 0001 lab."""
import hashlib
import json

import numpy as np
import torch
from torch import nn

from training.diagonal2 import DATA, ROOT, examples, measurements, placement_scores
from training.survey_ranker import CHECKPOINT, metrics, patches, scorer

SURVEYS = ("diagonal2", "meanders_ns1", "diagonal1")
DEST = ROOT / "checkpoints/survey-field-v3.pt"


def network():
    return nn.Sequential(nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, 4))


def encode_positions(xy, rx):
    relative = xy - rx.mean(0)
    phase = relative[:, :, None] * xy.new_tensor([2., 4., 7.])
    distance = torch.linalg.vector_norm(xy[:, None] - rx, dim=2)
    return torch.cat([relative, distance, phase.sin().flatten(1), phase.cos().flatten(1)], 1)


def fit(surveys, rx):
    # Every observation is used once per epoch. Jitter the query uniformly
    # inside the same disk that defines the measurement median for a site.
    xy, db = [torch.tensor(np.concatenate(parts), dtype=torch.float32)
              for parts in zip(*surveys)]
    target = (db + 60) / 10
    torch.manual_seed(142)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 16)
    for epoch in range(16):
        for ids in torch.randperm(len(xy)).split(2048):
            angle = torch.rand(len(ids)) * (2*np.pi)
            delta = torch.stack([angle.cos(), angle.sin()], dim=1)
            sites = xy[ids] + delta * .36 * torch.rand(len(ids), 1).sqrt()
            prediction = model(encode_positions(sites, rx))
            loss = nn.functional.l1_loss(prediction, target[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def predict(model, centers, rx, priority):
    xy = torch.as_tensor(centers.copy(), dtype=torch.float32)
    levels = model(encode_positions(xy, rx)).numpy() * 10 - 60
    return placement_scores(levels, priority)


@torch.inference_mode()
def evaluate(model, survey, rx, frequency, compare=False, predictor=predict):
    tx, db = survey
    rows = examples(tx, rx.numpy().astype(float), db, frequency, registered=True)
    predictions, targets, masks = [], [], []
    inputs = []
    for x, target, mask, centers, priority in rows:
        if compare:
            inputs.append(x)
        values = np.zeros_like(target)
        values[mask] = predictor(model, centers, rx, priority)
        predictions.append(values)
        targets.append(target)
        masks.append(mask)
    scores, y, valid = [torch.from_numpy(np.stack(col)) for col in (predictions, targets, masks)]
    result = dict(records=len(tx), cases=len(y), **metrics(scores, y, valid))
    if compare:
        ck = torch.load(CHECKPOINT, weights_only=True)
        features, _, present = patches(torch.from_numpy(np.stack(inputs)), valid, ck["geometry"])
        old = scorer(features.size(-1)).eval()
        outputs = []
        for state in ck["states"]:
            old.load_state_dict(state)
            outputs.append(old(features).squeeze(-1))
        previous = torch.zeros_like(y)
        previous[valid] = torch.stack(outputs).mean(0)[present]
        result["previous"] = metrics(previous, y, valid)
    return result


def main():
    torch.set_num_threads(2)
    spec = (DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes()
    if hashlib.md5(spec).hexdigest() != "b1b113ef5db710b6c0cf3731923a0d61":
        raise ValueError("Unexpected survey metadata")
    meta = json.loads(spec)
    rx = torch.tensor([a["location"][:2] for a in meta["antennas"]], dtype=torch.float32)
    surveys = {}
    for name in SURVEYS:
        xyz, db = measurements(name)
        surveys[name] = (xyz[:, :2], db)
    results = {}
    for held, survey in surveys.items():
        model = fit([data for name, data in surveys.items() if name != held], rx)
        results[held] = evaluate(model, survey, rx, meta["frequency"]/1e9, held == "diagonal1")
        print(held, results[held], flush=True)
    total = sum(row["cases"] for row in results.values())
    hits = sum(row["exact"] for row in results.values())
    records = sum(row["records"] for row in results.values())
    report = dict(held_out_surveys=results, cases=total, exact=hits, accuracy=hits/total,
                  passed=hits/total >= .75, goal_met=hits/total >= .80, records=records)
    model = fit(list(surveys.values()), rx)
    checkpoint = dict(version="espargos-0001-field-v3", state=model.state_dict(),
                      receivers=rx, records=records, surveys=SURVEYS)
    torch.save(checkpoint, DEST)
    restored = network().eval()
    restored.load_state_dict(torch.load(DEST, weights_only=True)["state"])
    if not torch.isfinite(restored(encode_positions(rx, rx))).all():
        raise ValueError("Invalid checkpoint")
    (ROOT / "logs/survey-field-v3.json").write_text(json.dumps(report, indent=2))
    print("Final records", records, "cross-survey exact", hits, "/", total)


if __name__ == "__main__":
    main()
