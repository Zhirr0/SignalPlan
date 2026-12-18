"""Fine-tune the measured signal network using candidate ranking loss."""
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F

from training.survey_field import (DATA, ROOT, SURVEYS, encode_positions, evaluate,
                                   examples, fit, measurements, network)

LIMIT = 12
NAME = "placement-v5"


def ranking_data(survey, rx, frequency):
    # Use different grid alignments within a metre. Validation retains the
    # original 320 cases per recording when reporting placement accuracy.
    tx, db = survey
    rows = examples(tx, rx.numpy().astype(float), db, frequency, registered=True,
                    shifts=np.arange(8)/8)
    coords, scores, priorities = [], [], []
    for _, y, mask, centers, priority in rows:
        coords.append(torch.tensor(centers.copy(), dtype=torch.float32))
        scores.append(torch.from_numpy(y[mask]))
        priorities.append(priority)
    pad = torch.nn.utils.rnn.pad_sequence
    xy = pad(coords, batch_first=True)
    targets = pad(scores, batch_first=True, padding_value=-1.)
    features = encode_positions(xy.flatten(0, 1), rx).reshape(*xy.shape[:2], -1)
    return features, targets, torch.tensor(priorities)


def objective(model, batch):
    features, targets, priority = batch
    valid = targets >= 0
    levels = model(features) * 10
    # Smooth pairwise comparisons let the placement loss update the signal network.
    comparisons = torch.sigmoid((levels[:, :, None] - levels[:, None, :]) / .45)
    ranks = (comparisons * valid[:, None, :, None]).sum(2) / valid.sum(1)[:, None, None]
    mean = ranks.mean(-1)
    options = torch.cat([ranks, mean.unsqueeze(-1)], -1)
    focus = options.gather(2, priority[:, None, None].expand(-1, mean.size(1), 1)).squeeze(2)
    score = .5*mean + .3*focus + .2*ranks.amin(-1)
    logits = (score / .04).masked_fill(~valid, -1e6)
    labels = (targets / .04).masked_fill(~valid, -1e6).softmax(1)
    return F.cross_entropy(logits, labels)


def refine(model, batches, epochs, validation=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00025)
    history = []
    for epoch in range(epochs + 1):
        if validation is not None:
            with torch.no_grad():
                history.append(objective(model, validation).item())
        if epoch == epochs:
            break
        orders = [torch.randperm(len(batch[0])).split(64) for batch in batches]
        for step in range(max(map(len, orders))):
            optimizer.zero_grad()
            for batch, order in zip(batches, orders):
                if step >= len(order):
                    continue
                i = order[step]
                loss = objective(model, tuple(field[i] for field in batch))
                (loss / len(batches)).backward()
            optimizer.step()
    return history


def main():
    torch.set_num_threads(2)
    spec = (DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes()
    if hashlib.md5(spec).hexdigest() != "b1b113ef5db710b6c0cf3731923a0d61":
        raise ValueError("Unexpected metadata")
    meta = json.loads(spec)
    rx = torch.tensor([a["location"][:2] for a in meta["antennas"]], dtype=torch.float32)
    frequency = meta["frequency"]/1e9
    surveys, batches = {}, {}
    for name in SURVEYS:
        xyz, db = measurements(name)
        surveys[name] = xyz[:, :2], db
        batches[name] = ranking_data(surveys[name], rx, frequency)
        print(name, len(xyz), "records,", len(batches[name][0]), "ranking cases")

    # Tune in both directions within each training pair. Keep the third
    # recording outside both optimization and epoch selection.
    curves = {}
    for source in SURVEYS:
        base = fit([surveys[source]], rx)
        for target in SURVEYS:
            if source == target:
                continue
            model = network()
            model.load_state_dict(base.state_dict())
            curves[source, target] = refine(model, [batches[source]], LIMIT, batches[target])

    def train(names):
        histories = [curves[a,b] for a in names for b in names if a != b]
        epochs = int(np.mean(histories, axis=0).argmin())
        model = fit([surveys[n] for n in names], rx)
        refine(model, [batches[n] for n in names], epochs)
        return model.eval(), epochs

    folds = {}
    for held in SURVEYS:
        model, epochs = train([n for n in SURVEYS if n != held])
        folds[held] = evaluate(model, surveys[held], rx, frequency)
        folds[held]["ranking_epochs"] = epochs
        print(held, folds[held])
    model, epochs = train(SURVEYS)
    records = sum(len(data[0]) for data in surveys.values())
    path = ROOT / "checkpoints" / (NAME + ".pt")
    torch.save(dict(version=NAME, state=model.state_dict(), receivers=rx, surveys=SURVEYS,
                    records=records, ranking_epochs=epochs), path)
    network().load_state_dict(torch.load(path, weights_only=True)["state"])
    hits = sum(row["exact"] for row in folds.values())
    total = sum(row["cases"] for row in folds.values())
    accuracy = hits / total
    report = dict(held_out_surveys=folds, records=records, signal_epochs=16,
                  ranking_epochs=epochs, exact=hits, cases=total, accuracy=accuracy,
                  passed=accuracy >= .75, goal_met=accuracy >= .80)
    (ROOT / "logs" / (NAME + ".json")).write_text(json.dumps(report, indent=2))
    print(f"Finished: {accuracy:.1%} ({hits}/{total}), 16 signal epochs + {epochs} ranking epochs")


if __name__ == "__main__":
    main()
