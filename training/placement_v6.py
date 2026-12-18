"""Direct placement training with layout and recording splits."""
import argparse
import copy
import json
import numpy as np
import torch
from torch.nn import functional as F

from backend.model import ROOT, SPATIAL_VERSION, SpatialPlacement, load_predictor
from training.data import home, cases
from training.diagonal2 import DATA, examples, measurements
from training.survey_field import SURVEYS

SEED = 206
LOG = ROOT / "logs/placement-v6"
WEIGHTS = ROOT / "checkpoints/placement-v6.pt"
PRETRAIN = 24
ADAPT = 20


def status(message):
    print(message, flush=True)
    LOG.with_suffix(".txt").write_text(message + "\n")


def pack(rows):
    x, y, mask = (torch.from_numpy(np.stack(col)) for col in zip(*rows))
    if not mask.any(1).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid placement cases")
    return x, y, mask


def simulated(rng, count, seen):
    rows = []
    for _ in range(count):
        plan = home(rng)
        while json.dumps(plan) in seen:
            plan = home(rng)
        seen.add(json.dumps(plan))
        for x, mask, y, *_ in cases(rng, plan, 12):
            if mask.any() and np.ptp(y[mask]) > 0:
                rows.append((x, y, mask))
    return pack(rows)


def measured():
    meta = json.loads((DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    rx = np.array([a["location"][:2] for a in meta["antennas"]])
    training, testing = {}, {}
    for name in SURVEYS:
        status(f"Preparing measured placements from {name}")
        xyz, db = measurements(name)
        args = xyz[:, :2], rx, db, meta["frequency"]/1e9
        training[name] = pack(row[:3] for row in examples(*args, shifts=np.arange(8)/8))
        testing[name] = pack(row[:3] for row in examples(*args))
    return training, testing


def update(net, optimizer, data):
    net.train()
    for ids in torch.randperm(len(data[0])).split(48):
        x, y, mask = (part[ids] for part in data)
        logits = net(x).masked_fill(~mask, -1e6)
        quality = y.masked_fill(~mask, -1e6)
        winners = (quality >= quality.amax(1, keepdim=True) - 1e-6).float()
        labels = .6 * winners / winners.sum(1, keepdim=True) + .4 * (quality / .03).softmax(1)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()


@torch.inference_mode()
def score(net, data):
    net.eval()
    x, y, mask = data
    logits = torch.cat([net(chunk) for chunk in x.split(64)])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    chosen = logits.masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
    gap = y.masked_fill(~mask, -torch.inf).amax(1) - y.gather(1, chosen).flatten()
    hits = int((gap <= 1e-6).sum())
    return dict(exact=hits, cases=len(x), accuracy=hits/len(x), mean_gap=gap.mean().item())


def pretrain():
    rng = np.random.default_rng(206)
    seen = set()
    status("Generating 400 simulated training layouts and 80 validation/test layouts")
    train, validation, test = [simulated(rng, count, seen) for count in (400, 40, 40)]
    net = SpatialPlacement()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, PRETRAIN)
    best = (-1, -float("inf"))
    for epoch in range(1, PRETRAIN+1):
        update(net, optimizer, train)
        schedule.step()
        result = score(net, validation)
        key = result["exact"], -result["mean_gap"]
        if key > best:
            best = key
            selected = copy.deepcopy(net), epoch
        status(f"Simulated training epoch {epoch}/{PRETRAIN} | validation {result['accuracy']:.1%}")
    return *selected, test


def adapt(base, training, names, epochs, validation=None):
    torch.manual_seed(SEED)
    net = copy.deepcopy(base)
    data = tuple(torch.cat(col) for col in zip(*(training[n] for n in names)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00012)
    history = []
    for epoch in range(epochs + 1):
        if validation:
            history.append({n: score(net, data_set) for n, data_set in validation.items()})
        if epoch < epochs:
            status(f"Measured training on {', '.join(names)} | epoch {epoch+1}/{epochs}")
            update(net, optimizer, data)
    return net, history


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    training, testing = measured()
    base, initial_epoch, simulated_test = pretrain()
    curves = {}
    for source in SURVEYS:
        validation = {n: v for n, v in testing.items() if n != source}
        _, curves[source] = adapt(base, training, [source], ADAPT, validation)

    def selected_fit(names):
        # Only the training surveys participate in selecting the epoch.
        def quality(epoch):
            rows = [curves[a][epoch][b] for a in names for b in names if a != b]
            return sum(r["exact"] for r in rows), -sum(r["mean_gap"] for r in rows)
        epochs = max(range(1, ADAPT + 1), key=quality)
        net, _ = adapt(base, training, names, epochs)
        return net, epochs

    folds = {}
    for held in SURVEYS:
        net, epochs = selected_fit([n for n in SURVEYS if n != held])
        folds[held] = dict(score(net, testing[held]), epochs=epochs)
    net, epochs = selected_fit(SURVEYS)
    torch.save(dict(version=SPATIAL_VERSION, epoch=initial_epoch+epochs, state=net.state_dict(),
                    surveys=SURVEYS, measured_epochs=epochs, seed=SEED), WEIGHTS)
    restored = load_predictor(WEIGHTS)
    total = sum(r["cases"] for r in folds.values())
    hits = sum(r["exact"] for r in folds.values())
    report = dict(seed=SEED, accuracy=hits/total, exact=hits, cases=total, passed=hits/total >= .75,
                  goal_met=hits/total >= .80, held_out_surveys=folds, measured_epochs=epochs,
                  simulated_epoch=initial_epoch, simulated_test=score(restored, simulated_test))
    LOG.with_suffix(".json").write_text(json.dumps(report, indent=2))
    status(f"Finished | Measured accuracy {hits/total:.1%} | {hits}/{total} | "
           f"Pass mark 75% | Goal 80% | Measured epochs {epochs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    SEED = parser.parse_args().seed
    if SEED != 206:
        LOG = LOG.with_name(f"placement-v6-{SEED}")
        WEIGHTS = WEIGHTS.with_name(f"placement-v6-{SEED}.pt")
    main()
