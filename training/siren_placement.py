"""All-scan SIREN fit with measured signal and relative placement supervision."""
import sys
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from training import field_capacity as base
from training.spatial_models import CoordinateSiren, MODELS

LOG = base.ROOT / "logs/siren-placement.jsonl"
DEST = base.ROOT / "checkpoints/siren-placement-5m.pt"
WIDTH = MODELS["SIREN"]


def placement_cases(scans, rx, frequency):
    cases = []
    for xy, levels in scans:
        examples = base.field.examples(xy, rx.numpy().astype(float), levels, frequency, registered=True)
        for _, scores, mask, centres, priority in examples:
            values = scores[mask]
            winners = values >= values.max() - 1e-6
            cases.append((torch.tensor(centres.copy(), dtype=torch.float32),
                          torch.tensor(winners, dtype=torch.float32), priority))
    return cases


def placement_loss(predictions, cases):
    # Smooth pairwise ranks approximate backend.survey.placement_scores.
    losses = []
    sizes = [len(case[0]) for case in cases]
    for levels, (_, winners, priority) in zip(predictions.split(sizes), cases, strict=True):
        ranks = torch.sigmoid((levels[:, None] - levels[None, :]) / .1).mean(1)
        average = ranks.mean(1)
        focus = ranks[:, priority] if priority < 4 else average
        scores = .5 * average + .3 * focus + .2 * ranks.amin(1)
        losses.append(F.cross_entropy(scores / .12, winners / winners.sum()))
    return torch.stack(losses).mean()


def train_epoch(net, optimizer, x, y, cases, rx, rng):
    batches = torch.randperm(len(x), generator=rng).split(base.BATCH)
    groups = torch.randperm(len(cases), generator=rng).tensor_split(len(batches))
    seen = 0
    for ids, group in zip(batches, groups, strict=True):
        selected = [cases[i] for i in group.tolist()]
        centres = torch.cat([case[0] for case in selected])
        positions = base.field.encode_positions(centres, rx)
        outputs = net(torch.cat([x[ids], positions]))
        signal = F.l1_loss(outputs[:len(ids)], y[ids])
        ranking = placement_loss(outputs[len(ids):], selected)
        loss = signal + .1 * ranking
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        seen += len(ids)
    return seen


def run():
    torch.set_num_threads(4)
    LOG.parent.mkdir(exist_ok=True)
    if DEST.exists():
        raise FileExistsError(DEST)
    LOG.touch(exist_ok=False)
    state = dict(status="Running", pid=os.getpid(), records=0, epoch=0)

    def save(stage):
        state["stage"] = stage
        base.append_progress(state, LOG)

    try:
        save("Loading metadata")
        rx, frequency = base.metadata()
        scans = []
        for name in base.NAMES:
            save("Verifying " + name)
            xyz, db = base.field.measurements(name)
            scans.append((xyz[:, :2], db))
            state["records"] += len(db)
        save("Preparing placement labels")
        cases = placement_cases(scans, rx, frequency)
        if len(cases) != 1280 or state["records"] != 410732:
            raise ValueError("Incomplete ESPARGOS data")
        xy, db = [torch.tensor(np.concatenate(parts), dtype=torch.float32) for parts in zip(*scans)]
        x = base.field.encode_positions(xy, rx)
        y = (db + 60) / 10
        torch.manual_seed(base.SEED)
        rng = torch.Generator().manual_seed(base.SEED)
        net = CoordinateSiren(WIDTH)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, base.EPOCHS)
        for epoch in range(1, base.EPOCHS + 1):
            save(f"Training epoch {epoch} of {base.EPOCHS}")
            count = train_epoch(net, optimizer, x, y, cases, rx, rng)
            if count != state["records"]:
                raise RuntimeError("Missing measurements")
            schedule.step()
            state["epoch"] = epoch
        save("Checking checkpoint")
        temp = DEST.with_suffix(".tmp.pt")
        torch.save(dict(model="SIREN-placement", width=WIDTH, state=net.state_dict(),
                        receivers=rx, records=len(x), surveys=base.NAMES, epochs=base.EPOCHS), temp)
        restored = CoordinateSiren(WIDTH).eval()
        restored.load_state_dict(torch.load(temp, weights_only=True)["state"])
        with torch.no_grad():
            torch.testing.assert_close(restored(x[:64]), net.eval()(x[:64]))
        base.retry_permission_error(lambda: temp.rename(DEST))
        state["status"] = "Finished"
        save("Checkpoint verified")
    except BaseException as exc:
        state["status"] = "Failed"
        save(repr(exc))
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--status"]:
        state = base.read_progress(LOG, LOG)
        if state:
            print("SIREN placement  | ", state["status"])
            print(state["stage"])
            print(f"Records loaded   {state['records']:,} / 410,732")
            print(f"Epochs complete  {state['epoch']} / {base.EPOCHS}")
        else:
            print("Waiting for start")
    else:
        run()
