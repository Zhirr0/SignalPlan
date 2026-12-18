"""Measured, single-room relative placement experiment. Run prepare, then train."""
import argparse
import hashlib
import json
from itertools import product

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from backend.model import PlacementCNN, ROOT, VERSION
from backend.placement import CELLS, encode
from backend.survey import placement_scores
from training.train import loss

DATA = ROOT / "data"
OUT = DATA / "diagonal2"
TAG = VERSION + "-diagonal2-relative-v1"
MD5 = "e5c69b241b1a40d7c028df1249e928d8"


def measurements(name="diagonal2"):
    # Fixed TensorProto headers for this exact release only. Skip complex CSI.
    pos = bytes.fromhex("0a03706f7312260a240a2208021204120208032218")
    rssi = bytes.fromhex("0a04727373691299010a96010a93010801120c120208041202080212020804228001")
    manifest = json.loads((ROOT / "docs/dataset-manifest.json").read_text(encoding="utf-8-sig"))
    dataset = next(d for d in manifest["large_dataset_candidates"] if d["id"] == "espargos-0001")
    filename = f"espargos-0001-{name}.tfrecords"
    source = next(f for f in dataset["files"] if f["name"] == filename)
    count, remainder = divmod(source["bytes"], 30257)
    if remainder:
        raise ValueError("Unexpected record size")
    xyz = np.empty((count, 3))
    db = np.empty((count, 4, 8), dtype=np.float32)
    digest = hashlib.md5()
    with (DATA / filename).open("rb") as f:
        for i in range(len(xyz)):
            row = f.read(30257)
            if len(row) != 30257 or int.from_bytes(row[:8], "little") != 30241:
                raise ValueError(f"Unexpected record {i}")
            digest.update(row)
            xyz[i] = np.frombuffer(row, "<f8", 3, row.index(pos) + len(pos))
            db[i] = np.frombuffer(row, "<f4", 32, row.index(rssi) + len(rssi)).reshape(4, 8)
        if f.read(1) or digest.hexdigest() != source["checksum"]["value"]:
            raise ValueError(f"Unexpected {name} file")
    if not np.isfinite(xyz).all() or not np.isfinite(db).all():
        raise ValueError("Nonfinite observations")
    print("Positions", xyz.min(0), xyz.max(0), "RSSI range", db.min(), db.max())
    return xyz, np.median(db, axis=2)


def rectangle(low, high):
    a, b = low
    c, d = high
    return [[a, b], [c, b], [c, d], [a, d]]


def examples(tx, receivers, db, frequency, *, registered=False, shifts=None):
    points = np.vstack((tx, receivers))
    # Re-register the same survey on the 1 m grid without changing distances.
    if shifts is None:
        shifts = np.arange(4)*.5
    for rotation, dx, dy in product(range(4), shifts, shifts):
        xy = points.copy()
        for _ in range(rotation):
            xy = xy[:, ::-1] * [-1, 1]
        offset = [dx + .5, dy + .5] - xy.min(0)
        xy += offset
        boundary = rectangle(xy.min(0) - .45, xy.max(0) + .45)
        if xy.max() + .45 > 16:
            raise ValueError("Survey exceeds model grid")
        sites = xy[:-4]
        cells = sites.astype(int) @ [1, 16]
        near = np.linalg.norm(sites - CELLS[cells], axis=1) <= .36
        counts = np.bincount(cells[near], minlength=256)
        mask = counts >= 20
        if mask.sum() < 2:
            continue
        levels = np.stack([np.median(db[near & (cells == i)], axis=0)
                           for i in np.flatnonzero(mask)])
        if registered:
            centers = CELLS[mask] - offset
            for _ in range(rotation):
                centers = centers[:, ::-1] * [1, -1]
        for index in range(5):
            priority = []
            if index < 4:
                rx = xy[-4:][index]
                priority = rectangle(rx - .4, rx + .4)
            # Unknown power/gain encoded as zero after normalization.
            x, legal = encode(dict(boundary=boundary, walls=[], priority=priority,
                                   frequency=frequency, tx_power=10, gain=0))
            if (mask & ~legal).any() or not x[7].any():
                raise ValueError("Invalid registration")
            x[6] = mask.reshape(16, 16).repeat(2, 0).repeat(2, 1)
            y = np.zeros(256, dtype=np.float32)
            y[mask] = placement_scores(levels, index)
            if np.ptp(y[mask]) > 0:
                if registered:
                    yield x, y, mask, centers, index
                else:
                    yield x, y, mask, counts


def read():
    with np.load(OUT / "train.npz") as d:
        if str(d["version"]) != TAG or str(d["source"]) != MD5:
            raise ValueError("Incompatible survey")
        return tuple(torch.from_numpy(d[k]) for k in ("x", "target", "mask"))


def prepare():
    spec = (DATA / "research/large-source-metadata/espargos-0001-spec.json").read_bytes()
    if hashlib.md5(spec).hexdigest() != "b1b113ef5db710b6c0cf3731923a0d61":
        raise ValueError("Unexpected survey metadata")
    meta = json.loads(spec)
    rx = np.array([a["location"][:2] for a in meta["antennas"]])
    xyz, db = measurements()
    rows = list(examples(xyz[:, :2], rx, db, meta["frequency"]/1e9))
    x, y, m, counts = map(np.stack, zip(*rows))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "train.npz", x=x, target=y, mask=m, counts=counts,
                        source=MD5, version=TAG)
    inputs, targets, masks = read()
    with torch.inference_mode():
        value = loss(PlacementCNN(128)(inputs), targets, masks)
        if not torch.isfinite(value):
            raise ValueError("Invalid loss")
    print(len(xyz), "records,", len(x), "augmented cases, candidate range",
          m.sum(1).min(), m.sum(1).max(), "forward pass OK")


def train():
    torch.manual_seed(42)
    batches = DataLoader(TensorDataset(*read()), batch_size=8, shuffle=True)
    model = PlacementCNN(128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    path = ROOT / "checkpoints/diagonal2-128.pt"
    path.parent.mkdir(exist_ok=True)
    for epoch in range(1, 21):
        total = 0.
        for step, (x, y, mask) in enumerate(batches):
            optimizer.zero_grad()
            value = loss(model(x), y, mask)
            value.backward()
            optimizer.step()
            if epoch == 1 and step == 0:
                print("TRAINING STARTED", flush=True)
            total += value.item() * len(x)
        torch.save(dict(version=TAG, width=128, epoch=epoch, source=MD5,
                        state=model.state_dict()), path)
        print(epoch, "training loss", total / len(batches.dataset), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "train"])
    torch.set_num_threads(2)
    (prepare if parser.parse_args().action == "prepare" else train)()
