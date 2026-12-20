"""Run inference against the original private survey inputs, never saved predictions."""
import base64
import hashlib
import io
import json

import numpy as np
import torch

from .mixture import CHECKSUM, WEIGHTS, coverage

BOOK = WEIGHTS.parents[1] / "data/mixture_v10/SignalPlan-Mixture-v10.ipynb"


def evaluate(model):
    cells = json.loads(BOOK.read_text(encoding="utf8"))["cells"]
    # Read only literal data chunks, without executing notebook code.
    chunks = ["".join(c["source"]).split('"""')[1] for c in cells[2:-4]]
    payload = base64.b64decode("".join(chunks))
    if hashlib.sha256(payload).hexdigest() != CHECKSUM:
        raise ValueError("V10 survey data checksum mismatch")
    rows = []
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        for i, block in enumerate(json.loads(str(data["meta"]))):
            if not block["test"]:
                continue
            site = block["site"]
            features = data[f"x{i}"]
            shape = features.shape[:2]
            context = data.get(f"ctx{i}", np.zeros((*shape, 5)))
            extra = data.get(f"excess{i}", np.zeros(shape))
            x = torch.tensor(np.concatenate([features, context, extra[..., None]], -1),
                             dtype=torch.float32)
            masks = torch.tensor(data[f"m{i}"], dtype=torch.float32)
            picks, _ = model.decide(x, masks, site.startswith("campus/"), held_out=site)
            levels = data[f"y{i}"]
            targets = torch.tensor(levels[..., None] >= [-67., -80.], dtype=torch.float64)
            truth = coverage(targets, masks.double()).numpy()
            for zone, pick, values in zip(block["zones"], picks, truth, strict=True):
                winners = np.flatnonzero(values >= values.max()-1e-6).tolist()
                rows.append(dict(site=site, block=i, zone=zone, pick=pick,
                                 winners=winners, correct=pick in winners))
    if len(rows) != 208 or {r["site"] for r in rows} != set(model.folds):
        raise ValueError("Incomplete V10 evaluation")
    return rows


def summary(rows):
    totals = {}
    for key in ("campus", "uv", "kau", "total"):
        group = [r for r in rows if key == "total" or r["site"].startswith(key+"/")]
        totals[key] = dict(hits=sum(r["correct"] for r in group), cases=len(group))
    return totals
