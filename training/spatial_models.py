"""Spatial mixture and published SIREN comparison on registered ESPARGOS scans."""
import json
import os
import sys

from training import field_capacity as baseline

LOG = baseline.ROOT / "logs/spatial-models.jsonl"
MODELS = {"Spatial mixture": 389, "SIREN": 1289}


def status():
    state = baseline.read_progress(LOG, LOG.with_suffix(".unused"))
    if not state:
        print("No spatial comparison recorded.")
        return
    print("ESPARGOS   /   SPATIAL MODELS")
    print(f"Status        {state['status']}")
    print(f"Stage         {state['stage']}")
    print(f"Epochs        {state['epochs']} of {10 * baseline.EPOCHS}")
    print(f"Records       {state['records']:,} of 410,732")
    print("Lab placement accuracy")
    for name, folds in state["scores"].items():
        hits = sum(r["exact"] for r in folds.values())
        cases = sum(r["cases"] for r in folds.values())
        score = f"{hits/cases:.1%} ({hits}/{cases})" if cases else "Pending"
        print(f"{name:18} {score:20} {len(folds)}/4 scans")
    if "error" in state:
        print(state["error"])


import torch
from torch import nn
from siren_pytorch import SirenNet


class LocalExpert(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.features = nn.Linear(18, width)
        self.gates = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, 4)

    def forward(self, x):
        hidden = nn.functional.silu(self.features(x))
        value, gate = self.gates(hidden).chunk(2, dim=1)
        return self.output(hidden + value * torch.sigmoid(gate))


class SpatialMixture(nn.Module):
    """Bilinear weights on a receiver-centred 4x4 lattice in metres."""
    def __init__(self, width):
        super().__init__()
        axis = torch.linspace(-1.5, 1.5, 4)
        self.register_buffer("centres", torch.cartesian_prod(axis, axis))
        self.experts = nn.ModuleList(LocalExpert(width) for _ in self.centres)
        self.path_loss = nn.Parameter(torch.ones(4))
        self.intercept = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        position = x[:, :2].clamp(-1.5, 1.5)
        distance = x[:, 2:6].clamp_min(.25)
        prediction = self.intercept - self.path_loss * torch.log10(distance)
        offset = position[:, None] - self.centres
        weights = (1 - offset.abs()).clamp_min(0).prod(-1)
        for i, expert in enumerate(self.experts):
            ids = torch.where(weights[:, i] > 0)[0]
            if ids.numel():
                correction = expert(x[ids]) * weights[ids, i, None]
                prediction = prediction.index_add(0, ids, correction)
        return prediction


class CoordinateSiren(SirenNet):
    def __init__(self, width):
        super().__init__(dim_in=2, dim_hidden=width, dim_out=4, num_layers=4)

    def forward(self, x):
        return super().forward(x[:, :2] / 2)


ARCH = {"Spatial mixture": SpatialMixture, "SIREN": CoordinateSiren}


def run():
    torch.set_num_threads(6)
    previous = baseline.read_progress()
    if previous["status"] != "Finished":
        raise RuntimeError("Expected completed baseline results")
    scores = {"Small baseline": previous["models"]["64"]["folds"],
              "Wide baseline": previous["models"]["2224"]["folds"],
              **{name: {} for name in MODELS}}
    state = dict(status="Running", pid=os.getpid(), epochs=0, records=0, scores=scores)
    LOG.parent.mkdir(exist_ok=True)
    LOG.touch(exist_ok=False)

    def save(stage):
        state["stage"] = stage
        baseline.append_progress(state, LOG)

    try:
        save("Reading metadata")
        rx, freq = baseline.metadata()
        scans = {}
        for name in baseline.NAMES:
            save("Verifying " + name)
            xyz, levels = baseline.field.measurements(name)
            scans[name] = xyz[:, :2], levels
            state["records"] += len(levels)
        if state["records"] != 410732:
            raise ValueError("Incomplete scans")
        for held in (*baseline.NAMES, None):
            train = [v for k, v in scans.items() if k != held]
            for name, width in MODELS.items():
                stage = name + " / " + ("hold out " + held if held else "all scans")
                save(stage)

                def progress(epoch, mae):
                    state["epochs"] += 1
                    state["train_mae_db"] = mae
                    save(f"{stage} / epoch {epoch} of {baseline.EPOCHS}")

                rate = .0001 if name == "SIREN" else .001
                net = baseline.fit(train, rx, width, progress, model_factory=ARCH[name],
                                   learning_rate=rate)
                if held:
                    result = baseline.field.evaluate(net, scans[held], rx, freq)
                    result["mae_db"] = baseline.error(net, scans[held], rx)
                    if result["cases"] != 320:
                        raise ValueError("Unexpected case count")
                    scores[name][held] = result
                    save(stage + " scored")
                else:
                    filename = name.lower().replace(" ", "-") + "-5m.pt"
                    dest = baseline.ROOT / "checkpoints" / filename
                    with dest.open("xb") as stream:
                        torch.save(dict(model=name, width=width, state=net.state_dict(),
                                        receivers=rx, records=state["records"]), stream)
                    restored = ARCH[name](width).eval()
                    restored.load_state_dict(torch.load(dest, weights_only=True)["state"])
                    x = baseline.field.encode_positions(rx, rx)
                    torch.testing.assert_close(restored(x), net(x))
        state["status"] = "Finished"
        save("Both checkpoints verified")
    except BaseException as exc:
        state.update(status="Failed", error=repr(exc))
        save(state["stage"])
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--status"]:
        status()
    else:
        run()
