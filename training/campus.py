"""Cross-room placement check on CampusRSSI, commit ebec1ee0c5662d95f37d073101cedbd82b57f568."""
import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/research/campus-rssi.zip"
SHA = "351042aa6c43b53c51f0dab73f2e29960941ace0a293bb693ca554885fb6210d"

# Approximate wall centre lines traced in source metres from floor-plan.png.
# Pillars and movable furniture omitted. The coordinates use the source y-axis.
WALLS = {
    "free": [],
    "low": [(4.2,0,4.2,4.4),(4.2,5.6,4.2,9.9)],
    "medium": [(0,8.4,8.4,8.4),(1.35,6.5,1.35,8.4),(2.7,3,2.7,7.7),
               (0,5.7,1.35,5.7),(1.35,3,1.35,5.7),(0,3,1.35,3),
               (2.7,5.7,8.4,5.7),(5.2,3,5.2,5.7),(3.5,3,5.2,3),
               (6,3,7.2,3),(7.2,3,8.4,4.5),(8.4,4.5,8.4,5.7),
               (8.4,6.5,8.4,8.5),(8.4,9.2,8.4,9.9)],
    "high": [(8.4,0,8.4,12),(0,6.3,8.4,6.3),(2.4,3.4,2.4,6.3),
             (5.2,3.4,5.2,6.3),(0,3.4,1.4,3.4),(2.4,3.4,4.4,3.4),
             (5.2,3.4,7.4,3.4),(0,2,1.5,2),(2.4,2,3.7,2),(4.7,2,6,2),
             (2.4,0,2.4,2),(4.7,0,4.7,2),(7,0,7,2)]
}


@dataclass
class Room:
    name: str
    size: np.ndarray
    ap: np.ndarray
    points: np.ndarray
    levels: np.ndarray
    early: np.ndarray
    late: np.ndarray
    excluded: int


def load():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected CampusRSSI archive")
    rooms = []
    with zipfile.ZipFile(ARCHIVE) as source:
        for path in sorted(source.namelist()):
            if not path.endswith("nodeloc_ss.csv"):
                continue
            name, dims = path.split("/")[1].split("Obs_")
            size = np.array(dims.split("x"), float)
            ap = np.loadtxt(source.open(path.replace("nodeloc_ss", "aploc")), delimiter=",")
            with source.open(path) as stream:
                columns = stream.readline().decode().strip().split(",")
                assert columns[6:] == [f"AP{i}" for i in range(len(ap))]
                rows = np.loadtxt(stream, delimiter=",")
            valid = ((rows[:, 4:6] >= 0) & (rows[:, 4:6] <= size)).all(1)
            rows = rows[valid]
            if not np.isfinite(rows).all() or (rows[:,6:] >= 0).any():
                raise ValueError("Invalid reading")
            points, inverse = np.unique(rows[:,4:6], axis=0, return_inverse=True)
            groups = np.split(inverse.argsort(kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
            if min(map(len, groups)) < 2:
                raise ValueError("Repeated measurements needed")
            levels, early, late = [np.stack([np.median(rows[part(g), 6:], axis=0) for g in groups])
                                   for part in (lambda g:g, lambda g:g[:len(g)//2], lambda g:g[len(g)//2:])]
            rooms.append(Room(name, size, ap, points, levels, early, late, int((~valid).sum())))
    return rooms


def features(points, ap, walls):
    # Distances and intersections for every receiver/transmitter link.
    delta = points[:,None,:] - ap
    distance = np.linalg.norm(delta, axis=-1)
    count = np.zeros_like(distance)
    for x,y,u,v in walls:
        denominator = delta[:,:,0]*(v-y) - delta[:,:,1]*(u-x)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x-ap[:,0])*(v-y) - (y-ap[:,1])*(u-x))/denominator
            s = ((x-ap[:,0])*delta[:,:,1] - (y-ap[:,1])*delta[:,:,0])/denominator
        count += (t>0) & (t<1) & (s>=0) & (s<1)
    return np.stack([np.log1p(distance), count.clip(max=4)], axis=-1)


def fit(rooms):
    # Empirical probability of meeting each SignalPlan threshold, smoothed
    # over log distance and wall count, with equal total weight per room.
    bins = np.arange(0, 4.21, .05)
    grid = np.stack(np.meshgrid(bins, np.arange(5)), axis=-1)
    totals = np.zeros((*grid.shape[:2],3))
    for room in rooms:
        x = features(room.points, room.ap, WALLS[room.name])
        idx = (x[:,:,1].astype(int), np.rint(x[:,:,0]/.05).astype(int))
        for k, values in enumerate([room.levels>=-67, room.levels>=-80, np.ones_like(room.levels)]):
            np.add.at(totals[:,:,k], idx, values / room.levels.size)
    offset = (grid[:,:,None,None,:] - grid) / [.14, .65]
    weights = np.exp(-.5 * (offset**2).sum(-1))
    sums = np.einsum("ijkl,klm->ijm", weights, totals)
    return sums[:,:,:2] / sums[:,:,2:]


def probabilities(model, x):
    return model[x[:,:,1].astype(int), np.rint(x[:,:,0]/.05).astype(int)]


def measured(levels):
    return np.stack([levels>=-67, levels>=-80], axis=-1)


def spatial_estimate(room, prior):
    """Cross-fit a correction on spatial blocks, with no readings from the predicted block."""
    blocks = np.floor(room.points / 1.5).astype(int)
    folds = (blocks[:,0] + 2*blocks[:,1]) % 5
    estimate = np.zeros_like(prior)
    direct = np.zeros_like(prior)
    for fold in range(5):
        train = folds != fold
        test = ~train
        if not test.any():
            continue
        # Estimate deviations in threshold probability rather than averaging
        # RSSI before thresholding, which can smooth away small dead zones.
        residual = measured(room.early[train]) - prior[train]
        distance = np.linalg.norm(room.points[test,None] - room.points[train], axis=2)
        weights = np.exp(-.5*(distance/.8)**2)
        weights /= weights.sum(1,keepdims=True)
        estimate[test] = prior[test] + np.einsum("ij,jkl->ikl",weights,residual)
        direct[test] = np.einsum("ij,jkl->ikl",weights,measured(room.early[train]))
    return np.clip(estimate,0,1), direct, folds


def utilities(values, priority):
    whole = values.mean(0)
    return .5*whole[:,0] + .3*values[priority,:,0].mean(0) + .2*whole[:,1]


def benchmark(room, predictions, target, subset=None):
    zones = np.minimum((3*room.points/room.size).astype(int),2) @ [1,3]
    if subset is not None:
        zones, predictions, target = zones[subset], predictions[subset], target[subset]
    results = []
    for zone in [-1, *np.unique(zones)]:
        focus = np.ones(len(zones),bool) if zone == -1 else zones == zone
        truth = utilities(target, focus)
        pick = int(utilities(predictions, focus).argmax())
        results.append(dict(zone=int(zone), pick=pick, winners=np.flatnonzero(
            truth >= truth.max()-1e-6).tolist(), gap=float(truth.max()-truth[pick])))
    return results


def main():
    rooms = load()
    report = {}
    for room in rooms:
        model = fit([r for r in rooms if r.name != room.name])
        pred = probabilities(model, features(room.points, room.ap, WALLS[room.name]))
        target = measured(room.levels)
        center = -np.linalg.norm(room.points.mean(0)-room.ap, axis=1)
        corrected, direct, folds = spatial_estimate(room,pred)
        # A decision for a single fold excludes that entire fold from the fit.
        # Pooling the five predicted maps first is a weaker diagnostic because
        # training locations for one prediction become test sites in another.
        spatial_tests = []
        for k in range(5):
            for row in benchmark(room,direct,measured(room.late),folds == k):
                spatial_tests.append(dict(row,fold=k))
        checks = dict(unseen=benchmark(room,pred,target),
                      center=benchmark(room,np.broadcast_to(center[None,:,None],pred.shape),target),
                      blocked=benchmark(room,corrected,measured(room.late)),
                      spatial_kernel=benchmark(room,direct,measured(room.late)),
                      fixed_holdout=spatial_tests,
                      repeat=benchmark(room,measured(room.early),measured(room.late)))
        print(room.name, len(room.points), len(room.ap), room.excluded,
              {k: (sum(s["gap"]<=1e-6 for s in rows),len(rows),
                   round(float(np.mean([s["gap"] for s in rows])),5)) for k,rows in checks.items()})
        report[room.name] = checks
    summary = {}
    for method in next(iter(report.values())):
        rows = [row for room in report.values() for row in room[method]]
        unique = [row for row in rows if len(row["winners"]) == 1]
        hits = sum(row["pick"] in row["winners"] for row in rows)
        summary[method] = dict(hits=hits, cases=len(rows), accuracy=hits/len(rows),
                               unique_hits=sum(row["pick"] in row["winners"] for row in unique),
                               unique_cases=len(unique))
    out = ROOT / "logs/campus-evaluation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary,rooms=report),indent=2))


if __name__ == "__main__":
    main()
