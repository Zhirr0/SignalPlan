"""Estimate a signal distribution from other rooms, then score router sites."""
import json
import numpy as np
from scipy.special import ndtr

from training.campus import ROOT, WALLS, benchmark, features, load, measured


def links(points, sites, size, walls):
    """Compute geometry using only the room and the endpoints of each link."""
    basic = features(points, sites, walls)
    log_distance, crossings = basic.transpose(2, 0, 1)
    length = np.expm1(log_distance)
    diff = np.abs(points[:, None] - sites)
    # Endpoint-dependent terms model boundaries and directionality. Avoid
    # placing any source ID, AP ID, or measured RSSI in the predictor.
    edge = np.minimum(points, size - points).min(1)[:, None]
    ap_edge = np.minimum(sites, size - sites).min(1)[None, :]
    wall_density = sum(np.hypot(u-x,v-y) for x,y,u,v in walls)/np.prod(size)
    design = [
        np.ones_like(length), log_distance, length, crossings, crossings > 0,
        np.log1p(crossings), crossings * log_distance,
        log_distance * wall_density, (diff[:,:,0] - diff[:,:,1])/(1+length),
        np.exp(-edge), np.exp(-ap_edge), np.exp(-edge)*log_distance,
        np.exp(-ap_edge)*log_distance,
    ]
    return np.stack(np.broadcast_arrays(*design), axis=-1)


def fit(rooms, penalty=0.01):
    # Give each room the same contribution and estimate dB scatter on the
    # training rooms. Ridge stabilization matters with few independent rooms.
    gram, rhs = 0., 0.
    batches = []
    for room in rooms:
        x = links(room.points,room.ap,room.size,WALLS[room.name])
        x = x.reshape(-1,x.shape[-1])
        y = room.levels.ravel()
        gram += x.T @ x / len(y)
        rhs += x.T @ y / len(y)
        batches.append((x,y))
    regularizer = np.eye(len(rhs)) * penalty
    regularizer[0,0] = 0.
    weights = np.linalg.solve(gram + regularizer,rhs)
    sigma = np.sqrt(np.mean([np.mean((x@weights-y)**2) for x,y in batches]))
    return weights,sigma


def predict(model, points, sites, size, walls):
    weights,sigma = model
    mean = links(points,sites,size,walls) @ weights
    probabilities = ndtr((mean[:,:,None] + [67.,80.])/sigma)
    return mean, probabilities


def main():
    rooms = load()
    results = {}
    for held in rooms:
        model = fit([r for r in rooms if r.name != held.name])
        mean, predicted = predict(model,held.points,held.ap,held.size,WALLS[held.name])
        rows = benchmark(held,predicted,measured(held.levels))
        result = dict(hits=sum(r["pick"] in r["winners"] for r in rows),cases=len(rows),
                      mean_gap=float(np.mean([r["gap"] for r in rows])),
                      mae_db=float(np.mean(np.abs(mean-held.levels))))
        print(held.name,result)
        results[held.name] = dict(**result,decisions=rows)
    output = ROOT / "logs/coverage-transfer.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
