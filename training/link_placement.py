"""Fit the phone ensemble, export its weights, and test geographic transfer."""
import json
import numpy as np
import torch

from backend.link_model import CHECKPOINT, VERSION, design_matrix, load_weights, probabilities
from training import campus
from training.uv_transfer import PHONES, assess, fit, load


def ensemble(data, held):
    return np.mean([fit(data,held,phone) for phone in PHONES],axis=0)


def summarize(rows):
    unique = [r for r in rows if len(r["winners"]) == 1]
    hits = sum(r["pick"] in r["winners"] for r in rows)
    return dict(hits=hits, cases=len(rows), accuracy=hits/len(rows),
                unique_hits=sum(r["pick"] in r["winners"] for r in unique),
                unique_cases=len(unique),mean_gap=float(np.mean([r["gap"] for r in rows])))


def evaluate(data):
    groups = {"official": [], "center": [], "other_points": []}
    for scene in (1,2,3):
        weights = ensemble(data,scene)
        for phone in PHONES:
            for day in (0,1,2):
                points,x,y = data[scene,day,phone]
                pred = probabilities(x,weights)
                label = "official" if day else "other_points"
                for row in assess(points,pred,y):
                    groups[label].append(dict(scene=scene,phone=phone,day=day,**row))
                if day:
                    center = -np.mean(x[:,:,2]**2,axis=0)
                    baseline = np.broadcast_to(center[None,:,None],pred.shape)
                    groups["center"].extend(assess(points,baseline,y))
    return groups


def independent_rooms(weights):
    # No receiver or transmitter headings are provided in CampusRSSI.
    # Use zero cosine projections, and estimate obstruction from wall counts.
    results = []
    for room in campus.load():
        points = np.column_stack([room.points,np.zeros((len(room.points),2))])
        sites = np.column_stack([room.ap,np.zeros((len(room.ap),2))])
        crossings = campus.features(room.points,room.ap,campus.WALLS[room.name])[:,:,1]
        x = design_matrix(sites,points,crossings.clip(max=2))
        x[:,:,5:] = 0
        rows = campus.benchmark(room,probabilities(x,weights),campus.measured(room.levels))
        results.extend(dict(room=room.name,**row) for row in rows)
    return results


def main():
    data = load()
    groups = evaluate(data)
    weights = ensemble(data,None)
    CHECKPOINT.parent.mkdir(exist_ok=True)
    temporary = CHECKPOINT.with_suffix(".tmp.pt")
    torch.save(dict(version=VERSION,weights=torch.from_numpy(weights)),temporary)
    np.testing.assert_array_equal(load_weights(temporary),weights)
    temporary.replace(CHECKPOINT)
    groups["campus"] = independent_rooms(load_weights())
    summary = {label:summarize(rows) for label,rows in groups.items()}
    for day in (1,2):
        summary[f"day{day}"] = summarize([r for r in groups["official"] if r["day"]==day])
    print(summary)
    output = campus.ROOT/"logs/link-placement.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(dict(summary=summary,details=groups),indent=2))


if __name__ == "__main__":
    main()
