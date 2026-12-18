"""Can pooling all four real trajectories resolve the missing placement labels?"""
import json
import numpy as np
from scipy.spatial import cKDTree
from backend.placement import CELLS, allowed
from backend.link_model import coverage_scores
from training.diagonal2 import DATA, ROOT, rectangle
from training.survey_field import SURVEYS
from training import campus, campus_direct


def support(xy, levels, receivers, offset):
    origin = np.vstack((xy,receivers)).min(0)
    shift = np.array(offset)+.5-origin
    lo,hi = origin+shift,np.vstack((xy,receivers)).max(0)+shift
    mask = allowed(dict(boundary=rectangle(lo-.45,hi+.45),walls=[]))
    sites = CELLS[mask]-shift
    tree = cKDTree(xy)
    groups = tree.query_ball_point(sites,.36)
    supported = [g for g in groups if len(g)>=20]
    if not supported:
        raise ValueError("No supported candidates")
    medians = np.stack([np.median(levels[g],axis=0) for g in supported],axis=1)
    links = medians[:,:,None]>=[-67.,-80.]
    scores = np.stack([coverage_scores(links,m) for m in
                       [np.ones(len(receivers),bool),*np.eye(len(receivers),dtype=bool)]])
    winners = (scores>=scores.max(1,keepdims=True)-1e-6).sum(1)
    return dict(offset=offset,legal=len(sites),supported=len(supported),
                within_radius=sum(bool(g) for g in groups),
                farthest_nearest_m=float(tree.query(sites)[0].max()),
                saturated_sites=int(links[:,:,0].all(0).sum()),
                unique=int((winners==1).sum()),all_tied=int((winners==len(supported)).sum()))


def main():
    spec = json.loads((DATA/"research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    receivers = np.array([a["location"][:2] for a in spec["antennas"]])
    parts = []
    for name in [*SURVEYS,"randomwalk1"]:
        with np.load(DATA/(name+"-v6.npz")) as d:
            parts.append((d["xy"],d["db"]))
    xy,levels = map(np.concatenate,zip(*parts))
    if xy.shape!=(410732,2) or levels.shape!=(len(xy),4):
        raise ValueError("Check survey cache")
    # Half-cell registrations only. Repeat translations do not add observations.
    rows = [support(xy,levels,receivers,[i,j]) for i in (0,.5) for j in (0,.5)]
    rooms = {}
    for room in campus.load():
        cells = CELLS[allowed(campus_direct.plan_for(room))]
        d = cKDTree(room.ap).query(cells)[0]
        rooms[room.name] = dict(legal=len(cells),sites=len(room.ap),exact=int((d<1e-6).sum()),
                                within_radius=int((d<=.36).sum()))
    report = dict(samples=len(xy),pooled=rows,campus=rooms)
    print(report)
    (ROOT/"logs/grid-support.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
