"""Optional local calibration. Separate from the drawing-only benchmark."""
import json
import numpy as np

from backend.link_model import coverage_scores, probabilities
from backend.calibration import blend
from training import campus, radio_transfer, uv_transfer as uv
from training.link_placement import ensemble
from training.winner_probability import focus_masks


def sample(points, budget, start=None):
    """Farthest-first receiver selection without access to any signal values."""
    if budget>=len(points):
        return np.arange(len(points))
    selected = [int(np.argmin(np.linalg.norm(points-points.mean(0),axis=1))) if start is None else start]
    distance = np.full(len(points),np.inf)
    while len(selected)<budget:
        d = np.sum((points-points[selected[-1]])**2,axis=1)
        distance = np.minimum(distance,d)
        distance[selected] = -1
        selected.append(int(distance.argmax()))
    return np.array(selected)


def calibrated(points, geometry, reference, levels, reference_prior):
    """Predict threshold probabilities on a target grid from prior scans."""
    dist = np.linalg.norm(points[:,None]-reference,axis=2)
    bandwidth = np.clip(np.median(dist.min(1))*1.5,.5,3.)
    logits = -.5*(dist/bandwidth)**2
    weights = np.exp(logits-logits.max(1,keepdims=True))
    weights /= weights.sum(1,keepdims=True)
    observed = campus.measured(levels).astype(float)
    def interpolate(values):
        return (weights@values.reshape(len(reference),-1)).reshape(geometry.shape)
    local = interpolate(observed)
    corrected = np.clip(geometry+interpolate(observed-reference_prior),0,1)
    corrected[:,:,1] = np.maximum(corrected[:,:,0],corrected[:,:,1])
    # Mix with the floor-plan estimate only where data are distant.
    trust = np.exp(-.5*(dist.min(1)/1.5)**2)[:,None,None]
    blended = trust*local+(1-trust)*geometry
    # Smooth the signal transition at both thresholds to mitigate small
    # receiver offsets, retaining nondetections as zero coverage.
    soft = 1/(1+np.exp(-(levels[:,:,None]+[67.,80.])/3.))
    return dict(local=local,residual=corrected,blend=blended,soft=interpolate(soft),
                anchored=blend(points,geometry,reference,levels))


def inputs():
    raw = uv.load(raw_levels=True)
    train = {key:(points,x,campus.measured(levels)) for key,(points,x,levels) in raw.items()
             if key[1]==0}
    models = {i:ensemble(train,i) for i in (1,2,3,None)}
    rooms = {r.name:r for r in campus.load()}
    for s in radio_transfer.load(raw):
        if s.day==0:
            continue
        held = int(s.site[-1]) if s.day else None
        def prior(x):
            features = x.copy()
            features[:,:,5:] = 0
            return probabilities(features,models[held])
        baseline = prior(s.x)
        if s.day:
            pts,x,levels = raw[held,0,s.phone]
            if set(map(tuple,pts)) & set(map(tuple,s.points)):
                raise ValueError("UV locations overlap")
            reference = pts,levels,prior(x)
        elif s.site.startswith("campus/"):
            r = rooms[s.site.split("/")[1]]
            np.testing.assert_array_equal(s.points,r.points)
            reference = r.points,r.early,baseline
            # All calibration records excluded from evaluation.
            s.levels = r.late
        else:
            # Neither KAU radio group provides independent repeats.
            reference = None
        yield s,baseline,reference


def campus_sample(s,pts,budget,seed=None,random_subset=False):
    # Reserve the point nearest each zone centre before sampling,
    # so even small zones retain at least one target receiver.
    eligible = np.ones(len(pts),bool)
    for zone,mask in focus_masks(s):
        if zone>=0:
            indices = np.flatnonzero(mask)
            centre = pts[mask].mean(0)
            eligible[indices[np.linalg.norm(pts[mask]-centre,axis=1).argmin()]] = False
    ids = np.flatnonzero(eligible)
    if seed is None:
        return ids[sample(pts[ids],budget)]
    rng = np.random.default_rng(seed)
    if random_subset:
        return rng.choice(ids,budget,replace=False)
    return ids[sample(pts[ids],budget,int(rng.integers(len(ids))))]


def evaluate(s,baseline,reference,budget,disjoint=False):
    methods = dict(geometry=baseline)
    keep = np.ones(len(s.points),bool)
    if reference is None:
        used = 0
        methods.update(dict.fromkeys(["local","residual","blend","soft","anchored"],baseline))
    else:
        pts,levels,prior = reference
        if disjoint and s.site.startswith("campus/"):
            chosen = campus_sample(s,pts,budget)
        else:
            chosen = sample(pts,budget)
        used = len(chosen)
        if disjoint:
            seen = set(map(tuple,pts[chosen]))
            keep = np.array([tuple(p) not in seen for p in s.points])
            if not keep.any():
                raise ValueError("No independent receiver locations left")
        methods.update(calibrated(s.points,baseline,pts[chosen],levels[chosen],prior[chosen]))
    for zone,focus in focus_masks(s):
        if not focus[keep].any():
            raise ValueError("Missing evaluation zone")
        actual = coverage_scores(campus.measured(s.levels[keep]),focus[keep])
        winners = np.flatnonzero(actual>=actual.max()-1e-6).tolist()
        picks = {k:int(coverage_scores(v[keep],focus[keep]).argmax()) for k,v in methods.items()}
        yield dict(site=s.site,day=s.day,phone=s.phone,zone=zone,points=used,
                   candidates=len(actual),test_points=int(keep.sum()),picks=picks,winners=winners,
                   gap={k:float(actual.max()-actual[i]) for k,i in picks.items()})


def summarize(rows):
    return {k:sum(r["picks"][k] in r["winners"] for r in rows) for k in rows[0]["picks"]}


def main():
    datasets = list(inputs())
    report = {}
    for budget in (8,24,64,256,512,2048):
        rows = [row for args in datasets for row in evaluate(*args,budget)]
        stats = {}
        for source,n in (("uv",156),("campus",38),("kau",14),("all",208)):
            group = [r for r in rows if source=="all" or r["site"].startswith(source+"/")]
            if len(group)!=n:
                raise ValueError("Incomplete evaluation")
            stats[source] = summarize(group)
        report[budget] = dict(summary=stats,rows=rows)
        held = None
        if budget < 2048:
            independent = [row for args in datasets for row in evaluate(*args,budget,disjoint=True)]
            if len(independent)!=len(rows):
                raise ValueError("Different number of spatial cases")
            held = summarize(independent)
            report[budget].update(disjoint=held,disjoint_rows=independent)
        print(budget,stats["all"]["anchored"],"spatial holdout",held)
    path = campus.ROOT/"logs/local-calibration.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
