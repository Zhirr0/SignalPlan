"""Optimistic diagnostic for selecting among all trained radio settings.

Even the selector allowed to see every test label must pick the same
setting for repeated phones/days or radio groups of the same layout.
"""
import json
from collections import defaultdict
import numpy as np

from backend.link_model import coverage_scores, probabilities
from training import campus, radio_transfer, threshold_transfer, uv_transfer as uv
from training.winner_probability import focus_masks


def all_predictions(x, table):
    for models in table:
        anchor = probabilities(x,models[13])
        band = [anchor]
        for seq,update in ((models[:13][::-1],np.minimum),(models[14:],np.maximum)):
            current = anchor
            for weights in seq:
                current = update(current,probabilities(x,weights))
                band.append(current)
        for i in [*range(13,0,-1),0,*range(14,31)]:
            yield band[i]


def reachable(scores):
    """All sites on the upper envelope of any interpolated score interval.

    For candidate i and each rival j, solve score_i(t) >= score_j(t)
    simultaneously on 0 <= t <= 1. Include all ties conservatively.
    """
    difference = scores[:,:,:,None]-scores[:,:,None,:]
    left = difference[:,:-1]+1e-12
    slope = np.diff(difference,axis=1)
    boundary = np.divide(-left,slope,out=np.zeros_like(left),where=slope!=0)
    lower = np.where(slope>0,boundary,0.).max(axis=-1)
    upper = np.where(slope<0,boundary,1.).min(axis=-1)
    invalid = ((slope==0)&(left<0)).any(axis=-1)
    return ((lower<=upper)&~invalid).any(axis=(0,1))


def counts(groups, n):
    total = unrestricted = per_layout = per_site = 0
    sites = defaultdict(lambda:np.zeros(n,dtype=int))
    for (site,zone),examples in groups.items():
        picks = examples[0][0]
        if any(not np.array_equal(picks,p) for p,_ in examples):
            raise ValueError("Repeated geometry yielded different predictions")
        correct = np.stack([np.isin(picks,winners) for _,winners in examples])
        total += len(examples)
        unrestricted += int(correct.any(1).sum())
        per_layout += int(correct.sum(0).max())
        sites[site] += correct.sum(0)
    per_site = sum(int(v.max()) for v in sites.values())
    return dict(cases=total,per_record=unrestricted,per_layout=per_layout,per_site=per_site,
                single_setting=int(sum(sites.values()).max()))


def audit():
    data = uv.load(raw_levels=True)
    models = {}
    groups = defaultdict(list)
    possible = {}
    cache = {}
    for s in radio_transfer.load(data):
        if s.day==0:
            continue
        held = int(s.site[-1]) if s.day else None
        if held not in models:
            models[held] = np.array([[threshold_transfer.train(data,held,b,total,0.)
                                      for total in range(10,41)] for b in (2.4,5.,6.)])
        x = s.x.copy()
        x[:,:,5:] = 0
        masks = list(focus_masks(s))
        if s.site not in cache:
            scores = np.array([[coverage_scores(p,f) for _,f in masks]
                               for p in all_predictions(x,models[held])])
            picks = scores.argmax(-1)
            for i,(zone,_) in enumerate(masks):
                possible[s.site,zone] = reachable(scores[:,i].reshape(3,31,-1))
            cache[s.site] = x,masks,picks
        prior,old_masks,picks = cache[s.site]
        np.testing.assert_array_equal(x,prior)
        for i,(zone,focus) in enumerate(masks):
            np.testing.assert_array_equal(focus,old_masks[i][1])
            actual = coverage_scores(campus.measured(s.levels),focus)
            winners = np.flatnonzero(actual>=actual.max()-1e-6)
            groups[s.site,zone].append((picks[:,i],winners))
    report = {}
    for name in ["uv","campus","kau","all"]:
        subset = {k:v for k,v in groups.items() if name=="all" or k[0].startswith(name+"/")}
        report[name] = counts(subset,93)
        report[name]["fractional_per_layout"] = sum(
            max(sum(i in winners for _,winners in examples) for i in np.flatnonzero(possible[key]))
            for key,examples in subset.items())
        print(name,report[name])
    if report["all"]["cases"]!=208 or len(groups)!=71:
        raise ValueError("Unexpected decision set")
    path = campus.ROOT/"logs/radio-ceiling.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    audit()
