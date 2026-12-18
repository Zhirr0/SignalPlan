"""Decision-level evaluation under link uncertainty and repeated measurements."""
import json
import numpy as np
from scipy.special import log_ndtr

from backend.link_model import probabilities, coverage_scores
from training import campus, radio_transfer, uv_transfer as uv


def moments(p, focus):
    """Mean and variance of utility under independent links.

    Good coverage implies non-dead coverage, so the indicators at a
    receiver are positively correlated. Different receivers are modeled
    independently. The model is an approximation, not a confidence bound.
    """
    n = len(p)
    good, live = p[:,:,0], p[:,:,1]
    a = .5/n + .3*focus[:,None]/focus.sum()
    b = .2/n
    var = (a*a*good*(1-good) + b*b*live*(1-live) + 2*a*b*good*(1-live)).sum(0)
    return coverage_scores(p,focus),var


def winner_probability(mean, var):
    # Integrate the product of competitors' CDFs against each site's
    # own score density. No synthetic training data or random labels.
    nodes, weights = np.polynomial.hermite.hermgauss(48)
    sd = np.sqrt(np.maximum(var,1e-15))
    values = mean[:,None]+np.sqrt(2)*sd[:,None]*nodes
    z = (values[:,:,None]-mean)/sd
    idx = np.arange(len(mean))
    z[idx,:,idx] = np.inf
    return np.exp(log_ndtr(z).sum(2)) @ weights / np.sqrt(np.pi)


def focus_masks(s):
    scaled = s.points/s.size if s.size is not None else (
        (s.points-s.points.min(0))/np.maximum(np.ptp(s.points,axis=0),1e-6))
    zones = np.minimum((3*scaled).astype(int),2) @ [1,3]
    for z in [-1,*np.unique(zones)]:
        yield int(z), np.ones(len(zones),bool) if z==-1 else zones==z


def compare(data, surveys):
    train = {key:(points,x,campus.measured(levels)) for key,(points,x,levels) in data.items()
             if key[1]==0}
    rows = []
    models = {}
    for s in surveys:
        if s.day==0:
            continue
        day,phone = s.day,s.phone
        scene = int(s.site[-1]) if s.day else None
        if scene not in models:
            models[scene] = [uv.fit(train,scene,p) for p in uv.PHONES]
        models_here = models[scene]
        x = s.x.copy()
        x[:,:,5:] = 0
        baseline = probabilities(x,np.mean(models_here,axis=0))
        devices = [probabilities(x,w) for w in models_here]
        truth = campus.measured(s.levels)
        for zone,focus in focus_masks(s):
            actual = coverage_scores(truth,focus)
            winners = np.flatnonzero(actual>=actual.max()-1e-6)
            mean,var = moments(baseline,focus)
            mixture = np.mean([winner_probability(*moments(p,focus)) for p in devices],axis=0)
            picks = {"geometry":int(mean.argmax()),
                     "probability":int(winner_probability(mean,var).argmax()),
                     "mixture":int(mixture.argmax())}
            rows.append(dict(site=s.site,day=day,phone=phone,zone=zone,
                             winners=winners.tolist(),measured_pick=int(actual.argmax()),picks=picks,
                             gaps={k:float(actual.max()-actual[i]) for k,i in picks.items()}))
    return rows


def repeats(rows):
    out = {}
    for label,match in [
        ("same_phone_other_day",lambda a,b:a["phone"]==b["phone"] and a["day"]!=b["day"]),
        ("other_phone_same_day",lambda a,b:a["phone"]!=b["phone"] and a["day"]==b["day"])]:
        pairs = [(a,b) for a in rows for b in rows if a["day"] and a["site"]==b["site"]
                 and a["zone"]==b["zone"] and match(a,b)]
        out[label] = dict(cases=len(pairs),
                          hits=sum(a["measured_pick"] in b["winners"] for a,b in pairs),
                          intersect=sum(bool(set(a["winners"])&set(b["winners"])) for a,b in pairs))
    return out


def main():
    data = uv.load(raw_levels=True)
    rows = compare(data,radio_transfer.load(data))
    summary = {}
    for source,n in [("campus",38),("uv",156),("kau",14),("all",208)]:
        group = [r for r in rows if source=="all" or r["site"].startswith(source+"/")]
        if len(group)!=n:
            raise ValueError("Missing cases")
        summary[source] = {k:sum(r["picks"][k] in r["winners"] for r in group)
                           for k in rows[0]["picks"]}
        print(source,n,summary[source])
    repeat = repeats(rows)
    print(repeat)
    path = campus.ROOT/"logs/winner-probability.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(summary=summary,repeat=repeat,rows=rows),indent=2))


if __name__=="__main__":
    main()
