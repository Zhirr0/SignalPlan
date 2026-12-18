"""Radio-conditioned coverage from measured receiver medians only.

A single ordered-logit survival curve is trained across RSSI thresholds.
Frequency, conducted power and antenna gain enter as a link-budget offset.
Those offsets are assumptions, not learned causal effects.
"""
from dataclasses import dataclass
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from backend.link_model import coverage_scores, radio_offset as offset
from training import campus, kau_transfer as kau, uv_transfer as uv
from training.direct_transfer import design


@dataclass
class Survey:
    site: str
    band: float | None
    points: np.ndarray
    x: np.ndarray
    levels: np.ndarray
    day: int | None = None
    size: np.ndarray | None = None
    phone: str | None = None


def load(uv_data=None):
    surveys = []
    if uv_data is None:
        uv_data = uv.load(raw_levels=True)
    for (s,day,phone),(points,x,levels) in uv_data.items():
        surveys.append(Survey(f"uv/{s}",5.,points,x,levels,day,phone=phone))
    for room in campus.load():
        x = design(room.points,room.ap,campus.WALLS[room.name])
        surveys.append(Survey("campus/"+room.name,2.4,room.points,x,room.levels,size=room.size))
    points,rows = kau.read()
    scale = [8.125,9.34]
    sites = np.array(list(kau.SITES.values()))/scale
    x = design(points/scale,sites,np.array(list(kau.partitions()))/(scale*2))
    for group in (0,1):
        levels = np.array([[np.median(row.get((s,group),[-200])) for s in kau.SITES] for row in rows])
        surveys.append(Survey("kau/floor4",None,points/scale,x,levels))
    return surveys


def basis(x):
    # Only range and three obstruction categories enter the trained curve.
    return x[:,:,:5]


def training_data(surveys, held, band=None):
    return [s for s in surveys if s.site!=held and s.band is not None
            and (band is None or s.band==band) and s.day in (0,None)]


def fit(train):
    if not train or any(s.day not in (0,None) or s.band is None for s in train):
        raise ValueError("Expected only known-band training grids")
    cut = np.arange(-95.,-29.,2.5)
    # Include the two operating cutoffs at extra weight.
    cut = np.r_[cut,np.repeat([-67.,-80.],8)]
    counts = {s.site:sum(r.site==s.site for r in train) for s in train}
    xx,yy,weights = [],[],[]
    for s in train:
        features = basis(s.x).reshape(-1,5)
        thresholds = (offset(s.band)-cut-67)/10
        xx.append(np.column_stack([np.repeat(features,len(cut),axis=0),
                                   np.tile(thresholds,len(features))]))
        # A nondetection fails every threshold, never a physical -200 dBm.
        yy.append((s.levels.ravel()[:,None]>=cut).ravel())
        weights.append(np.full(yy[-1].shape,1/(counts[s.site]*len(yy[-1]))))
    x,y,weight = map(np.concatenate,(xx,yy,weights))
    def objective(w):
        logits = x@w
        loss = weight@ (np.logaddexp(0,logits)-y*logits) + .0005*(w@w)
        grad = x.T @ (weight*(expit(logits)-y))+.001*w
        return loss,grad
    result = minimize(objective,np.zeros(6),jac=True,method="L-BFGS-B",
                      bounds=[(None,None)]+[(None,0)]*4+[(.01,None)])
    if not result.success:
        raise ValueError(result.message)
    return result.x


def predict(x, w, frequency, tx_power=20., gain=3.):
    adjustment = (offset(frequency,tx_power,gain)+np.array([0.,13.]))/10
    return expit((basis(x)@w[:-1])[:,:,None]+adjustment*w[-1])


def assess(s, predictions):
    scaled = s.points/s.size if s.size is not None else (
        (s.points-s.points.min(0))/np.maximum(np.ptp(s.points,axis=0),1e-6))
    zones = np.minimum((3*scaled).astype(int),2) @ [1,3]
    truth = campus.measured(s.levels)
    for zone in [-1,*np.unique(zones)]:
        focus = np.ones(len(zones),bool) if zone==-1 else zones==zone
        scores = coverage_scores(truth,focus)
        winners = np.flatnonzero(scores>=scores.max()-1e-6).tolist()
        picks = {k:int(coverage_scores(v,focus).argmax()) for k,v in predictions.items()}
        yield dict(site=s.site,zone=int(zone),winners=winners,picks=picks,
                   gap={k:float(scores.max()-scores[i]) for k,i in picks.items()})


def evaluate(surveys):
    records = []
    for site in sorted({s.site for s in surveys}):
        test = [s for s in surveys if s.site==site and s.day!=0]
        pooled = fit(training_data(surveys,site))
        same = {band:fit(training_data(surveys,site,band)) for band in (2.4,5.)}
        for s in test:
            bands = [s.band] if s.band else [2.4,5.]
            # Unknown band is marginalized identically for both KAU groups.
            predictions = {key:np.mean([predict(s.x,model[b],b) for b in bands],axis=0)
                           for key,model in [("pooled",dict.fromkeys(bands,pooled)),("band",same)]}
            records.extend(assess(s,predictions))
    return records


if __name__ == "__main__":
    data = load()
    rows = evaluate(data)
    print("Source       Cases   Pooled    By band")
    for name,n in (("campus",38),("uv",156),("kau",14),("all",208)):
        group = [r for r in rows if name=="all" or r["site"].startswith(name+"/")]
        if len(group)!=n:
            raise ValueError("Incomplete test data")
        print(f"{name:10} {n:7}",*(f"{sum(r['picks'][k] in r['winners'] for r in group)/n:9.1%}"
                                   for k in ("pooled","band")))
    weights = fit(training_data(data,None))
    report = dict(rows=rows,weights=weights.tolist(),reference=dict(frequency=5,tx_power=20,gain=3))
    path = campus.ROOT/"logs/radio-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))
