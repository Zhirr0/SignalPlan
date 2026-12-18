"""Score legal sites using UVIndoorLoc fits at radio-adjusted thresholds."""
import json

import numpy as np
import torch

from backend.link_model import probabilities, RADIO_CHECKPOINT, RADIO_VERSION, radio_prediction
from training import campus, radio_transfer as radio, uv_transfer as uv
from training.link_placement import ensemble


def thresholds(band, power=20., gain=3.):
    return np.array([-67.,-80.])-radio.offset(band,power,gain)


def train(data, held, band, power=20., gain=3., planar=False):
    cut = thresholds(band,power,gain)
    samples = {}
    for (s,d,p),(points,x,levels) in data.items():
        if d or s==held:
            continue
        design = x.copy()
        if planar:
            design[:,:,5:] = 0.
        samples[s,d,p] = points,design,levels[:,:,None]>=cut
    return ensemble(samples,held)


def evaluate(data,surveys):
    records = []
    for site in sorted({s.site for s in surveys}):
        held = int(site[-1]) if site.startswith("uv/") else None
        test = [s for s in surveys if s.site==site and s.day!=0]
        bands = [test[0].band] if test[0].band else [2.4,5.]
        models = {k:[train(data,held,b,planar=k=="planar") for b in bands]
                  for k in ("adjusted","planar")}
        base = train(data,held,5.)
        for s in test:
            x = s.x.copy()
            x[:,:,5:] = 0
            pred = {key:np.mean([probabilities(x,w) for w in fits],axis=0)
                    for key,fits in models.items()}
            pred["slope"] = np.mean([probabilities(x,base,radio.offset(b)) for b in bands],axis=0)
            records.extend(radio.assess(s,pred))
    return records


def export(data):
    weights = np.array([[train(data,None,b,total,0.) for total in range(10,41)]
                        for b in (2.4,5.,6.)])
    RADIO_CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
    tmp = RADIO_CHECKPOINT.with_suffix(".tmp.pt")
    torch.save(dict(version=RADIO_VERSION,weights=torch.from_numpy(weights)),tmp)
    x = next(iter(data.values()))[1]
    np.testing.assert_allclose(radio_prediction(x,5.,20.,3.,tmp),
                               probabilities(x,train(data,None,5.)))
    tmp.replace(RADIO_CHECKPOINT)


if __name__ == "__main__":
    data = uv.load(raw_levels=True)
    rows = evaluate(data,radio.load(data))
    for source in ("uv","campus","kau","all"):
        group = [r for r in rows if source=="all" or r["site"].startswith(source+"/")]
        print(source,len(group),{k:sum(r['picks'][k] in r['winners'] for r in group)
                                for k in group[0]["picks"]})
    path = campus.ROOT/"logs/threshold-transfer.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows,indent=2))
    export(data)
