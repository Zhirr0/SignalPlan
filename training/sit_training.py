"""Train on both SIT occupancy groups together. Evaluate on other rooms only."""
import json
import numpy as np
from training import sit_transfer, tree_transfer as t


def main():
    data = list(t.blocks(t.uv.load(raw_levels=True)))
    extra = [t.Block("sit",True,False,t.features(ap,p,d,2.4),y,[],2.4)
             for _,ap,p,d,y in sit_transfer.load()]
    rows = []
    for site in sorted({b.name for b in data if b.test and b.band==2.4}):
        train,test = t.split(data,site)
        pools = dict(control=train,augmented=train+extra,
                     band=[b for b in train if b.band==2.4],
                     band_augmented=[b for b in train if b.band==2.4]+extra)
        for b in test:
            pred = {k:t.predict(t.fit_links(pool),b.features) for k,pool in pools.items()}
            for zone,mask in b.masks:
                truth = t.coverage_scores(t.campus.measured(b.levels),mask)
                picks = {k:int(t.coverage_scores(v,mask).argmax()) for k,v in pred.items()}
                rows.append(dict(site=site,zone=zone,picks=picks,
                                 winners=np.flatnonzero(truth>=truth.max()-1e-6).tolist(),
                                 gaps={k:float(truth.max()-truth[i]) for k,i in picks.items()}))
    if len(rows)!=38:
        raise ValueError("Incomplete CampusRSSI evaluation")
    for k in rows[0]["picks"]:
        print(k,sum(r["picks"][k] in r["winners"] for r in rows),
              np.mean([r["gaps"][k] for r in rows]))
    (t.campus.ROOT/"logs/sit-training.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
