"""Can the downloaded ESPARGOS measurements validate the editor objective?"""
import json
import numpy as np

from backend.link_model import coverage_scores
from backend.placement import CELLS, allowed
from training.diagonal2 import DATA, ROOT, examples, measurements, rectangle
from training.survey_field import SURVEYS
from training.input_ceiling import bound


def audit(xy,levels,receivers,frequency):
    # Reconstruct legal cells from the pre-mask rectangle and retain the
    # independent evidence mask from the original experiment.
    groups = []
    windows = {}
    by_layout = []
    for x,y,mask,centres,priority in examples(xy,receivers,levels,frequency,registered=True):
        if priority==0:
            # Same transformation as training.diagonal2.examples. Infer
            # orientation by comparing mapped coordinates to cell centres.
            for turn in range(4):
                rotation = np.linalg.matrix_power(np.array([[0,1],[-1,0]]),turn)
                translation = CELLS[mask][0] - centres[0]@rotation
                if np.allclose(centres@rotation+translation,CELLS[mask]):
                    break
            else:
                raise ValueError("Registration mismatch")
            all_points = np.vstack((xy,receivers))@rotation+translation
            boundary = rectangle(all_points.min(0)-.45,all_points.max(0)+.45)
            valid = allowed(dict(boundary=boundary,walls=[]))
            if np.any(mask & ~valid):
                raise ValueError("Measured point outside reconstructed plan")
            for centre in centres:
                key = tuple(centre.round(7))
                if key not in windows:
                    local = np.sum((xy-centre)**2,axis=1)<=.36**2
                    if local.sum()<20:
                        raise ValueError("Grid window lacks observations")
                    windows[key] = np.median(levels[local],axis=0)
            links = np.stack([windows[tuple(c.round(7))] for c in centres],axis=1)
            by_layout.append(dict(legal=int(valid.sum()),supported=int(mask.sum()),
                                  full=bool(np.array_equal(valid,mask)),distinct=0,unique=0))
        if priority==4:
            focus = np.ones(len(receivers),bool)
        else:
            focus = np.arange(len(receivers))==priority
        score = coverage_scores(links[:,:,None]>=[-67.,-80.],focus)
        by_layout[-1]["distinct"] += int(np.ptp(score)>1e-6)
        by_layout[-1]["unique"] += int(np.sum(score>=score.max()-1e-6)==1)
        groups.append(((x.tobytes(),mask.tobytes()),mask & (y.max(where=mask,initial=-np.inf)-y<=1e-6)))
    summary = dict(samples=len(xy),layouts=len(by_layout),decisions=len(groups),
                   median_range=[float(np.min(list(windows.values()))),float(np.max(list(windows.values())))],
                   available=sum(v["supported"] for v in by_layout),legal=sum(v["legal"] for v in by_layout),
                   full=sum(v["full"] for v in by_layout),
                   informative=sum(v["distinct"] for v in by_layout),
                   unique=sum(v["unique"] for v in by_layout))
    return summary,groups


def main():
    spec = json.loads((DATA/"research/large-source-metadata/espargos-0001-spec.json").read_bytes())
    receivers = np.array([a["location"][:2] for a in spec["antennas"]])
    grouped = []
    report = {}
    for name in [*SURVEYS,"randomwalk1"]:
        xyz,levels = measurements(name)
        report[name],cases = audit(xyz[:,:2],levels,receivers,spec["frequency"]/1e9)
        print(name,report[name])
        grouped.extend(cases)
    report["expanded_relative_bound"] = bound(grouped)
    print(report["expanded_relative_bound"])
    path = ROOT/"logs/espargos-coverage.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
