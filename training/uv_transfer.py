"""UVIndoorLoc independent-scenario evaluation, DOI 10.5281/zenodo.20051265."""
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from training.campus import ROOT, measured
from backend.link_model import design_matrix, coverage_scores

SOURCE = ROOT / "data/research/uvindoor.zip"
DAYS = ("01_training.csv","02_test1.csv","02_test2.csv")
PHONES = ("POCO","GP10","S24U")


def observations(archive):
    """Keep each receiver location equally weighted despite unequal sample rates."""
    groups = defaultdict(list)
    for day, filename in enumerate(DAYS):
        with archive.open(filename) as stream:
            rows = csv.reader(io.TextIOWrapper(stream))
            header = next(rows)
            assert header[40:60] == [f"rssi_ap{i}" for i in range(1,21)]
            assert header[104:107] == ["location_id","scenario","smartphone"]
            for row in rows:
                groups[day,row[104],row[106]].append(row[40:60])
    result = {}
    for key, group in groups.items():
        values = np.array(group, dtype=float)
        # Nondetections count below both thresholds. Do not average the
        # publisher's -200 missing marker into physical signal estimates.
        result[key] = np.median(values, axis=0)
    return result


def load(*, raw_levels=False):
    if hashlib.md5(SOURCE.read_bytes()).hexdigest() != "eca19b57fcd7a974882a1c8f96a7f770":
        raise ValueError("Unexpected dataset")
    with zipfile.ZipFile(SOURCE) as archive:
        def records(name):
            with archive.open(name) as stream:
                return list(csv.reader(io.TextIOWrapper(stream)))[1:]
        aps = np.array(records("00_aps.csv"),float)
        locations = records("00_locations.csv")
        obstruction = {r[0]:np.array(r[1:],float) for r in records("raw/locations/nlos_level.csv")}
        levels = observations(archive)
    output = {}
    for scene in (1,2,3):
        sites = aps[aps[:,1]==scene]
        columns = sites[:,0].astype(int)-1
        for day in range(3):
            split = "test" if day else "training"
            rows = [r for r in locations if int(r[1])==scene and r[-1]==split]
            points = np.array([r[2:6] for r in rows],float)
            nlos = np.stack([obstruction[r[0]][columns] for r in rows])
            if not np.isin(nlos,[0,1,2]).all():
                raise ValueError("Missing obstruction label")
            design = design_matrix(sites[:,2:6],points,nlos)
            for phone in PHONES:
                # The release omits S24U's training trace for S03P020.
                available = [(day,r[0],phone) in levels for r in rows]
                if day and not all(available):
                    raise ValueError("Incomplete test trace")
                readings = np.stack([levels[day,r[0],phone][columns]
                                     for r,ok in zip(rows,available) if ok])
                targets = readings if raw_levels else measured(readings)
                output[scene,day,phone] = points[available,:2],design[available],targets
    return output


def fit(data,held,phone):
    # Ridge-regularized logistic models trained only on other scenarios'
    # designated training points. Test-day readings never enter the fit.
    batches = [v for (s,d,p),v in data.items() if s!=held and d==0 and (phone is None or p==phone)]
    x = np.concatenate([features.reshape(-1,features.shape[-1]) for _,features,_ in batches])
    y = np.concatenate([targets.reshape(-1,2) for _,_,targets in batches])
    def objective(params):
        w = params.reshape(x.shape[1],2)
        z = x@w
        loss = np.sum(np.logaddexp(0,z)-y*z) + .5*np.sum(w*w)
        return loss, (x.T@(expit(z)-y)+w).ravel()
    fit_result = minimize(objective, np.zeros(2*x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit_result.success:
        raise ValueError(fit_result.message)
    return fit_result.x.reshape(-1,2)


def assess(points, prediction, truth):
    scaled = (points-points.min(0))/np.maximum(np.ptp(points,axis=0),1e-6)
    zones = np.minimum((3*scaled).astype(int),2) @ [1,3]
    rows = []
    for zone in [-1,*np.unique(zones)]:
        priority = np.ones(len(points),bool) if zone==-1 else zones==zone
        actual = coverage_scores(truth,priority)
        winners = np.flatnonzero(actual >= actual.max()-1e-6)
        pick = int(coverage_scores(prediction,priority).argmax())
        rows.append(dict(zone=int(zone), pick=pick, winners=winners.tolist(),
                         hit=bool(pick in winners), gap=float(actual.max()-actual[pick])))
    return rows


def main():
    data = load()
    results = {}
    for scene in (1,2,3):
        for phone in PHONES:
            w = fit(data,scene,phone)
            for day in (1,2):
                points,x,y = data[scene,day,phone]
                probabilities = expit(x@w)
                probabilities[:,:,1] = np.maximum(probabilities[:,:,1],probabilities[:,:,0])
                results[f"{scene}-{phone}-{day}"] = assess(points,probabilities,y)
    for name in ["1","2","3",""]:
        rows = [r for key,values in results.items() if key.startswith(name) for r in values]
        unique = [r for r in rows if len(r["winners"])==1]
        print(name or "total",sum(r["hit"] for r in rows),len(rows),
              "unique",sum(r["hit"] for r in unique),len(unique),
              "mean gap",np.mean([r["gap"] for r in rows]))
    (ROOT/"logs/uv-transfer.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
