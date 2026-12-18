"""Nested scenario selection and input ablation for measured placement."""
import json

import numpy as np

from backend.link_model import probabilities
from training.campus import ROOT
from training.link_placement import summarize
from training.uv_transfer import PHONES, assess, fit, load


RULES = ("mean_weights", "mean_predictions", "individual", "joint")


def candidates(train):
    if any(day != 0 for _,day,_ in train):
        raise ValueError("Only designated training data can be used for fitting")
    models = {p: fit(train,None,p) for p in PHONES}
    pooled = fit(train,None,None)
    average = np.mean(list(models.values()),axis=0)
    return dict(mean_weights=[average], mean_predictions=list(models.values()),
                individual=models, joint=[pooled])


def evaluate(weights, inputs, directions=True, obstruction=True):
    records = []
    for (scene,day,phone),(points,features,truth) in inputs.items():
        design = features.copy()
        if not directions:
            design[:,:,5:] = 0
        if not obstruction:
            design[:,:,3:5] = 0
        models = [weights[phone]] if isinstance(weights,dict) else weights
        predicted = np.mean([probabilities(design,w) for w in models],axis=0)
        for row in assess(points,predicted,truth):
            records.append(dict(scene=scene,day=day,phone=phone,**row))
    return records


def select(training):
    """One complete inner scene per fold, no access to outer test measurements."""
    results = {rule: [] for rule in RULES}
    for held in sorted({key[0] for key in training}):
        models = candidates({k:v for k,v in training.items() if k[0]!=held})
        validation = {k:v for k,v in training.items() if k[0]==held}
        for rule in RULES:
            results[rule].extend(evaluate(models[rule],validation))
    stats = {rule:summarize(rows) for rule,rows in results.items()}
    winner = max(RULES,key=lambda rule:(stats[rule]["accuracy"],-stats[rule]["mean_gap"]))
    return winner,stats


def validate(data):
    selected = {}
    results = {k:[] for k in ("nested","without_angles","distance_only","training_grid")}
    for held in (1,2,3):
        training = {k:v for k,v in data.items() if k[0]!=held and k[1]==0}
        rule,stats = select(training)
        selected[held] = dict(rule=rule,inner=stats)
        model = candidates(training)[rule]
        test = {k:v for k,v in data.items() if k[0]==held and k[1]!=0}
        other = {k:v for k,v in data.items() if k[0]==held and k[1]==0}
        results["nested"].extend(evaluate(model,test))
        results["without_angles"].extend(evaluate(model,test,directions=False))
        results["distance_only"].extend(evaluate(model,test,directions=False,obstruction=False))
        results["training_grid"].extend(evaluate(model,other))
    summary = {label:summarize(rows) for label,rows in results.items()}
    return dict(selected=selected,summary=summary,details=results)


if __name__ == "__main__":
    report = validate(load())
    print({k:v["rule"] for k,v in report["selected"].items()})
    print(report["summary"])
    path = ROOT/"logs/uv-nested.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,indent=2))
