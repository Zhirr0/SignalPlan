"""Offline research routes, deliberately separate from the editor server."""
import time
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from typing import Literal
from .main import Plan, receivers
from .placement import CELLS, encode, rank, allowed
from .simulation import feature_rows, baseline, score, inside
from .survey import survey_scores
from .link_model import (rank_sites, planar_prediction, planar_design, radio_prediction,
                         coverage_scores, load_weights)

app = FastAPI()
predictor = None

class SurveyRequest(BaseModel):
    plan: Plan
    priority_receiver: int | None = Field(default=None, ge=1, le=4)
    samples: list[tuple[float, float, float, float, float, float]] = Field(
        min_length=2, max_length=120000)


class Calibration(BaseModel):
    points: list[tuple[float,float]] = Field(min_length=1,max_length=2048)
    levels: list[list[float]] = Field(min_length=1,max_length=2048)


class LinkRequest(BaseModel):
    sites: list[tuple[float,float,float,float]] = Field(min_length=2,max_length=256)
    receivers: list[tuple[float,float,float,float]] = Field(min_length=1,max_length=2048)
    obstruction: list[list[Literal[0,1,2]]] = Field(min_length=1,max_length=2048)
    priority: list[bool] | None = None
    calibration: Calibration | None = None


@app.post("/experimental/rank-sites")
def rank_link_sites(request: LinkRequest):
    """Rank supplied legal sites in the same coordinate system as the receivers."""
    try:
        results = rank_sites(**request.model_dump())
    except FileNotFoundError as error:
        raise HTTPException(503,"Train the experimental link model first") from error
    except ValueError as error:
        raise HTTPException(422,str(error)) from error
    source = "Experimental calibrated survey" if request.calibration else "Experimental UVIndoorLoc geometry model"
    return {"source":source,"results":results}


@app.post("/experimental/plan")
def rank_floor_plan(request: Plan, radio: bool = False):
    started = time.perf_counter()
    plan = request.model_dump()
    valid = allowed(plan)
    if not valid.any():
        raise HTTPException(422,"No available router sites")
    points, indoor = receivers(plan,32)
    points = points[indoor]
    priority = inside(points,plan["priority"]) if plan["priority"] else np.ones(len(points),bool)
    walls = [(*wall.a,*wall.b) for wall in request.walls]
    try:
        if radio:
            design = planar_design(CELLS[valid],points,walls)
            pred = radio_prediction(design,request.frequency,request.tx_power,request.gain)
        else:
            pred = planar_prediction(CELLS[valid],points,walls,load_weights())
    except FileNotFoundError as error:
        module = "threshold_transfer" if radio else "link_placement"
        raise HTTPException(503,f"Run python -m training.{module} first") from error
    scores = np.zeros(len(CELLS))
    scores[valid] = coverage_scores(pred,priority)
    return {"results":[{"router":CELLS[i].tolist(),"cell":i} for i in rank(scores,valid)],
            "source":"Experimental radio model" if radio else "Experimental geometry model",
            "candidates":int(valid.sum()),
            "seconds":round(time.perf_counter()-started,3)}


@app.post("/survey")
def recommend_survey(request: SurveyRequest):
    started = time.perf_counter()
    rows = np.asarray(request.samples)
    xy = rows[:, :2]
    if (not np.isfinite(rows).all() or (xy < 0).any() or (xy >= 16).any()
            or (rows[:, 2:] >= 0).any() or (rows[:, 2:] < -130).any()):
        raise HTTPException(422, "Check coordinates and use four valid negative RSSI readings per row.")
    cells = xy.astype(int) @ [1, 16]
    valid = allowed(request.plan.model_dump())
    if not valid[cells].all() or (np.linalg.norm(xy - CELLS[cells], axis=1) > .36).any():
        raise HTTPException(422, "Use available router sites within 36 cm of a grid cell centre.")
    sites, counts = np.unique(cells, return_counts=True)
    if len(sites) < 2 or counts.min() < 2:
        raise HTTPException(422, "Measure at least two sites with repeated readings at each.")
    priority = request.priority_receiver - 1 if request.priority_receiver else 4
    readings = [rows[cells == i, 2:] for i in sites]
    scores = np.zeros(len(CELLS))
    scores[sites] = survey_scores(readings, priority)
    measured = np.zeros(len(CELLS), dtype=bool)
    measured[sites] = True
    return {"results": [{"router": CELLS[i].tolist(), "cell": i} for i in rank(scores, measured)],
            "source": "Measured survey", "candidates": len(sites),
            "seconds": round(time.perf_counter() - started, 3)}


@app.post("/recommend")
@app.post("/optimize")
def recommend(request:Plan, http_request:Request):
    started=time.perf_counter()
    plan=request.model_dump()
    valid=allowed(plan)
    if not valid.any():raise HTTPException(422,"No available installation cells. Adjust the exclusions or walls.")
    ai=http_request.url.path=="/recommend"
    source="Physics search"
    if ai:
        source="Placement CNN"
        if predictor is None:raise HTTPException(503,"No trained placement checkpoint available")
        x,_=encode(plan)
        with torch.inference_mode():
            scores=predictor(torch.from_numpy(x[None]))[0].numpy()
        if not np.isfinite(scores).all():raise HTTPException(503,"Invalid model scores")
    else:
        pts,indoor=receivers(plan,request.size)
        scores=np.zeros(256)
        for i in np.flatnonzero(valid):
            values=baseline(feature_rows(plan,CELLS[i],pts))
            scores[i]=score(values,indoor,pts,plan)["score"]
    return {"results":[{"router":CELLS[i].tolist(),"cell":i} for i in rank(scores,valid)],
            "source":source,"candidates":int(valid.sum()),
            "seconds":round(time.perf_counter()-started,3)}
