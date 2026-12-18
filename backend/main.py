import time
from contextlib import asynccontextmanager
from typing import Literal
import numpy as np
import torch
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field,model_validator
from .model import load_predictor
from .survey import survey_scores
from .link_model import (rank_sites, planar_prediction, planar_design, radio_prediction,
                         coverage_scores, load_weights)
from .placement import CELLS,encode,rank,allowed
from .simulation import feature_rows,baseline,grid,feasible,score,inside

torch.set_num_threads(2)
predictor=None
class Wall(BaseModel):
    a:tuple[float,float]; b:tuple[float,float]
    material:Literal["concrete","brick","glass","wood"]="brick"
    thickness:float=Field(default=.15,ge=.02,le=1)
class Plan(BaseModel):
    width:float=Field(gt=1,le=16);height:float=Field(gt=1,le=16)
    boundary:list[tuple[float,float]]=Field(min_length=3,max_length=50)
    walls:list[Wall]=Field(max_length=100)
    router:tuple[float,float]|None=None
    excluded:list[list[tuple[float,float]]]=Field(default_factory=list,max_length=32)
    frequency:Literal[2.4,5.,6.]=5.
    tx_power:float=Field(default=20,ge=10,le=30)
    gain:float=Field(default=3,ge=0,le=10)
    priority:list[tuple[float,float]]=Field(default_factory=list,max_length=30)
    size:int=Field(default=32,ge=8,le=64)
    method:Literal["physics"]="physics"
    @model_validator(mode="after")
    def validate_geometry(self):
        pts=self.boundary+[v for poly in self.excluded for v in poly]+([self.router] if self.router else [])+self.priority+[p for w in self.walls for p in [w.a,w.b]]
        if any(not np.isfinite([x,y]).all() or x<0 or y<0 or x>self.width or y>self.height for x,y in pts):
            raise ValueError("Coordinates must be finite and within floor-plan dimensions")
        polygon=np.array(self.boundary)
        area=abs(np.dot(polygon[:,0],np.roll(polygon[:,1],1))-np.dot(polygon[:,1],np.roll(polygon[:,0],1)))/2
        if area<1:raise ValueError("Indoor area must be at least one square metre")
        if self.priority and len(self.priority)<3:raise ValueError("Priority area needs at least 3 points")
        if any(np.linalg.norm(np.array(w.a)-w.b)<.01 for w in self.walls):raise ValueError("Wall endpoints must differ")
        if any(not 3<=len(poly)<=30 for poly in self.excluded):raise ValueError("Invalid exclusion polygon")
        return self

@asynccontextmanager
async def lifespan(app):
    global predictor
    try:
        predictor=load_predictor()
    except Exception:
        import logging
        logging.exception("Placement checkpoint could not be loaded")
        predictor=None
    yield
app=FastAPI(title="SignalPlan",lifespan=lifespan)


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


@app.get("/health")
def health():
    return {"status":"ready","model_ready":predictor is not None,"task":"direct_placement",
            "parameters":sum(p.numel() for p in predictor.parameters()) if predictor is not None else 0}

def receivers(plan,size):
    pts,mask=grid(plan,size)
    if not mask.any():raise HTTPException(422,"No indoor receiver cells")
    return pts,mask

@app.post("/predict")
def predict(request:Plan):
    plan=request.model_dump()
    if not request.router or not feasible(plan,request.router):
        raise HTTPException(422,"Place the router indoors, clear of walls")
    pts,mask=receivers(plan,request.size)
    values=baseline(feature_rows(plan,request.router,pts))
    return {"map":[round(float(v),2) if m else None for v,m in zip(values,mask)],
            "size":request.size,"stats":score(values,mask,pts,plan),"source":"Physics estimate"}

from fastapi import Request

@app.post("/recommend")
@app.post("/optimize")
def recommend(request:Plan, http_request:Request):
    started=time.perf_counter()
    plan=request.model_dump()
    x,valid=encode(plan)
    if not valid.any():raise HTTPException(422,"No available installation cells. Adjust the exclusions or walls.")
    ai=http_request.url.path=="/recommend"
    if ai:
        if predictor is None:raise HTTPException(503,"No trained placement checkpoint available")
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
            "source":"Placement CNN" if ai else "Physics search","candidates":int(valid.sum()),
            "seconds":round(time.perf_counter()-started,3)}
