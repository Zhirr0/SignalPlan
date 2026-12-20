import time
from contextlib import asynccontextmanager
from typing import Literal
import numpy as np
import torch
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field,model_validator
from .benchmark import evaluate, summary, BOOK
from .mixture import PlacementV10, WEIGHTS as MIXTURE_DIR
from .placement import CELLS,rank,allowed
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
        predictor=PlacementV10() if MIXTURE_DIR.exists() else None
    except Exception:
        import logging
        logging.exception("Placement checkpoint could not be loaded")
        predictor=None
    yield
app=FastAPI(title="SignalPlan",lifespan=lifespan)


@app.get("/health")
def health():
    return {"status":"ready","model_ready":predictor is not None,"task":"direct_placement",
            "model":"Spatial Mixture V10" if isinstance(predictor,PlacementV10) else None,
            "benchmark_ready":predictor is not None and BOOK.is_file(),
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

@app.post("/benchmark")
def benchmark():
    if predictor is None or not BOOK.is_file():
        raise HTTPException(503, "V10 checkpoints and local survey notebook required")
    return {"protocol": "V10 held-out development surveys", "scores": summary(evaluate(predictor))}


@app.post("/recommend")
def recommend(request: Plan):
    started = time.perf_counter()
    if predictor is None:
        raise HTTPException(503, "V10 checkpoint set unavailable")
    plan = request.model_dump()
    valid = allowed(plan)
    if not valid.any():
        raise HTTPException(422, "No available installation cells. Adjust exclusions or walls.")
    pts, indoor = receivers(plan, 16)
    try:
        scores = predictor.recommend(plan, valid, pts[indoor])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {"results": [{"router": CELLS[i].tolist(), "cell": i} for i in rank(scores, valid)],
            "source": "Spatial Mixture V10", "candidates": int(valid.sum()),
            "seconds": round(time.perf_counter()-started, 3)}
