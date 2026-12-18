"""Sparse measured supervision for the direct 11-channel placement model.

Only measured locations participate in the ranking loss. The installation
mask in the model input is always the complete legal mask of the plan.
"""
import json
import numpy as np
import torch
from torch.nn import functional as F

from backend.model import ROOT, SpatialPlacement, SPATIAL_VERSION, load_predictor
from backend.placement import CELLS, encode, rank
from backend.link_model import coverage_scores
from training import campus
from training.material_transfer import partitions

CHECKPOINT = ROOT/"checkpoints/campus-direct.pt"
EPOCHS = 24


def plan_for(room):
    w,h = room.size.tolist()
    walls = [dict(a=list(line[:2]),b=list(line[2:]),material=material,thickness=.15)
             for line,material,_ in partitions(room.name)]
    # Missing conducted power/gain use the same zero-channel convention as
    # ESPARGOS. Neither placeholder is a claim about the radios used.
    return dict(width=w,height=h,boundary=[[0,0],[w,0],[w,h],[0,h]],walls=walls,
                frequency=2.4,tx_power=10,gain=0,priority=[],excluded=[])


def interpolation(positions,legal):
    weights = np.maximum(1-np.abs(positions[:,None]-CELLS),0).prod(2)*legal
    if np.any(weights.sum(1)==0):
        raise ValueError("No legal neighbour for a measured site")
    return (weights/weights.sum(1,keepdims=True)).astype(np.float32)


def examples(room):
    plan = plan_for(room)
    zones = np.minimum((3*room.points/room.size).astype(int),2) @ [1,3]
    for zone in [-1,*np.unique(zones)]:
        if zone!=-1:
            a,b = room.size*np.array([zone%3,zone//3])/3
            c,d = np.array([a,b])+room.size/3
            plan["priority"] = [[a,b],[c,b],[c,d],[a,d]]
        x,legal = encode(plan)
        focus = np.ones(len(zones),bool) if zone==-1 else zones==zone
        target = coverage_scores(campus.measured(room.levels),focus)
        yield x,interpolation(room.ap,legal),target.astype(np.float32),legal,int(zone)


def transform(x,k):
    if k>=4:
        x = torch.flip(x,(-1,))
    return torch.rot90(x,k%4,(-2,-1))


def tensors(records):
    x,w,y = [torch.from_numpy(np.stack(col)) for col in list(zip(*records))[:3]]
    return x,w.reshape(len(x),-1,16,16),y


def fit(data):
    torch.manual_seed(619)
    model = SpatialPlacement()
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
    for epoch in range(EPOCHS):
        for idx in torch.randperm(8):
            losses = []
            for x,w,y in data:
                scores = model(transform(x,int(idx)))
                measured = (transform(w,int(idx)).flatten(2)*scores[:,None]).sum(-1)
                winners = (y>=y.max(1,keepdim=True).values-1e-6).float()
                labels = .6*winners/winners.sum(1,keepdim=True)+.4*(y/.03).softmax(1)
                losses.append(F.cross_entropy(measured,labels))
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def evaluate(model,room,records):
    rows = []
    for x,w,y,legal,zone in records:
        scores = model(torch.from_numpy(x[None]))[0].numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite model output")
        cell = rank(scores,legal)[0]
        pick = int((w@scores).argmax())
        winners = np.flatnonzero(y>=y.max()-1e-6).tolist()
        exact = np.flatnonzero(np.linalg.norm(room.ap-CELLS[cell],axis=1)<1e-6)
        rows.append(dict(room=room.name,zone=zone,sites=len(y),legal=int(legal.sum()),
                         cell=cell,actual_match=bool(exact[0] in winners) if len(exact) else None,
                         interpolated_pick=pick,winners=winners,hit=pick in winners))
    return rows


def main():
    torch.set_num_threads(2)
    rooms = campus.load()
    records = {r.name:list(examples(r)) for r in rooms}
    data = {name:tensors(v) for name,v in records.items()}
    rows = []
    for r in rooms:
        model = fit([v for k,v in data.items() if k!=r.name])
        rows.extend(evaluate(model,r,records[r.name]))
    if len(rows)!=38:
        raise ValueError("Missing measured decisions")
    model = fit(list(data.values()))
    CHECKPOINT.parent.mkdir(exist_ok=True)
    temp = CHECKPOINT.with_suffix(".tmp.pt")
    torch.save(dict(version=SPATIAL_VERSION,epoch=EPOCHS,state=model.state_dict(),
                    source="CampusRSSI",supervision="sparse-interpolated"),temp)
    saved = load_predictor(temp)
    with torch.inference_mode():
        for x,_,_ in data.values():
            torch.testing.assert_close(saved(x),model(x))
    temp.replace(CHECKPOINT)
    out = ROOT/"logs/campus-direct.json"
    out.parent.mkdir(exist_ok=True)
    summary = dict(cases=len(rows),interpolated_hits=sum(r["hit"] for r in rows),
                   exact_grid_picks_measured=sum(r["actual_match"] is not None for r in rows))
    out.write_text(json.dumps(dict(summary=summary,decisions=rows),indent=2))
    print(summary)


if __name__=="__main__":
    main()
