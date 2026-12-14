import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.simulation import feature_rows,baseline,inside,feasible
from backend.model import PlacementCNN
from backend.main import app

def plan():
    return {"width":12,"height":10,"boundary":[[0,0],[12,0],[12,10],[0,10]],
            "walls":[{"a":[6,0],"b":[6,10],"material":"brick","thickness":.15}],
            "router":[2,5],"frequency":5.,"tx_power":20,"gain":3,"method":"physics"}

def test_wall_and_distance():
    p=plan();x=feature_rows(p,p["router"],[[4,5],[8,5]])
    assert list(x[:,5])==[0,1]
    assert baseline(x)[0]-baseline(x)[1]==pytest.approx(10+25*np.log10(3),abs=1e-4)

def test_inside_and_feasibility():
    p=plan();assert inside(np.array([[2,2],[20,2]]),p["boundary"]).tolist()==[True,False]
    assert not feasible(p,[6,5]);assert feasible(p,[2,2])


import torch
import backend.main as api
from backend.placement import encode
from training.train import loss

def test_architecture_and_forward_only():
    for width,n in [(360,501944),(128,204752)]:
        net=PlacementCNN(width)
        assert sum(p.numel() for p in net.parameters())==n
        x,mask=encode(plan())
        with torch.inference_mode():
            z=net(torch.tensor(x[None]))
            assert z.shape==(1,256)
            assert torch.isfinite(loss(z,torch.zeros_like(z),torch.tensor(mask[None])))

def test_live_physics(monkeypatch):
    with TestClient(app) as client:
        monkeypatch.setattr(api,"predictor",None)
        p=plan()
        assert client.post("/predict",json=p).status_code==200
        p.pop("router")
        assert client.post("/recommend",json=p).status_code==503
        out=client.post("/optimize",json=p).json()
        assert out["source"]=="Physics search"
        assert all(feasible(p,r["router"]) for r in out["results"])
        assert client.post("/optimize",json={**p,"excluded":[p["boundary"]]}).status_code==422
        assert client.post("/recommend",json={**p,"width":17}).status_code==422

def test_direct_choice_without_physics(monkeypatch):
    calls=[]
    def controlled(x):
        calls.append(x)
        logits=torch.zeros((1,256))
        logits[0,[255,0,17,18,21]]=torch.tensor([10.,9.,8.,7.,6.])
        return logits
    with TestClient(app) as client:
        monkeypatch.setattr(api,"predictor",controlled)
        monkeypatch.setattr(api,"baseline",lambda *a:pytest.fail("Physics should not choose an AI pin"))
        p=plan()
        p.pop("router")
        p["excluded"]=[[[0,0],[1,0],[1,1],[0,1]]]
        results=client.post("/recommend",json=p).json()["results"]
        assert len(calls)==1 and calls[0].shape==(1,11,32,32)
        assert results[0]["router"]==[1.5,1.5]
        assert results[1]["router"]==[5.5,1.5]
        assert len(results)==3

def test_radio_channels_and_no_router_leak():
    p=plan()
    a,_=encode(p)
    assert np.array_equal(a,encode({**p,"router":[5,5]})[0])
    b,_=encode({**p,"frequency":6,"gain":8,"tx_power":12})
    assert all(np.any(a[i]!=b[i]) for i in (8,9,10))
