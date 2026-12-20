import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.simulation import feature_rows,baseline,inside,feasible
from backend.model import PlacementCNN
from backend.research import app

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


def test_survey_ranking_and_exclusions():
    with TestClient(app) as client:
        data = {"plan": plan(), "samples": [
            [2.5, 2.5, -50, -60, -70, -80],
            [8.5, 2.5, -70, -65, -60, -50],
        ] * 3}
        for receiver, x in [(1, 2.5), (4, 8.5)]:
            data["priority_receiver"] = receiver
            response = client.post("/survey", json=data)
            assert response.status_code == 200
            assert response.json()["results"][0]["router"] == [x, 2.5]
        data["plan"]["excluded"] = [[[2,2],[3,2],[3,3],[2,3]]]
        assert client.post("/survey", json=data).status_code == 422


import torch
import backend.research as api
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
    import backend.main as live
    with TestClient(live.app) as client:
        monkeypatch.setattr(live,"predictor",None)
        assert client.post("/predict",json=plan()).status_code==200
        assert client.post("/recommend",json=plan()).status_code==503
    with TestClient(app) as client:
        monkeypatch.setattr(api,"predictor",None)
        p=plan()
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


def test_experimental_geometry(monkeypatch):
    import backend.research as api
    weights = np.zeros((7,2))
    weights[1] = -1
    weights[3:5] = -3
    monkeypatch.setattr(api,"load_weights",lambda:weights)
    p = plan()
    p["priority"] = [[7,1],[11,1],[11,9],[7,9]]
    with TestClient(app) as client:
        path = "/experimental/plan"
        response = client.post(path,json=p)
        assert response.status_code == 200
        assert response.json()["results"][0]["router"][0] > 6
        p["excluded"] = [[[6,0],[12,0],[12,10],[6,10]]]
        result = client.post(path,json=p).json()
        assert len(result["results"]) == 3
        assert all(r["router"][0] < 6 for r in result["results"])
        p["excluded"] = [p["boundary"]]
        assert client.post(path,json=p).status_code == 422


def test_radio_interpolation_and_order(tmp_path):
    from backend.link_model import radio_prediction, RADIO_VERSION
    import torch
    table = torch.zeros((3,31,7,2),dtype=torch.float64)
    table[:,:,0,:] = torch.arange(-13,18)[:,None]/4
    table[0,:,0,:] += 1
    # Force locally reversed fits on both sides of the reference.
    table[:,10,0,:] += 2
    table[:,16,0,:] -= 2
    path = tmp_path/"test.pt"
    torch.save(dict(version=RADIO_VERSION,weights=table),path)
    x = np.zeros((1,1,7))
    x[:,:,0] = 1
    def estimate(power,gain=3,band=5.):
        return radio_prediction(x,band,power,gain,path)[0,0,0]
    assert estimate(20)==.5
    assert estimate(20,band=2.4)>estimate(20)
    assert estimate(19.5)==pytest.approx((estimate(19)+estimate(20))/2)
    assert estimate(21)==estimate(20,4)
    levels = [estimate(10,0),*(estimate(p) for p in np.arange(10,30,.25)),estimate(30,10)]
    assert np.all(np.diff(levels)>=0)


def test_calibrated_rank_sites(monkeypatch):
    import backend.link_model as link
    monkeypatch.setattr(link,"load_weights",lambda:np.zeros((7,2)))
    body = dict(sites=[[0,0,1,0],[3,0,1,0]],receivers=[[1,0,1,0],[2,0,1,0]],
                obstruction=[[0,0],[0,0]],priority=[False,True])
    calibration = dict(points=[[1,0],[2,0]],levels=[[-55,-200],[-200,-56]])
    path = "/experimental/rank-sites"
    with TestClient(app) as client:
        assert client.post(path,json=body).json()["results"][0]["index"]==0
        body["calibration"] = calibration
        result = client.post(path,json=body).json()
        assert result["source"]=="Experimental calibrated survey"
        assert result["results"][0]["index"]==1
        assert result["results"][0]["score"]==pytest.approx(.65)
        for bad in ([[0,-50],[-62,-65]],[[-50],[-62]],[[-50,-60]]):
            calibration["levels"] = bad
            assert client.post(path,json=body).status_code==422
        calibration.update(points=[[1,0],[1,0]],levels=[[-55,-60],[-70,-90]])
        assert client.post(path,json=body).status_code==422


def test_planar_transfer_features():
    from backend.link_model import centre_design, material_design, planar_design
    sites = np.array([[0.,0.],[2.,0.]])
    points = np.array([[1.,0.],[3.,0.]])
    walls = [(1.5,-1.,1.5,1.)]
    glass = material_design(sites,points,walls,["glass"])
    concrete = material_design(sites,points,walls,["concrete"])
    np.testing.assert_allclose(glass[:,:,3],[[0,.3],[.3,0]])
    np.testing.assert_allclose(concrete[:,:,3],6*glass[:,:,3])
    plan = planar_design(sites,points,walls)
    np.testing.assert_array_equal(plan[:,:,3],[[0,1],[1,0]])
    model = centre_design(sites,points,plan[:,:,3])
    np.testing.assert_allclose(model[:,:,5],[[1,0],[1,0]])
    np.testing.assert_allclose(model[:,:,6],0)
    rotation = np.array([[0.,-1.],[1.,0.]])
    moved = centre_design(sites@rotation+4,points@rotation+4,plan[:,:,3])
    np.testing.assert_allclose(moved,model,atol=1e-9)


def test_material_checkpoint_band_selection(tmp_path):
    import torch
    from backend.link_model import transfer_prediction, TRANSFER_VERSION
    path = tmp_path/"material.pt"
    w = torch.zeros((4,2))
    w[3,:] = -1
    torch.save(dict(version=TRANSFER_VERSION,material=w,centre=torch.zeros((7,2))),path)
    args = (np.array([[0.,0.]]),np.array([[2.,0.]]),[(1.,-1.,1.,1.)],["concrete"])
    assert transfer_prediction(*args,2.4,path)[0,0,0]<.2
    assert transfer_prediction(*args,5.,path)[0,0,0]==.5
    with pytest.raises(ValueError):
        transfer_prediction(*args,6.,path)
