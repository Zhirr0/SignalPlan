"""Tests for the optional research pipeline, without downloading archives."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from training.direct_transfer import Decision, check_protocol, evaluate, fit, summary


def example(site, split, scores):
    priors = {key:np.array([.7,.3]) for key in ("uv/1","uv/2","other")}
    return Decision(site,split,0,np.array([[1.],[-1.]]),np.array(scores),priors)


def test_split_and_held_site_isolation():
    cases = [example("uv/1","train",[0,1]),example("uv/1","test",[0,1]),
             example("uv/2","train",[1,0]),example("campus/free","both",[1,0])]
    with pytest.raises(ValueError):
        fit(cases)
    with pytest.raises(ValueError):
        check_protocol(cases)
    def picks():
        return next(r["picks"] for r in evaluate(cases) if r["site"]=="uv/1")
    original = picks()
    for case in cases[:2]:
        case.scores = np.array([1,0])
    assert picks()==original


def test_shared_winners_and_conflicts():
    def row(winners):
        return dict(site="uv/1",zone=2,winners=winners,picks={"test":0},gap={"test":0.})
    rows = [row([0,1]),row([1,2]),row([1])]
    assert summary(rows)["ceiling"]==3
    assert summary(rows)["conflicts"]==0
    rows.append(row([0]))
    assert summary(rows)["ceiling"]==3
    assert summary(rows)["conflicts"]==1
    assert summary(rows)["test"]["hits"]==2


def test_reachable_inside_interval():
    from training.radio_ceiling import reachable
    # Third candidate wins only between integer settings.
    scores = np.array([[[1.,0.,.6,.4],[0.,1.,.6,.4]]])
    assert reachable(scores).tolist()==[True,True,True,False]


def test_full_table_matches_backend(tmp_path):
    from backend.link_model import RADIO_VERSION, radio_prediction
    from training.radio_ceiling import all_predictions
    import torch
    rng = np.random.default_rng(241)
    table = rng.normal(size=(3,31,7,2))
    path = tmp_path/"threshold.pt"
    torch.save(dict(version=RADIO_VERSION, weights=torch.from_numpy(table)),path)
    x = rng.normal(size=(4,5,7))
    entries = list(all_predictions(x,table))
    assert len(entries)==93
    for i,p in enumerate(entries):
        band = (2.4,5.,6.)[i//31]
        power = min(i%31+10,30)
        gain = i%31+10-power
        np.testing.assert_allclose(p,radio_prediction(x,band,power,gain,path))


def test_winner_probability():
    from training.winner_probability import moments, winner_probability
    # A single point gets 1.0 for good signal, 0.2 for weak and zero for dead.
    mean,var = moments(np.array([[[.5,.75]]]),np.array([True]))
    assert mean[0]==pytest.approx(.55)
    assert var[0]==pytest.approx(.51-.55**2)
    odds = winner_probability(np.full(4,.5),np.full(4,.01))
    np.testing.assert_allclose(odds,.25,atol=1e-6)


def test_feng_coordinate_check_uses_detected_ranges():
    from training.feng_transfer import assignment
    sites = np.array([[0.,0.],[5.,0.],[2.,5.]])
    points = np.array([[0.,1.],[1.,1.],[3.,4.],[2.,1.],[5.,1.],[2.,5.]])
    rtt = np.linalg.norm(points[:,None]-sites,axis=2)*1000
    rtt[1,0] = 100000.
    verified = assignment(points,sites,rtt)
    assert verified["mean"]==pytest.approx(1.)
    assert verified["runner_up"]<verified["mean"]
    with pytest.raises(ValueError):
        assignment(points,sites[::-1],rtt)
    rtt[:,2] = 100000.
    with pytest.raises(ValueError):
        assignment(points,sites,rtt)


def test_public_survey_intersection_uses_only_shared_points():
    from training.public_surveys import common
    sites = {"A":(1,2),"B":(3,4),"C":(5,6)}
    links = {(0,1):{"B":(2,-80),"A":(0,-50)},(1,2):{"A":(0,-60),"B":(1,-70)},
             (3,4):{"C":(0,-30)},(5,6):{"A":(1,-55)}}
    ids,tx,rx,depth,levels = common(sites,links)
    assert ids==("A","B")
    np.testing.assert_array_equal(rx,[[0,1],[1,2]])
    np.testing.assert_array_equal(levels,[[-50,-80],[-60,-70]])
    np.testing.assert_array_equal(depth,[[0,2],[0,1]])


def test_tree_split_excludes_test_site_and_uv_test_days():
    pytest.importorskip("lightgbm")
    from training.tree_transfer import Block, split
    def block(name,train,test):
        return Block(name,train,test,np.empty(0),np.empty(0),[])
    data = [block("uv/1",True,False),block("uv/1",False,True),
            block("uv/2",True,False),block("uv/2",False,True),
            block("obsnet",True,False),block("campus/high",True,True)]
    training,testing = split(data,"uv/1")
    assert [b.name for b in training]==["uv/2","obsnet","campus/high"]
    assert testing==[data[1]]
    training,testing = split(data,"campus/high")
    assert [b.name for b in training]==["uv/1","uv/2","obsnet"]
    assert testing==[data[-1]]


def test_tree_features_ignore_translation_and_rotation():
    pytest.importorskip("lightgbm")
    from training.tree_transfer import features
    ap = np.array([[0.,1.],[2.,3.]])
    pts = np.array([[0.,2.],[4.,3.],[1.,1.]])
    depth = np.array([[0.,1.],[2.,0.],[1.,1.]])
    r = np.array([[0,1],[-1,0]])
    x = features(ap,pts,depth,2.4)
    np.testing.assert_allclose(x,features(ap@r+8,pts@r+8,depth,2.4),atol=1e-10)
