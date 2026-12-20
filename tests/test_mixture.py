"""Regression tests for the editor adapter. Private weights stay outside Git."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app, Plan
from backend.mixture import WEIGHTS, plan_features


def small_plan():
    return Plan(width=3, height=3, boundary=[[0,0],[3,0],[3,3],[0,3]],
                walls=[dict(a=[1,0], b=[1,2], material="concrete")],
                excluded=[[[0,0],[1,0],[1,1],[0,1]]]).model_dump()


def test_mixture_geometry():
    sites = np.array([[.5,.5],[2.5,.5]])
    points = np.array([[2.,.5],[2.,2.]])
    campus = plan_features(small_plan(), sites, points, True)
    other = plan_features(small_plan(), sites, points, False)
    assert campus.shape == other.shape == (2,2,13)
    assert campus[0,0,1] == pytest.approx(1.8)
    assert other[0,0,3] == 1
    assert np.isfinite(campus).all() and np.isfinite(other).all()


@pytest.mark.skipif(not WEIGHTS.exists(), reason="Private V10 weights unavailable")
def test_v10_live_recommendations():
    with TestClient(app) as client:
        assert client.get("/health").json()["model"] == "Spatial Mixture V10"
        for band in (2.4, 5, 6):
            plan = dict(small_plan(), frequency=band)
            response = client.post("/recommend", json=plan)
            response.raise_for_status()
            data = response.json()
            assert data["source"] == "Spatial Mixture V10"
            assert data["candidates"] == 8
            assert data["results"] and all(r["cell"] != 0 for r in data["results"])
        plan.update(frequency=2.4, excluded=[[[0,0],[3,0],[3,2],[0,2]],
                                           [[0,2],[2,2],[2,3],[0,3]]])
        assert client.post("/recommend", json=plan).json()["results"] == [
            {"cell":34, "router":[2.5,2.5]}]

def test_editor_exposes_only_v10_placement():
    assert set(app.openapi()["paths"]) == {"/predict", "/health", "/recommend", "/benchmark"}


def test_private_v10_benchmark():
    from backend.benchmark import BOOK
    if not WEIGHTS.exists() or not BOOK.is_file():
        pytest.skip("Private benchmark inputs unavailable")
    with TestClient(app) as client:
        response = client.post("/benchmark")
        response.raise_for_status()
        assert response.json()["scores"] == {
            "campus": {"hits": 36, "cases": 38},
            "uv": {"hits": 109, "cases": 156},
            "kau": {"hits": 13, "cases": 14},
            "total": {"hits": 158, "cases": 208},
        }
