"""Contract tests only. These small fixtures are never training data."""
import csv
import numpy as np
import pytest
import torch
from backend.model import SPATIAL_VERSION,SpatialPlacement
from backend.placement import allowed,CELLS
from training import grid_evaluation as grid


def fixture_plan():
    return grid.api.Plan(width=2,height=2,walls=[],boundary=[(0,0),(2,0),(2,2),(0,2)],
                         excluded=[[(0,1),(2,1),(2,2),(0,2)]]).model_dump()


def test_grid_end_to_end(tmp_path):
    p = fixture_plan()
    csv_path = tmp_path/"grid.csv"
    grid.template(p,[(.5,.5),(1.5,1.5)],csv_path)
    with pytest.raises(FileExistsError):
        grid.template(p,[(.5,.5)],csv_path)
    with csv_path.open() as f:
        rows = list(csv.reader(f))
    for row,value in zip(rows[1:],[-65,-200,-72,-71]):
        row[-1] = str(value)
    def save():
        with csv_path.open("w",newline="") as f:
            csv.writer(f).writerows(rows)
    save()
    scores = grid.measured_scores(p,csv_path)
    assert scores==pytest.approx({0:.5,1:.2})
    path = tmp_path/"net.pt"
    model = SpatialPlacement()
    for param in model.parameters():
        param.data.zero_()
    torch.save(dict(version=SPATIAL_VERSION,epoch=1,state=model.state_dict()),path)
    previous = grid.api.predictor
    with grid.isolated_client(path) as client:
        out = grid.evaluate(client,p,scores)
        assert out["hit"] and out["cell"]==0 and out["candidates"]==2
    assert grid.api.predictor is previous
    rows.pop()
    save()
    with pytest.raises(ValueError,match="Incomplete grid"):
        grid.measured_scores(p,csv_path)
    rows[1][0]="0.6"
    save()
    with pytest.raises(ValueError,match="off-grid"):
        grid.measured_scores(p,csv_path)


def test_interpolation_excludes_illegal_cells():
    pytest.importorskip("scipy")
    from training.campus_direct import interpolation
    valid = allowed(fixture_plan())
    w = interpolation(np.array([[1.,1.]]),valid)
    assert not w[:,~valid].any()
    np.testing.assert_allclose(w[0,:2],[.5,.5])
    with pytest.raises(ValueError):
        interpolation(CELLS[[255]],valid)
