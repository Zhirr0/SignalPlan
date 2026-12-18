import numpy as np
import pytest
from training.density_transfer import estimate
from training.spatial_regression import regression
from training.local_calibration import calibrated


def test_spatial_holdout_rejects_overlap():
    p = np.array([[0.,0.]])
    with pytest.raises(ValueError):
        estimate(p,None,p,None)
    with pytest.raises(ValueError):
        regression(p,None,p,None,None)


@pytest.mark.parametrize("distance,method",[(.25,"soft"),(2.,"anchored")])
def test_density_choice_matches_control(distance,method):
    p = np.array([[distance,0.],[distance,1.]])
    ref = np.array([[0.,0.],[0.,1.]])
    levels = np.array([[-70.,-200.],[-50.,-88.]])
    base = np.full((2,2,2),.5)
    choice,pred = estimate(p,base,ref,levels)
    assert choice==method
    np.testing.assert_allclose(pred,calibrated(p,base,ref,levels,base)[method])
