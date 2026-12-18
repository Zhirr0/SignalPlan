"""Optional prior survey of the same transmitters at known receiver points."""
import numpy as np


def blend(points, geometry, reference, levels):
    """At measured points use the scan, elsewhere taper towards geometry."""
    reference = np.asarray(reference,dtype=float)
    levels = np.asarray(levels,dtype=float)
    if reference.ndim!=2 or reference.shape[1]!=2 or len(reference)==0:
        raise ValueError("Calibration needs x,y receiver positions")
    if levels.shape!=(len(reference),geometry.shape[1]):
        raise ValueError("Provide one median RSSI per calibration receiver and candidate")
    if not np.isfinite(reference).all() or not np.isfinite(levels).all():
        raise ValueError("Use finite calibration values")
    if np.any((levels>=0)|((levels < -130)&(levels!=-200))):
        raise ValueError("RSSI must be in [-130,0) dBm or -200 for a nondetection")
    if len(np.unique(reference,axis=0))!=len(reference):
        raise ValueError("Aggregate repeated readings at each receiver before calibration")
    dist2 = np.sum((points[:,None]-reference)**2,axis=2)
    nearest = dist2.min(1)
    width = np.clip(1.5*np.median(np.sqrt(nearest)),.5,3.)
    weights = np.exp(-.5*(dist2-nearest[:,None])/width**2)
    exact = nearest==0
    weights[exact] = dist2[exact]==0
    weights /= weights.sum(1,keepdims=True)
    observed = levels[:,:,None] >= [-67.,-80.]
    local = (weights@observed.reshape(len(reference),-1)).reshape(geometry.shape)
    trust = np.exp(-.5*nearest/1.5**2)[:,None,None]
    return trust*local+(1-trust)*geometry
