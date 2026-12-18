"""Coverage probabilities from transmitter and receiver geometry."""
from pathlib import Path

import numpy as np
import torch
from .calibration import blend
from .simulation import MATERIALS


CHECKPOINT = Path(__file__).resolve().parents[1]/"checkpoints/link-placement.pt"
VERSION = "uv-geometry-1"
RADIO_CHECKPOINT = CHECKPOINT.with_name("threshold-placement.pt")
RADIO_VERSION = "uv-cutoffs-1"
TRANSFER_CHECKPOINT = CHECKPOINT.with_name("material-facing.pt")
TRANSFER_VERSION = "material-facing-1"


def design_matrix(sites, points, obstruction):
    """Endpoints are (x,y,z,heading degrees). Obstruction is receiver x site."""
    sites = np.asarray(sites, dtype=float)
    points = np.asarray(points, dtype=float)
    obstruction = np.asarray(obstruction)
    for endpoints in (sites, points):
        if endpoints.ndim != 2 or endpoints.shape[1] != 4 or not len(endpoints):
            raise ValueError("Expected nonempty sets of (x,y,z,heading) coordinates")
        if not np.isfinite(endpoints).all():
            raise ValueError("Invalid coordinates")
    if obstruction.shape != (len(points), len(sites)) or not np.isin(obstruction,[0,1,2]).all():
        raise ValueError("Specify 0, 1 or 2 for every receiver-to-site path")
    delta = points[:,None,:3] - sites[None,:,:3]
    distance = np.linalg.norm(delta, axis=2)
    bearing = np.arctan2(delta[:,:,1], delta[:,:,0])
    facing = np.cos(bearing - np.deg2rad(sites[:,3]))
    receive = -np.cos(bearing - np.deg2rad(points[:,3,None]))
    return np.stack([np.ones_like(distance), np.log1p(distance), distance/10,
                     obstruction==1, obstruction==2, facing, receive], axis=-1)


def radio_offset(frequency, tx_power=20., gain=3.):
    """Relative link budget against the editor default, in dB."""
    return tx_power-20 + gain-3 - 20*np.log10(frequency/5.)


def probabilities(design, weights, offset_db=0.):
    logits = design @ weights
    if offset_db:
        # Estimate the local logit slope between -67 and -80 dBm.
        slope = np.maximum(logits[:,:,1]-logits[:,:,0],0)/13
        logits += (offset_db*slope)[:,:,None]
    result = 1 / (1 + np.exp(-np.clip(logits,-60,60)))
    result[:,:,1] = np.maximum(result[:,:,1],result[:,:,0])
    return result


def coverage_scores(values, priority):
    whole = values.mean(axis=0)
    focus = values[priority,:,0].mean(0) if np.any(priority) else whole[:,0]
    return .5*whole[:,0] + .3*focus + .2*whole[:,1]


def wall_depth(sites, points, walls, materials=None):
    """Return crossing count or total nominal loss in brick-wall units."""
    delta = points[:,None,:] - sites
    crossings = np.zeros(delta.shape[:2])
    if materials is not None and len(materials)!=len(walls):
        raise ValueError("Expected one material per wall")
    for i,(x,y,u,v) in enumerate(walls):
        denominator = delta[:,:,0]*(v-y) - delta[:,:,1]*(u-x)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x-sites[:,0])*(v-y) - (y-sites[:,1])*(u-x))/denominator
            s = ((x-sites[:,0])*delta[:,:,1] - (y-sites[:,1])*delta[:,:,0])/denominator
        hit = (t>0) & (t<1) & (s>=0) & (s<1)
        crossings += hit if materials is None else hit*MATERIALS[materials[i]]/MATERIALS["brick"]
    return crossings


def material_design(sites, points, walls, materials):
    depth = wall_depth(sites,points,walls,materials)
    distance = np.linalg.norm(points[:,None]-sites,axis=-1)
    return np.stack([np.ones_like(distance),np.log1p(distance),distance/10,depth],axis=-1)


def centre_design(sites, points, obstruction):
    """Unknown orientations, with each transmitter facing the receiver centroid."""
    direction = points.mean(0)-sites
    heading = np.degrees(np.arctan2(direction[:,1],direction[:,0]))
    x = design_matrix(np.column_stack([sites,np.zeros(len(sites)),heading]),
                      np.pad(points,((0,0),(0,2))),obstruction)
    x[:,:,5] *= (np.linalg.norm(direction,axis=1)>1e-8)[None,:]
    x[:,:,5] *= x[:,:,2]>1e-9
    x[:,:,6] = 0
    return x


def transfer_prediction(sites, points, walls, materials, frequency, path=TRANSFER_CHECKPOINT):
    """Experimental measured default-radio fit, evaluated without local scans."""
    state = torch.load(path,map_location="cpu",weights_only=True)
    if state["version"] != TRANSFER_VERSION:
        raise ValueError("Unexpected transfer model version")
    if frequency == 2.4:
        x = material_design(sites,points,walls,materials)
        w = state["material"].numpy()
    elif frequency == 5:
        x = centre_design(sites,points,wall_depth(sites,points,walls).clip(max=2))
        w = state["centre"].numpy()
    else:
        raise ValueError("No measured transfer weights for this band")
    if w.shape!=(x.shape[2],2) or not np.isfinite(w).all():
        raise ValueError("Invalid transfer checkpoint")
    return probabilities(x,w)


def planar_design(sites, points, walls):
    """Estimate obstruction from 2D line segments, with unknown headings."""
    crossings = wall_depth(sites,points,walls)
    design = design_matrix(np.pad(sites,((0,0),(0,2))),
                           np.pad(points,((0,0),(0,2))), crossings.clip(max=2))
    design[:,:,5:] = 0
    return design


def planar_prediction(sites, points, walls, weights):
    return probabilities(planar_design(sites,points,walls),weights)


def radio_prediction(design, frequency, tx_power, gain, path=RADIO_CHECKPOINT):
    state = torch.load(path,map_location="cpu",weights_only=True)
    table = state["weights"].numpy()
    if state["version"] != RADIO_VERSION or table.shape != (3,31,7,2) or not np.isfinite(table).all():
        raise ValueError("Invalid threshold checkpoint")
    # Each model was fitted at an integer combined transmit power and gain.
    # Blend the two adjacent estimates for fractional settings from JSON.
    band = (2.4,5.,6.).index(frequency)
    index = tx_power+gain-10
    if not 0 <= index <= 30:
        raise ValueError("Outside fitted radio range")
    lo = int(index)
    # Independent fits can cross. Anchor at 20 dBm + 3 dBi, and keep
    # predicted coverage nondecreasing with power on each path.
    first = probabilities(design,table[band,13])
    step = 1 if index >= 13 else -1
    combine = np.maximum if step==1 else np.minimum
    stop = lo if step==1 else int(np.ceil(index))
    for i in range(13+step,stop+step,step):
        combine(first,probabilities(design,table[band,i]),out=first)
    if lo == index:
        return first
    other = combine(first,probabilities(design,table[band,stop+step]))
    return first + abs(index-stop)*(other-first)


def load_weights(path=CHECKPOINT):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint["weights"].numpy()
    if checkpoint["version"] != VERSION or weights.shape != (7,2) or not np.isfinite(weights).all():
        raise ValueError("Invalid link model")
    return weights


def rank_sites(sites, receivers, obstruction, priority=None, weights=None, calibration=None):
    x = design_matrix(sites, receivers, obstruction)
    if priority is None:
        priority = np.ones(len(receivers),dtype=bool)
    focus = np.asarray(priority)
    if focus.dtype.kind != "b" or focus.shape != (len(receivers),):
        raise ValueError("Provide one priority flag per receiver")
    if calibration is not None:
        x[:,:,5:] = 0  # Calibration surveys do not specify antenna headings.
    pred = probabilities(x, load_weights() if weights is None else weights)
    if calibration is not None:
        pred = blend(np.asarray(receivers)[:,:2],pred,calibration["points"],calibration["levels"])
    scores = coverage_scores(pred, focus)
    return [{"index": int(i), "router": list(sites[i][:2]), "score": float(scores[i])}
            for i in np.argsort(-scores,kind="stable")]
