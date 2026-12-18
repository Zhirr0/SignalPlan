"""Rank surveyed transmitter sites with the same objective as ESPARGOS."""
import numpy as np


def placement_scores(levels, index):
    diff = levels[:, None, :] - levels[None, :, :]
    ranks = ((diff > 0) + .5 * (diff == 0)).mean(1)
    focus = ranks[:, index] if index < 4 else ranks.mean(1)
    return .5*ranks.mean(1) + .3*focus + .2*ranks.min(1)


def survey_scores(readings, priority):
    """Each candidate has repeated, simultaneous readings at four fixed receivers."""
    levels = np.stack([np.median(samples, axis=0) for samples in readings])
    if levels.shape != (len(readings), 4) or not np.isfinite(levels).all():
        raise ValueError("Four finite receiver levels required per site")
    return placement_scores(levels, priority)
