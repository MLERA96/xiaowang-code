"""Vectorized PIP selection and positional matching windows for Multi-PISD."""
import numpy as np

def pips_extractor(y, k):
    grid = np.arange(len(y), dtype=float)
    grid = (grid - grid.mean()) / grid.std()
    anchors = [0, len(y)-1]
    while len(anchors) < k:
        errors = np.full(len(y), -1.)
        for lo, hi in zip(anchors, anchors[1:]):
            span = slice(lo+1, hi)
            slope = (y[hi]-y[lo]) / (grid[hi]-grid[lo])
            offset = y[hi]-slope*grid[hi]
            errors[span] = abs(slope*grid[span]-y[span]+offset) / np.sqrt(1+slope**2)
        anchors.append(int(errors.argmax()))
        anchors.sort()
    return anchors

def pcs_extractor(series, i, pivots, width):
    left = max(0, pivots[i]-max(0,width-1))
    return series[left:pivots[i+2]+width]
