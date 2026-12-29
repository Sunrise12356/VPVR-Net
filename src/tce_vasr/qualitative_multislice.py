"""Render disclosed, outcome-informed illustrative slice selections without inference."""
from __future__ import annotations
import numpy as np

def overview_box(shape, spacing, fov):
    size = np.ceil(fov / np.asarray(spacing[:2])).astype(int)
    start = np.floor((np.asarray(shape) - size) / 2).astype(int)
    return (int(start[0]), int(start[0] + size[0]), int(start[1]), int(start[1] + size[1]))
