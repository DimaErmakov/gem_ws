"""Depth sampling helpers; input must already be registered to RGB."""
import numpy as np


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def box_depth(depth, box, minimum=0.2, maximum=30.0):
    """Median central-box optical-axis depth, or None for insufficient data."""
    height, width = depth.shape
    x1, y1, x2, y2 = box
    # Avoid box edges, which often contain background.
    dx, dy = (x2 - x1) * 0.25, (y2 - y1) * 0.25
    left, right = max(0, int(x1 + dx)), min(width, int(np.ceil(x2 - dx)))
    top, bottom = max(0, int(y1 + dy)), min(height, int(np.ceil(y2 - dy)))
    if right <= left or bottom <= top:
        return None
    patch = depth[top:bottom, left:right]
    valid = patch[np.isfinite(patch) & (patch >= minimum) & (patch <= maximum)]
    if valid.size < max(5, patch.size * 0.2):
        return None
    return float(np.median(valid))
