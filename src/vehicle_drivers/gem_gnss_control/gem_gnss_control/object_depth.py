"""Depth sampling for images already registered to RGB, in metres."""
import math
import numpy as np


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def _sample(depth, box, fractions, minimum, maximum, region):
    height, width = depth.shape
    x1, y1, x2, y2 = box
    fx1, fy1, fx2, fy2 = fractions
    left = max(0, int(x1 + (x2 - x1) * fx1))
    right = min(width, int(np.ceil(x2 - (x2 - x1) * (1 - fx2))))
    top = max(0, int(y1 + (y2 - y1) * fy1))
    bottom = min(height, int(np.ceil(y2 - (y2 - y1) * (1 - fy2))))
    result = dict(depth_z_m=None, depth_sample_status='empty_roi',
                  depth_sample_region=region, depth_valid_fraction=0.0,
                  depth_above_max_fraction=0.0, depth_below_min_fraction=0.0)
    if right <= left or bottom <= top:
        return result
    patch = depth[top:bottom, left:right]
    finite = np.isfinite(patch)
    valid = patch[finite & (patch >= minimum) & (patch <= maximum)]
    count = patch.size
    above = int(np.count_nonzero(finite & (patch > maximum)))
    below = int(np.count_nonzero(finite & (patch > 0) & (patch < minimum)))
    result.update(depth_valid_fraction=float(valid.size / count),
                  depth_above_max_fraction=float(above / count),
                  depth_below_min_fraction=float(below / count))
    # Keep the original minimum: five pixels and 20% of the region.
    required = max(5, math.ceil(count * 0.2))
    if valid.size >= required:
        result.update(depth_z_m=float(np.median(valid)), depth_sample_status='available')
    elif above >= required:
        # Pixel rejection evidence only; NOT proof that the detected object is far.
        result['depth_sample_status'] = 'samples_above_maximum'
    elif below >= required:
        result['depth_sample_status'] = 'samples_below_minimum'
    elif valid.size:
        result['depth_sample_status'] = 'insufficient_valid_depth'
    else:
        result['depth_sample_status'] = 'no_valid_depth'
    return result


def box_depth_details(depth, box, minimum=0.2, maximum=30.0,
                      person_torso_fallback=False):
    """Return distance plus rejection details; never substitute a fake distance.

    The optional person fallback stays inside the box, sampling its upper centre.
    It needs validation on recorded RGB/depth before use in vehicle control.
    """
    minimum, maximum = float(minimum), float(maximum)
    if not (math.isfinite(minimum) and math.isfinite(maximum)
            and 0 < minimum < maximum):
        raise ValueError('Depth limits must be finite with 0 < minimum < maximum')
    depth = np.asarray(depth)
    if depth.ndim != 2:
        raise ValueError('Expected a two-dimensional metric depth image')
    try:
        box = [float(v) for v in box]
        if len(box) != 4 or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('invalid box')
    except (TypeError, ValueError, OverflowError):
        return dict(depth_z_m=None, depth_sample_status='invalid_box',
                    depth_sample_region='central', depth_valid_fraction=0.0,
                    depth_above_max_fraction=0.0, depth_below_min_fraction=0.0)
    central = _sample(depth, box, (0.25, 0.25, 0.75, 0.75), minimum, maximum, 'central')
    if central['depth_z_m'] is not None or not person_torso_fallback:
        return central
    torso = _sample(depth, box, (0.30, 0.15, 0.70, 0.60), minimum, maximum, 'person_torso')
    if torso['depth_z_m'] is not None:
        torso['depth_fallback_from'] = central['depth_sample_status']
        return torso
    central['depth_fallback_status'] = torso['depth_sample_status']
    return central


def box_depth(depth, box, minimum=0.2, maximum=30.0):
    """Backwards-compatible central-box median; same 0.2-30 m filtering."""
    return box_depth_details(depth, box, minimum, maximum)['depth_z_m']
