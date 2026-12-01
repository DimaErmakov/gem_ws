import numpy as np
from gem_gnss_control.object_depth import box_depth


def test_depth_uses_center_and_rejects_invalid_pixels():
    depth = np.full((20, 20), 25.0)
    depth[5:15, 5:15] = 3.0
    depth[6, 6] = np.nan
    depth[7, 7] = 0.0
    assert box_depth(depth, [0, 0, 20, 20]) == 3.0


def test_invalid_or_outside_box_has_no_distance():
    depth = np.full((20, 20), np.nan)
    assert box_depth(depth, [0, 0, 20, 20]) is None
    assert box_depth(depth, [30, 30, 40, 40]) is None
    depth[9, 9] = 3.0
    assert box_depth(depth, [0, 0, 20, 20]) is None
