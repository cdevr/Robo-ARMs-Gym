"""Penalize opening the jaw while carrying a lifted can toward the fence.

The barrier environment still determines episode success and failure. This
reward only shapes behavior before the can crosses the fence.
"""
from __future__ import annotations

import numpy as np


def reward(obs, action=None, info=None, default=0.0) -> float:
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    cube_x = float(obs[15])
    cube_z = float(obs[17])
    jaw = float(obs[21])
    wall_x = float(obs[23])
    carrying = cube_x <= wall_x and cube_z > 0.05
    if carrying and jaw >= 0.1:
        return float(default - 5.0 * jaw)
    return float(default)
