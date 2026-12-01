"""Shape pick, closed carry over the fence, place, then open.

The barrier env still owns success and failure. This replaces the default
so PPO is paid for the stages the 50k run never reached.
"""
from __future__ import annotations

import numpy as np

OPEN_THRESH = 0.4
LIFT_Z = 0.05
PAD_XY = 0.03
NEAR_M = 0.045


def reward(obs, action=None, info=None, default=0.0) -> float:
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    info = info or {}
    if info.get("success"):
        return 50.0
    if info.get("collision"):
        return -20.0
    if info.get("dropped"):
        return -10.0

    ee = obs[12:15]
    cube = obs[15:18]
    goal = obs[18:21]
    jaw = float(obs[21])
    wall_x = float(obs[23])
    cube_x = float(cube[0])
    cube_z = float(cube[2])
    dist_ee = float(np.linalg.norm(ee - cube))
    dist_xy = float(np.linalg.norm(cube[:2] - goal[:2]))
    wall_top = float(info.get("wall_top_m") or (float(obs[25]) + float(obs[28])))
    clearance = max(wall_top + 0.028, 1e-6)
    closed = jaw < 0.15
    near = dist_ee < NEAR_M
    past = cube_x > wall_x
    lifted = cube_z > LIFT_Z

    score = -2.0 * dist_ee
    if not past:
        score += 4.0 * min(max(cube_z, 0.0), clearance) / clearance
        if near:
            score += 2.0 * (1.0 - min(jaw / 1.2, 1.0))
        if lifted and not closed:
            score -= 6.0 * jaw
        if lifted and closed:
            score += 2.0
        return float(score)

    score += 6.0
    score -= 4.0 * dist_xy
    on_pad = dist_xy < PAD_XY
    low = cube_z < 0.06
    if not on_pad:
        if not closed:
            score -= 5.0 * jaw
        else:
            score += 1.0
        return float(score)

    score += 3.0
    if low:
        score += 2.0
        score += 3.0 * min(max(jaw, 0.0) / 1.2, 1.0)
        if jaw >= OPEN_THRESH:
            score += 2.0
    else:
        score -= 2.0 * max(cube_z - 0.06, 0.0)
    return float(score)
