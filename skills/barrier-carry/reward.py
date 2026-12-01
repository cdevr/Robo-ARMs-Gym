"""Shaped reward for barrier-carry.

The contract: the jaw may open only once the can is past the fence. The env
reward already penalises fence contact (-10) and drops (-5) and rewards the
approach; this shaping adds one constraint the manifest documents: jaw opening
on the near side of the wall is penalised, so the learned policy carries the
can across first and opens the jaw only on the far side.

Obs layout (29 dims, same as the barrier twin):
  [0:6]   joint_pos
  [6:12]  joint_vel
  [12:15] ee_pos
  [15:18] cube_pos
  [18:21] goal_pos
  [21]    gripper_opening
  [22]    cube_to_goal
  [23:26] wall_pos
  [26:29] wall_size
"""
from __future__ import annotations

import numpy as np

# Index into the barrier obs vector.
_CUBE_X = 15
_JAW = 21
_WALL_X = 23

# Jaw opening below this is treated as closed (jaw_delta noise).
_JAW_OPEN_THRESH = 0.1


def reward(obs, action=None, info=None, default=0.0) -> float:
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    cube_x = float(obs[_CUBE_X])
    wall_x = float(obs[_WALL_X])
    jaw = float(obs[_JAW])

    on_near_side = cube_x <= wall_x
    if on_near_side and jaw >= _JAW_OPEN_THRESH:
        # Jaw opened before the can crossed the fence: push it back closed.
        return float(default - 5.0 * jaw)
    return float(default)
