"""Gymnasium wrappers around the CPU MuJoCo twins.

One env = one skill contract. Reach is 19-dim obs / 5-dim action.
Place is 23-dim obs / 6-dim action (gripper included).
Barrier is 29-dim obs / 6-dim action (place plus the fence pose).
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gymnasium is required to train the twin. Install the project dependencies."
    ) from exc


def _builtin_twin(gym_name: str, seed: int):
    if gym_name == "barrier":
        from twin.barrier_env import BarrierTwin

        return BarrierTwin(seed=seed)
    if gym_name == "place":
        from twin.place_env import PlaceTwin

        return PlaceTwin(seed=seed)
    if gym_name == "reach":
        from twin.reach_env import ReachTwin

        return ReachTwin(seed=seed)
    if gym_name == "aloha-reach":
        from twin.aloha_mini2 import AlohaMini2Reach

        return AlohaMini2Reach(seed=seed)
    return None


def make_twin(skill: str, seed: int = 0):
    """Build the env for a skill folder. ``gym:`` in the manifest picks the twin.

    ``TwinGym`` keeps the skill folder name, so ``skills/<skill>/reward.py``
    still applies when the folder name is not itself a built-in gym.
    """
    built = _builtin_twin(skill, seed)
    if built is not None:
        return built
    from skills.registry import load

    try:
        manifest = load(skill)
    except FileNotFoundError as exc:
        raise ValueError(f"unknown skill {skill!r}") from exc
    gym_name = str(manifest.get("gym") or skill)
    built = _builtin_twin(gym_name, seed)
    if built is None:
        raise ValueError(f"unsupported gym {gym_name!r} for skill {skill!r}")
    return built


class TwinGym(gym.Env):
    """Single-process Gymnasium env for Stable-Baselines3."""

    metadata = {"render_modes": []}

    def __init__(self, skill: str = "place", seed: int = 0) -> None:
        super().__init__()
        self.skill = skill
        self._inner = make_twin(skill, seed=seed)
        obs = np.asarray(self._inner.obs(), dtype=np.float32)
        n_act = 5 if skill == "reach" else 6
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=obs.shape, dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(n_act,), dtype=np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._inner.rng = np.random.default_rng(seed)
        obs = np.asarray(self._inner.reset(), dtype=np.float32)
        return obs, {}

    def step(self, action):
        obs, rew, done, info = self._inner.step(action)
        from twin.rewards import shaped_reward

        obs_arr = np.asarray(obs, dtype=np.float32)
        rew = shaped_reward(self.skill, obs_arr, np.asarray(action, dtype=np.float32), info, float(rew))
        success = bool(info.get("success"))
        terminated = success
        truncated = bool(done) and not success
        return (
            np.asarray(obs, dtype=np.float32),
            float(rew),
            terminated,
            truncated,
            info,
        )

    def close(self) -> None:
        return None
