from __future__ import annotations

import copy
import functools

from gymnasium.vector import AsyncVectorEnv

from push_me.config import PushTPOConfig
from push_me.env import PushTPOEnv


def make_vec_env(config: PushTPOConfig, n_envs: int) -> AsyncVectorEnv:
    """Offset a configured seed per worker, as in Gymnasium's reset(seed=...)."""
    seed = config.seed
    env_fns = [
        functools.partial(
            PushTPOEnv, config if seed is None else copy.replace(config, seed=seed + i)
        )
        for i in range(n_envs)
    ]
    return AsyncVectorEnv(env_fns)
