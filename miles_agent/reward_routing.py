"""Trainer-side reward routing: the env's verify score vs the training reward.

Env-agnostic: the agent function stores the resources server's /verify score in sample.metadata["reward"], and this
hook never interprets it, only fans it out as

    Sample.reward = {"env": score, "train": shape(score, sample)}

Recipes pass --reward-key train (what the optimizer sees) and --eval-reward-key env (what eval/* logs);
metadata["raw_reward"] = score logs the unshaped training reward as rollout/episode_raw_reward.

Shaping is a per-recipe plugin: REWARD_SHAPING_PATH names an ``f(env_score, sample) -> float`` as module.attr (e.g.
search_r1's "reward.shape"). Unset: train == env. Episodes whose /run failed have no reward and score 0.0.
"""

import os

from miles.utils.misc import load_function
from miles.utils.types import Sample

_SHAPING_PATH = os.getenv("REWARD_SHAPING_PATH")
_shape = load_function(_SHAPING_PATH) if _SHAPING_PATH else None


def _reward_dict(sample: Sample) -> dict[str, float]:
    score = float(sample.metadata.get("reward", 0.0))
    sample.metadata["raw_reward"] = score
    return {"env": score, "train": _shape(score, sample) if _shape else score}


async def reward_func(args, samples: Sample | list[Sample], **kwargs) -> dict | list[dict]:
    if isinstance(samples, list):
        return [_reward_dict(s) for s in samples]
    return _reward_dict(samples)
