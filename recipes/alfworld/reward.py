"""alfworld reward shaping: format + step-budget terms on top of the env score.

Plugged in via REWARD_SHAPING_PATH=reward.shape (set by run.py). Both terms read the env_metrics counters the
alfworld_env server reports (step_count, action_format_errors), never the response text, which also carries the env's
observations. Both coefficients default 0, so shape is the identity:

    ALFWORLD_FORMAT_COEF   + coef x the share of env steps whose reply carried a usable act tool call
    ALFWORLD_STEP_PENALTY  - coef per env step taken in the episode
"""

import os

_FORMAT_COEF = float(os.getenv("ALFWORLD_FORMAT_COEF", "0"))
_STEP_PENALTY = float(os.getenv("ALFWORLD_STEP_PENALTY", "0"))


def shape(env_score: float, sample) -> float:
    """sample is a miles Sample; only .metadata is read."""
    env_metrics = sample.metadata.get("env_metrics", {})
    steps = float(env_metrics.get("step_count", 0.0))
    shaped = env_score
    # A format fault still spends a step (session_gym), so errors <= steps.
    if _FORMAT_COEF and steps > 0:
        shaped += _FORMAT_COEF * (1.0 - float(env_metrics.get("action_format_errors", 0.0)) / steps)
    if _STEP_PENALTY:
        shaped -= _STEP_PENALTY * steps
    return shaped
