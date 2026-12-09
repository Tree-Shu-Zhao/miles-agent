"""webshop reward shaping: map the env-truth score to the training reward.

Plugged in via REWARD_SHAPING_PATH=reward.shape (set by run.py). The env's reward is the raw WebShop score in [0,1]
at the buy step, which eval reads (--eval-reward-key env). The training reward differs, so unlike alfworld's this
shape is NOT the identity at defaults:

    train = SCALE * base - penalties
      base = task_score          if WEBSHOP_DENSE_REWARD=1  (Turn-PPO, 2512.17008)
           = won (0/1)           otherwise  (10-iff-perfect, the default)
      SCALE = WEBSHOP_REWARD_SCALE                      (default 10.0)
      penalties = WEBSHOP_INVALID_PENALTY  * invalid_actions
                + WEBSHOP_FORMAT_PENALTY   * action_format_errors  (default 0.1; docs/webshop_integration.md)
                + WEBSHOP_STEP_PENALTY     * step_count

The counters come from sample.metadata["env_metrics"]. run.py forwards every WEBSHOP_* variable to the ray actors;
the resolved values are logged once at import.
"""

import logging
import os

logger = logging.getLogger(__name__)

_SCALE = float(os.getenv("WEBSHOP_REWARD_SCALE", "10"))
_DENSE = os.getenv("WEBSHOP_DENSE_REWARD", "0") == "1"
_INVALID_PENALTY = float(os.getenv("WEBSHOP_INVALID_PENALTY", "0"))
_FORMAT_PENALTY = float(os.getenv("WEBSHOP_FORMAT_PENALTY", "0.1"))
_STEP_PENALTY = float(os.getenv("WEBSHOP_STEP_PENALTY", "0"))

logger.info(
    "webshop reward shaping: scale=%s dense=%s invalid_penalty=%s format_penalty=%s step_penalty=%s",
    _SCALE,
    _DENSE,
    _INVALID_PENALTY,
    _FORMAT_PENALTY,
    _STEP_PENALTY,
)


def shape(env_score: float, sample) -> float:
    """sample is a miles Sample; env_score is the raw WebShop task_score."""
    em = getattr(sample, "metadata", {}).get("env_metrics", {})
    won = float(em.get("won", 0.0))
    task_score = float(em.get("task_score", env_score))
    base = task_score if _DENSE else won
    shaped = _SCALE * base
    if _INVALID_PENALTY:
        shaped -= _INVALID_PENALTY * float(em.get("invalid_actions", 0.0))
    if _FORMAT_PENALTY:
        shaped -= _FORMAT_PENALTY * float(em.get("action_format_errors", 0.0))
    if _STEP_PENALTY:
        shaped -= _STEP_PENALTY * float(em.get("step_count", 0.0))
    return shaped
