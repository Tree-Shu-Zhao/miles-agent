"""search_r1 reward shaping: format + budget terms on top of the env score.

Plugged in via REWARD_SHAPING_PATH=reward.shape (set by run.py). The budget term counts the calls tool_call_agent
reports (env_metrics.tool_call_count), never markup in the response text. Both coefficients default 0, so shape is
the identity:

    REWARD_FORMAT_COEF   + coef if the response carries a parseable <answer>...</answer> tag
    REWARD_BUDGET_COEF   - coef per tool call the model issued
"""

import os
import re

_FORMAT_COEF = float(os.getenv("REWARD_FORMAT_COEF", "0"))
_BUDGET_COEF = float(os.getenv("REWARD_BUDGET_COEF", "0"))

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def shape(env_score: float, sample) -> float:
    """sample is a miles Sample; only .response and .metadata are read."""
    response = sample.response or ""
    shaped = env_score
    if _FORMAT_COEF:
        shaped += _FORMAT_COEF * float(_ANSWER_RE.search(response) is not None)
    if _BUDGET_COEF:
        shaped -= _BUDGET_COEF * float(sample.metadata.get("env_metrics", {}).get("tool_call_count", 0.0))
    return shaped
