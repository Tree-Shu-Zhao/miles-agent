"""Dynamic-sampling filters for the env recipes (--dynamic-sampling-filter-path).

These wrap miles' stock filters because these recipes' Sample.reward is a dict ({"env", "train"}) and is None for an
unscored sample, which would crash the stock filter (and, under fully-async, the rollout worker loop). Dropped groups
are replaced with fresh prompts, not recycled.

check_no_aborted_no_transport_failure*: a group with a transport failure (a /run that failed for infrastructure
reasons: metadata["env_metrics"]["run_transport_failed"], scored 0.0 by reward_routing) is dropped and resampled,
because that 0.0 is not environment feedback. Genuine env feedback is never filtered.
"""

from miles.rollout.filter_hub.base_types import DynamicFilterOutput
from miles.rollout.filter_hub.dynamic_sampling_filters import (
    check_no_aborted,
    check_reward_nonzero_std,
)


def _flatten(samples):
    for s in samples:
        if isinstance(s, list):
            yield from s
        else:
            yield s


def _has_transport_failure(sample) -> bool:
    metadata = getattr(sample, "metadata", None) or {}
    return bool((metadata.get("env_metrics") or {}).get("run_transport_failed"))


def _nonzero_std(args, samples, **kwargs):
    if any(s.get_reward_value(args) is None for s in _flatten(samples)):
        return DynamicFilterOutput(keep=False, reason="group_has_none_reward")
    return check_reward_nonzero_std(args, samples, **kwargs)


def check_no_aborted_nonzero_std(args, samples, **kwargs):
    """DAPO: drop aborted groups, None-reward groups and zero-reward-std groups."""
    out = check_no_aborted(args, samples, **kwargs)
    if not out.keep:
        return out
    return _nonzero_std(args, samples, **kwargs)


def check_no_aborted_no_transport_failure(args, samples, **kwargs):
    """GRPO/GSPO/PPO: drop aborted groups and groups with an infrastructure failure."""
    out = check_no_aborted(args, samples, **kwargs)
    if not out.keep:
        return out
    if any(_has_transport_failure(s) for s in _flatten(samples)):
        return DynamicFilterOutput(keep=False, reason="group_has_transport_failure")
    return DynamicFilterOutput(keep=True)


def check_no_aborted_no_transport_failure_nonzero_std(args, samples, **kwargs):
    """DAPO on top of the transport-failure drop."""
    out = check_no_aborted_no_transport_failure(args, samples, **kwargs)
    if not out.keep:
        return out
    return _nonzero_std(args, samples, **kwargs)
