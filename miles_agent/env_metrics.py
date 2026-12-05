"""env/* metrics: the environment counters each episode reports, averaged over the samples and logged next to
miles' own rollout and eval metrics (launcher.ENV_METRICS_ARGS: miles' --custom-rollout-log-function-path and
--custom-eval-rollout-log-function-path; both return False, so miles' default logging still runs after them).

Producers fill sample.metadata["env_metrics"] with numbers. In this repo:
  - agent_bridge forwards the agent's counters (gym_root's tool_call_agent: policy_400_truncated, tool_errors) and
    sets run_transport_failed=1 when the /run call itself failed. Without that counter, a failed call would be
    a silent 0.0 reward that looks like a wrong answer.
  - the OPD generate hook adds its opd_* turn and teacher-scoring metrics.
Every key is a mean over the full sample set; a sample without the key counts as 0. Names:
  - training rollouts: rollout/env/<key> against rollout/step;
  - evaluations: eval/<dataset>/env/<key> against eval/step.
Before the miles v0.2.0 bump, miles-env-metrics.patch logged the same names from inside miles.

Caveat: verified on session-server v1, where the agent's metadata is merged into the sample driver-side. Under
--use-session-server v2 the server merges the agent's metadata, so check that env_metrics reaches the samples
before relying on env/* there.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def env_means(samples: list[Any]) -> dict[str, float]:
    """{"env/<key>": mean over ``samples``} for every key any sample's metadata["env_metrics"] carries."""
    counters = [(sample.metadata or {}).get("env_metrics") or {} for sample in samples]
    keys = sorted({key for c in counters for key in c})
    return {f"env/{key}": sum(float(c.get(key, 0)) for c in counters) / len(counters) for key in keys}


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """--custom-rollout-log-function-path: rollout/env/* for one training rollout."""
    if not args.load_debug_rollout_data and (means := env_means(samples)):
        _log(args, rollout_id, {f"rollout/{key}": value for key, value in means.items()}, step_key="rollout/step")
    return False


def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool:
    """--custom-eval-rollout-log-function-path: eval/<dataset>/env/* for one evaluation."""
    metrics = {}
    for dataset, result in data.items():
        if samples := result.get("samples"):
            metrics |= {f"eval/{dataset}/{key}": value for key, value in env_means(samples).items()}
    if metrics:
        _log(args, rollout_id, metrics, step_key="eval/step")
    return False


def _log(args, rollout_id: int, metrics: dict[str, float], *, step_key: str) -> None:
    # miles imports here: the module's pure part (env_means) loads without miles
    from miles.utils.metric_utils import compute_rollout_step
    from miles.utils.tracking_utils import tracking

    row = {**metrics, step_key: compute_rollout_step(args, rollout_id)}
    logger.info(f"env metrics {rollout_id}: {row}")  # next to miles' own `perf <id>:` / `eval <id>:` lines
    tracking.log(args, row, step_key=step_key)
