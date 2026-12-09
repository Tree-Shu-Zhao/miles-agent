"""env/* metrics: the per-episode environment counters, averaged over the samples and logged beside miles' own.

Wired via launcher.ENV_METRICS_ARGS (miles' --custom-rollout-log-function-path and
--custom-eval-rollout-log-function-path); both return False, so miles' default logging still runs.

Producers put numbers in sample.metadata["env_metrics"] (agent_bridge: the agent's counters and run_transport_failed;
the OPD generate hook: opd_*). Each key is a mean over all samples (a missing key counts as 0), logged as
rollout/env/<key> and eval/<dataset>/env/<key>.

Caveat: verified on session-server v1 only; under --use-session-server v2, check that env_metrics reaches the samples.
"""

import logging
from typing import Any

from miles_agent import tv_writer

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
    if not args.load_debug_rollout_data:
        tv_writer.on_rollout(rollout_id, args, samples)  # a no-op unless TV_DIR is set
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
