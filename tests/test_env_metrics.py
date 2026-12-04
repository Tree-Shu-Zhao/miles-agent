"""miles_agent.env_metrics: the env/* means and miles' two log hooks (miles' tracking stubbed), plus the miles lines
the hooks rely on."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from miles_agent import env_metrics

MILES = Path(__file__).resolve().parent.parent / "3rdparty" / "miles"


def _sample(counters):
    return SimpleNamespace(metadata={} if counters is None else {"env_metrics": counters})


def test_env_means_average_over_every_sample():
    samples = [
        _sample({"tool_errors": 2, "run_transport_failed": 1.0}),
        _sample({"tool_errors": 1}),
        _sample(None),  # no counters: counts as 0 for every key
        SimpleNamespace(metadata=None),
    ]
    assert env_metrics.env_means(samples) == {"env/run_transport_failed": 0.25, "env/tool_errors": 0.75}
    assert env_metrics.env_means([_sample(None), _sample({})]) == {}


@pytest.fixture
def logged(monkeypatch):
    """miles.utils.metric_utils.compute_rollout_step (rollout id x 10) and tracking.log, recorded."""
    calls = []
    metric_utils = types.ModuleType("miles.utils.metric_utils")
    metric_utils.compute_rollout_step = lambda args, rollout_id: rollout_id * 10
    tracking_utils = types.ModuleType("miles.utils.tracking_utils")
    tracking_utils.tracking = SimpleNamespace(log=lambda args, metrics, step_key: calls.append((metrics, step_key)))
    modules = {
        "miles": types.ModuleType("miles"),
        "miles.utils": types.ModuleType("miles.utils"),
        "miles.utils.metric_utils": metric_utils,
        "miles.utils.tracking_utils": tracking_utils,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def test_rollout_hook_logs_env_means_next_to_miles_own(logged):
    args = SimpleNamespace(load_debug_rollout_data=False)
    samples = [_sample({"tool_errors": 1}), _sample({"tool_errors": 0, "opd_turns": 4})]
    # False: miles' default rollout logging still runs after the hook
    assert env_metrics.log_rollout_data(3, args, samples, {}, 1.5) is False
    assert logged == [
        ({"rollout/env/opd_turns": 2.0, "rollout/env/tool_errors": 0.5, "rollout/step": 30}, "rollout/step")
    ]
    # no counters, or a replay of saved rollout data (miles' own logging skips it too): nothing logged
    logged.clear()
    assert env_metrics.log_rollout_data(3, args, [_sample(None)], {}, 1.5) is False
    replay = SimpleNamespace(load_debug_rollout_data=True)
    assert env_metrics.log_rollout_data(3, replay, samples, {}, 1.5) is False
    assert logged == []


def test_eval_hook_logs_env_means_per_dataset(logged):
    data = {
        "alfworld": {"rewards": [1.0, 0.0], "samples": [_sample({"won": 1.0}), _sample({"won": 0.0})]},
        "no_samples": {"rewards": [1.0]},
        "no_counters": {"rewards": [0.0], "samples": [_sample(None)]},
    }
    assert env_metrics.log_eval_rollout_data(2, SimpleNamespace(), data, None) is False
    assert logged == [({"eval/alfworld/env/won": 0.5, "eval/step": 20}, "eval/step")]
    logged.clear()
    assert env_metrics.log_eval_rollout_data(2, SimpleNamespace(), {"x": {"rewards": []}}, None) is False
    assert logged == []


def test_miles_calls_the_log_hooks_as_they_expect():
    """The miles lines the hooks depend on: both hooks called with the hook config (every rollout arg) and their
    return value deciding whether miles' own logging is skipped; a training row's step key; tracking.log ignoring
    the args; compute_rollout_step's signature."""
    metrics = MILES / "miles" / "ray" / "rollout" / "metrics.py"
    if not metrics.is_file():
        pytest.skip("3rdparty/miles not checked out")
    src = metrics.read_text()
    assert "if (x := args.custom_rollout_log_function_path) is not None:" in src
    assert "if custom_log_func(rollout_id, fn_args, samples, rollout_extra_metrics, rollout_time):" in src
    assert "if (x := args.custom_eval_rollout_log_function_path) is not None:" in src
    assert "if custom_log_func(rollout_id, fn_args, data, extra_metrics):" in src
    assert "fn_args = compute_custom_function_config(args, x)" in src
    assert 'step_name="rollout/step",' in src and 'log_dict["eval/step"] = step' in src
    assert "    if args.load_debug_rollout_data:\n        return\n" in src
    assert "def compute_rollout_step(args, rollout_id):" in (MILES / "miles" / "utils" / "metric_utils.py").read_text()
    tracking = (MILES / "miles" / "utils" / "tracking_utils" / "tracking.py").read_text()
    assert "def log(args, metrics, step_key: str):" in tracking
