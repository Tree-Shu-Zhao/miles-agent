"""Training episodes for trajectory-viewer (the post-training dashboard), written in its contract v1.

Switch: the TV_DIR env var (the launcher's --tv-dir exports it, with TV_RUN_ID, to the actors). Unset, every function
here is a no-op. Set, each training rollout step writes, under TV_DIR:

  run.json                                  once: run id, trainer, W&B run, the flat args (tv.run/1)
  data/step_NNNNNN.<writer>.jsonl.zst       every episode of the step, kept and dropped groups alike (tv.trajectory/1)
  step_NNNNNN.manifest.json                 after the data file: which files the step has and their record counts

Each file is written to a .tmp name and renamed, so a shipper (trajectory-viewer's tv-ship) never reads half a file.
The step is miles' rollout/step (compute_rollout_step), the key the dashboard joins W&B scalars on.

Hooks:
  env_metrics.log_rollout_data calls on_rollout(rollout_id, args, samples) with the step's training samples;
  dapo_filter's filters call record_drop(samples, reason) for each group they drop, held until the next on_rollout
  (the filters and the log hook both run in the rollout manager's process).

The writing happens on one background thread; a failure is logged and never reaches training.
No miles imports at module level: this loads on CPU-only machines and in tests.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import re
import socket
import threading
import time
from typing import Any, Iterable

logger = logging.getLogger(__name__)

SCHEMA_RUN = "tv.run/1"
SCHEMA_STEP = "tv.step/1"
SCHEMA_TRAJ = "tv.trajectory/1"
TRANSCRIPT_KEY = "transcript"  # agent_bridge.TRANSCRIPT_KEY (not imported: agent_bridge imports httpx)
# trial_server.EXIT_NAMES -> the contract's termination
EXIT_TERMINATION = {
    "exit_submitted": "submitted",
    "exit_limit": "max_turns",
    "exit_context": "context_overflow",
    "exit_command_timeout": "command_timeout",
    "exit_timeout": "timeout",
}
# the reasons miles' filters (common_filters) and dapo_filter give -> the contract's drop_reason
DROP_REASONS = {
    "group_has_transport_failure": "transport_failed",
    "group_has_aborted": "aborted",
    "group_has_none_reward": "other:none_reward",
    "group_has_missing_reward": "other:missing_reward",
}

_lock = threading.Lock()
_drops: list[tuple[str, list[Any]]] = []
_jobs: "queue.Queue[tuple[str, Any] | None]" = queue.Queue(maxsize=8)
_thread: threading.Thread | None = None
_run_written = False


def tv_dir() -> str | None:
    return os.environ.get("TV_DIR") or None


def enabled() -> bool:
    return tv_dir() is not None


def writer_name() -> str:
    return f"{socket.gethostname().split('.')[0]}-{os.getpid()}".replace("_", "-")


# ---------------------------------------------------------------- samples -> records

def _samples(items: Iterable[Any]) -> Iterable[Any]:
    for item in items:
        if isinstance(item, list):
            yield from _samples(item)
        else:
            yield item


def _groups(data: list[Any]) -> list[list[Any]]:
    """The step's groups: miles hands either groups (lists) or flat samples (grouped by rollout and group index)."""
    if data and all(isinstance(g, list) for g in data):
        return [list(_samples(g)) for g in data]
    by: dict[tuple, list[Any]] = {}
    for s in _samples(data):
        by.setdefault((getattr(s, "rollout_id", None), getattr(s, "group_index", None)), []).append(s)
    return list(by.values())


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _reward(sample: Any) -> tuple[float | None, dict | None]:
    """The env score (agent_bridge puts it in metadata["reward"]) and, when Sample.reward is a dict, its parts."""
    metadata = getattr(sample, "metadata", None) or {}
    raw = getattr(sample, "reward", None)
    parts = {k: v for k, v in raw.items() if _number(v) is not None} if isinstance(raw, dict) else None
    for value in (metadata.get("reward"), (raw or {}).get("env") if isinstance(raw, dict) else raw):
        if _number(value) is not None:
            return _number(value), parts
    return None, parts


def _status(sample: Any) -> str | None:
    status = getattr(sample, "status", None)
    return getattr(status, "value", status) if status is not None else None


def _termination(sample: Any, env: dict) -> str | None:
    status = _status(sample)
    if status == "aborted":
        return "aborted"
    if env.get("run_transport_failed"):
        return "env_error"
    for key, name in EXIT_TERMINATION.items():
        if env.get(key):
            return name
    if status == "truncated":
        return "truncated"
    return None


def _policy_version(sample: Any) -> int | None:
    """The oldest weight version any of the episode's model calls used (async rollouts mix versions)."""
    versions = []
    for call in getattr(sample, "weight_versions", None) or []:
        for span in getattr(call, "spans", None) or []:
            try:
                versions.append(int(getattr(span, "version", None)))
            except (TypeError, ValueError):
                continue
    return min(versions) if versions else None


def _task(sample: Any, metadata: dict) -> str:
    for key in ("instance_id", "task_id", "task"):
        if isinstance(metadata.get(key), (str, int)):
            return str(metadata[key])
    label = getattr(sample, "label", None)
    return str(label) if label is not None else "unknown"


def _messages(metadata: dict) -> list | None:
    msgs = metadata.get(TRANSCRIPT_KEY)
    return msgs if isinstance(msgs, list) else None


def record(sample: Any, *, run_id: str, step: int, group_id: str, sample_index: int, group_size: int,
           kept: bool, drop_reason: str | None) -> dict:
    metadata = getattr(sample, "metadata", None) or {}
    env = {k: v for k, v in (metadata.get("env_metrics") or {}).items() if _number(v) is not None}
    reward, parts = _reward(sample)
    tokens = getattr(sample, "tokens", None) or []
    response = int(getattr(sample, "response_length", 0) or 0)
    timing = {"total_s": env.get("trial_s"), "model_s": None, "env_s": None}
    if env.get("agent_s") is not None and env.get("trial_s") is not None:
        timing["env_s"] = max(float(env["trial_s"]) - float(env["agent_s"]), 0.0)
    return {
        "schema": SCHEMA_TRAJ,
        "run_id": run_id,
        "step": int(step),
        "policy_version": _policy_version(sample),
        "group_id": group_id,
        "sample_index": sample_index,
        "group_size": group_size,
        "task_id": _task(sample, metadata),
        "env": metadata.get("env") or os.environ.get("TV_ENV") or None,
        "dataset": metadata.get("dataset_name") or None,
        "kept": kept,
        "drop_reason": drop_reason,
        "reward": reward,
        "reward_components": parts or None,
        "termination": _termination(sample, env),
        "timing": timing,
        "tokens": {"prompt": max(len(tokens) - response, 0) if tokens else None, "response": response},
        "messages": _messages(metadata),
        "extra": {"status": _status(sample), "env_metrics": env, "rollout_id": getattr(sample, "rollout_id", None),
                  "index": getattr(sample, "index", None)},
    }


def _drop_reason(reason: str | None, samples: list[Any], args: Any) -> str:
    if reason in DROP_REASONS:
        return DROP_REASONS[reason]
    if reason and "std" in reason:  # check_reward_nonzero_std: every reward the same
        rewards = [_reward(s)[0] for s in samples]
        if rewards and all(r is not None and r <= 0 for r in rewards):
            return "all_zero"
        if rewards and all(r is not None and r >= 1 for r in rewards):
            return "all_one"
    return f"other:{reason or 'unknown'}"


# ---------------------------------------------------------------- hooks

def record_drop(samples: list[Any], reason: str | None) -> None:
    """A dynamic filter dropped this group: hold it for the next step's file."""
    if not enabled():
        return
    try:
        with _lock:
            _drops.append((reason or "unknown", list(_samples(samples))))
    except Exception:  # never reach training
        logger.exception("tv_writer: record_drop failed")


def on_rollout(rollout_id: int, args: Any, samples: list[Any]) -> None:
    """The step's training samples, and the groups dropped since the last step: one data file and its manifest."""
    if not enabled():
        return
    try:
        from miles.utils.metric_utils import compute_rollout_step

        step = int(compute_rollout_step(args, rollout_id))
    except Exception:
        step = int(rollout_id)
    try:
        run_id = os.environ.get("TV_RUN_ID") or "run"
        with _lock:
            drops, _drops[:] = list(_drops), []
        recs = []
        for g, group in enumerate(_groups(samples)):
            gid = _group_id(group, step, g, "k")
            for i, s in enumerate(group):
                recs.append(record(s, run_id=run_id, step=step, group_id=gid, sample_index=i, group_size=len(group),
                                   kept=True, drop_reason=None))
        for g, (reason, group) in enumerate(drops):
            gid = _group_id(group, step, g, "d")
            why = _drop_reason(reason, group, args)
            for i, s in enumerate(group):
                recs.append(record(s, run_id=run_id, step=step, group_id=gid, sample_index=i, group_size=len(group),
                                   kept=False, drop_reason=why))
        meta = {"kept_groups": len(_groups(samples)), "dropped_groups": len(drops)}
        if not _run_written:
            _submit("run", _run_json(run_id, args))
        _submit("step", (step, recs, meta))
    except Exception:
        logger.exception("tv_writer: on_rollout %s failed", rollout_id)


def _group_id(group: list[Any], step: int, g: int, kind: str) -> str:
    first = group[0] if group else None
    rid, gi = getattr(first, "rollout_id", None), getattr(first, "group_index", None)
    return f"{rid}.{gi}" if rid is not None and gi is not None else f"{step}.{kind}{g}"


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


# args never copied into run.json: credentials (miles has --wandb-key, and recipes pass tokens)
_SECRET = re.compile(r"(^|_)(key|token|secret|password|passwd|credential|apikey)($|_)", re.I)


def _config(args: Any) -> dict:
    items = vars(args).items() if hasattr(args, "__dict__") else ()
    return {k: _jsonable(v) for k, v in sorted(items) if not _SECRET.search(k)}


def _wandb(args: Any) -> dict | None:
    """The W&B run the dashboard reads scalars from: the live run of this process, else miles' --wandb-* args."""
    try:
        import wandb

        if wandb.run is not None:
            return {"base_url": str(wandb.run.settings.base_url), "entity": wandb.run.entity,
                    "project": wandb.run.project, "run": wandb.run.id}
    except Exception:
        pass
    run, project = getattr(args, "wandb_run_id", None), getattr(args, "wandb_project", None)
    if not (run and project):
        return None
    return {"base_url": getattr(args, "wandb_host", None) or os.environ.get("WANDB_BASE_URL") or "https://api.wandb.ai",
            "entity": getattr(args, "wandb_team", None) or os.environ.get("WANDB_ENTITY"), "project": project,
            "run": run}


def _run_json(run_id: str, args: Any) -> dict:
    config = _config(args)
    run: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "run_id": run_id,
        "name": os.environ.get("TV_RUN_NAME") or run_id,
        "trainer": {"name": "miles", "profile": "miles"},
        "status": "running",
        "config": config,
    }
    if os.environ.get("TV_REFERENCE"):
        run["reference"] = os.environ["TV_REFERENCE"]
    job = {"cluster": os.environ.get("TV_CLUSTER"), "job_id": os.environ.get("TV_JOB_ID")}
    if any(job.values()):
        run["jobs"] = [job]
    if wb := _wandb(args):
        run["wandb"] = wb
    return run


# ---------------------------------------------------------------- the writing thread

def _submit(kind: str, payload: Any) -> None:
    global _thread, _run_written
    if kind == "run":
        _run_written = True
    if _thread is None:
        _thread = threading.Thread(target=_loop, name="tv-writer", daemon=True)
        _thread.start()
        atexit.register(flush)
    try:
        _jobs.put((kind, payload), timeout=60)
    except queue.Full:
        logger.error("tv_writer: writer behind by %d steps; step dropped", _jobs.qsize())


def flush(timeout: float = 120.0) -> None:
    """Wait for the queued files (tests; atexit)."""
    if _thread is None:
        return
    deadline = time.monotonic() + timeout
    while _jobs.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.05)


def _loop() -> None:
    while True:
        job = _jobs.get()
        try:
            if job is None:
                return
            kind, payload = job
            root = tv_dir()
            if root is None:
                continue
            if kind == "run":
                _atomic(os.path.join(root, "run.json"), json.dumps(payload, ensure_ascii=False).encode())
            else:
                _write_step(root, *payload)
        except Exception:
            logger.exception("tv_writer: write failed")
        finally:
            _jobs.task_done()


def _write_step(root: str, step: int, recs: list[dict], meta: dict) -> None:
    t0 = time.monotonic()
    body = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in recs).encode()
    try:
        import zstandard

        body, ext = zstandard.ZstdCompressor(level=3, threads=2).compress(body), ".jsonl.zst"
    except ImportError:
        ext = ".jsonl"
    name = f"data/step_{step:06d}.{writer_name()}{ext}"
    _atomic(os.path.join(root, name), body)
    manifest = {"schema": SCHEMA_STEP, "step": step, "files": {name: len(recs)}, "groups": meta,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "wall_s": round(time.monotonic() - t0, 3)}
    _atomic(os.path.join(root, f"step_{step:06d}.manifest.json"), json.dumps(manifest).encode())


def _atomic(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
