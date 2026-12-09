"""miles_agent.tv_writer: a step's episodes, kept and dropped, written in trajectory-viewer's contract v1."""

import json
from enum import Enum
from types import SimpleNamespace

import pytest

from miles_agent import tv_writer


class Status(Enum):
    COMPLETED = "completed"
    TRUNCATED = "truncated"
    ABORTED = "aborted"


def _sample(reward, *, group, index, exit_key="exit_submitted", status=Status.COMPLETED, transport=0.0, chat=True,
            version="7"):
    return SimpleNamespace(
        rollout_id=41,
        group_index=group,
        index=index,
        label=None,
        status=status,
        reward={"env": reward, "train": reward},
        tokens=list(range(130)),
        response_length=100,
        weight_versions=[SimpleNamespace(spans=[SimpleNamespace(version=version, abs_start=0, abs_end=10)])],
        metadata={
            "instance_id": f"task-{group}",
            "reward": reward,
            "env_metrics": {exit_key: 1.0, "run_transport_failed": transport, "trial_s": 90.0, "agent_s": 60.0},
            "transcript": [{"role": "user", "content": "fix it"}, {"role": "assistant", "content": "done"}]
            if chat else None,
        },
    )


@pytest.fixture
def tv(tmp_path, monkeypatch):
    monkeypatch.setenv("TV_DIR", str(tmp_path))
    monkeypatch.setenv("TV_RUN_ID", "miles-tmax11-test")
    monkeypatch.setenv("TV_REFERENCE", "tmax-v1.1")
    monkeypatch.setattr(tv_writer, "_run_written", False)
    monkeypatch.setattr(tv_writer, "_drops", [])
    return tmp_path


def _read(path):
    data = path.read_bytes()
    if path.name.endswith(".zst"):
        import zstandard

        data = zstandard.ZstdDecompressor().decompressobj().decompress(data)
    return [json.loads(line) for line in data.decode().splitlines()]


ARGS = SimpleNamespace(
    wandb_always_use_train_step=False, rollout_batch_size=8, n_samples_per_prompt=2, global_batch_size=16,
    wandb_key="must-not-leak", hf_token="must-not-leak-either", wandb_project="miles-tmax_run", wandb_run_id="abc123",
    wandb_team="team", wandb_host="https://wandb.example", grpo_std_normalization=False, max_tokens_per_gpu=9000,
)


def test_a_step_writes_kept_and_dropped_groups_then_its_manifest(tv):
    kept = [[_sample(1.0, group=0, index=0), _sample(0.0, group=0, index=1, exit_key="exit_limit")],
            [_sample(1.0, group=1, index=2, status=Status.TRUNCATED, exit_key="none"),
             _sample(0.0, group=1, index=3, chat=False)]]
    tv_writer.record_drop([_sample(0.0, group=5, index=10, transport=1.0), _sample(0.0, group=5, index=11)],
                          "group_has_transport_failure")
    tv_writer.record_drop([[_sample(0.0, group=6, index=12), _sample(0.0, group=6, index=13)]], "zero_std_0.0")
    tv_writer.on_rollout(41, ARGS, kept)
    tv_writer.flush()

    run = json.loads((tv / "run.json").read_text())
    assert run["schema"] == "tv.run/1" and run["run_id"] == "miles-tmax11-test" and run["reference"] == "tmax-v1.1"
    assert "wandb_key" not in run["config"] and "hf_token" not in run["config"]
    assert "must-not-leak" not in (tv / "run.json").read_text()
    assert run["config"]["max_tokens_per_gpu"] == 9000
    assert run["wandb"] == {"base_url": "https://wandb.example", "entity": "team", "project": "miles-tmax_run",
                            "run": "abc123"}

    manifest = json.loads((tv / "step_000041.manifest.json").read_text())
    assert manifest["schema"] == "tv.step/1" and manifest["step"] == 41
    assert manifest["groups"] == {"kept_groups": 2, "dropped_groups": 2}
    [(name, count)] = manifest["files"].items()
    assert name.startswith("data/step_000041.") and count == 8
    recs = _read(tv / name)
    assert len(recs) == 8 and all(r["schema"] == "tv.trajectory/1" and r["step"] == 41 for r in recs)

    by = {(r["group_id"], r["sample_index"]): r for r in recs}
    first = by[("41.0", 0)]
    assert first["kept"] is True and first["drop_reason"] is None and first["task_id"] == "task-0"
    assert first["reward"] == 1.0 and first["termination"] == "submitted" and first["policy_version"] == 7
    assert first["tokens"] == {"prompt": 30, "response": 100} and first["group_size"] == 2
    assert first["timing"]["total_s"] == 90.0 and first["timing"]["env_s"] == 30.0
    assert first["messages"][1]["content"] == "done"
    assert by[("41.0", 1)]["termination"] == "max_turns"
    assert by[("41.1", 0)]["termination"] == "truncated"
    assert by[("41.1", 1)]["messages"] is None
    dropped = [r for r in recs if not r["kept"]]
    assert sorted({r["drop_reason"] for r in dropped}) == ["all_zero", "transport_failed"]
    assert {r["termination"] for r in dropped if r["drop_reason"] == "transport_failed"} == {"env_error", "submitted"}

    # the drops went with that step: the next step has only its own groups, and run.json is written once
    (tv / "run.json").unlink()
    tv_writer.on_rollout(42, ARGS, [_sample(1.0, group=0, index=0)])
    tv_writer.flush()
    assert json.loads((tv / "step_000042.manifest.json").read_text())["groups"] == {"kept_groups": 1,
                                                                                      "dropped_groups": 0}
    assert not (tv / "run.json").exists()
    assert not list(tv.rglob("*.tmp"))


def test_off_without_tv_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("TV_DIR", raising=False)
    monkeypatch.setattr(tv_writer, "_drops", [])
    tv_writer.record_drop([_sample(0.0, group=0, index=0)], "zero_std_0.0")
    tv_writer.on_rollout(1, ARGS, [_sample(1.0, group=0, index=0)])
    assert tv_writer._drops == []
    assert list(tmp_path.iterdir()) == []


def test_a_bad_sample_never_reaches_training(tv, caplog):
    tv_writer.on_rollout(3, ARGS, [object()])  # no metadata, no tokens: still a record, no exception
    tv_writer.on_rollout(4, None, None)  # nothing usable: logged, not raised
    tv_writer.flush()
    assert (tv / "step_000003.manifest.json").exists()


def test_flat_samples_are_grouped_by_rollout_and_group_index(tv):
    flat = [_sample(1.0, group=g, index=i) for i, g in enumerate([0, 0, 1, 1, 1])]
    tv_writer.on_rollout(9, ARGS, flat)
    tv_writer.flush()
    manifest = json.loads((tv / "step_000009.manifest.json").read_text())
    recs = _read(tv / next(iter(manifest["files"])))
    assert sorted({(r["group_id"], r["group_size"]) for r in recs}) == [("41.0", 2), ("41.1", 3)]
