"""recipes/tmax/prepare.py rows: the rows of the tasks whose image the list has (--images, the store's image list),
in name order or in the order of the image list the store was imported from (--order). A store that holds none of
the tasks' images is a FATAL, not a rows file of 0 rows."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# prepare.py's own imports are the stdlib's (harbor and miles_harbor are imported inside write_tasks and write_rows),
# so the module loads anywhere; the tests that call write_rows take the `harbor` fixture
spec = importlib.util.spec_from_file_location("_tmax_prepare", REPO / "recipes" / "tmax" / "prepare.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


@pytest.fixture
def harbor():
    """write_rows imports harbor and miles_harbor.rows: skipped where harbor is not importable (a machine without
    the Harbor venv); the cluster's CPU job runs these tests."""
    pytest.importorskip("harbor")
    miles_harbor = str(REPO / "gym_root" / "miles_harbor")
    if miles_harbor not in sys.path:
        sys.path.insert(0, miles_harbor)


def write_task(root: Path, name: str, image: str) -> None:
    task = root / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    (task / "instruction.md").write_text(f"Do {name}.\n")
    (task / "task.toml").write_text(f'[environment]\ndocker_image = "{image}"\n')


def ids(path: Path) -> list[str]:
    return [json.loads(line)["metadata"]["instance_id"] for line in path.read_text().splitlines()]


def test_rows_follow_the_import_order_and_grow_as_the_store_does(tmp_path, harbor):
    dataset = tmp_path / "tasks"
    for name, image in (("t1", "org/i:c"), ("t2", "org/i:a"), ("t3", "org/i:b"), ("t4", "org/i:a"), ("t5", "org/i:d")):
        write_task(dataset, name, image)
    order = tmp_path / "images.txt"
    order.write_text("org/i:a\norg/i:b\norg/i:c\norg/i:d\n")
    store = tmp_path / "store_images.txt"  # the images the store holds
    store.write_text("org/i:c\norg/i:a\n")
    counts = prepare.write_rows(dataset, store, tmp_path / "plain.jsonl", 64)
    assert counts == {"rows": 3, "no_image": 2} and ids(tmp_path / "plain.jsonl") == ["t1", "t2", "t4"]
    row = json.loads((tmp_path / "plain.jsonl").read_text().splitlines()[0])
    assert row["metadata"] == {"instance_id": "t1", "max_episode_steps": 64} and row["prompt"] == "Do t1.\n"
    # in the list's order (an image's tasks by name); the store a step further on: the same rows, then its new ones
    prepare.write_rows(dataset, store, tmp_path / "first.jsonl", 64, order)
    store.write_text("org/i:c\norg/i:a\norg/i:d\n")
    prepare.write_rows(dataset, store, tmp_path / "later.jsonl", 64, order)
    assert ids(tmp_path / "first.jsonl") == ["t2", "t4", "t1"]
    assert ids(tmp_path / "later.jsonl") == ["t2", "t4", "t1", "t5"]
    # an image the list lacks: last
    order.write_text("org/i:c\n")
    prepare.write_rows(dataset, store, tmp_path / "unlisted.jsonl", 64, order)
    assert ids(tmp_path / "unlisted.jsonl") == ["t1", "t2", "t4", "t5"]


def test_rows_fatal_on_a_store_without_a_task(tmp_path, harbor):
    """A store that holds none of the tasks' images has nothing to serve: a FATAL of the prepare step, before any file
    is written, never a rows file of 0 rows (exit 0) that the trial server refuses later."""
    dataset = tmp_path / "tasks"
    for name, image in (("t1", "org/i:c"), ("t2", "org/i:a")):
        write_task(dataset, name, image)
    # a store with none of the tasks' images
    other = tmp_path / "other_images.txt"
    other.write_text("org/j:z\n")
    with pytest.raises(SystemExit, match="nothing to write") as e:
        prepare.write_rows(dataset, other, tmp_path / "none.jsonl", 64)
    assert str(e.value).startswith("FATAL: no task of ") and "(2 tasks without an image)" in str(e.value)
    assert not (tmp_path / "none.jsonl").exists()
    # a dataset without a task
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no task dir with a task.toml"):
        prepare.write_rows(tmp_path / "empty", other, tmp_path / "none.jsonl", 64)


V11_IMAGE = "hamishi740/swerl-tmax-v3:618e344e0172"
# a v1.1 task.toml as the release has it (its metadata cut short); the tests' timeout not yet the training one
V11_TOML = f"""\
schema_version = "1.1"

[task]
name = "tmax/task_000000_c19dda5b-v1.1"
description = "developer bisecting a regression across 200 commits"

[metadata]
task_id = "task_000000_c19dda5b"
original_image = "{V11_IMAGE}"
architecture = "linux/amd64"
docker_image = "{V11_IMAGE}"

[agent]
timeout_sec = 600.0
user = "root"

[verifier]
timeout_sec = 900.0
user = "root"

[environment]
workdir = "/app"
cpus = 1
memory_mb = 2048
allow_internet = true
"""
V11_DOCKERFILE = (
    f"FROM {V11_IMAGE}\nUSER root\n"
    "RUN mkdir -p /workspace /output /logs/verifier /root && ([ -d /app ] || ln -sf /workspace /app)\nWORKDIR /app\n"
)


def write_v11_task(source: Path, task_id: str, toml: str = V11_TOML, dockerfile: str = V11_DOCKERFILE) -> Path:
    task = source / task_id
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "tests" / "test.sh").write_text("#!/bin/bash\nmkdir -p /logs/verifier\n")
    (task / "instruction.md").write_text("Bisect it.\n")
    (task / "setup.sh").write_text("#!/bin/bash\napt-get install -y gcc\n")
    (task / "task.toml").write_text(toml)
    (task / "environment" / "Dockerfile").write_text(dockerfile)
    (task / "environment" / "docker-compose.yaml").write_text("services:\n  main:\n    platform: linux/amd64\n")
    return task


def test_v11_tasks_keep_the_release_but_name_the_image_and_overlay_its_dockerfile(tmp_path, harbor):
    import tomllib

    from miles_harbor.opensandbox_env import why_unrunnable

    write_v11_task(tmp_path / "src", "task_000000_c19dda5b")
    out = tmp_path / "tasks"
    assert prepare.write_v11_tasks(tmp_path / "src", out) == {"tasks": 1}
    task = out / "task_000000_c19dda5b-v1.1"  # as Harbor names it: the trial server finds it by its dir
    assert sorted(str(p.relative_to(task)) for p in task.rglob("*") if p.is_file()) == [
        "environment/Dockerfile",
        "instruction.md",
        "task.toml",
        "tests/test.sh",
    ]
    assert (task / "environment" / "Dockerfile").read_text() == V11_DOCKERFILE
    written = (task / "task.toml").read_text()
    config, published = tomllib.loads(written), tomllib.loads(V11_TOML)
    assert config["environment"]["docker_image"] == V11_IMAGE and config["verifier"]["timeout_sec"] == 600.0
    config["environment"].pop("docker_image")
    config["verifier"]["timeout_sec"] = 900.0
    assert config == published  # 2 GB, 1 CPU, internet on, the agent's 600 s: as published
    assert why_unrunnable(task) is None
    # the rows: the task by its Harbor name, its image the task.toml's
    (tmp_path / "store.txt").write_text(f"docker://{V11_IMAGE}\n")
    assert prepare.write_rows(out, tmp_path / "store.txt", tmp_path / "rows.jsonl", 64) == {"rows": 1, "no_image": 0}
    assert ids(tmp_path / "rows.jsonl") == ["task_000000_c19dda5b-v1.1"]


def test_v11_tasks_fatal_on_what_is_not_the_release(tmp_path, harbor):
    cases = {
        "build": dict(dockerfile=V11_DOCKERFILE + "COPY x /x\n"),
        "image": dict(dockerfile=V11_DOCKERFILE.replace(V11_IMAGE, "other/img:1")),
        "named": dict(),  # a dir its [task] name does not name
        "has-image": dict(toml=V11_TOML + 'docker_image = "x"\n'),
    }
    whys = {"build": "no overlay", "image": "no overlay", "named": "is not tmax/named-v1.1", "has-image": "expected"}
    for case, kwargs in cases.items():
        write_v11_task(tmp_path / case, "named" if case == "named" else "task_000000_c19dda5b", **kwargs)
        with pytest.raises(ValueError, match=whys[case]):
            prepare.write_v11_tasks(tmp_path / case, tmp_path / f"out-{case}")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="FATAL: no task dir"):
        prepare.write_v11_tasks(tmp_path / "empty", tmp_path / "out-empty")
