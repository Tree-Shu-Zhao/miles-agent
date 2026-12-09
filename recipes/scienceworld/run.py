# pyright: reportMissingImports=false
"""scienceworld recipe launcher: Miles <-> env_loop_agent GRPO on the scienceworld_env environment.

ScienceWorld (the R2S paper's fourth environment): elementary-science text tasks; the model calls the `act` tool once
per turn, and an episode ends on completion or at the 30-step TCOD cap. The science config and episode shape are
alfworld's (itself search_r1's), so curves compare arm-for-arm. Splits are TCOD-aligned (arXiv 2604.24005; see
prepare_data.py): eval = scienceworld_seen (140, our addition) + scienceworld_unseen (134).

Metrics: eval/* is the dense task score (the simulator's best score / 100, TCOD's reward). Success is env/won (the
simulator's completion flag); partial credit is common, so read success rates from won, never from the score.

Needs a gym serving scienceworld_env + env_loop_agent (scripts/start_gym.sh; AGENT_SERVER_URL; JVM setup in
docs/scienceworld_integration.md) and data from recipes/scienceworld/prepare_data.py --model <policy HF dir>. The eval
file must be scienceworld_eval274.jsonl (140 seen then 134 unseen): the per-split slices index into it.

Usage:
    AGENT_SERVER_URL=http://<gym-host>:<port> python run.py --topology colocated_1n
    python run.py --topology async_3n         # expects external ray, 3 nodes
    python run.py --mode debug_rollout_only
    RECIPE=scienceworld scripts/run_local.sh --run-tag <tag> [--topology ...]   # the training entry
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
# The shared launcher lives in this repo's miles_agent package. The training entry
# runs `python3 run.py` from this dir with no PYTHONPATH, so make the repo root
# importable here (the ray actors get it through the runtime env instead).
_REPO_ROOT = str(SCRIPT_DIR.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import miles.utils.external_utils.command_utils as U  # noqa: E402
import typer  # noqa: E402

from miles_agent import launcher  # noqa: E402
from miles_agent.launcher import (  # noqa: E402
    NO_TRANSPORT_FAILURE_FILTER,
    NO_TRANSPORT_FAILURE_NONZERO_STD_FILTER,
    BaseScriptArgs,
    RecipeSpec,
)


@dataclass
class ScriptArgs(BaseScriptArgs):
    # Under MILES_AGENT_RESULTS / MILES_AGENT_DATA (launcher.results_dir / data_path); the entry passes all three.
    save_dir: str = field(default_factory=lambda: launcher.results_dir("scienceworld"))
    prompt_data: str = field(default_factory=lambda: launcher.data_path("scienceworld_train.jsonl"))
    eval_data: str = field(default_factory=lambda: launcher.data_path("scienceworld_eval274.jsonl"))

    rollout_max_response_len: int = 512  # per-turn generation cap: brief deliberation + one action
    # ScienceWorld turns are longer than ALFWorld's (room descriptions, the
    # re-listed action commands and objects; obs capped at 4096 chars), but the
    # paper's episodes stayed far below this (~1.2-1.5k response tokens per
    # episode, no truncation at 32768); flows into the per-sample context limit only.
    rollout_max_context_len: int = 32768
    # Dynamic-batch packing budget for train/logprob passes, pinned at the
    # per-sample context limit like alfworld's (65536 OOMed there: the fp32
    # logits tensor alone is tokens x vocab x 4 B per microbatch).
    train_max_tokens_per_gpu: int = 32768


SPEC = RecipeSpec(
    name="scienceworld",
    # Infrastructure failures (worker respawn -> 500, all JVM slots busy -> 503,
    # gym /run failure) are not env feedback: the group is dropped and
    # re-sampled instead of training the episode as reward 0 (the alfworld
    # decision, 2026-09-03). Env feedback is never filtered.
    filter_path=NO_TRANSPORT_FAILURE_FILTER,
    dapo_filter_path=NO_TRANSPORT_FAILURE_NONZERO_STD_FILTER,
    run_file=__file__,
    # 274-task validation, 1 gen/prompt, temp 1.0. Slice offsets assume
    # prepare_data preserved the split-block ordering (valid_seen first).
    eval_slices=(
        ("scienceworld_seen", "@[0:140]"),
        ("scienceworld_unseen", "@[140:274]"),
    ),
    # 30 model calls per episode under saturation (plus the wait for a free
    # worker JVM) exceeds the 600 s default /run timeout.
    run_timeout_s=1200,
)

cleanup = launcher.cleanup
prepare = launcher.prepare


def execute(args: ScriptArgs):
    launcher.execute(args, SPEC)


@U.dataclass_cli
def main(args: ScriptArgs):
    cleanup()
    if not args.skip_prepare:
        prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
