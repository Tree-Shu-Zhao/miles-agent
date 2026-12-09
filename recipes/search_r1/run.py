# pyright: reportMissingImports=false
"""search_r1 recipe launcher: Miles <-> tool_call_agent GRPO on the wiki_search environment.

A cross-framework alignment run: the config follows the protocol the nemo-rl and slime baselines share, with two
documented deviations (eps-clip-high 0.28, adam-beta2 0.98; see miles_agent/launcher.py). 64 prompts x 8 samples,
1024 tokens a turn, context 16384, 500 steps, eval every 50 on nemo-rl's 893-row validation set. Do not change these
without re-running the baselines.

Needs a gym serving wiki_search + tool_call_agent (scripts/start_gym.sh; AGENT_SERVER_URL), a FlashRAG-style
retriever (configs/wiki_search.yaml retriever_base_url), and data from recipes/search_r1/prepare_data.py. The eval
file must be nemo-rl's validation.jsonl in its source-block order (128 each of nq/triviaqa/popqa/hotpotqa/2wiki/musique
+ 125 bamboogle): the per-source slices index into it. Topologies: colocated_1n | async_3n | fully_async_3n.

Usage:
    AGENT_SERVER_URL=http://<gym-host>:<port> python run.py --topology colocated_1n
    python run.py --topology async_3n         # expects external ray, 3 nodes
    python run.py --topology fully_async_3n   # expects external ray, 3 nodes
    python run.py --mode debug_rollout_only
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
from miles_agent.launcher import BaseScriptArgs, RecipeSpec  # noqa: E402


@dataclass
class ScriptArgs(BaseScriptArgs):
    # Under MILES_AGENT_RESULTS / MILES_AGENT_DATA (launcher.results_dir / data_path); the entry passes all three.
    save_dir: str = field(default_factory=lambda: launcher.results_dir("search_r1"))
    prompt_data: str = field(default_factory=lambda: launcher.data_path("search_r1_train.jsonl"))
    eval_data: str = field(default_factory=lambda: launcher.data_path("search_r1_eval893.jsonl"))

    rollout_max_response_len: int = 1024  # per-turn generation cap
    rollout_max_context_len: int = 16384  # whole-episode context budget
    # --max-tokens-per-gpu follows rollout_max_context_len (launcher default 0).


SPEC = RecipeSpec(
    name="search_r1",
    run_file=__file__,
    # Exact nemo-rl training-time validation: 893 rows, 1 gen/prompt, temp 1.0.
    # Slice offsets assume prepare_data preserved the source-block ordering.
    eval_slices=(
        ("nq", "@[0:128]"),
        ("triviaqa", "@[128:256]"),
        ("popqa", "@[256:384]"),
        ("hotpotqa", "@[384:512]"),
        ("2wikimultihopqa", "@[512:640]"),
        ("musique", "@[640:768]"),
        ("bamboogle", "@[768:893]"),
    ),
    # Shaping coefficients arrive via job env (REWARD_FORMAT_COEF/...),
    # default 0. Wiki episodes are a few short turns: agent_bridge's 600 s /run
    # default holds.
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
