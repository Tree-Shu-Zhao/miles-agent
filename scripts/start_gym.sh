#!/bin/bash
# scripts/start_gym.sh — start nemo-gym servers in the foreground, for local dev and for the env host of a split run.
#
#   scripts/start_gym.sh [--dry-run] <recipe> [+override ...]
#       recipe = alfworld | scienceworld | webshop | search_r1 (scripts/lib/gym_ladder.sh): starts the pre-gym services
#       and the servers, prints `GYM_UP agent=http://127.0.0.1:$NEMO_GYM_PORT` and waits (TERM / INT stop them).
#       Extra +key=value words are gym overrides (no spaces in a value). tmax starts no gym. Knobs: RUN_TAG (default
#       gym), GYM_VENV_ROOT, NEMO_GYM_PORT (8200), POLICY_MODEL / POLICY_HF, RETRIEVER_URL (search_r1), local.env;
#       the rest are documented in gym_ladder.sh.
#   scripts/start_gym.sh [<gym args> ...]
#       the legacy form: wiki_search + tool_call_agent, or the config GYM_CONFIG names (an absolute path); the
#       arguments go to `gym env start`. Needs gym_root/env.yaml (copy env.yaml.example).
#   --dry-run anywhere (or DRY_RUN=1): print the `DRY_RUN gym:` / `env:` / `cwd:` lines, start nothing, exit 0.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() { sed -n '2,/^set -euo pipefail/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; }

args=()
for a in "$@"; do
  if [ "$a" = --dry-run ]; then export DRY_RUN=1; else args+=("$a"); fi
done
set -- ${args[@]+"${args[@]}"}
recipe=""
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  ''|-*|+*|*=*) ;;  # the legacy form: nothing here is a recipe, every word goes to gym
  *) recipe=$1; shift ;;
esac

. "$HERE/lib/common.sh"

if [ -z "$recipe" ]; then
  # ---- the legacy form: `uv run gym env start` from 3rdparty/Gym with GYM_CONFIG and the caller's words ----
  cfg=${GYM_CONFIG:-$REPO/gym_root/resources_servers/wiki_search/configs/wiki_search.yaml}
  gym_argv=("$UV_BIN" run gym env start --config "$cfg" --model-type openai_model "$@")
  if is_dry_run; then
    dry_run_print gym "${gym_argv[@]}"
    printf 'DRY_RUN env: %s\n' "NEMO_GYM_EXTRA_ROOTS=$REPO/gym_root" "RAY_ENABLE_UV_RUN_RUNTIME_ENV=0"
    printf 'DRY_RUN cwd: %s\n' "$REPO/3rdparty/Gym"
    exit 0
  fi
  export NEMO_GYM_EXTRA_ROOTS="$REPO/gym_root"
  # Ray >=2.x replicates the `uv run` env to workers and trips over gym's
  # per-server working dirs; gym only uses Ray as a local task pool.
  export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
  cd "$REPO/3rdparty/Gym"
  exec "${gym_argv[@]}"
fi

# ---- the recipe form ----
. "$LIB/gym_ladder.sh"
RUN_TAG=${RUN_TAG:-gym}
run_dirs "$RUN_TAG"
recipe_vars "$recipe"
[ -n "$GYMCFG" ] || fatal "RECIPE=$recipe starts no gym here: AGENT_SERVER_URL=${AGENT_SERVER_URL:-} names its external agent server"
for a in "$@"; do append_override "$a"; done
render_env_yaml
"$RECIPE_PRE_GYM"
gym_start_and_wait
if is_dry_run; then exit 0; fi
# a foreground service: TERM / INT end the wait, the exit runs the cleanup trap (common.sh), which kills the gym
trap 'exit 143' TERM
trap 'exit 130' INT
echo "start_gym: RECIPE=$recipe serving (gym pid $GYM_PID, log $GYM_LOG); TERM or INT stops it"
rc=0
wait "$GYM_PID" || rc=$?
[ "$rc" -eq 0 ] || fatal "gym servers exited with rc=$rc (log: $GYM_LOG)"
