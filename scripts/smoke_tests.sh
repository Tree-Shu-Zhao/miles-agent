#!/bin/bash
# scripts/smoke_tests.sh — the contract smoke of an environment where miles imports (the image, or a machine with
# miles installed): this repo's tests, then the miles fast tests that cover patches/miles/, then `CONTRACT_TESTS_OK`.
# A job wrapper runs it as its environment smoke (docs/cluster.md, PROJECT_SMOKE_CMD); run it after rebuilding the
# image or bumping the pins.
#
#   scripts/smoke_tests.sh [--dry-run]
#     1. (cd $REPO && $PYTHON -m pytest -q -p no:cacheprovider -rs tests)
#     2. when $MILES_ROOT/tests/fast exists, the miles fast tests below with CUDA_VISIBLE_DEVICES unset (fixtures may
#        declare 8 GPUs); else a WARN
#     3. CONTRACT_TESTS_OK
#     --dry-run (also DRY_RUN=1): print the pytest lines; exit 0, no marker
#   A failing suite ends in `FATAL: <which> failed (rc=<n>)`. Knobs: MILES_ROOT, PYTHON, HF_HOME, local.env.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() { sed -n '2,/^set -euo pipefail/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; }

. "$HERE/lib/common.sh"

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY_RUN=1 ;;
    *) fatal "unknown argument '$1': scripts/smoke_tests.sh [--dry-run]" ;;
  esac
  shift
done
[ -z "${DRY_RUN:-}" ] || export DRY_RUN

# the miles fast tests that exercise the patches (the session, preempt and lock tests left with the patches that
# brought them on the v0.2.0 bump)
MILES_FAST_TESTS=(
  tests/fast/ray/rollout/test_metrics.py tests/fast/ray/rollout/test_train_data_conversion.py
  tests/fast/test_train.py tests/fast/test_train_async.py tests/fast/test_train_multi_policy.py
  tests/fast/utils/test_arguments.py
  tests/fast/backends/training_utils/loss/test_fp32_lm_head.py
)

# ---- 1. this repo's tests ----
if is_dry_run; then
  dry_run_print cwd "$REPO"
  dry_run_print pytest_repo "$PYTHON" -m pytest -q -p no:cacheprovider -rs tests
else
  echo "smoke_tests: the repo's tests in $REPO"
  RC=0
  (cd "$REPO" && "$PYTHON" -m pytest -q -p no:cacheprovider -rs tests) || RC=$?
  [ "$RC" -eq 0 ] || fatal "the repo's tests failed (rc=$RC)"
fi

# ---- 2. the miles fast tests ----
if [ -d "$MILES_ROOT/tests/fast" ]; then
  if is_dry_run; then
    dry_run_print cwd "$MILES_ROOT"
    dry_run_print pytest_miles env -u CUDA_VISIBLE_DEVICES "$PYTHON" -m pytest -q -p no:cacheprovider \
      "${MILES_FAST_TESTS[@]}"
  else
    echo "smoke_tests: the miles fast tests in $MILES_ROOT (HF_HOME=${HF_HOME:-<unset>})"
    RC=0
    (cd "$MILES_ROOT" && env -u CUDA_VISIBLE_DEVICES "$PYTHON" -m pytest -q -p no:cacheprovider \
      "${MILES_FAST_TESTS[@]}") || RC=$?
    [ "$RC" -eq 0 ] || fatal "the miles fast tests failed (rc=$RC)"
  fi
else
  echo "WARN: no miles fast tests under $MILES_ROOT (tests/fast missing): step 2 skipped"
fi

if is_dry_run; then
  echo "smoke_tests: dry run - nothing run"
  exit 0
fi
echo "CONTRACT_TESTS_OK"
