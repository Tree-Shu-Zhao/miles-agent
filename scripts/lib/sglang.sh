#!/bin/bash
# scripts/lib/sglang.sh — start / wait / stop sglang servers beside training or a pipeline stage
# (scripts/teacher_node.sh, the R2S pipeline), or on a plain machine. Sourced, no scheduler call. The caller provides
# add_cleanup and RUN_TAG; logs go under ${RUNS_DIR:-$MILES_AGENT_RESULTS/runs}, suffixed ${JOB_ID:-$$};
# ${SRC_MOUNT:-$REPO} is the repo root.
#   start_sglang <name> <model_dir> <port> <cuda_ids|all> <dp> [sglang args...]
#       sglang on 0.0.0.0:<port>, TP 1 x DP <dp>, in its own process group; a DP wider than the GPUs is refused with a
#       FATAL line (return 1). SGLANG_PID_<name> / SGLANG_LOG_<name> (sglang_pid / sglang_log) hold its pid and log.
#   wait_sglang <name> <url> <tries> <sleep_s> [stop_file]
#       poll <url>; fail with the log's tail when the server dies; return 2 once <stop_file> exists
#   stop_sglang <name>                TERM the process group, 30 s, then KILL
#   free_port <preferred> [span=20]   print the first free port from <preferred>; return 1 when there is none
#   serve_template <model_dir> <out>  write the family's fixed chat template (thinking off by default) and print its
#                                     tool-call parser
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}

sglang_pid() { local v=SGLANG_PID_$1; printf '%s' "${!v:-}"; }
sglang_log() { local v=SGLANG_LOG_$1; printf '%s' "${!v:-}"; }

start_sglang() {
  local name=$1 model_dir=$2 port=$3 cuda_ids=$4 dp=$5 gpus runs log cuda_env=
  shift 5
  [ -f "$model_dir/config.json" ] || { echo "FATAL: start_sglang $name: no HF model dir $model_dir"; return 1; }
  # `|| true`: grep -c exits 1 on a zero count (its "0" is still printed), and under a caller's set -e that status
  # would end the caller without a word; the check below returns the reason instead
  if [ "$cuda_ids" = all ]; then
    gpus=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
  else
    gpus=$(printf '%s' "$cuda_ids" | tr ',' '\n' | grep -c . || true)
    cuda_env="CUDA_VISIBLE_DEVICES=$cuda_ids"
  fi
  [ "$gpus" -ge "$dp" ] || { echo "FATAL: start_sglang $name: --dp-size $dp over $gpus GPU(s) ($cuda_ids)"; return 1; }
  runs=${RUNS_DIR:-${MILES_AGENT_RESULTS:?RUNS_DIR or MILES_AGENT_RESULTS must be set}/runs}
  mkdir -p "$runs"
  log=$runs/${RUN_TAG:?}_${name}_${JOB_ID:-$$}.log
  # $cuda_env unquoted on purpose: empty for `all`, one assignment otherwise
  env $cuda_env setsid python3 -m sglang.launch_server --model-path "$model_dir" --host 0.0.0.0 --port "$port" \
    --tp 1 --dp-size "$dp" "$@" > "$log" 2>&1 &
  printf -v "SGLANG_PID_$name" '%s' "$!"
  printf -v "SGLANG_LOG_$name" '%s' "$log"
  add_cleanup "stop_sglang $name"
  echo "SGLANG_START $name pid=$! port=$port gpus=$cuda_ids dp=$dp model=$model_dir log=$log"
}

wait_sglang() {
  local name=$1 url=$2 tries=$3 sleep_s=$4 stop_file=${5:-} pid log i
  pid=$(sglang_pid "$name"); log=$(sglang_log "$name")
  for i in $(seq "$tries"); do
    if [ -n "$stop_file" ] && [ -e "$stop_file" ]; then
      echo "wait_sglang: $name: stop file $stop_file raised while waiting"; return 2
    fi
    if curl -sf -o /dev/null "$url"; then echo "SGLANG_UP $name url=$url after $i x ${sleep_s}s"; return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "wait_sglang: $name (pid $pid) exited before $url answered — last 100 lines of $log:"
      tail -100 "$log"; return 1
    fi
    sleep "$sleep_s"
  done
  echo "wait_sglang: $url not ready after $tries x ${sleep_s}s — last 100 lines of $log:"
  tail -100 "$log"; return 1
}

free_port() {
  local preferred=$1 span=${2:-20} i
  for (( i = 0; i < span; i++ )); do
    if python3 -c 'import socket, sys
s = socket.socket()
try:
    s.bind(("0.0.0.0", int(sys.argv[1])))
except OSError:
    sys.exit(1)
s.close()' "$((preferred + i))" 2>/dev/null; then printf '%s' "$((preferred + i))"; return 0; fi
  done
  return 1
}

stop_sglang() {
  local pid
  pid=$(sglang_pid "$1")
  [ -n "$pid" ] || return 0
  kill -TERM -- "-$pid" 2>/dev/null || return 0
  for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  kill -KILL -- "-$pid" 2>/dev/null || true
}

serve_template() {
  PYTHONPATH=${SRC_MOUNT:-$REPO}${PYTHONPATH:+:$PYTHONPATH} \
    python3 -m miles_agent.launcher serve-template "$1" "$2"
}
