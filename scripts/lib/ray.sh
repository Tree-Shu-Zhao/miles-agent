#!/bin/bash
# scripts/lib/ray.sh — the external ray cluster of a run (sourced after scripts/lib/common.sh; no scheduler call).
# Always external (miles' own ray start kills every ray, the gym's included), and the head starts before the gym:
# miles submits to http://127.0.0.1:8265, so our head must own the dashboard port. The PMI / MPI families and the
# scheduler's variables are unset around every `ray start`.
#   ray_head <ip> <gpus>            `ray start --head` on <ip>:6379; exports MASTER_ADDR, MILES_SCRIPT_EXTERNAL_RAY=1;
#                                   FATAL unless our dashboard answers on 8265; `ray stop --force` goes to the cleanup
#   ray_running                     a ray cluster is already up on this machine
#   ray_worker_join <head_ip> <own_ip> <gpus> <node_rank>
#                                   join the head (RAY_WORKER_JOINED), idle until $SYNC_DIR/ENDED, stop
#                                   (RAY_WORKER_DONE); FATAL when the worker dies before ENDED
#   ray_wait_gpus <expected> <gcs>  wait up to 15 min until the cluster has <expected> GPUs

ray_head() {  # <ip> <gpus>
  local ip=$1 gpus=$2 dash_ok
  export MASTER_ADDR=$ip
  (
    # shellcheck disable=SC2046  # one word per variable name: the splitting is the point
    unset $(env | grep -E '^(PMI|PMIX|MPI|OMPI|SLURM)' | cut -d= -f1)
    # All interfaces: the dashboard registers <node ip>:8265 with the GCS, which miles' worker
    # manager (an actor on any node) reads for list_nodes(); bound to loopback it registers
    # 127.0.0.1:8265, unreachable from the other nodes. Loopback still serves `ray job submit`.
    "$RAY_BIN" start --head --node-ip-address="$ip" --port=6379 \
      --num-gpus "$gpus" --disable-usage-stats --dashboard-host=0.0.0.0 \
      --min-worker-port=2000 --max-worker-port=2999
  ) || { echo "FATAL: ray start --head failed on $ip"; exit 1; }
  # registered before the dashboard gate: a head that started but fails the gate is stopped by the EXIT trap too
  add_cleanup '"$RAY_BIN" stop --force >/dev/null 2>&1 || true'
  export MILES_SCRIPT_EXTERNAL_RAY=1
  # Hard gate: our dashboard must own 8265 or job submission goes astray again.
  dash_ok=0
  for _ in $(seq 12); do
    "$CURL" -sf -o /dev/null "http://127.0.0.1:8265/api/version" && { dash_ok=1; break; }
    sleep 5
  done
  [ "$dash_ok" -eq 1 ] || { echo "FATAL: our ray dashboard is not serving on 8265"; exit 1; }
}

ray_running() { "$RAY_BIN" status >/dev/null 2>&1; }

ray_worker_join() {  # <head_ip> <own_ip> <gpus> <node_rank>
  local head_ip=$1 own_ip=$2 gpus=$3 node_rank=$4 joined
  # scheduler env confuses ray workers; safe here — every value this
  # branch needs is already expanded
  # shellcheck disable=SC2046  # one word per variable name: the splitting is the point
  unset $(env | grep -E '^(PMI|PMIX|MPI|OMPI|SLURM)' | cut -d= -f1)
  joined=0
  for _ in $(seq 60); do
    [ -f "$SYNC_DIR/ENDED" ] && { echo "FATAL: head exited before ray came up"; exit 1; }
    if "$RAY_BIN" start --address "$head_ip:6379" --node-ip-address "$own_ip" \
         --num-gpus "$gpus" --disable-usage-stats \
         --min-worker-port=2000 --max-worker-port=2999; then
      joined=1; break
    fi
    sleep 10
  done
  [ "$joined" -eq 1 ] || { echo "FATAL: could not join ray head at $head_ip:6379"; exit 1; }
  echo "RAY_WORKER_JOINED node_rank=$node_rank ip=$own_ip"
  until [ -f "$SYNC_DIR/ENDED" ]; do
    if command -v pgrep >/dev/null && ! pgrep -f raylet >/dev/null; then
      break
    fi
    sleep 10
  done
  "$RAY_BIN" stop || true
  [ -f "$SYNC_DIR/ENDED" ] || { echo "FATAL: ray worker died before the driver finished"; exit 1; }
  echo "RAY_WORKER_DONE node_rank=$node_rank"
}

ray_wait_gpus() {  # <expected gpus> <gcs address>
  # Explicit GCS address: address="auto" connects to the "latest" cluster,
  # which after the head-before-gym order would be gym's private one.
  MILES_EXPECT_GPUS=$1 MILES_GCS=$2 "$PYTHON" - <<'PYEOF'
import os, sys, time
import ray
ray.init(address=os.environ["MILES_GCS"])
need = float(os.environ["MILES_EXPECT_GPUS"])
deadline = time.time() + 900
while time.time() < deadline:
    have = ray.cluster_resources().get("GPU", 0.0)
    if have >= need:
        print(f"ray cluster ready: {have}/{need} GPUs"); sys.exit(0)
    time.sleep(5)
print(f"FATAL: ray cluster stuck below {need} GPUs after 15min"); sys.exit(1)
PYEOF
}
