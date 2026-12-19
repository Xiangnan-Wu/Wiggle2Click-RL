#!/usr/bin/env bash
# Turnkey 2x8xB300 (16x 288 GB HBM3e) pure separate_async RL launcher for Wiggle-to-Click x PEAR GRPO.
#
# Separate training and rollout pools. Sampling can still limit throughput.
#   - Node 0 (trainer / Ray head, 8xB300): FSDP2=8, Ulysses SP=4 (dp=2), FA4, all params+Adam+Ref in HBM
#   - Node 1 (rollout + sim,      8xB300): 8x always-on TP=1 vLLM replicas (0.52 util ~= 150 GB/GPU)
#                                          + 128 warm SAM 2.1 Hiera-Large / MuJoCo EGL workers (16/GPU ~= 58 GB/GPU)
#   - For V2 4+12, the head contributes four additional dedicated TP=1 replicas and local simulators.
#   (Also scales automatically to 1 Trainer + K Rollout nodes when WORLD_NODES > 2!)
#
# Supports BOTH launch modes out of the box:
#   Mode A — AIDI / Slurm / torchrun unified multi-node job (run the EXACT same command on both nodes;
#            auto-detects RANK/NODE_RANK/SLURM_NODEID, WORLD_SIZE/NNODES/SLURM_NNODES, and MASTER_ADDR):
#     PEAR_ROOT=/shared/pear WORK_DIR=/shared/pear_work MODEL=/shared/sft/epoch_2.0 \
#     LIBERO_PYTHON=/shared/envs/libero/bin/python SAM2_CHECKPOINT=/shared/sam2.1_hiera_large.pt \
#     RUN=/shared/runs/wiggle_2x8xb300_lr3e6 \
#       bash pear_bridge/recipes/run_2x8xb300.sh
#
#   Mode B — Manual 2-node launch:
#     # On Node 0 (Trainer):
#     NODE_ROLE=trainer PEAR_ROOT=... WORK_DIR=... MODEL=... RUN=... bash pear_bridge/recipes/run_2x8xb300.sh
#     # On Node 1 (Rollout):
#     NODE_ROLE=rollout HEAD_ADDRESS=<node0_ip>:6379 PEAR_ROOT=... WORK_DIR=... bash pear_bridge/recipes/run_2x8xb300.sh
set -euo pipefail

SCRIPT_DIR=$(cd -P "$(dirname "$0")" && pwd -P)
WIGGLE2CLICK_ROOT=${WIGGLE2CLICK_ROOT:-$(cd -P "$SCRIPT_DIR/../.." && pwd -P)}

if [ -z "${PEAR_ROOT:-}" ]; then
  CAND_ROOT=$(cd -L "$(dirname "$0")/../../.." && pwd -P)
  if [ -d "$CAND_ROOT/pear" ]; then
    PEAR_ROOT=$CAND_ROOT
  else
    echo "[run_2x8xb300] ERROR: set PEAR_ROOT to your mit-han-lab/pear checkout." >&2
    exit 1
  fi
fi

# ---- Cluster & role auto-detection (AIDI / Slurm / torchrun / manual) ----
WORK_DIR=${WORK_DIR:?set WORK_DIR (shared PEAR work dir containing envs/verl)}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear_wiggle_b300}
RAY_PORT=${RAY_PORT:-6379}
RAY_GPUS=${RAY_GPUS:-0,1,2,3,4,5,6,7}
IFS=',' read -r -a _GPU_ARR <<< "$RAY_GPUS"
GPUS_PER_NODE=${GPUS_PER_NODE:-${#_GPU_ARR[@]}}

NODE_RANK=${NODE_RANK:-${RANK:-${SLURM_NODEID:-${OMPI_COMM_WORLD_RANK:-0}}}}
WORLD_NODES=${WORLD_NODES:-${NNODES:-${SLURM_NNODES:-${WORLD_SIZE:-2}}}}
TRAINER_NNODES=${TRAINER_NNODES:-1}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-$((WORLD_NODES - TRAINER_NNODES))}
if [ "$ROLLOUT_NNODES" -lt 1 ]; then
  ROLLOUT_NNODES=1
fi

if [ -z "${NODE_ROLE:-}" ]; then
  if [ "$NODE_RANK" -lt "$TRAINER_NNODES" ]; then
    NODE_ROLE=trainer
  else
    NODE_ROLE=rollout
  fi
fi

HEAD_HOST=${HEAD_HOST:-${MASTER_ADDR:-}}
if [ -z "${HEAD_ADDRESS:-}" ] && [ -n "$HEAD_HOST" ]; then
  HEAD_ADDRESS="${HEAD_HOST}:${RAY_PORT}"
fi

# ---- 2x8xB300 resource sizing ----
TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-$GPUS_PER_NODE}
ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-$GPUS_PER_NODE}
FSDP_SIZE=${FSDP_SIZE:-$((TRAINER_NNODES * TRAINER_GPUS_PER_NODE))}
SP=${SP:-4}
# 16 warm SAM 2.1 + EGL workers/GPU x 8 GPUs = 128 per rollout node (bump to 20/GPU = 160 if desired)
WIGGLE_SERVERS_PER_ROLLOUT_NODE=${WIGGLE_SERVERS_PER_ROLLOUT_NODE:-$((ROLLOUT_GPUS_PER_NODE * 16))}
WIGGLE_SESSION_CAP=${WIGGLE_SESSION_CAP:-$((ROLLOUT_NNODES * WIGGLE_SERVERS_PER_ROLLOUT_NODE))}
WIGGLE_SAM2_GPUS=${WIGGLE_SAM2_GPUS:-$RAY_GPUS}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.52}

# ---- Production Pure-Air Stateless Joint GRPO defaults (all env-overridable) ----
INSTALL_BRIDGE=${INSTALL_BRIDGE:-1}
REFRESH_PATCH=${REFRESH_PATCH:-1}
LIBERO_PYTHON=${LIBERO_PYTHON:-$WORK_DIR/envs/libero/bin/python}
STEPS=${STEPS:-300}
BATCH=${BATCH:-32}
N=${N:-8}
SAVE_FREQ=${SAVE_FREQ:-10}
MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-2}
ACTOR_LR=${ACTOR_LR:-3e-6}
ACTOR_ENTROPY_COEFF=${ACTOR_ENTROPY_COEFF:-0.0}
ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-True}
ACTOR_KL_LOSS_COEFF=${ACTOR_KL_LOSS_COEFF:-0.002}
ACTOR_KL_LOSS_TYPE=${ACTOR_KL_LOSS_TYPE:-low_var_kl}
ROLLOUT_TEMP=${ROLLOUT_TEMP:-1.0}
EPISODES=${EPISODES:-$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_4suite_all.json}
VAL_EPISODES=${VAL_EPISODES:-$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_goal_val.json}
WIGGLE_PURE_AIR_AVOIDANCE=${WIGGLE_PURE_AIR_AVOIDANCE:-1}
WIGGLE_SHAPED_SUCCESS_REWARD=${WIGGLE_SHAPED_SUCCESS_REWARD:-1}
WIGGLE_STATELESS_PLANNER=${WIGGLE_STATELESS_PLANNER:-1}
WIGGLE_ADAPTIVE_SAMPLING=${WIGGLE_ADAPTIVE_SAMPLING:-0}
WIGGLE_MAX_TURNS=${WIGGLE_MAX_TURNS:-24}
WIGGLE_JOINT_GROUNDER=${WIGGLE_JOINT_GROUNDER:-1}
WIGGLE_GROUNDER_FORMAT=${WIGGLE_GROUNDER_FORMAT:-hybrid}
WIGGLE_GROUNDER_TEMPERATURE=${WIGGLE_GROUNDER_TEMPERATURE:-$ROLLOUT_TEMP}
WIGGLE_GROUNDER_PROXY_HOST=${WIGGLE_GROUNDER_PROXY_HOST:-0.0.0.0}

WAIT_HEAD_TIMEOUT_S=${WAIT_HEAD_TIMEOUT_S:-900}
WAIT_NODES_TIMEOUT_S=${WAIT_NODES_TIMEOUT_S:-900}
RESTART_RAY=${RESTART_RAY:-1}
RAY_BIN=$VERL_ENV/bin/ray
PY_BIN=$VERL_ENV/bin/python

export LOCAL_DIR
export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
mkdir -p -m 700 "$LOCAL_DIR"
mkdir -p "$LOCAL_DIR/tmp"
export TMPDIR=${TMPDIR:-$LOCAL_DIR/tmp}

echo "[run_2x8xb300] host=$(hostname) role=${NODE_ROLE} rank=${NODE_RANK}/${WORLD_NODES} trainer_nodes=${TRAINER_NNODES}x${TRAINER_GPUS_PER_NODE} rollout_nodes=${ROLLOUT_NNODES}x${ROLLOUT_GPUS_PER_NODE} session_cap=${WIGGLE_SESSION_CAP}"

wait_for_tcp() {
  local addr=$1
  local timeout_s=$2
  local host=${addr%:*}
  local port=${addr##*:}
  echo "[run_2x8xb300] Waiting up to ${timeout_s}s for Ray head TCP ${host}:${port}..."
  "$PY_BIN" - "$host" "$port" "$timeout_s" <<'PYEOF'
import socket, sys, time
host, port, timeout_s = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
deadline = time.monotonic() + timeout_s
while time.monotonic() < deadline:
    try:
        with socket.create_connection((host, port), timeout=2.0):
            print(f"[run_2x8xb300] Ray head {host}:{port} is reachable!", flush=True)
            sys.exit(0)
    except OSError:
        time.sleep(2.0)
print(f"[run_2x8xb300] ERROR: timed out waiting for Ray head {host}:{port} after {timeout_s}s", file=sys.stderr)
sys.exit(1)
PYEOF
}

# ==============================================================================
# Worker node path (Rollout node, or secondary Trainer node when NODE_RANK > 0)
# ==============================================================================
if [ "$NODE_ROLE" = "rollout" ] || [ "$NODE_RANK" -gt 0 ]; then
  : "${HEAD_ADDRESS:?worker node requires HEAD_ADDRESS=<node0_ip>:6379 (or MASTER_ADDR)}"
  if [ "$RESTART_RAY" = "1" ]; then
    "$RAY_BIN" stop --force >/dev/null 2>&1 || true
    sleep 2
  fi
  wait_for_tcp "$HEAD_ADDRESS" "$WAIT_HEAD_TIMEOUT_S"
  exec env \
    PEAR_ROOT="$PEAR_ROOT" \
    WORK_DIR="$WORK_DIR" \
    VERL_ENV="$VERL_ENV" \
    LOCAL_DIR="$LOCAL_DIR" \
    RAY_GPUS="$RAY_GPUS" \
    PORT="$RAY_PORT" \
    ROLLOUT_SLOTS="$ROLLOUT_GPUS_PER_NODE" \
    WIGGLE_SERVERS="$WIGGLE_SERVERS_PER_ROLLOUT_NODE" \
    LIBERO_SERVERS="$WIGGLE_SERVERS_PER_ROLLOUT_NODE" \
    RAY_DETACH=0 \
    bash "$SCRIPT_DIR/start_ray_multinode_b300.sh" "$NODE_ROLE" "$HEAD_ADDRESS"
fi

# ==============================================================================
# Head node path (Node 0: Trainer 8xB300 + Ray head + Driver)
# ==============================================================================
: "${MODEL:?set MODEL (path to Qwen3.5-9B / SFT epoch_2.0 HF checkpoint)}"
: "${RUN:?set RUN (shared output run directory)}"

# 1. Refresh PEAR bridge & latest patch BEFORE opening Ray head port (barrier prevents shared-FS race with Node 1)
if [ "$INSTALL_BRIDGE" = "1" ]; then
  echo "[run_2x8xb300] Refreshing PEAR bridge on shared PEAR_ROOT=$PEAR_ROOT (REFRESH_PATCH=$REFRESH_PATCH)..."
  REFRESH_PATCH="$REFRESH_PATCH" bash "$WIGGLE2CLICK_ROOT/scripts/install_pear_bridge.sh" \
    "$PEAR_ROOT" "$WORK_DIR" "$LIBERO_PYTHON"
fi

# Publish local resources separately from the logical TP=1 world size.
HEAD_ROLLOUT=${WIGGLE_HEAD_ROLLOUT_SLOTS:-0}
HEAD_SERVERS=${WIGGLE_HEAD_SERVERS:-0}
if (( HEAD_ROLLOUT > 0 )); then
  [[ "${WIGGLE_V2_FRESH_2X8:-0}" == 1 && "$TRAINER_GPUS_PER_NODE" == 4 &&
     "$ROLLOUT_GPUS_PER_NODE" == 8 && "$HEAD_ROLLOUT" == 4 && "$WORLD_NODES" == 2 ]] ||
    { echo "Mixed placement requires the V2 4+12 launcher" >&2; exit 1; }
fi
if [ "$RESTART_RAY" = "1" ]; then
  "$RAY_BIN" stop --force >/dev/null 2>&1 || true
  sleep 2
fi

cleanup_head() {
  echo "[run_2x8xb300] Trainer head exiting; stopping Ray cluster so worker nodes terminate cleanly..."
  "$RAY_BIN" stop --force >/dev/null 2>&1 || true
}
trap cleanup_head EXIT

PEAR_ROOT="$PEAR_ROOT" \
WORK_DIR="$WORK_DIR" \
VERL_ENV="$VERL_ENV" \
LOCAL_DIR="$LOCAL_DIR" \
RAY_GPUS="$RAY_GPUS" \
PORT="$RAY_PORT" \
TRAINER_SLOTS="$TRAINER_GPUS_PER_NODE" \
ROLLOUT_SLOTS="$HEAD_ROLLOUT" \
WIGGLE_SERVERS="$HEAD_SERVERS" \
LIBERO_SERVERS="$HEAD_SERVERS" \
HEAD_ADDRESS= \
RAY_DETACH=1 \
  bash "$SCRIPT_DIR/start_ray_multinode_b300.sh" trainer

# 3. Wait until all expected trainer + rollout nodes & wiggle_libero slots have joined Ray
NEED_NODES=$((TRAINER_NNODES + ROLLOUT_NNODES))
NEED_TRAINER=$((TRAINER_NNODES * TRAINER_GPUS_PER_NODE))
NEED_ROLLOUT=$((ROLLOUT_NNODES * ROLLOUT_GPUS_PER_NODE + HEAD_ROLLOUT))
echo "[run_2x8xb300] Ray head started on $(hostname):${RAY_PORT}. Waiting up to ${WAIT_NODES_TIMEOUT_S}s for cluster resources (nodes>=${NEED_NODES}, trainer>=${NEED_TRAINER}, rollout>=${NEED_ROLLOUT}, wiggle_libero>=${WIGGLE_SESSION_CAP})..."

"$PY_BIN" - "$NEED_NODES" "$NEED_TRAINER" "$NEED_ROLLOUT" "$WIGGLE_SESSION_CAP" "$WAIT_NODES_TIMEOUT_S" <<'PYEOF'
import sys, time, ray
need_nodes, need_tr, need_ro, need_wig, timeout_s = (
    int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
)
ray.init(address="auto", ignore_reinit_error=True, log_to_driver=False)
deadline = time.monotonic() + timeout_s
last_log = 0.0
while time.monotonic() < deadline:
    alive = [n for n in ray.nodes() if n.get("Alive")]
    res = ray.cluster_resources()
    tr = int(res.get("trainer", 0))
    ro = int(res.get("rollout", 0))
    wig = int(res.get("wiggle_libero", 0))
    if len(alive) >= need_nodes and tr >= need_tr and ro >= need_ro and wig >= need_wig:
        if need_nodes == 2 and need_tr in (4, 8) and need_ro in (8, 12) and need_tr + need_ro == 16:
            expected = [(0, 8), (need_tr, need_ro - 8)]
            actual = [(r.get("trainer", 0), r.get("rollout", 0)) for r in (n["Resources"] for n in alive)]
            if sorted(actual) != expected or any(n["Resources"].get("GPU", 0) != 8 for n in alive):
                raise SystemExit(f"Expected two 8-GPU nodes with roles {expected}, got {actual}")
        ips = [n.get("NodeManagerAddress") for n in alive]
        print(f"[run_2x8xb300] Cluster READY: nodes={len(alive)} {ips} | trainer={tr} rollout={ro} wiggle_libero={wig}", flush=True)
        ray.shutdown()
        sys.exit(0)
    now = time.monotonic()
    if now - last_log >= 10.0:
        print(f"[run_2x8xb300] Waiting for nodes... alive={len(alive)}/{need_nodes} trainer={tr}/{need_tr} rollout={ro}/{need_ro} wiggle_libero={wig}/{need_wig}", flush=True)
        last_log = now
    time.sleep(3.0)
print(f"[run_2x8xb300] ERROR: timed out after {timeout_s}s waiting for multi-node Ray cluster", file=sys.stderr)
ray.shutdown()
sys.exit(1)
PYEOF

# veRL multiplies these fields to construct independent TP=1 replicas. Ray, not the
# arithmetic average, places them on the 4+8 remaining devices after FSDP starts.
if (( HEAD_ROLLOUT > 0 )); then
  ROLLOUT_NNODES=$NEED_NODES
  ROLLOUT_GPUS_PER_NODE=$((NEED_ROLLOUT / NEED_NODES))
fi

# 4. Launch pure separate_async (HYBRID_ENGINE=0) RL training on the 2x8xB300 Ray cluster!
PEAR_ROOT="$PEAR_ROOT" \
WORK_DIR="$WORK_DIR" \
VERL_ENV="$VERL_ENV" \
WIGGLE2CLICK_ROOT="$WIGGLE2CLICK_ROOT" \
LOCAL_DIR="$LOCAL_DIR" \
LIBERO_PYTHON="$LIBERO_PYTHON" \
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${HOME:-/tmp}/.libero}" \
SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-$WIGGLE2CLICK_ROOT/weights/sam2.1_hiera_large.pt}" \
MODEL="$MODEL" \
RUN="$RUN" \
GPU=b300_8gpu \
HYBRID_ENGINE=0 \
AUTO_START_RAY=0 \
RESTART_RAY=0 \
TRAINER_NNODES="$TRAINER_NNODES" \
TRAINER_GPUS_PER_NODE="$TRAINER_GPUS_PER_NODE" \
ROLLOUT_NNODES="$ROLLOUT_NNODES" \
ROLLOUT_GPUS_PER_NODE="$ROLLOUT_GPUS_PER_NODE" \
FSDP_SIZE="$FSDP_SIZE" \
SP="$SP" \
PARAM_OFFLOAD=False \
OPTIMIZER_OFFLOAD=False \
OPTIMIZER_OFFLOAD_STEP=False \
ACTIVATION_OFFLOAD=False \
ROLLOUT_GPU_MEM_UTIL="$ROLLOUT_GPU_MEM_UTIL" \
WIGGLE_SESSION_CAP="$WIGGLE_SESSION_CAP" \
WIGGLE_SAM2_GPUS="$WIGGLE_SAM2_GPUS" \
WIGGLE_GROUNDER_PROXY_HOST="$WIGGLE_GROUNDER_PROXY_HOST" \
EPISODES="$EPISODES" \
VAL_EPISODES="$VAL_EPISODES" \
STEPS="$STEPS" \
BATCH="$BATCH" \
N="$N" \
SAVE_FREQ="$SAVE_FREQ" \
MAX_ACTOR_CKPT_TO_KEEP="$MAX_ACTOR_CKPT_TO_KEEP" \
ACTOR_LR="$ACTOR_LR" \
ACTOR_ENTROPY_COEFF="$ACTOR_ENTROPY_COEFF" \
ACTOR_USE_KL_LOSS="$ACTOR_USE_KL_LOSS" \
ACTOR_KL_LOSS_COEFF="$ACTOR_KL_LOSS_COEFF" \
ACTOR_KL_LOSS_TYPE="$ACTOR_KL_LOSS_TYPE" \
ROLLOUT_TEMP="$ROLLOUT_TEMP" \
WIGGLE_PURE_AIR_AVOIDANCE="$WIGGLE_PURE_AIR_AVOIDANCE" \
WIGGLE_SHAPED_SUCCESS_REWARD="$WIGGLE_SHAPED_SUCCESS_REWARD" \
WIGGLE_STATELESS_PLANNER="$WIGGLE_STATELESS_PLANNER" \
WIGGLE_ADAPTIVE_SAMPLING="$WIGGLE_ADAPTIVE_SAMPLING" \
WIGGLE_MAX_TURNS="$WIGGLE_MAX_TURNS" \
WIGGLE_JOINT_GROUNDER="$WIGGLE_JOINT_GROUNDER" \
WIGGLE_GROUNDER_FORMAT="$WIGGLE_GROUNDER_FORMAT" \
WIGGLE_GROUNDER_TEMPERATURE="$WIGGLE_GROUNDER_TEMPERATURE" \
  bash "$SCRIPT_DIR/run_8xb300.sh" "$@"
