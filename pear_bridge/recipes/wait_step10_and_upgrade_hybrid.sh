#!/usr/bin/env bash
# Detached server-side Step-10 watcher & seamless upgrade to Hybrid 3x vLLM (GPUs 5,6,7) + 16 SAM 2.1 workers (GPUs 4,5).
# Automatically falls back to proven standalone mode from global_step_10 if hybrid startup hits any unexpected error.
set -euo pipefail

BASE_RUN=${1:-/DATA/wxn/pear_work/runs/wiggle_phase_a_rba_v1}
TARGET_STEP=${TARGET_STEP:-10}
PY=/DATA/wxn/code/LIBERO/.venv/bin/python
MGR=/DATA/wxn/code/ICML-2027-RL/pear_bridge/recipes/wiggle_rl_curriculum_manager.py

log() {
  printf '[step10-upgrade %s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

TRACKER="$BASE_RUN/stage1/ckpt/latest_checkpointed_iteration.txt"
log "Watching $TRACKER for step >= $TARGET_STEP (leaving live Stage 1 untouched)..."

while true; do
  if [ -f "$TRACKER" ]; then
    CUR_CKPT=$(tr -dc '0-9' < "$TRACKER" || echo 0)
    if [ "${CUR_CKPT:-0}" -ge "$TARGET_STEP" ] && [ -d "$BASE_RUN/stage1/ckpt/global_step_${CUR_CKPT}/actor" ]; then
      log "Detected completed checkpoint global_step_${CUR_CKPT}! Waiting 20s for disk flush..."
      sleep 20
      break
    fi
  fi
  # Check if old manager died unexpectedly
  if [ -f "$BASE_RUN/manager.pid" ] && ! kill -0 "$(cat "$BASE_RUN/manager.pid")" 2>/dev/null; then
    log "WARNING: existing manager PID $(cat "$BASE_RUN/manager.pid") is no longer running. Exiting watcher."
    exit 1
  fi
  sleep 20
done

STEP="$CUR_CKPT"
SRC_CKPT="$BASE_RUN/stage1/ckpt/global_step_${STEP}"
HANDOFF_DIR="$BASE_RUN/stage1_hybrid_handoff/global_step_${STEP}"

log "Cleanly stopping old Stage 1 manager & PEAR process group..."
for pidfile in "$BASE_RUN/manager.pid" "$BASE_RUN/stage1/launcher.pid"; do
  if [ -f "$pidfile" ]; then
    p=$(cat "$pidfile" 2>/dev/null || true)
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
      kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true
    fi
  fi
done
sleep 15
for pidfile in "$BASE_RUN/manager.pid" "$BASE_RUN/stage1/launcher.pid"; do
  if [ -f "$pidfile" ]; then
    p=$(cat "$pidfile" 2>/dev/null || true)
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
      kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true
    fi
  fi
done
/DATA/wxn/pear_work/envs/verl/bin/ray stop --force >/dev/null 2>&1 || true
sleep 5

mkdir -p "$HANDOFF_DIR"
ln -sfn "$(readlink -f "$SRC_CKPT/actor")" "$HANDOFF_DIR/actor"
log "Created clean actor-only handoff checkpoint: $HANDOFF_DIR -> $(readlink -f "$SRC_CKPT/actor")"

log "Launching upgraded Hybrid 3x vLLM (GPUs 5,6,7) + 16 SAM 2.1 workers (7 on GPU 4, 9 on GPU 5)..."
setsid nohup "$PY" "$MGR" \
  --base-run "$BASE_RUN" \
  --stage1-subdir stage1_hybrid \
  --resume-from "$HANDOFF_DIR" \
  --threshold 0.60 \
  --min-groups-per-suite 6 \
  --poll-seconds 15 \
  --batch 8 \
  --rollout-n 8 \
  --session-cap 16 \
  --save-freq 5 \
  --steps 500 \
  --sam2-gpus 4,5,4,5,4,5,4,5,4,5,4,5,4,5,5,5 \
  --cudagraph-enc 0 \
  --rollout-gpu-mem-util 0.38 \
  --hybrid-engine \
  --hybrid-gpu-mem-util 0.68 \
  --ray-gpus 6,7,5 \
  </dev/null >> "$BASE_RUN/manager.log" 2>&1 &
NEW_MGR_PID=$!
echo "$NEW_MGR_PID" > "$BASE_RUN/manager.pid"
log "New hybrid manager PID=$NEW_MGR_PID. Monitoring startup for up to 12 minutes..."

OK=0
for i in $(seq 1 72); do
  sleep 10
  if ! kill -0 "$NEW_MGR_PID" 2>/dev/null; then
    log "ERROR: Hybrid manager PID=$NEW_MGR_PID exited early at check #$i!"
    break
  fi
  if [ -f "$BASE_RUN/stage1_hybrid/progress.json" ]; then
    if "$PY" -c "import json; d=json.load(open('$BASE_RUN/stage1_hybrid/progress.json')); exit(0 if (d.get('stats') or {}).get('turns',0) >= 8 else 1)" 2>/dev/null; then
      OK=1
      break
    fi
  fi
done

if [ "$OK" = "1" ]; then
  log "HYBRID_UPGRADE_VERIFIED_OK! 3x vLLM + 16 SAM 2.1 workers live & stepping cleanly from global_step_${STEP}."
  nvidia-smi -i 4,5,6,7 --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv
  echo "HYBRID_OK step=$STEP pid=$NEW_MGR_PID $(date '+%Y-%m-%d %H:%M:%S')" > "$BASE_RUN/upgrade_step10.done"
  exit 0
fi

log "Hybrid startup did not reach turns>=8 within 7m (or exited). Dumping tail of train.log & falling back to proven standalone mode..."
tail -n 60 "$BASE_RUN/stage1_hybrid/train.log" 2>/dev/null || tail -n 60 "$BASE_RUN/stage1_hybrid/launcher.log" 2>/dev/null || true

kill -TERM -- "-$NEW_MGR_PID" 2>/dev/null || kill -TERM "$NEW_MGR_PID" 2>/dev/null || true
if [ -f "$BASE_RUN/stage1_hybrid/launcher.pid" ]; then
  lp=$(cat "$BASE_RUN/stage1_hybrid/launcher.pid" 2>/dev/null || true)
  [ -n "$lp" ] && kill -TERM -- "-$lp" 2>/dev/null || true
fi
sleep 10
/DATA/wxn/pear_work/envs/verl/bin/ray stop --force >/dev/null 2>&1 || true
sleep 5

log "Launching proven standalone fallback from global_step_${STEP}..."
setsid nohup "$PY" "$MGR" \
  --base-run "$BASE_RUN" \
  --stage1-subdir stage1_fallback \
  --resume-from "$HANDOFF_DIR" \
  --threshold 0.60 \
  --min-groups-per-suite 6 \
  --poll-seconds 15 \
  --batch 8 \
  --rollout-n 8 \
  --session-cap 8 \
  --save-freq 5 \
  --steps 500 \
  --sam2-gpus 4,4,4,5 \
  --cudagraph-enc 1 \
  --rollout-gpu-mem-util 0.68 \
  --ray-gpus 5,6,7 \
  </dev/null >> "$BASE_RUN/manager.log" 2>&1 &
FB_PID=$!
echo "$FB_PID" > "$BASE_RUN/manager.pid"
log "Fallback standalone manager launched PID=$FB_PID."
echo "FALLBACK_STANDALONE step=$STEP pid=$FB_PID $(date '+%Y-%m-%d %H:%M:%S')" > "$BASE_RUN/upgrade_step10.done"
exit 0
