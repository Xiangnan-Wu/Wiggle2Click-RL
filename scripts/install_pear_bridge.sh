#!/usr/bin/env bash
# Overlay installer connecting this `wiggle2click` (v9.8.5b) repository into any `mit-han-lab/pear` checkout.
# Reuses your server's existing Qwen3.5-9B weights and existing LIBERO environment without re-downloading!
#
# Usage:
#   bash scripts/install_pear_bridge.sh <PEAR_DIR> [WORK_DIR] [LIBERO_PYTHON]
#
# Examples:
#   # 1. If PEAR is not cloned yet, clones mit-han-lab/pear into <PEAR_DIR>:
#   bash scripts/install_pear_bridge.sh /data/pear_repo /data/pear_work /opt/conda/envs/libero/bin/python
#
#   # 2. If PEAR's verl env is not built yet, run inside <PEAR_DIR>:
#   WORK_DIR=/data/pear_work bash scripts/install.sh verl
#   # Optional: ONLY needed for the stock PEAR 3D-Pose CPU baseline (WiggleLiberoEnv uses GPU EGL on GPU 3):
#   WORK_DIR=/data/pear_work bash scripts/install.sh mesa
set -euo pipefail

WIGGLE_ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
PEAR_DIR=${1:?Usage: bash scripts/install_pear_bridge.sh <PEAR_DIR> [WORK_DIR] [LIBERO_PYTHON]}
WORK_DIR=${2:-}
LIBERO_PYTHON=${3:-}
PATCH_FILE="$WIGGLE_ROOT/pear_bridge/patches/pear_stateful_hooks.patch"

if [ ! -d "$PEAR_DIR/.git" ]; then
  echo "[install_pear_bridge] Cloning mit-han-lab/pear into $PEAR_DIR ..."
  git clone https://github.com/mit-han-lab/pear.git "$PEAR_DIR"
fi
PEAR_DIR=$(cd "$PEAR_DIR" && pwd -P)

# 1. Apply minimal 8-file upstream PEAR rollout/stateful hooks patch idempotently
#    If an older version of pear_stateful_hooks.patch is already applied in $PEAR_DIR,
#    REFRESH_PATCH=1 (default) cleanly resets only those 8 patch-owned files and re-applies the latest patch.
REFRESH_PATCH=${REFRESH_PATCH:-1}
PATCHED_TRACKED_FILES=(
  "pear/agent_loop/agent_loop.py"
  "pear/agent_loop/tool_parser.py"
  "pear/envs/tool.py"
  "pear/sim/env.py"
  "pear/sim/server.py"
  "pear/trainer/replay_buffer.py"
  "pear/trainer/trainer.py"
)
echo "[install_pear_bridge] Checking upstream PEAR hooks patch..."
if git -C "$PEAR_DIR" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
  echo "[install_pear_bridge] Latest patch already applied cleanly."
elif git -C "$PEAR_DIR" apply --check "$PATCH_FILE" 2>/dev/null; then
  git -C "$PEAR_DIR" apply "$PATCH_FILE"
  echo "[install_pear_bridge] Applied pear_stateful_hooks.patch cleanly."
elif [ "$REFRESH_PATCH" = "1" ]; then
  echo "[install_pear_bridge] Existing/older PEAR patch detected; refreshing the 8 patch-owned files cleanly..."
  git -C "$PEAR_DIR" checkout -- "${PATCHED_TRACKED_FILES[@]}"
  rm -f "$PEAR_DIR/pear/agent_loop/grounder_proxy.py"
  git -C "$PEAR_DIR" apply --check "$PATCH_FILE"
  git -C "$PEAR_DIR" apply "$PATCH_FILE"
  echo "[install_pear_bridge] Refreshed and applied latest pear_stateful_hooks.patch cleanly."
else
  echo "[install_pear_bridge] ERROR: pear_stateful_hooks.patch does not apply cleanly (older patch present?)." >&2
  echo "  Re-run with REFRESH_PATCH=1 to cleanly reset the 8 patch-owned PEAR files and re-apply." >&2
  exit 1
fi

# 2. Symlink WiggleLiberoEnv + recipes into PEAR tree
ln -sfn "$WIGGLE_ROOT/pear_bridge/wiggle_libero" "$PEAR_DIR/pear/envs/wiggle_libero"
ln -sfn "$WIGGLE_ROOT/pear_bridge/recipes" "$PEAR_DIR/examples/models/qwen3_5_9b_wiggle"
chmod +x "$WIGGLE_ROOT/pear_bridge/recipes/"*.sh
echo "[install_pear_bridge] Symlinked pear/envs/wiggle_libero and examples/models/qwen3_5_9b_wiggle."

# 3. Install wiggle2click editable into PEAR's verl env & existing LIBERO env (no deps clobbering!)
install_editable() {
  local py_bin="$1"
  local label="$2"
  if [ -x "$py_bin" ]; then
    echo "[install_pear_bridge] Installing wiggle2click (editable, --no-deps) into ${label}: ${py_bin}"
    "$py_bin" -m pip install --no-build-isolation --no-deps -e "$WIGGLE_ROOT"
  else
    echo "[install_pear_bridge] NOTE: ${label} python not found at '${py_bin}' (skipping editable install)."
  fi
}

if [ -n "$WORK_DIR" ]; then
  VERL_PY="$WORK_DIR/envs/verl/bin/python"
  if [ ! -x "$VERL_PY" ]; then
    echo ""
    echo "[install_pear_bridge] PEAR verl training env not found at $VERL_PY."
    echo "  Since you ALREADY have Qwen3.5-9B weights and LIBERO (+ SAM 2.1), you ONLY need PEAR's verl target:"
    echo "    cd $PEAR_DIR"
    echo "    WORK_DIR=$WORK_DIR bash scripts/install.sh verl"
    echo "    # Optional (only for the stock PEAR 3D-Pose CPU baseline; NOT needed for WiggleLiberoEnv GPU EGL):"
    echo "    WORK_DIR=$WORK_DIR bash scripts/install.sh mesa"
    echo "  Then re-run: bash $0 $PEAR_DIR $WORK_DIR ${LIBERO_PYTHON:-<your_libero_python>}"
  else
    install_editable "$VERL_PY" "PEAR verl"
  fi
  if [ -z "$LIBERO_PYTHON" ] && [ -x "$WORK_DIR/envs/libero/bin/python" ]; then
    LIBERO_PYTHON="$WORK_DIR/envs/libero/bin/python"
  fi
fi

if [ -n "$LIBERO_PYTHON" ]; then
  install_editable "$LIBERO_PYTHON" "LIBERO"
fi

echo ""
echo "[install_pear_bridge] Done! See docs/RL_SETUP_DEBUG_AND_8xB300.md for full setup, debug checklist, and 8xB300 launch."
echo "  1) Standalone 1-episode real SAM 2.1 + GPU EGL smoke test:"
echo "     $LIBERO_PYTHON $WIGGLE_ROOT/scripts/smoke_wiggle_pear_env.py --suite libero_goal --task-id 0 --trial-id 0 --sam2-ckpt <path_to_sam2.1_hiera_large.pt> --gpu 4"
echo "  2a) 8xB300 one-command high-speed launch (Phase B.1 joint GRPO, auto-starts 8-GPU Ray, 64 SAM2/EGL workers):"
echo "     PEAR_ROOT=$PEAR_DIR WORK_DIR=$WORK_DIR MODEL=<path_to_Qwen3.5-9B> LIBERO_PYTHON=${LIBERO_PYTHON:-<libero_py>} \\"
echo "       SAM2_CHECKPOINT=<path_to_sam2.1_hiera_large.pt> RUN=$WORK_DIR/runs/wiggle_b300_b1_v1 \\"
echo "       bash $WIGGLE_ROOT/pear_bridge/recipes/run_8xb300.sh"
echo "  2b) 4xH100 single-node Ray + Phase A smoke RL run:"
echo "     WORK_DIR=$WORK_DIR MODEL=<path_to_Qwen3.5-9B> bash $PEAR_DIR/examples/models/qwen3_5_9b_wiggle/start_ray_4xh100.sh"
echo "     WORK_DIR=$WORK_DIR MODEL=<path_to_Qwen3.5-9B> LIBERO_PYTHON=${LIBERO_PYTHON:-<libero_py>} WIGGLE2CLICK_ROOT=$WIGGLE_ROOT \\"
echo "       SAM2_CHECKPOINT=<path_to_sam2.1_hiera_large.pt> RUN=$WORK_DIR/runs/wiggle_phase_a_smoke \\"
echo "       EPISODES=$PEAR_DIR/pear/envs/wiggle_libero/configs/libero_gso_smoke.json STEPS=10 \\"
echo "       bash $PEAR_DIR/examples/models/qwen3_5_9b_wiggle/run_phase_a_4xh100.sh"
