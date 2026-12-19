#!/usr/bin/env bash
set -euo pipefail

package=${WORKING_PATH:?AIDI did not set WORKING_PATH}
dual=${WIGGLE_V2_FRESH_2X8:-0}
export PATH="$package/bin:$PATH"
export USER=${USER:-$(id -un)} PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export WIGGLE_SAM2_CUDNN_SDPA=0 NCCL_NVLS_ENABLE=0

# Preserve the absolute prefixes embedded in the proven runtime archive.
export WORK_DIR="${WIGGLE_CODE_ROOT:?Set the runtime archive prefix}/wiggle2click-runtime"
export WIGGLE2CLICK_ROOT="$WIGGLE_CODE_ROOT/Wiggle2Click-RL"
export PEAR_ROOT="$WORK_DIR/src/pear" LIBERO_REPO="$WORK_DIR/src/LIBERO"
export LIBERO_PYTHON="$package/libero-python.sh" LIBERO_CONFIG_PATH="$WORK_DIR/libero-config"
export LOCAL_DIR="/var/tmp/$USER/pear_wiggle_b300_sft_57f2741"
export TRITON_PTXAS_PATH="$WORK_DIR/bin/ptxas-12.9"
# Ray appends a session and socket filename; Linux limits the result to 107 bytes.
RAY_TMPDIR=$(mktemp -d /tmp/ray.XXXXXX)
export RAY_TMPDIR
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_DIR/inductor" TRITON_CACHE_DIR="$LOCAL_DIR/triton"
export CUPY_CACHE_DIR="$LOCAL_DIR/cupy" MPLCONFIGDIR="$LOCAL_DIR/matplotlib"

bucket="${WIGGLE_BUCKET_ROOT:?Set the mounted storage root}"
runtime="$bucket/wiggle2click/f04df82"
bundle="${ROBOT_BUNDLE:-$bucket/wiggle2click/sft-bundle}"
export BASE_MODEL="$runtime/Qwen3.5-9B"
export SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-$bucket/cgvm_workspace/weights/sam2.1-hiera-large/checkpoints/sam2.1_hiera_large.pt}"

probe() {
  if ! test -s "$1" || ! head -c 1 "$1" >/dev/null; then
    printf 'Unreadable or empty: %s\n' "$1" >&2
    return 1
  fi
}
if [[ ${WIGGLE_ROUND2_RESUME:-0} == 1 ]]; then
  probe "$AIDI_RL_INIT_MODEL/config.json"
  probe "$AIDI_RL_INIT_MODEL/SFT_DONE.txt"
elif [[ -n ${AIDI_RL_INIT_MODEL:-} ]]; then
  grep -Fxq 'step=1322 epoch=2.0 tag=epoch_2.0' "$AIDI_RL_INIT_MODEL/SFT_DONE.txt"
  probe "$AIDI_RL_INIT_MODEL/config.json"
  probe "$AIDI_RL_INIT_MODEL/tokenizer.json"
  probe "$AIDI_RL_INIT_MODEL/model.safetensors"
  test "$(stat -c %s "$AIDI_RL_INIT_MODEL/model.safetensors")" = 18819722392
else
  probe "$BASE_MODEL/config.json"
  probe "$BASE_MODEL/model.safetensors.index.json"
  sizes=(5276436216 5335161512 5368717440 3325995712)
  for index in 1 2 3 4; do
    shard="$BASE_MODEL/model.safetensors-0000$index-of-00004.safetensors"
    probe "$shard"
    test "$(stat -c %s "$shard")" = "${sizes[index-1]}"
  done
fi
probe "$SAM2_CHECKPOINT"
probe "$runtime/runtime.tar"

mkdir -p "$LOCAL_DIR" "$(dirname "$WORK_DIR")"
restore=$(mktemp -d "$LOCAL_DIR/runtime.XXXXXX")
ln -sT "$restore" "$WORK_DIR"
ln -sT "$package/Wiggle2Click-RL" "$WIGGLE2CLICK_ROOT"
tar --no-same-owner -xf "$runtime/runtime.tar" -C "$restore"

if [[ -n ${CAUSAL_CONV1D_WHEEL:-} ]]; then
  printf '%s  %s\n' "${CAUSAL_CONV1D_SHA256:?set the wheel SHA256}" "$CAUSAL_CONV1D_WHEEL" | sha256sum -c -
  "$WORK_DIR/envs/verl/bin/python" -m pip install --no-index --no-deps --no-cache-dir "$CAUSAL_CONV1D_WHEEL"
  CUDA_VISIBLE_DEVICES='' "$WORK_DIR/envs/verl/bin/python" "$package/check_causal_conv1d.py"
fi

"$TRITON_PTXAS_PATH" --version
probe "$WORK_DIR/lib/glvnd/libEGL.so.1"
probe "$LIBERO_CONFIG_PATH/config.yaml"
(cd "$PEAR_ROOT"; bash 3rdparty/verl/scripts/checkout_verl.sh --check)

# Update the immutable staged PEAR runtime in its pod-local copy only.
patch="$WIGGLE2CLICK_ROOT/pear_bridge/patches/pear_stateful_hooks.patch"
git -C "$PEAR_ROOT" apply --reverse --check "$package/pear-runtime-f04df82.patch"
git -C "$PEAR_ROOT" apply --reverse "$package/pear-runtime-f04df82.patch"
git -C "$PEAR_ROOT" apply --check "$patch"
git -C "$PEAR_ROOT" apply "$patch"
git -C "$PEAR_ROOT" apply --whitespace=error "$package/pear-actor-reference-isolation.patch"
git -C "$PEAR_ROOT" apply --whitespace=error "$package/pear-reference-fsdp-head.patch"
git -C "$PEAR_ROOT" apply --whitespace=error "$package/pear-stateless-empty-video.patch"
if [[ ${WIGGLE_VAL400:-0} == 1 ]]; then
  git -C "$PEAR_ROOT" apply --whitespace=error "$package/pear-val400.patch"
  if [[ "$dual" != 1 ]]; then
    git -C "$PEAR_ROOT" apply --whitespace=error "$package/pear-resume20-v1.patch"
  fi
  cmp "$PEAR_ROOT/pear/envs/wiggle_libero/env.py" "$WIGGLE2CLICK_ROOT/pear_bridge/wiggle_libero/env.py"
  git -C "$PEAR_ROOT" apply --check --whitespace=error "$package/pear-credit-v2.patch"
  git -C "$PEAR_ROOT" apply --whitespace=error "$package/pear-credit-v2.patch"
  "$WORK_DIR/envs/verl/bin/python" -m py_compile "$PEAR_ROOT"/pear/agent_loop/{agent_loop,grounder_proxy}.py \
    "$PEAR_ROOT/pear/trainer/trainer.py" "$PEAR_ROOT/pear/envs/wiggle_libero/env.py" \
    "$WIGGLE2CLICK_ROOT/wiggle2click/credit_v2.py"
  echo "PEAR_CREDIT_V2_PATCH_OK=1 role=${NODE_ROLE:-hybrid}"
  if [[ "$dual" == 1 ]]; then
    git -C "$PEAR_ROOT" apply --whitespace=error "$package/pear-dual-v2.patch"
    "$WORK_DIR/envs/verl/bin/python" -m py_compile "$PEAR_ROOT"/pear/{trainer/runner,trainer/trainer,agent_loop/manager,sim/server}.py \
      "$WIGGLE2CLICK_ROOT/wiggle2click/rollout_placement.py"
    # Each pod has its own extracted verl checkout. Patch both before any Ray worker imports it.
    source "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/ensure_planner_transport.sh"
    ensure_planner_transport "$PEAR_ROOT" strict
    bash "$PEAR_ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check
    # Use the same path on both nodes even if the scheduler assigns different package roots.
    cp "$package/libero-python.sh" "$WORK_DIR/bin/wiggle-libero-python"
    chmod +x "$WORK_DIR/bin/wiggle-libero-python"
    export LIBERO_PYTHON="$WORK_DIR/bin/wiggle-libero-python"
  fi
fi
printf 'PEAR_ACTOR_REFERENCE_ISOLATION=1\n'
printf 'WIGGLE_RELEASE=5cd26faa1839bf81676d03467620ef54b483fb80+strict+planner-replay PEAR_BRIDGE_UPDATED=1 EXECUTOR_PROFILE=V1\n'

# The previous release hit nproc=8 when PEAR exported OpenMP thread settings.
cpus=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
if (( cpus > 128 )); then cpus=128; fi
(( cpus >= 33 )) || { echo "Fewer CPUs than TransferQueue needs: $cpus" >&2; exit 1; }
export NUM_CPUS=$cpus
source "$package/bin/raylet-fd.sh"
raise_ray_nofile
printf 'RAY_NUM_CPUS=%s RAY_TMPDIR=%s\n' "$NUM_CPUS" "$RAY_TMPDIR"

export AUTO_DOWNLOAD_DATA=0 INSTALL_BRIDGE=0
unset RESET_OPTIMIZER
runner="$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_sft_then_rl_8xb300.sh"
reference_engine=pear.trainer.engine

launch_rl() {
  local recipe=run_8xb300.sh
  if [[ "$dual" == 1 ]]; then recipe=run_2x8xb300.sh; fi
  printf 'RL_ONLY checkpoint=%s steps=300 output=%s\n' "$AIDI_RL_INIT_MODEL" "$RUN_ROOT"
  exec env MODEL="$AIDI_RL_INIT_MODEL" RUN="${RL_RUN_DIR:-$RUN_ROOT/rl_phase_b1_from_epoch_2.0_300steps}" \
    EPISODES="$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_4suite_all.json" \
    STEPS=300 SAVE_FREQ=10 WIGGLE_PURE_AIR_AVOIDANCE=1 WIGGLE_SHAPED_SUCCESS_REWARD=1 \
    WIGGLE_PLANNER_FORMAT_MODE=strict WIGGLE_PLANNER_FORMAT_PENALTY=0.25 \
    ACTOR_LR=3e-6 WIGGLE_ADAPTIVE_SAMPLING=0 \
    MAX_ACTOR_CKPT_TO_KEEP="${RL_MAX_ACTOR_CKPT_TO_KEEP:-2}" \
    ACTOR_ENTROPY_COEFF=0.0 ACTOR_USE_KL_LOSS=True ACTOR_KL_LOSS_COEFF=0.002 ACTOR_KL_LOSS_TYPE=low_var_kl \
    WIGGLE_GROUNDER_TEMPERATURE=1.0 WIGGLE_GROUNDER_PARSE_PENALTY=1.0 WIGGLE_GROUNDER_ADV_MEAN_CAP=0.0 \
    AUTO_START_RAY="${RL_START_RAY:-1}" RESTART_RAY="${RL_START_RAY:-1}" \
    bash "${runner%/*}/$recipe" \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=4 \
    actor_rollout_ref.model.external_lib="$reference_engine" "$@"
}

if [[ ${DRY_RUN:-0} == 1 ]]; then
  "$LIBERO_PYTHON" -c 'import sam2, torch; from libero.libero.envs import OffScreenRenderEnv'
  CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PEAR_ROOT/pear/utils/sitecustomize:$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src:$WIGGLE2CLICK_ROOT" \
    "$WORK_DIR/envs/verl/bin/python" -c 'from transformers import Qwen3_5ForConditionalGeneration; import pear.trainer.main, pear.agent_loop.grounder_proxy, pear.envs.wiggle_libero.env'
  if [[ -n ${AIDI_RL_INIT_MODEL:-} ]]; then
    CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PEAR_ROOT/pear/utils/sitecustomize:$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src" \
      "$WORK_DIR/envs/verl/bin/python" "$package/check-reference-head.py"
    export RL_START_RAY=0 CUDA_VISIBLE_DEVICES=''
    launch_rl --cfg job
  fi
  SFT_DRY_RUN=1 bash "$runner"
  printf 'DRY_RUN_OK: bash %q trainer.resume_mode=disable\n' "$runner"
  exit 0
fi

if [[ "$dual" != 1 || "${NODE_ROLE:-}" == rollout || "${WIGGLE_HEAD_ROLLOUT_SLOTS:-0}" != 0 ]]; then
  render_gpus=(4 5 6 7)
  if [[ "$dual" == 1 ]]; then render_gpus=(0 1 2 3 4 5 6 7); fi
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')
  egl_src="$runtime/nvidia-egl-$driver"
  echo "WIGGLE_EGL driver=$driver source=$egl_src"
  probe "$egl_src/10_nvidia.json"
  probe "$egl_src/libnvidia-eglcore.so.$driver"
  egl_dir="$restore/lib/nvidia-egl"
  mkdir -p "$egl_dir"
  cp -R "$egl_src/." "$egl_dir/"
  "$LIBERO_PYTHON" "$package/check-gpu-egl.py" 8 4
  for gpu in "${render_gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
      PYTHONPATH="$WIGGLE2CLICK_ROOT:$WIGGLE2CLICK_ROOT/scripts" OMP_NUM_THREADS=1 \
      timeout 120 "$LIBERO_PYTHON" "$package/check-libero-render.py"
  done
fi
if [[ "$dual" == 1 && "${NODE_ROLE:-}" == rollout ]]; then
  # The rollout pod joins Ray and blocks there. Only the trainer owns output/checkpoints.
  launch_rl "$@"
fi

export RUN_ROOT=${RUN_ROOT:-/job_data/wiggle2click/wiggle_sft_full_2ep_rl300_57f2741_20261210}
mkdir -p "$(dirname "$RUN_ROOT")"
avail_bytes=$(df -PB1 "$(dirname "$RUN_ROOT")" | awk 'END {print $4}')
min_bytes=250000000000
if [[ ${WIGGLE_STAGE_SEQUENCE:-0} == 1 ]]; then min_bytes=600000000000; fi
(( avail_bytes >= min_bytes )) || { echo "Insufficient checkpoint space: $avail_bytes bytes" >&2; exit 1; }
if (( avail_bytes < 380000000000 )); then
  export RL_MAX_ACTOR_CKPT_TO_KEEP=1
  echo "Checkpoint space $avail_bytes bytes: keeping only the latest RL checkpoint"
fi
mkdir "$RUN_ROOT"
if [[ ${WIGGLE_STAGE_SEQUENCE:-0} == 1 ]]; then
  source "$package/paths.sh"
  python3 "$package/merge_robot.py" "$RFT_ROOT" "$package/targets.csv" \
    "$WIGGLE_SFT_ORIGINAL" "$ROBOT_DATASET_DIR"
  SFT_DRY_RUN=1 RUN_RL=0 bash "$runner"
  RUN_RL=0 SKIP_SFT_IF_DONE=0 bash "$runner"
  CUDA_VISIBLE_DEVICES='' "$WORK_DIR/envs/verl/bin/python" "$package/check_epoch4.py" "$RL_INIT_MODEL" \
    2>&1 | tee "$RUN_ROOT/epoch4-preflight.log"
  export AIDI_RL_INIT_MODEL="$RL_INIT_MODEL"
fi
if [[ -n ${AIDI_RL_INIT_MODEL:-} ]]; then
  if [[ ${WIGGLE_ROUND2_RESUME:-0} == 1 ]]; then
    CUDA_VISIBLE_DEVICES='' "$WORK_DIR/envs/verl/bin/python" "$package/check_epoch4.py" "$AIDI_RL_INIT_MODEL"
  fi
  # Verify worker registration before the separate GPU head smoke test.
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
    PYTHONPATH="$PEAR_ROOT/pear/utils/sitecustomize:$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src" \
    "$WORK_DIR/envs/verl/bin/python" "$package/check-worker-dispatch.py" "$AIDI_RL_INIT_MODEL" "$reference_engine" \
    2>&1 | tee "$RUN_ROOT/reference-worker-preflight.log"
  # Fail before consuming a full rollout if reference CPU offload cannot run.
  CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 \
    PYTHONPATH="$PEAR_ROOT/pear/utils/sitecustomize:$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src" \
    "$WORK_DIR/envs/verl/bin/python" -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$package/check-reference-head.py" 2>&1 | tee "$RUN_ROOT/reference-head-preflight.log"
  if [[ "$dual" == 1 ]]; then
    echo "V2_START step=0 actor=SFT4500_E4 reference=SFT4500_E4 resume=disable"
    launch_rl "$@"
  fi
  staged_step20=$(python3 -u "$package/stage-step20.py" "$RESUME_FROM" "$LOCAL_DIR")
  python3 "$package/verify-step20.py" "$staged_step20"
  export RESUME_FROM="$staged_step20"
  echo "STEP20_READY path=$RESUME_FROM storage_rpc_timeout=$TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT"
  launch_rl "$@"
fi
export DATA_ROOT="$LOCAL_DIR/sft-data"
printf '%s  %s\n' \
  50e6c371d05e5fb72ce35b5bf15f91a3ca73a4d86f1f320ff2349d8c128599b6 "$bundle/SHA256SUMS.txt" \
  35a0f225fd5ddd57e016a9a9bfb12fd7b9a55f98f590ac69ad48f578ab23e700 "$bundle/unpack.sh" | sha256sum -c -
bash "$bundle/unpack.sh" "$DATA_ROOT" | tee "$RUN_ROOT/data-audit.log"
exec bash "$runner" trainer.resume_mode=disable
