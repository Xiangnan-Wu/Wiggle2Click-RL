# shellcheck shell=bash disable=SC2034
# Sourced, not run: Qwen3.5-9B model & hardware profile for Wiggle-to-Click x PEAR GRPO.
# Caller sets: GPU (h100_4gpu | h200_32gpu | gb300_8gpu | b300_8gpu), MODEL, RUN, MAX_MODEL_LEN.
#
# CRITICAL Qwen3.5-9B note:
# - Qwen3_5TrainingKernels is model-size agnostic (any dense qwen3_5 on Hopper/Blackwell) -> KEEP ON!
# - Qwen3_5RolloutKernels is hardcoded to 27B TP4 (Hopper) / TP2 (Blackwell) -> MUST set rollout.kernels=null
#   for Qwen3.5-9B TP=1 replicas so native vLLM serves Qwen3.5-9B cleanly.

MODEL_MODULES=pear.models.qwen3_5.tool_parser
SPECULATIVE_TOKENS=${SPECULATIVE_TOKENS:-0}

model_image_tokens() {
  local token_px=32
  local columns=$((($1 + token_px / 2) / token_px))
  local rows=$((($2 + token_px / 2) / token_px))
  echo $((columns * rows))
}

# Single-node 4xH100 80GB:
#   GPU 0-1: FSDP2 Trainer (FSDP=2, SP=2, HBM activations w/ optimizer offload for max fwd/bwd speed)
#   GPU 2:   vLLM Rollout Replica (TP=1, native vLLM Qwen3.5, pure GPU KV cache)
#   GPU 3:   Frozen Qwen3.5-9B Grounder (0.40 util ~= 32 GB) + 16 warm SAM 2.1 Hiera-Large / EGL workers (~35 GB)
configure_h100_4gpu() {
  TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-2}
  ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-1}
  TRAINER_NNODES=${TRAINER_NNODES:-1}
  ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
  TP=${TP:-1}
  SP=${SP:-2}
  FSDP_SIZE=${FSDP_SIZE:-2}
  SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-12}
  TRTLLM_ARGS=()
  LMCACHE_ARGS=("+actor_rollout_ref.rollout.custom.lmcache={enable: false}")
  ATTN_IMPL='{text_config: flash_attention_3, vision_config: flash_attention_2}'
  RETAIN_ATTN=false
  TOK_PER_GPU=$(((MAX_MODEL_LEN + SP - 1) / SP))
  ACTIVATION_OFFLOAD_ARGS=(actor_rollout_ref.model.enable_activation_offload="${ACTIVATION_OFFLOAD:-False}")
  TQ_NODE_RESOURCE=trainer
}

# Multi-node 32xH200 (4 x 8xH200) scale-up:
#   e.g. TRAINER_NNODES=1 (8xH200, FSDP=8, SP=4) + ROLLOUT_NNODES=2..3 (16..24 TP=1 replicas!)
configure_h200_32gpu() {
  TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-8}
  ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-8}
  TRAINER_NNODES=${TRAINER_NNODES:-1}
  ROLLOUT_NNODES=${ROLLOUT_NNODES:-3}
  TP=${TP:-1}
  SP=${SP:-4}
  FSDP_SIZE=${FSDP_SIZE:-8}
  SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-16}
  TRTLLM_ARGS=()
  LMCACHE_ARGS=("+actor_rollout_ref.rollout.custom.lmcache={enable: false}")
  ATTN_IMPL='{text_config: flash_attention_3, vision_config: flash_attention_2}'
  RETAIN_ATTN=false
  TOK_PER_GPU=$(((MAX_MODEL_LEN + SP - 1) / SP))
  ACTIVATION_OFFLOAD_ARGS=(actor_rollout_ref.model.enable_activation_offload=False)
  TQ_NODE_RESOURCE=trainer
}

# Single-node 8xB300 (288 GB HBM3e/GPU) or 2x4 GB300 scale-up (Blackwell):
#   GPUs 0-3: FSDP2 Trainer (FSDP=4, Ulysses SP=4, FA4, TOK_PER_GPU=69632, zero CPU offload)
#             + Hybrid Rollout vLLM replicas when HYBRID_ENGINE=1 (4+4 = 8x TP=1 replicas during rollout!)
#   GPUs 4-7: 4x Always-On Standalone TP=1 vLLM Rollout + 64x warm SAM 2.1 / MuJoCo EGL workers (16/GPU)
# Note: Never validates GPU model name — adapts purely via overridable B300 high-speed defaults.
configure_b300_8gpu() {
  TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-4}
  ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-4}
  TRAINER_NNODES=${TRAINER_NNODES:-1}
  ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
  TP=${TP:-1}
  SP=${SP:-4}
  FSDP_SIZE=${FSDP_SIZE:-4}
  SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-16}
  if [ "${USE_TRTLLM_ATTN:-1}" = "1" ]; then
    TRTLLM_ARGS=("+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_config={use_trtllm_attention: true}")
  else
    TRTLLM_ARGS=()
  fi
  LMCACHE_ARGS=("+actor_rollout_ref.rollout.custom.lmcache={enable: false}")
  ATTN_IMPL=${ATTN_IMPL:-flash_attention_4}
  RETAIN_ATTN=${RETAIN_ATTN:-true}
  TOK_PER_GPU=${TOK_PER_GPU:-69632}
  ACTIVATION_OFFLOAD_ARGS=(actor_rollout_ref.model.enable_activation_offload="${ACTIVATION_OFFLOAD:-False}")
  PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
  OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-False}
  OPTIMIZER_OFFLOAD_STEP=${OPTIMIZER_OFFLOAD_STEP:-False}
  TQ_NODE_RESOURCE=${TQ_NODE_RESOURCE:-trainer}
}

case "$GPU" in
  h100_4gpu) configure_h100_4gpu ;;
  h200_32gpu) configure_h200_32gpu ;;
  gb300_8gpu | b300_8gpu) configure_b300_8gpu ;;
  *)
    echo "unknown GPU profile '$GPU' (expected: h100_4gpu | h200_32gpu | b300_8gpu | gb300_8gpu)" >&2
    exit 1
    ;;
esac

MODEL_ARGS=(
  +qwen3_5=config
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.trust_remote_code=True
  "+actor_rollout_ref.model.override_config.attn_implementation=$ATTN_IMPL"
  +data.apply_chat_template_kwargs.enable_thinking=true
)

MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  # Native vLLM Qwen3.5 model for 9B TP=1 (PEAR's Qwen3_5RolloutKernels is 27B TP4/TP2 only)
  actor_rollout_ref.rollout.kernels=null
  "${TRTLLM_ARGS[@]}"
  "${LMCACHE_ARGS[@]}"
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL:-0.85}"
)

MODEL_TRAINING_ARGS=(
  actor_rollout_ref.model.gradient_checkpointing_retain_attention="$RETAIN_ATTN"
  actor_rollout_ref.model.use_liger=true
  "${ACTIVATION_OFFLOAD_ARGS[@]}"
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="$SP"
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$FSDP_SIZE"
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOK_PER_GPU"
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$TOK_PER_GPU"
  actor_rollout_ref.actor.fsdp_config.param_offload="${PARAM_OFFLOAD:-False}"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIMIZER_OFFLOAD:-True}"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload_step="${OPTIMIZER_OFFLOAD_STEP:-True}"
  "+transfer_queue.backend.SimpleStorage.required_node_resource=$TQ_NODE_RESOURCE"
)
if [ -n "${USE_GPU_BACKEND:-}" ]; then
  MODEL_TRAINING_ARGS+=(actor_rollout_ref.actor.fsdp_config.use_gpu_backend="$USE_GPU_BACKEND")
fi
