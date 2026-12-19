# Shared by the E4 start and Step 20 resume. Sourced after loading private settings.
export AIDI_RL_INIT_MODEL="${AIDI_RL_INIT_MODEL:?Set AIDI_RL_INIT_MODEL in the job environment or cluster.env}"
export WIGGLE_VAL400=1
export WIGGLE_REPLAY_ENABLE=1 WIGGLE_REPLAY_INTERVAL=1 WIGGLE_REPLAY_GLOBAL_BATCH=16
export WIGGLE_REPLAY_MIX=4,4,4,4 WIGGLE_REPLAY_COEF=0.01 WIGGLE_REPLAY_SEED=42
export WIGGLE_REPLAY_DATA_ROOT="${WIGGLE_REPLAY_DATA_ROOT:?Set WIGGLE_REPLAY_DATA_ROOT in the job environment or cluster.env}"
export WIGGLE_JOINT_GROUNDER=1 WIGGLE_STATELESS_PLANNER=1

set -a
source "$package/Wiggle2Click-RL/configs/executor/V1.env"
set +a
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=1800
export WIGGLE_V2_LENGTH=${WIGGLE_V2_LENGTH:-1}
export WIGGLE_V2_FORMAT=${WIGGLE_V2_FORMAT:-1}
export WIGGLE_V2_STAGE=${WIGGLE_V2_STAGE:-1}
export WIGGLE_V2_PAIRS=${WIGGLE_V2_PAIRS:-1}
credit_flags=(WIGGLE_V2_LENGTH WIGGLE_V2_FORMAT WIGGLE_V2_STAGE WIGGLE_V2_PAIRS)
for key in "${credit_flags[@]}"; do
  [[ ${!key} == 0 || ${!key} == 1 ]] || { echo "Invalid $key" >&2; exit 1; }
  echo "RL_V2 $key=${!key}"
done
export WIGGLE_V2_PREFIX_SCALE=${WIGGLE_V2_PREFIX_SCALE:-0.30}
python3 -c 'import sys; x=float(sys.argv[1]); sys.exit(0 if 0 <= x <= 1 else "Invalid WIGGLE_V2_PREFIX_SCALE")' "$WIGGLE_V2_PREFIX_SCALE"
echo "RL_V2 WIGGLE_V2_PREFIX_SCALE=$WIGGLE_V2_PREFIX_SCALE"
ray_args=("+ray_kwargs.ray_init.runtime_env.env_vars.TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT='1800'")
for key in "${credit_flags[@]}" WIGGLE_V2_PREFIX_SCALE WIGGLE_FIX_GRIPPER_RESET WIGGLE_DETERMINISTIC_REANCHOR WIGGLE_VALIDATE_JACOBIAN WIGGLE_VERIFY_CONVERGENCE WIGGLE_SERVO_FEEDBACK_V2 WIGGLE_EXECUTOR_LOG; do
  ray_args+=("+ray_kwargs.ray_init.runtime_env.env_vars.$key='${!key}'")
done
export AIDI_RL_INIT_MODEL="${AIDI_RL_INIT_MODEL%/}"
grep -Fxq 'step=9116 epoch=4.0 tag=epoch_4.0' "$AIDI_RL_INIT_MODEL/SFT_DONE.txt"
