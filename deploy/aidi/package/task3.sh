#!/usr/bin/env bash
set -euo pipefail
package=${WORKING_PATH:?}
source "$package/paths.sh"

# ponytail: fail before unpacking if the queue starts us ahead of the producer.
python3 "$package/check_rft_summary.py" "$RFT_ROOT/summary.json" "$package/targets.csv"

export RUN_ROOT=/job_data/wiggle2click/wiggle_rft_followon_full_a3_4ep_rl3e6_format_strict_20261216
export ROBOT_DATASET_DIR="$RUN_ROOT/wiggle_pure_air_sft_merged_4500_v2"
export SFT_OUT_DIR="$RUN_ROOT/sft_full_a3_4ep"
export RL_INIT_TAG=epoch_4.0 RL_INIT_MODEL="$SFT_OUT_DIR/epoch_4.0"
export RL_RUN_DIR="$RUN_ROOT/rl_phase_b1_from_epoch_4.0_300steps"
export SFT_TRAIN_MODE=full SFT_ABLATION=A3 SFT_USE_ALL_POOL=1 SFT_EPOCHS=4
export SFT_SAVE_EVERY_EPOCHS=0.5 SFT_NPROC=8 SFT_MAX_LENGTH=4096 SFT_SEED=42
export SFT_LR=1e-5 SFT_WEIGHT_DECAY=0.01 SFT_WARMUP_RATIO=0.05 SFT_MAX_GRAD_NORM=1.0
export SFT_GRAD_ACCUM=8 SFT_NUM_WORKERS=4 SFT_ATTN_IMPL=sdpa SFT_GRAD_CKPT_FLAG=--no-grad-ckpt
export WIGGLE_STAGE_SEQUENCE=1
unset RESUME_FROM AIDI_RL_INIT_MODEL RESET_OPTIMIZER

mkdir -p "$(dirname "$RUN_ROOT")"
test ! -e "$RUN_ROOT"
scratch=$(mktemp -d /var/tmp/wiggle-followon-sft-data.XXXXXX)
tar --no-same-owner -xzf "$GENERAL_ARCHIVE" -C "$scratch"
export GENERAL_DATASET_DIR="$scratch/wiggle_general_cotrain_v2"
for archive in robot_1400_meta.tar.gz robot_1400_images_libero_obj_goal.tar.gz \
  robot_1400_images_libero_spatial_p1.tar.gz robot_1400_images_libero_10.tar.gz \
  robot_1400_images_simpler.tar.gz robot_1400_images_robotwin_dual.tar.gz; do
  tar --no-same-owner -xzf "$ROBOT_BUNDLE/$archive" -C "$scratch"
done
export WIGGLE_SFT_ORIGINAL="$scratch/wiggle_pure_air_sft_merged_1400"
exec bash "$package/run.sh" trainer.resume_mode=disable
