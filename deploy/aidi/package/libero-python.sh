#!/usr/bin/env bash
set -euo pipefail
export TRITON_PTXAS_PATH="$WORK_DIR/bin/ptxas-12.9"
export LD_LIBRARY_PATH="$WORK_DIR/lib/glvnd${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
egl_dir="$WORK_DIR/lib/nvidia-egl"
if [[ -r "$egl_dir/10_nvidia.json" ]]; then
  export LD_LIBRARY_PATH="$egl_dir:$LD_LIBRARY_PATH"
  export __EGL_VENDOR_LIBRARY_FILENAMES="$egl_dir/10_nvidia.json"
fi
exec "$WORK_DIR/envs/libero/bin/python" "$@"
