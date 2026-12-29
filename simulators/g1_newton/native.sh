#!/usr/bin/env bash
# Run a command in ImitationLab's Isaac Lab 3.0 interpreter (Newton, MuJoCo-Warp, ovrtx) with the g1_newton
# paths, cleanly: no Pixi, Conda, ament or colcon variables of the calling (ROS) environment.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
python="${G1_NEWTON_PYTHON:-/home/fwu91/Documents/SL/ImitationLab/.pixi/envs/isaaclab/bin/python}"
keep=(HOME USER LOGNAME TERM DISPLAY XDG_RUNTIME_DIR CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES TMPDIR
      KINEX_SIM_RUN_DIR HALO_IL_ROOT G1_NEWTON_SOLVER G1_NEWTON_DEBUG G1_NEWTON_RENDER G1_NEWTON_STAGES)
args=()
for name in "${keep[@]}"; do [[ -n "${!name:-}" ]] && args+=("$name=${!name}"); done
path=$(tr ':' '\n' <<<"$PATH" | grep -v '/.pixi/envs/' | paste -sd: -)
exec env -i "${args[@]}" PATH="$path" OVRTX_SKIP_USD_CHECK=1 \
  PYTHONPATH="$root/src:$root/simulators/g1_newton:$root/.runtime/g1_newton" \
  "$python" "$@"
