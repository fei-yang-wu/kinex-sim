#!/usr/bin/env bash
# Run a command in ImitationLab's Isaac Lab 3.0 interpreter (Newton, MuJoCo-Warp, ovrtx) with the vega_wuji
# paths, cleanly: no Pixi, Conda, ament or colcon variables of the calling (ROS) environment.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
python="${VEGA_WUJI_PYTHON:-/home/fwu91/Documents/SL/ImitationLab/.pixi/envs/isaaclab/bin/python}"
keep=(HOME USER LOGNAME TERM DISPLAY XDG_RUNTIME_DIR CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES TMPDIR
      KINEX_SIM_RUN_DIR VEGA_WUJI_CACHE VEGA_WUJI_SOLVER VEGA_WUJI_RENDER VEGA_WUJI_STAGES VEGA_WUJI_GRAPH
      VEGA_WUJI_SIM_ONLY_PRIVILEGED_EXPERT)
args=()
for name in "${keep[@]}"; do [[ -n "${!name:-}" ]] && args+=("$name=${!name}"); done
path=$(tr ':' '\n' <<<"$PATH" | grep -v '/.pixi/envs/' | paste -sd: -)
exec env -i "${args[@]}" PATH="$path" OVRTX_SKIP_USD_CHECK=1 \
  PYTHONPATH="$root/src:$root/simulators/vega_wuji:$root/.runtime/vega_wuji" \
  "$python" "$@"
