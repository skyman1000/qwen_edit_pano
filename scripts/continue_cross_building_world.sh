#!/usr/bin/env bash
# Corrected orchestration for existing frozen plans; no inference-method change.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
cc_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
cc_action=${1:-resume};cc_root=${2:-qwen_edit_pano/outputs/cross_building70_20261110_001}
[[ $# -le 2 ]] || { echo 'Usage: continue_cross_building_world.sh resume|status|report [ROOT]' >&2;exit 2; }
case "$cc_action" in resume|status|report) ;; *) echo 'Actions: resume, status, report' >&2;exit 2;;esac
mkdir -p qwen_edit_pano/outputs/launch_logs
cc_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
cc_log=$(mktemp "qwen_edit_pano/outputs/launch_logs/cross_building_continue_${cc_stamp}_XXXXXX.log")
exec > >(tee -a "$cc_log") 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SAM3_COMPILE=0
cc_finish() {
  cc_exit=$?;trap - EXIT
  printf 'action=%s exit_status=%s output=%s\nlaunch_log=%s\n' "$cc_action" "$cc_exit" "$cc_root" "$cc_log"
  printf 'action=%s\nexit_status=%s\noutput=%s\n' "$cc_action" "$cc_exit" "$cc_root" > "$cc_log.status"
  printf 'Current-version gallery: %s/index.html\n' "$cc_root"
  exit "$cc_exit"
}
trap cc_finish EXIT
# Keep the orchestrator's normal GPU-allocation environment. It launches model
# workers as separate processes with DEVNULL stdin; CPU checks do not load models.
"$cc_python" -u -m qwen_edit_pano.world_pipeline.completion.continue_cross_building_world \
  "$cc_action" --root "$cc_root" < /dev/null
