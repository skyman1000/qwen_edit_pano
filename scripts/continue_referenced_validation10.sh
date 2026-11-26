#!/usr/bin/env bash
# Continue the frozen completion model; do not rerun or fabricate observations.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
cv_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
cv_module=qwen_edit_pano.world_pipeline.completion.continue_referenced_validation
cv_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
mkdir -p qwen_edit_pano/outputs/launch_logs
cv_log=$(mktemp "qwen_edit_pano/outputs/launch_logs/continuation10_${cv_stamp}_XXXXXX.log")
cv_token=${cv_log##*/continuation10_}; cv_token=${cv_token%.log}
exec > >(tee -a "$cv_log") 2>&1
cv_phase=arguments; cv_root=''; cv_completion_code=not_started
cv_finish() {
  cv_code=$?; trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\ncompletion_exit=%s\n' "$cv_phase" "$cv_code" "$cv_root" "$cv_log" "$cv_completion_code"
  printf 'phase=%s\nexit_status=%s\noutput=%s\ncompletion_exit=%s\n' "$cv_phase" "$cv_code" "$cv_root" "$cv_completion_code" > "$cv_log.status"
  exit "$cv_code"
}
trap cv_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cv_action=${1:-run}
case "$cv_action" in
  run|prepare)
    [[ $# -le 3 ]] || { echo 'Usage: continue_referenced_validation10.sh run|prepare [NEW_ROOT [ORIGINAL_EVALUATION]]' >&2; exit 2; }
    cv_root=${2:-qwen_edit_pano/outputs/referenced_validation10_continued_${cv_token}}
    cv_source=${3:-qwen_edit_pano/outputs/referenced_validation10_20261108_001}
    cv_phase=prepare
    CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" prepare --root "$cv_root" --source "$cv_source"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'resume/report requires ROOT' >&2; exit 2; }; cv_root=$2
    cv_phase=verify
    CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" check --root "$cv_root"
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
if [[ $cv_action == prepare ]]; then
  cv_phase=prepared
  printf 'Prepared without model calls. Continue:\nbash qwen_edit_pano/scripts/continue_referenced_validation10.sh resume %q\n' "$cv_root"
  exit 0
fi
if [[ $cv_action != report ]]; then
  cv_phase=completion
  set +e
  bash qwen_edit_pano/scripts/complete_referenced_world.sh resume "$cv_root/worlds"
  cv_completion_code=$?
  set -e
fi
cv_phase=report
CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" report --root "$cv_root"
printf 'Ten scheduled views, eligible completion and input failures: %s/index.html\n' "$cv_root"
if [[ $cv_completion_code != not_started && $cv_completion_code != 0 ]]; then
  cv_phase=completion_or_visualization_failed; exit "$cv_completion_code"
fi
if [[ $cv_action == report ]]; then cv_phase=report_only; exit 0; fi
set +e
CUDA_VISIBLE_DEVICES= "$cv_python" - "$cv_root" <<'PY'
import json,sys
from pathlib import Path
r=json.loads((Path(sys.argv[1])/'evaluation_results.json').read_text())
if r['exported_worlds'] < r['eligible_observations']:
    print('Some eligible worlds are not exported; inspect per-scene summaries.',flush=True)
    sys.exit(1)
if r['upstream_blocked']:
    print('Eligible worlds finished. Original upstream observation failure retained; full ten-view evaluation is partial. Exit 3 denotes this known input failure, not a GPU error.',flush=True)
    sys.exit(3)
PY
cv_final_code=$?
set -e
if [[ $cv_final_code == 3 ]]; then cv_phase=eligible_completed_upstream_partial; exit 3; fi
if [[ $cv_final_code != 0 ]]; then cv_phase=eligible_completion_incomplete; exit "$cv_final_code"; fi
cv_phase=complete
