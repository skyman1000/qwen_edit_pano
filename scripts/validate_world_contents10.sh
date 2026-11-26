#!/usr/bin/env bash
# Evaluation orchestration only. Frozen v1 -> E1b -> one content extension.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
cv_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
cv_module=qwen_edit_pano.world_pipeline.completion.review_content_world
cv_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
mkdir -p qwen_edit_pano/outputs/launch_logs
cv_log=$(mktemp "qwen_edit_pano/outputs/launch_logs/content_validation_${cv_stamp}_XXXXXX.log")
cv_token=${cv_log##*/content_validation_};cv_token=${cv_token%.log}
exec > >(tee -a "$cv_log") 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
cv_action=${1:-run};cv_root='';cv_phase=arguments
cv_finish() {
  cv_exit=$?;trap - EXIT
  if [[ -f $cv_root/validation.json && $cv_action != prepare ]]; then
    set +e
    CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" evaluation-report --root "$cv_root"
    cv_report=$?
    set -e
    if [[ $cv_exit == 0 && $cv_report != 0 ]]; then cv_exit=$cv_report; fi
  fi
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\n' "$cv_phase" "$cv_exit" "$cv_root" "$cv_log"
  printf 'phase=%s\nexit_status=%s\noutput=%s\n' "$cv_phase" "$cv_exit" "$cv_root" > "$cv_log.status"
  if [[ -n $cv_root ]]; then printf 'Fixed-method validation: %s/index.html\n' "$cv_root"; fi
  exit "$cv_exit"
}
trap cv_finish EXIT
[[ $# -le 2 ]] || { echo 'Usage: validate_world_contents10.sh run|prepare [NEW_ROOT]; resume|report ROOT' >&2;exit 2; }
case "$cv_action" in
  run|prepare)
    cv_root=${2:-qwen_edit_pano/outputs/content_validation_${cv_token}}
    cv_phase=select_and_freeze_plan
    CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" plan --root "$cv_root" --count "${CAUPANO_CONTENT_VALIDATION_COUNT:-10}"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'resume/report requires ROOT' >&2;exit 2; }
    cv_root=$2
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2;exit 2 ;;
esac
CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" check-plan --root "$cv_root"
if [[ $cv_action == prepare ]]; then
  cv_phase=prepared_no_model_calls
  printf 'Inputs selected without model calls. Continue:\nbash qwen_edit_pano/scripts/validate_world_contents10.sh resume %q\n' "$cv_root"
  exit 0
fi
if [[ $cv_action == report ]]; then cv_phase=report;exit 0;fi

cv_phase=observation_and_v1
if [[ -f $cv_root/baseline/evaluation.json ]]; then
  bash qwen_edit_pano/scripts/validate_placement_world25.sh resume "$cv_root/baseline"
else
  CAUPANO_VALIDATION_PLAN="$cv_root/plan" bash qwen_edit_pano/scripts/validate_placement_world25.sh run "$cv_root/baseline"
fi
CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" check-plan --root "$cv_root"
cv_phase=horizontal_control
if [[ -f $cv_root/horizontal/functional_relation_run.json ]]; then
  bash qwen_edit_pano/scripts/refine_functional_world.sh resume "$cv_root/horizontal"
else
  bash qwen_edit_pano/scripts/refine_functional_world.sh run "$cv_root/horizontal" "$cv_root/baseline/worlds" none
fi
CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" check-plan --root "$cv_root"
cv_phase=one_content_extension
if [[ -f $cv_root/contents/content_completion_run.json ]]; then
  bash qwen_edit_pano/scripts/complete_world_contents.sh resume "$cv_root/contents"
else
  bash qwen_edit_pano/scripts/complete_world_contents.sh run "$cv_root/contents" "$cv_root/horizontal"
fi
CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" check-plan --root "$cv_root"
CUDA_VISIBLE_DEVICES= "$cv_python" -m "$cv_module" final-check --root "$cv_root"
cv_phase=complete_needs_manual_review
