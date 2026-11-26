#!/usr/bin/env bash
# Frozen current inference; ten independent captures/building; final-only gallery.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
cb_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
cb_wild=${CAUPANO_WILDDET_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/wilddet3d/bin/python}
cb_module=qwen_edit_pano.world_pipeline.completion.cross_building_world
cb_action=${1:-run};cb_root=${2:-};cb_phase=arguments;cb_first_failure=0
mkdir -p qwen_edit_pano/outputs/launch_logs
cb_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
cb_log=$(mktemp "qwen_edit_pano/outputs/launch_logs/cross_building_${cb_stamp}_XXXXXX.log")
cb_token=${cb_log##*/cross_building_};cb_token=${cb_token%.log}
exec > >(tee -a "$cb_log") 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SAM3_COMPILE=0
cb_cpu() { CUDA_VISIBLE_DEVICES= "$cb_python" -m "$cb_module" "$@"; }
cb_finish() {
  cb_exit=$?;trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\n' "$cb_phase" "$cb_exit" "$cb_root" "$cb_log"
  printf 'phase=%s\nexit_status=%s\noutput=%s\n' "$cb_phase" "$cb_exit" "$cb_root" > "$cb_log.status"
  if [[ -n $cb_root ]]; then printf 'Current-version cross-building gallery: %s/index.html\n' "$cb_root";fi
  exit "$cb_exit"
}
trap cb_finish EXIT
[[ $# -le 2 ]] || { echo 'Usage: validate_cross_building_world.sh run|prepare [NEW_ROOT]; resume|report ROOT' >&2;exit 2; }
case "$cb_action" in
  run|prepare)
    cb_root=${cb_root:-qwen_edit_pano/outputs/cross_building_${cb_token}};cb_phase=prepare
    cb_flags=(--views "${CAUPANO_CROSS_VIEWS:-10}" --policy "${CAUPANO_CROSS_POLICY:-unseen}")
    if [[ -n ${CAUPANO_CROSS_BUILDINGS:-} ]];then cb_flags+=(--buildings "$CAUPANO_CROSS_BUILDINGS");fi
    if [[ -n ${CAUPANO_CROSS_MANIFEST:-} ]];then cb_flags+=(--manifest "$CAUPANO_CROSS_MANIFEST");fi
    cb_cpu plan --root "$cb_root" "${cb_flags[@]}"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'resume/report requires ROOT' >&2;exit 2; }
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2;exit 2 ;;
esac
cb_cpu check --root "$cb_root"
if [[ $cb_action == prepare ]];then
  cb_phase=prepared_no_model_calls
  printf 'Continue:\nbash qwen_edit_pano/scripts/validate_cross_building_world.sh resume %q\n' "$cb_root"
  exit 0
fi
if [[ $cb_action == report ]];then cb_phase=report;cb_cpu report --root "$cb_root";exit 0;fi

cb_gpu() {
  local interpreter=$1 module=$2 action=$3 target=$4 logfile=$5
  local -a options=("$action" --root "$target") statuses
  if [[ $module == qwen_edit_pano.world_pipeline.completion.assembly_multiscene ]];then
    options+=(--backend qwen)
  else
    options+=(--building "$cb_building")
  fi
  if [[ -n ${SLURM_JOB_ID:-} ]];then
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]];then
      echo 'This allocation explicitly hides GPUs; generation not started.' >&2;return 2
    fi
    "$interpreter" -u -m "$module" "${options[@]}" 2>&1 | tee -a "$logfile"
    statuses=("${PIPESTATUS[@]}")
  else
    command -v srun >/dev/null || { echo 'srun unavailable; no generation started.' >&2;return 127; }
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time="${CAUPANO_CROSS_TIME_LIMIT:-04:00:00}" \
      "$interpreter" -u -m "$module" "${options[@]}" 2>&1 | tee -a "$logfile"
    statuses=("${PIPESTATUS[@]}")
  fi
  if [[ ${statuses[0]} != 0 ]];then return "${statuses[0]}";fi
  return "${statuses[1]}"
}
cb_phase=buildings
cb_list=$(cb_cpu list-buildings --root "$cb_root")
while IFS= read -r cb_building;do
  cb_dir=$cb_root/buildings/$cb_building
  for cb_stage in observer2d observer3d worlds;do
    cb_phase=$cb_building/$cb_stage
    cb_interpreter=$cb_python;cb_target=$cb_dir/observations
    cb_step_module=qwen_edit_pano.world_pipeline.completion.assembly_multiscene
    cb_step_action=$cb_stage
    if [[ $cb_stage == observer3d ]];then cb_interpreter=$cb_wild;fi
    if [[ $cb_stage == worlds ]];then cb_target=$cb_root;cb_step_module=$cb_module;cb_step_action=generate;fi
    set +e
    cb_gpu "$cb_interpreter" "$cb_step_module" "$cb_step_action" "$cb_target" "$cb_dir/$cb_stage.log"
    cb_code=$?
    set -e
    cb_cpu record-exit --root "$cb_root" --building "$cb_building" --phase "$cb_stage" --exit-code "$cb_code"
    if [[ $cb_code != 0 && $cb_first_failure == 0 ]];then cb_first_failure=$cb_code;fi
    # Exit 1 describes per-view failures: valid other views may continue.
    # Infrastructure/launch failures stop dependent stages of this building.
    if [[ $cb_code != 0 && $cb_code != 1 ]];then break;fi
  done
  cb_phase=$cb_building/report
  cb_cpu report --root "$cb_root"
done <<< "$cb_list"
cb_phase=final_check
set +e
cb_cpu final-check --root "$cb_root"
cb_final=$?
set -e
if [[ $cb_first_failure != 0 ]];then cb_phase=partial_or_failed;exit "$cb_first_failure";fi
if [[ $cb_final != 0 ]];then cb_phase=partial_or_failed;exit "$cb_final";fi
cb_phase=complete_needs_manual_review
