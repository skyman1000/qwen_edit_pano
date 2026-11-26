#!/usr/bin/env bash
# Frozen completion method; prespecified new RGBs; keep all scheduled failures.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
pv_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
pv_wild_python=${CAUPANO_WILDDET_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/wilddet3d/bin/python}
pv_module=qwen_edit_pano.world_pipeline.completion.evaluate_placement_world
pv_model=qwen_edit_pano.world_pipeline.completion.placement_program_world
pv_plan=${CAUPANO_VALIDATION_PLAN:-qwen_edit_pano/data/placement_validation25_20261109_001}
pv_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
mkdir -p qwen_edit_pano/outputs/launch_logs
pv_log=$(mktemp "qwen_edit_pano/outputs/launch_logs/placement_validation25_${pv_stamp}_XXXXXX.log")
pv_token=${pv_log##*/placement_validation25_}; pv_token=${pv_token%.log}
exec > >(tee -a "$pv_log") 2>&1
pv_phase=arguments; pv_root=''; pv_2d=not_started; pv_3d=not_started; pv_world=not_started; pv_report=not_started
pv_finish() {
  pv_exit=$?; trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\nobserver2d_exit=%s observer3d_exit=%s completion_exit=%s report_exit=%s\n' \
    "$pv_phase" "$pv_exit" "$pv_root" "$pv_log" "$pv_2d" "$pv_3d" "$pv_world" "$pv_report"
  printf 'phase=%s\nexit_status=%s\noutput=%s\nobserver2d_exit=%s\nobserver3d_exit=%s\ncompletion_exit=%s\nreport_exit=%s\n' \
    "$pv_phase" "$pv_exit" "$pv_root" "$pv_2d" "$pv_3d" "$pv_world" "$pv_report" > "$pv_log.status"
  exit "$pv_exit"
}
trap pv_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SAM3_COMPILE=0
pv_action=${1:-run}
[[ $# -le 2 ]] || { echo 'Usage: validate_placement_world25.sh run|prepare [NEW_ROOT]; resume|report ROOT' >&2; exit 2; }
case "$pv_action" in
  run|prepare)
    pv_root=${2:-qwen_edit_pano/outputs/placement_validation25_${pv_token}}
    pv_phase=prepare
    CUDA_VISIBLE_DEVICES= "$pv_python" -m "$pv_module" prepare --root "$pv_root" --plan "$pv_plan"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'resume/report requires ROOT' >&2; exit 2; }
    pv_root=$2; pv_phase=verify
    CUDA_VISIBLE_DEVICES= "$pv_python" -m "$pv_module" check --root "$pv_root"
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
if [[ $pv_action == prepare ]]; then
  pv_phase=prepared
  printf 'Prepared fixed validation inputs; no model calls. Continue:\nbash qwen_edit_pano/scripts/validate_placement_world25.sh resume %q\n' "$pv_root"
  exit 0
fi

pv_gpu() {
  local interpreter=$1 module=$2 action=$3 target=$4 logfile=$5
  local -a codes extra=()
  if [[ $module == qwen_edit_pano.world_pipeline.completion.assembly_multiscene ]]; then extra=(--backend qwen); fi
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]]; then
      echo 'CUDA_VISIBLE_DEVICES hides GPUs in this allocation; generation did not start.' >&2
      return 2
    fi
    "$interpreter" -u -m "$module" "$action" --root "$target" "${extra[@]}" 2>&1 | tee -a "$logfile"
    codes=("${PIPESTATUS[@]}")
  else
    command -v srun >/dev/null || { echo 'srun is unavailable; no generation started.' >&2; return 127; }
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time="${CAUPANO_VALIDATION_TIME_LIMIT:-04:00:00}" \
      "$interpreter" -u -m "$module" "$action" --root "$target" "${extra[@]}" 2>&1 | tee -a "$logfile"
    codes=("${PIPESTATUS[@]}")
  fi
  if [[ ${codes[0]} != 0 ]]; then return "${codes[0]}"; fi
  return "${codes[1]}"
}

pv_abort() {
  local original_code=$1
  pv_phase=report_after_execution_failure
  set +e
  CUDA_VISIBLE_DEVICES= "$pv_python" -m "$pv_module" report --root "$pv_root"
  pv_report=$?
  set -e
  echo 'Execution/launch failure retained; see per-stage exits and the report. The original exit code is preserved.' >&2
  pv_phase=execution_or_launch_failed
  exit "$original_code"
}

if [[ $pv_action != report ]]; then
  if [[ ! -f $pv_root/staging.json ]]; then
    pv_phase=observer2d
    set +e
    pv_gpu "$pv_python" qwen_edit_pano.world_pipeline.completion.assembly_multiscene observer2d "$pv_root/observations" "$pv_root/observations/observer2d.log"
    pv_2d=$?
    set -e
    printf 'observer2d\t%s\t%s\n' "$pv_2d" "$pv_log" >> "$pv_root/launcher_stage_exits.tsv"
    if [[ $pv_2d != 0 && $pv_2d != 1 ]]; then pv_abort "$pv_2d"; fi
    pv_phase=observer3d
    set +e
    pv_gpu "$pv_wild_python" qwen_edit_pano.world_pipeline.completion.assembly_multiscene observer3d "$pv_root/observations" "$pv_root/observations/observer3d.log"
    pv_3d=$?
    set -e
    printf 'observer3d\t%s\t%s\n' "$pv_3d" "$pv_log" >> "$pv_root/launcher_stage_exits.tsv"
    if [[ $pv_3d != 0 && $pv_3d != 1 ]]; then pv_abort "$pv_3d"; fi
    pv_phase=stage_eligible_inputs
    set +e
    CUDA_VISIBLE_DEVICES= "$pv_python" -m "$pv_module" stage-worlds --root "$pv_root"
    pv_stage=$?
    set -e
    if [[ $pv_stage != 0 ]]; then pv_abort "$pv_stage"; fi
  fi
  if [[ -f $pv_root/worlds/placement_program_world_run.json ]]; then
    pv_phase=completion
    set +e
    pv_gpu "$pv_python" "$pv_model" generate "$pv_root/worlds" "$pv_root/worlds/generate.log"
    pv_world=$?
    set -e
    printf 'completion\t%s\t%s\n' "$pv_world" "$pv_log" >> "$pv_root/launcher_stage_exits.tsv"
    if [[ $pv_world != 0 && $pv_world != 1 ]]; then pv_abort "$pv_world"; fi
  fi
fi
pv_phase=report
pv_flags=()
if [[ $pv_action != report ]]; then pv_flags=(--final); fi
set +e
CUDA_VISIBLE_DEVICES= "$pv_python" -m "$pv_module" report --root "$pv_root" "${pv_flags[@]}" 2>&1 | tee -a "$pv_root/report.log"
pv_codes=("${PIPESTATUS[@]}")
set -e
pv_report=${pv_codes[0]}
if [[ ${pv_codes[1]} != 0 && $pv_report == 0 ]]; then pv_report=${pv_codes[1]}; fi
printf 'Fixed-method new-view validation: %s/index.html\n' "$pv_root"
if [[ $pv_report == 3 ]]; then pv_phase=eligible_completed_upstream_partial; exit 3; fi
if [[ $pv_report != 0 ]]; then pv_phase=validation_or_report_incomplete; exit "$pv_report"; fi
if [[ $pv_world != not_started && $pv_world != 0 ]]; then pv_phase=completion_incomplete; exit "$pv_world"; fi
pv_phase=complete_needs_manual_review
