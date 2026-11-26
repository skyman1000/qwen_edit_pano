#!/usr/bin/env bash
# Direct RGB semantics, explicit centre geometry, one bounded review of the same world.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
vsw_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
vsw_module=qwen_edit_pano.world_pipeline.completion.visual_semantic_world
vsw_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
vsw_log_dir=qwen_edit_pano/outputs/launch_logs
mkdir -p "$vsw_log_dir"
vsw_log=$(mktemp "$vsw_log_dir/visual_semantic_world_${vsw_stamp}_XXXXXX.log")
vsw_run_token=${vsw_log##*/visual_semantic_world_}
vsw_run_token=${vsw_run_token%.log}
exec > >(tee -a "$vsw_log") 2>&1
vsw_phase=arguments
vsw_root=''
vsw_generation_status=not_started
vsw_report_status=not_started
vsw_finish() {
  vsw_exit=$?
  trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\ngeneration_exit=%s report_exit=%s\n' \
    "$vsw_phase" "$vsw_exit" "$vsw_root" "$vsw_log" "$vsw_generation_status" "$vsw_report_status"
  printf 'phase=%s\nexit_status=%s\noutput=%s\ngeneration_exit=%s\nreport_exit=%s\n' \
    "$vsw_phase" "$vsw_exit" "$vsw_root" "$vsw_generation_status" "$vsw_report_status" > "$vsw_log.status"
  exit "$vsw_exit"
}
trap vsw_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
vsw_action=${1:-run}
case "$vsw_action" in
  run|prepare)
    [[ $# -le 4 ]] || { echo 'Usage: complete_visual_semantic_world.sh run|prepare [NEW_ROOT [OBSERVATION_SUITE [COMPARISON_SUITE]]]' >&2; exit 2; }
    vsw_root=${2:-qwen_edit_pano/outputs/visual_semantic_world_completion_${vsw_run_token}}
    vsw_source=${3:-qwen_edit_pano/outputs/referenced_validation10_continued_20261108_222545_8l891j/eligible_observations}
    vsw_baseline=${4:-qwen_edit_pano/outputs/referenced_validation10_continued_20261108_222545_8l891j/worlds}
    vsw_phase=prepare
    printf 'Preparing %s; model calls have not started.\n' "$vsw_root"
    CUDA_VISIBLE_DEVICES= "$vsw_python" -m "$vsw_module" prepare --root "$vsw_root" --observations-from "$vsw_source" --compare-to "$vsw_baseline"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: complete_visual_semantic_world.sh resume|report ROOT' >&2; exit 2; }
    vsw_root=$2
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
vsw_phase=verify
CUDA_VISIBLE_DEVICES= "$vsw_python" -m "$vsw_module" check --root "$vsw_root"
if [[ $vsw_action == prepare ]]; then
  vsw_phase=prepared
  printf 'Prepared without GPU/API/model calls. Continue with:\nbash qwen_edit_pano/scripts/complete_visual_semantic_world.sh resume %q\n' "$vsw_root"
  exit 0
fi
if [[ $vsw_action != report ]]; then
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    vsw_phase=existing_allocation
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]]; then
      echo 'CUDA_VISIBLE_DEVICES explicitly hides GPUs in this allocation; run this launcher on the login node or in a GPU allocation.' >&2
      exit 2
    fi
    # Avoid a nested srun allocation in an existing GPU job.
    set +e
    "$vsw_python" -u -m "$vsw_module" generate --root "$vsw_root" 2>&1 | tee -a "$vsw_root/generate.log"
    vsw_codes=("${PIPESTATUS[@]}")
    set -e
  else
    vsw_phase=srun_launch
    command -v srun >/dev/null || { echo 'srun is unavailable in this shell; preparation succeeded but GPU execution did not start.' >&2; exit 127; }
    set +e
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
      "$vsw_python" -u -m "$vsw_module" generate --root "$vsw_root" 2>&1 | tee -a "$vsw_root/generate.log"
    vsw_codes=("${PIPESTATUS[@]}")
    set -e
  fi
  vsw_generation_status=${vsw_codes[0]}
  if [[ ${vsw_codes[1]} != 0 && $vsw_generation_status == 0 ]]; then vsw_generation_status=${vsw_codes[1]}; fi
fi
vsw_phase=report
set +e
CUDA_VISIBLE_DEVICES= "$vsw_python" -m "$vsw_module" report --root "$vsw_root" 2>&1 | tee -a "$vsw_root/report.log"
vsw_codes=("${PIPESTATUS[@]}")
set -e
vsw_report_status=${vsw_codes[0]}
if [[ ${vsw_codes[1]} != 0 && $vsw_report_status == 0 ]]; then vsw_report_status=${vsw_codes[1]}; fi
printf 'World-state page: %s/index.html\n' "$vsw_root"
if [[ $vsw_generation_status != not_started && $vsw_generation_status != 0 ]]; then
  vsw_phase=generation_or_launch_failed
  exit "$vsw_generation_status"
fi
if [[ $vsw_report_status != 0 ]]; then vsw_phase=report_incomplete; exit "$vsw_report_status"; fi
vsw_phase=complete
