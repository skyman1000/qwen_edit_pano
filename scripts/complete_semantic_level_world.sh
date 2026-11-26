#!/usr/bin/env bash
# RGB only for functional context; one text-conditioned hidden world.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
slw_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
slw_module=qwen_edit_pano.world_pipeline.completion.semantic_level_world
slw_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
slw_log_dir=qwen_edit_pano/outputs/launch_logs
mkdir -p "$slw_log_dir"
slw_log=$(mktemp "$slw_log_dir/semantic_level_world_${slw_stamp}_XXXXXX.log")
slw_run_token=${slw_log##*/semantic_level_world_}
slw_run_token=${slw_run_token%.log}
exec > >(tee -a "$slw_log") 2>&1
slw_phase=arguments
slw_root=''
slw_generation_status=not_started
slw_report_status=not_started
slw_finish() {
  slw_exit=$?
  trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\ngeneration_exit=%s report_exit=%s\n' \
    "$slw_phase" "$slw_exit" "$slw_root" "$slw_log" "$slw_generation_status" "$slw_report_status"
  printf 'phase=%s\nexit_status=%s\noutput=%s\ngeneration_exit=%s\nreport_exit=%s\n' \
    "$slw_phase" "$slw_exit" "$slw_root" "$slw_generation_status" "$slw_report_status" > "$slw_log.status"
  exit "$slw_exit"
}
trap slw_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
slw_action=${1:-run}
case "$slw_action" in
  run|prepare)
    [[ $# -le 4 ]] || { echo 'Usage: complete_semantic_level_world.sh run|prepare [NEW_ROOT [OBSERVATION_SUITE [COMPARISON_SUITE]]]' >&2; exit 2; }
    slw_root=${2:-qwen_edit_pano/outputs/semantic_level_world_completion_${slw_run_token}}
    slw_source=${3:-qwen_edit_pano/outputs/context_world_completion_20261109_111111_BBapQI}
    slw_baseline=${4:-qwen_edit_pano/outputs/context_world_completion_20261109_111111_BBapQI}
    slw_phase=prepare
    printf 'Preparing %s; model calls have not started.\n' "$slw_root"
    CUDA_VISIBLE_DEVICES= "$slw_python" -m "$slw_module" prepare --root "$slw_root" --observations-from "$slw_source" --compare-to "$slw_baseline"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: complete_semantic_level_world.sh resume|report ROOT' >&2; exit 2; }
    slw_root=$2
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
slw_phase=verify
CUDA_VISIBLE_DEVICES= "$slw_python" -m "$slw_module" check --root "$slw_root"
if [[ $slw_action == prepare ]]; then
  slw_phase=prepared
  printf 'Prepared without GPU/API/model calls. Continue with:\nbash qwen_edit_pano/scripts/complete_semantic_level_world.sh resume %q\n' "$slw_root"
  exit 0
fi
if [[ $slw_action != report ]]; then
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    slw_phase=existing_allocation
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]]; then
      echo 'CUDA_VISIBLE_DEVICES explicitly hides GPUs in this allocation; run this launcher on the login node or in a GPU allocation.' >&2
      exit 2
    fi
    # Avoid a nested srun allocation in an existing GPU job.
    set +e
    "$slw_python" -u -m "$slw_module" generate --root "$slw_root" 2>&1 | tee -a "$slw_root/generate.log"
    slw_codes=("${PIPESTATUS[@]}")
    set -e
  else
    slw_phase=srun_launch
    command -v srun >/dev/null || { echo 'srun is unavailable in this shell; preparation succeeded but GPU execution did not start.' >&2; exit 127; }
    set +e
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
      "$slw_python" -u -m "$slw_module" generate --root "$slw_root" 2>&1 | tee -a "$slw_root/generate.log"
    slw_codes=("${PIPESTATUS[@]}")
    set -e
  fi
  slw_generation_status=${slw_codes[0]}
  if [[ ${slw_codes[1]} != 0 && $slw_generation_status == 0 ]]; then slw_generation_status=${slw_codes[1]}; fi
fi
slw_phase=report
set +e
CUDA_VISIBLE_DEVICES= "$slw_python" -m "$slw_module" report --root "$slw_root" 2>&1 | tee -a "$slw_root/report.log"
slw_codes=("${PIPESTATUS[@]}")
set -e
slw_report_status=${slw_codes[0]}
if [[ ${slw_codes[1]} != 0 && $slw_report_status == 0 ]]; then slw_report_status=${slw_codes[1]}; fi
printf 'World-state page: %s/index.html\n' "$slw_root"
if [[ $slw_generation_status != not_started && $slw_generation_status != 0 ]]; then
  if [[ $slw_generation_status == 1 && -f $slw_root/report/results.json ]]; then
    CUDA_VISIBLE_DEVICES= "$slw_python" - "$slw_root" <<'PY'
import json,sys
from collections import Counter
from pathlib import Path
r=json.loads((Path(sys.argv[1])/'report/results.json').read_text())
print('Completion status counts:',dict(Counter(x['status'] for x in r['records'])),flush=True)
print('Exit 1 may include diagnostic-only states; inspect the reasons below. It does not by itself identify a GPU failure.',flush=True)
for row in r['records']:
    if not row.get('world_exported'):
        print(json.dumps({k:row.get(k) for k in ('scene','status','new','unresolved','duplicate_body_pairs','stage','error')},ensure_ascii=False),flush=True)
PY
    slw_phase=completion_partial_or_failed
    exit 1
  fi
  slw_phase=generation_or_launch_failed
  exit "$slw_generation_status"
fi
if [[ $slw_report_status != 0 ]]; then slw_phase=report_incomplete; exit "$slw_report_status"; fi
slw_phase=complete
