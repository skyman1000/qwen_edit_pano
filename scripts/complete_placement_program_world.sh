#!/usr/bin/env bash
# RGB only for functional context; one text-conditioned hidden world.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
ppw_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
ppw_module=qwen_edit_pano.world_pipeline.completion.placement_program_world
ppw_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
ppw_log_dir=qwen_edit_pano/outputs/launch_logs
mkdir -p "$ppw_log_dir"
ppw_log=$(mktemp "$ppw_log_dir/placement_program_world_${ppw_stamp}_XXXXXX.log")
ppw_run_token=${ppw_log##*/placement_program_world_}
ppw_run_token=${ppw_run_token%.log}
exec > >(tee -a "$ppw_log") 2>&1
ppw_phase=arguments
ppw_root=''
ppw_generation_status=not_started
ppw_report_status=not_started
ppw_finish() {
  ppw_exit=$?
  trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\ngeneration_exit=%s report_exit=%s\n' \
    "$ppw_phase" "$ppw_exit" "$ppw_root" "$ppw_log" "$ppw_generation_status" "$ppw_report_status"
  printf 'phase=%s\nexit_status=%s\noutput=%s\ngeneration_exit=%s\nreport_exit=%s\n' \
    "$ppw_phase" "$ppw_exit" "$ppw_root" "$ppw_generation_status" "$ppw_report_status" > "$ppw_log.status"
  exit "$ppw_exit"
}
trap ppw_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ppw_action=${1:-run}
case "$ppw_action" in
  run|prepare)
    [[ $# -le 4 ]] || { echo 'Usage: complete_placement_program_world.sh run|prepare [NEW_ROOT [OBSERVATION_SUITE [COMPARISON_SUITE]]]' >&2; exit 2; }
    ppw_root=${2:-qwen_edit_pano/outputs/placement_program_world_completion_${ppw_run_token}}
    ppw_source=${3:-qwen_edit_pano/outputs/semantic_level_world_completion_20261109_122032_0JhQOW}
    ppw_baseline=${4:-qwen_edit_pano/outputs/semantic_level_world_completion_20261109_122032_0JhQOW}
    ppw_phase=prepare
    printf 'Preparing %s; model calls have not started.\n' "$ppw_root"
    CUDA_VISIBLE_DEVICES= "$ppw_python" -m "$ppw_module" prepare --root "$ppw_root" --observations-from "$ppw_source" --compare-to "$ppw_baseline"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: complete_placement_program_world.sh resume|report ROOT' >&2; exit 2; }
    ppw_root=$2
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
ppw_phase=verify
CUDA_VISIBLE_DEVICES= "$ppw_python" -m "$ppw_module" check --root "$ppw_root"
if [[ $ppw_action == prepare ]]; then
  ppw_phase=prepared
  printf 'Prepared without GPU/API/model calls. Continue with:\nbash qwen_edit_pano/scripts/complete_placement_program_world.sh resume %q\n' "$ppw_root"
  exit 0
fi
if [[ $ppw_action != report ]]; then
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    ppw_phase=existing_allocation
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]]; then
      echo 'CUDA_VISIBLE_DEVICES explicitly hides GPUs in this allocation; run this launcher on the login node or in a GPU allocation.' >&2
      exit 2
    fi
    # Avoid a nested srun allocation in an existing GPU job.
    set +e
    "$ppw_python" -u -m "$ppw_module" generate --root "$ppw_root" 2>&1 | tee -a "$ppw_root/generate.log"
    ppw_codes=("${PIPESTATUS[@]}")
    set -e
  else
    ppw_phase=srun_launch
    command -v srun >/dev/null || { echo 'srun is unavailable in this shell; preparation succeeded but GPU execution did not start.' >&2; exit 127; }
    set +e
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
      "$ppw_python" -u -m "$ppw_module" generate --root "$ppw_root" 2>&1 | tee -a "$ppw_root/generate.log"
    ppw_codes=("${PIPESTATUS[@]}")
    set -e
  fi
  ppw_generation_status=${ppw_codes[0]}
  if [[ ${ppw_codes[1]} != 0 && $ppw_generation_status == 0 ]]; then ppw_generation_status=${ppw_codes[1]}; fi
fi
ppw_phase=report
set +e
CUDA_VISIBLE_DEVICES= "$ppw_python" -m "$ppw_module" report --root "$ppw_root" 2>&1 | tee -a "$ppw_root/report.log"
ppw_codes=("${PIPESTATUS[@]}")
set -e
ppw_report_status=${ppw_codes[0]}
if [[ ${ppw_codes[1]} != 0 && $ppw_report_status == 0 ]]; then ppw_report_status=${ppw_codes[1]}; fi
printf 'World-state page: %s/index.html\n' "$ppw_root"
if [[ $ppw_generation_status != not_started && $ppw_generation_status != 0 ]]; then
  if [[ $ppw_generation_status == 1 && -f $ppw_root/report/results.json ]]; then
    CUDA_VISIBLE_DEVICES= "$ppw_python" - "$ppw_root" <<'PY'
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
    ppw_phase=completion_partial_or_failed
    exit 1
  fi
  ppw_phase=generation_or_launch_failed
  exit "$ppw_generation_status"
fi
if [[ $ppw_report_status != 0 ]]; then ppw_phase=report_incomplete; exit "$ppw_report_status"; fi
ppw_phase=complete
