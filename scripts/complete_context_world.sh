#!/usr/bin/env bash
# RGB only for functional context; one text-conditioned hidden world.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
ctw_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
ctw_module=qwen_edit_pano.world_pipeline.completion.context_world_state
ctw_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
ctw_log_dir=qwen_edit_pano/outputs/launch_logs
mkdir -p "$ctw_log_dir"
ctw_log=$(mktemp "$ctw_log_dir/context_world_${ctw_stamp}_XXXXXX.log")
ctw_run_token=${ctw_log##*/context_world_}
ctw_run_token=${ctw_run_token%.log}
exec > >(tee -a "$ctw_log") 2>&1
ctw_phase=arguments
ctw_root=''
ctw_generation_status=not_started
ctw_report_status=not_started
ctw_finish() {
  ctw_exit=$?
  trap - EXIT
  printf 'phase=%s exit_status=%s output=%s\nlaunch_log=%s\ngeneration_exit=%s report_exit=%s\n' \
    "$ctw_phase" "$ctw_exit" "$ctw_root" "$ctw_log" "$ctw_generation_status" "$ctw_report_status"
  printf 'phase=%s\nexit_status=%s\noutput=%s\ngeneration_exit=%s\nreport_exit=%s\n' \
    "$ctw_phase" "$ctw_exit" "$ctw_root" "$ctw_generation_status" "$ctw_report_status" > "$ctw_log.status"
  exit "$ctw_exit"
}
trap ctw_finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/caupano_single_world_mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ctw_action=${1:-run}
case "$ctw_action" in
  run|prepare)
    [[ $# -le 4 ]] || { echo 'Usage: complete_context_world.sh run|prepare [NEW_ROOT [OBSERVATION_SUITE [COMPARISON_SUITE]]]' >&2; exit 2; }
    ctw_root=${2:-qwen_edit_pano/outputs/context_world_completion_${ctw_run_token}}
    ctw_source=${3:-qwen_edit_pano/outputs/referenced_validation10_continued_20261108_222545_8l891j/eligible_observations}
    ctw_baseline=${4:-qwen_edit_pano/outputs/referenced_validation10_continued_20261108_222545_8l891j/worlds}
    ctw_phase=prepare
    printf 'Preparing %s; model calls have not started.\n' "$ctw_root"
    CUDA_VISIBLE_DEVICES= "$ctw_python" -m "$ctw_module" prepare --root "$ctw_root" --observations-from "$ctw_source" --compare-to "$ctw_baseline"
    ;;
  resume|report)
    [[ $# == 2 ]] || { echo 'Usage: complete_context_world.sh resume|report ROOT' >&2; exit 2; }
    ctw_root=$2
    ;;
  *) echo 'Actions: run, prepare, resume, report' >&2; exit 2 ;;
esac
ctw_phase=verify
CUDA_VISIBLE_DEVICES= "$ctw_python" -m "$ctw_module" check --root "$ctw_root"
if [[ $ctw_action == prepare ]]; then
  ctw_phase=prepared
  printf 'Prepared without GPU/API/model calls. Continue with:\nbash qwen_edit_pano/scripts/complete_context_world.sh resume %q\n' "$ctw_root"
  exit 0
fi
if [[ $ctw_action != report ]]; then
  if [[ -n ${SLURM_JOB_ID:-} ]]; then
    ctw_phase=existing_allocation
    if [[ ${CUDA_VISIBLE_DEVICES+x} && ( -z ${CUDA_VISIBLE_DEVICES} || ${CUDA_VISIBLE_DEVICES} == -1 ) ]]; then
      echo 'CUDA_VISIBLE_DEVICES explicitly hides GPUs in this allocation; run this launcher on the login node or in a GPU allocation.' >&2
      exit 2
    fi
    # Avoid a nested srun allocation in an existing GPU job.
    set +e
    "$ctw_python" -u -m "$ctw_module" generate --root "$ctw_root" 2>&1 | tee -a "$ctw_root/generate.log"
    ctw_codes=("${PIPESTATUS[@]}")
    set -e
  else
    ctw_phase=srun_launch
    command -v srun >/dev/null || { echo 'srun is unavailable in this shell; preparation succeeded but GPU execution did not start.' >&2; exit 127; }
    set +e
    srun -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="${CAUPANO_SRUN_NODE:-GPU3}" --nodes=1 --ntasks=1 \
      --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
      "$ctw_python" -u -m "$ctw_module" generate --root "$ctw_root" 2>&1 | tee -a "$ctw_root/generate.log"
    ctw_codes=("${PIPESTATUS[@]}")
    set -e
  fi
  ctw_generation_status=${ctw_codes[0]}
  if [[ ${ctw_codes[1]} != 0 && $ctw_generation_status == 0 ]]; then ctw_generation_status=${ctw_codes[1]}; fi
fi
ctw_phase=report
set +e
CUDA_VISIBLE_DEVICES= "$ctw_python" -m "$ctw_module" report --root "$ctw_root" 2>&1 | tee -a "$ctw_root/report.log"
ctw_codes=("${PIPESTATUS[@]}")
set -e
ctw_report_status=${ctw_codes[0]}
if [[ ${ctw_codes[1]} != 0 && $ctw_report_status == 0 ]]; then ctw_report_status=${ctw_codes[1]}; fi
printf 'World-state page: %s/index.html\n' "$ctw_root"
if [[ $ctw_generation_status != not_started && $ctw_generation_status != 0 ]]; then
  if [[ $ctw_generation_status == 1 && -f $ctw_root/report/results.json ]]; then
    CUDA_VISIBLE_DEVICES= "$ctw_python" - "$ctw_root" <<'PY'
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
    ctw_phase=completion_partial_or_failed
    exit 1
  fi
  ctw_phase=generation_or_launch_failed
  exit "$ctw_generation_status"
fi
if [[ $ctw_report_status != 0 ]]; then ctw_phase=report_incomplete; exit "$ctw_report_status"; fi
ctw_phase=complete
