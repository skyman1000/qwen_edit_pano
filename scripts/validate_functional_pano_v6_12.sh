#!/usr/bin/env bash
# Run the prepared v6.12 validation suite on a user-selected GPU.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
python_exec=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
module=qwen_edit_pano.world_pipeline.completion.functional_pano_world_v6_12
if [[ $# -lt 2 ]]; then
  echo 'Usage: validate_functional_pano_v6_12.sh prepare NEW_RUN --observations-from SOURCE_BATCH [--scene EXACT_ID] [--extra-observations-from EXTRA_BATCH]'
  echo '       validate_functional_pano_v6_12.sh prepare NEW_RUN --image LOCAL_RGB --hfov DEGREES [--observed G_obs.json]'
  echo '       validate_functional_pano_v6_12.sh resume|check|status|replay RUN'
  exit 2
fi
action=$1
root=$2
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/caupano_v6_12_mpl} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$action" in
  prepare|check|status|replay)
    CUDA_VISIBLE_DEVICES= "$python_exec" -m "$module" "$action" --root "$root" "$@"
    ;;
  resume)
    [[ $# == 0 ]] || { echo 'resume takes RUN only' >&2; exit 2; }
    CUDA_VISIBLE_DEVICES= "$python_exec" -m "$module" check --root "$root"
    command=("$python_exec" -u -m "$module" resume --root "$root")
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
      "${command[@]}" </dev/null 2>&1 | tee -a "$root/generate_and_report.log"
    else
      : "${CAUPANO_SRUN_NODE:?Set CAUPANO_SRUN_NODE to your chosen GPU node}"
      srun --input=none -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="$CAUPANO_SRUN_NODE" \
        --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal \
        --time="${CAUPANO_SRUN_TIME:-04:00:00}" "${command[@]}" </dev/null 2>&1 | tee -a "$root/generate_and_report.log"
    fi
    ;;
  *) echo 'Actions: prepare, check, status, resume, replay' >&2; exit 2 ;;
esac
