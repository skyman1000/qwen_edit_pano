#!/usr/bin/env bash
# Fresh functional AABB worlds. User runs all local-model/GPU inference.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
v6_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
v6_module=qwen_edit_pano.world_pipeline.completion.functional_pano_world_v6_2_1
if [[ $# -lt 2 ]]; then
  echo 'Usage: validate_functional_pano_v6_2_1.sh prepare NEW_BATCH --observations-from SOURCE_BATCH'
  echo '       validate_functional_pano_v6_2_1.sh repair NEW_BATCH --repair-from ORIGINAL_V6_2_BATCH'
  echo '       validate_functional_pano_v6_2_1.sh resume|check|status BATCH'
  exit 2
fi
v6_action=$1;v6_root=$2
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/caupano_v6_2_1_mpl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$v6_action" in
  prepare|repair|check|status)
    CUDA_VISIBLE_DEVICES= "$v6_python" -m "$v6_module" "$v6_action" --root "$v6_root" "$@"
    ;;
  resume)
    [[ $# == 0 ]] || { echo 'resume takes BATCH only' >&2; exit 2; }
    CUDA_VISIBLE_DEVICES= "$v6_python" -m "$v6_module" check --root "$v6_root"
    v6_command=("$v6_python" -u -m "$v6_module" resume --root "$v6_root")
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
      "${v6_command[@]}" </dev/null 2>&1 | tee -a "$v6_root/generate_and_report.log"
    else
      : "${CAUPANO_SRUN_NODE:?Set CAUPANO_SRUN_NODE to your chosen GPU node}"
      srun --input=none -p "${CAUPANO_SRUN_PARTITION:-debug}" --nodelist="$CAUPANO_SRUN_NODE" \
        --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal \
        --time="${CAUPANO_SRUN_TIME:-04:00:00}" \
        "${v6_command[@]}" </dev/null 2>&1 | tee -a "$v6_root/generate_and_report.log"
    fi
    ;;
  *) echo 'Actions: prepare, repair, check, status, resume' >&2; exit 2 ;;
esac
