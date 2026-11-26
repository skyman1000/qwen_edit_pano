#!/usr/bin/env bash
#SBATCH --job-name=caupano-val923-v617
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --nodelist=GPU2
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --qos=normal
#SBATCH --time=72:00:00
#SBATCH --output=qwen_edit_pano/outputs/caupano-val923-v617_%j.log
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit this file with sbatch from the DIT360 root}"

run_root=qwen_edit_pano/outputs/functional_pano_v6_17_observed_val923_20261120_001
mkdir -p -- "$run_root"
mode=${1:-all}
# NFS requires a readable descriptor for a shared flock.
exec 9<>"$run_root/.job.lock"
if [[ "$mode" == complete-shard ]]; then
  case "${2:-}" in
    0|1) shard=$2 ;;
    *) echo 'complete-shard requires 0 or 1' >&2; exit 2 ;;
  esac
  flock -sn 9 || { echo "An observation or single completion job is still writing $run_root" >&2; exit 2; }
  exec 8<>"$run_root/.completion_shard${shard}.lock"
  flock -n 8 || { echo "Completion shard $shard is already running" >&2; exit 2; }
else
  flock -n 9 || { echo "A job is already writing $run_root" >&2; exit 2; }
fi

qwen_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
wilddet_python=${CAUPANO_WILDDET_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/wilddet3d/bin/python}
module=qwen_edit_pano.world_pipeline.completion.functional_pano_val923
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SAM3_COMPILE=0 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run_root/matplotlib" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p -- "$MPLCONFIGDIR"

run_phase() {
  local python_exec=$1 phase=$2
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$phase"
  "$python_exec" -u -m "$module" "$phase" "$run_root" </dev/null 2>&1 | tee -a "$run_root/$phase.log"
}

case "$mode" in
  all)
    CUDA_VISIBLE_DEVICES= run_phase "$qwen_python" prepare
    run_phase "$qwen_python" observer2d
    run_phase "$wilddet_python" observer3d
    run_phase "$qwen_python" complete
    ;;
  complete)
    run_phase "$qwen_python" complete
    ;;
  complete-shard)
    printf '%s complete shard=%s\n' "$(date --iso-8601=seconds)" "$shard"
    "$qwen_python" -u -m "$module" complete "$run_root" --shard "$shard" </dev/null 2>&1 \
      | tee -a "$run_root/complete.shard${shard}.log"
    ;;
  retry-observation)
    run_phase "$qwen_python" observer2d
    run_phase "$wilddet_python" observer3d
    run_phase "$qwen_python" complete
    ;;
  repair-observations)
    run_phase "$qwen_python" repair-observer2d
    run_phase "$wilddet_python" observer3d
    CUDA_VISIBLE_DEVICES= run_phase "$qwen_python" check-completion
    ;;
  repair-remaining)
    run_phase "$qwen_python" repair-observer2d
    run_phase "$wilddet_python" observer3d
    run_phase "$qwen_python" complete
    ;;
  *)
    printf 'Usage: %s [all|complete|complete-shard 0|complete-shard 1|retry-observation|repair-observations|repair-remaining]\n' "$0" >&2
    exit 2
    ;;
esac
