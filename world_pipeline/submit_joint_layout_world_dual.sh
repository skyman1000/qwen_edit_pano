#!/usr/bin/env bash
#SBATCH --job-name=world-joint-layout
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/world-joint-layout_%j.log
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
joint_python=/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python
joint_steps="${1:-10000}"
[[ "$joint_steps" =~ ^[1-9][0-9]{0,4}$ ]] && ((joint_steps>=3 && joint_steps<=10000)) || {
  echo 'Usage: sbatch [options] submit_joint_layout_world_dual.sh [TOTAL_STEPS:3..10000]' >&2; exit 2;
}
joint_root=qwen_edit_pano/outputs/object_world_joint_layout_dual_v1
mkdir -p "$joint_root"
# Hold this across the shell's requeue decision, in addition to the Python lock.
exec 9>"$joint_root/LAUNCHER.lock"
flock -n 9 || { echo 'Another launcher is using this experiment.' >&2; exit 2; }
joint_stop="$joint_root/STOP-${SLURM_JOB_ID:-manual}-${SLURM_RESTART_COUNT:-0}-$(date +%s%N)"
joint_timeout=0
joint_cancelled=0
trap 'joint_timeout=1; : > "$joint_stop"' USR1
trap 'joint_cancelled=1; : > "$joint_stop"' TERM INT
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "New joint image-object adapter; binding=0; reliable region=.25; frozen Panorama; two GPUs train ONE model; global batch=4; target=$joint_steps."
"$joint_python" -u -m qwen_edit_pano.world_pipeline.joint_layout_world.run \
  --root "$joint_root" --steps "$joint_steps" --stop-file "$joint_stop" &
joint_pid=$!
while true; do
  if wait "$joint_pid"; then joint_status=0; else joint_status=$?; fi
  if kill -0 "$joint_pid" 2>/dev/null; then continue; fi
  break
done
[[ "$joint_status" == 0 ]] || exit "$joint_status"
if [[ "$joint_timeout" == 1 && "$joint_cancelled" == 0 && ! -f "$joint_root/STOP" && -n "${SLURM_JOB_ID:-}" ]]; then
  # A resubmission is idempotent, including a stop immediately after the final step.
  echo 'Time limit approaching; saved complete steps, requeueing to resume.'
  scontrol requeue "$SLURM_JOB_ID"
else
  echo 'Job ended. Reuse the same sbatch command to resume any unfinished formal training.'
fi
