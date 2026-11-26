#!/usr/bin/env bash
#SBATCH --job-name=native-gt-fast
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
#SBATCH --open-mode=append
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/native-gt-fast_%j.log

set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
native_fast_steps="${1:-2000}"
if [[ ! "$native_fast_steps" =~ ^[1-9][0-9]*$ ]]; then echo 'Steps must be positive' >&2; exit 2; fi
exec /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -u -m \
  qwen_edit_pano.world_pipeline.native_gt_region.resume_fast --steps "$native_fast_steps"
