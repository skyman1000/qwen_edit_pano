#!/usr/bin/env bash
#SBATCH --job-name=native-cube-yaw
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
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/native-cube-yaw_%j.log

set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

source_step="${1:-1800}"
steps="${2:-8000}"
if [[ ! "$source_step" =~ ^[1-9][0-9]*$ ]] || (( source_step >= 1849 )); then
    echo 'The source must be a completed Cube-only step from 1 to 1848.' >&2
    exit 2
fi
printf -v checkpoint 'checkpoint-step%06d' "$source_step"
cube_source="qwen_edit_pano/outputs/native_gt_region_cube05_step1849_v1/train/$checkpoint"
if [[ ! -f "$cube_source/COMPLETE.json" ]]; then
    echo "Submit after the source checkpoint completes: $cube_source" >&2
    exit 1
fi
yaw_output=qwen_edit_pano/outputs/native_gt_region_cube05_yaw05_step1849_v1/train
mkdir -p "$yaw_output"
exec flock -n "$yaw_output/.train.lock" \
  /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -u \
  -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m qwen_edit_pano.world_pipeline.native_gt_region.train \
  --yaw-branch-from "$cube_source" --output "$yaw_output" --steps "$steps" \
  --cube-weight 0.5 --yaw-weight 0.5 --cube-start-step 1849 \
  --save-every 100 --activation-storage gpu --attention-chunk 1024 --gradient-bucket-mib 16
