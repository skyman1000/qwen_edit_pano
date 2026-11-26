#!/usr/bin/env bash
#SBATCH --job-name=native-cube-4500
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --qos=normal
#SBATCH --time=48:00:00
#SBATCH --open-mode=append
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/native-cube-4500_%j.log

set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cube_source=qwen_edit_pano/outputs/native_gt_region_fixed_v1/train/checkpoint-step004000
cube_output=qwen_edit_pano/outputs/native_gt_region_cube05_4000_4500_v1/train
mkdir -p "$cube_output"
exec flock -n "$cube_output/.train.lock" \
  /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -u -m torch.distributed.run \
  --standalone --nproc_per_node=1 -m qwen_edit_pano.world_pipeline.native_gt_region.train \
  --cube-branch-from "$cube_source" --output "$cube_output" --steps 4500 --cube-weight 0.5 \
  --activation-storage gpu --attention-chunk 1024 --gradient-bucket-mib 16 --save-every 100
