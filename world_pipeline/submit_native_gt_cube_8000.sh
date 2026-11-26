#!/usr/bin/env bash
#SBATCH --job-name=native-cube-1849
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
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/native-cube-1849_%j.log

set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

steps="${1:-8000}"
cube_output=qwen_edit_pano/outputs/native_gt_region_cube05_step1849_v1/train
mkdir -p "$cube_output"
exec flock -n "$cube_output/.train.lock" \
  /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -u \
  -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m qwen_edit_pano.world_pipeline.native_gt_region.train \
  --output "$cube_output" --steps "$steps" --cube-weight 0.5 --cube-start-step 1849 \
  --save-every 100 --activation-storage gpu --attention-chunk 1024 --gradient-bucket-mib 16
