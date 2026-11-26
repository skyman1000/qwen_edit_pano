#!/usr/bin/env bash
#SBATCH --job-name=region2000-vs-A10000
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/native-region-comparison_%j.log

set -euo pipefail
# Separate processes keep the new regional LoRA and old World Adapter isolated.
bash qwen_edit_pano/world_pipeline/run_native_gt_region_diagnose.sh
bash qwen_edit_pano/world_pipeline/run_native_gt_region_legacy_compare.sh
