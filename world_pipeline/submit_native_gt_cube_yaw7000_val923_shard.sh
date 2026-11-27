#!/usr/bin/env bash
#SBATCH --job-name=cube-yaw7000-shard
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/cube-yaw7000-shard_%j.log

set -euo pipefail
exec bash qwen_edit_pano/world_pipeline/submit_native_gt_cube_yaw7000_val923_dual.sh --shard "$@"
