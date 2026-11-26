#!/usr/bin/env bash
#SBATCH --job-name=native-daily-review
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/native-daily-review_%j.log

set -euo pipefail
exec bash qwen_edit_pano/world_pipeline/run_native_daily_review.sh "$@"
