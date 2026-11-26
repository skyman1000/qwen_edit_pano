#!/usr/bin/env bash
#SBATCH --job-name=world-visual
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --qos=normal
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --chdir=/data-nfs/gpu1-2/u13529658780/DIT360
#SBATCH --output=/data-nfs/gpu1-2/u13529658780/DIT360/world-visual_%j.log
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
visual_samples="${1:-30}"
if (($#)); then shift; fi
[[ "$visual_samples" =~ ^[0-9]+$ ]] && ((visual_samples>=6 && visual_samples<=923)) || {
  echo 'Usage: sbatch [options] submit_joint_vs_A_visual.sh [SAMPLES:6..923] [--output NEW_DIRECTORY]' >&2
  exit 2
}
# Pipeline/runtime/offline policy is shared with the validated inference entry.
# No training, downloads, or automatic model extension. Reuse the same command
# to continue incomplete images; another physical GPU requires a new --output.
exec bash qwen_edit_pano/world_pipeline/run_joint_layout_world.sh compare-A \
  --samples "$visual_samples" --natural-only "$@"
