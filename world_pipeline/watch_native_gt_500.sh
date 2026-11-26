#!/usr/bin/env bash
# User-run CPU watcher; no GPU use or automatic Slurm submission.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
nohup /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -u -m \
  qwen_edit_pano.world_pipeline.native_gt_region.stop_after --step 500 \
  > native-gt-stop500.log 2>&1 < /dev/null &
echo "CPU watcher PID: $!; log: native-gt-stop500.log"
