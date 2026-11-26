#!/usr/bin/env bash
# Batch orchestration only. Inference and layout use the original frozen v6.
set -euo pipefail
cd /data-nfs/gpu1-2/u13529658780/DIT360
v6_python=${CAUPANO_QWEN_PYTHON:-/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python}
if [[ $# != 2 ]]; then
  echo 'Usage: validate_functional_pano_v6_21.sh prepare NEW_BATCH_ROOT'
  echo '       validate_functional_pano_v6_21.sh resume|check BATCH_ROOT'
  exit 2
fi
v6_action=$1
v6_root=$2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_v6_validation21_mpl
if [[ $v6_action == prepare ]]; then
  CUDA_VISIBLE_DEVICES= "$v6_python" - "$v6_root" <<'PY'
from pathlib import Path
import sys
from qwen_edit_pano.world_pipeline.common import ROOT, read, sha, validate_new_output, write
from qwen_edit_pano.world_pipeline.completion import functional_pano_world_v6 as v6

root = validate_new_output(Path(sys.argv[1]))
plan_path = ROOT/'qwen_edit_pano/configs/functional_pano_v6_validation21.json'
plan = read(plan_path)
source = ROOT/plan['observations_from']
root.mkdir(parents=True)
records = []
for name, selected in plan['groups'].items():
    result = v6.prepare(root/name, source, selected=selected)
    if result['blocked']:
        raise ValueError('An observation stage is incomplete: '+name)
    records.append(dict(group=name, **result))
write(root/'validation_plan.json', plan)
write(root/'batch.json', dict(method=v6.c.KIND, model_changed=False, groups=list(plan['groups']),
    plan_sha256=sha(plan_path), records=records, fresh_F_and_C=True, worlds_per_input=1,
    observations_reused=True, completion_outputs_reused=False, adapter_connected=False))
links=''.join('<li><a href="'+name+'_report/index.html">'+name+'</a></li>' for name in plan['groups'])
(root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6 validation</title>'
    '<h1>原版 v6：21 张独立局部图，7 个建筑</h1><p>每组运行成功后报告链接可用。'
    '部分失败时，终端另行打印已完成场景的快照路径。ERP 为对象状态投影。</p><ul>'+links+'</ul>')
print(root)
PY
  exit 0
fi
case "$v6_action" in
  resume)
    if [[ -z ${SLURM_JOB_ID:-} ]]; then
      : "${CAUPANO_SRUN_NODE:?Set CAUPANO_SRUN_NODE to your chosen GPU node}"
    fi
    ;;
  check) ;;
  *) echo 'Actions: prepare, resume, check' >&2; exit 2 ;;
esac
v6_groups=(baseline9 validation_a6 validation_b6)
v6_failed=0
for v6_group in "${v6_groups[@]}"; do
  v6_model_root="$v6_root/$v6_group"
  v6_report_root="$v6_root/${v6_group}_report"
  if [[ $v6_action == check ]]; then
    CUDA_VISIBLE_DEVICES= "$v6_python" -m qwen_edit_pano.world_pipeline.completion.functional_pano_world_v6 check --root "$v6_model_root"
  elif bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6_fixed.sh resume "$v6_model_root" "$v6_report_root"; then
    echo "v6 gallery: $v6_report_root/index.html"
  else
    v6_failed=1
    echo "Incomplete batch: $v6_group; checkpoints retained. Continuing other validation groups."
    v6_partial="${v6_report_root}_partial_$(date +%Y%m%d_%H%M%S)"
    if CUDA_VISIBLE_DEVICES= "$v6_python" -m qwen_edit_pano.world_pipeline.completion.functional_pano_reporting_v1 report --root "$v6_model_root" --output "$v6_partial"; then
      echo "Partial v6 gallery: $v6_partial/index.html"
    elif [[ -f "$v6_partial/index.html" ]]; then
      echo "Partial v6 gallery: $v6_partial/index.html (failed scenes are listed in the report)"
    else
      echo 'No complete snapshot was committed; resume this batch after checking its generation log.'
    fi
  fi
done
exit "$v6_failed"
