# v13 候选修订：执行说明

AI 生成，需结合代码和实际结果独立判断。[本次五图对比](reports/v13_contract_fix_review_20261106_001/index.html)；[根因、当前模型和研究依据](reports/v13_contract_fix_review_20261106_001/README.md)。

任务仍是一张局部 RGB → 合理的周围 360° 世界对象状态，`G_full=G_obs∪ΔG`。本次修复候选验证前过早冻结库存的问题。只有失败的草稿备选可进行一次完整修订；已合法备选保留，候选冻结和采样后的库存不改。原 H/A/V、概率估计、采样及几何保持。普通关系不要求严格建图，新增类别来自项目数字词表。

## 同五图新跑一次

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
unset CAUPANO_PROGRAM_CATALOG
export CAUPANO_LAYOUT_RGB=0
export CAUPANO_PROPOSAL_ROUNDS=1
export CAUPANO_WORLDS=1
export CAUPANO_DRAWS=4
export CAUPANO_PROPOSAL_INTERFACE=closed_optional_v3

srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G \
  --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/world_completion.sh run \
  qwen_edit_pano/outputs/v13_candidate_refinement_20261106_001 \
  qwen_edit_pano/outputs/local_observation_fixed_002
```

输出目录必须是新目录，保留原结果。若已存在则换后缀。纯本地 Qwen，不需要 API Key；不重跑观测或 WildDet3D，也不训练。根据集群实际资源调整节点。

自动页面：`qwen_edit_pano/outputs/v13_candidate_refinement_20261106_001/index.html`。含原图、平面、投影、六方向、交互 3D 和 2:1 ERP 状态框投影；编号+类别数字+名称，映射类别统一新增颜色。ERP 不是生成的 RGB 全景。`report/results.json` 分别记录 `world_exports_complete`、`proposal_queries_complete`、`pipeline_phases_complete`，任一阶段仍 partial 时保持退出码非零。

中断后使用相同环境与相同目录：

```bash
srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G \
  --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/world_completion.sh resume \
  qwen_edit_pano/outputs/v13_candidate_refinement_20261106_001
```

resume 保留已有阶段结果及失败，不删除记录反复抽样。若提案阶段被硬中断且只留下半个目录，应保留并诊断，不手动删除提案目录掩盖问题。

仅重画新入口页面（CPU）：

```bash
CAUPANO_PROPOSAL_INTERFACE=closed_optional_v3 \
  bash qwen_edit_pano/scripts/world_completion.sh report \
  qwen_edit_pano/outputs/v13_candidate_refinement_20261106_001
```

默认 original、v1 和 v2 仍各自可用，不能用 v3 标志续跑旧目录。源码哈希绑定防止混版本。

## 边界

8 项 CPU 回归已通过；五场景准备检查保持 45 条冻结观测。未执行新的 GPU/API 生成，不能承诺数量增加或真实合理性提升。候选修订改变 D 和模型调用预算，不是严格的纯因果消融。厨房漏检、墙面真值、像素遮挡、概率校准和真实因果识别仍未解决。最终统计见 `research/audits/v13_candidate_refinement_20261106_001/validation.json`。
