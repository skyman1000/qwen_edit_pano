# 原 v13 类别与安装字段修复：执行说明

2026-11-06。AI 生成，需独立核验。[实际新旧可视化](reports/v13_category_optional_review_20261106_001/index.html)；[根因、文献和模型说明](reports/v13_category_optional_review_20261106_001/README.md)。

目标仍是一张局部 RGB → 合理的周围 360° 对象世界状态，`G_full=G_obs∪ΔG`。新增类别必须来自项目数字词表，普通关系不要求严格建图。不训练、不设置数量或后方配额。

`closed_optional_v2` 修复合法 `lighting/furniture` 粗标签与旧具体名词解析器的冲突；缺失安装不再补成 free，而是在固定库存下做一次安装字段预测（必要时一次格式修正）。未知支撑与独立放置被区分；安装只是预测，不是测量。普通关系仍只审计，原 H/A/V、概率估计、采样和几何不变。提案提示同时改正“整份备选互斥”的误导，准确描述原按角色组合方式。

默认 `original` 和旧 `closed_optional_v1` 保留，旧运行不改写。新接口改变候选生成合同及必要字段调用，不能当成纯因果消融；真实改善待 GPU 结果。

## 跑同一五张图

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
unset CAUPANO_PROGRAM_CATALOG
export CAUPANO_LAYOUT_RGB=0
export CAUPANO_PROPOSAL_ROUNDS=1
export CAUPANO_WORLDS=1
export CAUPANO_DRAWS=4
export CAUPANO_PROPOSAL_INTERFACE=closed_optional_v2

srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G \
  --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/world_completion.sh run \
  qwen_edit_pano/outputs/v13_contract_fix_20261106_001 \
  qwen_edit_pano/outputs/local_observation_fixed_002
```

纯本地 Qwen，不需要 API Key。每张图只输出一个世界，K=4 表示机制短选择次数。根据实际资源调整节点，输出必须是新目录。

自动页面：`qwen_edit_pano/outputs/v13_contract_fix_20261106_001/index.html`。含原局部图、平面图、投影图、交互 3D、2:1 ERP 状态投影，编号＋类别数字＋名称，同一类映射状态采用统一新增颜色。ERP 是状态框投影，不是新 RGB 全景。

## 中断或仅重画页面

保持上述环境变量，把运行参数改为：

```bash
srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G \
  --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/world_completion.sh resume \
  qwen_edit_pano/outputs/v13_contract_fix_20261106_001
```

resume 保留已有成功和失败记录，不重复采样直到对象够多。被硬中断且未留下完整提案阶段记录时，应保留目录并核查，不删日志重抽。

仅生成页面用 CPU：

```bash
CAUPANO_PROPOSAL_INTERFACE=closed_optional_v2 \
  bash qwen_edit_pano/scripts/world_completion.sh report \
  qwen_edit_pano/outputs/v13_contract_fix_20261106_001
```

任何 partial 仍保留非零退出码，即使存活候选可以导出世界；不要只以 index.html 存在判断全过程成功。源码与类别表绑定，不能用 v1 标志续跑 v2。

## 验证与限制

CPU 测试 `world_pipeline/completion/test_v13_contract_fix.py` 使用固定测试回复，验证真实失败路径、类别、字段补全、库存保持、原因果采样、支撑高度计算与真实可视化。日志和哈希保护位于工作区根 `research/audits/v13_contract_fix_20261106_001/`。

最终 10 项测试全部通过；五场景准备及 45 个冻结观测绑定通过；118 个原 v13 基线绑定匹配，5,943 个本次实际结果文件保持不变。上述检查不包含真实新 GPU 生成。

45 条冻结观测不重估，原有两条未知类别仍保留；新增类别必须合法。厨房漏检没有被修复。浴室和厨房缺少可用的预测地面先验，不承诺安装声明会自动恢复真实地面。全部概率未校准，真实因果结构和功能收益未识别。下一步按实际候选、支撑/高度、观测冲突和全周结构评价，数量只作诊断。
