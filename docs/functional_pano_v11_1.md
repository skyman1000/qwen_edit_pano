# v11.1：原图证据与三维实例引用分开

本补丁针对 v11 的实际失败，不改对象选择、数量或布局算法。

2026-11-17 核对 `functional_pano_v11_dev_20261117_001`：9 个场景中 8 个已导出，
`2azQ1b91cZZ_a9d9d5e3d5e44d5080b643057d25fc27` 在 F 阶段失败：

```
ValueError: Evidence must use exact original observed IDs; available=[]
```

该场景 O.objects 为空，但原图依然可用于判断场景功能。原回答将输入容器名 `B`
填入 `visual_basis[].observed_ids` 和 `activity_groups[].observed_anchor_ids`。
随后一次 JSON 编辑原样保留非法引用，因此没有产生有效 F 检查点。
这是证据协议与模型回答的问题；不能据此判断布局求解器出错。

## 改动

- O 非空：F 的引用字段保持原格式，Schema 直接列出实际可用 ID。
- O 为空：给模型的 F Schema 不包含对象引用字段，只要求描述原图线索和活动组织。
  程序在转换到下游统一 F 格式时填写空引用列表。这些空列表由已知空注册表决定，
  不代表视觉线索无效，也没有创建任何观测实例。
- 新输入明确区分 `evidence_context` 与 `observed_instance_ids`。
- 非法旧回答仍被拒绝，不会删除 `B` 后当作已接受结果，也不会把失败解释转换成空世界。
- 输出轨迹记录原图 SHA256、原始对象 ID 和新证据协议，保持证据来源可追溯。

`functional_pano_contracts_v11.py`、C/R Prompt、解码参数、类别表、关系编译器均复用 v11。
不增加因果节点、对象配额、几何约束、额外复核循环或训练。
未改任何已冻结的 v11 源码及原结果。

## 从已有失败任务恢复

`repair` 的两个输出路径必须是新目录。它校验并复制已经导出的世界，保持其 JSON 内容及
检查点不变。未完成场景的旧调用存入 `prior_completion/`，新协议从 F 重新执行。
本次实际任务将继承 8 个世界，只对 1 个场景执行 F/C/R；新协议内再次中断可用 `resume`
复用已经接受的阶段。继承世界的原始 v11 轨迹保留，不伪称为新协议生成。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

scm_run="qwen_edit_pano/outputs/functional_pano_v11_1_repair_$(date +%Y%m%d_%H%M%S)"
echo "$scm_run"

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11_1.sh repair \
  "$scm_run" "${scm_run}_report" \
  --repair-from qwen_edit_pano/outputs/functional_pano_v11_dev_20261117_001
```

将 `GPUX` 换成你指定的节点。完成后打开 `${scm_run}_report/index.html`。
这是局部 RGB、XZ、3D 和 ERP 对象状态投影，没有调用 RGB 全景生成器或 adapter。

若本次任务中断，在同一个终端执行（保留原来的 `scm_run`）：

```bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11_1.sh resume \
  "$scm_run" "${scm_run}_report"
```

不要重新赋值时间戳再 `resume`；新终端请将 `scm_run` 设为之前打印的实际路径。
单独查看状态不使用 GPU：

```bash
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11_1.sh status "$scm_run"
```

## 验证范围

v11 原有 22 项测试和本补丁 7 项测试共 29 项通过。覆盖空观测证据、非法引用拒绝、
三阶段导出与真实 CPU 渲染、检查点续跑、已完成世界保留及原失败复现后恢复。
人工构造的模型回答用于验证代码链路，不证明 Qwen 的场景推断或布局质量。

实际 9 场景的 CPU 恢复预检确认继承 8 个、待运行 1 个；原目录 272 个文件未变。
本轮未运行 Qwen、WildDet、GPU 或 API 推理。原图线索判断和最终隐藏世界质量仍需用户
运行后检查；本补丁不宣称已经解决此前的位置合理性问题。

方法依据与官方代码分析见
`research/audits/functional_pano_v11_1_fix_20261117/REPORT.md`。
