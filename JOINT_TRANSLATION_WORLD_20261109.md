# v1 固定库存的联合位置落实实验（E0 + E1）

本文件及实现由 AI 编写，需要结合真实运行结果自行核对。**这是独立试验分支，冻结 v1 未被替换。** 不预先宣称质量改善。

## 任务与这次实际修改

从一张局部 RGB 的观测 O，提出一份与观测相容的周围 360°对象状态：`G_full = G_obs ∪ ΔG`。隐藏世界不唯一，不要求逐对象恢复唯一真值；不训练、无多个候选世界。不预测墙、地板或房间壳体，也不要求对象依赖图。

本次对应研究建议中的 E0/E1。直接复用25图 v1的 **同一 O、功能假设 F、物体清单、具体名称、类别表ID、尺寸和朝向**，只允许平移新增对象。不是重新检测，也不重新生成物体清单，因此不会通过少补物体或缩小尺寸来改善布局。

根因假设：v1部分例子的聚堆同时涉及水平位置与高度；仅修改高度表达式无法解决固定 XZ 下的摆放冲突。现有坐标图与模型选值可能共同造成近处聚集，尚不能据此认定因果主干错误。本分支用固定库存的位置实验隔离这个问题，不更改功能机制或类型先验。

## 模型结构与执行流程

假设性场景形成方向仍为：功能需求 F 影响具体实体 T、尺寸 S 与位姿 X；对象状态经相机投影形成图像。类别ID是实体到类别表的映射，不是具体实体尺寸的原因。这是建模假设，未由单图识别成现实因果系统。

实际逆向程序如下：

```mermaid
flowchart TD
  I[局部RGB I] --> O[冻结观测 O]
  I --> F[用途与不可见空间组织假设 F]
  O --> F
  F --> A[v1 同一批新增实体、类别、尺寸、朝向和初始位置 X0]
  O --> A
  A --> D[初始 AABB 相交候选诊断]
  D --> G{是否有候选}
  G -->|没有| K[保持初始位置]
  G -->|有| R[Qwen 选少量可选摆放意图 R]
  F --> R
  O --> R
  A --> R
  R --> Q[程序联合计算新增位置 X]
  A --> Q
  Q --> V[重算视野外检查与未声明新相交检查]
  V -->|不可行或失败| B[关联分量回退到初始位置]
  V -->|通过| W[保留位置修正及审计]
  K --> FULL[O 与同一批新增对象合并为一个 G_full]
  B --> FULL
  W --> FULL
```

本次运行中，O/F/A 已存在，前面步骤直接读取保存值。每张有相交候选的图至多发起 **1次文本 Qwen 调用**，用于摆放关系；模型可以返回空关系。未触发图不调用模型。默认25图有13张触发候选，12张的对象属性直接保持。候选只用于诊断，不代表已证实碰撞，也不代表未触发图语义正确。

允许的局部关系：

| 关系 | 程序含义 |
| --- | --- |
| `axis_gap` | 沿相机 X 或 Z 的有符号方向，使两个完整 AABB 最近面至少相隔指定米数；不是中心间距 |
| `level` | 两个选定 Y 框点（bottom/center/top）的差等于指定偏移 |
| `on_top` | a 的 bottom Y 等于 b 的 top Y 加间隙，且 a 的 XZ 框足迹包含于 b；尺寸必须原本装得下 |
| `overlap_ok` | 显式允许有依据的容纳、桌下或框代理相交；只豁免新相交回退，不强迫物体相交 |

这些是**摆放意图**，不是新增必需依赖边。`on_top`/`level`用的是相机Y框点；相机未重力对齐，不能当成真实支撑或落地认证。模型只提意图，程序负责算数和核对。

固定尺寸、朝向后，上述关系可编译成线性等式/不等式。对每个关联分量求：

\[
\min_{\Delta X}\frac12\sum_i\|\Delta x_i/s\|^2
\quad\text{subject to selected relations, fixed O, visibility and translation bounds.}
\]

`s`是新增对象最大AABB边长的中位数。每对象的每坐标平移上限为 `2 × max(该对象最大边长, s)`；这是透明的算法变更范围，防止靠移到极远处解决问题，不是房间边界。选一个初始已满足的水平视锥外半空间，求解中保持其成立，最终仍用原来的完整框可见性程序复查。这个保守选择可能拒绝需要跨到另一视锥外区域的可行调整，审计会记录回退；不进行多初始化选优。

求解器是 SciPy SLSQP，提供解析梯度；这不是训练或世界采样。重复一致等式先取独立基，全部原关系仍用于残差复查。冲突或无效关系按相连的新增对象分量保留初始位置，其余分量可继续。观测恒定。若调整引入原来没有、且没有显式豁免的新框相交，相关移动分量回退；已有相交不全局排斥。

这不是概率模型的数值后验，没有估计真实对象存在概率；功能先验通过上下游条件输入影响生成，不能据流程图宣称因果效果已证明。当前 E1 单独测试布局落实能力。

## 执行

在项目根目录运行，默认复用已完成的25图 v1：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
bash qwen_edit_pano/scripts/refine_joint_world.sh
```

指定 GPU 节点：

```bash
CAUPANO_SRUN_NODE=GPU3 bash qwen_edit_pano/scripts/refine_joint_world.sh
```

脚本自动创建新的唯一输出目录，不覆盖 v1。默认 `debug` 分区，1卡、48G、4小时；可用 `CAUPANO_SRUN_PARTITION` 改分区。已有 GPU allocation 内不嵌套申请。使用项目本地 Qwen 检查点，不需要 API Key，不重新运行 WildDet3D。

自选新目录与另一份**完整 v1 方法**的结果：

```bash
bash qwen_edit_pano/scripts/refine_joint_world.sh run \
  qwen_edit_pano/outputs/joint_translation_my_run001 \
  qwen_edit_pano/outputs/placement_validation25_20261109_153318_nb06mU/worlds
```

仅准备与校验（不调用模型）：

```bash
bash qwen_edit_pano/scripts/refine_joint_world.sh prepare \
  qwen_edit_pano/outputs/joint_translation_prepared001
```

续跑未完成场景或重建可视化，把路径换成日志打印的输出目录：

```bash
bash qwen_edit_pano/scripts/refine_joint_world.sh resume qwen_edit_pano/outputs/你的输出目录
bash qwen_edit_pano/scripts/refine_joint_world.sh report qwen_edit_pano/outputs/你的输出目录
```

已完成场景校验后复用，不重复推断。格式错误或计算回退保留原位置并明确标记；不自动多次尝试直到“更好”。若运行中的模型调用异常已保存为 `backend_failed_original_retained`，仍导出合法原世界但整体退出1；这类已记录结果也会缓存，确认环境恢复后用**新目录**重跑，不把合法回退冒充优化成功。进程被终止但未生成完成摘要的场景可直接 resume。GPU加载/调度失败保留真实退出码，仍尝试生成已存在结果的报告。

## 输出与判断方式

日志末尾打印：

- `<输出>/index.html`：同观测、同相机、同尺度的完整世界 before/after。可打开局部原图、平面图、六方向框投影、交互3D和2:1 ERP框投影。
- `<输出>/report/focus.html`：**仅新增对象**的同尺度放大 before/after，更容易看到聚堆；蓝色观测只是此页不显示，G_full全部保留。
- `<输出>/scenes/<id>/completion/world_01/G_full.json`：唯一最终世界，新增中心直接存XYZ；后续处理以此为准，不读取旧版提案坐标。
- 同目录 `joint_translation.json`：每个关系分量、求解残差、平移范围、逐对象修改、新相交回退与原因。
- `completion/relation_plan.json`：模型原答、逐条合法性校验；`initial/F.json`、`initial/G_full.json`：原功能假设和原世界的只读对照副本。
- `report/paired_review.json`：人工语义/布局评分默认 `null`，重建报告保留已填内容。不得把空值算通过。

蓝色为观测，橙色为表内新增；标签沿用 `对象编号 + 类别数字:名称`。类别可映射时不增加第三种颜色。ERP是框状态投影，不是生成的照片。

验收需要同时看：原观测与固定属性是否完全保持、哪些关系成功/失败、修改幅度、功能组合是否合理、是否损害原布局。新增总数应该仍为109；不以相交数为零、方向均匀或物体越多越好作为质量目标。这25图属于已用于诊断的开发回归集，不能当独立泛化验证集。

建议先复核最密集的第17/18图及其余变化图；这里用于观察修改是否有益，不为这两例设专门规则。若大量关系无意义、回退或仍有尺寸异常，应根据审计分开诊断关系预测、数值接口与尺寸问题，不叠加更多硬约束。

## 依据与边界

[完整文献核验与优化建议](PLACEMENT_V1_RESEARCH_AND_OPTIMIZATION_20261109.md)记录了原文与代码检查。这里借鉴 [Human-Centric S-AOG](https://arxiv.org/abs/1808.08473) 的功能组织思想，以及 [LayoutVLM](https://arxiv.org/abs/2412.02193) 的“语义关系 + 数值落实”思路；没有移植它们的训练、房间壳体或物理模型。不把 AABB 相交称为网格碰撞，不声称完成真实因果识别或物理认证。

本地验证以受控几何、合成回复、真实渲染接口和既有25图输入核验为主；不是新的Qwen生成效果实验。真实效果须运行上述命令后配对分析。

本次已通过18项 CPU 测试；补充的人工评分保留与渲染复测也通过。25图只做准备和空关系恒等性校验：141个观测、109个原新增、13图触发候选，未运行新推断。v1归档3081项文件及148项活动源码绑定检查无变化。

CPU 测试命令（合成回复，不加载Qwen）：

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MPLCONFIGDIR=/tmp/caupano_single_world_mpl \
  /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_joint_translation_world -v
```

验证记录位于 `research/audits/joint_translation_world_20261109_001/`（相对仓库根目录）。
