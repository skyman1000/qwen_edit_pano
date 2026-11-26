# 本轮根因与修复说明

目标仍为：一张局部室内 RGB 和固定局部观测，生成一份与观测相容的周围 360° 世界状态。`G_full = G_obs ∪ ΔG`。不训练，不生成候选世界，不以数量或后方配额判断合理性。本文由 AI 编写，判断和解释仍需结合代码、原始回复及实际结果核验。

## 1. 实际失败原因

检查的是 `outputs/functional_consistent_world_20261107_001` 的五场景原始回复与汇总，不只是最后的 srun 报错。

| 场景 | 实际状态 | 原因及含义 |
| --- | --- | --- |
| 休闲厅 c9e8… | 语义程序失败 | 壁挂物把恒温器等已观测物写成物理宿主；修正又重写整份库存，15→8。初始内容大量复述照片。 |
| 客厅 2bb4… | 6 个提案，diagnostic_only | 壁挂搁板、镜子没有墙面实现机制；旧程序却要求其安装检查通过。这是实现缺口。 |
| 浴室 3a12… | 语义程序失败 | floor mat 不在本项目物体类别表；一个无效物体触发全计划重写，8→5。不能改叫 objects 冒充有效。 |
| 卧室 ead4… | 语义程序失败 | 将灯、枕头等照片内容再次提出，并挂接到接触区域完全位于输入视锥内的已观测宿主；与“新增完全在视野外”冲突。 |
| 厨房 ae91… | 导出 3 个新增凳子，需复核 | 数值通过，但可能重复描述已有三个凳子；不能据此声称语义合理。固定观测本身也只包含三个凳子。 |

各场景反复出现 `function: "use"`、`one whole-room organization`，是填写示例被照抄，不能视为推断出了实际功能。`visible_coverage_notes` 原先混入家具名称，不能证明前景已被完整提取。问题同时涉及任务分工、输出接口和缺失的几何机制，放宽解析器不能解决。

## 2. 修改后的实际流程

```mermaid
flowchart TD
    A[局部 RGB + 固定观测 O] --> B[读图：场景用途与活动假设 F]
    B --> C[文本条件规划：隐藏对象类型/形态/安装 P]
    O[固定观测与宿主可用区域] --> C
    T[数据集类别表] --> C
    C --> D[逐记录检查；仅修正无效记录]
    D --> E[冻结一份对象库存与类别]
    E --> L[尺寸、共享高度、初始方位与位置假设]
    A --> L
    E --> R[显式局部房间包络假设]
    B --> R
    L --> R
    L --> S[程序执行：房间/墙面/视锥/接触/碰撞约束]
    R --> S
    S --> G[原样保留 O，导出一个世界或明确诊断]
```

这是**推断与执行流程图**，不是从数据识别出的真实因果图。可将形成机制假设表述为“空间条件与场景功能影响对象配置，配置与形态影响几何，世界与相机产生观测”。单图不足以识别这个真实过程或住户生活历史，当前实现也没有求解该形成过程的后验。

具体分工：

1. **Qwen 读图推断功能假设。** 输出实际场景用途、活动列表和未知区域的功能组织假设；拒绝 `use` 等空模板文字。不直接照着图罗列新增家具。
2. **Qwen 文本条件规划隐藏状态。** 输入上一步 F、固定观测 O、可用宿主区域和类别表，不再次输入图片。图像条件通过 F 和 O 传递，目的是减少把可见内容当新增的复述倾向；是否真正改善仍需实际运行验证。
3. **类型化安装接口。** `roots` 使用 floor/wall/ceiling/unknown，根记录不含 host；`hosted` 使用 top/seat/shelf/hang，必须提供精确 host。`use_target` 仅为可选语义关联，不能代替物理宿主。组通过 `activity_index` 引用实际活动，不让模型填写另一个泛化 `function` 模板。
4. **类别同时声明、一次核验。** category_id 必须存在于项目表；已知词典映射必须一致。已知类别表外物体报错，不自动转成 objects。词典未覆盖的词仍是模型分类假设，不能保证语义正确；原始声明可审计。
5. **局部修正。** 冻结前只纠正标为无效的记录，保留其它合法记录和所有实例 key。依赖冲突涉及的记录会同时标出。修正接口不允许删掉物体或重写全库存。仍有错误则明确失败，不循环到“成功”为止。
6. **Qwen 给出度量先验，计算程序执行。** 沿用共享地面/天花假设、形态条件尺寸、初始空间区域与坐标。随后增加显式房间包络及墙面约束。不是每一个最终坐标都由大模型直接决定。

这里的 F 会作为下游对象程序的真实输入，物理宿主关系会进入后续接触计算；它们不只用于生成解释。但活动与对象之间的合理性仍未被独立认证，没有通过干预实验验证因果作用。应称为“功能机制条件化的单世界补全实现”，不应宣称已建立可识别的真实 SCM。

## 3. 墙面如何实际实现

旧实现始终把 wall 记为未解决，却没有墙面求解器。本轮不是把失败标志改成通过：

- Qwen 为相机及固定观测包围盒外侧提出四个正的米制余量；程序据此构造一个明确标为**未测量假设**的局部矩形空间。
- 壁挂根物体按已经声明的左、右、后区域关联到相应假设墙面；由墙法向确定朝向，使用冻结的内禀尺寸重新计算相机坐标系 AABB。
- SciPy MILP 在固定对象库存、尺寸、安装类型、空间区域下优化新增物体 XZ；加入房间边界、墙面接触、视锥外区域、宿主接触、碰撞分离约束。
- 附属对象随壁挂根的朝向转换，再共同求解。观测物体不移动，物体不缩小，不删除。可选 near 关系作为表面间距代价，不把所有语义关系强制成硬约束。
- 数值代价是位置位移和关系间距的工程代价，不是概率。不可行时保留诊断，不自动增大房间到能装下，也不另抽库存。

局部矩形空间可能不适合开放式/不规则真实户型。这是一份假设世界的边界条件，不是单图可靠恢复的墙体。AABB 接触/碰撞通过也不等于真实网格物理认证。宿主 top 等约束是包围盒近似，不能证明承重与稳定性。

## 4. 本轮核验的相关工作

- [Holodeck 官方实现 prompts.py](https://github.com/allenai/Holodeck/blob/main/ai2holodeck/generation/prompts.py)：分别表示地面物体、壁挂物、顶面物体；壁挂物包含相对位置和离地高度。借鉴的是安装类型需要相应的几何表达，未复制其完整生成或仿真系统。
- [Open-Universe Indoor Scene Generation](https://arxiv.org/html/2403.09675v1)：将物体声明和关系程序转换为几何约束，明确把 mounted_on_wall 编译成墙面距离、高度等约束。借鉴程序到几何机制的分离；本项目不用其随机初始化或提高密度的循环。
- [SceneCritic](https://arxiv.org/abs/2604.13035)：分别检查语义、朝向、几何关系；其结果提示文本与图像模块需要合理分工。这里没有复现其 SceneOnto，不据此保证本地 Qwen 的文本规划一定更好。
- [Human-Centric Indoor Scene Synthesis Using Stochastic Grammar](https://arxiv.org/abs/1808.08473)：支持功能与可供性组织对象的建模思路；原工作包含学习和采样，本项目不声称复现。
- [Holistic 3D Scene Parsing and Reconstruction from a Single RGB Image](https://arxiv.org/abs/1808.02201)：联合功能、几何与物理关系进行推断；本项目没有完整渲染似然或分析合成闭环。
- [SD-SCM](https://aclanthology.org/2025.emnlp-main.107/)：用户定义图和语言模型机制不等于从照片识别真实因果结构；本实现未估计其因果分布，也未估计任何经过校准的存在概率。

文献支持这些设计原则，不能替代本项目的真实模型测试。

## 5. 执行与查看

新入口：`scripts/functional_grounded_repair.sh`。保留旧代码和旧输出，不在旧目录覆盖重跑。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/functional_grounded_repair.sh run \
  qwen_edit_pano/outputs/functional_grounded_repair_20261107_001 \
  qwen_edit_pano/outputs/local_observation_fixed_002
```

五个固定场景，共 45 个观测物体。使用本地 Qwen，不用 API Key；单世界、贪心解码，无候选世界、投票、世界采样或概率表。冻结前的有限无效记录修正和同一库存的数值优化，不是提出多个有效世界再选优。

页面：`outputs/functional_grounded_repair_20261107_001/index.html`。沿用原图、平面图、输入相机投影、六面投影、2:1 ERP 框投影和交互 3D；这些是状态框可视化，不是生成的全景 RGB。编号、类别 ID 和名称继续显示；映射到类别表的新增对象统一橙色。

每场景 `completion/` 中可检查：`functional_outline.json`、`program_capture.json`、`typed_program_manifest.json`、`functional_plan.json`、原始 `calls/`，以及 `world_01/room_envelope.json`、`numeric_review.json`、`G_initial.json`、`G_full.json` 或 `G_diagnostic.json`。根目录 `grounded_mechanism_graph.json` 是本入口的计算依赖图；旧核心生成的 mechanism_graph 保留为阶段来源记录。

`complete_needs_review` 表示在声明假设下通过数值和安装检查，仍需人工核验功能、重复实例与空间用途。`diagnostic_only` 不当作完整世界，失败保留非零退出码。

检查已准备目录（不加载模型）：

```bash
CAUPANO_QWEN_PYTHON=/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python
CUDA_VISIBLE_DEVICES= "$CAUPANO_QWEN_PYTHON" -m \
  qwen_edit_pano.world_pipeline.completion.functional_grounded_repair check \
  --root qwen_edit_pano/outputs/functional_grounded_repair_20261107_001
```

`resume ROOT` 只继续尚未完成的阶段，不循环重抽已有失败提案；源代码改变后应使用新输出目录。`report ROOT` 只重建可视化，不调用模型。

CPU 回归测试包含真实失败类型和带可控回复的端到端流程，验证一份库存、类别、冻结观测、无采样、局部纠错、壁挂物实际重新定位、不可行时不缩放、以及可视化生成。可控回复并不等于真实 Qwen 生成已成功；本轮不代跑 GPU/API，实际效果要看上述五场景运行后的原始结果。

固定观测的不完整性仍是上游限制：厨房只提取三个凳子，后续即使生成成功，也不能证明已保留照片里所有可见实体。此次不改变观测提取器，以免把两个阶段的变化混在一起。
