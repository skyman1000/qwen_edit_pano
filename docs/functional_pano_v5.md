# v5：从功能组织生成合理完整的周围世界

## 此次只新增一个对象的真实原因

实际结果：`outputs/anchored_scm_v4_case001`，8 个观测，最终仅 1 个新增相框。

1. v4 为修复 R 的程序错误，复用了 v3 的 F 和最初提议，**没有重新进行更充分的世界补全**。原提议只有 closet、bathroom、picture frame。
2. 原提议解释中仍写着“功能角色已经覆盖，无需更多对象”。程序虽已取消 `if needs` 门控，生成语义仍偏向最小功能补缺。
3. 实体分类把 closet 和 bathroom 都判为区域，只保留相框。浴室不应直接是物体框；closet 的词义则有歧义，不能因为提供储物功能就推断它必然是房间。分类请求没有拿到此前估计的 1.0×1.8×0.6 m 尺寸，进一步丢失了可解释为储物家具的上下文。
4. F 的组和角色仍主要复述观测床、台灯、桌椅和电话，没有充分组织未见物理内容。
5. SCM 新链路没有接入原来的单次内容扩展。核查同一旧案例：初始新增 4 个，内容扩展再新增 7 个，最终新增 11 个；另有 1 个补充未导出。这说明原生成性内容补充在链路中有实质作用，不代表旧 11 个实例全部合理。
6. 本次没有几何删除、回滚或类别编号失败，R 没有任何关系约束。**不能把这次少对象归因于几何阈值。** 简化精确求解是为了对齐当前任务及减少不必要流程，不是假称放宽几何就会自动生成更多内容。

前几版解决了数据协议和运行错误，但没有充分改善生成机制，并在恢复过程中沿用了保守提议。本版重新推断功能组织和对象配置，不继承这些生成结果。

## 任务与取舍

从局部 RGB 和冻结的估计 O 出发，利用功能及常识提出一个合理、较完整的周围 360° 物体世界。允许合理的未见假设，尺寸、位置和朝向只需近似。新实例必须对应训练类别表，观测对象保持不变；不要求唯一 GT、概率、多世界、完整地面/墙界或物理精确仿真。

本版采用更小的功能生成结构 `F → C → X`：F 是一个空间功能组织，C 是联合对象配置和粗关系，X 是程序计算的坐标。C 的内部包含一次内容覆盖检查，仍在扩充同一个世界。局部 RGB/O 到 F 是溯因执行方向；不能据此宣称图像在物理上导致功能，也没有识别真实室内因果结构。

```text
原局部 RGB + 冻结 O
→ F：完整周围的功能组织及未见假设
→ C：联合提出物体、训练类别、粗尺寸与粗布局
→ 对同一 C 做一次内容覆盖及重复实例检查
→ X：相机坐标换算，可选框顶支撑和朝向
→ 统一格式检查、几何提示和状态可视化
```

正常只有 **3 次 Qwen 调用**；格式错误时原有同阶段格式修正可能增加调用。没有逐角色、逐物体实体否决、逐尺寸、逐实例布局、精确关系可行性求解，也没有最低数量或每方向配额。

## 实现变化

- 重新从原图推断 F，而不复用 v3/v4 的生成内容。F 包含视觉依据、完整周围组织、活动组合、原始观测锚点、未见假设和可见遗漏。
- 直接先选择合法的训练类别，再描述具体物体与粗状态。例如选择 cabinet 类并描述独立衣柜，不先输出含糊的 closet 再被另一个分类器解释成房间。最终 `raw_category/object_type/dataset_category_label` 都来自训练类别表，`description` 保留细分类和外观。
- 功能组用于解释对象组合，不作为只允许这些角色的白名单。普通共存物品也可以存在，无需证明“没有它就无法使用已有功能”。
- 第三次调用检查是否遗漏合理周围组合及普通物品，只向同一个世界添加内容；明确的同一物理实例可通过 alias 合并。同类别或同功能不自动合并。
- 复用原相机 left/right/rear 坐标换算。完整物体框的侧向/后方位置由程序计算，不要求模型自行推三角函数，也不假定房间边界。
- 支撑与朝向为可选简单计算。支撑以 camera-Y 框顶近似，并可指定相对 XZ 偏移，避免所有小物体默认落在同一点。不是网格接触或重力认证。
- 粗框重叠、支撑后视野相交等作为审查提示；不因此删除实例、反复搜索或把整个世界拒绝导出。字段、引用、类别、有限正尺寸和观测冻结仍需正确。
- 每阶段正常 checkpoint 可续跑；截断或无效数据不能变成空列表成功。已有结果和源码保留。

这没有证明真实 Qwen 一定会生成足够丰富或语义正确的世界。应检查实际 F、初次对象、内容补充及重复判定，而不是只看总数量。

## 原文调研与实际迁移

| 论文与方法位置 | 本版借鉴 | 未采用的条件 |
|---|---|---|
| [Human-Centric，§2–3](https://arxiv.org/html/1808.08473v1) | 功能组合及成员关系生成配置，不把角色满足度当作完整场景 | 概率语法参数学习、MRF、MCMC |
| [HSM，§3.1、3.4、3.5](https://arxiv.org/html/2503.16848v3) | 家具与普通小物体组成相互联系的组合，可进一步补充内容 | 预学习 motif、mesh 支撑提取、占用率配额、已知房间壳体 |
| [ATISS，§3.1、4.2](https://arxiv.org/html/2110.03675v1) | 固定观测是任意部分实例集，剩余空间由场景生成先验补全 | 额外训练、概率模型和已知地面轮廓 |
| [Holodeck，§3](https://arxiv.org/html/2312.09067v2) | 将语义组织转化为几何状态，区分空间偏好与硬条件 | 资产检索、完整墙界、多布局候选搜索；本版只做粗坐标计算 |
| [AnchoredDream，§3.1、Appendix B](https://arxiv.org/html/2601.16532v1) | 单图场景语义可驱动完整布局，再指导后续全景外观 | 它把输入临时投到选定墙上，再优化对齐，不能作为冻结 O 的直接实现；其 25 图中 23 图为生成图，不等同本项目真实跨建筑验证 |

这些论文支持组织与生成层面的借鉴，不证明我们的新提示已经产生更好的真实世界。当前未接 RGB 全景 adapter，也未运行推理或训练。

## 当前单案例运行

在 CPU 上准备 `outputs/anchored_scm_v5_case001` 后，执行：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v5.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v5_case001
```

只复用 v4 的原图与冻结观测，重新运行三次生成。没有重跑 Qwen 2D 或 WildDet3D。

结果：`outputs/anchored_scm_v5_case001/index.html`。蓝色是观测，橙色是新增；ERP 为对象状态投影。解释页包含 F、初次新增、内容补充、明确重复合并、最终类别和粗坐标。

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v5.sh status \
  qwen_edit_pano/outputs/anchored_scm_v5_case001

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v5.sh report \
  qwen_edit_pano/outputs/anchored_scm_v5_case001
```

中断后再次 resume。若需要另一个独立目录：

```bash
CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v5.sh run \
  qwen_edit_pano/outputs/anchored_scm_v5_case002 \
  --observations-from qwen_edit_pano/outputs/anchored_scm_v4_case001
```

扩大跨建筑验证时，使用新目录及 `--observations-from qwen_edit_pano/outputs/cross_building70_20261110_001`，可用 `--scene ID` 选择视角。先核查当前单例的真实内容，再决定扩大范围。

## 判断是否改善

- 比较初次提议和一次内容检查：是否实际提出合理的未见家具组合和普通物品，而非只复述 O。
- 检查新增是否真正为不同实例，有无把照片内遗漏物体搬到后方。
- 检查类别、粗尺度和组内相对布局是否合理，避免用毫米误差或全部必须接触支撑面评价本阶段。
- 对重叠提示区分容纳、椅子在桌下等合法情况及明显同体积重复。
- 查看 `initial_new / content_added / duplicate_aliases / new / geometry_removed`，分清生成不足与实际删除；不以更多物体直接宣称更好。

## 离线测试

```bash
CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_functional_pano_v5_mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_functional_pano_v5 -q
```

使用明确 CPU fixtures，验证正常三次调用、空初始也做内容检查、同类不同实例、类别优先的储物家具、可选支撑及不同偏移、重叠不删除、无效引用、观测冻结、未映射观测披露、续跑、截断和实际 ERP/3D/橙色标签导出。测试对象数量来自 fixture，不能当作真实 Qwen 的生成数量。
