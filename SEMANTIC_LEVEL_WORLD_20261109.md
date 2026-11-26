# 主体类别与垂直数值布局：独立修正版

本文由 AI 根据源码、实际失败记录和文献整理，不保证研究判断全部正确，需自行核查。CPU 验证不是实际模型生成效果，不能据此宣称已经适合全量。

## 修改边界

上一版 `context_world_completion_20261109_111111_BBapQI` 已能九图全部导出，共 39 个新增。保留其功能推断、初始联合提案、水平布局参数和单世界流程，不重新设计因果图。RGB 仍只进入 F；后续均为文本条件。O 允许为空，有对象时完全保留。

本版只修两处：主体词类别投影，以及不同物体直接复制相同中心高度的默认化。新增三个独立文件，所有旧实现及结果保留：

- `world_pipeline/completion/semantic_level_contracts.py`
- `world_pipeline/completion/semantic_level_world.py`
- `scripts/complete_semantic_level_world.sh`

## 1. 主体类别为什么会错，如何修

原流程把整段名称交给分类模型，例如 `ceramic mug on countertop`，模型可能把位置从句中的 countertop 当主体。原主体词回退又跳过 concrete noun 映射到 `objects/misc` 的情形；`baskets` 也未命中已有单数 `basket`，导致 `stacked laundry baskets` 又被整段交给模型，得到 clothes。

现在先切分物体主体与位置/用途修饰尾部，再按主体名词及必要的复合名词做已有词典精确查询。单复数只生成查词候选，必须实际命中字典才能赋类，不按词尾直接猜 ID。规范类别名及固有复合名词如 chest_of_drawers 保留。

- `mug on countertop` 分类只接收主体 mug 和不含位置从句的 noun core，不接收 countertop 的物体上下文。
- `stacked laundry baskets` 可通过已有 basket 字典记录映射到 objects，而不是按 laundry 选 clothes。
- rod 可使用已有 rod 的记录；不是因为名字中出现 curtain 就必须归 curtain。物体与附件的类别粒度仍需对照项目表核查。
- 未知主体继续由模型投影到原类别表，不新增 ID、不默认未知为 misc。
- 未知项的分类可同时报告 physical_object、spatial_region 或 uncertain。明确的整片空间区域不作为单体对象输出；缺省范围标记为 uncertain，不伪称已核实。
- `mug on floor` 的主体是 mug，不会因位置尾部包含 floor 被当作结构表面排除；`rug on table` 仍按主体 rug 的表外决定处理。

这些是一般的主体/修饰语规则，没有为客厅或某张图写固定物体清单。词典、词形回退和模型仍可能有多义词及粒度错误，所有来源和原始决定保存在 proposal_audit，语义正确性不自动认证。

## 2. 高度怎样真正影响坐标

原接口要求逐物体选参考框底/中/顶与偏移，模型常选 center/center/0。仅增加解释文字不足以打破默认。本版在固定对象、完整尺寸和 XZ 之后，增加一次独立的联合垂直布局调用；其输入不重复初始新增对象的中心 Y，减少对初始默认值的锚定。

输出接口为：

```json
{"objects":[{"id":"new_000","target_y_point":"bottom","level_y_m":-1.4,"basis":"简短摆放依据"}]}
```

`level_y_m` 是目标框选定点的相机 Y，程序计算：

\[
Y_i=L_i-\alpha(p_i)h_i,
\qquad \alpha(bottom)=-0.5,\ \alpha(center)=0,\ \alpha(top)=0.5.
\]

例如仅作为数值假设，完整高度 0.8m 和 1.6m 的两个物体采用相同低 Y 点 -1.4m，中心分别为 -1.0m、-0.6m；不会自动变成中心等高。小物体可以采用不同的较高点值，安装物体也可采用中心或顶部坐标。

为兼容旧表示，程序把该点值换算回原已有参考的偏移：`offset = L - reference_center_Y`，再计算目标中心。参考 ID 不变，不生成新对象之间的依赖边。

**这不是地板估计。** 没有全局平面、统一相机高度、硬支撑或强制齐底。每个对象可有不同点和数值；相机 Y 也不是已估计的重力方向。空 O 时这些值是合理场景假设，不是测量。Y=0 仍合法，不强制数值多样性。

垂直阶段只允许改目标 Y：尺寸、名称、类别、对象数量、观测和 XZ 不可改。错误、缺失或冲突行保留该对象原合法 Y，并记录 `partial_original_Y_retained`；整个回复不可用则记录 `unavailable_original_Y_retained`。不会因新增的可选质量步骤失败而删掉原有效库存。`completed` 仅指垂直数值接口齐全，不代表物理或语义认证。检查结果时必须看此状态，而不只看 world_exported。

## 3. 当前模型结构

\[
\hat F=f_\theta(I,O),\quad A=g_\theta(O,\hat F),\quad
B=\mathrm{BodyClass}(A),\quad L=h_\theta(O,\hat F,A_{valid},B),\quad
G_{full}=O\cup C(A_{valid},B,L).
\]

```mermaid
flowchart LR
  I[局部 RGB] --> F[功能用途和一个视野外组织假设 F]
  O[冻结观测 O，允许为空] --> F
  F --> A[原联合对象与布局提案 A]
  O --> A
  A --> B[主体名词与类别范围校验 B]
  A --> L[一次联合垂直点数值规划 L]
  B --> L
  F --> L
  O --> L
  L --> C[程序计算并合并；精确重合才定点修复]
  B --> C
  O --> C
  C --> G[同一份全景对象状态]
```

F 和 L 都进入实际数值生成与计算，不是最后补的解释。整体仍是功能因果先验引导的条件生成，未识别现实因果结构，没有校准物体存在概率，也不构建 CPT。不训练，不采样多个世界；所有对象属于同一个 world_01。

精确同体重合处理保持原流程，在 Y 更新后执行，定点修复仍不改尺寸和 Y。普通 AABB 相交仅作为复核提示，不自动删对象。

## 4. 执行与可视化

使用普通 bash，在登录节点运行：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
bash qwen_edit_pano/scripts/complete_semantic_level_world.sh run
```

默认复用上轮九张输入及其冻结观测，六张空集合继续合法。对照基线为 `context_world_completion_20261109_111111_BBapQI`，不覆盖结果；输出目录自动生成。沿用本地 Qwen、greedy、GPU3/debug，无需 API Key。

`ROOT/index.html` 是上版/本版同尺度对比；`ROOT/report/index.html` 为本版列表。保留原 RGB、平面图、相机及六向投影、交互 3D 和 2:1 ERP 状态框投影。标签仍为编号＋类别 ID＋名称，蓝色观测、橙色表内新增。空 O 场景全橙色符合显示规则。

只准备而不调用模型：

```bash
bash qwen_edit_pano/scripts/complete_semantic_level_world.sh prepare
```

准备后按打印的 `resume ROOT` 指令运行；已有 summary 不会被自动重采样。重新输出页面使用 `report ROOT`。

重点检查：

1. `completion/proposal_audit.json` 的 classification_name、词典/模型来源和范围决定。
2. `completion/world_01/vertical_layout.json` 的每个点值、依据、前后中心 Y、错误与保留记录。
3. summary 的 vertical_layout_status、vertical_Y_changes、unresolved，以及图上的真实垂直层次。

明确被判定为区域的提案可能被排除，数量变化有记录，不为保持数量硬塞另一个对象。原十图另有一张上游观测接口失败，九图子集导出率不等于十图全成功。

## 5. 验证边界与下一步

CPU 测试覆盖主体/修饰语、已知粗类、单复数、区域范围、垂直公式、相机坐标平移、不可改字段、错误回退、真实绘图和调度错误码。保存回复回放使用原九图提案，加明确标记的合成类别/高度回复，不能称为新模型实验。最终记录见 `research/audits/semantic_level_world_20261109_001/validation.json`。

回放还核对原 F 与初始联合提案提示保持一致；本次不通过更换整套库存提示或物体配额来追求数量。实际 Qwen 对新垂直接口及主体分类的遵循程度仍要运行后验证。

先做这九图回归，再用预先选定、未用于调试的新视角验证，最后决定冻结并分批全量。九图已经反复用于开发，不作为独立泛化证据。

## 6. 文献借鉴

[Human-Centric Indoor Scene Synthesis](https://arxiv.org/abs/1808.08473) 支持功能组织指导对象组合的研究方向；本版不复制其训练、MCMC 或人体上下文机制。

[LayoutVLM](https://arxiv.org/html/2412.02193v3) 将语义与数值空间表示结合并进行一致性处理，启发将垂直语义转成显式可计算接口。本版的“目标框点 Y”是针对当前代码的设计，不是论文原方法；没有移植其墙体关系、完整优化器或训练。

[ReSpace](https://respace.mnbucher.com/) 提示结构化放置接口与高层语义可以分工，同时说明精细几何评价比粗框相交更有区分度。其专门训练的空间模型并非本项目现有能力，不能把论文效果当作本次修复效果。
