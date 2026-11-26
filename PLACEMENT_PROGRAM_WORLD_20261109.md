# 单世界补全：保留功能机制，修正类别与坐标表达

本文由 AI 根据源码、实跑回复和论文整理，不一定全部正确，应结合代码、实际生成和类别表自行判断。本文没有新模型生成效果；离线验证不等于 Qwen 实跑改善。

## 为什么修改这一层

任务保持为：一张局部 RGB 与其局部观测 O，生成一份与观测相容的周围 360° 对象状态 `G_full = O ∪ ΔG`。隐藏世界是合理假设，不要求恢复唯一真值。空 O 合法。

上轮九图初始提议与 context-world 九图完全相同，保留对象的 XZ 与尺寸不变。变化来自类别投影和另一次自由高度预测。它改了 23 个 Y，但多次把“视觉平衡”当作米制依据，也没有让所描述的物体层次形成共同的数值关系。因此本次没有依据重写功能推断，更没有依据加入更多因果节点或增加对象数量配额。

本版只新增独立实现，旧代码和输出不覆盖。RGB 功能理解与初始联合提案提示保持原样；替换主体类别查询顺序和后置高度接口。

## 类别：保留完整主体含义

去掉位置/关系尾部后，从最长主体短语开始精确查询现有项目词典，再逐步缩短前置修饰；单复数变化仍必须实际命中字典才可赋类。未知项把整个主体短语交给模型，不能只传末尾词。

例如 door frame 应优先使用 door frame 的词典证据，不能先用 frame 的泛类。water feature 无精确匹配时仍作为完整短语分类。mug on countertop 去掉的是 on countertop，不能把位置名词当作主体。

**类别表有自己的标注粒度。** curtain rod 等复合词的整词条可能与 rod 单词条不同。本版保留整词条证据，并记录所有命中候选，不为获得想要的 ID 硬编码个别物体。表内 ID 合法并不保证语义真值正确，映射仍标记未人工核实。

## 高度：选择表达式，程序负责计算

固定对象清单、尺寸和水平布局后，模型对每个已有 ID 选择一种表达式：

1. `keep`：保留初始合法高度。
2. `offset`：指定目标框点、参考框点和有符号偏移。参考可来自观测、新增对象或相机坐标原点。
3. `on_top`：仅在明确提出此局部放置假设时，指定参考对象与间隔；程序按目标底部相对参考顶部计算，并检查固定 XZ 的 AABB 投影能否容纳目标框。

没有要求每个对象选择关联对象，可以全部选择独立参照或保留。`offset` 只是坐标比较，不意味着物体相邻或相互支撑；`on_top` 是可选的框级假设，不是从图像恢复的真实支撑关系。最终 G 的 relations 仍为空，不建立墙壁或房间壳体。

若模型选择

```json
{"objects":[
  {"id":"new_000","mode":"offset","target_y_point":"bottom",
   "reference_id":"@camera","reference_y_point":"center","offset_m":-1.4},
  {"id":"new_001","mode":"offset","target_y_point":"bottom",
   "reference_id":"new_000","reference_y_point":"bottom","offset_m":0}
]}
```

这只是假设两个框的低 Y 点相同。程序根据完整高度计算不同中心，不需要模型为两个中心重复做算术。-1.4 只是语法示例，不是默认高度、所有对象共同的平面或固定相机高度。

\[
y_i = y_j + \alpha(p_j)h_j + d_{ij} - \alpha(p_i)h_i,
\quad \alpha(bottom)=-\tfrac12,\ \alpha(center)=0,\ \alpha(top)=\tfrac12.
\]

相机参照的所有点坐标为零，观测参照使用冻结框的数值；新增参照使用程序求得的最终坐标。相机 Y 未验证重力对齐，因此这里表达的是框点坐标，不能宣称恢复了真实竖直层次。AABB 包含也不能证明资产有真实可用的支撑面。

没有再要求一段 basis 解释，也不接受重新输出 absolute center_y 或 level_y 代替表达式。独立的原点偏移仍是模型假设，其语义合理性需要实跑检查；程序只能保证已接受表达式的数值一致。

## 错误处理与对象保持

- ID 在初始提议时由程序指定，禁止改名、换类别、改尺寸或改 XZ。
- 引用顺序不影响求值；程序先解析引用，再求解坐标。
- 自引用、循环、未知 ID、冲突重复行、缺行、非有限数值或不相容的 on_top，按相互关联的表达式分量整体回退原 Y。其他有效分量可继续使用。
- 计算误差超限不提交该分量，避免只改一半。可选高度步骤失败不删对象，不重新采样世界。
- 精确同体重复的定点水平修复移至此步骤之前，保证 XZ 检查使用最终位置。高度步骤若引入新的同体重复，回退相关分量。
- 普通框交叠继续是复核提示，不自动删对象。

这些规则提高接口与算术正确性，不能保证模型选对用途、对象或参考层次。`completed` 仅表示程序通过表达式校验，`semantics_verified` 和 `physical_validity_verified` 继续为 false。

## 功能因果模型与推断流程

可作为研究假设的场景形成方向是：潜在用途 F 影响对象组合 A 与布局，再通过相机观测得到局部图像。执行时从 I/O 逆向提出一个 F，然后条件生成 A；因此不能把 `I→F` 的推断箭头宣称为现实因果方向。

本版执行流程为：

\[
\hat F=f_\theta(I,O),\quad A=g_\theta(O,\hat F),\quad
B=\mathrm{Taxonomy}(A),\quad P=h_\theta(O,\hat F,A_{valid},B),\quad
G_{full}=O\cup\mathrm{Compile}(A_{valid},B,P).
\]

```mermaid
flowchart LR
  I[局部 RGB] --> F[一个功能用途与周围组织假设 F]
  O[冻结局部观测 O，允许为空] --> F
  F --> A[同一份新增物体与初始布局 A]
  O --> A
  A --> B[完整主体短语与类别表投影 B]
  A --> D[精确同体重复时定点修复水平位置]
  D --> P[可选框点坐标表达式 P]
  B --> P
  F --> P
  O --> P
  P --> C[程序求值、校验、无效分量回退]
  C --> G[一份全景对象状态]
  O --> G
```

F、A、P 由现有模型生成，词典查询、坐标变换、引用求值、回退和导出由程序完成。F 实际进入 A/P 的条件输入，P 实际改变最终坐标。没有训练、世界候选采样、概率投票或校准的对象存在概率，也没有识别现实因果结构。这是功能机制先验引导的单次条件预测，不能仅凭流程图宣称已经验证因果效应。

## 运行

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
bash qwen_edit_pano/scripts/complete_placement_program_world.sh run
```

默认复用 `semantic_level_world_completion_20261109_122032_0JhQOW` 的九图与冻结观测，并与该次结果同尺度对比。使用本地 Qwen、greedy、一个 world_01；不调用 API，无需 API Key。默认仍由 bash 调度 GPU3/debug，可通过环境变量改变节点：

```bash
CAUPANO_SRUN_NODE=GPU2 bash qwen_edit_pano/scripts/complete_placement_program_world.sh run
```

输出目录自动创建为 `outputs/placement_program_world_completion_<时间和唯一后缀>`。`ROOT/index.html` 为对比入口；`ROOT/report/index.html` 为本版列表。包含原图、平面图、局部与六向投影、交互 3D、2:1 ERP 框投影。ERP 不是生成的全景 RGB。观测蓝色、表内新增橙色，标签包含编号、类别 ID 与名称。

只准备输入、不启动模型：

```bash
bash qwen_edit_pano/scripts/complete_placement_program_world.sh prepare
```

按打印命令 `resume ROOT` 继续，`report ROOT` 可重做页面。已有场景 summary 会复用，不重新生成。新版本不能直接 resume 旧版本目录。

逐图查看 `completion/world_01/coordinate_program.json`，包括表达式、前后 Y、残差、拒绝分量与原因；同时看 summary 的 coordinate_program_status、vertical_Y_changes 和 rejected_coordinate_components。回退过多说明模型未利用新接口，不能算效果提升。

本轮先作为九图开发回归。观察生成的用途、库存、全周布局及高度是否整体合理，避免只看物体数量或 Y 非零比例。通过后再用预先固定的新视角验证，最后分批扩大。原十图中一张上游失败仍不在本次九图成功率分母中。

## 文献依据及适用边界

- [Human-Centric Indoor Scene Synthesis Using Stochastic Grammar](https://arxiv.org/abs/1808.08473)：借鉴功能组织指导对象组合；原方法学习概率语法并使用 MCMC，本项目没有复现这些过程。
- [LayoutVLM](https://arxiv.org/html/2412.02193v3)：结合数值布局与可计算空间关系进行优化。本次只借鉴“语义选择与数值落实分工”的原则，使用简单框点表达式；没有照搬其墙体、资产、微分优化或微调。
- [SD-SCM](https://aclanthology.org/2025.emnlp-main.107/)：用户指定结构、LM 指定机制的框架不等于从单图识别真实因果关系。本项目目前没有实现其完整观测/干预/反事实分布采样，不借用其结果宣称有效性。

验证记录见仓库根目录 `research/audits/placement_program_world_20261109_001/validation.json`。其中受控回复和旧回复回放必须与实际 Qwen 新实验区分。

本次最终离线测试为 25 项，全部通过。包括不同尺寸/框点/偏移的 12 组确定性数值链、行顺序变化、观测坐标平移、分量回退、旧九图提示一致性、真实绘图、续跑及调度错误码。正式 bash 的 prepare 也已在九图输入上通过：30 个观测对象、6 个空观测输入，未启动 GPU/API 或新模型推理。测试记录并不支持“实际生成质量已改善”的结论。
