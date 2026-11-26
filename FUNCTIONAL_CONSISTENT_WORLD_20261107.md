# 单世界优化：让功能声明落实为一致的对象状态

目标是从一张局部室内 RGB 及其局部观测，通过功能形成机制推断一份与观测相容、语义和空间结构合理的周围 360° 对象世界：`G_full = G_obs ∪ ΔG`。不训练、不生成多个候选、不要求恢复唯一真值，也不以物体数或方向覆盖率替代合理性。

本文由 AI 编写，研究假设与工程判断需要结合代码和真实结果独立核验。测试通过不是模型质量提升或因果结构正确的证明。

## 改什么，依据是什么

上一轮的实际证据见 [结果分析](reports/functional_binding_result_review_20261107_001/README.md)：四场导出，每场仅一个新增对象；另一个六对象场景因遥控器类别遗漏而失败。几何没有裁剪库存。浴室、厨房安装未解决却被算作完成；卧室“床上保暖”的毯子被摆到地面。故这次不添加候选数或复杂概率表，针对机制到状态的断层改进。

| 实际问题 | 改进 | 不借机做的事情 |
|---|---|---|
| 未知类别漏填，带整份库存反复纠错 | 分类独立为每个未知对象一个 `key/category_id` 短请求；已知类型查既有词典 | 不默认 misc，不改变类型，不删掉该实例 |
| 安装与对象意图分开预测，纠错成 free | 形态、用途与粗安装在同一程序中共同声明并冻结，取消重复属性绑定阶段 | 不用 floor/free 替换不合法的安装后冒充成功 |
| 功能用途只是一段文字 | 形态进入尺寸预测；安装进入坐标计算；可选 use_target 编译成软 near 关系 | 不要求完整依赖图，不规定每个活动必须拥有一组家具 |
| 室内地面/顶面关系缺失 | 显式选择观测地面锚点，必要时提出共享高度假设；吊顶 Y 由顶面与尺寸计算 | 不把估计当测量，不用相机 Y=0 代替顶面 |
| 数值可导出被当作场景完成 | 库存、数值和安装一致性共同决定完成；失败保留同一库存及诊断 | 不改原始结果状态，不通过缩尺寸或删对象增加成功率 |
| 计划只增加一个附件 | 先提出一份整体功能组织假设，再展开共同存在的具体状态 | 不增加密度目标、最少件数或后方配额；也不承诺数量必然增加 |

## 联网调研与有限借鉴

| 工作 | 经核验的方法 | 本项目采用的启发与边界 |
|---|---|---|
| [Human-centric Indoor Scene Synthesis Using Stochastic Grammar](https://arxiv.org/abs/1808.08473) | S-AOG 对象实体、功能/可供性关系，学习分布并 MCMC 采样 | 借鉴功能组织、对象组合和安装；没有复制其训练、采样或声称真实因果识别 |
| [Holistic 3D Scene Parsing and Reconstruction from a Single RGB Image](https://arxiv.org/abs/1808.02201) | 联合功能、几何、物理，以分析合成匹配观测，使用 MCMC | 借鉴语义和几何需要一致；本项目没有同等渲染似然、CAD 模型或物理认证 |
| [Holodeck](https://yueyang.ai/holodeck/) | LLM 产生空间关系，由程序优化场景布局 | 用声明的安装与可选用途关联指导实际几何，不把长解释当约束；它不是单图补全验证 |
| [Open-Universe Indoor Scene Generation，§5–6](https://arxiv.org/html/2403.09675v1#S5) | 描述、对象声明、关系声明分工，执行程序生成约束问题 | 借鉴可执行状态与程序求解，不复制其目标密度填充循环或随机布局初始化 |
| [FloorplanQA](https://arxiv.org/abs/2507.07644) | 距离、可见性、路径及放置的独立评估，报告 LLM 空间一致性不足 | 分类、安装、高度、数值结果分别检查；模型自述不能替代计算 |
| [SD-SCM](https://aclanthology.org/2025.emnlp-main.107/) | 用户规定图，LM 提供条件机制，进行模型内分布/干预/反事实生成 | 借鉴显式条件机制的分工；当前是单假设预测，无校准概率，不声称现实因果图被识别 |

这些论文支持方法分工，不证明新版本一定更丰富、更合理。单张图像不能可靠确定住户经历、完整墙体与隐藏真值；不能把这些都包装成确定的因果变量。

## 模型结构与实际机制

假设的形成方向为：用途/活动功能 `F` → 共存装配及对象程序 `P` → 对象与使用状态 `E,S`；空间条件 `L` 与 `E,S` 共同决定布局 `X`，场景经相机产生图像。由图像反推这些变量是溯因方向，不是说照片在物理上造成了家具。

```mermaid
flowchart TD
    O[局部 RGB / 冻结 G_obs / 相机] --> F[Qwen：一份整体功能组织假设 F]
    F --> P[Qwen：一个共同存在的状态程序 P]
    O --> P
    P --> C[程序：检查身份、安装、宿主与可见范围冲突]
    C --> E[程序：展开固定实例和安装 E/S]
    E --> K[词典映射 / 未知类型单独分类]
    O --> L[Qwen + 程序：共享地面及必要顶面假设 L]
    E --> D[Qwen：按具体形态预测尺寸]
    K --> D
    D --> X[Qwen 位姿字段 + 原数值求解器]
    L --> X
    E --> X
    X --> R{数值及安装一致性}
    R -->|通过| G[G_full 与可视化]
    R -->|未解决| B[G_diagnostic / 保留同一库存]
```

实际关系为：

```text
F = f_outline(I, O)
P = f_program(I, O, F)                       一份共同存在的程序
(E, S) = Compile(P)                           固定实例、形态及粗安装
classes = Dictionary(E) or ClassifyOnlyUnknown(E)
L = FrameHypothesis(I, O)                     显式、未测量的空间假设
dimensions = f_size(E, S.form, S.purpose)
X = Solve(E, S, L, dimensions, pose_fields)
G_full = O union World(E, S, X)
```

功能假设实际是程序的条件输入；程序逐实例展开，而安装规则与共享平面参与坐标计算。删除某装配声明会删除其派生新增实例；改变粗安装或形态会改变后续的几何机制及输入。这说明计算依赖被落实，但不是现实因果效应或已验证反事实推断。

### 程序声明

每个新实例声明 `key, concrete_type, purpose, form, placement, attachment, affordances`，可选 `use_target`。

- `form` 是当前使用/储存形态，例如折叠备用与展开使用。它随用途传入尺寸预测，不把所有同类别对象视作一个几何方块。
- `attachment` 是本次状态的粗安装：floor/top/seat/shelf/hang/wall/ceiling/unknown。不是一般功能依赖图。未知安装可以保留，但不会算作已解决。
- 同一装配中的新宿主与其物品共同声明；已有观测宿主必须满足当前严格视野外接触的必要条件。程序不把观察器漏掉的可见物体变成隐藏对象。
- 明示“wall-mounted”却填写 ceiling 会在冻结前拒绝；程序冻结后没有第二个绑定阶段可以将 floor 改成 free。需要纠正格式/约束时，最多修正一次尚未执行的程序；不生成多个合法世界再择优。
- `use_target` 可省略。存在时，非支撑关联编译为原求解器的软 near 目标，没有新增任意距离阈值；支撑不再重复编码为 near。

### 空间假设与完成判定

旧厨房观测的吧凳缺少 on_floor 标记，本版本会独立选择合适的观测箱底作为地面锚点，取其预测底部的中位数，保存离散程度。若没有合适锚点，才请求一个明确标注为先验假设的地面 Y。相机近似竖直，地面低于相机；这不是测量出的重力。

存在吊顶实例时，单独预测共享顶面 Y，高于相机及已观测箱体。坐标实现用 `Y_center = ceiling_Y - height/2`。后续检查实际顶面接触，并检查新增框不穿过已声明地面和顶面。原始坐标字段与派生高度都记录，不是修改完成标志掩盖相机高度错误。

完成需要原数值检查通过、安装与共享假设相容、观测和实例库存无损。原几何检查保存在 `numeric_review.json/legacy_numeric_review`，不会重写成通过。新的安装检查单列；吊顶在新增顶面假设下可以相容，但不表示现实天花板已被重建。

目前没有独立墙面平面实现，wall 安装仍明确标为待核验并保留诊断；不会仅凭类型字符串就认证挂墙。seat/shelf/hang 按预测支撑面及宿主关系检查，只是简化盒模型。unknown 进入诊断，不通过默认 free 放行。失败不删库存、不缩尺寸、不再抽世界。

## 运行

新入口为 `scripts/functional_consistent_world.sh`。复用同五张图、同 45 个观测、同本地 Qwen greedy 解码及原数值求解器，不重跑 WildDet3D，不训练，不调用 API。新输出目录必须未存在：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/functional_consistent_world.sh run \
  qwen_edit_pano/outputs/functional_consistent_world_20261107_001 \
  qwen_edit_pano/outputs/local_observation_fixed_002
```

每张图只生成一份世界。多阶段调用负责同一世界的不同字段，不是多候选或 K 次投票。数值求解器可以优化固定库存的位置，这也不是世界抽样。原版本及实际结果保留。

查看 `outputs/functional_consistent_world_20261107_001/index.html`。包含原图、平面图、原视角与六方向投影、2:1 ERP 框投影及交互 3D。合法新增同为橙色，观测蓝色，未映射观测红色，标签包含实例编号、类别 ID 和名称。ERP 是状态框投影，不是新全景 RGB。

关键文件：

- `scenes/<scene>/completion/functional_outline.json`：整体功能假设。
- `completion/functional_plan.json`：冻结的状态程序；`classification.json`：每个类别及来源。
- `completion/world_01/semantic_world.json`：全部承诺的唯一库存及安装。
- `world_01/scene_frame.json`、`plane_derived_heights.json`：共享空间假设及高度计算。
- `world_01/numeric_review.json`：原数值检查和新的安装一致性检查。
- `world_01/G_full.json`：通过所声明假设下的一致性检查；否则为 `G_diagnostic.json`。
- `generate.log`、`completion/error.txt`、`completion/calls/`：原始回复、实际解码配置和失败信息。

重建页面不需要 GPU：

```bash
bash qwen_edit_pano/scripts/functional_consistent_world.sh report \
  qwen_edit_pano/outputs/functional_consistent_world_20261107_001
```

作业中断后可用同样 GPU 资源，将 `run NEW_ROOT OBSERVATION_SUITE` 改为 `resume ROOT`。已有场景总结（含失败）会跳过，不反复重跑到成功；代码或绑定观测改变后需新目录。

## 验证与限制

CPU 回归包含真实遥控器漏类别的局部分类、真实壁挂/吊顶冲突、free 退化、隐藏接触矛盾、实际厨房凳子地面锚点、显式未锚定高度假设、共享顶面坐标、穿平面检查、形态和可选用途关联、完整单世界与全部可视化、未知安装保留库存、空增量与无新调用续跑。测试中的补充类别、平面和模型回复是明确的合成数据，不是对真实场景的补测。记录见 `research/audits/functional_consistent_world_20261107_001/CPU_tests.log`。

这次仍冻结了原观测以便比较。厨房已有可见橱柜、台面、电器的漏检不会自动补入 G_obs；它需要独立的观察器修复，不能把这些可见实例偷偷变为视野外新增。`visible_coverage_notes` 仅记录风险，不能证明观测完整。

功能程序和形态仍由模型预测，语义重复、尺寸偏差或不合理用途仍可能发生。自然语言目的不等于可形式验证的物理机制，near 也不证明可达性。`complete_needs_review` 只表示当前显式假设下的库存、数值及安装相容，`semantics_verified` 与 `physical_geometry_verified` 保持 false。

没有提前运行真实 GPU/API 生成。需要用户运行后比较实际声明、保留情况、安装、尺寸、语义范围与可视化，再判断是否改善；不预先承诺更多对象、更均匀分布或更高真实合理率。
