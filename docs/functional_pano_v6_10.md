# CauPano v6.10 视觉范围、功能补全与联合布局

输入仍是单张局部 RGB、相机参数和原有可见对象。输出包含冻结的原观测，加上一套与该图相容的 360° 对象假设。新增物体受现有词表约束。X 右、Y 图像上、Z 前，中心与 AABB 全边长均以米计。

## 从 v6.9 的实际失败出发

v6.9 正式结果将物体从 117 增至 172，正后方从 28 增至 53。它仍会把镜头后方一块可放家具的空间当作前方视觉主题的延伸。三个具体失效值得区分。

- **位置跨层。** `8194nk5LbLH_9bdde…` 的 V 识别到玻璃后上层的器械。F 把整个场景判为健身房，C0 在相机所在楼层的后方再放器械。检测到器械类别和器械属于哪一层是两条不同的信息。
- **已满的功能被复制。** 普通卧室有可见的床，旧 C0 再生成一张。展陈室同样已有壁炉，旧版又生成一个。原先针对次要组的检查无法拦截 C0。同类出现不一定是重复，例如独立座位或多组餐椅仍可合理存在。
- **落地顺序限制了布局。** 旧版先把主组按顺序锁定，再给每个次要功能锁定一个优先区域。其他角域即使有更好的相容空间，也不能修复已经锁定的临时选择。十张配对图的同类中心诊断中位数约 4 米，同类 IoU 0.10 没有命中。 [v6.9 正式审计](../../research/audits/functional_pano_v6_9_20261118/formal_evidence.json)

## 新的推断和布局

1. **原图线索带空间归属。** Qwen3-VL 仍做 V、F 和 C0 三次原图调用。V 为每条原图线索估计 `camera_level`、`through_opening`、`other_level`、`outdoors` 或 `unknown`。结构线索和结构之后的物体分别记录。T 把开口、边缘和楼梯的图像 x 范围通过相机水平视场转成可见射线角区间。这个角区间仅描述前方照片里的投影，不是被观测到的后方边界。F 和 C0 同时收到 V、T 和原始照片。在旧回复重放中，可明确解释的字面上层线索被识别，其他缺失范围的线索保持未知。
2. **区分当前层的已有功能和其他空间的内容。** 跨门、跨层或室外线索可以解释可见场景，但不会单独触发本层家具。相关候选会与本层的独立 O 或 V 证据核对。原观测对象全部保留。对普通单室，已经看到的床、壁炉、浴缸等参与功能账本，检查覆盖主组与配件。二次床被排除时，独立可解释的床边收纳、桌或灯可以继续参与布局。同一照片中另一场景的灯光、门窗等也不直接变成米制边界。
3. **用未满足功能决定丰富度。** 主组合布好后，缺少的功能可由当前室内用途、局部线索和原 F 区域提案共同启动。读物或桌面允许阅读／工作位，展示面提示展陈，餐厨环境可有备餐、收纳和服务。常见装饰或储物需要更具体的场景线索或区域用途。展览信息板可以进入真实类别 `board_panel` 的候选。把相机层或已有功能状态改变后，程序重算下游候选。它是可检验的条件机制，当前没有从单张照片估计真实室内干预分布。
4. **位置用近似先验与联合搜索。** 原观测框保持锁定。尺度和地面仍用估计框的同层底面共识与既有相机高度先验。在相同方向有足够同层前景框时，以横向外缘分位数调整该侧的偏好距离。后方依赖弱尺度先验。对同一功能尝试多个角度、半径和常见横向尺寸档，保留分散的候选。主组在本阶段联合选位，次要功能可跨多个兼容角域提供备选，再用有限宽度束搜索同时匹配。相邻合法角域可容纳主件配套成员。位置、尺寸、拥挤度是软代价。原视锥排斥、实质重叠、支撑及通行空间代理用于排除明显不合理的备选。近似范围不是完整墙体或可达性证明。
5. **保留合理的次要细节。** 组合通过后复用已验证的台面几何，结合用途添加可落在真实候选宿主上的物体。审计保存去重原因、可用线索、生成组、尺度档和全部角色候选结果。

## 文献正文、附录和公开实现

| 来源 | 核查内容及应用 |
|---|---|
| [Im2Pano3D §3、§4](https://openaccess.thecvf.com/content_cvpr_2018/papers/Song_Im2Pano3D_Extrapolating_360deg_CVPR_2018_paper.pdf) · [项目与数据实现入口](https://im2pano3d.cs.princeton.edu/) | 将三维可见面重投影到共享虚拟相机的多个视向。逐像素预测平面法向和到原点距离，以平面表示减少直接深度回归的模糊。本文的实景验证对位置的处理考虑补全多解性。项目当前选定的冻结观测只有对象和 RGB，代码先使用可追溯的前方射线和估计框，未声称复现墙面预测。 |
| [PlanIT §6 与附录 B](https://kwang-ether.github.io/pdf/planit.pdf) · [官方 SynthStep 源码](https://github.com/brownvc/planit/blob/master/scene-synth/graph_synth.py) | 实现把前一步场景复合特征作为固定输入，预测位置图；尝试失败返回冲突对象 ID；重新采样时逐渐屏蔽试过的区域，并根据图约束复杂度分配试探次数。这里的候选来自可行 AABB 和区域代价，按权重和候选数排序，保留多个联合选择分支。没有使用其训练位置图和完整几何。 |
| [LayoutVLM 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_LayoutVLM_Differentiable_Optimization_of_3D_Layout_via_Vision-Language_Models_CVPR_2025_paper.pdf) · [官方 GradSolver](https://raw.githubusercontent.com/sunfanyunn/LayoutVLM/main/src/layoutvlm/grad_solver.py) | `project_back_to_polygon` 将越界角点投回已知房间多边形，将落地高度设为半高。`on_top_of` 用宿主平面形状处理支撑，损失对已提交关系和新增关系赋不同权重。CauPano 保留稳定观测和真实可用宿主，并给位姿候选打软分。没有已知边界情况下，不采用该实现的真实多边形投影。 |
| [ScanEdit §3.1–3.5](https://openaccess.thecvf.com/content/ICCV2025/papers/Boudjoghra_ScanEdit_Hierarchically-Guided_Functional_3D_Scan_Editing_ICCV_2025_paper.pdf) · [附录 §5–7](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Boudjoghra_ScanEdit_Hierarchically-Guided_Functional_ICCV_2025_supplemental.pdf) | 其类筛选、实例选择和关系筛选拆开；对于同类实例按位置与属性选需要编辑的实例。近距支撑、靠墙和面朝关系建立在点云轮廓和法向上。本文采用同层上下文筛选、已有功能判断及近似载物面。原图与估计盒不足以套用其点云阈值。 |
| [SceneSmith §3 与附录 A/D/G](https://arxiv.org/html/2602.09153v1) · [官方家具代理目录](https://github.com/nepfaff/scenesmith/tree/main/scenesmith/furniture_agents) | 分开处理结构、家具、墙/顶物体和可操作细节，并通过几何可达性和面向关系评估实际场景。这里保留用途与执行的分工以及局部通行代理。当前项目没有训练其资产，也没有运行其网格和仿真可达性评估。 |
| [FairScene §III–D](https://harollluo.github.io/data/FairScene.pdf) · [MoGe-2 官方推理实现](https://raw.githubusercontent.com/microsoft/MoGe/main/moge/model/v2.py) | FairScene 的默认节点表征差分和混杂调整依赖训练后的图模型；本文只做内部机制变量干预。MoGe 的密集深度、点图和有效掩码可作为将来增加的几何观测，其相机 Y 向下，与当前系统 Y 向上须转换。真实点图还需要和相机位置对齐并保留有效掩码。当前批次无已保存的稠密深度。 |

## 验证

| 同一批 31 图 | v6.9 正式 | v6.10 固定回复重放 |
|---|---:|---:|
| 成功输出 | 31 | 31 |
| 新增物体 | 172 | 143 |
| 中位数 | 5 | 4 |
| 左 / 右 / 后实际新增 | 59 / 60 / 53 | 60 / 44 / 39 |
| 三个角域都有新增的例数 | 14 | 14 |
| 仅 0–2 件新增的例数 | 5 | 6 |

重放验证同一 V/F/C0、RGB、O 和相机下的程序变化。排除 3 张重复床、2 个重复壁炉和 1 个由上层线索触发的健身器材，同时包括阅读、展陈、储物、洗漱及其他支持角色。总数下降也包含候选选择和位置变化。在关键两例中分别干预“器械线索所属楼层”和“床是否已有功能”，保持图像、模型回复及 O 的几何不变，器械和床各由零变为一。这仅验证内部程序因果依赖。

10 张配对图，同类最近一对一配对中心距离中位数 3.97→3.51 米，径向差 2.09→1.69 米，方位误差仍约 39°，IoU 0.10 与 0.25 两档均无匹配。配对物体集合改变，4 张无复核标记的子集中心距离中位数反而上升。结果支持针对例子的语义修复，尚未证明实际位置精度改善。32 项 CPU 测试通过。31 例正式 Qwen 批次已准备，尚无新版 GPU 推理结果。 [分析与内部干预算例](../../research/audits/functional_pano_v6_10_20261119/evidence.json) · [CPU 重放画廊](../outputs/functional_pano_v6_10_replay31_20261119_002/index.html)

## 可执行代码

从项目根目录执行。替换 GPU 节点名。同一命令可续跑。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
run=qwen_edit_pano/outputs/functional_pano_v6_10_validation31_20261119_002
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_10.sh resume "$run"
```

正式运行结束后可用同一评价协议。配对参考只被评估脚本读取。

```bash
PYTHONPATH=. /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  research/audits/functional_pano_v6_10_20261119/compare.py \
  --root "$run" --output "$run/comparison.json"
```

`completion/world_01/objects_aabb.json` 提供类别、米制中心、全边 AABB 与来源。`final_audit.json` 记录空间归属、去重理由、位置与次要功能。`scm_trace.json` 保存原始响应以及 V、T、F、布局与角色之间的程序依赖。批次 `index.html` 可预览 XYZ/XZ/ERP 对象状态。 [启动脚本](../scripts/validate_functional_pano_v6_10.sh)
