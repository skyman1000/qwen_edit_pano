# CauPano v6.5 全方位对象补全

v6.5 根据一张原局部 RGB、冻结的局部估计 O 和透视相机，推断一个相容的相机周围对象世界。输出是类别、米制三维中心和相机轴 AABB。左、右、后方都有显式的空间用途与布局决策，可保留走道或未知区域。现有观测保留对象身份、类别、坐标和尺寸。

## v6.4 的真实问题

7/21 份世界导出，14 份失败。CUDA 推理产出了响应并完成画廊，Slurm 最后的 `exit code 1` 对应程序报告的 `partial_or_failed`。四个提案阶段失败由三次 `obs_...` 被写成新增键和一次 `on_top` 协议分支引发。十个复核阶段失败涉及模型编造稳定 ID、关系重复、字段组合错误、无效遮挡引用，以及编译后依然冲突的视锥和距离承诺。 [原运行日志](../outputs/functional_pano_v6_4_validation21_20261118_001/generate_and_report.log) · [逐场景审计证据](../../research/audits/functional_pano_v6_5_20261118/v6_4_batch_evidence.json)

| 指标 | 实际结果 |
|---|---:|
| 初始状态能暂存 | 17/21 |
| 暂存新增对象 | 46 个，其中 9 个中心 Z<0 |
| 最终通过并导出 | 7/21 |
| 最终每例新增对象 | 1–3 个，中位数 2 |
| 最终视锥外新增框 | 9/15 |
| 最终相机后半空间新增中心（Z<0） | 2/15 |

换成极坐标只扩大了坐标表达能力，原模型依然可以通过多个靠近原图的候选完成任务，后方完成度只是统计。v6.4 让模型同时写中心、任意尺寸、关系和布尔可见性，结果允许自然语言用途与 XYZ 分离。例如 `oLBMNvg9in8_a9dc51…` 中新增桌子和柜子分别悬在 Y=+1.5 m 和 +1.8 m，表面上通过了相机与 AABB 检查。复核事务又依赖模型管理 ID、重复写同一关系和纠正任意米制间距。修正格式可以提高出文件率，空间生成需要独立于这些改动重建。 [原浮空场景的状态](../outputs/functional_pano_v6_4_validation21_20261118_001/scenes/oLBMNvg9in8_a9dc512562944e0cbd4631cf7f3733ae/completion/world_01/objects_aabb.json)

## v6.5 的机制

1. **用途溯因 F。** 对由实际 HFOV 划分的未知水平角域逐区提出一个用途，记录是家具活动区域、开放区域，还是有待核实区域。整个原透视视锥保留为观测条件。相机原点、真实 FOV 和已观测物体进入模型。在 90° 输入下，右侧 45–135°、后方 135–225°、左侧 225–315°，三者覆盖整个原图外的水平角度。相机深处空间的大小是推断假设。
2. **功能组合 C。** 模型从用途推断出活动组合，选择一个主件、粗径向位置和若干明确关系的物体。支持交谈、用餐、阅读、工作、准备、洗漱、睡眠、储物和陈列等组合。比如选择餐桌组合时会检查座席角色，选择阅读组合会检查局部照明。核心角色来自所选组合，房间合适时可增加次要组合，走道可以不放物体。模型不管理 ID，不给任意 XYZ。不支持的新类或坏的可选项逐项记录，已经有效的区域可以继续编译。
3. **空间实现 X。** 用各方向的有限方位和半径候选整体布置每个组合。多个区域先各处理主组，再尝试次要组。横向间距使用沿分离方向的两个 AABB 半宽之和加间隙，支撑小物用主件上缘及范围。地面物体的高度来自同一 camera-Y 支撑代理。有限的近处观测箱底共识优先，否则显式用典型相机高度假设。形状使用 34 个训练类的粗尺寸先验，桌面灯/落地灯等按组合变化。每个离屏对象的整个 AABB 必须清出原始那一帧，接着检查相机侵占及显著 AABB 穿插。尺度决定可搜索半径。范围边界和支撑均为代理，历史 O 保持原样。少量由原图 RGB 提供框和 cue 的可见遗漏可走独立的尺度估计分支，以投影一致性、地面代理和 O 重复判定约束。
4. **只复看未布局的家具区域。** 若 F 声明此处需要家具而编译无结果，给出实际空缺反馈，最多进行一次该类区域的重新提案，另有格式错误的有限重试。只接受能改善空缺、保持其他区域数量且未引入新缺失核心角色的方案。剩余目标列在 `unsatisfied_furnished_regions` 和 `incomplete_core_groups`，未确认的区域单列。选定一个世界，输出时给新实体分配稳定 ID。

形式为 `F = abduct(I,O,camera)`、`C = compose(F,I,O,camera)`、`X = place(F,C,O,camera)`。`F → C → X` 是显式设计的功能机制。观察是真实空间经相机与遮挡得到局部图像，再估计 O。单张图对成因和后方对象都存在歧义。控制用途假设后观察组合重排可检验模块作用。模型本身不提供真实室内因果效应识别或真实隐藏 GT 保证。

### 文献与实现核查

| 来源 | 具体借鉴与区别 |
|---|---|
| [Im2Pano3D §3–4](https://openaccess.thecvf.com/content_cvpr_2018/papers/Song_Im2Pano3D_Extrapolating_360deg_CVPR_2018_paper.pdf) | 明确用具有相机位姿的部分输入外推到全视域，并按观测范围与距可见区域远近检查外推。论文训练的是 RGB-D 到稠密平面和语义布局。本项目采用对象 AABB 和覆盖全部方位的免训练布局程序。 |
| [Qi 等 Human-centric Indoor Scene Synthesis §2](https://arxiv.org/html/1808.08473v1) | 其空间 And-Or 图用地址节点表达组和支持关系，活动联系多个实例。同一设计原则在 C 中体现为主件加角色，X 执行支持与空间关系。本实现不运行其 MCMC，不学习图分布。 |
| [HSM §§3.2–3.5、附录 A.3](https://arxiv.org/html/2503.16848v3) · [官方组合分解代码](https://raw.githubusercontent.com/3dlg-hcvc/hsm/main/hsm_core/scene_motif/generation/decomposition.py#L73) | 实现先从主组合构造未使用对象集合，再生成与验证次级组合。附录的支撑区 DFS 负责具体姿态布置并处理固定物，消融区分了组合、DFS 和最终几何优化。v6.5 实现的是小型类别组合与相机域内的有限候选搜索。它的证据只有估计 O 和相机，不使用网格支撑区或已知墙边界。 |
| [Holodeck 正文与附录](https://arxiv.org/html/2312.09067v2) · [官方 `parse_constraints`](https://raw.githubusercontent.com/allenai/Holodeck/main/ai2holodeck/generation/floor_objects.py#L280) | 关系从 LLM 返回后进入程序搜索。当前只让模型选真实可执行的关系类型，距离取 AABB 面间距和支撑约束。没有 Holodeck 的完整房壳、门清空模型、本体资产与朝向。 |
| [Seen2Scene §3.1–3.4](https://arxiv.org/html/2603.28548v1) · [Function2Scene §4.2、表 3、附录 C.3](https://arxiv.org/html/2605.30819v1) | 前者用显式 TSDF 可见性区别已测几何、空区和未知区域，后者的功能布局迭代使用明确几何工具，无反馈迭代的消融效果较差。本项目没有 TSDF，未见角域只代表未知。复评只对报告指出的失败区，并根据重新计算后的占位接受结果。 |
| [Pearl §3.4](https://escholarship.org/content/qt36w8n7pg/qt36w8n7pg.pdf) · [SceneEval §3 与附录 B](https://arxiv.org/html/2503.14756) | 区分结构机制的操作、观测条件预测和真实反事实。布局验收按观察一致、功能组成、几何代理和真实未见对象命中分项，不用一个导出通过率代替结果质量。 |

## 执行

在已经准备好的 21 例 v6.5 目录从头跑用途、布局和必要的目标区复评。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
run=qwen_edit_pano/outputs/functional_pano_v6_5_validation21_20261118_001
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_5.sh resume "$run"
```

`GPUX` 换成你选择的节点。已有 Slurm 分配时可直接 `resume`。同一命令用于续跑，已提交的结果按哈希重用，已接受的模型响应按图文请求、seed 和数据哈希重验。也可以准备一个新的目录仅测其中几例。

```bash
source=qwen_edit_pano/outputs/functional_pano_v6_4_validation21_20261118_001
probe=qwen_edit_pano/outputs/functional_pano_v6_5_probe_001
bash qwen_edit_pano/scripts/validate_functional_pano_v6_5.sh prepare "$probe" --observations-from "$source" \
  --scene Z6MFQCViBuw_bc4ec1f735f3446aa4b56165d9508b45 \
  --scene oLBMNvg9in8_a9dc512562944e0cbd4631cf7f3733ae
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_5.sh resume "$probe"
```

单图预备可用 `prepare <new_run> --image <rgb> --hfov <deg> [--observed <G_obs.json>]`。已有观察需配准到同一裁剪。省略 O 时使用空观测。项目仍使用现有离线 Qwen3-VL 环境，通过严格 JSON 读取和局部字段验证。`--model` 可指定现有权重，`CAUPANO_QWEN_PYTHON` 可指定 Python 环境。

## 如何读结果

- `RUN/scenes/<scene>/completion/world_01/objects_aabb.json` 提供 `id`、`category_id`、`name`、`center_local_m`、`size_aabb_local_m` 与 `origin`。相机原点，X 右、Y 图像上、Z 前，单位米。尺寸是完整相机轴 AABB 边长。
- `G_full.json` 记录 O 与推断增量。`scm_trace.json` 记录用途、组合、复评和输入绑定。`final_audit.json` 记录真实中心的区域计数、没有合适放置的组合或物件、相机 Y 代理来源，以及每个物体的模型或组合先验出处。`results.json` 汇总场景，`index.html` 进入 ERP 状态投影、XZ、六视向和 3D 画廊。
- `complete_with_layout_gaps` 表示有可用导出且存在显式构型缺口。若出现模型或运行失败，读逐场景 `completion/last_failure.json` 及 `completion/calls/`。
- 比较新版与 v6.4 时使用同一 O，先看 21 例导出与缺口率，其次看真正在视锥外的框、实际三个区域覆盖、有效功能组和箱底/实体支持。`Z < 0` 是相机整个后半空间，`rear` 是正后方角域，两个计数分开。自然的空区保留；方向计数不是合格配额。真实对象命中用未输入的实际方向照片核对，布局合理性优先配对人工盲评。

已处理旧批次取证，并用 CPU 重放一例真实 O 对比原有悬高桌子、用模拟响应验证缺区复评和成组布局、空走道、固定 O、离屏框及 ERP 导出。尺寸和支撑先验仍是近似，真实 Qwen 的功能选择与丰富度需要正式运行评估。
