**v10：基于 v6 的完整组合、相对布局和编译后复核**

目标保持为：原局部 RGB + 固定观测 O → 一个合理、较完整的周围 360° 对象世界。不是只补功能缺口，不追求唯一 GT 或精确房间几何。没有训练、概率估计、多世界采样、数量/方向配额或新增对象的功能必要性门槛；不连接全景 adapter。

只新增 v10 模块与入口，v6 源码和已有结果保持不变。主要实现位于 functional_pano_contracts_v10.py、functional_pano_world_v10.py。已有观测复制、训练类别表、实例 ID 校验和 ERP/3D 渲染被复用。

正常执行仍是三次 Qwen 调用：

1. 原 RGB/O 溯因得到一个 F；沿用 v6 的六个顶层字段。
2. 联合生成周围世界的完整组合、已有实例引用、新实体和布局。程序计算真实 XYZ/yaw/AABB，形成初始俯视图。
3. 复核原 RGB、实际对象状态、俯视图与数值提示，返回一次局部更新及可选补充。所有对象统一重新编译、检查、导出。

只有格式/引用/不可执行参数错误会触发一次同阶段修复，修复接收原错误草稿。没有直到语义自评通过的循环，没有截断回复转成空对象的回退。

F→C→X 是人工构建的条件结构生成程序。F 从原观测溯因取得，不把 RGB 当成真实空间功能的原因。C 的内部机制包括初始提议、确定性预览及一次复核，最终 X 从完成的 C 编译；预览不作为最终 X 反向造成 C 的物理因果边。没有识别真实因果图或真实世界外生噪声的宣称。

**布局与实例约定。**

- 组合 members 可以引用 obs_* 或已有 hidden_*，角色不等于另造实例。新增对象的主 group_ref/role 自动加入组合，同一物体可被多组引用，几何只计算一次。
- 每组 anchor_ref 是 camera 或固定 O；offset_m 是相机轴上的米制偏移。以 camera 为锚时，它就是组中心 XYZ，不是视锥边界间隔。原相机坐标 X 向右、Y 为 image-up、Z 向前，未验证重力和地面。
- 主位置机制互斥：group（组合中心加旋转偏移）、relative（实体中心加偏移）、on_top（实体粗框顶面加 XZ 偏移）、free（无组独立物体）。这替代多个竞争的 keep/offset/on_top 位置来源。
- relative/on_top 的偏移明确使用 camera 或固定 group 坐标系。facing 只改变物体朝向，不改变这个偏移坐标系；位置依赖无环，相互 facing 无需禁止。
- 组变换作用于 mode=group 的新根物体及其位置依赖后代。已有实例和只作为共享功能成员的实例不随组移动。跨组/观测的显式位置父引用具有独立意义，不能将任意功能成员表视为可整体移动的刚体。
- 支撑仅用 camera-Y AABB 顶面近似。不存在真实桌面/内部层板检测；不把书柜外框顶面当成全部搁板，不强制所有对象具有支撑父对象。
- 先求位置，再求最终 facing、最终 AABB，最后检测。可疑重叠、相机穿入、共中心和未满足的近似接触全部保留为诊断，不自动删物、挪动观测或缩减数量。
- 类别直接从项目固定训练表选取，具体名称保存在 description。不会因为名称同义或类别相同自动合并，也不会将未知名称静默映射成 misc。

**先运行同一组九例诊断。** 现有 dev 包含 3 个建筑的 9 张独立图，复用已有观测，F/C 均重新推理，不复用有问题的旧配置。每张图只生成一个世界。GPUX 替换为你选择的节点。

~~~bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v10.sh run \
  qwen_edit_pano/outputs/functional_pano_v10_dev001 \
  qwen_edit_pano/outputs/functional_pano_v10_dev001_report \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001 \
  --scene-plan qwen_edit_pano/configs/functional_pano_v7_diagnostic.json \
  --subset dev
~~~

脚本在进入 srun 前做 CPU 准备与哈希核验；srun 使用 --input=none。节点没有默认值，外部运行时由 CAUPANO_SRUN_NODE 指定；已有 Slurm allocation 内直接使用该 allocation。可用 CAUPANO_QWEN_PYTHON、CAUPANO_SRUN_PARTITION、CAUPANO_SRUN_TIME 指定现有环境、分区和时限。

若只做 CPU 输入准备，把 run 改成 prepare，并去掉 REPORT_ROOT；不会加载 Qwen。新运行必须使用新目录，保留冻结结果。

中断或失败后续跑：

~~~bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v10.sh resume \
  qwen_edit_pano/outputs/functional_pano_v10_dev001 \
  qwen_edit_pano/outputs/functional_pano_v10_dev001_report
~~~

续跑复用已接受的 F/C/复核和已导出场景，只执行缺失阶段。拒绝的底层 JSON 草稿不会被当作有效缓存反复重放。初始状态图被绑定并复用，避免续跑时渲染差异改变已接受复核的输入。

只读状态检查：

~~~bash
bash qwen_edit_pano/scripts/complete_functional_pano_world_v10.sh status \
  qwen_edit_pano/outputs/functional_pano_v10_dev001
~~~

最终入口为 functional_pano_v10_dev001_report/index.html。包含局部 RGB、XZ 图、方向投影、静态/交互 3D、2:1 ERP 状态投影、组合与关系残差。ERP 不是生成的隐藏区域照片。

每个场景的 completion/initial_world 保存复核前 G_full、audit 和 review_image；completion/world_01 保存最终 G_full.json、final_audit.json、scm_trace.json。三份最终文件的哈希写入 summary.json。推理与报告在同一进程/写入节点中执行，报告完整后才提交。

若批次部分失败，已导出状态与已接受检查点保留，最终报告目录暂不提交，修正问题后用 resume。需要先查看部分成功场景，可单独使用 report MODEL_ROOT 一个新的临时报告目录；它是不可覆盖的快照。

**机制验证与边界。**

~~~bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_v10_test_mpl \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python -m unittest \
  qwen_edit_pano.world_pipeline.completion.test_functional_pano_v10 \
  qwen_edit_pano.world_pipeline.completion.test_functional_pano_v6 -q
~~~

测试使用合成响应，包含真实 CPU 预览/ERP/3D 渲染、几何机制、冻结和失败恢复；不加载模型。它们证明所测逻辑与接口，不能证明 Qwen 选择的隐藏世界必然合理。

开发时可在新 prepare/run 中加 --functional-override FILE。文件为 {场景ID: 完整六字段F}；原观测不变，C/X 重新执行。它是绑定输入的模型内部 F 替换，用于检验机制，不是恢复了真实世界 U 的个体反事实。普通运行不要使用它。

论文机制与官方源码依据见 research/audits/functional_pano_v6_causal_code_study_20261116/REPORT.md 和 source_manifest.json。主要借鉴 SD-SCM 的显式机制、Human-Centric/HSM 的实例组合与局部结构、Function2Scene 的实际状态反馈；没有引入其训练库、完整房间前提或多轮生成框架。

先看固定九例的功能相容性、具体实例重复、组内配套、布局拥挤与关系残差，再决定是否扩大到 heldout。新增物体数仅作描述，不作为优化成功依据；不要只围绕一张图继续调规则。
