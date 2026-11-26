**v11：面向隐藏全景状态的功能补全与单一相机坐标布局**

目标保持为：一张局部室内 RGB 和固定估计观测 O，推断一个与其相容、合理且较完整的周围 360° 对象世界。类别来自项目固定训练表。不训练、不估计概率、不采样多个世界，不强制房间壳或完整支撑树，不按数量/方向配额补物。当前只可视化对象世界，没有连接 RGB 全景 adapter。

本版重新从观测开始；不复用 v10/v10.1 的 F、配置、布局或复核，不改写旧版本代码与结果。

**为什么改：真实结果暴露了两条根因。**

一例中柜子中心约为 [-2.1763,-0.1545,2.696]，这个坐标被同时填入组偏移和成员偏移；加上观测锚点，得到约 [-6.5289,-0.4635,8.088]。程序执行了输入，却把模型混淆的绝对/相对坐标叠加了三次。另一些新增书、烛台、抱枕复述观测物体并使用观测中心或零偏移；正常复核还可能保留重合。界面与推理任务的混淆比简单增加间隔更关键。

因此，保留 v6 的完整周围世界目标和三次常规调用，取消组的几何坐标。功能组合只表达角色和实例引用，实际移动由具体物体关系承担。

1. F：原 RGB + 固定 O → 一份空间功能组织。沿用六个顶层字段，视觉证据与未见假设分开。
2. C：只用 F/O 文本状态联合推断完整隐藏配置，不再再次把原 RGB 当成检测任务。已观测实例通过 obs_ID 引用，新增实例按行由程序赋 ID。
3. X：主实例的相机方位/真实中心距离与 bottom_y 决定坐标；桌上和旁边关系由程序计算。编译后的一次复核看实际 XYZ/XZ 图，返回明确操作，再统一编译与检查。

这是一套人工构建的条件结构机制 F→C→X。F 从原图溯因选择，不意味着 RGB 是功能的现实原因。C 的一次预览与复核属于其内部执行，最终 X 从最终 C 计算。没有已识别真实因果图或真实世界反事实的宣称。

**布局约定。**

- 组没有 anchor_ref、offset_m 或 yaw；不存在 O+组偏移+成员偏移的变换链。
- 主家具：polar 的 azimuth_deg 是相机方位，distance_m 是水平中心距离；X=r sin(a)，Z=r cos(a)。bottom_y_m 是 camera image-up Y 上的框底面，中心 Y=bottom+height/2，不是已知地面。
- 配套物体：on_top 引用物理父实例并给出 camera XZ 偏移，底面按父框顶面计算。
- 家具邻接：beside 给出相机轴方向、表面 gap 与另一水平轴 shift，程序按声明 yaw 的粗框尺寸计算位置，并对齐框底。最终 facing 可能改变 AABB 投影，最终检查会如实报告；不认证真实碰撞/地面。
- yaw 始终是相机朝向，不随功能组改变。facing_ref 可请求朝向具体实例。
- 仅在明确同父 on_top 的新增物品使用完全相同偏移时，执行一次局部矩形接触点排布；保留先前不同的偏移，记录 requested/used 变化。放不下不删物、不缩物，保留未解决提示。这是几何处理，不算作因果推理本身的提升。

对象行自动有 n0,n1,... 局部引用，组行有 g0,g1,...；模型不再输出 key/id，从而避免把 candlestick 等类别名当成多实例共用 ID。程序导出稳定 hidden_*/grp_*。复核增加的行使用 a0/ag0 前缀，旧实例必须引用稳定 ID，避免引用命名空间混淆。

复核采用明确 place/orient/resize/regroup/alias 操作。保持不变就不发操作；null placement 不代表删除。只有明确同一物理身份的 alias 才合并；相同类别、功能或邻近不自动合并。

常规 JSON 失败时最多一次字段编辑修复，返回 {edits:[{path:[...],value:...}]}。编辑作用于原草稿并重新完整验证，避免要求模型原样重复整个错误回答。没有自动补零、任意猜 ID、默默丢弃错误记录或截断回复变成空世界的回退。

**源码绑定。** 使用 AST 遍历入口实际导入的本地模块（包括函数内导入）及固定资源，替代扫描整个 world_pipeline。当前绑定不包括未导入的 native_gt_region 文件；其他项目修改这些文件不会再阻止本运行，实际依赖、类别表及冻结输入改变仍会阻止续跑。

**新建运行与执行。**

第一次从头新建可使用下面命令；MODEL_ROOT 和 REPORT_ROOT 必须是新路径：

~~~bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11.sh run \
  qwen_edit_pano/outputs/functional_pano_v11_new_run \
  qwen_edit_pano/outputs/functional_pano_v11_new_run_report \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001 \
  --scene-plan qwen_edit_pano/configs/functional_pano_v7_diagnostic.json --subset dev
~~~

若目录已经 CPU prepare，或实际推理中断，使用 resume，不要再对同名目录 run/repair：

~~~bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11.sh resume \
  qwen_edit_pano/outputs/functional_pano_v11_dev_20261117_001 \
  qwen_edit_pano/outputs/functional_pano_v11_dev_20261117_001_report
~~~

GPUX 由你指定；脚本使用 srun --input=none。prepare/check/status/report 为 CPU，不初始化 Qwen。只有 generate/resume/run 才会在缺失阶段加载模型。所有视角独立，不共享其他视角观测。

结果位于 REPORT_ROOT/index.html，包含原 RGB、XZ、方向投影、交互 3D、2:1 ERP 状态投影和功能/实例/关系说明。每个场景 completion/initial_world 保留复核前状态与图；completion/world_01 保留最终三份 JSON 及摘要哈希。ERP 未生成隐藏区域照片。

批次失败时已接受阶段和已导出状态仍保留。status MODEL_ROOT 可查看场景结果；report MODEL_ROOT 一个新的临时报告目录可查看部分完成快照，勿占用最终报告目录。

**验证与效果边界。**

~~~bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_v11_test_mpl \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python -m unittest \
  qwen_edit_pano.world_pipeline.completion.test_functional_pano_v11 -q
~~~

测试覆盖真实距离、相机参考不受无关观测坐标干扰、父对象尺寸/位置干预、支撑与旁边关系、局部同点排布、稳定行 ID、观测冻结、字段编辑、恢复、依赖范围以及真实 CPU ERP/3D 渲染。它们验证程序，不证明新模型输出必然比 v6 更合理。

可用 --functional-override 一个以场景 ID 为键的六字段 F 文件，在新的 prepare 中检查功能条件如何影响 C。该机制检查不等于真实世界因果效应识别。评估先用固定九例，关注完整组织、具体实例重复、空间关系和尺度；不按物体更多评分。几何贡献与功能机制贡献分开记录，不再只围绕一张图调规则。

相关机制依据：SD-SCM https://aclanthology.org/2025.emnlp-main.107/ 的显式条件机制，Holodeck https://arxiv.org/html/2312.09067v2 的关系计算思想；不采用其概率估计、完整房间前提或资产库框架。完整前期文献核验位于 research/audits/functional_pano_v6_causal_code_study_20261116/。
