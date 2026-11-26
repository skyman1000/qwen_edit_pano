# CauPano v6.17 开放式 360° 状态补全

## 从局部证据提出更多物体

输入是一张局部室内 RGB、相机水平视场和可选的已观测三维框。Qwen 先从原图提取材质、建筑痕迹、可见物体等线索，结合观测框推断空间结构和当前环境可能承载的活动。v6.17 在生成初始布局后，额外把原图、可核对的线索和布局占用情况交给 Qwen，分别探索左侧、后方和右侧。初次提取没有线索且观测框为空时，允许用原图重新查找一次弱视觉证据。

新增阶段的活动名由模型自行提出。物体使用项目原有类别词表。模型可提出多组独立安排，也可提出由已有表面支撑的小物件。已猜测的物体可用于查重和找落点。每份新提案的证据仍需指回原图线索或已观测物体。每个方向可有多组可行方案，也可留空。

布局对候选组搜索多个方位和距离，优先考虑有实际内容、类别互补且不拥挤的组合。同类物体有不同摆放和用途时可以共存，例如一组有独立坐席的椅子。台面小物件记录具体支撑物，求解会检查支撑面、可见范围及与其他物体的接触。最后沿用 v6.16 的组级微调检查组间净空。

模型显式记录原图和观测如何影响空间解释，空间解释如何约束物体提案，以及哪些支撑或占用关系决定实际落位。这里是在固定原始证据下，对不可见状态作结构化溯因和预测。单张图无法识别唯一的真实布局或真实因果机制。 [Pearl 因果推断综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC2836213/)

## 论文与实现对应

- Holodeck 在正文和附录 A.4–A.5 中把资产选择与布局求解分开。官方的小物件实现对具体接纳物调用 AI2-THOR 的放置操作，并禁用地板回退。v6.17 借鉴这一分工，按具体三维框表面枚举可行放置，并导出实际支撑关系。当前状态仅有 AABB，接触判定使用包围框而非模拟器中的物体网格。 [论文及附录](https://arxiv.org/html/2312.09067) · [小物件放置实现](https://github.com/allenai/Holodeck/blob/main/ai2holodeck/generation/small_objects.py#L273-L310)
- LayoutVLM 正文 §4.2 逐组处理物体并利用当前占用情况，附录 A.1 说明如何对语义上相关的资产分组，A.2 在支撑关系中直接确定被支撑物体的高度。它的输入有已选资产和场地边界。本项目借鉴分组及支撑关系，由原始 RGB 另外推断缺失物体，以区域和局部可行性约束搜索。 [论文及附录](https://arxiv.org/html/2412.02193) · [布局求解器](https://github.com/sunfanyunn/LayoutVLM/blob/main/src/layoutvlm/grad_solver.py#L304-L373)
- DiffuScene §3.2 的补全在已知物体条件下生成缺失项。官方补全脚本从数据集取得部分框和房间条件，再调用已训练的扩散网络。本项目同样固定输入观测，使用原始 RGB 弥补观测稀疏，并支持在没有房间掩码时推断。 [论文 §3.2](https://openaccess.thecvf.com/content/CVPR2024/papers/Tang_DiffuScene_Denoising_Diffusion_Models_for_Generative_Indoor_Scene_Synthesis_CVPR_2024_paper.pdf) · [补全脚本](https://github.com/tangjiapeng/DiffuScene/blob/master/scripts/completion_rearrange.py#L333-L398)

## 成对验证

两批共 43 张真实局部图均已完成 CPU 回放。逐场校验了原图、相机、观测和旧 Qwen 回复，v6.16 原有的实例类别与数量均保留。回放只重新搜索以前未落位的候选。

| 31 张图，11 栋建筑 | v6.16 | v6.17 CPU 回放 |
| --- | ---: | ---: |
| 新增物体 | 258 | 277 |
| 单图中位数 | 8 | 9 |
| 新增类别总数 | 25 | 25 |
| 左／后／右 | 90／66／102 | 97／70／110 |
| 三个方向均有补全的图 | 23 | 23 |
| 跨组低位净距小于 0.40 米的框对 | 11 | 11 |
| 涉及推断物体、三轴均穿透超过 2.5 厘米的框对 | 0 | 0 |

新增的 19 件来自 7 栋建筑的 8 张图。5 张空观测图从 27 件增至 28 件。另一批来自 6 栋独立建筑的 12 张空观测图，在冻结旧回答时仍是 74 件、16 类，左／后／右为 26／24／24。 [逐场数据](../../research/audits/functional_pano_v6_17_20261119/evidence.json) · [31 张图回放](../outputs/functional_pano_v6_17_replay31_20261119_001_report/index.html) · [12 张图回放](../outputs/functional_pano_v6_17_replay12_20261119_001_report/index.html)

31 张图中有 10 张具备相同视点的参考对象。已有匹配协议下，两版的同类 3D IoU ≥0.10 均为 0，成对中心距离中位数从 4.14 米变为 4.35 米。增加物体数量后，仍有绝对位置误差。另有 6 个自动化测试通过，其中端到端模拟验证了三个方向分别收到原始 RGB、组提案可进入布局、同一个支撑面上的重复提案会被过滤、支撑关系随状态导出，以及续跑复用已提交结果。

## 12 张图的正式 GPU 结果

12 张全部导出。Qwen3-VL 三方向共 36 个正式回复均为 `{"groups":[],"details":[]}`。唯一缺乏原视觉线索的图做了第二次视觉检查，回复仍没有线索。逐场比较，v6.16 与 v6.17 的完整物体记录相同，`objects_aabb.json` 逐字节相同。这次没有新增组和小物件进入验证，换摆放约束无法解决该批的问题。 [正式画廊](../outputs/functional_pano_v6_17_validation12_20261119_001_report/index.html) · [正式逐场核验](../../research/audits/functional_pano_v6_17_20261119/formal_v6_17_rgb_only.json)

该批为仅 RGB 的补全验证。准备时生成了空的 `G_obs.json`，字段 `observer` 为 `empty_supplied_local_inventory`。补全调用了 Qwen3-VL 读图。可见物体的 Qwen3-VL 二维检测和 WildDet3D 三维观察是前置阶段，这批均未执行。画廊将已观测对象画为蓝色。使用真实观测状态的 v6.17 样本仍有蓝框。 [同版本蓝框样本](../outputs/functional_pano_v6_17_replay31_20261119_001_report/gallery/X7HyMhZNoso_2bb4931911e4412cb51f6437a82c5b6c/index.html)

## 同一批图片跑完整观测链

已准备 12 张原图和相同相机视场的观察批次。调用现有观察器依次启动 Qwen3-VL 二维识别和 WildDet3D，再从已提交的 `G_obs` 生成新的 v6.17 世界。观测失败时查看对应的 `observer2d.log` 或 `observer3d.log`。观测与图片、相机、实例身份一致时才会进入补全。

```bash
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/run_observed_functional_pano_v6_17.sh \
  qwen_edit_pano/outputs/functional_pano_v6_17_observation12_20261119_001 \
  qwen_edit_pano/outputs/functional_pano_v6_17_observed_validation12_20261119_001
```

中断后可用同一命令续跑。脚本核对已有补全目录是否从指定观察批次准备。在已分配的 Slurm GPU 作业内可省略节点变量。若要单独测量区域提案的影响，可在同一批新观测上单独运行 v6.16，再由 v6.17 的 `--reuse-v6-16` 读取它。

完整运行的 `functional_world_program`（功能溯因）接收原图和 `B.observed`，包含观测类别、三维中心、AABB 完整尺寸和二维框。全景候选阶段同样接收原图，并在 `LOCAL_EVIDENCE` 中获得与相机所在区域相关的观测和视觉线索。布局阶段还使用冻结的观测三维框处理占用和重复。如果某张图经前置观察后没有检出实例，其 `G_obs` 可以为空，仍会用原图做补全。

## 仅 RGB 的补全入口

在 DIT360 根目录运行。下方 12 张样本已完成。命令可核对已有结果并恢复未提交场景。此批绑定了 v6.16 的空观测和补全阶段 Qwen 回答。

```bash
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_17.sh resume \
  qwen_edit_pano/outputs/functional_pano_v6_17_validation12_20261119_001
```

把 `GPUX` 换成分配节点。已在 Slurm GPU 作业内时可省略环境变量。单图从 `prepare RUN --image RGB --hfov DEGREES` 开始，按需加 `--observed G_obs.json`。多图可用 `prepare RUN --rgb-list INPUTS.json`。已有 v6.16 批次可用 `prepare NEW_RUN --observations-from V616_RUN --reuse-v6-16`，然后用 `resume NEW_RUN` 进行正式补全，或在另一个目录用 `replay NEW_RUN` 验证冻结旧回答时的布局变化。

每场输出在 `scenes/<id>/completion/world_01/`。下游读取 `objects_aabb.json` 获取类别 ID、名称、相机坐标系下的三维中心及 AABB 完整边长，单位均为米。`G_full.json` 还包含组与推断溯源，`final_audit.json` 记录区域和布局检查，`scm_trace.json` 记录候选及来源。
