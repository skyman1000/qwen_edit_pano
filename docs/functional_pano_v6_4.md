# CauPano v6.4 局部 RGB 到 360° 对象状态

v6.4 接受一张透视 RGB 和与其配准的估计观测 `G_obs`，输出一个在原相机坐标中表示的 360° 对象世界。可从历史批次只复制观测，也可传入一张单图和可选的 `G_obs.json`。单图省略 `--observed` 时，O 为空，模型直接用原图溯因。需要从新图估计 O 时，先走项目已有的 Qwen 2D 和 WildDet3D 观测流程。

## 执行

用已核对的 21 个视角从头预测 F、配置和复核。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
old=qwen_edit_pano/outputs/functional_pano_v6_3_1_validation21_20261118_001
run=qwen_edit_pano/outputs/functional_pano_v6_4_validation21_20261118_001

# 仅为新目录准备冻结观测，已有 run 时直接 check 或 resume。
bash qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh prepare "$run" --observations-from "$old"
bash qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh check "$run"
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh resume "$run"
```

把 `GPUX` 换成你选择的节点。已有 Slurm 分配时，`resume` 在该分配内执行。执行中断或个别场景失败时用同一命令续跑。已提交的场景保持哈希，已通过的 F/C 接续原请求，未通过的阶段重新生成。部分失败批仍写 `results.json` 和独立画廊，退出码为 1。`status` 在 CPU 上报告当前状态。初始候选及几何问题保存在 `completion/initial_world/`，复核失败的场景保留 `error.txt`、`last_failure.json` 以及逐次 `calls/`。

若先检查历史两个失败场景，可以在 `prepare` 中多次传 `--scene`，并用不同的新目录。

```bash
probe=qwen_edit_pano/outputs/functional_pano_v6_4_two_scene_001
bash qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh prepare "$probe" --observations-from "$old" \
  --scene 2azQ1b91cZZ_836e4c8c66a445559938e556fbf2dcba \
  --scene Z6MFQCViBuw_bc4ec1f735f3446aa4b56165d9508b45
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh resume "$probe"
```

单图入口的居中针孔相机以给定水平 FOV 和图像宽高计算视锥。提供 `--observed` 时，图像、视角、坐标和观测文件应来自同一透视裁剪，观测必须使用项目的 Matterport 类别映射并带 `scene_gt_used=false`。

```bash
single=qwen_edit_pano/outputs/functional_pano_v6_4_single_001
bash qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh prepare "$single" \
  --image /path/to/local_rgb.png --hfov 90 --observed /path/to/G_obs.json
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh resume "$single"
```

默认使用现有 `qwen3vl` Python 和已缓存的模型。`CAUPANO_QWEN_PYTHON` 可指定另一 Python，`prepare --model` 可指定现有的本地模型快照。解码模式在 `prepare` 时固定。`auto` 在环境装有 XGrammar 时为 C/R 启用 JSON Schema 的 token 约束，否则走当前离线环境支持的 `json` 模式。`json` 在解码后严格检查封闭类别表和其余字段，并提供一次明确的纠错请求。`--decoder xgrammar` 可显式选择 token 约束，需要环境已有该包。两种模式都运行相同的身份、依赖和几何校验。

## 模型与布局

- F 根据原 RGB、O 和相机条件溯因出一个相容空间用途假设。C 根据 F 提议实例、功能成员关系、位置与对原视图可见性的声明。X 执行独立相机方位或 XYZ 根、物理对象偏移和 AABB 顶面近似。物理放置依赖为无环图，`near`、`behind`、`left_of` 等关系用实际框面距离复核，不纳入单向物理定位依赖。因果声明限于人工指定机制的依赖与模型内操作。
- XZ 提案图显式显示相机前后左右、horizontal FOV 及已登记对象。新增可以有负 Z，也可以来自原图有据可指的遗漏或遮挡假设。遮挡诊断只用现有 2D 框和单目估计 AABB 检查投影重合及深度次序，记录为可能遮挡。仅有视锥相交时记录待核实。相机图的空白、AABB 顶面和重叠均为有限几何代理。
- 程序可在 0.45 米半径内搜索少量已声明位置关系或视锥边缘的平移修正。移动独立推断根时，其依赖子树同步移动，冻结 O、类别、尺寸和子物体偏移。已同址冲突和相机入框交给显式复核，避免把重复实例机械挪开冒充新物。复核按稳定 ID 提交事务，空 `edits` 保持同一配置。已声明的矛盾几何保留在暂存区，无法通过复核时该场景仍为失败。未充分确认的 AABB 重叠保留为诊断。
- 活动组借用人本布局和显式关系的组织思路。已知状态与未知补全分别处理，类似对象条件补全和可见性掩码的做法。局部约束反馈借鉴 LayoutVLM 的位置与意图双表示、Function2Scene 的可测量布局反馈。来源详见前次本地报告。 [DiffuScene 公开补全循环](https://raw.githubusercontent.com/tangjiapeng/DiffuScene/master/scene_synthesis/networks/diffusion_ddpm.py#L436) · [Seen2Scene](https://arxiv.org/html/2603.28548v1) · [LayoutVLM](https://arxiv.org/html/2412.02193) · [Function2Scene](https://arxiv.org/html/2605.30819v1)

## 输出与核查

点击 `RUN/index.html` 进入画廊，或直接读取 `RUN/scenes/<scene>/completion/world_01/`。

| 文件 | 内容 |
|---|---|
| `objects_aabb.json` | 每实例 `id`、`category_id`、`name`、`center_local_m`、`size_aabb_local_m`、`origin`，以及相机和单位信息。X 右、Y 图像上、Z 前。尺寸为完整相机轴 AABB 边长。 |
| `G_full.json` | 逐字段冻结的原观测及新增世界状态。只预测训练白名单中的新增类别，泛类和未知 O 保留。 |
| `scm_trace.json` | F、提案、复核事务、真实阶段依赖和输入摘要。 |
| `final_audit.json` | 逐对象可见性、相机/框冲突、声明关系、有限位移及待核实项目。 |

画廊包含原图、XZ、六个方向、交互 3D 和 ERP 状态投影。`complete_needs_review` 表示有限的接口与几何代理验收，实际场景语义、空间物理和隐藏对象真实性仍需评估。照片级全景由另一渲染任务生成。

```bash
MPLCONFIGDIR=/tmp/caupano_v6_4_mpl python -m unittest \
  qwen_edit_pano.world_pipeline.completion.test_functional_pano_v6_4
```

测试用 CPU 模拟后端跑常规入口与续跑，另在本地历史目录存在时重放两个真实错误。额外的真实 Qwen、XGrammar 解码耗时和留出建筑上的布局质量由正式运行验证。
