# 功能机制与共享实例补全 v7

目标：单张局部 RGB 与冻结的 WildDet3D 观测 → 一个合理、较完整的周围 360° 三维对象世界。只生成一个世界；不训练、不拟合概率、不接 adapter。位置尺寸为近似假设，不要求完整房间或已知地面。

## 实现变化

- F：原图线索、活动、对象角色及关系意图。观测证据只能引用 O，图像中未被 O 提取的线索可以文字记录。假设与事实分开；活动不是新增资格清单。
- C：一次联合提出完整功能组合。组成员引用已有 O 或新实例，同一物体可以服务多个活动；新增对象的主角色由程序注册，不必在列表中重复定义。新类直接从训练类别表选择，具体子型保留在 description。
- X：组合锚点与组内偏移提供粗布局；on_top、offset、near、facing 真正进入计算。支撑/offset 依赖按拓扑解析；组间 near 平移该组新增部分及其支撑子树，组内 near 调整相应新增根；facing 更新 yaw 和 AABB。
- 一次复核发生在初始坐标编译之后，输入带观测 ID 的原 RGB、假设布局图、实际 XYZ 和关系残差。可修新物体、补充内容或明确同实例合并。全量复核配置不能悄悄丢失初始新实例。
- 最后统一编译和检查。类别、引用和冻结契约严格执行；框重叠、未知地面、近似关系残差是诊断，不按配额删物。不为每个对象强制预测支撑父节点。

正常补全为三次 Qwen 调用（F、C、实际世界复核），模式为固定 greedy。格式错误只修复同一阶段，不另采样世界；截断不作为完整响应接受。与 v6 不同，本版完整重新生成 F/C，不恢复旧样例配置。

当前构造的是条件补全机制 F → C → X。功能为溯因假设，不宣称已经识别真实世界因果结构。复核是推断算法的有限反馈，不是真实世界的因果回路。

## 文件

- `world_pipeline/completion/functional_pano_world_v7.py`：准备、调用、检查点、断点续跑、机制记录。
- `functional_pano_contracts_v7.py`：功能与共享实例接口、关系与近似布局计算。
- `functional_pano_visual_v7.py`：复核输入图及功能/实例/关系测量页。
- `functional_pano_reporting_v7.py`：同进程生成与原子报告，逐字节复制已导出的世界状态。
- `scripts/complete_functional_pano_world_v7.sh`：用户入口。
- `configs/functional_pano_v7_diagnostic.json`：预先指定九例开发、十二例建筑不重叠的留出集合。

新文件独立于旧版本，旧代码和结果仍受原哈希绑定。准备新运行后不要再修改该运行绑定的代码。

## 先运行九例开发集

将 GPUX 改为你选的节点。输出路径必须不存在；已运行过时用 resume 或另取新目录。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7.sh run \
  qwen_edit_pano/outputs/functional_pano_v7_dev001 \
  qwen_edit_pano/outputs/functional_pano_v7_dev001_report \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001 \
  --scene-plan qwen_edit_pano/configs/functional_pano_v7_diagnostic.json \
  --subset dev
```

节点无默认值。已有 Slurm allocation 时直接在分配节点执行，不另发 srun；否则使用 `srun --input=none --nodelist=$CAUPANO_SRUN_NODE`。可配置 `CAUPANO_SRUN_PARTITION`、`CAUPANO_SRUN_TIME`、`CAUPANO_QWEN_PYTHON`。旧观察提取结果被逐字节复用，不重新启动 WildDet3D。

每张图独立生成，不会读取同建筑其他视角作为模型观测。样本选择仅依据已有观测类别/数量覆盖，包含 O 为空的弱观测；未根据 v7 生成结果筛选。

完成后查看：

```
qwen_edit_pano/outputs/functional_pano_v7_dev001_report/index.html
```

各样本 gallery 内有局部图、XZ、静态/交互 3D、ERP 对象投影与 `scm_explanation.html`。解释页展示实际组成员、存在理由、身份合并、关系意图和测量残差。

## 检查与续跑

```bash
# CPU：当前状态、失败原因；不加载 Qwen
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7.sh status \
  qwen_edit_pano/outputs/functional_pano_v7_dev001

# GPU：已完成样本和已接受阶段不重算；失败阶段重试
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7.sh resume \
  qwen_edit_pano/outputs/functional_pano_v7_dev001 \
  qwen_edit_pano/outputs/functional_pano_v7_dev001_report

# CPU：只重建可视化，模型输出不变
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7.sh report \
  qwen_edit_pano/outputs/functional_pano_v7_dev001 \
  qwen_edit_pano/outputs/functional_pano_v7_dev001_report
```

整个报告在模型生成进程内、同一 Slurm 节点写完后原子提交，避免跨节点立刻扫描新目录而误报 not_run。若部分样本失败，模型检查点保留，最终报告路径不被失败快照占用。需要先看部分成功结果时，CPU report 使用一个单独的新目录（如 `_partial_report001`）；该部分报告是不可变快照，继续续跑仍使用原最终报告目录。

日志：运行根目录 `generate_and_report.log`；每例 `scenes/ID/completion/error.txt`、`last_failure.json`；阶段输入、原始响应、生成结束信息与已接受值在 `completion/calls/`。已导出数是工程状态，不是语义通过率。

可单独先用 `prepare MODEL_ROOT --observations-from ... [选择参数]` 做 CPU 准备，再 `check MODEL_ROOT`；随后 `resume MODEL_ROOT REPORT_ROOT` 推理。

## 冻结方案后的十二例留出验证

```bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7.sh run \
  qwen_edit_pano/outputs/functional_pano_v7_heldout001 \
  qwen_edit_pano/outputs/functional_pano_v7_heldout001_report \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001 \
  --scene-plan qwen_edit_pano/configs/functional_pano_v7_diagnostic.json \
  --subset heldout
```

开发集来自 2azQ1b91cZZ、EU6Fwq7SyZv、QUCTc6BB5sX；留出集来自另外四建筑。先完成开发组整体检查，冻结版本后跑留出组，不能看一例就增加新禁令。也可用重复的 `--scene ID` 自选样本，与 `--scene-plan` 二选一。不传选择参数将使用来源全部计划样本，首次不推荐直接这样做。

## 模型内功能节点替换（可选）

在新的运行目录准备时传 `--functional-override FILE.json`，文件格式为 `{scene_id: 完整F对象}`。F 的完整格式与正常 `scm_trace.json` 内 `values.F` 相同。对应场景跳过 F 生成，以替换值重新生成 C 和复核/布局；其他场景照常溯因。覆盖文件与观测一起绑定，不能在续跑时偷偷更改。

这用于兼容原观测的机制测试，不是已有真实世界的已验证反事实；每张图仍只有一个最终输出。不是更改 F 说明文字却复用旧 C。

## 关系约定与已知边界

- 所有坐标保持 `local_view_x_right_y_image_up_z_forward_metres`；group offset 是相机轴方向，object offset 经组 yaw 旋转；尺寸是完整 intrinsic W/H/D，最终 AABB 随 yaw 更新。
- on_top 的 offset_xz 和 offset 关系的 offset_m 使用相机轴方向。near 是水平中心距离区间，不是物体表面间隔。
- 明确支撑关系优先于相互冲突的 near 范围。冲突保留在 `unresolved_movable_relations`，不移动观测、缩小对象或删除对象来伪造成功。
- 框顶和框内足迹仅为粗近似。复杂椅面、架板、墙面、真实重力和地面没有得到认证。
- `relation_measurements` 与 `intended_relations` 分开导出。关系近似满足不等于物理认证；缺少关系也不代表语义完整。
- 无训练、无概率校准和多世界选择；未接全景生成 adapter。ERP 是状态投影，不能当作生成的真实 RGB 全景。

## 依据

组合/共享实例借鉴 Activity-centric、Human-Centric 与 HSM；机制依赖与节点替换借鉴 SD-SCM；粗位姿与关系并用借鉴 LayoutVLM、HOG-Layout、Holodeck；实际状态检查借鉴 Diorama、FirePlace、Function2Scene。这些是适应本任务前提的简化，不是论文算法的完整复现，也没有自动获得论文中的性能结论。详细原文定位见 `research/caupano_causal_layout_research_20261115.md`。

真实 Qwen 的语义质量仍需用户运行九例及留出集验证。CPU 测试验证协议、几何执行、冻结、续跑和导出，不等价于证明模型能恢复真实隐藏物体。
