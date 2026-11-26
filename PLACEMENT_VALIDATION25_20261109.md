# 固定方法的25张新输入验证

本文由 AI 整理，程序检查与研究判断不一定全部正确，需要结合实跑结果核查。本入口用于验证当前方法，不修改因果主干、对象提议、类别投影或坐标接口。

## 固定什么，验证什么

补全方法固定为 `placement_program_world`，以 `placement_program_world_completion_20261109_125813_Nz7xE2` 绑定的源码和本地 Qwen 检查点为准。每张图只生成一份世界状态，不训练、不调用 API，也不重复采样到成功。

完整流程为：新局部 RGB → 原 Qwen 2D 观察器 → 原 WildDet3D → 合格的 G_obs（允许空集合）→ 固定方法补全 → 原图/局部观测/补全可视化与统计。

采用现有 `observer_inputs.jsonl` 的验证集局部 RGB，只读取输入 ID、split、路径、相机视场角、哈希和图像像素。目录名含 gt 不表示读取了隐藏状态；本入口不读取 gt_manifest、全景 GT 对象或已生成世界的质量分数来选样。

选样规则预先固定：排除现有输出套件登记过的图像 ID，并排除与旧输入像素相同的图；对剩余验证图按房屋均衡轮转，各房屋内按固定种子和 ID 的哈希排序，选25张。数据选样的确定性排序不是世界采样。选完后写入固定清单并绑定局部图像像素、相机参数和源码，运行时不重新挑图。

这批来自同四栋房屋的新全景实例，不能作为跨房屋泛化证据。用途、家具丰富度和观测稀疏度没有依据图像内容预先筛选，需运行后统计，不保证每类都有固定配额。

## 运行

在项目根目录执行：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
bash qwen_edit_pano/scripts/validate_placement_world25.sh run
```

默认 GPU3/debug；指定节点：

```bash
CAUPANO_SRUN_NODE=GPU2 bash qwen_edit_pano/scripts/validate_placement_world25.sh run
```

脚本使用现有 qwen3vl 与 wilddet3d 两个 Python 环境，按阶段申请 GPU；已有 GPU allocation 内直接执行，不再嵌套申请。可用 `CAUPANO_SRUN_PARTITION` 和 `CAUPANO_VALIDATION_TIME_LIMIT` 设置分区和每阶段时限。

仅准备输入与初始页面，不调用模型：

```bash
bash qwen_edit_pano/scripts/validate_placement_world25.sh prepare
```

续跑必须提供原验证根目录，不是其中的 worlds 子目录：

```bash
bash qwen_edit_pano/scripts/validate_placement_world25.sh resume ROOT
```

只重做统计与可视化：

```bash
bash qwen_edit_pano/scripts/validate_placement_world25.sh report ROOT
```

`ROOT` 替换为脚本打印的实际目录。默认每次 run 创建独立目录，旧实验不覆盖；resume 复用阶段记录及场景 summary，失败不会被自动反复调用直到成功。

## 失败与续跑

- 25张始终保留在总报告中，失败不换图。
- 2D 阶段部分样本失败，3D 阶段按每个样本的依赖继续；能完成观测的样本仍进入补全。
- 观测对象为空是合法输入，不能据此判定观测准确，也不能要求必须出现蓝色物体。
- 观测未完成与观测失败分别显示。全部观测失败时不创建假 G_full，仍输出25张的失败报告。
- 合格输入以原字节复制，并绑定原观测哈希；before 只含冻结观测，after 才含新增物体。
- 观测阶段完成后才冻结合格子集。若准备合格子集时进程中断，未提交且没有生成结果的临时目录会移入 `incomplete_staging/` 保存，再重新准备；已存在补全结果时不会擅自归档或删除。
- 已冻结观测、已选图像、方法源码或检查点配置发生不一致时拒绝续跑，避免混合版本。

退出码：0 表示预定输入全部导出、仍需人工评价；1 表示补全/报告未完成；3 表示合格子集已结束，但原预定输入包含上游观测失败。调度器等异常退出码会保留，不能把所有非零码都解释成 GPU 崩溃。

## 可视化和评价

打开脚本最后打印的 `ROOT/index.html`。包含所有原图、每阶段状态、数量与坐标接口统计，并链接到合格样本的局部观测/补全同尺度对比。

每个合格样本保留原 RGB、平面图、局部与六向投影、交互3D和2:1 ERP状态框投影。蓝色为观测、橙色为表内新增，标签含编号、类别ID及名称。ERP不是生成的全景RGB。

自动检查包括原观测完全保留、表内类别ID、声明新增数量、视野外框的数值检查；用途是否合理、物体组合、类别语义、尺寸与空间层次需单独检查。表内ID合法不表示分类语义必然正确，框级通过不等于真实物理成立。

`manual_review.json` 给每个预定样本保留 observation_quality、semantic_plausibility、size_height_plausibility、spatial_layout_plausibility、overall 和 notes。评分可填 `pass`、`fail`、`uncertain`，未评分保持 null，不计通过。填写后执行 report 更新汇总。

`evaluation_results.json` 同时记录：25张的端到端导出率、合格观测条件下的导出率、空观测数量、新增数量、坐标表达式模式和人工总体评分。没有设置物体数量或后方覆盖配额。报告不会根据导出成功自动批准全量生成。

固定这批输入完成一次验证后，依据重复出现的错误类型决定：分批扩大、只修具体几何/类别问题，或重新讨论功能机制。不要根据同一张图的视觉偏好重新选图、改配置再称为独立验证。

## 新增文件与验证边界

- `world_pipeline/completion/evaluate_placement_world.py`：选样、绑定、合格子集、报告及人工评价。
- `scripts/validate_placement_world25.sh`：分阶段 GPU 调度、CPU 报告与退出码。
- `world_pipeline/completion/test_evaluate_placement_world.py`：CPU 协议、受控观测/回复、真实渲染和调度错误验证。

离线测试中的重绑定观测和受控回复只是输运测试夹具，不能解释为这25张图的新识别或生成结果。实际模型推理由用户运行上述 bash。

本次最终核验：12项CPU测试全部通过；正式bash的25图prepare通过，未启动GPU/API推理。固定计划位于 `data/placement_validation25_20261109_001/`，四栋房屋分别7、6、6、6张，25张图像像素各不相同，排除16个旧登记ID后可选166张。148个方法/观察器/入口源码绑定已核验，核验窗口内旧结果1058个文件无变化。完整记录见仓库根目录 `research/audits/placement_validation25_20261109_001/validation.json`。以上检查不证明实际生成质量已经通过。
