# 原生区域控制训练：Local＋完整GT对象＋固定扩图指令 → polished ERP

2026-11-16。新实验，不继承旧 World Encoder/Adapter 权重。用户自行执行全部GPU任务；助手完成CPU准备、可视化和代码检查。

## 固定契约

- 7390 train /923 val，保留原建筑划分。Local固定原始face2，不要求观测标记，不按hidden筛选，不扣除Local视野。
- 数据来自`object_world_polished_v1`，复用已有Local reference和target posterior；不重建全部3D字段、不计算哈希、不下载。
- 每个实例通过house的C/O关系和官方TSV恢复具体名字。仍不明确的object/misc/decoration等不作强语义条件；不改变GT RGB，不把未提供的对象当成必须不存在。
- 输入对象为`id/name/center_local_m/size_aabb_local_m`。相机光心为原点，x右/y上/z前，单位米，尺寸为相机轴AABB完整边长。类别与尺寸不能代替三维位置。预测状态也必须转换成同一约定。
- 三维框独立射线投影得到64×128核心区域、环形padding后64×130。重叠保留。条件区域不是精确分割，不决定真实遮挡，不保留绝对米制尺度。
- polished目标按每行`target_alignment`校正一次；GT对象／实例代理已经在相机ERP约定下，不重复变换。

## 固定全景扩图指令

全部样本仅使用同一条原始任务指令：

```
Expand this photo into a complete 360-degree panorama. Keep the visible scene and naturally complete the surroundings.
```

不读取原始stitched、polished或局部场景caption，不拼接`Scene description`，也没有caption dropout。对象名称仍由状态提供并编码为实例条件，位置／尺寸仍生成空间支持；取消场景描述不等于取消对象语义。

原始Local＋固定任务的全局VL特征直接复用已有缓存，仅需新建对象子句特征和相应区域／loss权重。训练和未来预测状态推理采用相同固定任务说明。

## 模型、监督与精度

冻结Edit2511、epoch015全景LoRA0.5、VL、VAE；新control LoRA rank/alpha16，scale1，图像QKV/out和文字added QKV/out。冻结主干／全景BF16，control及Adam状态FP32。全景dropout关闭，control dropout0。

Local同时保留VL上下文及原生参考latent。实例特征用真实Local＋固定任务＋对象子句编码，只追加对象子句及必要尾tokens，不重复整段任务或视觉tokens。同名对象共享冻结编码计算，但保留独立实例分组与区域；单次VL批量最多4个不同名字。

区域只限制目标query直接读取实例文字的位置；保留图像全局交互，实例文字可读全图／Local，避免历史v2的区域图像硬隔离。与作者EliGen对称文字—区域mask有适配差异，不能称完整复现或保证严格局部影响。

训练预测velocity，`z_sigma=(1-sigma)*z0+sigma*noise`，目标`noise-z0`。只对核心目标ERP算loss，排除Local参考与复制padding列。

**Loss：flow＋0.25 equal-instance region**，不加binding/cube/yaw。region仅使用保留实例的已有`object_loss_valid`代理区域；GT实例图从不进入attention条件。泛类区域仍接受全局flow监督。

默认lr5e-5、warmup100后恒定、AdamW、grad clip1、effective batch8；双卡每卡batch1累积4次，之后仅同步control梯度。不是两组独立实验，不将双卡显存视为共享96GB。使用非重入checkpoint、CPU activation storage和分块SDPA；完整模型48GB可行性需用户GPU smoke验证。

## CPU产物与验证

- 数据：`qwen_edit_pano/data/native_gt_region_fixed_v1/{PLAN.json,samples.jsonl,PREPARED.json}`；新版本与此前caption清单分开保存。
- 已有字段对照：`research/audits/native_gt_region_caption_2026-11-16/visualization/index.html`，6 train＋6 val，逐实例RGB裁剪／名称／输入投影，目标RGB未修改；页面中的caption是历史说明，当前不作为训练输入。重新运行review会保存到独立fixed目录。
- 既有数据头检查已覆盖全部7390条原始reference和posterior；新版本复用相同来源，不代表对象子句特征已缓存。
- `test_training.py`包含真实tokenizer/processor的子句提取、同名独立实例、mask/region loss、CPU双进程梯度平均，以及生产模型加载函数／优化器恢复的小模型测试。
- `research/world_evaluation/check_native_gt_region_training.py`直接使用生产processor/context，在真实小型Qwen上检查冻结、双LoRA、checkpoint回算、CPU activation storage梯度和保存恢复。

CPU检查不认证20B CUDA显存、NCCL、真实VL语义质量、真实图像控制效果；没有替用户跑GPU。

## 用户执行

CPU准备已完成。需要重现时：

```bash
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -m qwen_edit_pano.world_pipeline.native_gt_region.data
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -m qwen_edit_pano.world_pipeline.native_gt_region.preflight
```

双卡提交，自己选择节点／qos：

```bash
sbatch --nodelist=GPUX --qos=normal qwen_edit_pano/world_pipeline/submit_native_gt_region.sh 2000
```

默认顺序：两条样本新对象缓存→双卡两步smoke→全量对象缓存→全量训练到2000步；失败即停止，不自动生成评估图。smoke和正式训练为独立目录，正式从零初始化。2000×8/7390≈2.17次数据曝光，不宣称是最优训练时长。

只做短GPU检查可提交`...submit_native_gt_region.sh 2 smoke`。缓存完成后直接训练可用`...submit_native_gt_region.sh 2000 train`。脚本无固定nodelist。

正式输出：`qwen_edit_pano/outputs/native_gt_region_fixed_v1/train/`。新进程默认每100步／末步保存control、Adam、配置、RNG和下一微批索引；已在运行的旧进程仍按其启动时500步间隔执行。重新提交同一命令自动找最新完整checkpoint；可提高目标步数继续，保持双卡和训练契约相同。中断最多回退到最近保存点。日志记录每步实际双卡样本、loss、梯度、显存、速度和ETA，不在GPU实测前用旧Adapter步速估时。

训练后至少对比no_state／step0／trained GT，固定任务指令、Local、seed及采样设置，同时展示GT和六面。类别出现、数量、角域位置、Local保持和照片质量分别评价，不能只看loss。

## 2026-11-17：500步后切换运行配置

新的运行选项为`--activation-storage cpu|gpu`、`--attention-chunk`、`--gradient-bucket-mib`和`--save-every`。有效batch仍为8、每卡batch1累积4次。物理batch2尚未实现，不能只改一个数字便认为区域样本已正确批处理。

当前H200作业79065可由用户执行以下两条命令安排切换；助手没有运行它们：

```bash
bash qwen_edit_pano/world_pipeline/watch_native_gt_500.sh
sbatch --dependency=afterany:79065 --nodelist=GPUX --qos=normal qwen_edit_pano/world_pipeline/submit_native_gt_fast.sh 2000
```

第一条只启动后台CPU监听，等待正式500步完整断点，然后写STOP。旧进程在当前步结束时再次保存退出，通常是501步。第二条是双卡GPU作业，Slurm等待79065结束后才分配资源；不要与旧进程同时操作同一输出目录。请选择H200节点，例如当前GPU4。无需scancel，也不用现在手动touch STOP而提前中断。

新作业从最新完整断点加载control、Adam、全局步数和相同样本序列；不重新训练前500步，不重跑语义／VAE缓存，不重新warmup。自动比较三组运行配置：

最新目标为**累计2000步**（包含此前约500步，不是再加2000步），约16000次样本曝光／2.17轮。目标步数不参与warmup后的恒定学习率计算，之后仍可从2000步继续。只修改文件默认值不会改变已提交作业的脚本和参数；等待中的旧6000步作业需用户取消并以2000重新提交，CPU500步监听和正在运行的旧任务可继续保留。

| 测速组 | 激活存储 | query分块 | 梯度通信 |
|---|---|---|---|
| cpu256 | CPU卸载 | 256 | 原逐参数同步 |
| gpu256 | 留GPU，保留checkpoint | 256 | 16MiB合并同步 |
| gpu1024 | 留GPU，保留checkpoint | 1024 | 16MiB合并同步 |

每组从同一断点做4步，首步预热、后三步计时，测速更新全部丢弃。比较双卡较慢方的步耗时及双卡峰值显存，选择实测最快且至少保留10GiB峰值余量的组，再**重新从原断点**正式续训。明确记录CUDA OOM的独立测速组会被排除；其它程序错误直接停止，不偷偷改变训练目标。短测速不等于全数据显存认证，不承诺某个固定倍数提速。

结果在`native_gt_region_fixed_v1/speed_probes/step<断点>_job<jobid>/SELECTION.json`，每组另有完整log和BENCHMARK.json；正式运行设置在训练目录的`RUNTIME_LATEST.json`／`runtime_history.jsonl`。历史CPU配置会在切换前存入`config_before_runtime_step*.json`，新config和checkpoint记录当前存储方式。数据、Loss、LR、有效batch、LoRA rank、世界坐标和种子策略发生变化仍拒绝作为同一实验续训。

CPU测试验证了合并通信与原双进程梯度一致、分块前后输出及QKV梯度一致、真实小Qwen的生产main循环保存／恢复Adam和采样序列，以及测速不写回正式权重、监听只在完整断点出现后发起停止。CPU用合成计时／CUDA元信息测试选择分支，不是GPU提速证据。完整GPU测速由用户运行。

## 2026-11-18：2000步验证生成

已确认正式`checkpoint-step002000/COMPLETE.json`与训练目录`COMPLETE.json`。
新入口`evaluate.py`使用本训练分支的`encode_entities`、`FullGTContext`及原生VL位置偏移，不调用旧World Adapter，也不沿用旧hidden-only对象筛选。

默认六张开发验证图，复用`native_hidden_context_val6_v3`记录的六份真实预测G_full；与当前pack的同ID完整GT配对。检查实际Local与官方face2像素一致，样本和建筑均不属于全景或本次控制训练集；不计算哈希，不重跑因果模型。

每张生成三路，相同Local、固定指令、CPU初始噪声、28步、CFG4、1024×2048：

- `no_state`：冻结Edit2511＋epoch015 Panorama0.5，control0、无对象token、原始attention。
- `gt_state`：同一基座＋control1，输入完整具体类别GT对象及框投影支持。
- `predicted_state`：同一control1，输入完整预测对象及同协议框投影支持，保留已观测对象，不使用completion_reason或caption。优先raw_category，泛类可由具体description补足；缺失几何与泛类剔除原因记录在协议。

两条状态路径均只在正CFG分支开启control及区域接口；负CFG固定control0、原生Local／负提示attention。GT原图、布局可视化、实例分割都不是生成器图像输入。实体缓存先由独立VL-only进程完成，退出后再加载生成pipeline；按设备余量选择全GPU或model CPU offload，不改变FP32 VAE精度。

执行（单GPU推理即可，未由助手提交）：

```bash
srun -p debug --nodelist=GPUX --qos=normal --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=192G --time=12:00:00 bash qwen_edit_pano/world_pipeline/run_native_gt_region_eval.sh
# 需要退出终端时，改用同一任务的提交脚本：
sbatch --nodelist=GPUX --qos=normal qwen_edit_pano/world_pipeline/submit_native_gt_region_eval.sh
```

生成18张图，已完成的图自动跳过，可用原命令恢复。输出`qwen_edit_pano/outputs/native_gt_region_eval2000_val6_v1/`：`input_preview.html`为CPU输入预览，`index.html`为生成对照，`quality_views/quality.html`包含统一六面重投影、front/back512及原始PNG。`METRICS.json`仅提供RGB误差和变化幅度，不能代替类别／位置正确性判断，尤其预测状态本身可能与真实场景不同。

CPU真实小型Qwen＋PEFT测试`test_evaluate.py`确认双LoRA加载、训练／推理相同区域attention输出逐值一致、负CFG关闭control和无状态路径等于纯全景原生结果。实际2000步control参数有限且非零、六图split检查见`research/audits/native_gt_region_eval_2026-11-18/CPU_CHECK.json`；不代表真实生成画质已通过。GT与预测都不好时先诊断生成接口／学习；GT好而预测不好时检查前置状态。判断训练本身贡献仍需同区域接口的未训练权重对照；三路比较不是这一项消融的替代。

## 2026-11-19：区域接口／学习权重／位置响应诊断

上轮GT状态和预测状态两组都使用当前`checkpoint-step002000`区域控制LoRA，未使用旧World Encoder/Adapter。实际生成分析见`research/audits/native_gt_region_results_2026-11-18/REPORT.md`。

新入口`diagnose.py`选择木屋EU6、楼梯QUCT、修复房oLB三张已有验证图，固定同一GT对象、Local、任务指令、噪声、28步、CFG4、Panorama0.5和负分支control0：

- `no_state`：原生全景基线，无对象token／区域接口，control0，复用原图。
- `gt_interface_only`：保留完整GT对象token和区域接口，control0，检验未训练区域接口本身的作用。
- `gt_control_05`：同一GT接口，当前2000步control权重scale0.5。
- `gt_control_1`：同一GT接口，当前2000步control权重scale1，复用原图。
- 木屋额外`pool_moved_control_1`：仅把台球桌中心绕相机向后移动90度，保留类别、ID、AABB完整尺寸、距离及其他90个对象。新的框完全位于相机后方，不覆盖Local视野。没有修改GT图来充当反事实目标。

总计13张生成，复用6张，只新生成7张；复用所有现有对象特征缓存，位置改变仅重算对应对象的投影mask。其它对象的投影逐值不变。训练权重、Loss、数据筛选和相机内AABB的处理策略均未改动。这是一次推理诊断，不是重新训练。

```bash
srun -p debug --nodelist=GPU3 --qos=normal --gres=gpu:1 --cpus-per-task=4 --mem=192G --time=02:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_gt_region_diagnose.sh
```

上轮生成实际在GPU3的NVIDIA L40完成，建议同类GPU复用对照，节点／qos可自行指定。按上次每图约4–5分钟加模型加载估算，新增7张约40–60分钟，不含排队。中断后原命令续跑、跳过完成图。

输出`qwen_edit_pano/outputs/native_gt_region_diagnose2000_v1/`：`input_preview.html`、`index.html`、`quality_views/quality.html`、`METRICS.json`及木屋`INTERVENTION.json`。移动状态没有对应真实GT RGB，因此不为该组计算与原GT的重建误差；主要检查台球桌是否从右方移到后方，及原位置是否仍残留。

`evaluate.py`新增按协议选择状态／LoRA强度及逐例组别，旧三路协议默认行为和18张记录保持兼容。CPU的5项测试覆盖真实tiny Qwen/PEFT在scale0、0.5、1时与训练processor一致、scale0仍保留区域接口、负分支control0、旧18张记录兼容、移动只改变一个对象的中心与对应投影，以及ERP后方跨接缝。CPU准备已完成，待用户执行7张真实生成。

## 2026-11-19：增加旧A10000对照并由用户授权提交

用户明确要求助手在补齐代码后提交GPU3作业，并在提交成功后结束，不监控或等待完成。本次授权限于该对照作业；其它GPU任务仍遵循用户手动执行的约定。

`legacy_compare.py`在相同三张图生成旧A10000 World Encoder/Adapter，使用原生ID编码、20/40/59层注入、双CFG同状态，**不加载当前区域控制LoRA**。旧版GT历史全量生成虽然已有同图，但seed不同，故不能直接复用本次对照。

每图展示`A10000_full_GT`（原输入）及`A10000_same_objects`（与新GT组同实例ID、类别ID、中心及尺寸的子集）：木屋92→91个、楼梯7→7个、修复房31→27个。楼梯状态相同，生成一次复用为两行，因此实际新增5张旧图。类别名称的表达方式和训练预算仍不同，这是旧10000步／新2000步实用比较，不能声称等预算架构消融。

`submit_native_region_comparison.sh`依次运行区域强度／台球桌移动诊断（新增7张）和旧A10000对比（新增5张），用独立进程释放模型，避免两套hook／LoRA混用。单卡GPU3、CPU4、RAM192G、4小时上限；已有完整结果跳过。所有组保持Local、显式CPU初始噪声、固定提示词、全景LoRA0.5、28步与CFG4，旧版保留其双分支状态注入协议。

```bash
sbatch --parsable --nodelist=GPU3 qwen_edit_pano/world_pipeline/submit_native_region_comparison.sh
```

日志：`native-region-comparison_<jobid>.log`。提交记录另存`research/audits/native_region_comparison_submit_2026-11-19/SUBMISSION.json`。

旧／新汇总：`qwen_edit_pano/outputs/native_region2000_vs_A10000_val3_v1/index.html`及`quality_views/quality.html`，同时展示no_state、旧版两组、区域接口0、新LoRA0.5／1，并链接到台球桌移动诊断。原来的输出、checkpoint与图像保留。移动组无反事实RGB GT，不用于原GT误差排名。

CPU预检严格加载真实A10000 state_dict，并通过7项回归测试：包含实际tiny Qwen上的旧World注入、原生attention保持、仅加载pano而无control、双CFG状态策略、同对象子集的几何／ID保持，以及当前区域LoRA0／0.5／1与原始18图兼容。GPU生成质量由提交作业的真实产物判断。

## 2026-11-19：诊断完成后的同配方续训选项

实际诊断及旧A对比已完成，分析见`research/audits/native_region_followup_2026-11-19/REPORT.md`。接口control0已能生成台球桌；训练权重进一步改善Local保持和部分对象整合，但存在位置残留、重复桌体及画质问题，不能把10000步视作保证有效的修复。

可用下列**用户自行执行**的提交器将累计目标分为6000→10000，自动恢复最新control／Adam、保持当前训练配方，每100步保存，不自动评估。此轮仅准备及CPU模拟检查，未实际提交新训练：

```bash
bash qwen_edit_pano/world_pipeline/submit_native_gt_to10000.sh --qos=normal
```

默认GPU4双H200，复用`submit_native_gt_fast.sh`的实测运行配置选择／续训入口。GPU3 L40是本轮推理节点，不能直接承接峰值约48GiB／卡的GPU激活快速训练设置。10000步约10.83轮；从2000追加8000步，按已测双卡43.4秒／步约96.5小时，不含排队／加载等。debug分区实际MaxTime约3天，故提交两个各3天上限、afterok依赖的作业；两段均约48小时，权重／优化器连续，累计目标10000而非追加10000。

## 2026-11-19：双L40短程显存／速度测试

`l40_probe.py`从最新完整正式checkpoint恢复control与Adam，保持BF16、有效batch8、lr5e-5、flow＋0.25region。启用CPU激活卸载、query分块256、16MiB梯度合并，不使用H200入口的10GiB余量筛选，也不自动开始正式训练。

默认仅6个优化步：1步正常样本预热、3步按原epoch顺序的正常样本计时、1步最多对象样本、1步最长条件序列样本。两个压力步让两个rank的全部微批都处理对应大样本。当前CPU扫描7390个训练缓存头，二者恰为同一214对象／2456条件token样本E9uDoFAP3SH_8b22751d94034268b26b9960c1d28e4e；两个压力步使用不同的原生噪声／sigma序号。未计算哈希。

```bash
srun -p debug --nodelist=GPU3 --qos=normal --nodes=1 --ntasks=1 --gres=gpu:2 \
  --cpus-per-task=8 --mem=256G --time=02:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_gt_l40_probe.sh
```

每次生成独立`native_gt_region_fixed_v1/l40_probes/probe_job<jobid>_<time>/`，其中`probe.log`为完整worker日志，`RESULT.json`记录普通步耗时、压力样本、双卡最差峰值、双卡最低post-step实际空闲显存及到10000步的粗估时间；`l40_probes/LATEST.json`指向最近完成／CUDA OOM报告。CUDA OOM会保存失败报告并返回非零，不静默进入正式训练。其它程序错误直接报错，查看probe.log。

所有优化更新在子进程退出后丢弃；`--benchmark-steps`禁止保存新训练checkpoint。正式训练目录、既有checkpoint、STOP和优化器文件不修改。源断点只核对文件元信息前后不变，不做哈希。测试输出保留配置与日志，不把短测通过等同于全量稳定性认证。`--attention-chunk 128`可供后续必要时重新短测，配方不变。

生产trainer新增`--benchmark-schedule`，仅允许与丢弃模式配合；正常训练不改变原采样顺序、配置、损失或保存逻辑。CPU测试验证真实tiny Qwen生产main能恢复Adam、按正常／压力调度反传、保持全局微批噪声索引、只统计普通阶段速度，且不写回源权重和优化器。

## 2026-11-20：3800步日常场景、预测布局与干预可视化

检查时训练日志已过3813步，最新完整保存为`checkpoint-step003800`。`daily_review.py`固定读取该完整断点，不停止训练或追随运行中不断更新的latest；GT状态与预测状态组均使用该新版区域控制LoRA，未使用旧A。

四个CPU目视检查的开发验证视点：2az的卧室／客厅、TbH的厨房／餐厅，分别都有8个有明确名称的观测对象，并再次核对官方val、项目全景与control训练清单、建筑划分及Local像素。选择偏日常场景，不据生成质量挑图，也不声称是独立测试基准。复用已有因果预测，卧室来自anchored_scm_v6，其余来自cross_building70当前输出，各自原始JSON保存于source_panel。

每图主面板按顺序展示：原polished GT、仅全景LoRA0.5（control0／无状态）、3800步模型＋预测状态、3800步模型＋GT状态、预测对象ERP布局。布局直接从实际送入生成器的`id/name/center_local_m/size_aabb_local_m`绘制，不另用描述句替代名称、不修正预测坐标，不作为模型RGB输入。页面链接完整原状态、编译后输入字段，并提供生成图／布局的显示层透明叠加及固定六面图。

卧室柜体、餐厅hallway shelf分别独立增加／删除／移动／替换：新增沙发或电视，删除指定实例，仅改变中心移到右后方，仅改变名称替换成refrigerator。所有对象均以同一原预测状态为基准，Local、固定指令、seed、噪声、其余对象不变；原有观测对象依然输入，不采用hidden-only条件。干预目标在Local后方，避免强迫修改图中可见内容。删除只移除正向条件，不添加负面提示；干预没有对应真实GT RGB，故不计算该组GT重建分数。

总计20张生成，CPU复用2张同Local像素／seed／基座的no_state，新增18张。冻结VL特征可跨checkpoint复用；对象名称特征在同Local内共享，保留独立实例分组和RoPE位置，移动／删除组不重编码未改对象。GT和预测缓存的共享仅限同一个Local＋固定任务＋单独名称，不把全套GT、GT像素或GT几何加入预测条件。

后台执行：

```bash
sbatch --nodelist=GPU3 --qos=normal qwen_edit_pano/world_pipeline/submit_native_daily_review.sh
```

前台执行：

```bash
srun -p debug --nodelist=GPU3 --qos=normal --gres=gpu:1 --cpus-per-task=4 --mem=192G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_daily_review.sh
```

单GPU即可，cache和render使用独立进程释放模型；命令中断后可重跑，完整图像／元信息配对的结果会跳过。输出`qwen_edit_pano/outputs/native_daily_review_step003800_v1/`：CPU输入预览`input_preview.html`、完成后`index.html`主对照、`quality_views/quality.html`六面与原PNG，以及每次干预前后目标方向裁剪。移动组裁剪分别检查原／新位置，便于发现重复物体。只做准备可传`--stage prepare`。

CPU六项回归覆盖单因素改动、同名独立实例、未改字段／特征保持、仅移动时投影改变、替换时几何区域不变、布局与实际输入严格一致、删除后颜色仍按实例稳定、预测干预的来源记录、旧18图兼容，以及真实tiny Qwen的加载／CFG／训练推理一致。未由助手执行GPU生成。
