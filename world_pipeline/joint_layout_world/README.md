**Joint image/object World v1 — 用户手动执行**

2026-11-10最新实际状态：已从8965续训到10000，根目录FINISHED和最终checkpoint的COMPLETE均已保存；最新重复提交显示already_complete并正常退出。8965的实际推理已确认对象消息被未归一化图像skip及BF16量化严重压弱，正确/错误状态的early9输出两图均逐像素相同；补足步数不代表这一问题已解决。报告见`research/audits/joint_layout_inference_2026-11-10/REPORT.md`。

2026-11-11扩大三组正常状态可视化：

```bash
sbatch --nodelist=GPUX --qos=xx qwen_edit_pano/world_pipeline/submit_joint_vs_A_visual.sh
```

默认30张验证图：原6张加24张，固定seed20261111均衡补选，不按生成图/误差挑选；覆盖全部11栋World验证建筑，每栋2–3张。共90张新生成图，仅Panorama-only（无状态条件）、A10000正确状态、joint10000正确状态。GT ERP仅生成后展示。保持LoRA0.5/CFG4/28步，全部World条件步开启，固定原A逐图seed。脚本申请单卡、128G主存、12h；最近同设置30张生成共2.14h，因此90张预计6–8h，视硬件变化。可关闭本地电脑，Slurm作业独立运行。

输出`qwen_edit_pano/outputs/joint10000_vs_A10000_val30_natural_v1/quality_views/quality.html`，含ERP、透视六面与原始PNG；统计在同目录上级`METRICS.json`。可选数量如脚本末尾加`60`（180图，需相应延长`--time`）。重新提交同命令续用已完成图，同目录要求同GPU UUID/runtime；换GPU指定新`--output`。CPU检查：`bash .../run_joint_layout_world.sh compare-A --samples 30 --natural-only --preflight`。仅增加推理入口，不改训练与权重，无哈希、无下载。保留原6图/错误状态入口及其产物。

10000完成后的6图敏感性对比入口（用户手动执行GPU生成）：

```bash
srun -p debug --nodelist=GPUX --qos=xx --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=4 --mem=128G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_joint_layout_world.sh compare-A
```

使用原A10000已评估的6张验证图，按原历史seed重新生成30张：全景基座/A正确/A错误/joint正确/joint错误。两个独立进程在同一GPU依次运行，固定LoRA0.5、CFG4、28步；两种World均全28步启用，不引入early调度差异。错误条件只改完全在Local之外的类别/中心；这是敏感性检查，无对应编辑GT。CPU预检查用`compare-A --preflight`；已完成图片自动续用，同目录续跑必须保持同一GPU UUID/runtime。更换GPU用新的`--output`。

输出`qwen_edit_pano/outputs/joint10000_vs_A10000_val6_v1/`：`quality_views/quality.html`看GT与三组正常条件，`state_views/quality.html`看正确/错误状态；`METRICS.json`记录Local/镜头外/实例区域RGB误差和正确错误像素差。RGB误差不等于类别/位置准确率。训练结构、权重和Loss不改，不使用GT RGB或实例mask进行前向生成，不计算哈希、不下载。

2026-11-07。单 Local face2 + 相机局部3D对象状态 → polished ERP。冻结 Edit2511 与 Panorama epoch015，强度0.5。不是SiamLayout完整复现，GPU显存、双卡通信和生成收益尚需用户执行确认。

新增非线性语义/几何编码、256维8头独立图像/对象joint SDPA，20/40/59注入。20/40更新对象并显式传递，59不创建未使用的对象query/FFN。侧路读该层输入的target特征，在冻结block输出后加target残差；这与官方SD3块内融合的位置不同，属于本项目的适配，配置中明确记录。新分支无global对象、无binding、无空间bias/硬mask、无GT caption、无输出识别器。原生RoPE/zero_cond_t/Local/reference路径保留；target以外不直接加World残差，后续原生交互仍可传播影响。

训练Loss为flow+.5cube+.5yaw+.25可靠region。额外region排除39/40及不足64像素（512×1024监督图，分辨率按面积换算）的实例；不删除输入对象或原全景监督。这个支持筛选是工程适配，不是宣称论文已验证同一阈值。

零初始化输出投影、控制scale1；没有零gate与零投影相乘的问题。名称表冻结，World FP32主参数/Adam，BF16计算。训练覆盖原抽样时间步，推理early9/28不作为训练关掉后70%的规则。

**从根目录执行**

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
```

现有native10000早期推理可独立运行，不依赖新的region准备：

```bash
srun -p debug --nodelist=GPUX --qos=xx --gres=gpu:1 --cpus-per-task=4 --mem=128G --time=02:00:00 \
  bash qwen_edit_pano/world_pipeline/run_joint_layout_world.sh infer-native
```

固定一张已见训练图、一张开发验证图，每张full_correct/early_correct/early_wrong/world_off，共8张。early前9步开World，后19步关闭，cond/uncond同步；每个分支实际调用分别56/18/18/0次。GT图仅生成后读取。输出：

`qwen_edit_pano/outputs/object_world_joint_layout_dual_v1/inference/native-step010000-early9-dev2-v1/quality_views/quality.html`

同一目录续跑要求相同GPU UUID/runtime；更换显卡用`--output qwen_edit_pano/outputs/<NEW_DIR>`，不能覆盖旧图或把不同显卡seed图差异归因模型。`infer-native --preflight`只做CPU准备/校验，不渲染。

新的region只需CPU从现有npz重算；可断点重用，写入新目录，不改Local/VAE/name/旧region缓存，不计算哈希，不下载：

```bash
bash qwen_edit_pano/world_pipeline/run_joint_layout_world.sh prepare
bash qwen_edit_pano/world_pipeline/run_joint_layout_world.sh check
```

cache目录 `qwen_edit_pano/data/object_world_joint_regions_v1/`。必须看到CPU regions ready和check通过后再启动GPU训练。

双卡3步smoke，包括最大215对象样本、零输出等于基座、输出启动梯度、语义/几何/joint/对象跨层query梯度、冻结基座、两卡参数一致性：

```bash
srun -p debug --nodelist=GPUX --qos=xx --gres=gpu:2 --cpus-per-task=8 --mem=128G --time=00:30:00 \
  bash qwen_edit_pano/world_pipeline/run_joint_layout_world.sh smoke
```

双卡共同训练一个新World，正式10000步。正式阶段从未训练的初始化开始，不继承smoke；每500步保存，默认全局batch4，每卡micro1、累积2。已通过的同配置smoke复用。不会自动评估。

```bash
sbatch --nodelist=GPUX --qos=xx qwen_edit_pano/world_pipeline/submit_joint_layout_world_dual.sh 10000
```

同一命令再次提交会从本版本完整checkpoint恢复World和Adam；不会拿A/native当新模型resume。sbatch脚本默认单节点两卡、128G主存、72h；临近时限请求保存并requeue，节点重启后的重排取决于Slurm策略，也可手动重新提交。OOM失败不会反复自动重试。恢复以最后完整checkpoint为准，突发宕机可损失最近未保存步。

输出：`qwen_edit_pano/outputs/object_world_joint_layout_dual_v1/{smoke,train}/`。主日志`world-joint-layout_<JOBID>.log`。人工停止可在优化步结束保存：

```bash
touch qwen_edit_pano/outputs/object_world_joint_layout_dual_v1/STOP
```

再次启动前将STOP移走，例如重命名留档；否则入口会保持停止。原checkpoint、旧实验和数据不会被删除。不要同时启动同一训练root的两个launcher。

有正式中间或最终checkpoint后，`infer-joint`默认选择最新完整正式checkpoint，使用相同两图/四路协议。不会自动调用旧native权重。

```bash
srun -p debug --nodelist=GPUX --qos=xx --gres=gpu:1 --cpus-per-task=4 --mem=128G --time=02:00:00 \
  bash qwen_edit_pano/world_pipeline/run_joint_layout_world.sh infer-joint
```

当前建议加`--path-probe`：输出独立`-pathprobe-v1`目录，仅追加只读特征幅度、BF16加法与分支计数记录，不改变权重、Loss或生成张量。RMS最多采样65536元素；相加前后side输入相等比例使用完整侧路张量，基座写回相等比例为采样值。诊断通过后再决定是否继续训练。

这两图是开发样本，含一张训练图，不是最终测试或全验证建筑。主要看正确状态相对错误/关闭是否出现真实类别及方向优势，同时检查Local与画质；不能仅凭Loss下降或画面不同验收。新结构的收益须由生成结果决定。

**核对与边界**

CPU测试入口：

```bash
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -m unittest \
  qwen_edit_pano.world_pipeline.joint_layout_world.test_runtime \
  qwen_edit_pano.world_pipeline.joint_layout_world.test_schedule \
  qwen_edit_pano.world_pipeline.joint_layout_world.test_orchestration \
  qwen_edit_pano.world_pipeline.joint_layout_world.test_inference -v
```

没有新论文要求的依赖升级。原模型与所有from_pretrained都使用本地文件。CUDA joint attention只允许flash/efficient SDPA，避免悄悄落到巨大的数学attention矩阵；若GPU内核不支持会明确报错。CPU通过不能认证48G峰值或CUDA NCCL。

参考：[SiamLayout论文](https://arxiv.org/html/2412.03859v3)、[官方模块](https://github.com/HuiZhang0812/CreatiLayout/blob/main/src/models/attention_sd3_SiamLayout.py)、[官方布局传递](https://github.com/HuiZhang0812/CreatiLayout/blob/main/src/models/transformer_sd3_SiamLayout.py)、[InstanceAssemble early control](https://arxiv.org/html/2509.16691v1)。论文不保证此Qwen压缩适配在7390图上获得同样结果。
