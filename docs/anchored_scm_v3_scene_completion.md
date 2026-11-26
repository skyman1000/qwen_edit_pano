# SCM v3：恢复生成完整周围世界的机制

目标：局部 RGB + 冻结的估计观测 → 一个合理的 360° 对象世界 → 状态可视化。新增实例映射到训练类别表，不额外训练，不进行多世界采样，不接 RGB adapter。

## 纠正的根因

v2 先问已有实例是否满足功能角色，仅有 additional_need 才调用隐藏对象提议。本次三个角色都被 O 满足，程序根本没有执行隐藏对象生成。v3 改为：

```text
同一局部 RGB + 冻结 O
→ E：具体视觉事实和可见遗漏
→ F：一个完整周围组织，区分原始证据与未见假设
→ V：联合提出一个配置，只输出其真正隐藏的独立实例
→ 身份复核、训练类别映射与尺寸估计
→ 对已选配置读出功能角色绑定（不能阻止 V 提议）
→ R：实例关系与组内布局
→ X：原有程序求解
→ 最终统一检查、导出、ERP / 3D / 关系可视化
```

关键变化：

- 每次执行 f_V 都调用 `V_scene_inventory`，不以功能缺项作为门控。
- F 新增 `unseen_organization`、`observed_limitations`，组内有 `organization` 和 `observed_anchor_ids`；F 溯因直接查看原 RGB，避免依赖模板化 E 的信息瓶颈。
- V 一次考虑完整 F 与所有观测，联合提出同一个世界。每个新实例有功能组、`functional_reason` 和 `distinct_reason`，不必先对应尚未满足的固定角色。
- 程序持有实例 ID、组 ID、角色 ID。角色读出只选择已存在的实例，避免过去的组外 role_id 泄漏。
- 同类、同功能不自动合并；只对明确指向同一物理实例的 alias 合并。身份复核后再读出角色，避免悬空引用。
- 合法空配置也必须实际经过完整配置提议，并保存总体、逐组理由；不强制最少数量或后方数量。
- 复用原 R/X、类别映射和数值检查；没有增加自由内容补充旁路，也没有为了避免诊断而放宽布局条件。

旧 v1/v2 源码、结果和失败记录保留。新版只复制 RGB、观测和配置，不恢复旧 E/F，不导入旧 V/R/X。

## 当前单案例执行

CPU 准备后，运行已准备的新目录：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v3.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v3_case001
```

使用 `srun --input=none`，子进程标准输入关闭。已有 Slurm allocation 时沿用 allocation 的 GPU。模型推理只在 `run/resume` 的 generate 阶段发生。

仅当需要另一个全新的独立运行目录时，用以下完整命令；不要覆盖 case001：

```bash
CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v3.sh run \
  qwen_edit_pano/outputs/anchored_scm_v3_case002 \
  --observations-from qwen_edit_pano/outputs/anchored_scm_v2_case001 \
  --scene 2azQ1b91cZZ_499d247ee57b40c793ed54b50c8fb408
```

该命令复用观测，重新运行 E/F/V/R，不重跑 Qwen 2D 或 WildDet3D。

## 查看与续跑

入口：`outputs/anchored_scm_v3_case001/index.html`。

单场景页面：`gallery/场景ID/index.html`。其中 `scm_explanation.html` 包含视觉依据、完整周围组织、补全理由、角色绑定、新实例用途和最终坐标上的关系残差。蓝色为观测，橙色为新增；ERP 是对象状态投影。

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v3.sh status \
  qwen_edit_pano/outputs/anchored_scm_v3_case001

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v3.sh report \
  qwen_edit_pano/outputs/anchored_scm_v3_case001
```

失败阶段保留错误和已接受 checkpoint，再用 resume 继续相同世界。完成记录会复用，不会反复采样。若改变方法、prompt、输入或干预，使用独立目录。

主要检查项：

- `completion/summary.json` 的 `scene_proposal_executed`、`completion_reason`、`new`、`completion_outcome`。
- `world_01/scm_trace.json` 中 F，以及 `mechanism_audits.V.scene_completion.original_proposal`。提议数量和身份合并后数量分别记录。
- `final_audit.json` 中观测冻结、关系残差及未满足角色；`solver.json` 中组件执行结果。
- 若返回诊断状态，画廊仍展示唯一构造世界，并保留 `G_diagnostic.json`；不会删除对象来伪造成功。

## 离线验证

```bash
CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_anchored_scm_v3_mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_anchored_scm_v3 -q
```

测试使用固定 JSON fixtures，不执行 Qwen、WildDet 或 API 推理。包括真实 v2 三角色均满足记录的回归、无功能缺项仍提议、同类独立实例、明确 alias 合并、角色作用域、类别和维度契约、失败续跑、截断保留、空观测、合法零新增、干预传播、观测冻结、XYZ/支撑/朝向求解及真实渲染器输出。

软件测试不证明真实图像上的隐藏内容合理。完成本单例后，应先阅读 F/V 与关系图，确认推理内容与图像相容，再扩大跨建筑验证。

## 借鉴与适用边界

- [SD-SCM §3 / Appendix A](https://aclanthology.org/2025.emnlp-main.107.pdf)：机制边界和干预传播；本项目是人工构造的条件补全模型，没有识别真实室内因果结构，也未复现其概率生成实验。
- [Human-Centric §2–3](https://arxiv.org/html/1808.08473v1)：功能组合和实例关系，不搬入语法参数学习/MCMC。
- [HSM §3.1–3.5](https://arxiv.org/html/2503.16848v3)：对象组合与相对布局，不采用占用率配额、预学习 motif 或 mesh 支撑面提取。
- [Function2Scene §4](https://arxiv.org/html/2605.30819v1)：生成配置后检查功能和几何；不把功能满足度当作未知世界的完整性证明。

现有相机 Y 未验证为重力方向，支撑使用框面代理，新增布局限定在原始水平视野外。上述限制与此次零生成根因不同，本版没有假定完整地面/墙界，也没有将粗框重叠直接认证为真实碰撞。
