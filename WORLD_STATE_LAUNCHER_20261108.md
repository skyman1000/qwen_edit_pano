# 全景对象状态：启动与错误日志

本文由 AI 编写，应结合实际日志判断。当前用户终端报错尚未提供；工作区没有此前命令对应的 `outputs/world_state_completion_20261108_001`，不能认定本次错误发生在生成模型内。

已核验的问题是旧脚本在准备完成后才保存生成日志，准备阶段提前失败时没有 `generate.log`。新入口从准备阶段保存日志，并分别记录准备、调度/生成和报告的退出状态，保留原始非零退出码。自动输出目录使用时间与随机后缀，避免复用旧目录。

模型、几何实现和旧入口均未更改。仍是固定局部状态 → 场景用途假设 → 一份新增对象清单 → 类别/尺寸/位姿 → `G_full = G_obs ∪ ΔG`。没有墙体、宿主或依赖子任务，没有多个候选世界，也不需要 API Key。

## 执行

在登录节点执行以下命令，脚本自行先进行 CPU 准备，再申请 GPU；已有 GPU 作业内则直接生成，不嵌套申请资源。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
bash qwen_edit_pano/scripts/launch_world_state.sh run
```

默认五个固定观测场景，共 45 个观测对象；基线仅用于对比页面，不复用其新增对象。默认 GPU3/debug，可通过 `CAUPANO_SRUN_NODE`、`CAUPANO_SRUN_PARTITION` 调整。

输出目录和 `launch_log=` 会在终端打印。完整启动日志位于 `qwen_edit_pano/outputs/launch_logs/`，旁边 `.status` 保存退出阶段与状态。实际生成日志、报告日志和可视化页分别位于输出目录的 `generate.log`、`report.log`、`index.html`。

只准备、不提交 GPU：

```bash
bash qwen_edit_pano/scripts/launch_world_state.sh prepare
```

继续已准备的目录（将 ROOT 替换为终端输出的真实路径）：

```bash
bash qwen_edit_pano/scripts/launch_world_state.sh resume ROOT
```

resume 只执行尚无完成摘要的场景；已有失败摘要也会保留，不自动删除或重新生成。仅重建可视化使用 `report ROOT`。

## 验证边界

真实 CPU 准备检查通过：5 场景、45 个观测对象；没有调用模型、GPU 或 API。启动流程测试使用伪调度器，检查提前失败留日志、恢复不重复准备、调度退出码不被报告覆盖、报告失败不冒充成功、参数错误与明确禁用 GPU 时的行为。这些测试不证明真实 Qwen 的生成质量，也不替代尚未取得的用户原始报错。
