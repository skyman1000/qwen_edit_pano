# v6 已完成生成，但报告误记 not_run：运行与报告修复

## 已确认的事实

来源：`outputs/anchored_scm_v6_case001`。

- `generate.log` 正常结束，`summary.json` 为 `complete_needs_review`，8 个观测、6 个新增候选，状态已导出。
- `G_full.json`、`scm_trace.json`、`final_audit.json` 都存在，内容哈希与 summary 一致。
- 生成没有异常堆栈；此次内容复核返回追加 0、alias 0。
- 几秒后的 `report.log` 却记录 `partial_or_failed`，根目录 `results.json` 将唯一场景写为 `not_run`，没有制作 gallery。
- 原脚本在 Slurm GPU2 上生成，回到启动节点再报告。summary 修改时间为 16:44:45.939，报告结果为 16:44:49.027。
- 当前用同一源码做禁止写入的只读报告核对，能够正确读取结果并返回 exported=1。源码及数值状态没有为这次核对而修改。

因此已确认是**报告阶段没有正确看到/读取已完成文件，造成错误状态和缺失可视化**。跨节点 NFS 的元数据/新目录可见性延迟与现象相符，但没有足够证据断言具体内核缓存机制。不是新的模型输出解析错误，也不是因为物体数量而失败。

旧报告把“当前读取不到”直接解释为“未运行”，又返回非零退出码；这让成功的生成表现为整个任务报错。仅再修改 Prompt、类别或布局不会解决这一问题。

## 本次修复范围

没有改动 v6 的 F/C/X、类别映射、尺寸/坐标、实例管理和内容推理。新增独立报告工具及启动脚本，旧源码与结果保留。

1. **同节点、同进程生成与报告。** Slurm 内只执行一次 Python，先调用原生成器，再直接报告，传递生成返回的各场景结果和输出哈希。
2. **实际文件快照。** 报告直接打开 summary 与导出文件，核对哈希、观测冻结及对象数量，再对同一份快照渲染。
3. **不把读取失败伪装成 not_run。** 若生成返回已完成而文件读不到，报告明确报一致性错误，保留生成结果，供 CPU 报告恢复。
4. **独立、完整提交的报告。** 数值文件原样复制到新报告目录，完成所有图像和说明后才提交入口。渲染中断不留下误导性的半成品目标目录。
5. **可续跑。** 模型阶段失败时保留原 checkpoint，不占用最终报告路径；同一条命令可重试。已完整生成的报告可按哈希验证后重复查看。

报告中的数字是原结果：8 个观测、6 个新增候选。没有重新采样一个世界来替代已有输出，没有增删物体或修改观测。语义合理性仍未验证，原提议中疑似观测重复及粗布局重叠仍应检查。

## 当前案例：只需 CPU 恢复报告

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6_fixed.sh report \
  qwen_edit_pano/outputs/anchored_scm_v6_case001 \
  qwen_edit_pano/outputs/anchored_scm_v6_case001_report_fix001
```

该命令不申请 GPU，不调用 Qwen/WildDet/API。目标报告若已完整生成，会核对后复用。

查看：`outputs/anchored_scm_v6_case001_report_fix001/index.html`。

- `gallery/场景ID/index.html`：原 RGB、XZ、方向投影、静态/交互 3D、ERP。
- `gallery/场景ID/scm_explanation.html`：原功能组织、候选依据、覆盖复核和几何提示。
- `states/场景ID/world_01/G_full.json`：与源文件字节一致的状态副本。
- `report_binding.json`：源文件和报告文件的绑定。

旧根目录中的错误 not_run 报告保留为诊断记录，应打开新报告入口。

## 后续推理使用同进程入口

对已准备但尚未完成的 v6 模型目录：

```bash
CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6_fixed.sh resume \
  MODEL_ROOT NEW_REPORT_ROOT
```

从已有观测建立一个新模型运行：

```bash
CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6_fixed.sh run \
  qwen_edit_pano/outputs/anchored_scm_v6_fresh002 \
  qwen_edit_pano/outputs/anchored_scm_v6_fresh002_report \
  --observations-from qwen_edit_pano/outputs/anchored_scm_v6_case001
```

新模型目录和新报告目录必须分别指定。模型流程仍为三次正常推理；此修复不增加模型调用。当前案例已经生成成功，应使用前述 CPU report 命令。

## 离线验证

```bash
CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_consistent_report_mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_functional_pano_reporting_v1 -q
```

CPU fixtures 验证旧索引错误不会覆盖完成记录、陈旧查询不能重标 not_run、生成回执与源数据一致、缺失或被篡改输出不发布报告、同一进程顺序执行、模型失败后续跑、渲染中断后恢复、实际橙色标签与 ERP 导出。不会运行模型推理。
