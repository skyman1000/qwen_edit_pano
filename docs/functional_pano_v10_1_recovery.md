**v10.1：修复真实输出协议，并恢复未完成的 v10 批次**

检查来源：qwen_edit_pano/outputs/functional_pano_v10_dev001。9 个场景中 5 个已经导出，4 个失败；srun 的退出码 1 是这些失败的汇总，不是 GPU/OOM 错误。

| 失败 | 实际根因 | 修复范围 |
| --- | --- | --- |
| Group anchors are camera or exact immutable O IDs | O 为空时，响应让组合以自身新增成员为锚点，形成不成立的参照 | 在本阶段 schema 中列出精确合法锚点；空 O 只有 camera。不自动替换锚点或补零坐标 |
| repeated local key: candlestick | 多个实体共用 candlestick/book/pillow/door 作为 key，且把观测清单复述为新增物体 | 报出所有重复项和行号；明确已观测实例放入 members，独立新增实例使用唯一 key。不自动合并或猜引用 |
| placement: None | 复核用空位置表达删除重复垃圾桶，而接口没有这种操作 | 保持位置应省略 placement，无变动应省略整行；相同物理实例使用明确 aliases。空位置不能被静默当成删除或保持 |
| unexpected group_ref | 复核提出主功能组赋值，接口不支持该字段 | 支持显式 group_ref 更新；实际换组须同时给出目标坐标系下的 placement，防止旧偏移被悄悄重新解释 |

另一个共同问题是：四份修复响应与其原草稿逐字段相同。请求文件证明错误反馈确实被发送，故不能归因于“没有调用修复”；原实现仍在执行完整图像提议/复核任务，只把错误埋在输入末尾。新实现将修复改成独立、文字形式的 JSON 编辑任务，错误与操作语义置于任务首部，不再重复原图任务指令。正常语义阶段仍用原 RGB/实际状态图。

这不保证语言模型永不输出错误；没有通过接受非法锚点、任意重命名、丢弃记录、默认空世界或放宽物理规则来掩盖错误。一次同阶段修复后仍非法就明确停止，保留草稿和检查点。

原 v10 已有哈希绑定，故只新增 v10_1 文件，不修改原模块或旧结果。恢复入口在新目录执行：

- 5 个成功世界的最终三份文件与 summary 原样复制；不重新推理或改写布局。
- 4 个失败场景的 F 经原请求、图像、解码参数、接受检查点和完整 EOS 响应核验后复用。
- 2 个已经接受的初始 C 同样复用，仅处理复核。
- 其中 group_ref 的完整原复核可在新接口下重新校验，无需模型调用。
- placement:null 的原复核不能直接接纳，进入明确的协议编辑请求。
- 另外 2 个从未接受的 C 重新执行该缺失阶段。不会把重复观测清单或自锚定草稿直接修成“成功世界”。

正常仍生成一个世界，不加训练、概率、多世界候选、对象数量/方向配额或几何删除规则。本次修复执行协议；已有五例的语义与布局质量没有因此获得认证。恢复报告保留各世界原有版本及来源。

首次恢复运行，GPUX 换成你选择的节点：

~~~bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v10_1.sh repair \
  qwen_edit_pano/outputs/functional_pano_v10_1_dev001 \
  qwen_edit_pano/outputs/functional_pano_v10_1_dev001_report \
  --repair-from qwen_edit_pano/outputs/functional_pano_v10_dev001
~~~

恢复运行中断后使用 resume，不重复 repair：

~~~bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v10_1.sh resume \
  qwen_edit_pano/outputs/functional_pano_v10_1_dev001 \
  qwen_edit_pano/outputs/functional_pano_v10_1_dev001_report
~~~

查看状态（CPU，不加载模型）：

~~~bash
bash qwen_edit_pano/scripts/complete_functional_pano_world_v10_1.sh status \
  qwen_edit_pano/outputs/functional_pano_v10_1_dev001
~~~

完成后的画廊为 functional_pano_v10_1_dev001_report/index.html。仍是对象世界的 ERP/3D 可视化，不连接 RGB 全景 adapter。

测试命令：

~~~bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_v10_1_test_mpl \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python -m unittest \
  qwen_edit_pano.world_pipeline.completion.test_functional_pano_v10_1 \
  qwen_edit_pano.world_pipeline.completion.test_functional_pano_v10 -q
~~~

新增回归包含四份真实失败响应，以及不可自动修复语义、显式身份合并、独立编辑任务、完整 EOS/请求签名核验、已完成世界不变、只执行缺失阶段及真实 CPU 报告渲染。真实失败样本在 testdata/functional_pano_v10_actual_failures.json；手工构造的正确操作只用在测试中，不注入实际结果。
