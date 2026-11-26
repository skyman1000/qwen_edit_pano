# SCM v2：修复 V 的组作用域与角色绑定

## 根因：来自实际运行记录

失败目录：`outputs/anchored_scm_v1_case001`。

- GPU 和 Qwen 加载成功，E、F 已完成；失败发生在 `V_group_0` 的 JSON 语义校验。
- 当前组是 `g0`，唯一合法角色是 `r0`；两次响应都返回了其他组的 `r1/r2`。`inventory_answer` 因而拒绝，报 `Bind each exact role once`。
- 两份响应均以 EOS 完整结束，分别为 454 / 457 tokens，预算为 4096；与输出截断无关。
- 模型把床、灯、边桌、书桌、椅子、电话、两个相框重新列为新增物体，名称顺序与当前八件观测一致。这不是有效的隐藏补全。

代码原因是 V 的一个调用既给出完整 F，又要求只生成当前组，但同时让模型生成实例清单及角色绑定。组外角色泄漏和观测重复被混在同一响应中。第一次校验后只反馈笼统错误，没有收紧输入范围，所以第二次重现相同错误。

原校验器拒绝是正确行为。没有删除组外行来假装通过，也没有把 r1/r2 改名为 r0、增大 token 预算、取消实例检查或改动观测。

## 修复范围

独立代码：

- `world_pipeline/completion/anchored_scm_world_v2.py`
- `world_pipeline/completion/anchored_scm_contracts_v2.py`
- `scripts/complete_anchored_scm_world_v2.sh`
- `world_pipeline/completion/test_anchored_scm_v2.py`

旧 v1 源码、失败日志和观测保持原样。XYZ 求解、完整 V / R 契约、最终检查和可视化复用经过离线测试的 v1 模块。

V 的新内部流程：

```text
当前功能组（不暴露其他组的角色表）
  → 程序逐个固定角色发问
  → 选择可满足角色的已有实例，说明是否还有独立新增需要
  → 仅对存在新增理由的当前组角色，联合提出一份新增清单
  → 程序生成每个角色恰好一行的 fulfillment
  → 既有身份复核、类别映射、尺寸估计与完整 V 检查
  → 既有 R → X → 统一检查与可视化
```

角色判断只返回 `existing_ids / existing_reason / additional_need / unmet_reason`，不返回角色 ID 或新物体。角色身份由程序持有。若角色已有实例足够满足，可以不新增；若有合理的互补需要，仍允许增加同类型的独立实例，不按类别一刀切去重。

联合新增清单只允许 `group_id / objects`。每个对象必须引用当前组确实请求新增的角色。组外引用会报告该对象、错误 ID 和当前允许列表，不静默筛掉数据。

`offers_top` 不再通过一个写死 false 的示例诱导复制，由模型明确判断是否具有可假设的顶部框面。这仍不是网格支撑面认证。

SCM 的父节点关系没有改变。逐角色判断和组内联合提议是同一个 `f_V(F,B,U_V)` 的内部执行，不引入新世界采样、概率模型或反馈因果环。

## 当前案例的执行

本轮会在 CPU 上准备新目录 `outputs/anchored_scm_v2_case001`：复用原观测，恢复已通过绑定检查的 E/F；不导入失败的 V，不执行模型推理。

准备完成后运行：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v2.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v2_case001
```

仅当需要自己重新建立另一个修复目录时，使用以下两步；输出目录必须是全新的：

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v2.sh recover \
  qwen_edit_pano/outputs/anchored_scm_v2_case002 \
  --recover-from qwen_edit_pano/outputs/anchored_scm_v1_case001

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v2.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v2_case002
```

恢复会检查旧源码和观测内容哈希、原始请求参数、图像编码哈希、已接受结果哈希、EOS 完成情况，以及 F 实际使用的 E/B。全部验证通过才创建新目录。原目录里新增了其他版本文件，不应等价于旧源码内容发生修改；v2 因此逐一检查已绑定文件的内容，不比较一个不断增长的源码目录清单。

查看新结果：`outputs/anchored_scm_v2_case001/index.html`。单案例解释页面为 `gallery/场景ID/scm_explanation.html`，其余视图与 v1 相同，ERP 仍是对象状态投影。

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v2.sh status \
  qwen_edit_pano/outputs/anchored_scm_v2_case001

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v2.sh report \
  qwen_edit_pano/outputs/anchored_scm_v2_case001
```

如果没有新增实例，需根据角色判断解释检查其是否合理；不会为了补全数量强行再列一遍可见家具。仍有未满足的 essential 角色或几何关系时保留诊断世界，不宣称完整通过。

## 从新观测启动 / 整批验证

对没有 E/F 的新输入，直接使用 `run`，指定新的输出目录：

```bash
CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v2.sh run \
  qwen_edit_pano/outputs/anchored_scm_v2_cross70_001 \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001
```

可以追加 `--scene ID` 限定准备时的计划。没有完整观测的视角保留为阻塞项，不替补。

## 离线验证

```bash
CUDA_VISIBLE_DEVICES= MPLCONFIGDIR=/tmp/caupano_anchored_scm_v2_mpl \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_anchored_scm_v2 -q
```

包括本次真实错误响应的回放、角色作用域、现有实例复用、程序绑定、多角色共享实例、未满足角色、E/F 恢复和防篡改、阶段续跑、干预、几何求解和实际可视化。测试只验证软件机制，不冒充真实 Qwen 隐藏世界质量实验。本轮不启动 GPU/API 推理。
