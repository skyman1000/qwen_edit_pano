# v7.1：结构化协议与失败恢复修复

## 已确认的根因

检查了 v7_dev001 的全部九个样本、十八次功能回复：全部正常 EOS 结束，未到 token 上限；全部采用 `unseen_organization.activity_groups` 嵌套结构。v7 的契约却要求顶层 `activity_groups` 与字符串 `unseen_organization`。

v7 Prompt 的 Return 段没有完整 JSON 层级及字段类型，重试只重复字段清单，没有把失败的实际草稿传回模型。因此重试继续返回同一种结构。底层还会缓存能解析的 JSON，即使它随后被阶段校验拒绝；相同请求的旧 resume 可能重放该缓存。

因此九例全部停在 F，未进入隐藏对象提出 C 或布局 X。本次报错不是 GPU3 故障、对象类别映射失败或几何约束删光对象；srun 的退出码是 Python 阶段失败的结果。

## 修复范围

- 新增独立 v7.1 模块，v7 的 428 个绑定文件及原结果不改。
- 规范 F 的输出为五个根字段，其中 unseen_organization 是包含 activity_groups 的对象，可选 description。原已发布的合法 flat v7 F 可无损转换，原组织文字保留到 description。
- F、C 和复核都给出完整 JSON Schema；使用现有环境的 jsonschema 校验类型/层级，仍由原契约检查实例身份、引用和几何。没有给缺失的语义内容编造默认值。
- 修复反馈包含实际失败草稿、具体 JSON 路径/引用错误及原始输入；修复同一配置，不采样多个世界。
- 只有 accepted.json 授权复用。未通过阶段的新一次调用使用新的 attempt 目录，不重放无效解析缓存，也不覆盖失败草稿。
- 组合生成、类别表、共享实例、关系和布局算法复用 v7，未为任何一个场景增加数量或几何限制。

## 九例恢复策略

九例已有 F 均可在新的明确协议下找到一份合法完整回复：八例采用第一次回复，一例第一次引用了不存在的 door_left 等 ID，改采用它原有的合法格式重试回复。没有抹掉非法引用，也没有把未观测对象改成观测对象。

恢复前验证原代码绑定、模型、解码策略、种子、请求全文、原 RGB 的规范图像哈希、原始文本与解析值一致、完整 EOS，以及所有观测引用。只要存在不能验证的项，就拒绝复用。来源文件和恢复后的 F 都参与新运行哈希绑定。

复用的是先前的合法功能溯因结果，不是宣称新 Prompt 已生成了它。trace 的 functional_origin 为 verified_prior_functional_response。随后 C 与编译后复核在新目录中重新执行；观测完全冻结。尚未有真实 Qwen 完整世界的新质量结果。

## 执行

将 GPUX 替换为所选节点。下面创建新的运行与报告目录；源 v7 目录保留。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7_1.sh repair \
  qwen_edit_pano/outputs/functional_pano_v7_1_dev001 \
  qwen_edit_pano/outputs/functional_pano_v7_1_dev001_report \
  --repair-from qwen_edit_pano/outputs/functional_pano_v7_dev001
```

准备阶段只用 CPU，推理阶段由用户命令启动。每例跳过已验证 F，执行新 C 和一次实际布局复核；不重跑 WildDet3D。

完成后：

```
qwen_edit_pano/outputs/functional_pano_v7_1_dev001_report/index.html
```

状态与失败恢复：

```bash
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7_1.sh status \
  qwen_edit_pano/outputs/functional_pano_v7_1_dev001

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7_1.sh resume \
  qwen_edit_pano/outputs/functional_pano_v7_1_dev001 \
  qwen_edit_pano/outputs/functional_pano_v7_1_dev001_report
```

不要对原 v7_dev001 使用旧脚本 resume 来尝试解决本协议错误。新目录一旦创建，后续用新脚本 resume，不要再次 repair 同名目录。

v7.1 的原始阶段请求/回复位于：`scenes/ID/completion/calls/STAGE/attempt_001/`；已接受值仍位于 `calls/STAGE.accepted.json`。schema 错误记录具体 JSON 路径；引用错误列出不可用和可用观测 ID。

## 新样本与留出组

全新运行继续使用 run，而非 repair：

```bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v7_1.sh run \
  qwen_edit_pano/outputs/functional_pano_v7_1_heldout001 \
  qwen_edit_pano/outputs/functional_pano_v7_1_heldout001_report \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001 \
  --scene-plan qwen_edit_pano/configs/functional_pano_v7_diagnostic.json \
  --subset heldout
```

先完成开发组的整体检查，再冻结版本评估留出组。所有样本仍独立生成一个世界，不共享其他视角；不训练，不接 adapter，不修改原观测，不靠增加物体数量证明质量。
