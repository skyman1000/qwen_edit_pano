# v6.1：保留 v6 布局，修复实际批量失败

目标仍是：由一张局部 RGB 和可为空的冻结观测，推断一个合理、较完整的周围 360° 对象世界。
不训练、不估计场景概率、不生成多个世界，不增加家具配额或精确房间约束。

## 已确认的原始失败

`functional_pano_v6_validation21_20261117_001` 共 21 张，14 张导出，7 张失败。
3 张空 O 输入全部已导出，因此空观测不是本轮失败原因。

| 原因 | 场景数 | 实际证据 |
|---|---:|---|
| 重复生成后达到 8192-token 上限 | 5 | 原文不断生成书堆、椅子、画、浮雕、镜子，59–63 条对象记录开头后仍未结束 |
| 类别不在输出契约内 | 1 | 地毯 category_id=null，原修复回答依然为 null |
| 坐标图表不受支持 | 1 | view_side=front，原修复回答仍为 front |

这是生成退化和接口执行问题，不能据此要求增加 SCM 节点或支撑树。成功导出也不等于
布局合理；例如已有成功场景出现 12 条同描述书堆，仍应另做质量检查。

## 修改范围

- v6 的功能、联合提议、一次内容复核和数值布局保持原结构。复用原 contracts/compile_world。
- 新解码采用实际 Qwen3-VL-8B-Instruct 官方 VL 参数：temperature=.7、top_p=.8、
  top_k=20、repetition_penalty=1、presence_penalty=1.5；每次只返回一个序列，seed 固定。
- presence penalty 只对当前回答已经生成的 token ID 各减一次，不惩罚原图/原始提示的
  token，不按重复次数累加。使用现有 HF logits processor 实现，没有安装新推理框架。
- 这是普通 LLM token 解码，仍只输出一个世界；没有计算世界生成概率或进行候选世界筛选。
- 给模型明确的 JSON Schema，复用原类别表和 left/right/rear 图表；校验错误包含字段路径。
  不支持的具体类别由模型选择适当的现有宽泛类别，并保留具体物体描述，不自动填 39。
- 一次同阶段修复能看到原失败回答、具体错误及原始输入，要求返回完整修正回答。
  不机械把 front 翻到 rear，不删对象以通过，不解析截断前缀充当完整结果。
- 预算保持 F=3072、C=8192、复核=6144。没有提高预算掩盖重复，也没有对象数量截断规则。

这不是对“新解码一定不会再重复”的保证，实际神经生成表现仍需运行后核对。

## 已准备目录与执行

CPU 恢复目录已创建：

`qwen_edit_pano/outputs/functional_pano_v6_1_validation21_20261117_001`

14 份已有导出保持原样，7 份失败场景的已接受 F 经原 Prompt/图像/seed 签名重新核验后
复用。只重新执行这 7 张的 C 与内容复核；旧日志归档在 `prior_completion/`。
轨迹明确标记复用 F 的原贪心解码与新阶段解码，不把继承结果伪称为新生成。

将 GPUX 替换成你指定的节点：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/validate_functional_pano_v6_1.sh resume \
  qwen_edit_pano/outputs/functional_pano_v6_1_validation21_20261117_001
```

三组顺序处理，使用同一个懒加载本地模型实例。完成后的画廊：

```text
functional_pano_v6_1_validation21_20261117_001/index.html
```

每组均有独立报告。某组部分失败时也会保存部分结果的快照并继续下一组；重复同一条
resume 会跳过已有导出并复用有效阶段。ERP 仍为状态投影，没有接 RGB 全景 adapter。

CPU 检查：

```bash
bash qwen_edit_pano/scripts/validate_functional_pano_v6_1.sh check \
  qwen_edit_pano/outputs/functional_pano_v6_1_validation21_20261117_001
```

如确需另建相同的恢复目录：

```bash
v6_batch="qwen_edit_pano/outputs/functional_pano_v6_1_validation21_$(date +%Y%m%d_%H%M%S)"
bash qwen_edit_pano/scripts/validate_functional_pano_v6_1.sh repair "$v6_batch" \
  --repair-from qwen_edit_pano/outputs/functional_pano_v6_validation21_20261117_001
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/validate_functional_pano_v6_1.sh resume "$v6_batch"
```

源码及论文依据、逐项证据和验证边界见：
`research/audits/functional_pano_v6_1_validation21_fix_20261117/REPORT.md`。
