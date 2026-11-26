# 原生区域提示：Local + 预测状态 → ERP

> 最新用户决定：训练改为 **Local＋完整GT状态＋固定扩图指令**，取消逐图描述。当前入口与双卡脚本见[训练README](../native_gt_region/README.md)，变更记录见[固定指令报告](../../../research/audits/native_gt_region_fixed_2026-11-16/REPORT.md)。下文caption方案为历史阶段。

> 2026-11-16最新进展：已新增[完整GT＋逐图原始短描述的独立训练入口](../native_gt_region/README.md)，CPU检查和12图字段对照见[新报告](../../../research/audits/native_gt_region_caption_2026-11-16/REPORT.md)。不需要观测标记，不按hidden筛选，不扣除Local视野。完整GPU smoke仍由用户执行；下文V3 hidden-only约定只适用于既有免训练实验。

> 最新进展：V3 六张验证图已完成，有展示柜、梯架、箱体、水槽等对象级响应，尚未可靠控制全部类别/数量/尺寸。建议固定它作为免训练基线，转向独立原生区域control LoRA；训练链路尚未实现。实测、数据名称恢复核查与文献建议见 [V3结果报告](../../../research/audits/hidden_context_v3_results_2026-11-16/REPORT.md)。下文各版本当时的“未验证”记录保留为历史状态。

> v2失败结论：下述 `regional_bound` 出现明显色块和 Local 损坏，已撤销为推荐方案。只控制未观测对象的 V3 入口为 `run_native_hidden_context.sh`；其最新实测状态见上方链接。

2026-11-16。独立的免训练实验，不加载旧 World Encoder/Adapter，不改变已有 checkpoint、训练脚本或旧结果。

固定 Edit2511 + epoch015 Panorama LoRA 0.5、原始固定扩图指令、2048×1024、28 步、CFG4。Local 是唯一图像输入。两组重新生成，使用相同 CPU BF16 目标噪声和采样时间步；不复用此前采用不同提示词的 no-state 图片。

| 组别 | 条件与注意力 |
|---|---|
| `no_state` | 原生 Local + 固定指令；无对象 token，直接调用原生 attention processor |
| `regional_state` | 相同 Local/固定指令 + 每实例文字 token + 状态框计算的 ERP 区域；正向分支使用区域联合 attention |

默认复用 `native_local_ERP_reference_dev6_v1` 的第 1、4、6 例及原 seed，分别为客房、厨房、修复展示空间。状态来自前置观测/补全的预测 G_full，非 GT Oracle。共 14+18+8 个对象，生成 6 张图。`--case-indices 1,2,3,4,5,6` 可改为全部六例，但重复调参后的结果不视为独立测试。

## 实现契约

- 名称优先使用已有具体 `description`，其次 `raw_category` 和原标签名；编号不充当语义。每实例独立分组，同名对象不合并。名字用冻结 Qwen VL 的原生 chat 模板单独编码，保留去除原生 64-token 前缀后的完整 token 序列，不做均值池化，不复制每个实例的 Local 视觉 token。
- `center_local_m` 为相机 x 向右/y 向图像上/z 向前，尺寸为 AABB **完整边长**。独立射线与框相交得到区域。每个目标 token 对应 16×16 输出像素，4×4 子射线中任意一条命中即可开放该 token；两侧环形 padding 复制相邻接缝区域。
- 联合序列顺序为 `[固定全局文本及Local VL上下文, 各实例文字, 目标ERP token, Local参考latent token]`。在已有权重、QK norm、原生 RoPE、输出投影和残差门控中施加布尔遮罩：False 表示禁止 attention，不是将 logits 乘零。
- 目标区域只能直接读取对应实例文字。实例文字读取自身、全局文本、对应目标区域和 Local；实例间不互读。全局文字及 Local 参考 query 不直接读实例文字。图像之间的原生全局交互保留，因此不保证对象影响严格局限在框内。
- 只在 **正向 CFG** 路径加实例文字/区域；负向仍为原生 Local + 空白负提示。全部原生层、全部正向采样步应用同一几何协议，没有新增 gate、训练权重或损失。
- 按 256 个 query 分块计算，缓存不含 head 维度的布尔区域遮罩，避免一次计算整张多头 Q×K 注意力分数矩阵。48GB 仍使用已有 model CPU offload；VAE 保持 FP32。实际峰值和速度由用户 GPU 运行记录。
- 不输入布局参考图片、场景 caption、completion_reason、GT 图或 GT 实例 mask。不读取 polished 描述。投影保留框重叠，不推断真实遮挡、轮廓或表面深度；没有框的区域是未指定区域，不要求为空。

这是对 Regional Prompting / EliGen 区域联合注意力思想的 **Qwen Edit + ERP 适配试验**，不是作者原始 FLUX 实现或已训练的 Qwen-EliGen 权重。CPU 正确性不证明免训练控制效果优于原模型。

## 输入问题与结果解释

默认三个样本均无空投影实例、无相机在框内的实例。但客房的预测衣柜框几乎贴近相机，覆盖 4096/8192 个核心 token（半张 ERP）；厨房隐藏物体高度也尚未经真实几何确认。本入口不修改这些预测。`inputs/<id>/REGIONS.json` 逐实例记录投影覆盖，避免把输入布局异常归因于 attention 实现。

最终看物体类别、数量与球面方位，同时检查 Local 保持和六面纹理/结构。`METRICS.json` 中 Local RGB MAE、两组像素差仅作辅助，不表示对象生成成功，也不表示因果正确。框区域约束不能独立保证米制距离、正确遮挡或完整三维重建。

## 用户运行

从项目根目录，CPU 准备：

```bash
bash qwen_edit_pano/world_pipeline/run_native_regional.sh --prepare-only
```

单卡生成及 CPU 拼图，用户自行选择 nodelist/qos：

```bash
srun -p debug --nodelist=GPUX --qos=normal --gres=gpu:1 \
  --cpus-per-task=4 --mem=128G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_regional.sh
```

同一命令会跳过已完整保存的图片，继续未完成组别。输出默认 `qwen_edit_pano/outputs/native_regional_state3_v1/`；最终打开 `index.html` 或 `quality_views/quality.html`。不提交 Slurm，不自动下载；不修改已有训练结果，不计算哈希。

实际 CFG/图像数、首步目标噪声、每层 native/regional 调用次数、实例 token 区间、采样时间步、耗时、峰值显存随每张图保存；协议不一致时应另选 `--output`。这是具体对照实验的契约校验，没有兜底生成或静默修正输入。

CPU 回归测试（不加载真实大模型、不执行 GPU）：

```bash
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python \
  -m qwen_edit_pano.world_pipeline.native_layout.test_regional -v
```

包括实际小型 Diffusers Qwen Transformer、原生关闭路径逐值一致、负向 CFG 一致、区域移动敏感性、原生 QKV/norm/RoPE/投影数值对应、分块/完整布尔 attention 对应、接缝与 padding、实例独立性、真实三个输入编译、恢复检查和可视化/指标链路。GPU 显存、实际语义服从和视觉质量仍待运行验证。

## 后续：v1 实际结果与验证集 v2 对照

v1 已实际完成六张，区域调用和 LoRA 加载符合协议，但未表现出可靠的对象布局服从。全局 Local MAE 仅有很小变化，不能当作控制成功。三个样本确为官方 val，且建筑和样本均不在相关项目训练清单；前述缺少 GT 和划分证明的展示已补齐。

新增 `regional_validation.py`，默认六张明确核对过的验证图，比较 no_state / 旧 regional_state / 新 regional_bound。完整结果分析、源码对照、输入风险和新方法契约见 [REPORT.md](../../../research/audits/native_regional_validation_2026-11-16/REPORT.md)。

`regional_bound` 修正独立实体的 RoPE 分组，前10步将区域分支与全局分支按 0.5/0.5 混合；后18步剥离实例 token 并恢复原生细化。固定扩图指令、全景 LoRA 0.5、空间投影和所有权重不变。并非已训练的 Qwen-EliGen，不保证免训练即可获得精确布局。

```bash
srun -p debug --nodelist=GPUX --qos=normal --gres=gpu:1 \
  --cpus-per-task=4 --mem=128G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_regional_val.sh
```

默认输出 `qwen_edit_pano/outputs/native_regional_validation6_v2/`。其中 `SPLIT_AUDIT.json` 已核对六例 Local 的真实像素与训练/验证建筑划分；`old_pairs_with_GT/quality.html` 已提供旧三例 GT 对照，全部生成后 `index.html` 提供六例三组及 GT 的 ERP、六面可视化。总共18张，复用严格匹配旧协议的6张，用户还需生成12张。GT 为相同校准的 polished 数据集目标，始终只用于评价，不作为生成图片或提示词输入。

## v3：只控制视野外对象，保留原生 Edit 上下文

v2 已跑完，六例平均 Local MAE 从 no_state 的0.0868恶化为0.1875，且区域出现饱和色块。仅去除 visible 对象不能解释或修复这个失败，因为原本只有 unobserved 对象的一例也出现色块。详细证据与文献核对见 [失败分析](../../../research/audits/hidden_context_failure_2026-11-16/REPORT.md)。

新增 `hidden_context.py` / `hidden_attention.py`：按 local_evidence 排除全部已观测对象；从剩余对象投影中扣除真实 Local 视锥足迹；撤掉区域图像隔离与0.5分支混合，保留原生全图、任务和Local交互。实体文字使用真实 Local 的原生 Edit VL 上下文编码，仅追加图像标记之后的文字 token，并保留对应的原生位置偏移。全局扩图指令保持不变，无新增训练、权重、损失或logit boost。

```bash
srun -p debug --nodelist=GPUX --qos=normal --gres=gpu:1 \
  --cpus-per-task=4 --mem=128G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_hidden_context.sh
```

输出 `qwen_edit_pano/outputs/native_hidden_context_val6_v3/`。`input_preview.html` 已生成，灰为 Local 足迹、蓝为实际视野外条件支持。六张明确的验证图复用六张 no_state，只需生成六张新图，结束后看 `index.html`，包含同校准 GT、hidden-only 布局及两组结果。它仍是未额外训练的新接口试验，不等于已学会精确对象布局。
