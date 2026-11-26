# CauPano v6.9 原图视觉线索与 360° 对象补全

## 原局部照片是否进入推理

正式 v6.8 中，Qwen3-VL 先从局部 RGB 提出物体类别和二维框，WildDet3D 按原图、相机和提示框估计三维框。估计后的 O 保留可见对象的类别、原始描述、二维框、相机坐标中心及 AABB。完成阶段重新打开 `observation/input.png`，在函数 F 和 C0 的请求里都直接传入原始 RGB，并在文本中传入 O 与相机信息。模型处理器收到的 `images=[...]` 是实际图像张量输入。对这次 31 例的 62 个 F/C0 阶段逐一校验，实际请求中的图像哈希全部与原图的规范编码一致。 [v6.8 调用](../world_pipeline/completion/functional_pano_world_v6_8.py#L105) · [Qwen 图像输入](../world_pipeline/completion/functional_pano_runtime_v6_4.py#L115) · [真实请求审计](../../research/audits/functional_pano_v6_9_20261118/evidence.json) · [WildDet3D 推理实现说明](https://github.com/allenai/WildDet3D/blob/main/docs/INFERENCE.md)

v6.8 的确定性补全根据上一步输出的文字线索、O 和已有布局工作。墙地交界、走廊的视觉形态、未被检测的连续台面等如果没写入 F，后续就失去这部分信息。原图输入存在与原图细节能否进入每个下游决策是两个不同的核验问题。

## v6.8 正式结果

| 指标 | 真实 v6.8 |
|---|---:|
| 导出 | 31/31 |
| 新增总数 | 117 |
| 每例中位数 | 3 |
| 零新增 / 最多新增 2 件的例数 | 3 / 13 |
| 实际角域左、右、后 | 55、34、28 |
| 主布局对象 / 后续补全 | 97 / 20 |
| 功能推理所给角域用途 | 45 通行、38 家具活动、10 未知 |
| 拒绝原因 | 17 词表外主类、16 通行或清空规则、14 词表外配件或通行规则、7 配件位置不可行 |

厨房样本 `TbHJrupSAjP_636f…` 的原图有台面线索，旧 F 将三个角域都判为通行。除边界物件外，旧编译规则对该场景几乎没有施展空间，最后只新增 1 件。另一张含 10 个前向观测的卧室 `zsNo4HB9uLZ_ead48…` 因两侧通行，后方未知，在旧规则下没有新增。原图信息确实有用，但单一意图把一个角域同时可能承载的通行和外围用途合并掉了。尺寸适配不能恢复语义阶段未提出或已拒绝的功能。狭窄石廊保留零新增是合理的反例。 [厨房输出](../outputs/functional_pano_v6_8_validation31_20261118_003_report/gallery/TbHJrupSAjP_636f342993354af99714f2f5881138c1/index.html) · [v6.8 正式批次](../outputs/functional_pano_v6_8_validation31_20261118_003/results.json)

## v6.9 可运行机制

1. **V 原图线索。** 新增一次只看原始 RGB 的 Qwen3-VL 调用。输出语义类型、可定位的二维区域和短描述，覆盖墙、地面、开口、可用台面、储物、照明等。使用 Qwen3-VL 原生的 0–1000 框坐标，再转成 0–1。程序校验框顺序和取值，并标注是否被现有观测框覆盖。只有 2D 视觉线索时也能保留它的作用。由 VLM 局部定位的证据依然有误差，二维框重合也只说明投影关系。
2. **F 与 C0 同时看原图、V 和 O。** F 可以引用 V 的短语。C0 使用同一证据来生成主组合。生成的家具不会回填成原图观测。V 阶段响应格式错误时，F 和 C0 仍直接看原图。结构依赖写入 `scm_trace.json`。这里建立的是可执行的条件推断机制，局部 RGB 并不能识别真实背面的因果结构。
3. **由可见用途推断配套功能。** 编译主布局后，视场外才考虑与房间用途相容且尚未满足的功能。例如厨房线索支撑备餐、储物和餐具服务，卧室线索可支撑床边照明与收纳。模型在 F 只给出通用用途时，明确的像素线索可提供类别级依据。纯门槛和窄廊没有普通家具扩展，实际需要通行的方向保留通路。布局保留既有观测，新增类别仍按项目词表。
4. **尺寸按常见比例搜索。** 补充组合从多角度、多个半径和适度收窄的常见比例选位置。名义尺寸优先，必要时尝试 88% 或 76% 的横向比例，高度至少保留名义值的 92%。程序检查 AABB 是否进入原视锥、实质重叠、实体承托以及使用空间。对通行角域，保护一条 0.86 米宽的估计通路，同时允许外围与场景相容的柜、灯、画等。方位和走廊宽度是布局假设，当前只对扩展候选施加相应检查，不能用来认证旧主布局的可达性。原始 O 的位置与尺寸不动。

## 论文和公开实现对照

| 工作 | 用到的实现机制 |
|---|---|
| [Qwen3-VL 技术报告](https://arxiv.org/html/2511.21631v2) · [官方图像处理器](https://huggingface.co/docs/transformers/en/model_doc/qwen3_vl) | 输入的图片与文本共同进多模态处理器。技术报告的二维定位坐标使用 0–1000，V 阶段沿用该编码并在状态中留存转换结果。 |
| [Set-of-Mark](https://arxiv.org/abs/2310.11441) · [Demo 源码](https://github.com/microsoft/SoM/blob/main/demo_gpt4v_som.py) | Demo 用分割候选和图像标记将语言引用绑定到像素区域，再由视觉模型回答。这里用 Qwen3-VL 自己提出原图证据框，并用独立标识和重合度保留来源。没有使用 SoM 的分割器，也没有借用其 grounding 性能结论。 |
| [HSM §3.2–3.5、附录 A.2/A.3](https://arxiv.org/html/2503.16848v3) · [组合拆分源码](https://raw.githubusercontent.com/3dlg-hcvc/hsm/main/hsm_core/scene_motif/generation/decomposition.py#L64) | 先实现主组合，再生成剩余用途和受支持的小组合，对支持区域单独求解。v6.9 检查旧主布局与配套功能的关系，利用 AABB 承托和环境视锥。本文没有真实支持网格与完整资产。 |
| [I-Design 正文](https://arxiv.org/abs/2404.02838) · [设计与执行源码](https://raw.githubusercontent.com/atcelen/IDesign/main/IDesign.py) · [ATISS 的 complete_scene](https://raw.githubusercontent.com/nv-tlabs/ATISS/master/scene_synthesis/networks/autoregressive_transformer.py#L288) | 前者把相对关系、冲突处理和候选位置交给数值程序，并利用已知房间尺寸。后者在房间掩码及任意已有物体前缀下逐个解码，允许结束。v6.9 采用固定观测、可结束的功能需求和近似候选搜索，没有完整房间尺寸或掩码。 |
| [Im2Pano3D 正文及验证](https://openaccess.thecvf.com/content_cvpr_2018/papers/Song_Im2Pano3D_Extrapolating_360deg_CVPR_2018_paper.pdf) · [SceneGraphNet §3](https://kalo-ai.github.io/papers/scenegraphnet/ICCV_SceneGraphNet.pdf) | 前者用局部 RGB-D 推断全景平面和稠密语义。后者在指定空间位置以图关系推断合适的类别。v6.9 把可见上下文和三维候选分开验证，家具量增加与实景位置命中必须同时报告。没有增加深度或外部训练。 |

## 验证与运行

锁定 v6.8 的同一 31 幅原图、O 和已保存的 F/C0，CPU 重放增加到 163 件，中位数 3→4，实际后方 28→58，最多新增 2 件的图片 13→8，零新增降为 1。增加的是 40 组、46 件，其中 6 组是留出通行带后的外围布局。全部新增组使用名义尺寸。受限空间缩窄尺寸分支有单元测试。重放增加来自用途及位置的机制调整。新版 V 和新版提示需要 GPU 另测，未在此重放中执行。

检查原图和 XZ 对照，旧厨房的孤立门得到备餐台、储物架和服务边柜，卧室从零新增成为收纳、灯和座位组合，石墙廊道仍为零。前两例的具体背面位置仍是推断。 [厨房重放](../outputs/functional_pano_v6_9_replay31_20261118_002_report/gallery/TbHJrupSAjP_636f342993354af99714f2f5881138c1/index.html) · [卧室重放](../outputs/functional_pano_v6_9_replay31_20261118_002_report/gallery/zsNo4HB9uLZ_ead481533f834704bd489d3d44b6a03a/index.html)

配对的 10 图中，同类计数交集从 18 增为 26，3D AABB IoU 0.10 与 0.25 的一对一匹配均为零。类别和方向有所改善，实际位置精度尚未证实。输出仍是一套相容的 360° 状态假设。 [审计数据及逐例对照](../../research/audits/functional_pano_v6_9_20261118/evidence.json) · [CPU 重放画廊](../outputs/functional_pano_v6_9_replay31_20261118_002/index.html)

31 例正式批次已准备。替换 GPU 节点名执行，同一命令支持续跑。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
run=qwen_edit_pano/outputs/functional_pano_v6_9_validation31_20261118_002
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_9.sh resume "$run"
```

正式结果出现后，同一评估脚本可重算早期基线和每个场景的差异。参考全景只在此处读取。

```bash
PYTHONPATH=. /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  research/audits/functional_pano_v6_9_20261118/verify.py \
  --root "$run" --output "$run/comparison.json"
```

每例 `completion/world_01/objects_aabb.json` 输出类别、相机系米制中心、整边 AABB 和来源。 `final_audit.json` 的 `visual_evidence` 记录原图线索位置和投影关联，`adaptive_completion` 记录已采用的区域用途、近似尺寸和不可行原因。 [启动脚本](../scripts/validate_functional_pano_v6_9.sh)
