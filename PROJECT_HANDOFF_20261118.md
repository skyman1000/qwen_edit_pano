# CauPano 项目交接（2026-11-18）

**本交接文档由 AI 生成，项目代码也主要由 AI 生成，文档、代码和既有结论均可能错误。
接手者必须结合真实源码、输入、日志和输出独立思考、核验与判断，不要直接相信摘要，
不要为了修改而修改，也不要把程序跑通等同于推理和布局合理。**

## 目标与边界

- 项目：`/data-nfs/gpu1-2/u13529658780/DIT360/qwen_edit_pano`。
- 从**一张局部室内 RGB**及其估计观测 O，推断周围未见区域，生成**一个丰富、合理、
  与原图相容的 360° 三维对象世界**：`G_full = O ∪ ΔG`。隐藏世界不唯一，不恢复唯一 GT。
- 对象主要输出：**训练类别 ID/类别名、相机坐标三维中心、三维 AABB 完整尺寸**。
  原点是原相机，X右/Y图像上/Z前，单位米；尺寸是完整边长，不是半长或固有轴尺寸。
  不预测物体朝向；图上只显示编号和类别，不放长描述。
- 新增必须在训练类别表中，并排除 **36=furniture、39=objects、40=misc**；不新增自定义 ID，
  不把无对应类别的书/杯/花瓶硬映射成别的物体。类别表：
  `qwen_edit_pano/data/gt_world_supplement_v1/vocabulary.json`，绑定官方 MP 类别映射。
- O 是估计值、允许为空；有 O 时其对象和相机逐字段冻结。已有泛类/未知 O 保留并标明，
  不能套用新增类别限制删除或篡改它们。新增对象不能成为原始视觉证据。
- 不额外训练、不估计世界概率、不做多世界/MCMC；不设置补物或后方配额。
  位置尺寸近似合理即可，不假设完整墙面、房间壳、准确地面或强制支撑树。
- GPU、Qwen/WildDet、API 推理由用户执行，节点由 `CAUPANO_SRUN_NODE=GPUX` 指定。

## 当前真实方法

`RGB → Qwen3-VL 可见对象/二维框 → WildDet3D 估计 O → 功能溯因 F → 联合配置 C
→ 程序编译 XYZ/AABB → 一次实际 XYZ/XZ/RGB 复核 → 完整推断清单修订 → G_full/可视化`。

人工构造骨架为 `F → C → X`：F 表示空间用途/活动及视觉依据和假设；C 表示功能组合、
具体实例和必要关系；X 执行绝对中心、实体相对偏移或粗框顶面支撑。组没有坐标变换。
这是借鉴 SCM 的可执行条件机制，**没有识别或验证真实室内因果结构**。图像到 F 是
推断方向，不能说图像在真实世界中导致用途。固定 seed 也不等于识别了外生噪声。

最新入口是 **v6.3.1**：`world_pipeline/completion/functional_pano_*_v6_3_1.py`。
复用冻结的 v6.3 几何编译和短标签渲染、v6.1 Qwen 本地解码。模型输出 `new_objects`
（仅推断实例），选择允许类别名称，程序按固定表查整数 ID；O 仅为只读参考。
复核返回同一推断清单的完整修订，按稳定 hidden ID 替换，不追加重述清单。

## 当前结果与本轮修复

- v6.3 原运行：`outputs/functional_pano_v6_3_validation21_20261117_001`。
  7 建筑、21 独立局部视角，最终 **10 完成、11 失败**。完成不代表人工质量通过。
- 失败根因：9 例把观测重述进新增清单，1 例物理位置依赖成环，1 例新增禁止泛类。
  不能把所有 category 39 报错都当成真正新增类别错误。
- v6.3.1 明确增量字段和只读观测、类别名称选择、仅隐藏实例的复核输入、具体环路径反馈。
  保持类别限制、观测、坐标公式不变；不自动删物、重映射泛类或猜测解除依赖环的坐标。
- 新修复目录：`outputs/functional_pano_v6_3_1_validation21_20261118_001`。
  保留 10 份成功世界，复用失败例有效 F；有效初始 C 经重验后仅续跑复核。
  **继承结果不能当作新机制改善的证据。**
- 11 项 CPU 测试通过；尚未执行 v6.3.1 真实模型推理，语义/功能/空间质量仍待验证。

## 执行与核查

新修复目录已经准备，直接执行（替换 GPUX）；中断后同一命令续跑：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/validate_functional_pano_v6_3_1.sh resume \
  qwen_edit_pano/outputs/functional_pano_v6_3_1_validation21_20261118_001
```

查看批次 `index.html`、`batch_results.json`、各组报告；失败看各 scene 的
`completion/error.txt`、`last_failure.json`、`calls/` 原始请求/响应。
输出在 `completion/world_01/`：`G_full.json`、`objects_aabb.json`、`scm_trace.json`、
`final_audit.json`。画廊含 RGB、XZ、静态/交互 3D、ERP **状态投影**；未接入 RGB 全景
生成 adapter，不能当作生成照片或使用 GT 完整状态的全景实验。

源码/输入/计划/导出有哈希绑定，不修改冻结模块、不覆盖旧结果；改进需独立版本。
修复证据：`research/audits/functional_pano_v6_3_1_fix_20261118/`；前轮文献分析见
`research/audits/functional_pano_v6_3_20261117/REPORT.md`。后续优先核对真实新结果，区分
观测遗漏、功能假设、对象选择、类别、布局与工程协议问题，避免围绕单例反复堆限制。
