# CauPano：观测锚定的确定性 SCM v1

本版本只生成一份对象世界状态，复用已有 Qwen3-VL + WildDet3D 的局部观测。没有训练、概率表、多世界采样、GT 世界输入或 panorama Adapter；旧源码和旧实验结果均不修改。

## 1. 运行

在项目目录执行。先用一个已有案例验证实际模型输出：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v1.sh run \
  qwen_edit_pano/outputs/anchored_scm_v1_case001 \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001 \
  --scene 2azQ1b91cZZ_499d247ee57b40c793ed54b50c8fb408
```

`run` 要求全新的输出目录，先 CPU 准备，再申请一张 GPU，最后 CPU 导出可视化。可重复传 `--scene` 选择固定的小批量。输出目录已存在时用 `resume`，不要再次 `run`。

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v1.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v1_case001

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v1.sh status \
  qwen_edit_pano/outputs/anchored_scm_v1_case001

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v1.sh report \
  qwen_edit_pano/outputs/anchored_scm_v1_case001
```

`status/check/report/prepare/intervene` 均不加载模型、不启动推理。只准备输入可将首条命令的 `run` 改为 `prepare`，随后 `resume`。

整个原跨建筑计划使用新的输出目录，省略 `--scene`：

```bash
CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v1.sh run \
  qwen_edit_pano/outputs/anchored_scm_v1_cross70_001 \
  --observations-from qwen_edit_pano/outputs/cross_building70_20261110_001
```

也支持普通观测/补全套件根目录作为 `--observations-from`，要求包含 `suite.json` 与 `scenes/ID/observation/`。只读取其中的局部 RGB、观测状态及其绑定文件，不读取之前的隐藏世界。换用全新 RGB 时，先使用现有观测入口完成 Qwen 2D / WildDet3D 观测，再传入其套件；本版本不重新估计已有观测。

默认使用源计划绑定的本地模型。可在准备时通过 `--model` 指定已有本地快照；默认 Python 为 `~/.conda/envs/qwen3vl/bin/python`，可用 `CAUPANO_QWEN_PYTHON` 覆盖。启动脚本禁止在线模型下载，使用 `srun --input=none`，逐场景 Python 遍历；在已有 Slurm 分配中直接运行，避免嵌套申请。

## 2. 输出与判断

入口：`输出目录/index.html`。各案例的 `gallery/ID/index.html` 包含局部 RGB、XZ 平面图、六方向投影、静态/交互式 3D、2:1 ERP 对象状态投影。灰色区域没有生成 RGB。

新增的 `gallery/ID/scm_explanation.html` 显示：

- 原始视觉线索、图像区域、证据 ID；
- 功能组、角色、假设与满足角色的实例 ID；
- XZ 关系和新增对象的假设朝向；
- 最终坐标上逐项计算的关系残差与机制来源。

每个案例 `scenes/ID/completion/world_01/` 下：

| 文件 | 含义 |
|---|---|
| `G_full.json` | 数值契约通过的唯一世界；不代表语义/真实物理认证 |
| `G_diagnostic.json` | 同一个世界存在未解决的问题；保留所有实例，不重采样 |
| `scm_trace.json` | E/F/V/R/X、父节点、输入输出哈希、固定 U、干预来源 |
| `final_audit.json` | 冻结观测、类别/尺寸/yaw 一致性、视野、关系残差、重复框与重叠提示 |
| `solver.json` | 每个连通分量的求解、回退及失败原因 |
| `observed_category_projection.json` | 原观测缺失类别的只读词典映射侧表；不改原对象 |
| `observed_category_status.json` | 原观测类别缺失及侧表仍未解决的情况；未接入 Adapter |

`complete_needs_review` 表示数值契约通过且没有明确未满足的 essential 角色；`diagnostic_only` 表示已构造并保存一份诊断世界。essential 角色未满足会作为功能结构内部的不一致记录，不为了过关强制增物。`failed` 是执行错误或未完成的模型响应，`blocked_observation` 是前置观测未完成。这几种情况不能混为一谈。没有新增对象可以是合法的模型决定，不能用它掩盖失败。

原跨建筑输入在本轮离线核对中有 70 个计划视角、66 个可用观测、4 个观测阶段阻塞。先前 64 个完整世界不代表只有 64 个观测可复用。新入口保留全部计划记录，阻塞项不替补；若之后修复观测，需要用新目录重新准备，不改变已绑定的输入。

模型调用的请求、原文、生成结束原因、验证错误与已接受阶段记录在 `completion/calls/`。输出截断直接标记失败，不以空数组重新采样。中断或失败后 `resume` 复用已接受的 F、实例清单和数值字段，只继续尚未完成的步骤。已有完整或诊断结果不自动重写；发现结果哈希被改变会停止。

## 3. 实际实现的 SCM

```mermaid
flowchart LR
  UF[固定溯因结果 U_F] --> F[功能组与活动角色 F]
  F --> V[实例选择与角色绑定 V]
  F --> R[功能空间关系与组布局先验 R]
  V --> R
  V --> X[程序计算的 XYZ / yaw / AABB]
  R --> X
  B[冻结观测与相机上下文 B] --> V
  B --> R
  B --> X
```

这是人为指定、可执行、观测条件下的隐藏世界构造模型，不是已识别的现实因果结构。共享 Qwen 权重属于固定机制实现，不声称各外生变量独立。

实际执行顺序：

```text
局部 RGB + 原有观测 O
  → E：仅从原图提取带区域的视觉线索
  → 溯因一次，固定 F：功能组、活动、角色、证据与假设
  → V：逐功能组提出实例清单 / 复用观测与已有实例
       → 同一世界内的身份复核 / 显式别名归并
       → 固定实例逐项映射类别、估计完整尺寸
  → R：组内相对布局与带实例 ID 的空间关系
  → X：整组初始化 → 分量联合 XYZ 求解 → 最终统一检查
  → 一份 G_full 或 G_diagnostic → CPU 可视化
```

图像用于溯因，不是物理 DAG 中“空间用途”的原因。F 的结构方程是固定的溯因根值 `F=U_F`，并允许被 `do(F)` 替换。随后：

```text
V = f_V(F, B, U_V)
R = f_R(F, V, B, U_R)
X = f_X(V, R, B, U_X)
```

V/R 仅访问声明的父节点和固定 B，不再读取图像或旧隐藏结果。V 是一个机制，内部逐组构造同一清单，不是跨世界采样。R 也逐组构造同一关系集合。所有数值尺寸在 V 中固定，使 R 和 X 能检查足迹可行性。

解码采用 greedy、固定每次调用的 seed，不以调用次数改变 seed。程序固定求解目标和破同值方式；跨硬件的模型浮点执行仍不能承诺逐 bit 一致。没有拟合外生分布，也不声称恢复照片对应的真实外生噪声。

## 4. 选择与身份

F 中角色的需要程度为 essential / ordinary / optional，但不是固定家具模板或数量配额。V 的每个角色必须有明确的实例绑定，或明确的未满足原因；每个新实例必须属于功能角色。观测对象和已提出的同一实例可满足多个角色，避免每个角色都强制买一件家具。

所有新 ID 由程序分配。模型只在组内使用临时 key，后续统一换成全局 ID。身份复核只能把明确重复的新实例指向已有 ID，不能发明新物体、合并观测对象或按同类别批量去重。别名链检查循环并同步更新全部角色引用。

类别复用现有完整名词短语映射。词典不能确定时只对该固定实体请求类别判断；不能映射则失败并保留日志，不默认 misc、不换成另一件家具、不静默删除。具体名称保留在 `raw_category/description`，模型输入类别仍用既有数据集表。

原观测类别可能本来就是 null。本版本坚持原对象完整相等；仅将词典可确定的类别放入外部侧表，冲突或未知仍保留未解决状态。侧表不自动变成 Adapter 输入，也不能据此宣称原冻结状态没有缺失类别。

没有单独的无约束内容扩展步骤。普通物品由 F 的普通/可选功能角色进入 V，再统一走 R/X/检查；不在求解结束后追加未检查的 extra 对象。

## 5. 几何和边界

组布局采用共享的 yaw 和局部 offset。程序旋转 offset，计算整组包围范围，再将整组初值放在原相机视野外。这样多个物体不会先独立分配到彼此无关的方向。组朝向和每个物体的局部 yaw 共同决定最终尺寸投影。

复用旧代码的相机视野检查和重叠提示，扩展其线性 XYZ 求解方式。旧 XYZ 求解器只提供单向最小间距，旧水平求解器冻结 Y；两者都不能直接承担本版本的区间相邻和朝向约束，因此新增独立求解文件，没有修改冻结求解器。

| 关系 | 可执行作用 |
|---|---|
| `on_top` | 子对象底部=父对象顶部，零间隙，XZ 足迹包含；子父均可为新物体，观测永远固定 |
| `beside` | 有上下限的框面间距，加另一水平轴的相对位置区间 |
| `level` | 明确选定 bottom/center/top 的 camera-Y 点差 |
| `offset` | 两对象相机轴中心差的三维区间 |
| `facing` | 从布局初值推导新对象 yaw；将最终目标中心约束在该朝向的 5° 锥内，并同步计算 AABB |

`facing` 的 5° 是显式求解容差，不是方向真值。物体 local +Z 为有效正面是一项需复核的假设；不会从观测 AABB 推断其正面。观测对象的尺寸、位置、类别、朝向和其他字段均不参与修改。

每个关系连通分量先用 HiGHS 查线性可行性，再用 SLSQP 最小化归一化平移量；保留全部原始约束检查残差，冗余等式只在求解内部降秩。平移信任域采用既有尺度策略的两倍对象/典型尺寸，不放大尺寸、不无限搬远来逃避冲突。分量不可行则完整回退，不声称其关系已满足。新引入的正体积 AABB 重叠会使相关移动分量回退；已有重叠保留为诊断，不能仅凭框重叠认证真实碰撞。

所有最终实例统一检查类别、完整尺寸与 yaw/AABB 一致性、身份、原视野、逐关系残差和不同名称的完全同框问题。没有任意“重叠豁免”接口。

限制必须保留：

- camera-Y 不等于已验证重力；`on_top` 是框级假设，没有 CAD、真实接触面或稳定性证明。
- 未知地面不会由最小 Y 或图像边缘自动填充。不以“没有支撑边”统计悬空率，也不强制支撑树。
- 所有新增框保守地放在原水平视锥外；本版尚不处理“原视锥内被遮挡的新增实例”。
- 语义错误、尺寸估计错误、相机姿态误差仍可能导致不合理结果。数值通过与合理世界需要分别复核。
- 没有引入检查器→R 的隐式反馈边。最终检查不偷偷改 F/V/R；本版的自动修正限于 X 内对既定关系的求解。

## 6. 可执行模型内干预

这是开发调试入口，正常生成不需要。`intervene` 只准备一个新目录；必须从已有保存世界读取事实 E/F/V/R/X，固定 B 和原 U。支持完整替换 F、V 或 R，只有后代重新执行，非后代直接复制，不靠重新 Prompt 模拟不变。

例如，对同一实例配置取消一个组内的空间关系，检查“只有 R/X 变化”的布局消融：

```bash
SCM_FACTUAL=qwen_edit_pano/outputs/anchored_scm_v1_case001
SCM_SCENE=2azQ1b91cZZ_499d247ee57b40c793ed54b50c8fb408

python - "$SCM_FACTUAL" "$SCM_SCENE" /tmp/caupano_do_R.json <<'PY'
import json,sys
from pathlib import Path
root,sid,target=sys.argv[1:]
trace=json.loads((Path(root)/'scenes'/sid/'completion/world_01/scm_trace.json').read_text())
r=trace['values']['R']
if not r['groups']:
    raise SystemExit('此案例没有新增组，无需做该关系消融。')
r['groups'][0]['relations']=[]
Path(target).write_text(json.dumps({'node':'R','value':r},ensure_ascii=False,indent=2))
PY

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v1.sh intervene \
  qwen_edit_pano/outputs/anchored_scm_v1_doR001 \
  --factual-root "$SCM_FACTUAL" --scene "$SCM_SCENE" --do-file /tmp/caupano_do_R.json

# do(R) 的所有下游均为程序计算，因而无需加载 Qwen 或 GPU。
CUDA_VISIBLE_DEVICES= \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python -m \
  qwen_edit_pano.world_pipeline.completion.anchored_scm_world_v1 generate \
  --root qwen_edit_pano/outputs/anchored_scm_v1_doR001

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v1.sh report \
  qwen_edit_pano/outputs/anchored_scm_v1_doR001
```

取消关系可能损害合理性，这只是机制消融，不是默认改善策略。`do(F)` / `do(V)` 需要用户准备符合契约的完整节点 JSON，并用 `resume` 执行下游本地 Qwen。干预不是可编辑文字的同义词，不是对现实住户行为的已验证反事实。

## 7. 离线验证与真实结果验证

```bash
CUDA_VISIBLE_DEVICES= MPLCONFIGDIR=/tmp/caupano_anchored_scm_v1_mpl \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_anchored_scm_v1 -q
```

测试只使用合成图像、固定 JSON 和 CPU 求解，覆盖契约、身份、类别、支撑/间距/朝向、冲突回退、冻结对象、截断、续跑、哈希、并发写入、干预与实际可视化器。不能把这些测试当作真实 Qwen 或跨建筑质量实验。

真实执行后优先看证据是否足以支撑 F、观测是否已满足角色、同义实例是否重复、关系理由和坐标是否一致。分别记录观测遗漏、功能过度假设、实例错误、映射问题、R 关系错误、X 不可行与工程失败，不以新增数量排名。比较功能机制时固定求解器和最终检查；比较几何机制时固定 F/V/尺寸。所有条件每张图只生成一份世界，不选最好候选。

## 8. 借鉴依据与代码

| 原文 | 本版借鉴 | 未照搬的条件 |
|---|---|---|
| [SD-SCM §3、Appendix A](https://aclanthology.org/2025.emnlp-main.107.pdf) | DAG 父节点限定条件机制，替换节点并重算后代 | 原论文的概率生成与反事实分布；没有称为真实图像噪声识别 |
| [Human-Centric §2–3](https://arxiv.org/html/1808.08473v1) | 活动组织对象角色，实例引用表达组合 | S-AOG 不直接当因果 DAG；不复现学习、MCMC 和已知房间先验 |
| [HSM §3.1、3.4](https://arxiv.org/html/2503.16848v3) | 功能组共享局部相对布局，组内联合摆放 | 预制 motif 库、网格支持区域及基于占用率增物 |
| [HOG-Layout §3.2–3.3](https://arxiv.org/html/2604.10772v1) | 显式父对象及垂直关系影响坐标 | 完整房间、力平衡或缩小对象高度来脱困 |
| [Holodeck §3](https://arxiv.org/html/2312.09067v2) | 语义关系编译成几何约束，初值作为软偏好 | 完整房间边界、资源检索和候选世界搜索 |
| [Diorama §3.2、Appendix A.6](https://arxiv.org/html/2411.19492v2) | 支撑/接触的独立检查与布局优化 | CAD 接触几何、深度/法向和已重建建筑；粗框不冒充真实网格 |
| [Function2Scene §4.2](https://arxiv.org/html/2605.30819v1) | 可执行检查、局部问题记录，避免只有文字承诺 | 专业需求 brief、persona 与完整架构；本版未加入 LLM 闭环修改 |

独立入口：`anchored_scm_world_v1.py`；契约：`anchored_scm_contracts_v1.py`；求解：`anchored_scm_geometry_v1.py`；解释可视化：`anchored_scm_visual_v1.py`。原 `flat_world_geometry`、类别名词映射、`assembly_presentation_visual` 和本地 Qwen provider 被复用。旧 `placement_program/content_completion/functional_relation` 及跨建筑结果均不写入。
