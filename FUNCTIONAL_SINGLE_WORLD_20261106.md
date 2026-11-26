# 单份世界：功能机制引导的场景补全

任务是从一张局部室内 RGB 和已提取的局部状态，输出一份与观测相容的周围 360° 对象世界：`G_full = G_obs ∪ ΔG`。只需合理假设，不要求恢复唯一真值；不训练，不生成多个候选世界。这里的“世界”是类别、实例、尺寸、位置、朝向及粗安装状态，不是补全后的真实感全景 RGB，也不是测量出的完整建筑模型。

本文为 AI 编写，应结合代码与实际输出核验，不能把方法假设或 CPU 测试当作真实生成效果的证明。

## 为什么可以简化

多解性说明隐藏真值不能唯一确定，不意味着每次应用必须输出多解。当前目标允许输出一份合理假设。因此可以去掉候选域、K 次选择、经验条件概率表、世界抽样和备选世界筛选，同时保留分阶段预测与数值布局。

这次不是把旧脚本的 `worlds=4` 改为 `worlds=1`：旧脚本内部依然会建立候选域并抽取一个世界。新入口直接预测一个功能计划，将其中全部装配展开为同一份对象库存，再生成这一份库存的布局。

“单世界”也不等于“一次大模型调用”。分阶段生成更便于保持类别、身份、安装和数值字段正确；它们是同一份世界的不同字段，不是多份备选世界。所有实际 Qwen 请求采用 `do_sample=false, num_beams=1, num_return_sequences=1`。固定 greedy 策略不承诺跨硬件逐位一致，也不等于联合全局 MAP。

## 结构与执行

假设的场景形成关系是“空间用途/活动功能 → 功能装配 → 对象构成”，布局还取决于对象尺寸、安装及空间条件。它是设计的功能机制假设，不是从一张照片识别出来的现实因果图。不推断住户生活历史。

实际计算流程：

```mermaid
flowchart TD
    O[局部 RGB / 冻结 G_obs / 相机参数] --> P[Qwen：一个功能计划 P]
    P --> E[Qwen：依次展开每个共存装配的对象库存]
    O --> E
    E --> C[程序：校验类别、身份声明与粗安装 / 合并库存 E]
    C --> S[Qwen：全库存的尺寸]
    S --> T[Qwen：固定方位下的分组位姿字段]
    P --> T
    O --> T
    T --> X[程序：固定库存与尺寸的数值布局求解]
    O --> X
    X --> V{数值检查}
    V -->|通过| G[G_full = G_obs ∪ ΔG]
    V -->|失败| D[G_diagnostic / 原库存与错误记录]
    G --> R[平面图 / 原视角投影 / 六方向 / 2:1 ERP框投影 / 交互3D]
    D --> R
```

1. **观测冻结。** 复用既有五张图的 Qwen→WildDet3D 观测，不重新检测；绑定图像、相机及全部观测文件的哈希。只复制观测，不复制旧补全或旧提案。
2. **一个功能计划。** Qwen 提出一个不确定的房间用途和若干共同存在的装配，如家具使用区、收纳和日常物品延伸。每个装配给出功能、简短意图、可见参考和一个相机方位 `left/right/rear`。同功能的多个装配可以共同存在；后方没有数量配额。
3. **展开对象。** 每个装配只生成一份对象列表。后续请求看到整个功能计划及已提交库存，避免每个装配都重新猜整间房。所有装配的对象共同保留，不在它们之间投票择一。每条记录代表一个实例，类别数字必须来自现有数据集类别表；具体物体类型另存于 `variant`。
4. **粗安装。** 不要求预测完整依赖关系图。为了执行几何，仍需明确 `floor/wall/ceiling/free` 或 `top/seat/shelf/hang` 与宿主。靠墙不等于挂墙。缺失安装字段不自动解释为自由放置；`free` 只能是显式独立位姿假设。新宿主与其物品在同一装配中共同提出，宿主也可以是合适的已观测实例。
5. **数值几何。** Qwen 先预测所有对象的完整尺寸，再填写相对组原点或宿主的坐标、朝向和距离。共享原有数值求解器处理支撑、视锥与重叠等框级约束。每组方位绑定到本次计划，不抽取方向。求解器可以调整固定对象的位姿；这不是生成另一套语义世界。
6. **诚实导出。** 原观测前缀必须逐对象相同；新增 ID 和类别必须与冻结库存完全相同。几何失败保留单份库存及诊断状态，不删除对象、不换库存或重抽到成功。页面区分通过数值检查的世界和失败诊断。

用公式写实际预测关系：

```text
P = f_plan(I, O)                         一个功能计划，包括共存装配及方位
E_j = f_objects(I, O, P, E_<j, A_j)       当前装配的一份对象清单
E = union_j E_j                         所有共存装配的对象联合
S = f_size(E)                           固定完整尺寸
T = f_pose(I, O, P, E, S)                一份类型化位姿字段
X = Solve(O, P, E, S, T)                 固定库存的数值布局
G_full = O union World(E, S, X)           一份对象世界
```

功能计划是后续对象与方位预测的实际输入，而且各装配均由程序展开；不是最终状态完成后附上的解释文字。但这只能说明功能机制进入了计算，不能单凭代码依赖就证明真实因果性。当前新实现不估计存在概率、无条件概率表，不将大模型自述置信度伪装为概率；也不宣称完成了经过验证的因果识别、反事实推断或后验推断。可称“功能机制引导的单假设补全”。

## 联网核验的借鉴与界限

| 工作 | 核验内容及采用的启发 | 不能据此声称 |
|---|---|---|
| [Holodeck，CVPR 2024](https://yueyang.ai/holodeck/) | 多个专门的 LLM 模块提出内容与空间关系，数值优化布局；借鉴语义规划与几何执行分工 | 它是文本驱动环境生成，不是本项目单图隐藏世界推断的实验证据 |
| [Open-Universe Indoor Scene Generation，§5](https://arxiv.org/html/2403.09675v1#S5) | 作者发现直接生成程序易稀疏、易出错，拆成场景描述、对象声明、关系声明；支持“一个结果仍可分阶段” | 不照搬其不断补物体直到达到目标密度的循环，也不要求填满房间 |
| [Human-centric Indoor Scene Synthesis Using Stochastic Grammar](https://arxiv.org/abs/1808.08473) | 功能、对象组合和可供性启发装配结构；同一组合中的对象共同构成场景 | 原方法学习分布且使用 MCMC，不能说它验证了本方法免训练、取消抽样后的性能 |
| [Holistic 3D Scene Parsing and Reconstruction from a Single RGB Image](https://arxiv.org/abs/1808.02201) | 结合功能、几何、物理与图像观测，启发分开检查语义与几何 | 原方法有分析合成观测匹配与 MCMC；本实现没有相同的渲染似然、CAD 重建和物理验证 |
| [SD-SCM / Language Models as Causal Effect Generators](https://aclanthology.org/2025.emnlp-main.107/) | 规定因果结构、LM 提供条件机制；提醒区分所规定的模型与现实因果识别 | 本单点预测实现没有其分布抽样与反事实流程，不应套用它的概率与因果效应结论 |

因此，简化符合当前输出目标，但“更少抽样”本身不保证更合理或更多物体。实际还需检查语义重复、物体种类与全景范围、尺度和支撑等。

## 执行

独立入口：`scripts/functional_single_world.sh`；实现：`world_pipeline/completion/functional_single_world.py`。原 v13、其它简化实验及旧输出保留。输出目录必须未存在。以下会处理既有五张局部输入，**每张图只输出一份世界**，不是为一张图生成五个候选。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/functional_single_world.sh run \
  qwen_edit_pano/outputs/functional_single_world_20261106_001 \
  qwen_edit_pano/outputs/local_observation_fixed_002
```

不必设置旧版 `CAUPANO_WORLDS`、`CAUPANO_DRAWS` 或候选接口变量；本入口没有这些操作，旧变量不会影响它。只使用本地 Qwen，不需要 API Key。本轮不重新运行 WildDet3D。

查看：

- `outputs/functional_single_world_20261106_001/index.html`：五场景总览和各场景可视化入口。
- `report/<scene>/views/index.html`：局部原图、状态平面图、投影、六方向、2:1 ERP 状态框投影和交互 3D。观测蓝色，合法类别新增同为橙色，未映射观测红色；标签包含实例编号、类别数字和名称。ERP 不是新生成的全景照片。
- `scenes/<scene>/completion/functional_plan.json` 与 `inventories.json`：这一个计划及其逐装配库存。
- `scenes/<scene>/completion/world_01/semantic_world.json`：唯一语义库存；`numeric_review.json`：数值检查。
- `scenes/<scene>/completion/world_01/G_full.json`：通过数值检查的唯一状态；检查不通过时保存 `G_diagnostic.json`。
- `generate.log`、`report.log`、`scenes/<scene>/completion/error.txt`、`completion/calls/`：阶段日志、原始回复、解码配置和有上限的局部字段纠错记录。失败会返回非零退出码。

CPU 重建页面：

```bash
bash qwen_edit_pano/scripts/functional_single_world.sh report \
  qwen_edit_pano/outputs/functional_single_world_20261106_001
```

若作业中断，使用同样 GPU 资源运行：

```bash
srun -p debug --nodelist=GPU3 --nodes=1 --ntasks=1 \
  --gres=gpu:1 --cpus-per-task=4 --mem=48G --qos=normal --time=04:00:00 \
  bash qwen_edit_pano/scripts/functional_single_world.sh resume \
  qwen_edit_pano/outputs/functional_single_world_20261106_001
```

`resume` 跳过已有总结的场景，包括已记录的失败；仅接续尚未形成总结的场景，原始请求缓存需完全匹配才复用。它不会自动重试失败世界或重复抽取。代码或绑定观测改变后，须保留旧目录并用新目录运行。

## 验证与已知边界

CPU 测试使用明确的合成模型回复，覆盖 greedy 配置、同功能装配共同展开、非法类别与可见身份声明、短纠错上下文、固定方向、观测和库存无损、所有可视化、空增量、数值失败诊断和续跑缓存。日志见 `research/audits/functional_single_world_20261106_001/CPU_tests.log`。真实五图另做 prepare/check 预检，不调用模型。测试只能证明程序遵守接口与执行逻辑，不能证明 Qwen 会输出更好的内容。

原五图的观测共 45 个对象。厨房上游仍只检测出三个吧凳；本入口冻结这些预测，不会自动修复图片中可见的中岛或橱柜漏检。`visible_coverage_notes` 只用于记录这类问题。`observed_match` 校验也依赖模型身份声明，并非可靠的语义去重器；声明正确不代表真的没有重复。

不设后方配额、不按最低需求裁剪库存，不强求每个方向都有物体。方位是假设，不是已知墙体。装配上限 8、每装配 24、总新增上限 64 都是回复/资源容量，不是目标数量；超过上限会明确失败，不静默截断。空装配或空库存合法，但若真实结果明显稀疏，应分析本次计划与库存，而非在后台重新生成直到物体变多。

支撑仅为框与简化支撑面的代理，`complete_needs_review` 仅表示这一份状态通过了声明的数值检查；不表示语义、真实物理、房间边界、通行或功能可达性已全部验证。尚未执行真实 GPU/API 生成；新方法质量须由用户运行后的结果判断。
