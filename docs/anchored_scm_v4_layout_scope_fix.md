# v4：修复布局实例作用域与空间区域误入对象表

## 实际错误

来源：`outputs/anchored_scm_v3_case001`，场景 `2azQ1b91cZZ_499d247ee57b40c793ed54b50c8fb408`。

v3 已完成 E/F/V，提出 closet、bathroom、picture frame。失败发生在 `R_group_1`：

- 当前组有 `new_g01_000`、`new_g01_001` 两个新增候选，第一次回答只给前者 offset，报 `Missing offsets; never silently drop an instance`。
- 格式重试给出的 offsets 全是 `obs_003` 至 `obs_006`，违反冻结观测和当前组新实例的契约，报 `Provide each local new instance offset once`。
- 两份回答分别为 602 / 556 tokens，都以 EOS 正常结束，预算 6144；不是截断、OOM 或 Slurm 故障。
- 第一次回答还把 bathroom 放到桌上，并提出移动观测桌椅的关系。布局输入包含完整 F、V 的角色绑定和观测，模型混淆了“活动涉及哪些对象”与“当前允许移动哪些对象”。完整列表的枚举与语义关系又由同一回答生成，造成漏项和作用域错误。

另一个已确认问题：`bathroom` 在项目词典中被归入 40（misc）。v3 直接接受词典映射，绕过了只有词典不命中时才调用的实体类型判定。**合法类别编号不证明该词代表物理对象。** 浴室作为空间区域不能拥有一个被放到桌上的物体框。

旧测试主要验证单组固定列表，缺少本次“两组、新旧实例混合、空间区域与对象混合”的实际回归。这是之前接口和测试覆盖的不足。

## 修复方式

保留 v3 的完整场景提议、功能机制与原 R/X 几何契约。没有放宽冻结观测、遗漏实例或无效关系的校验，没有把错误回答删几行后冒充通过。

### 1. 程序持有布局对象身份

```text
每个含新增物体的功能组
  → R_seed：选择一次组布局先验，不输出 ID 或物体列表
  → 程序逐个指定 FIXED_NEW_INSTANCE
  → R_place：只返回该实例的 offset、yaw 和其出发的关系
  → 程序写入 offset.id 与 relation.a
  → 使用原布局契约检查完整组，再进入原 X 求解器
```

每次位置请求仍包含组内全部成员、固定观测、已提交位置和关系，保留组合布局上下文。模型不再负责生成可移动对象名单。关系目标 b 仍需从真实实例 ID 中选择，关系必须通过原来的支撑、朝向、引用和环路检查。

R 不再接收整份角色 fulfillments 作为移动对象列表；输入明确划分当前新增成员和固定观测锚点。新提示使用字段定义，没有可直接照抄的 `[0,0,0]` 布局与 `explicit camera-Y hypothesis` 模板值。

### 2. 先判断实体类型，再映射训练类别

所有新增候选都进行 `V_entity_kind_ID` 判定，词典能直接映射的名称也一样：

- physical_object：继续原训练类别映射、尺寸估计和对象布局。
- spatial_region：将原候选及类型理由明确保留为 `spatial_hypotheses`；不创建物体框，不自动替换为厕所、洗手台等未提出的物体。
- uncertain：保留该阶段记录并报告语义未决，不猜一个类别继续布局。

判定考虑完整词组和功能上下文，不使用 bathroom 关键词黑名单。例如 bathroom cabinet 可以是物体；closet 可能指储物家具或步入式房间，需要看描述。模型类型判断仍可能错误，不能宣称已经认证语义正确。

这一步是从场景内容假设到物理实例表的类型转换，不是为了增加成功率删除合法物体。原提议、类型判定、区域假设、原提议数量和最终实例数量均可追溯，解释页也显示被识别为区域的候选及原因。

### 3. 复用有效计算，重算改变的机制

新增 CPU 入口 `repair`：

- 校验旧 v3 绑定源码、输入、观测，以及已有请求、实际接受的响应和 EOS。
- 只登记 E/F 和 V 的已接受请求；不导入旧 R 回答，包括旧 R_group_0。
- 执行时仅在模型、解码条件及完整请求签名一致时复用缓存；输入改变就重新执行该请求。
- 新实体类型判定与新 R 协议必须执行。区域不再进入对象表后，受影响的角色读出也需重新计算，不能复用旧引用集合。
- 正确处理曾经经过格式修正才接受的响应，复用实际被接受的尝试，而不是误拿第一次无效回答。

不会重跑 Qwen 2D 或 WildDet3D，不修改旧目录。复用不代表 E/F 内容已通过人工审查；本次 F 对酒店、浴室等有较具体的未见假设，仍需在画廊中检查其依据。

## 当前案例执行

新目录经 CPU 准备后，直接运行：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v4.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v4_case001
```

结果入口：`outputs/anchored_scm_v4_case001/index.html`。蓝色为冻结观测，橙色为新增物体。解释页增加实体类型及空间区域记录。ERP 仍是对象状态投影。

中断后再次执行同一条 resume 即可，从尚未接受的具体阶段继续。

查看状态或重新制作画廊：

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v4.sh status \
  qwen_edit_pano/outputs/anchored_scm_v4_case001

bash qwen_edit_pano/scripts/complete_anchored_scm_world_v4.sh report \
  qwen_edit_pano/outputs/anchored_scm_v4_case001
```

如需另建一个独立修复目录，使用全新路径：

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v4.sh repair \
  qwen_edit_pano/outputs/anchored_scm_v4_case002 \
  --repair-from qwen_edit_pano/outputs/anchored_scm_v3_case001

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v4.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v4_case002
```

新观测使用 `run NEW_ROOT --observations-from SOURCE`。不要对原 v3 目录执行新版本。

## 验证

```bash
CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_anchored_scm_v4_mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_anchored_scm_v4 -q
```

使用固定 CPU fixtures 和本次真实回答，不执行模型推理。覆盖真实漏项和观测 ID 错用、两组完整枚举、类型判定不被词典绕过、区域明确留档、支撑约束、正确缓存复用、改变输入重算、有效格式修正的恢复、逐实例失败续跑、观测冻结、XYZ/朝向求解，以及橙色新增对象的真实可视化输出。

离线测试验证程序接口和链路；真实 Qwen 输出的类型、功能与布局质量仍须运行后检查。本版不训练、不采样多个世界、不接全景 adapter。
