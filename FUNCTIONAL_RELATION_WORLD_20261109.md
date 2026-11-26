# E1b：功能关系复核与水平位置落实

本说明及代码由AI编写，需要结合实际结果核对。v1和E1源码、输出保持原样；本分支是待检验的受控实验，不预先宣称质量改善。

任务不变：由一张局部室内RGB的观测，保留可见对象，提出一份合理的周围360°对象状态，`G_full = G_obs ∪ ΔG`。不训练、每图一个世界、类别在项目表内，不要求唯一隐藏真值或完整对象依赖图。

## 这次改什么

上轮E1出现边桌在扶手椅上、餐椅在餐桌上等关系，数值上满足关系却不符合所假设的正常共同用途。为隔离这一问题，本轮从**原v1**出发，冻结O、F、物体清单、类别、尺寸、朝向及原Y，只调整新增对象的X/Z。它不是在有问题的E1结果上继续叠加修改。

运行流程：

```mermaid
flowchart LR
  V[v1保存的O/F/对象与初始位置] --> P[模型提出稀疏水平功能意图]
  P --> C[字段与数值语义检查]
  C --> R[另一次模型调用复核用途与关系]
  R -->|明确allow| L[程序检查线性可行性]
  R -->|reject/uncertain/缺失| K[不执行对应意图]
  L --> Q[最小平移计算同一世界的XZ]
  L -->|不可行| K
  Q --> G[重算原视野外与新相交检查]
  G --> W[唯一G_full与逐步审计]
  K --> W
```

两次调用使用同一个本地Qwen，每次构造新的提示上下文；复核不是独立模型或真实测量。程序只执行明确allow的意图，缺失、重复ID、reject和uncertain均不进入求解。因此复核会实际影响坐标，而非追加解释文本。模型仍可能两次判断都错，输出始终保留 `semantics_verified=false`。

关系可以为空，不强制每个对象有关系。当前水平接口有两种：

- `beside`：沿相机X或Z的有符号方向，完整AABB间隙处于指定[min,max]米；另一水平轴的中心偏移也有区间。它同时限定分离与邻近，不是只有最小间隙。
- `relative_window`：a中心减b中心的X/Z分别处于指定区间。这是有符号中心偏移矩形，不是欧氏距离、框间距或物体自身朝向。

每条意图有简短用途说明，供复核检查；用途文字本身没有数值权重，不作为概率或正确性证据。类别数字保持报告接口，模型依据具体实体名称理解用途。

程序先用HiGHS检查关联分量的线性约束是否可行，再用SLSQP最小化同一世界中新增对象的归一化平移平方和。所有原关系均复查残差；重复等式取独立基参与求解。可行点只是数值初始化，不导出为另一世界。

继续使用E1的视锥外半空间证书及按尺寸计算的平移范围，不引入房间边界。观测绝不移动。调整产生原来没有的AABB相交时，移动分量保守回退；原有相交不全局排斥。本轮没有新的“containment”豁免，因而某些可能合法的新相交也会被回退，需按审计解释，不能当真实碰撞认证。

固定Y是本次对照条件，不代表高度已正确。本轮不能修复初始尺度或高度错误；如果原问题主要在Y或尺寸，应保留诊断，不冒充已经解决。没有加入墙、地板、相机高度假设、家具数量或方位配额。

## 运行

默认复用之前25图的v1世界，并绑定已完成E1作为第三方方法对照。使用本地Qwen，不需要API Key，不重新执行WildDet3D。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
CAUPANO_SRUN_NODE=GPU3 bash qwen_edit_pano/scripts/refine_functional_world.sh
```

可修改 `CAUPANO_SRUN_NODE`，或用 `CAUPANO_SRUN_PARTITION` 修改默认debug分区。脚本自动创建新的唯一 `outputs/functional_relation_时间_随机串/`，不覆盖旧实验。默认1卡、48G、4小时；已在GPU allocation中则直接运行，不嵌套申请。

25图里原有13图存在相交候选，才进入关系阶段；每图至多2次文本模型调用，空提案只调用1次，其余12图保持原属性且不调用模型。触发与否不是语义质量判定。每图仍只输出一个世界，三列是不同方法对照。

只做CPU准备和绑定校验：

```bash
bash qwen_edit_pano/scripts/refine_functional_world.sh prepare \
  qwen_edit_pano/outputs/functional_relation_prepared001
```

续跑未完成场景，或仅重建可视化（替换为日志输出的实际目录）：

```bash
bash qwen_edit_pano/scripts/refine_functional_world.sh resume qwen_edit_pano/outputs/你的输出目录
bash qwen_edit_pano/scripts/refine_functional_world.sh report qwen_edit_pano/outputs/你的输出目录
```

已完成结果连同审核文件校验后复用；不会反复尝试到“更好”为止。记录为backend_failed的合法原世界也会缓存并导致整体退出1；确认环境恢复后用新目录重跑。进程中断、没有完成摘要的场景可直接resume。调度/GPU失败保留真实退出码，仍尝试报告现有结果。

自选另一份完整v1结果（默认仅作两列对照，第四参数可绑定匹配的E1结果）：

```bash
bash qwen_edit_pano/scripts/refine_functional_world.sh run \
  qwen_edit_pano/outputs/functional_relation_custom001 \
  qwen_edit_pano/outputs/placement_validation25_20261109_153318_nb06mU/worlds \
  qwen_edit_pano/outputs/joint_translation_20261109_185527_1xNtuY
```

第四参数写 `none` 可不加入E1。源码、输入、原F、三方初始世界不匹配时在生成前停止，不拼接不相容的对照。

## 可视化与输出

- `index.html`：进入 `report/threeway.html`，v1/E1/E1b同尺度并列；各卡片包含原RGB、平面图、六方向投影、3D及2:1ERP框投影。
- `report/focus.html`：仅新增对象的同尺度放大三列对照，保留原相机坐标。蓝色观测只是此页不显示，实际G_full全部保留。
- `scenes/<id>/completion/intent_plan.json`：原意图与字段校验错误。
- `completion/semantic_review.json`：逐意图allow/reject/uncertain、实际放行ID、调用错误。
- `completion/world_01/joint_translation.json`：执行的关系、可行性结果、分量回退、逐对象前后坐标。
- `completion/world_01/G_full.json`：唯一最终世界，后续以这里的坐标为准。
- `report/paired_review.json`：人工语义和布局评分默认null；重建报告保留用户已填值。

标签沿用编号+类别数字与名称。观测蓝色、表内新增橙色；可映射类别不另加颜色。ERP是框状态投影，不是全景照片。

判断时先看审核是否拦截了不合适的意图，再看放行后的位置是否合理、是否损害原布局。新增109个应保持不变；空提案、全部拒绝或回退都不算质量改善，AABB相交减少也不是唯一指标。

## 验证与研究边界

CPU测试使用合成回复、受控几何及真实渲染接口，不加载生成模型。覆盖数值区间、审核拦截、错误/空结果、固定属性、线性冲突、可见性、新相交回退、缓存、三列共享范围、类别标签、ERP比例和模拟调度失败。

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MPLCONFIGDIR=/tmp/caupano_single_world_mpl \
  /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_functional_relation_world -v
```

这25图仍是开发回归集，固定库存试验不能证明F对对象类别生成的因果贡献，也没有估计对象存在概率。该分支测试布局机制是否改进，不是已识别现实SCM。真实效果需用户运行后配对核验。

文献依据及本轮修改原因见 [E1结果复核](JOINT_TRANSLATION_RESULT_REVIEW_20261109.md)：借鉴功能组合、关系先核验后优化的顺序，适配为不训练、可空关系和单世界；未移植相关论文的建筑条件、多布局搜索或训练过程。
