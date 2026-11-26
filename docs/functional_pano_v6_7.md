# CauPano v6.7 场景功能与空间可行性联合补全

从单张室内局部 RGB、同视角估计对象和针孔相机条件生成一套 360° 三维对象状态。状态包含冻结的可见对象，以及在原图条件下可解释的视锥外三维对象。原点在相机，X 向右、Y 向图像上方、Z 向前，单位米。

## v6.6 正式结果

| 指标 | v6.5 正式批次 | v6.6 正式批次 |
|---|---:|---:|
| 成功导出 | 21/21 | 21/21 |
| 有布局缺口 | 5 | 1 |
| 新增对象 | 49 | 75 |
| 每例中位数 | 2 | 3 |
| 零新增 | 3 | 0 |
| 实际角域左、右、后 | 25、13、11 | 30、20、25 |

v6.6 的 75 个新增全部在原视锥外。首阶段贡献 58 个，细节阶段贡献 17 个。检查全部 21 份原始 E 回答，次要功能组一项都没有提，17 个实际加入的台面物中有 8 个植物、7 个灯、1 个靠垫和 1 个电器。样本覆盖与总数增大是真实的，丰富性目前主要来自有限的候选类型。另外 22 条拒绝中，11 条由留空或通行规则触发，7 条为词表外类别，4 条是错误的配件字段。增加随机点或碰撞搜索次数只能处理其中一部分。 [v6.6 正式结果](../outputs/functional_pano_v6_6_validation21_20261118_001/results.json) · [逐例审计和重放](../../research/audits/functional_pano_v6_7_20261118/evidence.json)

- **浴室。** 前向可见浴缸、长镜面与石雕墙。旧 F 将左区解释为梳洗、右区解释为装饰墙，C0 的 `wooden vanity` 和 `marble relief sculpture` 都无法通过词表，配件也用了嵌套组结构。最后只有门。左区可讨论独立的洗手盆、镜子及取放毛巾位置。画面中已出现的镜面和梳洗家具不能用来证明侧面存在另一套，是否增加仍须独立判断。装饰墙上的石雕超出词表，右区缺口需要保留。 [原图与布局](../outputs/functional_pano_v6_6_validation21_20261118_001_report/gallery/QUCTc6BB5sX_aa4555c7a8b54cd5a6934af560815e2f/index.html)
- **健身区。** 原图可见器械、柜体和窗。旧版生成了右窗和左画，后区尝试的 `armoire` 不可导出。场景功能有很强证据，后方是否存在第二台器械只有条件假设。补全应把运动区、器材收纳、站立空间和现有器械区分开。 [原图与布局](../outputs/functional_pano_v6_6_validation21_20261118_001_report/gallery/QUCTc6BB5sX_6d248793056c4499acdad8d928269045/index.html)
- **零观测。** 三例分别输出 2、4、1 个物体。法式门廊的 RGB 仍有门、壁灯和前方房间线索。另一例是缺乏家具证据的石墙、柱体和木地面，旧版却外推了两件储物家具，再加两盆植物，证据偏弱。木门槛近景只有一个推断门，少物体符合证据强度。对于后两者，应先推断是否存在独立可用的活动区，然后才考虑物体。 [石墙场景](../outputs/functional_pano_v6_6_validation21_20261118_001_report/gallery/pLe4wQe7qrG_d7d0e431bbfa40429a561060150f24cb/index.html) · [门槛场景](../outputs/functional_pano_v6_6_validation21_20261118_001_report/gallery/pLe4wQe7qrG_530f8e4126b14082a5c4ff6c3f6ae7cd/index.html)

## v6.7 的计算机制

`原图、估计 O、相机 → F 区域功能 → C0 主组合 → X0 主布局 → U 可执行功能和支撑位 → R 选择 → X1 联合放置`。

1. F 同时检视原图和 O。所有像素都是前向证据，其他角域是推断。允许空 O，有线索时仍可提出功能。每项附加功能引用具体可见线索索引，或者明确为背景假设。禁止使用当前生成物当作原始证据。类型、来源和物体原始字段沿用项目冻结契约。
2. U 检查各角域已经落地的主组和功能形成情况。为合理的功能缺口生成有限可执行选项，例如梳洗对应洗手盆和镜子，备餐可对应台面与台面小电器，餐厅服务对应边柜或独立备餐桌，健身对应有站立空间的设备。室内用途判定、区域语义和当前群组共同限定候选。低线索的建筑场景、通行区和未知区有更少的隐含选项。补全所用类别必须在既定词表。方案把原始前向同类物体数一起给模型，便于识别重复实例。
3. R 根据原图、估计观测、主布局和机会表选择实际有意义的功能。返回候选 ID、可用备选 ID 及具体理由。程序对错区或混用功能的 ID 进行检查。每个提出并获选的组合都要在 X1 与其他获选组合一起重新检验，模型可以返回空列表。新增数量来自用途与空间，不设最低补物数。
4. X1 在每个活动区的多组角度、径向样本内求候选，把原有观测和已落地的主组作为固定占位。检查完整 AABB 视锥排斥、房间尺度代理、碰撞、支持接触、活动区域一致性。为梳洗、柜体、运动设备等保留一块近似的使用空间。用宽度 8 的有限搜索保留多个新组的备选姿态，优先满足模型选中的功能，再依据备选顺序和位置代价取解。部分冲突会留下可查的未实现项。使用空间是局部占位代理，真实墙面、门扇开启和连通可达性仍需量测或房间壳。
5. 台面细节按承托物和用途共同开放。低台面可提供浴巾，卧室低柜或床面可提供衣物，灯、电器和可摆放植物仍按对应功能及体积检查。每个选项使用实际已落地的宿主，审核底面包含和上下接触。推断墙挂毛巾带有单独的承托假设。真实装饰物类型仍受训练词表限制。

这里的因果结构是可执行的机制假设。改变区域用途、去除承托物、改变路径占位，会改变下游的功能选项和布局。图像到 F 是从局部证据反推活动。单张图无法识别真实结构效应或唯一隐藏状态。一次回放只验证在绑定输入下的程序行为。

## 论文与代码对照

| 工作与查阅范围 | 实际机制和本项目对应 |
|---|---|
| [FairScene §III.A–D，式 7、8、9 与消融](https://harollluo.github.io/data/FairScene.pdf) · [Pearl §3.2–3.4](https://escholarship.org/content/qt36w8n7pg/qt36w8n7pg.pdf) | FairScene 在 3D-FRONT 训练关系图网络，先以默认节点表征做差校正长尾，再按它自己的图对混杂因素做调整。它有训练表征和分布。本项目复现不了这些统计量，改用可检验的选项条件避免把高频门和装饰天然视作缺失，并明确把支持、功能与原始证据分开记录。 |
| [PlanIT §6](https://kwang-ether.github.io/pdf/planit.pdf) · [作者代码库及文件划分](https://github.com/brownvc/planit) | 关系图欠约束，实例化利用条件位置采样并在受约束插入失败时回溯。项目没有它的已训练位置图或房间边界，保留由功能条件生成组合、再从离散可行布局中联合选解的机制。作者仓库说明释放的实现缺少原数据衍生权重与若干元数据。 |
| [Holodeck 正文](https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_Holodeck_Language_Guided_Generation_of_3D_Embodied_AI_Environments_CVPR_2024_paper.pdf) · [公开楼面 DFS](https://raw.githubusercontent.com/allenai/Holodeck/main/ai2holodeck/generation/floor_objects.py#L511) · [门窗占位初始化](https://raw.githubusercontent.com/allenai/Holodeck/main/ai2holodeck/generation/floor_objects.py#L198) | 实际 DFS 为每项生成无碰撞选项，布置后更新已占网格，并在分支中继续摆放。门窗和开口可作为初始化障碍。这里用多位置候选、固定 O/主组、站立空间及通行区代理，输入尚没有其准确多边形和资产。 |
| [ATISS 正文与补全演示](https://nv-tlabs.github.io/ATISS/) · [公开的 `complete_scene`](https://raw.githubusercontent.com/nv-tlabs/ATISS/master/scene_synthesis/networks/autoregressive_transformer.py#L288) | 实际函数以任意已有对象集作为前缀，在每步用同一房型掩码和累计对象条件解码，以结束符停止。项目沿用固定上下文和允许结束的思想，使用 R 的空选择和受限机会表，未使用其数据集或训练后验。 |
| [HSM §3.2–3.5 与附录 A.2/A.3](https://arxiv.org/html/2503.16848v3) · [HSM 主次组合源码](https://raw.githubusercontent.com/3dlg-hcvc/hsm/main/hsm_core/scene_motif/generation/decomposition.py#L73) · [FirePlace §3.3–3.5](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_FirePlace_Geometric_Refinements_of_LLM_Common_Sense_Reasoning_for_3D_Object_Placement_CVPR_2025_paper.pdf) · [FirePlace 附录](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Huang_FirePlace_Geometric_Refinements_CVPR_2025_supplemental.pdf) | HSM 源码拆出剩余物件建次级组合。FirePlace 分离语义条件、实体／表面选择和几何可行解，正文明确给出接触与防悬挑约束，也有 VLM 筛除虽能放下但不符合用途的选项。U/R/X1 采纳这种分工，几何只用 AABB 支撑代理。 |
| [SceneEval 论文](https://openaccess.thecvf.com/content/WACV2026/html/Tam_SceneEval_Evaluating_Semantic_Coherence_in_Text-Conditioned_3D_Indoor_Scene_Synthesis_WACV_2026_paper.html) · [SceneEval 公共实现](https://github.com/3dlg-hcvc/SceneEval) | 区分对象存在、支撑、碰撞与可达性。它的完整可达性指标使用重建的 3D 场景。本项目输出区域角度、类别数、支持/使用空间与参考匹配等可复核指标，数量不替代布局语义。 |

## 验证与运行

- CPU 回放 v6.6 的 21 组真实 F/C0 和冻结观测。v6.7 的主布局仍是 58 个，后续机会表在 17 幅图上产生 72 个分区域可执行功能选项。选项代表替代方案与可能用途。手动控制探针下，浴室实现左侧洗手盆、镜子、挂巾，右侧原有装饰墙缺口保留。餐区实现一个服务边柜，健身区实现一个设备位置，弱证据门槛保留无额外家具。这些选择由审计脚本显式提供，不能计作新模型的输出。
- 17 项 CPU 测试通过。覆盖真实宿主绑定、空 O、错误 ID、词表、先放的家具更换新候选以容纳后续组、输出与续跑，以及前版回归。正式批次 31 例启动前检查通过，尚待 GPU 推理。
- 31 例含原 21 例及 4 栋不同建筑的 10 张真实验证图，共 11 栋。O 分布为 5 张零观测、2 张 1–4 个、24 张 5 个或更多。新增 10 张有配对标注，已核对相同像素、视场、相机帧、类别和状态哈希。6 例带数据集数值复核标记，评估会分别输出全体与无标记子集。两张新增零观测图有 5 和 15 个合格的参考视锥外对象。 [回放](../../research/audits/functional_pano_v6_7_20261118/evidence.json) · [配对检查](../../research/audits/functional_pano_v6_7_20261118/paired_reference_preflight.json)

把 `GPUX` 换成实际节点名。已有 Slurm 分配时可省略节点变量。中断后同一命令续跑。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
run=qwen_edit_pano/outputs/functional_pano_v6_7_validation31_20261118_002
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_7.sh resume "$run"
```

运行后可用本地配对脚本。原 21 例没有对应的本项目配对标注，继续用于同图比较和人工审查。脚本只比较两个状态的可用类、视锥外 AABB，使用类别一致的全局一对一匹配，分别报告 IoU 0.10 与 0.25、类别数量交集与匹配中心误差。它评价与一个实景参考的一致程度。这个参考只在推理后读取。

```bash
PYTHONPATH=. /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  research/audits/functional_pano_v6_7_20261118/evaluate_paired.py \
  --root "$run" --output "$run/paired_evaluation.json"
```

每例 `completion/world_01/objects_aabb.json` 提供 `id`、`category_id`、`name`、`center_local_m`、`size_aabb_local_m` 和 `origin`。同级 `final_audit.json` 提供功能机会、选择项、站立空间、实际角度分布和支撑接触。批次 `results.json` 提供按观测密度的统计。`index.html` 提供局部原图、XZ、六视向、三维和 ERP 状态投影。[启动脚本](../scripts/validate_functional_pano_v6_7.sh)
