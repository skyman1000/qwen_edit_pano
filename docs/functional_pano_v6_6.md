# CauPano v6.6 功能分层与支撑面补全

从单张局部 RGB、同视角的估计对象观测 O 和居中针孔相机，输出一套相容的 360° 三维对象状态。输出保留冻结 O，并生成侧面、后方及原图有具体证据的少量观测遗漏。新增只用 34 个现有训练类别，尺寸为相机轴 AABB 完整边长。结果是一套条件世界假设，画廊的 ERP 是对象状态投影。

## v6.5 的真结果是否合理

| 实际指标 | v6.5 |
|---|---:|
| 导出场景 | 21/21 |
| 有布局缺口的场景 | 5/21 |
| 新增对象 | 49，全部在原视锥外 |
| 每例新增范围与中位数 | 0–7，中位数 2 |
| 没有新增的场景 | 3 |
| 左、右、正后区域 | 25、13、11 |
| 已落地功能组 | 31，其中单物体组 17 |
| 恰在三个主轴上的主件 | 31/31 |
| 位于相机侧平面附近的新增中心 | 27/49，`abs(Z) ≤ 10⁻⁶ m` |
| 实质进入相机后半空间的中心 | 15/49，`Z < −10⁻⁶ m` |

v6.5 修复了上一版大量复核报错和任意坐标的问题，数值上已形成视锥外布局。它仍偏稀疏，位置有明显算法规则痕迹。旧报告的 `rear_center_count` 使用 `Z<0` 得到 33，其中 18 个只是 `cos(270°)` 等计算贡献的负零附近值。真正的正后角域计数是 11，带容差的后半空间计数是 15。 [真实批次](../outputs/functional_pano_v6_5_validation21_20261118_001/results.json) · [审计和可重复重放](../../research/audits/functional_pano_v6_6_20261118/evidence.json)

- **组数和构成是主要瓶颈。** `C0` 实际提出 67 个组。最终审计记录开放区拒绝 19 组、主件与类别或模式不相容 12 组、组格式或模式名无效 7 组，另有一个可见遗漏未通过。最终进入几何布局的 31 个组全部布置成功，其已解析配件也全部放下。增加局部搜索轮数不能直接补回前面丢失的语义。37/63 个方向被 F 预测为家具活动区，25 个为开放，1 个为未知。看到道路不等于边缘也应该清空。也有可能整段走廊确实适合留空，物体数量需要结合功能判断。
- **有的零新增来自类别接口。** 家庭健身区原 RGB 可见器材、储物柜和书架。旧提案的 `bookshelf` 和 `exercise machine` 被拒，`gym_equipment` 又被 `work` 组的白名单挡住，最终没有任何新增。新实现用正式词表接受可表达类别并选择相容机制，同时要求新实例的独立性。旧原图已经看见的对应家具仍可能被旧模型错误复述为后方新物，因此重放只能验证程序恢复了候选。 [健身区原图](../outputs/functional_pano_v6_5_validation21_20261118_001_report/gallery/QUCTc6BB5sX_6d248793056c4499acdad8d928269045/local_rgb.png)
- **有的零新增应保留类别边界。** 历史展陈室中模型提出雕塑、壁炉、头骨等，项目词表可表达壁炉，不能把头骨或雕塑硬映射成植物。壁炉可作为陈列背景，左右其他可用空间仅在新活动假设支持时补充。 [展陈室原图](../outputs/functional_pano_v6_5_validation21_20261118_001_report/gallery/oLBMNvg9in8_a9dc512562944e0cbd4631cf7f3733ae/local_rgb.png)
- **7 个对象也可能单调。** 接待厅的左右两个餐桌组几乎镜像，后向没有任何对象。源码循环首先尝试 `u=0.5`，目标函数也惩罚离开角域中点，导致 31/31 的主件落在轴线上。关系看起来执行成功仍可能缺少空间变化。v6.5 的电视主件另外用基准高度直接放置，未给出其对应实体支撑。 [接待厅 XZ 布局](../outputs/functional_pano_v6_5_validation21_20261118_001_report/gallery/Z6MFQCViBuw_bc4ec1f735f3446aa4b56165d9508b45/layout_xz.png)
- **地面证据有限。** 21 例中只有 6 例通过局部箱底共识，15 例使用相机高度先验。冻结 O 的尺度、观测遗漏与相机姿态会影响最终可解释性。原图和已生成框无法确定真实后方墙面和布局。

## 实现变化与因果边界

- **F 表达活动与可用性。** 根据原图和冻结 O 溯因，再分别给出 `furnished`、`passage`、`clear` 或 `uncertain`。`clear` 有显式留空语义。对 `passage`，中心部分排除家具，只允许词表内的薄边界要素或开口在外围满足占地代理条件时放置。
- **C0 负责主活动组。** 主件、空间方向和关系先表达“做什么”。使用本地 `category_bridge` 的固定 Matterport3D TSV。`desk→table`、`bookshelf→shelving`、`exercise machine→gym_equipment` 是实际官方映射，`nightstand→chest_of_drawers` 同样按表。仅对原表缺少的 `writing desk`、`framed picture` 使用明示的同义查表规则。规则不覆盖已有广义映射，`wardrobe` 等已映射到被排除类的名称仍不准导出。有效物理类别与模式不合时可回到通用组，或者采用有确定对象语义的 `exercise` / `access`；记录模式与类别处理。添加主活动依赖的少量角色，例如阅读主件周围的可用台面和照明。墙面类选择外围、电视有实体承托，保留出处。
- **X0 实现主布局。** 在每区使用角度与径向候选，显式 `bearing` 可偏向任一边。缺省偏好是有记录的几何先验，房间朝向未被测得。候选按核心角色、实际可放成员、与位置的偏差选择。编译时按原针孔视锥检查整个 AABB，按相机和 AABB 检查占位。壁挂与吊灯分别记录外围背板和近似高度假设，留待外部验证。屋内尺度、支撑高度、窄边朝向和半径是几何代理。
- **S 计算可用支撑位置，E 负责细节与次要功能。** S 只从已经落地的假设主布局取可用的台面、柜面、床面等，先试摆再给出有限的合法类别和候选索引。椅背 AABB 顶缘不被当作座面。E 看到原图、覆盖空缺、不支持的概念、当前主组合和具体支撑位。它可增加符合场景的次要组，或给实际存在的承托物加入合适细节。没有空余支撑位时不强制补物。新增附着对象检查目标 ID、完整底面包含、上下间隙、实体重叠和视锥。主布局的位置在细节阶段冻结。例如椅旁桌上的小物绑定真实桌子 ID。E 格式失败时保留可用主布局并记录缺口。

计算链为 `原始证据 → F → C0 → X0 → 可执行支撑 S → E → X1`，并把原图和冻结 O 继续作为上游条件。因果启发体现在明确的机制依赖，如移除承托桌则该桌的附着位置无效，改变通行语义会改变可放类别和位置。它表达一套功能与物理代理假设，因果效应和真实背面没有从单张局部图识别。

### 论文、附录与实际代码对应

| 工作 | 已核对内容与代码中的取舍 |
|---|---|
| [HSM §3.2–3.5 及附录 A.2/A.3](https://arxiv.org/html/2503.16848v3) · [官方 `decomposition.py`](https://raw.githubusercontent.com/3dlg-hcvc/hsm/main/hsm_core/scene_motif/generation/decomposition.py#L73) | 公开实现先用主组合得到 `remaining_objects` 再生成次级组合。附录的 DFS 在具有实际边界的支撑区域采样，并考虑固定物和门前留空。这里对应先固定主组、再暴露几何可用的支撑位和可执行次要组。输入只有 RGB 与 AABB，采用箱体代理和有限位置搜索，避开把椅背顶缘当座面。 |
| [SceneGraphNet §3](https://kalo-ai.github.io/papers/scenegraphnet/ICCV_SceneGraphNet.pdf) · [M3DLayout §5.3、§9–10](https://arxiv.org/html/2509.23728) | 前者提供查询位置，利用图消息和周边物体预测适合当前位置的新类别。E 对应有实体与位置的有限支撑查询，能力来自现有 VLM 和规则，无新训练。后者用多源训练数据及明确文本密度条件生成更丰富的布局。当前没有其监督分布和细类别，改进目标是填补功能与支持关系，数量仅作为诊断。 |
| [DiffuScene §3.2](https://arxiv.org/html/2303.14207) · [官方 `p_sample_loop_complete`](https://raw.githubusercontent.com/tangjiapeng/DiffuScene/master/scene_synthesis/networks/diffusion_ddpm.py#L436) | 反向采样中的已知部分槽位用相应噪声等级的给定框重置，末步回填已知对象。对应本项目对输入 O 与已接受主组的明确冻结。当前不同点是部分照片条件、手工结构和只输出 AABB。 |
| [Im2Pano3D §3–4](https://openaccess.thecvf.com/content_cvpr_2018/papers/Song_Im2Pano3D_Extrapolating_360deg_CVPR_2018_paper.pdf) · [Seen2Scene §3.1–3.4](https://arxiv.org/html/2603.28548v1) | 前者学习从局部 RGB-D 到各视向稠密语义与平面；后者借 TSDF 和掩码避免用缺观测空间作空体素监督。当前只把原视锥和冻结对象作为已知测量条件，采用实际方向计数和局部可见遗漏代理，不把未知区域当已证实空区。 |
| [Function2Scene §4.2、表 3 和附录 C.3](https://arxiv.org/html/2605.30819v1) · [SceneEval §3 和附录 B](https://arxiv.org/html/2503.14756) | 前者消融提示反复重写缺可测量反馈时帮助有限。E 读取实际落地组、缺口、类别诊断与可摆放地点。后者明确区分数量或关系满足与碰撞、接触、可达性。这里报告一一实体、真实偏离方向、现有 support gap 与箱体代理，网格支持和可达性仍需新的证据。 |
| [Pearl §3.4](https://escholarship.org/content/qt36w8n7pg/qt36w8n7pg.pdf) · [SD-SCM `sample_sequence`](https://raw.githubusercontent.com/lbynum/sequence-driven-scms/331d2cfbcc0015c661cac3cc7ebd094e68bdcb3a/sdscm.py#L45) | 前者区分条件预测和替换结构赋值的干预。后者在指定模型中通过 `parent_indices` 建上下文。这里记录真实模块依赖和几何反馈来复现可操作机制。模型中留空与支撑关系的开关测试，属于该模型内部，不估计真实因果效应。 |

## 验证方式与结果

使用 21 例原始 RGB 对应的真实冻结 O 和已经保存的模型回复，CPU 分别执行两个版本的第一阶段布局。比较的两侧均使用相同的原始 F 和 C0，旧回复的 `open` 在新版兼容读入时解释为通行，所有近似支撑、位置与类型机制也随版变化。v6.5 的旧最终 49 个包含当时的缺区重试，所以该比较使用旧 C0 的 44。新主布局得到 73 个离屏对象，空新增场景由 4 减到 1，主布局有未满足家具区域或核心角色的场景由 7 减到 1。52 个新主件在这轮重放中没有一个恰落在主轴线上。新版 E 没参与这个回放，增加量不能外推为真实语义质量或新 Qwen 的表现。 [重放程序](../../research/audits/functional_pano_v6_6_20261118/replay_primary.py) · [重放证据](../../research/audits/functional_pano_v6_6_20261118/evidence.json)

正式验收用同一 O 分析实际角域、每区有效组、不同功能角色、支撑可信度以及与原图的相容性。对“历史展陈”与“接待厅”建议直接比对原视角和 XZ 图，核对多出的对象是否有合理用途。额外真实照片和标注只用于未见方向配对检查。数量、假设可信度和空间约束分别报告。目录准备及 CPU 测试不调用 GPU 推理。

## 执行

从项目根目录运行已经准备完毕的 21 例批次。用自己的节点名替换 `GPUX`，已有 Slurm 分配时可省略该变量。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
run=qwen_edit_pano/outputs/functional_pano_v6_6_validation21_20261118_001
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_6.sh resume "$run"
```

中断后运行同一命令。`check` 和 `status` 在 CPU 核验。选择少量场景时使用独立目录 `prepare <new_run> --observations-from <v6.5_run> --scene <exact_scene_id>`，可重复指定 `--scene`。单图入口 `prepare <new_run> --image <rgb> --hfov <deg> [--observed <G_obs.json>]`。默认三阶段 Qwen3-VL 使用缓存权重，使用本地严格 JSON 读入。`CAUPANO_QWEN_PYTHON` 与 `--model` 可改变环境或已下载模型路径。GPU 运行中新推理重新估计 F 与主布局，CPU 回放另行保存。

- `RUN/scenes/<scene>/completion/world_01/objects_aabb.json` 输出 `id`、`category_id`、`name`、`center_local_m`、`size_aabb_local_m`、`origin`。原相机原点，X 右、Y 图像上、Z 前，单位米。
- `final_audit.json` 记录实际区域覆盖、主布局和新增差异、支撑宿主 ID 与审核、类别正规化以及剩余功能缺口。`scm_trace.json` 记录阶段输入输出的证据和依赖。
- `results.json` 为批次统计，`index.html` 链接 ERP 状态投影、六视向和三维图。`complete_with_layout_gaps` 仍提供有效提交的对象清单，需要结合缺口判断。场景运行失败则检查 `completion/last_failure.json` 和 `completion/calls/`。
