# v6.2：从局部观测补全一个功能组织合理的 AABB 世界

## 目标与输出字段

从原始局部 RGB 和固定的预测观测 O（允许为空），提出一个与观测相容、内容充分、
粗略布局合理的相机周围 360° 对象世界。不是最少缺失品修补，不规定物体数，不训练，
不估计世界概率，不生成多世界，不使用完整房间 GT，不运行 RGB 全景生成。

对象最终需要 **类别、三维中心、三维完整尺寸**，以及实例 ID 和具体名称。
尺寸 `[sx,sy,sz]` 是相机轴 AABB 的完整边长，单位米，不是半长，也不是物体固有轴尺寸。
位置不能省略，否则无法表达左右、前后、上下或全景投影位置。
相机原点、X 向右 / Y 图像向上 / Z 向前均不变。

本版不提出 yaw、facing、旋转或固有尺寸，也不先预测旋转再把尺寸变成 AABB。
冻结观测原来拥有的字段逐字段保留；不为了去掉朝向而重写 O。

已核对当前 `native_gt_region/README.md`、`native_gt_region/data.py::compile_objects` 和
`native_layout/layout.py::named_objects`，它们使用名称、中心和相机轴 AABB 尺寸。
旧 `qwen_pano/caupano/world_condition.py::WorldCondition.forward` 确实读取 yaw；
本版针对当前 native 输入约定，不宣称所有历史分支都不使用朝向。
本轮只验证字段兼容，没有接入 adapter 或运行全景图像模型。

## 为什么只改这三项

旧 21 例已经导出，但 14 例继承旧响应、7 例重跑，不能把它们当成同一版本的公平评测。
旧扩展有复写已有实例的问题，全部案例显式支撑为空，复核在 XYZ 编译之前，无法调整
已有新增对象。对应证据见 `research/audits/functional_pano_v6_1_results_research_20261117/`。

1. **组合绑定具体实例。** 同一物体在组合成员中引用同一 ID；只有真正独立的新实例
   才进入 objects。相同类别不是同一物体。程序不按类别、名称、距离自动合并。
2. **必要关系可执行。** 独立家具保留原 v6 相机图表的坐标语义；明确的表面支撑
   用物理父实例计算位置。组合只有成员和功能，不再引入组合坐标系及二次变换。
3. **复核实际状态。** 原来的第三次调用改为查看原图、实际 XYZ、尺寸、实例表和 XZ
   假设图。可补充真正的新实例、修改已有新增对象，或明确声明同一物理实例别名。
   补充和修改随后进入同一个编译器。框重叠只是提示，不据此删物体。

解码继续直接复用冻结的 v6.1 本地 Qwen3-VL 后端；正常仍为 F/C/复核三次调用。
协议错误最多请求一次完整纠正，给出具体字段路径，不将无效内容改成空清单或零坐标。
输出达到 token 上限则保留原始响应并失败，不把残缺 JSON 当作完整世界。

## 原文与官方实现依据，以及采用边界

| 依据 | 原方法机制 | 本版采用 | 没有迁移的条件 |
|---|---|---|---|
| [SD-SCM §3、Appendix A](https://aclanthology.org/2025.emnlp-main.107.pdf) | 指定 DAG，以父节点值构建 LM 条件机制；干预替换节点机制 | 明确 F/C/X 和固定证据；可替换 F 并重新计算 C/X | 不实现分布枚举或完整反事实；人工结构不等于已识别真实因果 |
| [Human-Centric §2–3](https://arxiv.org/html/1808.08473v1) | And/Or/Set 语法与实例指针区分组成、分组、支撑 | 可变功能组合和已有实例复用 | 不复现 MRF 学习、人体采样、MCMC |
| [HSM §3.4–3.5](https://arxiv.org/html/2503.16848v3)、[官方 decomposition.py](https://github.com/3dlg-hcvc/hsm/blob/main/hsm_core/scene_motif/generation/decomposition.py) | 主组合与剩余对象分解，避免反复处理同一成员；实际布局投影复核 | 家具与日常小物品联合提出；成员与新建几何分开 | 不搬已学习 motif 程序库、网格支持区域或占用率补物循环 |
| [Diorama §3.2](https://arxiv.org/html/2411.19492v2)、[官方 layout_optim.py](https://github.com/3dlg-hcvc/diorama/blob/main/diorama/model/layout_optim.py) | support、place_on、relative location 与 collision 分开计算 | 物理父实例和粗 box-top 接触计算；不把接触视为碰撞 | 不用 CAD 接触面或优化观测姿态，不将 AABB 当真实支撑面 |
| [Function2Scene §4.2](https://arxiv.org/html/2605.30819v1) | 用测量/图像检查实际布局，定点修正 | 一次实际 XYZ/XZ 复核，修改后统一重编译 | 不假设其已由用户确认的房间壳、persona、固定通道标准或多轮 agent |

这些论文并未证明本项目的改动会改善真实隐藏世界质量。本版是根据实际失败机制做的
小范围实现，仍要在同一组局部图像上检查语义、实例重复和布局。

## 功能机制与 SCM 的边界

固定证据 B = 原始 RGB、预测 O、相机；U 表示固定解码设置和 seed。

```
F_hat = abduct(B)                 # 视觉溯因，不是图像物理上导致空间用途
C0    = f_C(F_hat, B; U)         # 组合、唯一实例、角色、类别、尺寸与放置参数
X0    = compile(C0, B)           # 只执行结构化放置关系
C1    = review(F_hat, B, C0, X0; U)
X1    = compile(C1, B)
G_full = O + inferred(C1, X1)
```

简化构造模型为 F → C → X，B 是固定观测上下文；实际执行按上式展开，没有循环求解。
C 内已经包括实例配置和必要关系，不再额外建立无独立作用的 A/V/R 节点。
F 通过 `function_ref`、组合角色和生成输入影响 C；关系参数实际影响 X。
Qwen 仍负责语义判断，程序不能保证引用某条证据就代表推断正确。

固定 seed 只是可复现设置，不是已经从真实照片识别的外生噪声。
可选 `--functional-override F.json` 替换指定 scene 的完整 F，让其重新生成 C 和复核，
只用于模型内部机制响应测试。不能解释为已识别真实世界反事实。
F.json 是 `{scene_id:完整六字段F}`；未指定的场景仍正常从原图推断 F。

## 实例与布局接口

F 保留 v6 六字段：scene_use、visual_basis、unseen_organization、activity_groups、
assumptions、visible_omissions。引用仅能来自原始 O；未定位的视觉线索用空 ID 列表。
隐藏内容始终是相容假设，不反过来作为原始视觉证据。

C 包含 world_reason/groups/objects。组合成员引用已有 obs/hidden ID 或本次新建对象 key。
程序为新对象分配 hidden ID，为组合分配 grp ID；局部 key 只在当前响应作用域解析一次。
复核引用旧对象使用稳定 ID，不重新解释旧响应中的 key。

放置二选一：

- `view`：原 v6 left/right/rear 参数。尺寸已经是 AABB，不再做旋转。
  clearance 是物体表面到原视域侧边或相机后方平面的间隔，不是到相机中心的距离。
  坐标合法不保证舒适布局，因此第三次调用查看实际坐标和图，而非统一增大间隔。
- `on_top`：parent_ref 指向另一物理实例，offset_xz_m 是相机轴偏移。
  `child_y = parent_y + (parent_height + child_height)/2`。
  父对象被修改后递归重新计算子对象，避免旧坐标和偏移重复应用。

on_top 仅为 camera-Y AABB 顶面近似；不把箱体内层板或椅面当成整个框顶面。
不确认地面、重力、墙面、准确碰撞或完整房间边界，不强制所有物体有支撑父节点。
必要的引用存在性、无支撑环、正尺寸和类别合法性属于执行语义，不是数量/布局配额。
同类重复、过近或粗框重叠只记录诊断，由复核判断，不自动删实例或改观测。

## 文件与执行

新文件均独立带 v6_2 后缀，旧源文件和结果不修改。复用旧版本的通用 schema/IO/绘图
辅助函数，不执行 v10/v11 的布局或组合坐标变换。

| 文件 | 职责 |
|---|---|
| functional_pano_contracts_v6_2.py | 实例规范化、组合引用、复核更新、AABB 编译 |
| functional_pano_runtime_v6_2.py | 三阶段指令、完整 JSON 协议、阶段缓存；复用 v6.1 后端 |
| functional_pano_io_v6_2.py | 只复制冻结观测，绑定输入和源码，不继承旧补全 |
| functional_pano_visual_v6_2.py | 给复核的原图/XZ 诊断图和无朝向说明页 |
| functional_pano_reporting_v6_2.py | 同进程读取真实导出、独立画廊快照 |
| functional_pano_world_v6_2.py | 执行顺序、导出、三组调度与续跑 |

正式目录已经以原 21 图计划准备，仅复制观测，没有模型调用：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/validate_functional_pano_v6_2.sh resume \
  qwen_edit_pano/outputs/functional_pano_v6_2_validation21_20261117_001
```

GPUX 由用户替换。重复同一 resume 命令会续跑未完成阶段，不要求另建目录。
status/check 不加载模型：

```bash
bash qwen_edit_pano/scripts/validate_functional_pano_v6_2.sh status \
  qwen_edit_pano/outputs/functional_pano_v6_2_validation21_20261117_001
```

若需要另一个全新运行，prepare 的目标必须不存在：

```bash
bash qwen_edit_pano/scripts/validate_functional_pano_v6_2.sh prepare \
  qwen_edit_pano/outputs/functional_pano_v6_2_validation21_20261117_002 \
  --observations-from qwen_edit_pano/outputs/functional_pano_v6_validation21_20261117_001
```

完成后批次 index.html 链接三组报告；各组包括 RGB、XZ、静态/交互 3D、2:1 ERP 状态投影。
ERP 不是 RGB 全景生成结果。G_full.json 保持通用世界状态格式，objects_aabb.json 提供
无朝向的简明字段，scm_trace.json 记录推理输入和配置，final_audit.json 记录关系与诊断。
失败组保留独立 partial 报告，不占用最终报告路径；其他组继续处理。

## 验证范围

CPU 测试使用受控 JSON 提供器，检查接口、实例/支撑语义、观测冻结、空 O、截断拒绝、
阶段续跑、批量后续组处理、真实图像导出和 native AABB 输入兼容。
它们不调用 Qwen，不等于已证明隐藏内容质量，也不是正式生成实验。

实际生成后应检查：独立实例与组合是否丰富合理、是否复制已观测实例、位置是否聚集、
表面支撑是否落实。物体数量和导出成功率不能单独作为质量提升依据。
若要比较机制，应使用相同解码下全部重新生成的 v6.1，不能与 14 旧+7 新混合结果直接
做因果结论；固定配置只改变几何才能单独评价程序修正的贡献。
