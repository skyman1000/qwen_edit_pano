# CauPano v6.7 实际失败复盘与 v6.8

## 错误链路

v6.7 的 `EU6Fwq7SyZv_b5f5bbf9454c4167970d75d42a5d7d1b` 在 F 功能推理阶段失败。两次 JSON 都解析成功。第一份有 8 条原图线索，第二份有 10 条，但两次都用了索引 15，第二次的其他索引也与理由语义不符。全场景被可选的交叉引用检查拦截，C0 没有调用。其他 30 份仍有以哈希提交的导出。汇总已写，运行程序因批次 `partial_or_failed` 返回 1，Slurm 记录相同的任务退出码。锚点布局、报告写出、显存均没有触发此失败。 [运行日志](../outputs/functional_pano_v6_7_validation31_20261118_002/generate_and_report.log) · [失败的调用目录](../outputs/functional_pano_v6_7_validation31_20261118_002/scenes/EU6Fwq7SyZv_b5f5bbf9454c4167970d75d42a5d7d1b/completion/error.txt)

## 同图结果

| 共同成功的 20 图 | v6.6 正式 | v6.7 正式 | v6.8 CPU 重放 |
|---|---:|---:|---:|
| 新增 | 70 | 70 | 85 |
| 每图新增中位数 | 3 | 3 | 4 |
| 实际角域左 / 右 / 后 | 29 / 17 / 24 | 32 / 22 / 16 | 39 / 28 / 18 |
| 不同类别 | 18 | 17 | 19 |
| 有布局缺口的场景 | 1 | 5 | 3 |

v6.7 在 30 个成功场景中安排了 27 次复核，给出了 97 个功能机会和 34 个支撑位，实际选择数都是零。保存的回复是合法的两个空数组，模板、终止和提案枚举可以走通。功能推理创造了可行选项，最后一个动作选择机制却总是退出。相同 20 例的新物更多集中在桌椅与侧方，不能用扩充后的批次总数 105 与原先的 75 直接比较。健身、部分浴室类别有改善。石墙和狭窄门槛保持少物件通常合理。

新增 10 幅有配对参考的图，v6.7 在 250 个合格视锥外参考框中只有 15 个同类数量交集，类别相同且 AABB IoU≥0.10 的一对一匹配为 0，IoU≥0.25 同样为 0。去掉 6 幅带参考数值复核标记的图仍为 0。前向冻结观测与同帧标注有 19 个 0.10 IoU 匹配，10 个 0.25 IoU 匹配，说明整套坐标符号颠倒或单位整体不一致无法解释所有现象，同时说明前向估计本身仍有误差和漏检。逐例半径既偏小也偏大，统一缩放不是合理修复。同类数量交集和严格位置匹配分别衡量物体选择、空间对齐，无法单独衡量一幅假设布局是否自然。 [配对数据](../../research/audits/functional_pano_v6_8_20261118/comparison.json)

## v6.8 的优化

- **证据引用。** F 输出原图线索的短语，程序按文本核验，缺失、错引和旧版无从验证的数值引用单独记账。已验证的角色和区域仍可使用。对采用旧 F 的回放，从前向已列线索和冻结的观测对象提取类型证据，越界号码不会被猜成其他线索。梳妆柜加灯不会单独触发有水管的盥洗设施。
- **条件功能补全。** 从有用途的角域和已落地主布局求具体缺口。缺口要有对应的原图线索或观测类别，再结合区域用途、明确活动计划或已落地组合的配套需求。程序拒绝已被正常房间设施满足的同用途追加，如普通浴室同类浴缸重复。脆弱的建筑线索和通行区保留稀疏状态。支持类附加物依赖实际的承托面和用途，如台面干毛巾、工作灯或床上靠垫。
- **布局。** 使用 v6.7 的候选编译和联合搜索，但实际执行证据支持的候选。支持物先在有宿主、满足接触和底面包含时落地。其他新增功能组再按多角度和径向候选一起求解，重查与原观测、主布局、已放细节和相互使用空间的冲突。观测的字段维持冻结。门、挂件、桌脚等仍以 AABB 和地面、外围代理实现，缺少真实墙面。
- **管线。** 新 Qwen 批次有 F 和 C0 两个模型阶段。未见状态的机制由 `F、O、已有主布局 → 可解释的功能缺口 → 相容候选与布局` 明确给出。得到一个相容假设。仅凭这些观测无法识别真实房间因果结构或唯一背面。另提供只读旧模型回复的 CPU 重放。CPU 回放没有 C0 的失败场景被标为 `recovered_F_only_without_saved_C0`，剩余区域仍有缺口。

## 论文与实现

| 查阅来源 | 实现机制和适用边界 |
|---|---|
| [SceneSmith §3.2、附录 A.3/A.4 与 G](https://arxiv.org/html/2602.09153v1) · [公开 manipuland 实现](https://github.com/nepfaff/scenesmith/tree/main/scenesmith/manipuland_agents) | 使用结构化场景状态和渲染视图，设计、评估、回退有不同职责。小物件阶段查询真实支持面、可用面积和已放物件。v6.8 用宿主和用途门控替代自由增补；没有其资产、碰撞网格或物理模拟，因此只评价箱体级接触。 |
| [LayoutVLM 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_LayoutVLM_Differentiable_Optimization_of_3D_Layout_via_Vision-Language_Models_CVPR_2025_paper.pdf) · [官方入口](https://raw.githubusercontent.com/sunfanyunn/LayoutVLM/main/main.py) · [布局编译源码](https://raw.githubusercontent.com/sunfanyunn/LayoutVLM/main/src/layoutvlm/layoutvlm.py) | 用可执行关系表示传给位置求解，输入包括房间、资产 geometry 和布局条件。当前项目沿用语义关系与数值求解的分工，并用约束候选来协调活动组；几何仍缺可见结构定标和外部房间边界。 |
| [Im2Pano3D 正文](https://openaccess.thecvf.com/content_cvpr_2018/papers/Song_Im2Pano3D_Extrapolating_360deg_CVPR_2018_paper.pdf) · [项目与程序入口](https://im2pano3d.cs.princeton.edu/) | 用 RGB-D 部分观测和训练获得的全景上下文，预测平面参数和稠密语义，报告表面距离。该机制显示深度和结构可作空间证据。其输入、监督与输出均比当前单 RGB+AABB 更强，不能直接套成绩。 |
| [Huang 等 ICLR 2024 正文](https://proceedings.iclr.cc/paper_files/paper/2024/file/8b4add8b0aa8749d80a34ca5d941c355-Paper-Conference.pdf) · [Kamoi 等 TACL 2024 综述](https://aclanthology.org/2024.tacl-1.78/) | 证据是具体任务及其反馈条件，不能外推模型在所有场景下的能力。它提示自我复核需要可验证的反馈。本项目的决定依据来自 27 次实际空复核和可以计算的角色缺口，未再加一轮同目标的自由自检。 |
| [FairScene §III](https://harollluo.github.io/data/FairScene.pdf) | 用训练后的关系图估计偏置干预。这里没有相应的接受概率或分布，按场景用途、已有对象和空间可行性构造显式机制；可以重放某个支撑或角色缺失时的程序行为。 |

## 验证及可执行入口

17 项前版和 5 项新版 CPU 测试通过。CPU 重放保留同图输入，对原本成功的 30 例，物体 105→126，中位数 3→4，后方 33→39，类别数 20→23。此前失败的 1 例生成一个阅读组和一个座位，共 4 件，仍标记有缺口。31 例总共 130 件，8 件是实际支撑的台面物。浴室案例 2→5 件，增加了洗手盆、镜子和毛巾，石墙通道保持零新增。相同 20 例的正后方覆盖仍低于 v6.6。10 图的同类数量交集 15→18，两档 IoU 的位置匹配仍为零，尚无实景定位改进证据。获得实景位置改善需要更可靠的度量深度或局部墙面／通道几何证据，单独加模板和提高数量无法弥补。

[CPU 画廊](../outputs/functional_pano_v6_8_replay31_20261118_003/index.html) · [31 例重放统计](../outputs/functional_pano_v6_8_replay31_20261118_003/results.json) · [逐例对照和配对结果](../../research/audits/functional_pano_v6_8_20261118/comparison.json)

正式 Qwen 输入 31 例全部准备。改成实际节点名，使用同一命令续跑。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
run=qwen_edit_pano/outputs/functional_pano_v6_8_validation31_20261118_003
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_8.sh resume "$run"
```

正式结束后，用同一个脚本比较正式运行与之前数据。此脚本单独读取配对参考，生成运行只读取 RGB 和冻结观测。

```bash
PYTHONPATH=. /data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  research/audits/functional_pano_v6_8_20261118/compare.py \
  --root "$run" --output "$run/comparison.json"
```

每例的 `objects_aabb.json` 输出类别、相机系米制中心和整边 AABB 尺寸、来源。`final_audit.json` 包含线索报告、实际方位、支撑宿主和选项成果。`results.json` 提供按观测密度的统计且指明运行模式。 [启动脚本](../scripts/validate_functional_pano_v6_8.sh)
