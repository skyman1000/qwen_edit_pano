# CauPano v6.13 从局部观测补全 360° 状态

v6.12 的全景补充层只会运行代码里写好的活动和房间配置，模型生成的主组计划使用较广的 Matterport 类别词表。v6.13 增加一个直接看原始 RGB 的阶段，活动名称由模型自由提出。最后的物体类别仍使用项目官方词表，保留原观测里的泛类，新增排除泛类 ID 36、39、40。

## 新阶段做什么

1. 原图、同层视觉线索、观测对象和用途假设交给 Qwen。模型提出具体用途、主体物体、必要配件，以及一组可选方向。每个候选引用原图线索或冻结观测物体的有效 ID，给出推断理由。已经生成的物体只作为查重清单。
2. 例如，局部图支持一个“演出音视频回放”的用途时，可以提议桌子和桌上的显示器，给出后方和右方两个备选。这个功能名无需加入代码。求解器可以选择其中一个方位，也可以放弃该组。每个选中组的活动、原始线索 ID、候选和最终几何能在状态与诊断里对应。
3. 全景束搜索同时选择新的活动提案和已有规则提案。根据原图中门洞等开口的实际方位处理通行。存在对应观测框时才用其粗距保护开口前一段空间。没有粗距时只提高开口临近候选的代价。窗户与较远的未知方向继续依据各自的证据。
4. 每例最终输出一个 `G_full.json` 和 `objects_aabb.json`。观测及相机冻结，新增对象经过视锥、碰撞、净空和实际可执行的组内关系检查。位置、尺寸均为假设。导出中心和 AABB 完整边长单位为米，X 右、Y 上、Z 前。

新阶段缺少原始依据时可以返回空数组。格式连续两次校验失败，仍可用传统提案形成状态，并在 `results.json` 和 `final_audit.json` 标明 `model_answer_failed`。单目度量深度和明确的隐藏地墙轮廓留待单独的几何实验，本版使用既有米制尺寸先验及确定性落位。

## 已完成的验证

v6.10 到 v6.13 共 20 项 CPU 测试通过。模拟模型端到端验证了空观测、三个方向同时落位、同一组多位置择一、非法类别和跨层证据过滤、台面支撑以及续跑。对 31 张真实图用相同的已接受语义回复做了布局回放。关闭新模型调用时，31 场全部导出，新增总数仍为 208，三方向均有新增的场景仍为 23，后方对象从 52 到 56。涉及至少一个推断对象、三个轴均重叠超过 2.5 厘米的 AABB 对，从 4 对降为 0。10 张同视点参考图上的隐藏同类 IoU 匹配仍为零。完整 Qwen 新阶段的语义效果需要下述真实批次确认。

## 跑已准备好的 31 个真实视角

在 DIT360 根目录执行，将 `GPUX` 改为实际节点。该批次复用 v6.12 的原图、观测以及已接受的前三阶段语义回复。新阶段会重新看原始 RGB 并调用 Qwen，全部布局重新编译，便于比较新增机制。

```bash
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_13.sh resume \
  qwen_edit_pano/outputs/functional_pano_v6_13_validation31_20261119_001
```

结束后从运行目录的 `index.html` 进入 360° 状态画廊。 `results.json` 的 `open_activity_objects` 是新机制实际落位的对象数，`open_activity_failed_scenes` 是新调用未能完成的场景数。逐场的 `final_audit.json` 记录提案、位置备选数量、未放置原因及选中结果。

## 从一张图片走完整流程

```bash
run=qwen_edit_pano/outputs/functional_pano_v6_13_my_scene
bash qwen_edit_pano/scripts/validate_functional_pano_v6_13.sh prepare "$run" \
  --image /path/to/local.png --hfov 90
CAUPANO_SRUN_NODE=GPUX bash qwen_edit_pano/scripts/validate_functional_pano_v6_13.sh resume "$run"
```

已有估计 `G_obs.json` 时，在 `prepare` 加 `--observed /path/to/G_obs.json`。省略时观测为空，原始 RGB 仍送入 Qwen。 `--hfov` 用输入图的实际水平视角。
