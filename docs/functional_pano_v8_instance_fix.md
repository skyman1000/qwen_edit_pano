# v8：修正实例与位置接口，而不是放宽矛盾关系

本版本只新增独立模块，不改 v7 / v7.1 的冻结源码、输入和结果。不接 Adapter，不训练。

## 实际诊断

检查 `outputs/functional_pano_v7_1_dev001` 的 9 个样本、16 份初次/修复配置回复：7 例配置失败，2 例导出。

- `near=[0,0]` 是模型在通用关系清单中填写的零值，不是有效的邻近距离区间。失败并非 Slurm 或 GPU 本身造成。
- 多主位置错误不能通过删掉第二条关系修复。例如书和灯本应放在边桌上，回复却把边桌写成同时放在书和灯上；另有观测器材被重新列为新实例，再附上多个零偏移关系。
- 同时存在未知观测 ID、把观测对象作为新增条目等接口混淆。放宽一个数值检查不能解决这些问题。
- 两例导出的 5 / 3 个新增粗框全部与原视域相交。框相交不是重复或碰撞的直接证据，但这些结果不能证明已完成合理的视野外补全。

原始回复回归夹具：`world_pipeline/completion/testdata/functional_pano_v7_1_actual_configuration_failures.json`。诊断与测试记录：`research/audits/functional_pano_v8/`。

## 改动

仍使用 `RGB + O → F → 联合实例配置 C → 坐标 X → 一次实际布局复核 → 最终状态与可视化`。F 通过角色、配置理由与联合组织影响 C；这仍是人工指定的条件生成机制，不是已识别的真实世界因果结构。

配置只有一个 `instances` 清单：

```json
{
  "world_reason": "一个与原图相容的周围空间组织",
  "instances": [
    {"origin":"observed","ref":"obs_000","roles":[{"group":"reading","role":"seat"}]},
    {"origin":"new","key":"table","category_id":5,
     "description":"a reading table","reason":"surface for the chosen reading composition",
     "roles":[{"group":"reading","role":"surface"}],
     "size_m":[1.2,0.75,0.7],"yaw_deg":0,
     "placement":{"kind":"free","azimuth_deg":140,"distance_m":2.5,"center_y_m":-1}},
    {"origin":"new","key":"book","category_id":39,
     "description":"a book","reason":"reading material",
     "roles":[{"group":"reading","role":"material"}],
     "size_m":[0.25,0.04,0.18],"yaw_deg":0,
     "placement":{"kind":"on_top","support_ref":"table","offset_xz":[0.2,0]}}
  ]
}
```

此例仅演示协议，不是家具模板；`obs_000` 必须存在于实际 O，类别含义以仓库训练类别表为准。

- 所有 O 自动保留；`origin=observed` 仅绑定角色，不接受几何。一个实例可以服务多个活动，同类不自动合并。
- 自由位置使用相机方位角、水平中心距离和 camera-Y 高度，避免把间距误当坐标。0 度为前，正 90 度为右，负 90 度为左，正负 180 度为后。
- 自由实例选择视野外方位；复用已有 `flat_world_geometry.realize`，只沿该方向增加必要的距离，使粗框避开原水平视域。没有房间边界、地板或后方物体数量配额。
- 支撑写在被支撑的小物体上，直接引用承载物。多个小物体可以引用同一桌子。程序计算框顶接触高度和偏移；没有全局 `near` 区间、`offset` 方程或含糊的 a/b 主客体。
- 可选 `facing_ref` 控制有明确正面的对象朝向；旋转后重新计算包围框及视域距离。
- 复核看到实际坐标、XZ 图、支撑残差及视域诊断。新增对象同样经过最终编译和检查。复核保留既有新增 ID，或显式说明同一物理实例的别名。
- 不通过删除对象或修改 O 消除几何告警。支撑只是 camera-Y 轴下的框顶近似，未验证重力、真实接触面或物理有效性。支持物过小、视域相交及未满足朝向均保留诊断供人工判断。

## 文件与复用

- `functional_pano_contracts_v8.py`：类型化实例协议、ID、支撑/朝向编译与审计。
- `functional_pano_world_v8.py`：提示、三阶段运行、恢复和输入/源码绑定。
- `functional_pano_visual_v8.py`：共享实例、具体配置与实际坐标解释页面。
- `functional_pano_reporting_v8.py`：沿用同进程快照渲染、哈希校验和完整报告原子提交。
- `test_functional_pano_v8.py`：真实失败回复回归、坐标/身份、恢复、缓存、真实 CPU 渲染。

继续复用 v7.1 的 F 协议及验证、现有观测、训练类别表和可视化。不要求重新运行 Qwen 检测或 WildDet3D。

## 用户执行

在项目父目录执行。自行把 `GPUX` 改成需要的节点。两个目标目录必须是新目录。

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v8.sh repair \
  qwen_edit_pano/outputs/functional_pano_v8_dev001 \
  qwen_edit_pano/outputs/functional_pano_v8_dev001_report \
  --repair-from qwen_edit_pano/outputs/functional_pano_v7_1_dev001
```

恢复 9 例已有的 F 和 O；原有两份世界状态保留在旧目录。因为实例及坐标接口发生了改变，9 例均重新生成配置并复核，不把旧世界状态假装成 v8 结果。

若作业中断，使用 `resume`，不会重复已接受的 F / 配置 / 复核阶段：

```bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v8.sh resume \
  qwen_edit_pano/outputs/functional_pano_v8_dev001 \
  qwen_edit_pano/outputs/functional_pano_v8_dev001_report
```

只检查，不调用模型：

```bash
bash qwen_edit_pano/scripts/complete_functional_pano_world_v8.sh status \
  qwen_edit_pano/outputs/functional_pano_v8_dev001
```

完成后查看 `functional_pano_v8_dev001_report/index.html`：局部 RGB、XZ、3D、ERP 状态投影与推理说明。ERP 是对象框状态投影，不是生成的全景照片。

CPU 测试不能证明真实 Qwen 已能正确选择和摆放隐藏对象。实际运行后应跨样本评审功能、实例身份、覆盖及布局，不能仅以成功导出或物体数量评价效果。
