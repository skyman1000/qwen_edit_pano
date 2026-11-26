# 固定权重的训练/验证条件检查

2026-11-06。入口 `condition_check.py`，只加载已完成 native10000 checkpoint。
不训练、不更新 optimizer、不下载、不计算内容哈希，保留原有评估结果。

运行（用户执行 GPU 任务）：

```bash
srun -p debug --nodelist=GPUX --qos=xx --gres=gpu:1 --cpus-per-task=4 --mem=128G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_world_condition_check.sh
```

3 张实际见过的训练图，3 张开发验证图，每图三路：

1. `correct`：完整正确状态。
2. `wrong_offscreen`：只对完整 AABB 在 Local 视锥外的对象，联合打乱类别和中心位置。
   保持类别直方图、中心坐标集合、尺寸、实例序号和有效位不变；与 Local 相交或几何未知的对象逐字段保持。
   这是联合状态敏感性诊断，不能单独定位类别或几何问题，没有保证新框之间不发生遮挡/碰撞。
3. `world_off`：彻底关闭 World，保留相同 Panorama 基座/Local。实际记录对象分支调用数为零。

三路使用相同 CPU seed、28 步、text CFG4、Panorama epoch015 strength0.5、固定扩展指令；
开启状态时 World 同时进入 cond/uncond。不使用 GT caption、GT 图像或实例 mask 作为生成输入。
GT mask 仅用于 CPU 预先选择有显著镜头外对象的图、以及生成后的对象区域展示与辅助 RGB 评分。
正确和错误状态分别验证 block20/40/59 各调用56次，关闭时各0次。

训练图按排序ID的固定随机排列选取，验证图按已有六图面板的固定顺序选取；每个 split 的三图来自不同建筑。
均要求有 >=512 GT 支持像素的镜头外主要对象，不读取任何已有生成图进行选图。
沿实际 checkpoint 日志祖先检查训练曝光，当前选中训练图曝光 6/5/6，验证图 0/0/0。
训练图测试是拟合能力诊断，不是泛化成绩；验证图是反复使用的开发图，不是盲测。

输出目录：
`qwen_edit_pano/outputs/object_world_native_dual_v1/condition_check/train3-val3-step10000-v1/`

- `PROTOCOL.json` / `PREFLIGHT.json`：冻结的样本、权重、参数及曝光。
- `<id>/input_states.json`：逐字段保存正确/错误状态与变动，World关闭保存null。
- `<id>/{correct,wrong_offscreen,world_off}.{png,json}`：18张图及运行来源/调用记录。
- `comparison.html`：按 train / val 标注的六面及对象视图，列序 GT / correct / wrong_offscreen / world_off。
- `quality_views/quality.html`：固定90度透视面、前/后大图和原始PNG。
- `METRICS.json`：Local/所选GT对象 RGB 误差，保留每图split；不是对象识别准确率。
- `COMPLETE.json`：仅全部图完成且汇总成功后写入。

相同 GPU UUID/runtime 上原命令可断点续跑；更换卡需 `--output <新目录>`，避免混合运行环境。
完成后再运行原命令只重新汇总，不加载GPU模型；也可显式 `--report-only`。
`--preflight` 仅CPU检查并冻结方案，不生成图片。

判断顺序：先看训练图正确状态能否比关闭/错误状态恢复主要对象，再看验证图。
若训练图也无状态收益，不再以缺乏泛化为由追加长训；若训练图有效而验证图无效，再针对泛化处理。
如果只是墙面/风格变化而对象仍缺失，不算通过。一个seed与三个样本的正面结果也只构成初步证据。
错误条件没有真实编辑GT，不能把其相对原GT的误差称为反事实编辑成功率。

按本次 L40 的约312秒/张记录，18张约94分钟，加模型加载与CPU汇总，预留约1.5–2小时。
没有对其它GPU速度作同等承诺。CPU测试入口：
`python -m unittest qwen_edit_pano.world_pipeline.native_world.test_condition_check -v`。
