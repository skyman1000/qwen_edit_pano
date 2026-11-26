# v11.2：空观测仍补全，修正响应不用编辑路径

目标：由一张局部原图及可为空的已注册三维观测，提出一个相容、较完整的周围 360° 世界。
观测注册表为空不构成失败；不要求先补做检测，也不要求有地面、墙面或支撑锚点。

## 本次真实失败

源任务 `functional_pano_v11_1_repair_20261117_140617`：8 个世界已完成，1 个未完成。
该场景的视觉功能推断已经成功，失败发生于后续配置与协议修正：

1. 配置中椅子、沙发、靠垫使用了自己的行引用作为物理父对象或朝向目标。
2. 一次修正回答给出 `['draft','objects',...]` 路径，程序却在配置对象根部执行路径，
   导致 `KeyError: 'draft'`。
3. 该修正回答还保留了部分自引用；仅去掉 `draft` 前缀也无法修复完整链路。

v11.2 不再要求模型生成路径补丁；当初始回答校验失败时，给出当前实例引用表，要求返回
一份完整修正后的配置，再经过原有的类别、身份及关系编译。没有静默改名、丢弃实例、
强行补支撑物、替换为空世界或无限重试。

对象选择提示明确：注册表与视觉信息不同；可由 F 中原图线索估计未注册对象和视野外
内容。对前者保留合理的原图方位，不因没有冻结实例就复制到背后；原已注册对象始终冻结。
主家具可用独立 polar 位置，不要求绑定父对象。相机原点、Y 正负方向和零基行引用亦明确
写入提示；没有加入固定地板高度、数量配额或新的几何门槛。

已完成世界原样复制；未完成场景的旧调用完整归档。原 F 的原图、Prompt、Schema、seed、
预算与检查点签名完全匹配时复用 F，本次可复用 1 份。配置和复核按新协议执行。

## 执行

将 `GPUX` 替换成你指定的节点：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

scm_run="qwen_edit_pano/outputs/functional_pano_v11_2_repair_$(date +%Y%m%d_%H%M%S)"
echo "$scm_run"

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11_2.sh repair \
  "$scm_run" "${scm_run}_report" \
  --repair-from qwen_edit_pano/outputs/functional_pano_v11_1_repair_20261117_140617
```

这里继承八个已完成世界，只继续一个未完成场景，并复用其合法 F。不重新检测、不重新
生成八个已有世界、不调用 adapter。成功后打开 `${scm_run}_report/index.html`。
该页面展示 RGB 输入、XZ、3D 及 ERP 对象状态投影，没有 RGB 全景生成。

中断后在同一终端保持原 `scm_run`，执行：

```bash
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11_2.sh resume \
  "$scm_run" "${scm_run}_report"
```

不要再次设置新的时间戳然后 resume。新终端应把 `scm_run` 设为之前打印的实际路径。

无推理查看状态：

```bash
bash qwen_edit_pano/scripts/complete_functional_pano_world_v11_2.sh status "$scm_run"
```

## 验证边界

旧版本的 29 项测试和新增 6 项测试共 35 项回归通过。对实际失败配置和实际错误补丁做了
CPU 重放：复现旧错误，复用合法 F，以可控修正回答通过配置、布局、导出及九场景画廊。
八个继承世界及原任务 288 个文件保持不变。重放产生的临时合成状态已丢弃，不能当作
模型生成结果或质量提升证据。本轮没有运行 Qwen、WildDet、GPU 或 API 推理。

具体记录见 `research/audits/functional_pano_v11_2_fix_20261117/REPORT.md`。
