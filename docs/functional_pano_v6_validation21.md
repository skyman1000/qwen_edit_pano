# 恢复原版 v6，验证 21 张局部图

本轮只恢复原版 v6 的运行方式并扩大验证，不修改因果提示、对象字段、类别表、坐标算法、
内容补充或几何规则。后续版本和所有旧结果保留，不覆盖。

实际推理调用原有 `functional_pano_world_v6.py` 和 `functional_pano_contracts_v6.py`。
对照旧 `anchored_scm_v6_case001` manifest，当前依赖闭包中与旧 manifest 相交的 134 个
源码文件哈希全部一致，没有通过后续版本模拟 v6。

流程保持：RGB/O → 功能假设 F → 联合新增配置 C → 一次内容覆盖复核 → 原坐标编译。
三个模型阶段均可读取同一张原始局部 RGB。O 可以为空；注册的观测对象固定。

## 验证集合

沿用先前选定的 21 张局部图，不根据本轮或后续版本的生成好坏重新挑选：

| 组 | 张数 | 建筑 | 空 O |
|---|---:|---|---:|
| baseline9 | 9 | 2azQ1b91cZZ、EU6Fwq7SyZv、QUCTc6BB5sX | 1 |
| validation_a6 | 6 | TbHJrupSAjP、Z6MFQCViBuw | 0 |
| validation_b6 | 6 | oLBMNvg9in8、pLe4wQe7qrG | 2 |

共 7 个建筑，各 3 张独立局部输入；属于 Matterport3D val 的跨建筑验证，不是跨数据集。
不共享同建筑其他视角的观测。复用原 Qwen/WildDet 的冻结观测，不复用任何已有补全。
每张图只生成一个世界，不训练、不用完整 GT、不接入 RGB 全景 adapter。

本轮 F/C/覆盖复核全部重新生成。旧卧室 v6 结果曾恢复 v5 完整回答，因此不能承诺本轮
相同图片会精确复现其对象清单，也不能将旧清单直接当作本轮新实验。

## 直接执行已准备好的任务

以下目录已完成 CPU 准备，21 张观测全部 ready，blocked=0，没有生成结果：

`qwen_edit_pano/outputs/functional_pano_v6_validation21_20261117_001`

将 GPUX 替换成你指定的节点：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/validate_functional_pano_v6_21.sh resume \
  qwen_edit_pano/outputs/functional_pano_v6_validation21_20261117_001
```

这里使用 resume 是因为观测及任务目录已准备好，不是复用旧补全。
三组顺序执行，各自调用原有 `complete_anchored_scm_world_v6_fixed.sh`；同组生成和报告
在同一 Slurm 进程执行。原固定报告工具保证读取真实保存状态。

每组成功后产生：

```text
functional_pano_v6_validation21_20261117_001/
  index.html
  baseline9_report/index.html
  validation_a6_report/index.html
  validation_b6_report/index.html
```

包括局部 RGB、XZ、方向投影、3D、ERP 状态投影和推理说明。

某组有场景失败时不停止其他组，脚本会尝试为该组保存带时间戳的部分结果快照，并打印
其实际路径。最终退出码非零表示仍有未完成场景；失败不会被改为空世界或从计划删除。
再次执行同一条 resume 会跳过已有导出并复用已接受阶段。部分快照与最终报告路径分开，
不会占用最终报告路径阻碍续跑。

CPU 检查：

```bash
bash qwen_edit_pano/scripts/validate_functional_pano_v6_21.sh check \
  qwen_edit_pano/outputs/functional_pano_v6_validation21_20261117_001
```

## 日后另开一轮

```bash
v6_batch="qwen_edit_pano/outputs/functional_pano_v6_validation21_$(date +%Y%m%d_%H%M%S)"
bash qwen_edit_pano/scripts/validate_functional_pano_v6_21.sh prepare "$v6_batch"
CAUPANO_SRUN_NODE=GPUX \
bash qwen_edit_pano/scripts/validate_functional_pano_v6_21.sh resume "$v6_batch"
```

## 已做验证与看结果的重点

- 原 v6 和固定报告器的 18 项 CPU 测试通过。
- 实际空 O 输入的 CPU 可控回答重放通过三个原模型阶段、状态导出和真实 1600×800 ERP。
  可控回答只验证程序链路，临时结果已丢弃，不是 Qwen 质量实验。
- 21 张观测全部通过准备及检查，保留 3 张空 O 输入。
- 批处理脚本使用替身可执行文件核对：第一组失败后仍执行另外两组；部分报告退出码 1
  不会被误判为没有快照；用户节点参数和 `srun --input=none` 保持有效。
- 本轮没有提交 Slurm 作业，没有调用 Qwen/WildDet/API 或 GPU。

运行后按案例检查：内容是否构成合理的周围世界、是否重复具体观测实例、是否挤在相机
附近、尺寸/高度是否明显异常、声称的支撑/朝向是否落实。按三组分别看失败率与质量，
不以物体更多作为更好，也不根据单张图继续改规则。
