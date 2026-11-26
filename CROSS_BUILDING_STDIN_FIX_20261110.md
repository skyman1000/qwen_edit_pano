**现象和证据**

计划仍有7栋、70张，但运行日志 `cross_building_20261110_150440_xCK7vk.log` 显示：仅第一栋 `2azQ1b91cZZ` 的 observer2d、observer3d、worlds 各阶段执行；三个退出码均为0，10张最终导出全部完成。其余6栋没有阶段日志或退出记录。最终计数检查发现仅10/70完成，因此进程以1退出。没有证据表明是另外6栋的模型生成失败，它们尚未启动。

**根源**

旧调度器使用 `while read ...; do ...; done <<< "$building_list"`，建筑名单位于循环标准输入；其内部的 srun 继承同一输入。Slurm默认将自身标准输入转发给任务，因此可以提前读走后续名单，导致循环在首栋后遇到EOF。

CPU最小复现：输入A/B/C，首个子进程调用 `sys.stdin.read()` 后获得 `B\nC\n`，外层仅执行A；子进程改为DEVNULL且调度使用独立列表后，A/B/C均执行。[Slurm官方输入重定向说明](https://slurm.schedmd.com/srun.html)

此前CPU启动错误测试中的假子进程不读stdin，漏测了这一情况。错误位于调度，不需要改变功能假设、对象数量、类别映射或几何方法。

**修复**

- 新入口用Python列表遍历建筑，名单与stdin完全分离。
- 所有模型子进程的stdin设为DEVNULL；srun显式增加 `--input=none`。
- 已完成建筑先核对全部导出绑定、生成来源以及对原观测的保留，再跳过GPU阶段；不会重采样首栋。
- 仍使用原始生成模块，单张失败和建筑启动失败继续保留；启动错误码不会被覆盖成成功。
- 旧入口及模块已被原计划记录哈希，保持不动。新入口记录独立来源绑定；未放宽原校验，也未修改原计划。

**执行**

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/continue_cross_building_world.sh resume \
  qwen_edit_pano/outputs/cross_building70_20261110_001
```

只检查状态，不调用模型：

```bash
bash qwen_edit_pano/scripts/continue_cross_building_world.sh status \
  qwen_edit_pano/outputs/cross_building70_20261110_001
```

仅更新可视化：将上述 `status` 换成 `report`。

页面仍为 `qwen_edit_pano/outputs/cross_building70_20261110_001/index.html`，只展示当前版本。

**检查**

6项CPU回归覆盖原缺陷复现、真实读取stdin的假子进程、srun路径和已有分配路径的输入隔离、七栋调度及已完成建筑复用、启动失败隔离与退出码保留、隐藏GPU环境拒绝启动。没有运行真实GPU/API推理。

保留性检查和日志位于 `research/audits/cross_building_stdin_fix_20261110_001`。本文为AI生成分析，应结合原始日志和代码复核。
