# v6：局部标签作用域与零间隔修复

## 实际根因

失败目录：`outputs/anchored_scm_v5_case001`。F 正常完成；联合配置两次回答均有 6 个对象，分别 867 / 877 tokens，均正常 EOS，预算 8192。

v5 的 `object_rows()` 禁止任何以 `new_`、`obs_` 开头的 key；实际两次回答使用 `new_001` 等局部标签，因此整份回答被拒绝。**局部标签的拼写不是物体状态错误，禁止整个前缀没有必要。** 之前测试固定用 surface/storage 等标签，没有覆盖实际模型的命名习惯。

同一回答全部使用 `clearance_m=0`。原坐标编译函数本来就以 `max(gap,1e-4)` 保持严格在视野外，但前置校验要求 gap>0，使零间隔在进入该公式前就被拒绝。修复前缀后，零间隔会成为下一处失败，因此一并修正。

这次没有到内容覆盖检查、最终坐标或可视化。不能把错误归因于截断、GPU、物体数量或语义不合理。回答中确实有疑似重复观测的物体，仍需后续同世界身份/内容复核，不能因消除了格式报错就宣称隐藏内容正确。

## 有限范围的修改

- key 是单次回答内的局部标签，允许 new_001 等拼写；只检查同一回答内重复及与已知实例 ID 的实际冲突。
- 程序统一分配 `hidden_000` 等最终 ID，并在解析该回答时一次性翻译 support/facing 引用。
- 后续回答可以复用前一回答的局部标签，不会重新解释先前已经规范化的关系。内容检查只看最终 ID，不暴露旧局部 key。
- 零间隔合法，表示触及坐标视野边界。计算时使用 0.0001 m 的数值间隔，并同时记录请求值和实际计算值；不将其改成任意米级距离。
- 负间隔、无效类别、重复身份、未知引用和关系环仍属于真实数据错误。
- 保留 v5 的三阶段生成及近似布局，不增加逐物体类型门槛、数量配额或精确优化器。

两个作用域例子：

```text
第一次回答：key new_001 → hidden_000；key new_002 → hidden_001
第二次回答：key new_001 → hidden_006（合法的另一局部标签）
第二次回答中 support_ref hidden_000 → 引用第一次的真实实例
```

不能把 key 简单改名却不更新关系，也不能在最后合并时用新回答的局部 key 再解释旧关系。

## 当前案例的恢复

CPU `repair` 入口验证旧源码和观测绑定、原图编码、模型/解码/seed、实际请求及完整 EOS 后，用新契约重新解释**第一次完整原始回答**。

恢复保留原始 6 条提议及全部属性，只分配最终 ID 并处理零间隔。不删记录、不按质量从两个回答中挑世界、不把旧失败响应伪装成旧版本已接受的结果。恢复来源和 ID 对照表保存于新目录的 `recovered_inputs`。

F 也按原始请求与响应校验后复用。实际推理从尚未执行的 `surrounding_content_review` 开始；它将检查观测重复和缺失内容。恢复的 6 项是待审查提议，不是已验证的 6 个隐藏真物体。

## 执行命令

CPU 准备好 `outputs/anchored_scm_v6_case001` 后，运行：

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v6_case001
```

结果：`outputs/anchored_scm_v6_case001/index.html`。同一条 resume 可用于失败后续跑。

如需另建恢复目录：

```bash
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6.sh repair \
  qwen_edit_pano/outputs/anchored_scm_v6_case002 \
  --repair-from qwen_edit_pano/outputs/anchored_scm_v5_case001

CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6.sh resume \
  qwen_edit_pano/outputs/anchored_scm_v6_case002
```

从原图/观测重新执行全部三阶段则使用全新目录：

```bash
CAUPANO_SRUN_NODE=GPU3 \
bash qwen_edit_pano/scripts/complete_anchored_scm_world_v6.sh run \
  qwen_edit_pano/outputs/anchored_scm_v6_fresh001 \
  --observations-from qwen_edit_pano/outputs/anchored_scm_v5_case001
```

不要对旧 v5 目录运行 v6。旧源码、原始回答及错误记录保持原样。

## 验证

```bash
CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg MPLCONFIGDIR=/tmp/caupano_functional_pano_v6_mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen3vl/bin/python \
  -m unittest qwen_edit_pano.world_pipeline.completion.test_functional_pano_v6 -q
```

包括真实两份完整失败回答的逐条保留与坐标编译、局部 key 和最终 ID 交叉命名、跨回答重用局部标签、关系引用、别名、零/负间隔、恢复来源验证、只执行待完成阶段、观测冻结及真实渲染器输出。测试不执行 Qwen/GPU/API 推理，不证明实际内容已经合理。
