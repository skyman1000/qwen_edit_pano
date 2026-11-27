# 全景生成评估

当前对比使用固定的 Matterport3D val923 样本。每种方法的图像路径在历史评估计划中登记。Local、GT 和投影规则由各方法共用。

| 文件 | 负责的指标或流程 |
| --- | --- |
| `evaluate.py` | 25 项补充评估的入口。按阶段执行、续算和合表 |
| `global_eval.py`、`metrics/` | FID 系列、FAED、Places365-IS、CLIP、Q-Align、BRISQUE、NIQE，以及补充指标的数值公式 |
| `reference_metrics.py`、`recompute_standard_ssim.py` | Local / Cube / Nonfront 的 LPIPS、DISTS、SSIM，以及修正后的 Wang RGB SSIM |
| `local_reference_metrics.py`、`verify_reference_metrics.py` | 固定透视投影、图像读取和独立配对指标核验 |
| `dino_erp_benchmark.py`、`dino_cube_benchmark.py` | DINOv2 特征提取和 ERP / Cube / Nonfront 分数 |
| `clip_score_val923.py` | 完整 ERP 与数据集全景描述的 CLIPScore |

`python -m qwen_edit_pano.evolution.evaluate preflight` 核对样本和本地权重。
`all` 执行补充指标。也可以分别执行 `paired`、`clip`、`dino`、`distribution`、`quality`、`perspective`，再运行 `merge`。

从工作区根目录使用 `DiT360/.venv/bin/python`。默认结果路径是
`research/outputs/panorama_extra_val923_v1/`。带 `--limit 6` 时写到
`research/outputs/panorama_extra_val923_v1_pilot6/`，只汇总这六张图的新结果。
全量汇总读取已有的 23 项历史指标，合成 48 行的 `comparison_extended.csv`。
用 `EVALUATION_COMPLETE.json` 确认是否齐全。

上一版补充评估的缓存记录了迁移前的代码路径。如果在同一个输出路径中遇到
`Metric protocol changed`，可用 `--output` 指定新的输出目录。
