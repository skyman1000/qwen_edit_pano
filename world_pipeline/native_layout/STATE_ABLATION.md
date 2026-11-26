# Frozen Panorama: layout pixels × predicted state text

Prepared on 2026-11-16. The assistant performed CPU preparation/checks only. GPU generation is run by the user.

Default inputs are source-protocol cases **1,4,6**: guest-room, kitchen and restoration room, with **14,18,8 objects** retained. These are diagnostic failure-mode examples, not a blind quality benchmark. Local images, named ERP PNGs and source states are reused unchanged from the completed `native_local_ERP_reference_dev6_v1` input bundle. Generated outputs from that experiment are not reused, because this experiment changes the shared role instruction.

Four freshly generated outputs per case:

| Arm | Native images | Compiled state text |
|---|---|---|
| `local` | Local | absent |
| `layout` | Local + existing named ERP | absent |
| `state` | Local | present |
| `layout_state` | Local + existing named ERP | present |

The role prompt is identical across all four arms. Only `state` and `layout_state` append the same per-case state specification. This specification contains the listed visible object names/counts and each additional predicted instance's name and horizontal camera azimuth, derived using `atan2(x,z)`. No object is dropped, no position is repaired. Numeric heights, sizes, distances, support relations, per-image polished captions and `completion_reason` are not sent in the text. The old layout PNG still contains its original unverified vertical geometry; the shared role instruction describes it as approximate horizontal guidance. This is a coarse-condition diagnostic, not full 3D control.

All arms keep epoch015 Panorama LoRA0.5, 1024×2048 output,28steps,CFG4, target circular padding1, original per-case seed and an explicitly identical initial target noise tensor. No World Adapter, no training, no GT RGB/masks, no hashes or downloads. A read-only runtime probe verifies the actual native reference counts, VL image counts, both CFG branches and initial target noise. Scheduler timesteps must match across all four arms. Existing single48GB model CPU offload is reused.

CPU inputs are already available at:

`qwen_edit_pano/outputs/native_layout_state_ablation3_v1/input_preview.html`

The source-derived text and all four exact prompts are saved under `inputs/<id>/` in that output. Full experiment settings are in `PROTOCOL.json`. There are12 pending GPU images and no generation at preparation time.

User-run short GPU job:

```bash
cd /data-nfs/gpu1-2/u13529658780/DIT360
srun -p debug --nodelist=GPUX --qos=xx --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=4 --mem=128G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_layout_state.sh
```

Detached alternative:

```bash
sbatch --nodelist=GPUX --qos=xx qwen_edit_pano/world_pipeline/submit_native_layout_state.sh
```

Same command resumes missing outputs. Partial output directories are bound to one GPU UUID/runtime and source/settings; use a new `--output` to change those. CPU preparation may be repeated with `--prepare-only`. Different case selection also requires a new output directory, e.g. `--case-indices 1 --output qwen_edit_pano/outputs/native_layout_state_case1_v1` for four images.

The preceding12-image run took66.3minutes on one L40; this run also generates12 images, with longer text in half of them. Plan roughly1–1.5hours plus scheduling/loading variability; four hours is the job time limit, not an estimated runtime. `--mem=128G` is host RAM.

After completion:

- `index.html`: Local and the four outputs, plus input layout.
- `quality_views/quality.html`: all six fixed90° perspective views.
- `generation/<id>/{local,layout,state,layout_state}.png/.json`: originals and actual input observations.
- `METRICS.json`: Local reconstruction error and paired output differences. Neither is object-layout correctness.
- `COMPLETE.json`: all requested images and recorded probe checks completed.

Review first whether labels disappear, ERP geometry and visible content remain stable, and specified hidden objects appear in the requested camera-relative direction. Compare `state` vs `local`, `layout_state` vs `layout`, and the cost of pixels in `layout` vs `local` / `layout_state` vs `state`. Do not call a change alone successful control. If the pixel reference repeatedly degrades results, do not continue unbounded prompt trials on that representation.

CPU checks performed:

```bash
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -m unittest \
  qwen_edit_pano.world_pipeline.native_layout.test_state_ablation \
  qwen_edit_pano.world_pipeline.native_layout.test_native_layout -v
```

All10passed, covering real source instances, names/angles/unknown heights, factorial prompt isolation, resume rejection for wrong conditions, native noise packing and actual tiny-Qwen multiple-reference influence with unchanged padding/RoPE. Production20B GPU generation has not been executed by the assistant.
