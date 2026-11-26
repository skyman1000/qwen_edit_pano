# Local + named ERP reference: native EditPlus comparison

The first six-case run has now completed. Its actual result review is in
`research/audits/native_layout_results_2026-11-16/REPORT.md`: label copying in the
kitchen and inconsistent state following motivate a separate four-arm diagnostic.
The new entry is `state_ablation.py`; see [STATE_ABLATION.md](STATE_ABLATION.md).
It preserves this original experiment and does not attach or train a World Adapter.

This experiment uses the frozen epoch015 Panorama LoRA at scale0.5 and no custom World branch. Both arms use exactly the same fixed generic prompt, explicit initial target noise,28 steps, CFG4,1024×2048 output and target-only circular padding. `pano_only` supplies only the original Local; `pano_layout` supplies `[Local, newly named ERP]`. No per-scene caption, completion_reason, GT RGB/mask, or extra text legend enters the model. Object names are drawn into the ERP itself.

Sources are existing final predicted G_full and their matching Local files from `research/audits/native_layout_inputs_2026-11-15/INPUTS.jsonl`. Default6 cases: the v6 guest-room example plus seeded house-balanced cases from the final cross-building collection. Repeated physical input IDs across versions are excluded. The panel spans6 houses; no generated-image quality is used to select it. Predicted fields are hypotheses, not ground truth.

The CPU renderer reconstructs all full AABB edges in the Local camera frame, splits the ERP seam, uses full object descriptions rather than coarse numeric classes, and draws large bold wrapped names and leader lines on a fresh PNG. It never edits old ERP images, state geometry, or source Local pixels, and it does not drop objects. Labels are approximate diagram references; small border overlaps can be recorded in LAYOUT.json. The proxy cannot establish true visibility/depth, gravity, or semantic correctness.

CPU preparation has already run:

```bash
bash qwen_edit_pano/world_pipeline/run_native_layout_reference.sh --prepare-only
```

User-run GPU comparison:

```bash
srun -p debug --nodelist=GPUX --qos=xx --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=4 --mem=128G --time=04:00:00 \
  bash qwen_edit_pano/world_pipeline/run_native_layout_reference.sh
```

Or submit the exact same experiment as a detached Slurm job:

```bash
sbatch --nodelist=GPUX --qos=xx qwen_edit_pano/world_pipeline/submit_native_layout_reference.sh
```

Defaults produce12 images. Single48GB GPU uses the existing model CPU offload policy;128G is host RAM. Native two-image conditioning adds tokens, so runtime is only an estimate (roughly1–2h on L40 based on earlier single-image runs); actual memory/performance require the user-run GPU test. All models load locally/offline. The assistant has not submitted GPU jobs or downloaded anything.

Output: `qwen_edit_pano/outputs/native_local_ERP_reference_dev6_v1/`:

- `input_preview.html`: original Local and the fresh named ERP, available after CPU preparation.
- `inputs/<id>/layout_named.png`, `LAYOUT.json`: new reference and complete name/geometry/label-placement records.
- `PROTOCOL.json`: fixed cases/sources/model/prompt/sampling/initial-noise recipe.
- `generation/<id>/{pano_only,pano_layout}.png/.json`: generated originals and actual input observations.
- `index.html`: after all12 generations, Local plus side-by-side ERP review and links.
- `quality_views/quality.html`: ERP and all six fixed90° perspective comparisons, with layout shown as a reference.
- `METRICS.json`: Local RGB reconstruction and image-change diagnostics; neither measures category/layout correctness.
- `COMPLETE.json`: written only after every requested image and record passes checks.

A read-only probe checks the actual native Transformer reference shapes (one or two), positive/negative CFG calls, the VL image-grid count, and the first target input against the explicit padded noise. Full28-step counts and matching scheduler timesteps are checked; a second image that never reaches the model causes an error. No forward output is replaced. Both arms run sequentially in one fresh pipeline on the same GPU. Failed partial output can be resumed with the same command on the same GPU UUID/runtime; another GPU or different sample count needs a new `--output` to avoid mixing protocols.

CPU checks:

```bash
/data-nfs/gpu1-2/u13529658780/.conda/envs/qwen360/bin/python -m unittest \
  qwen_edit_pano.world_pipeline.native_layout.test_native_layout -v
```

Five tests cover camera orientation/seam splitting, full names for a coarse39-class telephone, geometry preservation/invalid fields, exact noise equivalence with installed native packing, true tiny Qwen multi-reference influence with unchanged target/RoPE padding and non-mutating observers, and rejection of bogus saved reference counts. These tests do not certify real20B GPU placement or generation quality.
