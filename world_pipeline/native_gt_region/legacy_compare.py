"""Isolated A10000 generation on the same three current validation cases.

Full original GT and the exact current GT instance subset are both displayed.
Equivalent states share one generation. New control LoRA is never loaded here.
"""
import argparse
import copy
import fcntl
import gc
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file

from . import data as d
from . import evaluate as e
from . import diagnose as diag
from ..object_world.data import identity, tensorize
from ..id_binding_world.runtime import WorldBranch, VERSION as OLD_VERSION
from ..grounded_world.cfg_policy import world_cfg_policy
from ..scaled_world.binding import apply_scale, check_scale

OLD = d.ROOT / 'qwen_edit_pano/outputs/object_world_id_A_dual_full_v1/run-1792820440973994739/checkpoint-step010000'
OUTPUT = d.ROOT / 'qwen_edit_pano/outputs/native_region2000_vs_A10000_val3_v1'
VERSION = 'native_region2000_vs_legacy_A10000_v1'
ARMS = ('A10000_full_GT', 'A10000_same_objects')


def matched_row(row, objects):
    byid = {o['instance_id']: o for o in row['objects']}; wanted = {o['id'] for o in objects}
    if not wanted <= set(byid): raise ValueError('Current objects missing in legacy GT')
    for obj in objects:
        old = byid[obj['id']]
        if (old['category_id'] != obj['category_id'] or not old['center_valid'] or not old['size_valid']
                or old['center_local_m'] != obj['center_local_m'] or old['size_aabb_local_m'] != obj['size_aabb_local_m']):
            raise ValueError('Same-ID geometry/category differs between old and new GT')
    return dict(id=row['id'], objects=[copy.deepcopy(o) for o in row['objects'] if o['instance_id'] in wanted])


def load_world(protocol, device):
    config = protocol['legacy_config']; arch = d.read(Path(protocol['base_snapshot']) / 'transformer/config.json')
    world = WorldBranch(arch['num_attention_heads'] * arch['attention_head_dim'],
        config['blocks'], config['width'], config['binding_block'])
    state = load_file(str(OLD / 'world.safetensors'), device='cpu')
    if not all(torch.isfinite(t).all() for t in state.values()): raise ValueError('Nonfinite old adapter')
    world.load_state_dict(state, strict=True)
    return world.requires_grad_(False).eval().to(device)


def prepare(output):
    original = d.read(e.OUTPUT / 'PROTOCOL.json'); config = d.read(OLD / 'config.json')
    if (config['version'] != OLD_VERSION or config['group'] != 'A' or config['condition'] != 'full'
            or config['binding_weight'] != 0 or d.read(OLD / 'COMPLETE.json')['step'] != 10000):
        raise ValueError('Expected original complete A10000 checkpoint')
    plan = config['pack_plan']
    for oldkey, newkey in [('base_snapshot', 'base_snapshot'), ('base_checkpoint', 'base_checkpoint'),
            ('height', 'height'), ('padding_columns', 'padding_columns'), ('prompt', 'prompt')]:
        if plan[oldkey] != original[newkey]: raise ValueError('Legacy and new base/task differs')
    if config['pano_lora_scale'] != original['pano_lora_scale']: raise ValueError('Panorama scale differs')
    selected = [next(c for c in original['cases'] if c['id'].startswith(h + '_')) for h in diag.HOUSES]
    wanted = {c['id'] for c in selected}; rows = {}; train_houses = set()
    for line in (Path(config['pack']) / 'samples.jsonl').open():
        row = json.loads(line)
        if row['split'] == 'train': train_houses.add(row['scene_id'])
        if row['id'] in wanted: rows[row['id']] = row
    cases = []
    for current in selected:
        row = rows[current['id']]
        if identity(row) != current['source'] or row['split'] != 'val' or row['scene_id'] in train_houses:
            raise ValueError('Legacy source/split mismatch')
        states = {ARMS[0]: dict(id=row['id'], objects=copy.deepcopy(row['objects'])),
            ARMS[1]: matched_row(row, current['objects']['gt_state'])}
        case = {k: copy.deepcopy(current[k]) for k in ('id', 'seed', 'local', 'GT', 'source')}
        case.update(states=states, equivalent_states=states[ARMS[0]] == states[ARMS[1]])
        cases.append(case)
    keys = ('base_snapshot', 'base_checkpoint', 'height', 'width', 'padding_columns', 'latent_channels',
        'prompt', 'negative_prompt', 'steps', 'text_cfg', 'pano_lora_scale', 'pano_file', 'checkpoint', 'control_file')
    protocol = {k: original[k] for k in keys}
    protocol.update(version=VERSION, legacy_checkpoint=str(OLD),
        legacy_files={name: e.native.stat(OLD / name) for name in ('world.safetensors', 'config.json', 'COMPLETE.json')},
        legacy_config={k: config[k] for k in ('version', 'group', 'condition', 'blocks', 'width', 'binding_block', 'category_encoding')},
        max_objects=plan['max_objects'], cases=cases, arms=list(ARMS), images=6,
        unique_new_images=sum(1 if c['equivalent_states'] else 2 for c in cases),
        source_evaluation=e.native.stat(e.OUTPUT / 'PROTOCOL.json'), diagnostic_root=str(diag.OUTPUT),
        world_cfg_policy='both', new_region_LoRA_loaded=False, GT_RGB_input=False, hashes_computed=False,
        note='Practical old10000 vs new2000, different training budgets/conditioning architectures. '
            'Legacy keeps its learned category IDs and both-CFG injection. Same-object arm matches instances/geometry, '
            'not fine-name semantic representations. Images are regenerated with the current explicit noise seeds.')
    if (output / 'PROTOCOL.json').exists() and d.read(output / 'PROTOCOL.json') != protocol:
        raise ValueError('Legacy comparison protocol changed; choose a new output')
    d.atomic_json(output / 'PROTOCOL.json', protocol)
    world = load_world(protocol, 'cpu'); del world
    reuse_equivalent(output, protocol)
    d.atomic_json(output / 'PREPARED.json', dict(cases=3, displayed_legacy_images=6,
        unique_new_images=protocol['unique_new_images'], pending=len(pending(output, protocol)),
        objects={c['id']: {a: len(c['states'][a]['objects']) for a in ARMS} for c in cases},
        old_state_dict_strict_load=True, GPU=False, hashes_computed=False))
    return protocol


def expected(protocol, case, arm):
    return dict(version=VERSION, id=case['id'], arm=arm, seed=case['seed'],
        legacy_checkpoint=protocol['legacy_checkpoint'], legacy_files=protocol['legacy_files'],
        pano_file=protocol['pano_file'], pano_lora_scale=protocol['pano_lora_scale'],
        prompt=protocol['prompt'], negative_prompt=protocol['negative_prompt'], steps=protocol['steps'],
        text_cfg=protocol['text_cfg'], world_cfg_policy='both', source=case['source'], state=case['states'][arm],
        new_region_LoRA_loaded=False)


def validate_record(protocol, case, arm, record):
    if any(record.get(k) != v for k, v in expected(protocol, case, arm).items()):
        raise ValueError('Saved legacy inference differs')
    e.native.validate_observation(record['observed'], 1, protocol['steps'])
    if record['branch_calls'] != dict(policy='both', cond=28, uncond=28, disabled_uncond=0):
        raise ValueError('Legacy CFG policy changed')


def reuse_equivalent(output, protocol):
    for case in protocol['cases']:
        if not case['equivalent_states']: continue
        folder = output / 'generation' / case['id']; first = folder / ARMS[0]; second = folder / ARMS[1]
        if first.with_suffix('.png').exists() and first.with_suffix('.json').exists():
            record = d.read(first.with_suffix('.json')); validate_record(protocol, case, ARMS[0], record)
            diag.copy_file(first.with_suffix('.png'), second.with_suffix('.png'))
            if not second.with_suffix('.json').exists():
                record.update(expected(protocol, case, ARMS[1])); record['identical_state_reused_from'] = str(first)
                d.atomic_json(second.with_suffix('.json'), record)


def pending(output, protocol):
    jobs = []
    for case in protocol['cases']:
        for arm in ARMS:
            stem = output / 'generation' / case['id'] / arm
            if stem.with_suffix('.json').exists(): validate_record(protocol, case, arm, d.read(stem.with_suffix('.json')))
            if arm == ARMS[1] and case['equivalent_states']: continue
            if not (stem.with_suffix('.png').exists() and stem.with_suffix('.json').exists()): jobs.append((case, arm))
    return jobs


def render(output, protocol):
    reuse_equivalent(output, protocol); jobs = pending(output, protocol)
    if not jobs: return
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.inference_state import enforce_inference_eval
    require_cuda('legacy_A10000_current_validation', output)
    vae = AutoencoderKLQwenImage.from_pretrained(protocol['base_snapshot'], subfolder='vae',
        torch_dtype=torch.float32, local_files_only=True, low_cpu_mem_usage=True)
    pipe = PairedPanoPipeline.from_pretrained(protocol['base_snapshot'], vae=vae, torch_dtype=torch.bfloat16,
        local_files_only=True, low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32)
    base = Path(protocol['base_checkpoint']); config = d.read(base / 'pano_config.json')
    pipe.transformer.add_adapter(LoraConfig(r=config['rank'], lora_alpha=config['lora_alpha'],
        lora_dropout=0., target_modules=config['targets']), adapter_name='pano')
    result = set_peft_model_state_dict(pipe.transformer, load_file(str(base / 'adapter_resume.safetensors')), adapter_name='pano')
    if result.unexpected_keys or any('lora_' in k for k in result.missing_keys): raise ValueError('Incomplete Panorama weights')
    pipe.transformer.to(dtype=torch.bfloat16); apply_scale(pipe.transformer, protocol['pano_lora_scale'], 'pano')
    pipe.enable_pano(protocol['padding_columns'])
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        enforce_inference_eval(module); module.requires_grad_(False)
    d.atomic_json(output / 'PANO_SCALE.json', check_scale(pipe.transformer, .5, 'pano'))
    world = load_world(protocol, 'cuda:0'); world.attach(pipe.transformer)
    configure_pipeline_memory(pipe, output); probe = e.native.NativeProbe(pipe)
    try:
        for i, (case, arm) in enumerate(jobs, 1):
            tick = time.monotonic(); noise = e.native.initial_noise(protocol, case['seed'])
            probe.reset(noise, protocol['height'], protocol['width'], protocol['padding_columns'])
            with Image.open(case['local']) as im: local = im.convert('RGB')
            tensors = tuple(t.to('cuda:0') for t in tensorize(case['states'][arm], protocol['max_objects']))
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                world.clear_context(); world.set_world(tensors)
                with world_cfg_policy(pipe.transformer, world, 'both') as calls:
                    image = pipe(image=local, prompt=protocol['prompt'], negative_prompt=protocol['negative_prompt'],
                        height=protocol['height'], width=protocol['width'], num_inference_steps=protocol['steps'],
                        true_cfg_scale=protocol['text_cfg'], generator=torch.Generator(device='cpu').manual_seed(case['seed']),
                        latents=noise.clone()).images[0]
            observed = probe.result(); e.native.validate_observation(observed, 1, protocol['steps'])
            timesteps = pipe.scheduler.timesteps.detach().float().cpu().tolist()
            reference = d.read(e.OUTPUT / 'generation' / case['id'] / 'gt_state.json')
            if timesteps != reference['timesteps']: raise ValueError('Legacy/new scheduler differs')
            if image.size != (protocol['width'], protocol['height']): raise ValueError('Wrong legacy ERP size')
            stem = output / 'generation' / case['id'] / arm; stem.parent.mkdir(parents=True, exist_ok=True)
            temp = stem.with_suffix('.tmp.png'); image.save(temp); temp.replace(stem.with_suffix('.png'))
            record = dict(**expected(protocol, case, arm), observed=observed, branch_calls=calls,
                timesteps=timesteps, diagnostics=world.diagnostics(), seconds=time.monotonic() - tick,
                gpu=torch.cuda.get_device_name(0), peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3)
            validate_record(protocol, case, arm, record); d.atomic_json(stem.with_suffix('.json'), record)
            print(dict(stage='legacy_A10000', completed=i, total=len(jobs), id=case['id'], arm=arm,
                seconds=record['seconds']), flush=True)
            world.clear_context(); del image, noise, tensors; gc.collect(); torch.cuda.empty_cache()
            reuse_equivalent(output, protocol)
    finally: world.clear_context(); probe.close()


def summarize(output, protocol):
    reuse_equivalent(output, protocol)
    if pending(output, protocol): raise ValueError('Finish legacy generation before comparison')
    from ..grounded_world.old_panel_compare import quality_views
    from qwen_pano.caupano.world_view import local_rays, sample_erp
    original = d.read(e.OUTPUT / 'PROTOCOL.json'); original_cases = {c['id']: c for c in original['cases']}
    diagnostic = d.read(diag.OUTPUT / 'PROTOCOL.json') if (diag.OUTPUT / 'PROTOCOL.json').exists() else None
    diag_cases = {c['id']: c for c in diagnostic['cases']} if diagnostic else {}
    sources = {}; metrics = []; sections = []
    for case in protocol['cases']:
        sid = case['id']; current = original_cases[sid]
        paths = dict(GT_original=case['GT'],
            no_state=str(e.OUTPUT / 'generation' / sid / 'no_state.png'),
            **{a: str(output / 'generation' / sid / (a + '.png')) for a in ARMS})
        for arm in ('no_state', 'gt_state'):
            diag.verify_record(original, current, arm, d.read(e.OUTPUT / 'generation' / sid / (arm + '.json')))
        if sid in diag_cases:
            for arm in ('gt_interface_only', 'gt_control_05'):
                stem = diag.OUTPUT / 'generation' / sid / arm
                if stem.with_suffix('.png').exists() and stem.with_suffix('.json').exists():
                    diag.verify_record(diagnostic, diag_cases[sid], arm, d.read(stem.with_suffix('.json')))
                    paths[diag.DISPLAY[arm]] = str(stem.with_suffix('.png'))
        paths['new2000_GT_1.0'] = str(e.OUTPUT / 'generation' / sid / 'gt_state.png')
        sources[sid] = paths
        with Image.open(case['GT']) as im: gt = np.asarray(im, dtype=np.float32) / 255
        with Image.open(case['local']) as im: local = np.asarray(im.resize((512, 512)), dtype=np.float32) / 255
        values = {}
        for name, path in paths.items():
            if name == 'GT_original': continue
            with Image.open(path) as im: pixels = np.asarray(im, dtype=np.float32) / 255
            values[name] = dict(Local_RGB_MAE=float(np.abs(sample_erp(pixels, local_rays(512)) - local).mean()),
                GT_RGB_MAE=float(np.abs(pixels - gt).mean()))
        metrics.append(dict(id=sid, rows=values))
        sections.append('<h2>' + sid + '</h2><img style="max-width:300px" src="' +
            html.escape(os.path.relpath(case['local'], output), quote=True) + '"><p>Rows: ' +
            html.escape(' / '.join(paths)) + '</p><img loading="lazy" style="max-width:100%" src="quality_views/' + sid + '/erp.jpg">')
    note = ('Old A10000: original learned ID Encoder/Adapter at blocks20/40/59, both CFG branches. '
        'Full_GT is its original input; same_objects uses identical instance IDs/centers/sizes to the new model. '
        'New2000: native regional control LoRA. Same Local/task/explicit noise/28 steps/CFG4/Panorama0.5; '
        'different training budgets and semantic interfaces, not a matched-budget architecture ablation.')
    quality_views(sources, output / 'quality_views', note)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:24px}</style>'
        '<h1>Old A10000 vs new regional LoRA2000</h1><p>' + html.escape(note) + '</p>'
        '<p><a href="quality_views/quality.html">Six faces and source PNGs</a> | '
        '<a href="' + html.escape(os.path.relpath(diag.OUTPUT / 'index.html', output), quote=True) +
        '">Control-strength and pool-table movement comparison</a></p>' + ''.join(sections))
    d.atomic_json(output / 'METRICS.json', dict(rows=metrics, note='Pixel metrics only; evaluate object identity, position and image quality visually.'))
    d.atomic_json(output / 'COMPLETE.json', dict(version=VERSION, legacy_displayed_images=6,
        legacy_unique_generations=protocol['unique_new_images'], training=False,
        diagnostic_complete=(diag.OUTPUT / 'COMPLETE.json').exists(), visualization=str(output / 'index.html')))
    print(dict(complete=True, visualization=str(output / 'index.html')), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('all', 'prepare', 'render', 'summarize'), default='all')
    p.add_argument('--output', type=Path, default=OUTPUT)
    args = p.parse_args(); torch.set_num_threads(4); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('render', 'summarize'):
        protocol = d.read(output / 'PROTOCOL.json')
        (render if args.stage == 'render' else summarize)(output, protocol); return
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); protocol = prepare(output)
        print(dict(legacy_pending=len(pending(output, protocol)), training=False, output=str(output)), flush=True)
        if args.stage == 'prepare': return
        subprocess.run([sys.executable, '-u', '-m', __spec__.name, '--stage', 'render', '--output', str(output)], check=True)
        summarize(output, protocol)


if __name__ == '__main__': main()
