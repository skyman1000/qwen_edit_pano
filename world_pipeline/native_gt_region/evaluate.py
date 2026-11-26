"""Matched validation: frozen Panorama / trained GT / trained predicted state.

CPU preparation and gallery; CUDA cache/render stages are user-run only.
The entity encoder, RoPE offsets and full-state routing match this trainer.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import gc
import html
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from peft import LoraConfig, set_peft_model_state_dict
from peft.tuners.lora.layer import LoraLayer
from safetensors.torch import load_file, save_file

from . import data as d
from .cache import encode_entities
from .model import FullGTContext, IMAGE, TEXT
from ..native_layout import run as native
from ..native_layout.layout import value, draw_layout
from ..native_layout.regional_attention import RegionalController, project_regions
from ..native_layout.regional_validation import split_audit
from ..object_world.data import identity, target_image

VERSION = 'native_full_gt_trained_validation_v1'
SOURCE = d.ROOT / 'qwen_edit_pano/outputs/native_hidden_context_val6_v3'
CHECKPOINT = d.OUTPUT / 'train/checkpoint-step002000'
OUTPUT = d.ROOT / 'qwen_edit_pano/outputs/native_gt_region_eval2000_val6_v1'
ARMS = ('no_state', 'gt_state', 'predicted_state')


def case_arms(protocol, case):
    return case.get('arms', protocol['arms'])


def arm_condition(protocol, arm):
    """Keep original protocol defaults; diagnostics may vary scale and state.

    A zero LoRA scale does not disable a requested regional interface.
    """
    if 'arm_settings' in protocol:
        return protocol['arm_settings'][arm]
    return dict(state=None if arm == 'no_state' else arm,
        scale=0. if arm == 'no_state' else protocol['control_scale'])


def predicted_objects(state):
    """Same full-state contract as GT: concrete names and valid camera AABBs.

    Raw category is preferred to a descriptive sentence. A concrete description
    recovers specific nouns such as telephone from a generic `objects` category.
    Observation flags never select, clip, rotate or move objects.
    """
    if state['frame'] != 'local_view_x_right_y_image_up_z_forward_metres' or state['scene_gt_used'] is not False:
        raise ValueError('Predicted state must be camera-local and independent of scene GT')
    objects = []; excluded = []; seen = set()
    for obj in state['objects']:
        oid = str(obj['track_id'])
        if oid in seen: raise ValueError('Duplicate predicted object ID: ' + oid)
        seen.add(oid)
        name = next((d.normalize(n) for n in (obj.get('raw_category'), obj.get('description'))
            if n and d.concrete(n)), None)
        center, size = value(obj, 'center_local_m'), value(obj, 'size_aabb_local_m')
        if name is None:
            excluded.append(dict(id=oid, reason='generic or absent name')); continue
        if center is None or size is None:
            excluded.append(dict(id=oid, reason='geometry marked unknown')); continue
        c, s = np.asarray(center, dtype=float), np.asarray(size, dtype=float)
        if c.shape != (3,) or s.shape != (3,) or not np.isfinite([c, s]).all() or (s <= 0).any():
            raise ValueError('Invalid predicted geometry: ' + oid)
        objects.append(dict(id=oid, name=name, center_local_m=c.tolist(), size_aabb_local_m=s.tolist()))
    return objects, excluded


def supports(objects, plan):
    h = plan['height'] // 16; w = 2 * h; pad = plan['padding_columns']
    if not objects: return torch.zeros(h * (w + 2 * pad), 0, dtype=torch.bool), []
    return project_regions(objects, h, w, pad, plan['projection_supersample'])


def prepare(output, checkpoint=CHECKPOINT, source=SOURCE, indices='1,2,3,4,5,6'):
    from ..native_layout.state_ablation import parse_indices
    from qwen_edit_pano.paired_data import local_image
    config = d.read(checkpoint / 'config.json'); complete = d.read(checkpoint / 'COMPLETE.json')
    if config['version'] != d.VERSION or config['smoke'] or complete['step'] < 1:
        raise ValueError('Use a complete production native full-GT control checkpoint')
    plan, rows = d.inputs(Path(config['pack']))
    if plan != config['plan']: raise ValueError('Training pack and checkpoint differ')
    byid = {r['id']: r for r in rows}; selected = d.read(source / 'PROTOCOL.json')['cases']
    selected = [selected[i] for i in parse_indices(indices, len(selected))]
    _, audit = split_audit(selected, plan['base_checkpoint'])
    train_ids = set(config['train_ids']); houses = {byid[s]['scene_id'] for s in train_ids}
    cases = []
    for src in selected:
        sid = src['id']; row = byid[sid]
        proof = dict(id=sid, native_split=row['split'], in_control_train=sid in train_ids,
            house_in_control_train=row['scene_id'] in houses)
        if row['split'] != 'val' or proof['in_control_train'] or proof['house_in_control_train']:
            raise ValueError('Evaluation sample overlaps control training: ' + sid)
        audit['cases'][len(cases)].update(proof)
        # Source Local was pixel-checked by split_audit; decode the actual ZIP
        # member for the new generation to bind Local and GT to the same row.
        state = d.read(src['state']['path'])
        if state['id'] != sid: raise ValueError('Predicted state ID mismatch')
        predicted, excluded = predicted_objects(state)
        folder = output / 'inputs' / sid; folder.mkdir(parents=True, exist_ok=True)
        local_image(row).save(folder / 'Local.png')
        target_image(row).resize((2 * plan['height'], plan['height']), Image.Resampling.BICUBIC).save(folder / 'GT.png')
        objects = dict(gt_state=row['control_objects'], predicted_state=predicted)
        projections = {}
        for arm, items in objects.items():
            support, details = supports(items, plan)
            np.save(folder / (arm + '_support.npy'), support.numpy())
            d.atomic_json(folder / (arm + '_objects.json'), items)
            projections[arm] = details
            named = [{**o, 'text': o['id'] + ' ' + o['name']} for o in items]
            # These drawings are gallery references, never generator inputs.
            if named: draw_layout(named)[0].save(folder / (arm + '_layout.png'))
            else: Image.new('RGB', (2048, 1024), 'white').save(folder / (arm + '_layout.png'))
        cases.append(dict(id=sid, seed=src['seed'], local=str(folder / 'Local.png'),
            GT=str(folder / 'GT.png'), source=identity(row), predicted_source=native.stat(src['state']['path']),
            objects=objects, excluded_predicted=excluded, excluded_GT=row['excluded_objects'], projections=projections))
    architecture = d.read(Path(plan['base_snapshot']) / 'transformer/config.json')
    protocol = dict(version=VERSION, checkpoint=str(checkpoint), control_file=native.stat(checkpoint / 'control.safetensors'),
        checkpoint_step=complete['step'], control_rank=config['rank'], control_alpha=config['alpha'],
        base_snapshot=plan['base_snapshot'], base_checkpoint=plan['base_checkpoint'],
        pano_file=native.stat(Path(plan['base_checkpoint']) / 'adapter_resume.safetensors'),
        height=plan['height'], width=2 * plan['height'], padding_columns=plan['padding_columns'],
        latent_channels=architecture['in_channels'] // 4, prompt=plan['instruction'], negative_prompt=' ',
        steps=28, text_cfg=4., pano_lora_scale=config['pano_scale'], control_scale=config['control_scale'],
        chunk_size=1024, plan=plan, cases=cases, arms=list(ARMS), images=3 * len(cases),
        no_state='frozen Panorama .5; control LoRA0; no entity tokens or regional routing',
        state_branch='control LoRA1 and full-state regional routing only in conditional CFG branch',
        negative_branch='frozen Panorama .5; control LoRA0; native negative prompt/Local attention',
        state_policy='all concrete valid objects, including observed; same ray/AABB projection as training',
        entity_encoder='exact native_gt_region.cache.encode_entities with real Local and Object clause offsets',
        validation_only=True, GT_RGB_input=False, GT_masks_input=False, scene_caption=False,
        layout_image_input=False, hashes_computed=False, source_protocol=native.stat(source / 'PROTOCOL.json'),
        note='Development validation, not untouched test data. Predicted scenes may differ from the GT scene.')
    if (output / 'PROTOCOL.json').exists() and d.read(output / 'PROTOCOL.json') != protocol:
        raise ValueError('Existing evaluation uses another protocol; choose another --output')
    d.atomic_json(output / 'PROTOCOL.json', protocol); d.atomic_json(output / 'SPLIT_AUDIT.json', audit)
    d.atomic_json(output / 'PREPARED.json', dict(cases=len(cases), images=protocol['images'], GPU=False))
    preview = ['<!doctype html><meta charset="utf-8"><title>Validation inputs</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%}</style>',
        '<h1>Local, evaluation GT and full input states</h1>',
        '<p>No generation yet. GT RGB and layout drawings are display references, not model image inputs.</p>']
    for case in cases:
        sid = case['id']
        preview.append('<h2>' + html.escape(sid) + '</h2><img style="max-width:320px" src="inputs/' + sid +
            '/Local.png"><p>Aligned polished GT</p><img src="inputs/' + sid + '/GT.png">')
        for arm in ARMS[1:]:
            preview.append('<details><summary>' + arm + ': ' + str(len(case['objects'][arm])) +
                ' objects</summary><img src="inputs/' + sid + '/' + arm + '_layout.png"></details>')
    (output / 'input_preview.html').write_text(''.join(preview))
    return protocol


def cache_entities(output, protocol):
    from ..cuda_check import require_cuda
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, CONDITION_IMAGE_SIZE
    jobs = [(c, a) for c in protocol['cases'] for a in dict.fromkeys(
        arm_condition(protocol, arm)['state'] for arm in case_arms(protocol, c)
        if arm_condition(protocol, arm)['state'] is not None)
        if not (output / 'inputs' / c['id'] / (a + '_entities.safetensors')).exists()]
    if not jobs: return
    require_cuda('trained_region_validation_cache', output)
    # No transformer or VAE in this process. Release the VL-only worker before
    # loading the generation pipeline; never retain two full models in RAM.
    pipe = QwenImageEditPlusPipeline.from_pretrained(protocol['base_snapshot'], transformer=None, vae=None,
        torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    pipe.text_encoder.requires_grad_(False).eval().to('cuda:0')
    for i, (case, arm) in enumerate(jobs, 1):
        with Image.open(case['local']) as image: local = image.convert('RGB')
        w, h = calculate_dimensions(CONDITION_IMAGE_SIZE, local.width / local.height)
        local = pipe.image_processor.resize(local, h, w)
        with torch.inference_mode():
            values = encode_entities(pipe, local, case['objects'][arm], protocol['prompt'], 'cuda:0')
        file = output / 'inputs' / case['id'] / (arm + '_entities.safetensors')
        file.parent.mkdir(parents=True, exist_ok=True)
        temp = file.with_suffix('.tmp.safetensors'); save_file(values, str(temp)); temp.replace(file)
        print(dict(stage='validation_entities', completed=i, total=len(jobs), id=case['id'], arm=arm,
            objects=len(case['objects'][arm]), tokens=len(values['entities'])), flush=True)


def load_adapters(model, protocol):
    pano = Path(protocol['base_checkpoint']); config = d.read(pano / 'pano_config.json')
    model.add_adapter(LoraConfig(r=config['rank'], lora_alpha=config['lora_alpha'], lora_dropout=0.,
        target_modules=config['targets']), adapter_name='pano')
    result = set_peft_model_state_dict(model, load_file(str(pano / 'adapter_resume.safetensors')), adapter_name='pano')
    if result.unexpected_keys or any('lora_' in k for k in result.missing_keys):
        raise ValueError('Incomplete Panorama weights')
    model.to(dtype=torch.bfloat16)
    model.add_adapter(LoraConfig(r=protocol['control_rank'], lora_alpha=protocol['control_alpha'],
        lora_dropout=0., target_modules=IMAGE + TEXT), adapter_name='control')
    result = set_peft_model_state_dict(model,
        load_file(str(Path(protocol['checkpoint']) / 'control.safetensors')), adapter_name='control')
    # PEFT also reports the other named adapter as missing; only this adapter is
    # required in its own state dict. No missing control tensor is accepted.
    if result.unexpected_keys or any('.control.' in k and 'lora_' in k for k in result.missing_keys):
        raise ValueError('Incomplete control weights')
    model.set_adapters(['pano', 'control'], weights=[protocol['pano_lora_scale'], protocol['control_scale']])
    model.requires_grad_(False).eval()


class TrainedController(RegionalController):
    """Match CFG conditioning: control on conditional state, off otherwise."""
    def __init__(self, pipe, prompt, scale):
        super().__init__(pipe, prompt)
        self.scale = scale; self.branch_scales = Counter()
        self.layers = [m for m in pipe.transformer.modules() if isinstance(m, LoraLayer) and 'control' in m.scaling]
        if not self.layers: raise ValueError('No control LoRA layers loaded')
        regional_cache = pipe.transformer.cache_context
        @contextmanager
        def cache(name):
            weight = self.scale if name == 'cond' and self.context is not None else 0.
            self.set_scale(weight); self.branch_scales[(name, weight)] += 1
            try:
                with regional_cache(name): yield
            finally: self.set_scale(0.)
        pipe.transformer.cache_context = cache
        self.set_scale(0.)

    def set_scale(self, weight):
        for layer in self.layers: layer.set_scale('control', weight)

    def reset(self, context):
        self.context = context; self.step_index = -1; self.calls.clear(); self.branch_scales.clear()


def expected(protocol, case, arm):
    condition = arm_condition(protocol, arm); state = condition['state']
    return dict(version=protocol['version'], id=case['id'], arm=arm, seed=case['seed'], checkpoint=protocol['checkpoint'],
        control_file=protocol['control_file'], pano_file=protocol['pano_file'], prompt=protocol['prompt'],
        negative_prompt=protocol['negative_prompt'], steps=protocol['steps'], text_cfg=protocol['text_cfg'],
        pano_scale=protocol['pano_lora_scale'], control_scale=condition['scale'],
        objects=[] if state is None else case['objects'][state], source=case['source'],
        predicted_source=case['predicted_source']
            if state in case.get('predicted_condition_states', ['predicted_state']) else None)


def pending(output, protocol):
    jobs = []
    for case in protocol['cases']:
        for arm in case_arms(protocol, case):
            file = output / 'generation' / case['id'] / arm
            if file.with_suffix('.json').exists():
                record = d.read(file.with_suffix('.json'))
                if any(record.get(k) != v for k, v in expected(protocol, case, arm).items()):
                    raise ValueError('Saved inference differs from protocol')
                native.validate_observation(record['observed'], 1, protocol['steps'])
            if not (file.with_suffix('.json').exists() and file.with_suffix('.png').exists()): jobs.append((case, arm))
    return jobs


def render(output, protocol):
    jobs = pending(output, protocol)
    if not jobs: return
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.inference_state import enforce_inference_eval
    require_cuda('trained_region_validation_render', output)
    vae = AutoencoderKLQwenImage.from_pretrained(protocol['base_snapshot'], subfolder='vae',
        torch_dtype=torch.float32, local_files_only=True, low_cpu_mem_usage=True)
    pipe = PairedPanoPipeline.from_pretrained(protocol['base_snapshot'], vae=vae,
        torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32); load_adapters(pipe.transformer, protocol)
    pipe.enable_pano(protocol['padding_columns'])  # Persistent inference padding, unlike temporary training padding.
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        enforce_inference_eval(module); module.requires_grad_(False)
    configure_pipeline_memory(pipe, output)
    controller = TrainedController(pipe, protocol['prompt'], protocol['control_scale']); probe = native.NativeProbe(pipe)
    try:
        for i, (case, arm) in enumerate(jobs, 1):
            tick = time.monotonic(); context = None
            condition = arm_condition(protocol, arm); state = condition['state']
            if state is not None:
                folder = output / 'inputs' / case['id']
                cache = load_file(str(folder / (state + '_entities.safetensors')))
                lengths = cache['entity_lengths'].tolist()
                if lengths:
                    if protocol.get('project_on_render'):
                        support, _ = supports(case['objects'][state], protocol['plan'])
                    else:
                        support = torch.from_numpy(np.load(folder / (state + '_support.npy')))
                    context = FullGTContext(list(cache['entities'].split(lengths)),
                        support, cache['entity_offsets'].tolist(), protocol['chunk_size'])
                    # Render records only use the native noise and CFG checks.
                    context.collect_attention_probe = False
            controller.scale = condition['scale']; controller.reset(context)
            noise = native.initial_noise(protocol, case['seed'])
            probe.reset(noise, protocol['height'], protocol['width'], protocol['padding_columns'])
            with Image.open(case['local']) as image: local = image.convert('RGB')
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result = pipe(image=local, prompt=protocol['prompt'], negative_prompt=protocol['negative_prompt'],
                    height=protocol['height'], width=protocol['width'], num_inference_steps=protocol['steps'],
                    true_cfg_scale=protocol['text_cfg'], generator=torch.Generator(device='cpu').manual_seed(case['seed']),
                    latents=noise.clone()).images[0]
            observed = probe.result(); native.validate_observation(observed, 1, protocol['steps'])
            steps = protocol['steps']; blocks = len(controller.processors); active = context is not None
            if dict(controller.calls) != {'regional_cond' if active else 'native_cond': steps * blocks,
                    'native_uncond': steps * blocks}: raise AssertionError('Regional routing differs')
            if controller.branch_scales != Counter({('cond', condition['scale'] if active else 0.): steps,
                    ('uncond', 0.): steps}): raise AssertionError('CFG LoRA scale differs')
            timesteps = pipe.scheduler.timesteps.detach().float().cpu().tolist()
            folder = output / 'generation' / case['id']; folder.mkdir(parents=True, exist_ok=True)
            for other in case_arms(protocol, case):
                if (folder / (other + '.json')).exists():
                    if d.read(folder / (other + '.json'))['timesteps'] != timesteps: raise AssertionError('Scheduler differs')
            if result.size != (protocol['width'], protocol['height']): raise AssertionError('Wrong ERP size')
            temp = folder / (arm + '.tmp.png'); result.save(temp); temp.replace(folder / (arm + '.png'))
            record = dict(**expected(protocol, case, arm), observed=observed, timesteps=timesteps,
                routing=dict(controller.calls), branch_scales={str(k): v for k, v in controller.branch_scales.items()},
                entity_tokens=context.text_length - context.base_length if active else 0,
                seconds=time.monotonic() - tick, gpu=torch.cuda.get_device_name(0),
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3)
            d.atomic_json(folder / (arm + '.json'), record)
            print(dict(stage='validation_render', completed=i, total=len(jobs), id=case['id'], arm=arm,
                seconds=record['seconds']), flush=True)
            controller.context = None
            del result, noise, context; gc.collect(); torch.cuda.empty_cache()
    finally:
        probe.close(); controller.set_scale(0.); controller.close()


def summarize(output, protocol):
    if pending(output, protocol): raise ValueError('Finish all three arms before summary')
    from ..grounded_world.old_panel_compare import quality_views
    from qwen_pano.caupano.world_view import local_rays, sample_erp
    sources = {}; metrics = []; body = ['<!doctype html><meta charset="utf-8"><title>Trained region validation</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%}pre{white-space:pre-wrap}</style>',
        '<h1>GT / no_state / trained GT state / trained predicted state</h1>',
        '<p>Matched Local, fixed instruction, noise, Panorama LoRA0.5, CFG4, 28 steps. '
        'GT RGB and layout drawings are display references only. Full states include observed objects.</p>',
        '<p><a href="quality_views/quality.html">Six perspective faces and full resolution images</a> | '
        '<a href="SPLIT_AUDIT.json">Validation split checks</a></p>']
    for case in protocol['cases']:
        sid = case['id']; folder = output / 'generation' / sid
        sources[sid] = dict(GT_polished_aligned=case['GT'],
            **{arm: str(folder / (arm + '.png')) for arm in ARMS})
        with Image.open(case['local']) as image: local = np.asarray(image.resize((512, 512)), dtype=np.float32) / 255
        with Image.open(case['GT']) as image: gt = np.asarray(image, dtype=np.float32) / 255
        pixels = {arm: np.asarray(Image.open(folder / (arm + '.png')), dtype=np.float32) / 255 for arm in ARMS}
        metrics.append(dict(id=sid, Local_RGB_MAE={a: float(np.abs(sample_erp(p, local_rays(512)) - local).mean())
                for a, p in pixels.items()}, GT_RGB_MAE={a: float(np.abs(p - gt).mean()) for a, p in pixels.items()},
            difference_from_no_state={a: float(np.abs(pixels[a] - pixels['no_state']).mean()) for a in ARMS[1:]}))
        body.append('<h2>' + html.escape(sid) + '</h2><img style="max-width:320px" src="inputs/' + sid + '/Local.png">'
            '<p>Rows: GT original, no_state, trained GT state, trained predicted state.</p>'
            '<a href="quality_views/' + sid + '/erp.jpg"><img loading="lazy" src="quality_views/' + sid + '/erp.jpg"></a>')
        for arm in ARMS[1:]:
            counts = dict(Counter(o['name'] for o in case['objects'][arm]))
            body.append('<details><summary>' + arm + ' — ' + str(len(case['objects'][arm])) + ' objects</summary>'
                '<pre>' + html.escape(str(counts)) + '</pre><p>Layout is a display only; not an image input.</p>'
                '<img loading="lazy" src="inputs/' + sid + '/' + arm + '_layout.png">'
                '<p><a href="inputs/' + sid + '/' + arm + '_objects.json">Full input fields</a></p></details>')
    quality_views(sources, output / 'quality_views', 'Rows: GT original / frozen Panorama only / trained GT / trained predicted. '
        'GT RGB is evaluation-only. Predicted state need not match the actual GT scene. Development validation.')
    (output / 'index.html').write_text(''.join(body))
    d.atomic_json(output / 'METRICS.json', dict(rows=metrics,
        note='Pixel error/sensitivity only, not semantic object or layout accuracy. Inspect six faces and input states.'))
    d.atomic_json(output / 'COMPLETE.json', dict(images=protocol['images'], checkpoint=protocol['checkpoint'],
        visualization=str(output / 'index.html'), training=False))
    print(dict(complete=True, visualization=str(output / 'index.html')), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('all', 'prepare', 'cache', 'render', 'summarize'), default='all')
    p.add_argument('--output', type=Path, default=OUTPUT); p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    p.add_argument('--source', type=Path, default=SOURCE); p.add_argument('--case-indices', default='1,2,3,4,5,6')
    args = p.parse_args(); torch.set_num_threads(4); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('cache', 'render', 'summarize'):
        protocol = d.read(output / 'PROTOCOL.json')
        {'cache': cache_entities, 'render': render, 'summarize': summarize}[args.stage](output, protocol); return
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, args.checkpoint.resolve(), args.source.resolve(), args.case_indices)
        print(dict(prepared=True, cases=len(protocol['cases']), images=protocol['images'], pending=len(pending(output, protocol))), flush=True)
        if args.stage == 'prepare': return
        for stage in ('cache', 'render'):
            subprocess.run([sys.executable, '-u', '-m', __spec__.name, '--stage', stage, '--output', str(output)], check=True)
        summarize(output, protocol)


if __name__ == '__main__': main()
