"""Frozen Panorama: a 2x2 comparison of named ERP pixels and compiled state text."""
import argparse
from collections import Counter
import fcntl
import gc
import html
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from ..build_polished_world import ROOT, read, atomic_json
from . import run as native
from .layout import named_objects

VERSION = 'native_local_layout_state_factorial_v1'
SOURCE = native.OUTPUT
OUTPUT = ROOT / 'qwen_edit_pano/outputs/native_layout_state_ablation3_v1'
ARMS = {
    'local': dict(layout=False, state_text=False),
    'layout': dict(layout=True, state_text=False),
    'state': dict(layout=False, state_text=True),
    'layout_state': dict(layout=True, state_text=True),
}
ROLE_PROMPT = (
    'Expand the photograph in Picture 1 into one photorealistic 360-degree equirectangular panorama, '
    'with width twice its height. Keep the input viewing direction at the center and preserve the '
    'visible objects and their photographic appearance. '
    'If Picture 2 is supplied, it is a schematic ERP layout of the SAME scene from the SAME camera. '
    'Use its named objects and horizontal box locations as approximate layout guidance. '
    'Use box locations and leader endpoints, rather than displaced text-label locations. '
    'The center is forward, three-quarters across is camera-right, one-quarter across is camera-left, '
    'and the two outer edges meet behind the camera. This is not an ordinary perspective layout. '
    'Hidden-object heights and sizes in the diagram are unverified approximations. '
    'If predicted object text is supplied, use its names, counts and camera-relative horizontal directions '
    'to guide the unseen surroundings. These predictions must not replace visible objects. '
    'Unlisted objects and blank diagram areas are unspecified, not required to be empty. '
    'Match the appearance of Picture 1. Output only one seamless panoramic photograph, '
    'without schematic text, labels, identifiers, colored lines, boxes or diagram panels.'
)


def checked_source(item):
    if native.stat(item['path']) != item:
        raise ValueError('Source size/mtime/path changed: ' + item['path'])


def direction(azimuth):
    # Positive azimuth rotates from camera-forward toward camera-right.
    sectors = ('forward', 'front-right', 'right', 'rear-right', 'rear', 'rear-left', 'left', 'front-left')
    return sectors[int(math.floor((azimuth % 360 + 22.5) / 45)) % 8]


def compile_state(state, labels):
    objects = named_objects(state, labels)
    if {o['track_id'] for o in state['objects']} != {l['id'] for l in labels}:
        raise ValueError('Final state and layout label IDs differ')
    by_id = {o['track_id']: o for o in state['objects']}
    observed = []; hidden = []; records = []
    for obj in objects:
        evidence = by_id[obj['id']].get('local_evidence')
        if evidence not in ('visible', 'unobserved'):
            raise ValueError('Unknown observation status: ' + obj['id'])
        name = obj['name'].replace('_', ' ')
        x, _, z = obj['center_local_m']
        angle = math.degrees(math.atan2(x, z)) if math.hypot(x, z) > 1e-8 else None
        # Canonicalize the rear seam; +180 and -180 denote the same direction.
        if angle is not None:
            angle = (angle + 180) % 360 - 180
        row = dict(id=obj['id'], name=name, local_evidence=evidence,
            azimuth_deg=angle, direction=direction(angle) if angle is not None else 'unspecified',
            height_constraint=None, size_constraint=None, distance_constraint=None)
        records.append(row)
        if evidence == 'visible':
            observed.append(name)
        else:
            bearing = ('horizontal direction unspecified' if angle is None else
                f'camera-relative {row["direction"]}, azimuth {angle:+.0f} degrees')
            hidden.append(f'- One {json.dumps(name, ensure_ascii=False)}: {bearing}.')
    counts = Counter(observed)
    text = ['PREDICTED OBJECT SPECIFICATION. Directions are relative to the input camera: '
        '0 degrees forward, +90 right, -90 left, and +/-180 behind at the ERP seam.']
    if counts:
        text.append('Listed visible objects, to preserve from Picture 1 (this list may be incomplete): ' +
            '; '.join(f'{n} {json.dumps(name, ensure_ascii=False)}' for name, n in counts.items()) + '.')
    else:
        text.append('No visible-object inventory was supplied; still preserve all content visible in Picture 1.')
    if hidden:
        text.append('Additional predicted instances outside the input view (not measured):')
        text.extend(hidden)
    else:
        text.append('No additional instances are specified; the unseen area is otherwise unspecified.')
    text.append('No numeric height, size or distance constraints are provided. '
        'No support, floor or adjacency relation is asserted by this specification.')
    return dict(text='\n'.join(text), objects=records, visible_count=len(observed), hidden_count=len(hidden),
        geometry_changed=False, objects_removed=False, completion_reason_used=False,
        policy='all named instances; visible inventory and hidden horizontal bearings only; no inferred relations')


def arm_prompt(case, arm):
    return ROLE_PROMPT + ('\n\n' + case['state_specification']['text'] if ARMS[arm]['state_text'] else '')


def parse_indices(value, count):
    indices = [int(x.strip()) for x in value.split(',')]
    if not indices or len(indices) != len(set(indices)) or any(i < 1 or i > count for i in indices):
        raise ValueError('Use distinct 1-based case indices from the source protocol')
    return [i - 1 for i in indices]


def prepare(output, source, indices):
    original = read(source / 'PROTOCOL.json')
    if original['version'] != native.VERSION or original['World_adapter'] or original['GT_images']:
        raise ValueError('Expected the existing predicted native Local/ERP source protocol')
    if original['pano_lora_scale'] != .5 or original['height'] != 1024 or original['width'] != 2048:
        raise ValueError('Unexpected frozen Panorama contract')
    for item in original['base_files'].values():
        checked_source(item)
    cases = []
    for i in parse_indices(indices, len(original['cases'])):
        case = original['cases'][i].copy()
        for key in ('local', 'state', 'labels', 'layout', 'layout_metadata'):
            checked_source(case[key])
        state = read(case['state']['path']); labels = read(case['labels']['path'])
        if state['id'] != case['id'] or case['hfov_degrees'] != 90:
            raise ValueError('State/Local camera contract differs')
        spec = compile_state(state, labels)
        layout = read(case['layout_metadata']['path'])
        if layout['contract']['objects'] != named_objects(state, labels):
            raise ValueError('The reference image and text must describe the same state')
        case['state_specification'] = spec
        cases.append(case)
    keys = ('base_snapshot', 'base_checkpoint', 'base_files', 'height', 'width', 'padding_columns',
        'latent_channels', 'negative_prompt', 'steps', 'text_cfg', 'pano_lora_scale', 'initial_noise')
    protocol = {k: original[k] for k in keys}
    protocol.update(version=VERSION, cases=cases, arms=ARMS, images=4 * len(cases), role_prompt=ROLE_PROMPT,
        source_protocol=native.stat(source / 'PROTOCOL.json'), case_indices=indices,
        selection='preselected diagnostic failure modes: source cases 1 guest-room, 4 kitchen, 6 restoration by default; not blind evaluation',
        completion_reason=False, polished_caption=False, GT_images=False, GT_masks=False, World_adapter=False,
        training_steps=0, hashes_computed=False, reference_geometry_modified=False,
        factorial='layout pixel reference present/absent x compiled state text present/absent',
        note='All four arms are newly generated. Hidden height is omitted from text but remains in the unchanged schematic.')
    path = output / 'PROTOCOL.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Protocol/source changed; choose a new --output')
    atomic_json(path, protocol)
    for case in cases:
        folder = output / 'inputs' / case['id']; folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'STATE_SPECIFICATION.json', case['state_specification'])
        (folder / 'state.txt').write_text(case['state_specification']['text'] + '\n')
        for arm in ARMS:
            (folder / (arm + '_prompt.txt')).write_text(arm_prompt(case, arm) + '\n')
    atomic_json(output / 'PREPARED.json', dict(version=VERSION, cases=len(cases), images=protocol['images'],
        GPU=False, hashes_computed=False, World_adapter=False))
    preview = ['<!doctype html><meta charset="utf-8"><title>Local/layout/state factorial inputs</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%}.local{max-width:280px}pre{white-space:pre-wrap}</style>',
        '<h1>Prepared diagnostic inputs</h1><p>Four arms per case: local, layout, state, layout_state. '
        'All names retained; hidden numeric height/size/distance omitted from text. Original geometry is unchanged.</p>',
        '<details><summary>Shared task and role prompt</summary><pre>' + html.escape(ROLE_PROMPT) + '</pre></details>']
    for case in cases:
        local = html.escape(os.path.relpath(case['local']['path'], output), quote=True)
        layout = html.escape(os.path.relpath(case['layout']['path'], output), quote=True)
        preview.append('<article><h2>' + html.escape(case['id']) + '</h2><img class="local" src="' + local +
            '"><p>Unchanged layout</p><img src="' + layout + '"><pre>' +
            html.escape(case['state_specification']['text']) + '</pre></article>')
    (output / 'input_preview.html').write_text(''.join(preview))
    return protocol


def expected(protocol, case, arm):
    return dict(version=VERSION, id=case['id'], seed=case['seed'], arm=arm, source=case,
        prompt=arm_prompt(case, arm), negative_prompt=protocol['negative_prompt'], steps=protocol['steps'],
        text_cfg=protocol['text_cfg'], pano_lora_scale=protocol['pano_lora_scale'],
        base_snapshot=protocol['base_snapshot'], base_checkpoint=protocol['base_checkpoint'], base_files=protocol['base_files'],
        reference_images=2 if ARMS[arm]['layout'] else 1, scene_specific_text=ARMS[arm]['state_text'], World_adapter=False)


def pending(output, protocol):
    jobs = []
    for case in protocol['cases']:
        for arm in ARMS:
            stem = output / 'generation' / case['id'] / arm
            if stem.with_suffix('.json').exists():
                record = read(stem.with_suffix('.json'))
                if any(record.get(k) != v for k, v in expected(protocol, case, arm).items()):
                    raise ValueError('Saved inference input or prompt differs')
                if not (output / 'EXECUTION.json').exists() or record['execution'] != read(output / 'EXECUTION.json'):
                    raise ValueError('Saved inference runtime differs')
                native.validate_observation(record['observed'], 2 if ARMS[arm]['layout'] else 1, protocol['steps'])
            if not (stem.with_suffix('.png').exists() and stem.with_suffix('.json').exists()):
                jobs.append((case, arm))
    return jobs


def render(output, protocol):
    jobs = pending(output, protocol)
    if not jobs:
        return
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from ..scaled_world.binding import apply_scale, check_scale
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.inference_state import enforce_inference_eval
    require_cuda('native_layout_state_factorial', output)
    props = torch.cuda.get_device_properties(0)
    signature = dict(gpu=torch.cuda.get_device_name(0), uuid=str(props.uuid), torch=torch.__version__, cuda=torch.version.cuda,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32)
    if (output / 'EXECUTION.json').exists() and read(output / 'EXECUTION.json')['signature'] != signature:
        raise ValueError('Resume on the same GPU/runtime or choose a new --output')
    vae = AutoencoderKLQwenImage.from_pretrained(protocol['base_snapshot'], subfolder='vae', torch_dtype=torch.float32,
        local_files_only=True, low_cpu_mem_usage=True)
    pipe = PairedPanoPipeline.from_pretrained(protocol['base_snapshot'], vae=vae, torch_dtype=torch.bfloat16,
        local_files_only=True, low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32)
    pipe.load_lora_weights(protocol['base_checkpoint'], weight_name='pytorch_lora_weights.safetensors',
        adapter_name='pano', local_files_only=True, use_safetensors=True)
    apply_scale(pipe.transformer, .5, 'pano'); pipe.enable_pano(protocol['padding_columns'])
    if getattr(pipe.transformer, '_oracle_world_attached', False):
        raise ValueError('No World Adapter is allowed')
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        enforce_inference_eval(module); module.requires_grad_(False)
    atomic_json(output / 'PANO_SCALE.json', check_scale(pipe.transformer, .5, 'pano'))
    memory = configure_pipeline_memory(pipe, output)
    execution = dict(signature=signature, memory=memory['mode'])
    if (output / 'EXECUTION.json').exists() and read(output / 'EXECUTION.json') != execution:
        raise ValueError('Inference memory placement changed; choose a new --output')
    atomic_json(output / 'EXECUTION.json', execution)
    probe = native.NativeProbe(pipe)
    try:
        for index, (case, arm) in enumerate(jobs, 1):
            tick = time.monotonic(); folder = output / 'generation' / case['id']; folder.mkdir(parents=True, exist_ok=True)
            noise = native.initial_noise(protocol, case['seed'])
            probe.reset(noise, protocol['height'], protocol['width'], protocol['padding_columns'])
            with Image.open(case['local']['path']) as image:
                images = [image.convert('RGB')]
            if ARMS[arm]['layout']:
                with Image.open(case['layout']['path']) as image:
                    images.append(image.convert('RGB'))
            kwargs = expected(protocol, case, arm)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result = pipe(image=images if len(images) == 2 else images[0], prompt=kwargs['prompt'],
                    negative_prompt=protocol['negative_prompt'], height=protocol['height'], width=protocol['width'],
                    num_inference_steps=protocol['steps'], true_cfg_scale=protocol['text_cfg'],
                    generator=torch.Generator(device='cpu').manual_seed(case['seed']), latents=noise.clone()).images[0]
            observed = probe.result(); native.validate_observation(observed, kwargs['reference_images'], protocol['steps'])
            timesteps = pipe.scheduler.timesteps.detach().float().cpu().tolist()
            for other in ARMS:
                path = folder / (other + '.json')
                if path.exists() and read(path)['timesteps'] != timesteps:
                    raise ValueError('Sampling timesteps differ across factorial arms')
            if result.size != (2048, 1024):
                raise ValueError('Wrong ERP dimensions')
            tmp = folder / (arm + '.tmp.png'); result.save(tmp); tmp.replace(folder / (arm + '.png'))
            atomic_json(folder / (arm + '.json'), dict(**kwargs, execution=execution, observed=observed,
                timesteps=timesteps, seconds=time.monotonic()-tick, peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3))
            print(dict(stage='layout_state_render', completed=index, total=len(jobs), id=case['id'], arm=arm,
                seconds=time.monotonic()-tick, observed=observed), flush=True)
            del images, noise, result; gc.collect()
    finally:
        probe.close()
    del pipe, vae; gc.collect(); torch.cuda.empty_cache()


def summarize(output, protocol):
    if pending(output, protocol):
        raise ValueError('Finish all four arms before summary')
    from ..grounded_world.old_panel_compare import quality_views
    from qwen_pano.caupano.world_view import local_rays, sample_erp
    sources = {}; rows = []; effects = []
    body = ['<!doctype html><meta charset="utf-8"><title>Local / layout / state comparison</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%}.local{max-width:300px}pre{white-space:pre-wrap}</style>',
        '<h1>Four-arm diagnostic</h1><p>Rows: unchanged named layout, local, layout, state, layout_state. '
        'All outputs freshly generated with the same noise and frozen Panorama0.5. '
        'Local MAE and image changes are not object-layout correctness scores.</p>',
        '<p><a href="quality_views/quality.html">All six fixed perspective views</a> | '
        '<a href="input_preview.html">Inputs and compiled state text</a></p>']
    for case in protocol['cases']:
        sid = case['id']; folder = output / 'generation' / sid
        sources[sid] = {'input_layout': case['layout']['path'], **{a: str(folder / (a+'.png')) for a in ARMS}}
        with Image.open(case['local']['path']) as image:
            local = np.asarray(image.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32)/255
        pixels = {}; maes = {}
        for arm in ARMS:
            with Image.open(folder / (arm+'.png')) as image:
                if image.size != (2048, 1024):
                    raise ValueError('Wrong saved ERP dimensions')
                pixels[arm] = np.asarray(image.convert('RGB'), dtype=np.float32)/255
            maes[arm] = float(np.abs(sample_erp(pixels[arm], local_rays(512))-local).mean())
            rows.append(dict(id=sid, arm=arm, Local_RGB_MAE=maes[arm]))
        pairs = [('layout','local'), ('state','local'), ('layout_state','layout'), ('layout_state','state')]
        effects.append(dict(id=sid, comparisons={a+'_minus_'+b: dict(
            Local_MAE_delta=maes[a]-maes[b], output_RGB_difference=float(np.abs(pixels[a]-pixels[b]).mean())) for a,b in pairs}))
        local_path = html.escape(os.path.relpath(case['local']['path'], output), quote=True)
        body.append('<article><h2>'+html.escape(sid)+'</h2><img class="local" src="'+local_path+'">'+
            '<p>Layout reference / Local / Local+layout / Local+state / Local+layout+state</p>'+
            '<a href="quality_views/'+sid+'/erp.jpg"><img src="quality_views/'+sid+'/erp.jpg"></a>'+ 
            '<details><summary>State text</summary><pre>'+html.escape(case['state_specification']['text'])+'</pre></details></article>')
    quality_views(sources, output / 'quality_views', 'Unchanged predicted layout | local | layout | state | layout_state. '
        'Same role instruction, case noise and Panorama0.5; state text enabled only in the last two arms. No World or GT.')
    (output / 'index.html').write_text(''.join(body))
    atomic_json(output / 'METRICS.json', dict(rows=rows, effects=effects,
        means={a: float(np.mean([r['Local_RGB_MAE'] for r in rows if r['arm']==a])) for a in ARMS},
        note='Fixed-camera Local reconstruction and condition sensitivity only; inspect named objects and directions visually'))
    atomic_json(output / 'COMPLETE.json', dict(version=VERSION, cases=len(protocol['cases']), images=protocol['images'],
        native_reference_counts_verified=True, explicit_target_noise_verified=True, training=False, World_adapter=False,
        visualization=str(output / 'index.html')))
    print(dict(complete=True, images=protocol['images'], visualization=str(output / 'index.html')), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--case-indices', default='1,4,6', help='1-based indices from the previous six-case protocol')
    parser.add_argument('--prepare-only', action='store_true'); parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(4)
    output = args.output.resolve(); allowed = ROOT / 'qwen_edit_pano/outputs'
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError('Use a separate output directory below outputs')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, args.source.resolve(), args.case_indices)
        print(dict(cases=len(protocol['cases']), images=protocol['images'], pending=len(pending(output, protocol)),
            prepare_only=args.prepare_only, output=str(output), World_adapter=False), flush=True)
        if args.prepare_only:
            return
        if not args.summarize_only:
            render(output, protocol)
        summarize(output, protocol)


if __name__ == '__main__':
    main()
