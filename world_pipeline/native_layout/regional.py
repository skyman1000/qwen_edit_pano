"""Frozen Panorama: matched no-state / native regional-state inference."""
import argparse
import fcntl
import gc
import html
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from ..build_polished_world import ROOT, read, atomic_json
from . import run as native
from .layout import named_objects
from .state_ablation import parse_indices
from .regional_attention import project_regions, encode_entities, RegionalContext, BoundRegionalContext, RegionalController

VERSION = 'edit2511_native_regional_predicted_state_v1'
OUTPUT = ROOT / 'qwen_edit_pano/outputs/native_regional_state3_v1'
ARMS = ('no_state', 'regional_state')


def prepare(output, source, indices):
    original = read(source / 'PROTOCOL.json')
    pano = read(Path(original['base_checkpoint']) / 'pano_config.json')
    cases = []; compiled = []
    for index in parse_indices(indices, len(original['cases'])):
        row = original['cases'][index]
        # Retain the previously selected Local, predicted G_full and seed.
        case = {k: row[k] for k in ('id', 'seed', 'local', 'state', 'labels', 'layout', 'hfov_degrees')}
        for key in ('local', 'state', 'labels', 'layout'):
            case[key] = native.stat(case[key]['path'])
        state = read(case['state']['path'])
        assert state['id'] == case['id'] and case['hfov_degrees'] == 90
        objects = named_objects(state, read(case['labels']['path']))
        case['objects'] = objects
        support, details = project_regions(objects, pano['height'] // 16, pano['width'] // 16, pano['padding_columns'])
        metadata = dict(objects=objects, projection=details,
            shape=list(support.shape), supersample=4, overlap='independent, no occlusion inference',
            inside_policy='all forward ray intersections retained; camera-inside boxes reported',
            geometry_modified=False, GT_masks=False, zero_token_objects=[x['id'] for x in details if not x['active_core_tokens']])
        compiled.append((case['id'], support, metadata))
        cases.append(case)
    keys = ('base_snapshot', 'base_checkpoint', 'base_files', 'height', 'width', 'padding_columns',
        'latent_channels', 'negative_prompt', 'steps', 'text_cfg', 'pano_lora_scale')
    protocol = {k: original[k] for k in keys}
    protocol.update(version=VERSION, cases=cases, arms=list(ARMS), images=2 * len(cases),
        prompt=pano['prompt'], source_protocol=native.stat(source / 'PROTOCOL.json'), case_indices=indices,
        chunk_size=256, supersample=4, regional_layers='all native transformer blocks', regional_steps='all conditional steps',
        regional_text='separately encoded native Edit entity phrases, unpooled token sequences',
        routing='target queries read only spatially corresponding entity text; entity queries read their own target region, '
                'own text, global text and Local; no cross-entity text links; image-image links retained',
        negative_branch='original negative text and original native attention; no state',
        reference_images=1, layout_image_input=False, GT_images=False, GT_masks=False,
        World_adapter=False, training_steps=0, scene_caption=False, completion_reason=False, hashes_computed=False,
        initial_noise='same explicitly constructed CPU BF16 packed target noise for both arms',
        note='Predicted AABB supports are coarse, overlapping regions, not object surfaces or true visibility. '
             'The three cases are development diagnostics, not a held-out performance claim.')
    assert protocol['pano_lora_scale'] == .5 and protocol['height'] == 1024 and protocol['width'] == 2048
    if (output / 'PROTOCOL.json').exists() and read(output / 'PROTOCOL.json') != protocol:
        raise ValueError('Existing output uses a different protocol; choose a new --output')
    atomic_json(output / 'PROTOCOL.json', protocol)
    for sid, support, metadata in compiled:
        folder = output / 'inputs' / sid; folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'regions.npy', support.numpy())
        atomic_json(folder / 'REGIONS.json', metadata)
    atomic_json(output / 'PREPARED.json', dict(version=VERSION, cases=len(cases), images=protocol['images'], GPU=False))
    return protocol


def expected(protocol, case, arm):
    return dict(version=protocol['version'], id=case['id'], seed=case['seed'], arm=arm,
        prompt=protocol['prompt'], steps=protocol['steps'], text_cfg=protocol['text_cfg'],
        negative_prompt=protocol['negative_prompt'], pano_lora_scale=protocol['pano_lora_scale'],
        source=case, base_checkpoint=protocol['base_checkpoint'], base_snapshot=protocol['base_snapshot'],
        reference_images=1, layout_image_input=False, World_adapter=False)


def pending(output, protocol):
    jobs = []
    for case in protocol['cases']:
        for arm in protocol['arms']:
            stem = output / 'generation' / case['id'] / arm
            if stem.with_suffix('.json').exists():
                saved = read(stem.with_suffix('.json'))
                if any(saved.get(k) != v for k, v in expected(protocol, case, arm).items()):
                    raise ValueError('Saved inference uses another protocol')
                native.validate_observation(saved['observed'], 1, protocol['steps'])
                validate_routing(saved['routing'], arm, protocol['steps'])
            if not (stem.with_suffix('.png').exists() and stem.with_suffix('.json').exists()):
                jobs.append((case, arm))
    return jobs


def validate_routing(routing, arm, steps):
    active = min(10, steps) if arm == 'regional_bound' else (0 if arm == 'no_state' else steps)
    if arm == 'hidden_context' and routing['conditioned_objects'] == 0: active = 0
    expected_calls = dict(native_uncond=routing['blocks'] * steps)
    if active: expected_calls['regional_cond'] = routing['blocks'] * active
    if active < steps: expected_calls['native_cond'] = routing['blocks'] * (steps - active)
    assert routing['actual_processor_calls'] == expected_calls


def render(output, protocol):
    jobs = pending(output, protocol)
    if not jobs: return
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from ..scaled_world.binding import apply_scale, check_scale
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.inference_state import enforce_inference_eval
    require_cuda('native_regional_state', output)
    vae = AutoencoderKLQwenImage.from_pretrained(protocol['base_snapshot'], subfolder='vae',
        torch_dtype=torch.float32, local_files_only=True, low_cpu_mem_usage=True)
    pipe = PairedPanoPipeline.from_pretrained(protocol['base_snapshot'], vae=vae,
        torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32)
    pipe.load_lora_weights(protocol['base_checkpoint'], weight_name='pytorch_lora_weights.safetensors',
        adapter_name='pano', local_files_only=True, use_safetensors=True)
    apply_scale(pipe.transformer, protocol['pano_lora_scale'], 'pano')
    pipe.enable_pano(protocol['padding_columns'])
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        enforce_inference_eval(module); module.requires_grad_(False)
    atomic_json(output / 'PANO_SCALE.json', check_scale(pipe.transformer, .5, 'pano'))
    names = [obj['name'] for case, arm in jobs if arm != 'no_state' for obj in case['objects']]
    # Only the text encoder occupies CUDA here; offload hooks are installed later.
    features = {}
    if names:
        pipe.text_encoder.to('cuda:0')
        with torch.inference_mode(): features = encode_entities(pipe, names, 'cuda:0')
        pipe.text_encoder.to('cpu'); gc.collect(); torch.cuda.empty_cache()
    if features:
        atomic_json(output / 'ENTITY_TEXT.json', dict(tokens={k: list(v.shape) for k, v in features.items()},
            pooling=False, Local_tokens_per_entity=False, frozen=True))
    configure_pipeline_memory(pipe, output)
    controller = RegionalController(pipe, protocol['prompt'])
    probe = native.NativeProbe(pipe)
    blocks = len(controller.processors)
    try:
        for index, (case, arm) in enumerate(jobs, 1):
            tick = time.monotonic()
            folder = output / 'generation' / case['id']; folder.mkdir(parents=True, exist_ok=True)
            controller.context = None
            controller.calls.clear()
            controller.step_index = -1
            if arm != 'no_state':
                support = torch.from_numpy(np.load(output / 'inputs' / case['id'] / 'regions.npy'))
                context_class = BoundRegionalContext if arm == 'regional_bound' else RegionalContext
                controller.context = context_class([features[o['name']] for o in case['objects']],
                    support, protocol['chunk_size'])
            noise = native.initial_noise(protocol, case['seed'])
            probe.reset(noise, protocol['height'], protocol['width'], protocol['padding_columns'])
            with Image.open(case['local']['path']) as image: local = image.convert('RGB')
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result = pipe(image=local, prompt=protocol['prompt'], negative_prompt=protocol['negative_prompt'],
                    height=protocol['height'], width=protocol['width'], num_inference_steps=protocol['steps'],
                    true_cfg_scale=protocol['text_cfg'], generator=torch.Generator(device='cpu').manual_seed(case['seed']),
                    latents=noise.clone()).images[0]
            observed = probe.result(); native.validate_observation(observed, 1, protocol['steps'])
            ctx = controller.context
            routing = dict(actual_processor_calls=dict(controller.calls), blocks=blocks,
                global_text_tokens=ctx.base_length if ctx else None, total_text_tokens=ctx.text_length if ctx else None)
            validate_routing(routing, arm, protocol['steps'])
            if ctx is not None:
                active = min(ctx.active_steps, protocol['steps']) if ctx.active_steps is not None else protocol['steps']
                assert ctx.regional_calls == blocks * active
                assert ctx.original_calls == blocks * (2 * protocol['steps'] - active)
                routing['attention_probe'] = ctx.attention_probe
                start = ctx.base_length; routing['entity_spans'] = []
                for obj, feature in zip(case['objects'], ctx.features):
                    end = start + feature.shape[0]
                    routing['entity_spans'].append(dict(id=obj['id'], name=obj['name'], start=start, end=end))
                    start = end
                del ctx
            timesteps = pipe.scheduler.timesteps.detach().float().cpu().tolist()
            other = folder / (('regional_state' if arm == 'no_state' else 'no_state') + '.json')
            if other.exists(): assert read(other)['timesteps'] == timesteps
            assert result.size == (protocol['width'], protocol['height'])
            temp = folder / (arm + '.tmp.png'); result.save(temp); temp.replace(folder / (arm + '.png'))
            record = dict(**expected(protocol, case, arm), observed=observed, routing=routing,
                timesteps=timesteps, seconds=time.monotonic() - tick,
                gpu=torch.cuda.get_device_name(0), peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3)
            atomic_json(folder / (arm + '.json'), record)
            print(dict(stage='native_regional', completed=index, total=len(jobs), id=case['id'], arm=arm,
                seconds=record['seconds'], routing=routing), flush=True)
            controller.context = None
            del result, noise; gc.collect(); torch.cuda.empty_cache()
    finally:
        probe.close(); controller.close()


def summarize(output, protocol):
    if pending(output, protocol): raise ValueError('Finish both arms before comparison')
    from ..grounded_world.old_panel_compare import quality_views
    from qwen_pano.caupano.world_view import local_rays, sample_erp
    arms = protocol['arms']; sources = {}; metrics = []
    body = ['<!doctype html><meta charset="utf-8"><title>Native regional state comparison</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%}.local{max-width:320px}pre{white-space:pre-wrap}</style>',
        '<h1>' + html.escape(' / '.join(arms)) + '</h1><p>Same Local, fixed task prompt, target noise, LoRA 0.5, CFG4 and 28 steps. '
        'The layout shown here is a visualization only; it is NOT an input image. No training or World adapter.</p>',
        '<p><a href="quality_views/quality.html">ERP and six perspective faces</a></p><pre>' + html.escape(protocol['prompt']) + '</pre>']
    for case in protocol['cases']:
        sid = case['id']; folder = output / 'generation' / sid
        sources[sid] = {**({'GT_polished_aligned': case['GT']['path']} if 'GT' in case else {}),
            'state_visualization': case['layout']['path'],
            **{arm: str(folder / (arm + '.png')) for arm in arms}}
        with Image.open(case['local']['path']) as image:
            local = np.asarray(image.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32) / 255
        pixels = {}
        for arm in arms:
            with Image.open(folder / (arm + '.png')) as image: pixels[arm] = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
        gt_metrics = {}
        if 'GT' in case:
            with Image.open(case['GT']['path']) as image: gt = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
            gt_metrics = dict(GT_RGB_MAE={arm: float(np.abs(pixels[arm] - gt).mean()) for arm in arms})
        region = read(output / 'inputs' / sid / 'REGIONS.json')
        metrics.append(dict(id=sid, Local_RGB_MAE={arm: float(np.abs(sample_erp(pixels[arm], local_rays(512)) - local).mean()) for arm in arms},
            output_RGB_MAE=float(np.abs(pixels[arms[0]] - pixels[arms[1]]).mean()),
            difference_from_no_state={arm: float(np.abs(pixels[arm] - pixels['no_state']).mean()) for arm in arms if arm != 'no_state'},
            projection=region['projection'], **gt_metrics))
        src = html.escape(os.path.relpath(case['local']['path'], output), quote=True)
        body.append('<article><h2>' + html.escape(sid) + '</h2><img class="local" src="' + src + '">' +
            '<p>' + html.escape(' / '.join(sources[sid])) + '</p><a href="quality_views/' + sid +
            '/erp.jpg"><img loading="lazy" src="quality_views/' + sid + '/erp.jpg"></a><pre>' +
            html.escape('\n'.join(f'{x["id"]}: {x["name"]} — {x["active_core_tokens"]} core tokens; camera inside={x["camera_inside_AABB"]}'
                for x in region['projection'])) + '</pre></article>')
    quality_views(sources, output / 'quality_views', ' / '.join(next(iter(sources.values()))) +
        '. GT and state visualization are NOT model image inputs. Same Local and initial noise; '
        'frozen Edit2511 + panorama LoRA0.5. Predicted boxes are not ground truth.')
    (output / 'index.html').write_text(''.join(body))
    atomic_json(output / 'METRICS.json', dict(rows=metrics,
        note='Local preservation and pixel sensitivity only, NOT object category/position success. Inspect all six faces.'))
    atomic_json(output / 'COMPLETE.json', dict(version=protocol['version'], images=protocol['images'], training=False,
        visualization=str(output / 'index.html')))
    print(dict(complete=True, images=protocol['images'], visualization=str(output / 'index.html')), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--source', type=Path, default=native.OUTPUT)
    parser.add_argument('--case-indices', default='1,4,6')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(4)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, args.source.resolve(), args.case_indices)
        print(dict(output=str(output), cases=len(protocol['cases']), images=protocol['images'],
            pending=len(pending(output, protocol)), prepare_only=args.prepare_only), flush=True)
        if args.prepare_only: return
        if not args.summarize_only: render(output, protocol)
        summarize(output, protocol)


if __name__ == '__main__': main()
