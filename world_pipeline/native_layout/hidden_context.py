"""Validation-only Local + outside-FOV unobserved objects, native Edit context."""
import argparse
import fcntl
import gc
import html
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
import torch

from ..build_polished_world import ROOT, read, atomic_json
from ..object_world.data import identity, target_image
from . import regional as r
from . import regional_validation as val
from .state_ablation import parse_indices
from .layout import draw_layout
from .hidden_attention import compile_hidden, encode_local_entities, HiddenContext
from .regional_attention import RegionalController

SOURCE = val.OUTPUT
OUTPUT = ROOT / 'qwen_edit_pano/outputs/native_hidden_context_val6_v3'
VERSION = 'edit2511_hidden_only_native_context_v3'


def prepare(output, source, indices):
    original = read(source / 'PROTOCOL.json')
    originals = [original['cases'][i] for i in parse_indices(indices, len(original['cases']))]
    targets, audit = val.split_audit(originals, original['base_checkpoint'])
    cases = []; prepared = []
    for previous in originals:
        case = previous.copy(); sid = case['id']
        for key in ('local', 'state', 'labels'): case[key] = r.native.stat(case[key]['path'])
        state = read(case['state']['path'])
        with Image.open(case['local']['path']) as local: size = local.size
        objects, support, footprint, report = compile_hidden(state, read(case['labels']['path']),
            original['height'] // 16, original['width'] // 16, original['padding_columns'], case['hfov_degrees'], size)
        case['objects'] = objects
        folder = output / 'inputs' / sid
        case['layout'] = dict(path=str(folder / 'hidden_layout.png'))
        case['GT'] = dict(path=str(folder / 'GT_polished_aligned.png'), source=identity(targets[sid]), role='evaluation only')
        cases.append(case); prepared.append((case, support, footprint, report))
    keys = ('base_snapshot', 'base_checkpoint', 'base_files', 'height', 'width', 'padding_columns',
        'latent_channels', 'prompt', 'negative_prompt', 'steps', 'text_cfg', 'pano_lora_scale')
    protocol = {k: original[k] for k in keys}
    protocol.update(version=VERSION, cases=cases, arms=['no_state', 'hidden_context'], images=2 * len(cases),
        chunk_size=256, source_protocol=r.native.stat(source / 'PROTOCOL.json'), validation_only=True,
        selection='only local_evidence=unobserved with nonempty projected support outside Local; all exclusions recorded',
        entity_encoding='native Edit VL with real Local + fixed instruction + one hidden object; retain only post-image text tokens',
        entity_RoPE='each text group retains its own native post-image position offset',
        attention='native full image-image and image-global/Local context; regional image-to-entity links only; '
                  'entity text reads global/VL, its own text and all images',
        control_steps='all 28 steps with visual context retained; negative CFG unchanged',
        image_region_isolation=False, branch_blending=False, attention_boost=False,
        World_adapter=False, training_steps=0, GT_images=False, GT_masks=False, layout_image_input=False,
        scene_caption=False, completion_reason=False, hashes_computed=False,
        note='No guarantee of precise layout without learned control. Direct entity writes exclude Local; '
             'native global image interactions can still cause indirect changes. No decoded Local paste or fake preservation.')
    assert protocol['pano_lora_scale'] == .5
    if (output / 'PROTOCOL.json').exists() and read(output / 'PROTOCOL.json') != protocol:
        raise ValueError('Existing output uses another protocol; choose a new --output')
    atomic_json(output / 'PROTOCOL.json', protocol); atomic_json(output / 'SPLIT_AUDIT.json', audit)
    for case, support, footprint, report in prepared:
        folder = output / 'inputs' / case['id']; folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / 'regions.npy', support.numpy()); np.save(folder / 'Local_footprint.npy', footprint.numpy())
        atomic_json(folder / 'REGIONS.json', dict(objects=case['objects'], **report))
        layout, _ = draw_layout(case['objects']); layout.save(case['layout']['path'])
        target_image(targets[case['id']]).resize((protocol['width'], protocol['height']), Image.Resampling.BICUBIC).save(case['GT']['path'])
        # Display actual clipped supports, not only the full AABB edge diagram.
        h, w = protocol['height'] // 16, protocol['width'] // 16
        pad = protocol['padding_columns']; grid = support.reshape(h, w + 2 * pad, -1)
        visible = footprint.reshape(h, w + 2 * pad)
        if pad: grid, visible = grid[:, pad:-pad], visible[:, pad:-pad]
        canvas = np.full((h, w, 3), 245, dtype=np.uint8); canvas[visible.numpy()] = [145, 145, 145]
        canvas[grid.any(dim=-1).numpy()] = [70, 150, 230]
        Image.fromarray(canvas).resize((protocol['width'], protocol['height']), Image.Resampling.NEAREST).save(folder / 'control_coverage.png')
    reuse_baselines(output, source, protocol, original)
    preview = ['<!doctype html><meta charset="utf-8"><title>Hidden-only control inputs</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%}.local{max-width:280px}</style>',
        '<h1>Hidden-only control inputs</h1><p>Gray: Local footprint, no direct entity writes. '
        'Blue: actual outside-Local entity supports. White: unspecified. These diagrams are NOT generation image inputs. '
        'Full predicted state files are unchanged.</p>']
    for case, _, _, report in prepared:
        local_path = html.escape(os.path.relpath(case['local']['path'], output), quote=True)
        coverage = 'inputs/' + case['id'] + '/control_coverage.png'
        preview.append('<article><h2>' + html.escape(case['id']) + '</h2><img class="local" src="' + local_path + '">' +
            '<p>Observed objects excluded: ' + str(len(report['visible_objects_excluded'])) + '; conditioned hidden objects: ' +
            str(len(case['objects'])) + '</p><img src="' + coverage + '"><ul>' +
            ''.join('<li>' + html.escape(obj['id'] + ': ' + obj['name']) + '</li>' for obj in case['objects']) + '</ul></article>')
    (output / 'input_preview.html').write_text(''.join(preview))
    atomic_json(output / 'PREPARED.json', dict(version=VERSION, cases=len(cases), images=protocol['images'], GPU=False,
        conditioned_objects={case['id']: len(case['objects']) for case in cases}, pending=len(r.pending(output, protocol))))
    return protocol


def reuse_baselines(output, source, protocol, original):
    for item in protocol['base_files'].values(): assert r.native.stat(item['path']) == item
    previous = {case['id']: case for case in original['cases']}
    for case in protocol['cases']:
        old_case = previous[case['id']]
        assert case['local'] == old_case['local'] and case['seed'] == old_case['seed']
        for key in ('prompt', 'negative_prompt', 'base_checkpoint', 'base_snapshot', 'pano_lora_scale', 'steps', 'text_cfg',
                'height', 'width', 'padding_columns'): assert protocol[key] == original[key]
        src = source / 'generation' / case['id'] / 'no_state'
        saved = read(src.with_suffix('.json'))
        assert all(saved[k] == v for k, v in r.expected(original, old_case, 'no_state').items())
        r.native.validate_observation(saved['observed'], 1, protocol['steps'])
        r.validate_routing(saved['routing'], 'no_state', protocol['steps'])
        dst = output / 'generation' / case['id'] / 'no_state'
        if dst.with_suffix('.json').exists() and dst.with_suffix('.png').exists(): continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src.with_suffix('.png'), dst.with_suffix('.png'))
        record = {**saved, **r.expected(protocol, case, 'no_state'),
            'reused_from': dict(record=r.native.stat(src.with_suffix('.json')), image=r.native.stat(src.with_suffix('.png'))),
            'reuse_reason': 'Only no-state is reused: exact same Local, frozen model, task prompt, target noise and sampling; object list is unused by this arm'}
        atomic_json(dst.with_suffix('.json'), record)


def render(output, protocol):
    jobs = r.pending(output, protocol)
    if not jobs: return
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from ..scaled_world.binding import apply_scale, check_scale
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.inference_state import enforce_inference_eval
    require_cuda('hidden_only_native_context', output)
    vae = AutoencoderKLQwenImage.from_pretrained(protocol['base_snapshot'], subfolder='vae',
        torch_dtype=torch.float32, local_files_only=True, low_cpu_mem_usage=True)
    pipe = PairedPanoPipeline.from_pretrained(protocol['base_snapshot'], vae=vae, torch_dtype=torch.bfloat16,
        local_files_only=True, low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32)
    pipe.load_lora_weights(protocol['base_checkpoint'], weight_name='pytorch_lora_weights.safetensors',
        adapter_name='pano', local_files_only=True, use_safetensors=True)
    apply_scale(pipe.transformer, .5, 'pano'); pipe.enable_pano(protocol['padding_columns'])
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        enforce_inference_eval(module); module.requires_grad_(False)
    atomic_json(output / 'PANO_SCALE.json', check_scale(pipe.transformer, .5, 'pano'))
    features = {}; encoding = {}
    if any(case['objects'] for case, arm in jobs if arm == 'hidden_context'):
        pipe.text_encoder.to('cuda:0')
        with torch.inference_mode():
            for case, arm in jobs:
                if arm != 'hidden_context' or not case['objects']: continue
                with Image.open(case['local']['path']) as image: local = image.convert('RGB')
                features[case['id']], encoding[case['id']] = encode_local_entities(pipe, case, protocol['prompt'], local, 'cuda:0')
                print(dict(stage='Local_context_entity_encoding', id=case['id'], entities=len(case['objects'])), flush=True)
        pipe.text_encoder.to('cpu'); gc.collect(); torch.cuda.empty_cache()
    atomic_json(output / 'ENTITY_ENCODING.json', dict(cases=encoding, pooling=False, GT_images=False,
        note='Extra VL encodings before denoising; only text tokens are appended, never duplicate Local visual tokens in joint attention'))
    configure_pipeline_memory(pipe, output)
    controller = RegionalController(pipe, protocol['prompt']); probe = r.native.NativeProbe(pipe)
    try:
        for index, (case, arm) in enumerate(jobs, 1):
            tick = time.monotonic(); folder = output / 'generation' / case['id']; folder.mkdir(parents=True, exist_ok=True)
            controller.context = None; controller.step_index = -1; controller.calls.clear()
            count = len(case['objects']) if arm == 'hidden_context' else 0
            if count:
                support = torch.from_numpy(np.load(output / 'inputs' / case['id'] / 'regions.npy'))
                controller.context = HiddenContext(features[case['id']], support, protocol['chunk_size'])
            noise = r.native.initial_noise(protocol, case['seed'])
            probe.reset(noise, protocol['height'], protocol['width'], protocol['padding_columns'])
            with Image.open(case['local']['path']) as image: local = image.convert('RGB')
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                image = pipe(image=local, prompt=protocol['prompt'], negative_prompt=protocol['negative_prompt'],
                    height=protocol['height'], width=protocol['width'], num_inference_steps=protocol['steps'],
                    true_cfg_scale=protocol['text_cfg'], generator=torch.Generator(device='cpu').manual_seed(case['seed']),
                    latents=noise.clone()).images[0]
            observed = probe.result(); r.native.validate_observation(observed, 1, protocol['steps'])
            ctx = controller.context
            routing = dict(actual_processor_calls=dict(controller.calls), blocks=len(controller.processors),
                conditioned_objects=count, global_text_tokens=ctx.base_length if ctx else None,
                total_text_tokens=ctx.text_length if ctx else None, attention_probe=ctx.attention_probe if ctx else [])
            if ctx is not None:
                routing['entity_spans'] = []; start = ctx.base_length
                for obj, feature, offset in zip(case['objects'], ctx.features, ctx.offsets):
                    end = start + feature.shape[0]
                    routing['entity_spans'].append(dict(id=obj['id'], name=obj['name'], start=start, end=end, native_RoPE_offset=offset))
                    start = end
            r.validate_routing(routing, arm, protocol['steps'])
            times = pipe.scheduler.timesteps.detach().float().cpu().tolist()
            baseline = read(folder / 'no_state.json')
            assert baseline['timesteps'] == times and image.size == (protocol['width'], protocol['height'])
            temp = folder / (arm + '.tmp.png'); image.save(temp); temp.replace(folder / (arm + '.png'))
            atomic_json(folder / (arm + '.json'), dict(**r.expected(protocol, case, arm), observed=observed, routing=routing,
                timesteps=times, seconds=time.monotonic() - tick, gpu=torch.cuda.get_device_name(0),
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3))
            print(dict(stage='hidden_context', completed=index, total=len(jobs), id=case['id'], objects=count,
                seconds=time.monotonic() - tick), flush=True)
            controller.context = None; del image, noise; gc.collect(); torch.cuda.empty_cache()
    finally:
        probe.close(); controller.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--case-indices', default='1,2,3,4,5,6')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(4)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, args.source.resolve(), args.case_indices)
        print(dict(cases=len(protocol['cases']), images=protocol['images'], pending=len(r.pending(output, protocol)),
            output=str(output), prepare_only=args.prepare_only), flush=True)
        if args.prepare_only: return
        if not args.summarize_only: render(output, protocol)
        r.summarize(output, protocol)
        index = output / 'index.html'
        index.write_text(index.read_text() + '<p><a href="input_preview.html">Inspect hidden objects and actual Local-excluded control supports</a></p>')


if __name__ == '__main__': main()
