"""Frozen native10000: 3 exposed train + 3 dev val views x 3 states = 18.

No optimization or downloads. Wrong-state control jointly permutes only fully
offscreen categories/centers; it cannot isolate class and geometry effects.
"""
import argparse
import copy
import fcntl
import html
import math
from pathlib import Path
import random
import socket
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from safetensors.torch import load_file

from ..build_polished_world import read, atomic_json, validate_objects
from ..object_world.data import load_pack, DEFAULT_PACK, identity, tensorize, target_image
from ..id_binding_world.condition_diagnostic_data import checkpoint_exposures
from ..spatial_world.controls import fully_outside, condition_variant
from ..grounded_world.old_panel_compare import CASES, quality_views
from ..grounded_world.state_evaluate import select_objects
from ..grounded_world.cfg_policy import world_cfg_policy
from .evaluate import make_world
from . import data as d

VERSION = 'native_frozen_train3_val3_condition_check_v1'
MODES = ('correct', 'wrong_offscreen', 'world_off')
SEED = 20261106
DEFAULT_OUTPUT = d.OUTPUT / 'condition_check/train3-val3-step10000-v1'
EXPECTED_CALLS = dict(policy='both', cond=28, uncond=28, disabled_uncond=0)


def variants(row, names, capacity):
    """Serialize exact original fields, avoiding float32 roundoff on unedited fields."""
    original = dict(id=row['id'], frame=row['frame'], objects=copy.deepcopy(row['objects']))
    before = tensorize(original, capacity)
    middle, cm = condition_variant(before, 'wrong_category')
    after, pm = condition_variant(middle, 'wrong_position')
    edited = copy.deepcopy(original)
    for slot in range(1, before[0].shape[1]):
        obj = edited['objects'][slot - 1]
        obj['category_id'] = int(after[0][0, slot])
        if not torch.equal(before[1][0, slot, :3], after[1][0, slot, :3]):
            source = next(i for i in range(1, before[0].shape[1])
                          if torch.equal(before[1][0, i, :3], after[1][0, slot, :3]))
            obj['center_local_m'] = copy.deepcopy(original['objects'][source - 1]['center_local_m'])
    validate_objects(edited['objects'], names)
    actual = tensorize(edited, capacity)
    if not all(torch.equal(x, y) for x, y in zip(actual, after)):
        raise ValueError('Serialized wrong state differs from intended permutation')
    outside = fully_outside(before[1])[0]
    changes = []
    for slot, (a, b) in enumerate(zip(original['objects'], edited['objects']), 1):
        if a == b:
            continue
        if not outside[slot] or not fully_outside(actual[1])[0, slot]:
            raise ValueError('Wrong state intersects Local')
        if any(a[k] != b[k] for k in a if k not in ('category_id', 'center_local_m')):
            raise ValueError('Wrong state changed size/validity/identity')
        changes.append(dict(slot=slot, instance_id=a['instance_id'], before=a, after=b))
    if not changes or cm['changed_objects'] < 1 or pm['changed_objects'] < 1:
        raise ValueError('Wrong condition must change both category and position')
    return dict(correct=original, wrong_offscreen=edited, world_off=None), dict(
        category=cm, position=pm, changes=changes, local_intersecting_objects_unchanged=True,
        note='Joint sensitivity control, not an editing target or separate class/position ablation; '
             'box occlusion/collision is not certified.')


def choose_panel(rows, names, capacity, exposures):
    byid = {r['id']: r for r in rows}
    train = sorted((r for r in rows if r['split'] == 'train'), key=lambda r: r['id'])
    random.Random(SEED).shuffle(train)
    val = [byid[sid] for _, sid in CASES]
    result, states = [], {}
    for split, candidates in (('train', train), ('val', val)):
        houses = set()
        for row in candidates:
            if row['split'] != split:
                raise ValueError('Panel source has wrong split')
            if row['scene_id'] in houses:
                continue
            exposure = exposures[row['id']]
            if (split == 'train' and exposure < 1) or (split == 'val' and exposure != 0):
                raise ValueError('Training exposure / validation separation mismatch')
            try:
                values, changes = variants(row, names, capacity)
            except ValueError as error:
                if str(error).startswith(('Need at least', 'Cannot permute', 'Offscreen perturbation changed no')):
                    continue
                raise
            chosen = select_objects(row)  # GT-only selection, no generated image read.
            if not chosen or chosen[0][0] < 512:
                continue
            seed = SEED + 10007 * len(result)
            result.append(dict(id=row['id'], split=split, scene_id=row['scene_id'], seed=seed,
                source=identity(row), training_exposures=exposure,
                objects=[dict(slot=slot, instance_id=obj['instance_id'], category_id=obj['category_id'],
                              name=names[str(obj['category_id'])], supported_pixels=area)
                         for area, slot, obj, _ in chosen], wrong_condition=changes))
            states[row['id']] = values
            houses.add(row['scene_id'])
            if len(houses) == 3:
                break
        if len(houses) != 3:
            raise ValueError('Need 3 eligible distinct-house images for split ' + split)
    return result, states


def prepare(root):
    plan, _ = d.inputs()
    _, rows = load_pack(DEFAULT_PACK)
    config = d.configuration(plan, False)
    finished = read(root / 'FINISHED.json')
    checkpoint = Path(finished['checkpoint']).resolve()
    if (finished['target'] != 10000 or not checkpoint.is_relative_to(root / 'train')
            or d.resume_step(checkpoint, config) != 10000):
        raise ValueError('Use completed native10000 formal checkpoint')
    world = make_world('native10000', load_file(str(checkpoint / 'world.safetensors')), config)
    del world
    exposures = checkpoint_exposures(checkpoint)
    trainids = {r['id'] for r in rows if r['split'] == 'train'}
    if set(exposures) != trainids or sum(exposures.values()) != 40000:
        raise ValueError('Native optimization trajectory differs from expected 10000 x global4')
    cases, states = choose_panel(rows, plan['names'], plan['max_objects'], exposures)
    protocol = dict(version=VERSION, checkpoint=str(checkpoint),
        checkpoint_files={n: d.stat(checkpoint / n) for n in ('config.json', 'COMPLETE.json', 'world.safetensors')},
        pack_samples=d.stat(DEFAULT_PACK / 'samples.jsonl'), cases=cases, modes=list(MODES),
        height=plan['height'], width=2 * plan['height'], padding_columns=plan['padding_columns'],
        base_snapshot=plan['base_snapshot'], base_checkpoint=plan['base_checkpoint'],
        pano_lora_scale=.5, prompt=plan['prompt'], negative_prompt=' ', text_cfg=4., generation_steps=28,
        world_cfg_policy='both', images=18, train_images=3, val_images=3, optimizer_steps=0,
        selection='Train: seeded shuffle of sorted IDs; val: historical six in fixed order; first eligible '
                  'per house, three houses per split, >=1 supported fully-offscreen major object >=512 pixels. '
                  'No generated image used for selection. Train examples already seen, dev val not blind.',
        wrong_state='Joint offscreen category and center permutation; histograms/multiset and sizes preserved; '
                    'Local-intersecting objects unchanged; no separate class/position attribution.',
        GT_RGB_or_masks_enter_forward=False, GT_caption=False, hashes_computed=False)
    return plan, {r['id']: r for r in rows}, states, protocol


def expected(protocol, case, mode):
    return dict(version=VERSION, id=case['id'], split=case['split'], mode=mode, seed=case['seed'],
        checkpoint=protocol['checkpoint'], world_enabled=mode != 'world_off',
        branch_calls=EXPECTED_CALLS,
        object_branch_calls={str(i): (0 if mode == 'world_off' else 56) for i in (20, 40, 59)})


def pending(output, protocol):
    if (output / 'PROTOCOL.json').is_file() and read(output / 'PROTOCOL.json') != protocol:
        raise ValueError('Protocol changed; use a NEW --output')
    result = []
    for case in protocol['cases']:
        for mode in MODES:
            path = output / case['id'] / mode
            if path.with_suffix('.json').is_file():
                record = read(path.with_suffix('.json'))
                if any(record.get(k) != v for k, v in expected(protocol, case, mode).items()):
                    raise ValueError('Saved split/state/checkpoint/seed/branch calls differ')
                if not (output / 'EXECUTION.json').is_file() or record.get('execution') != read(output / 'EXECUTION.json'):
                    raise ValueError('Saved runtime differs')
            if not all(path.with_suffix(s).is_file() for s in ('.png', '.json')):
                result.append((case, mode))
    return result


def render(plan, byid, states, protocol, output):
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.paired_data import local_image
    from qwen_edit_pano.inference_state import enforce_inference_eval
    from ..scaled_world.binding import apply_scale, check_scale
    status = require_cuda('native_condition_check', output)
    props = torch.cuda.get_device_properties(0)
    signature = dict(device=status['device0'], device_uuid=str(getattr(props, 'uuid', 'unavailable')),
        hostname=socket.gethostname(), torch=status['torch_version'], cuda=status['torch_cuda_build'],
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32, allow_tf32_cudnn=torch.backends.cudnn.allow_tf32)
    if (output / 'EXECUTION.json').is_file():
        old = read(output / 'EXECUTION.json')
        if any(old[k] != v for k, v in signature.items()):
            raise ValueError('Resume requires same GPU UUID/runtime; another GPU needs a NEW --output')
    vae = AutoencoderKLQwenImage.from_pretrained(plan['base_snapshot'], subfolder='vae',
        torch_dtype=torch.float32, local_files_only=True, low_cpu_mem_usage=True)
    pipe = PairedPanoPipeline.from_pretrained(plan['base_snapshot'], vae=vae, torch_dtype=torch.bfloat16,
        local_files_only=True, low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32)
    pipe.load_lora_weights(plan['base_checkpoint'], weight_name='pytorch_lora_weights.safetensors',
        adapter_name='pano', local_files_only=True, use_safetensors=True)
    apply_scale(pipe.transformer, .5, 'pano')
    pipe.enable_pano(plan['padding_columns'])
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        enforce_inference_eval(module)
        module.requires_grad_(False)
    atomic_json(output / 'PANO_SCALE_CHECK.json', check_scale(pipe.transformer, .5, 'pano'))
    checkpoint = Path(protocol['checkpoint'])
    world = make_world('native10000', load_file(str(checkpoint / 'world.safetensors')),
                       read(checkpoint / 'config.json')).cuda().eval().requires_grad_(False)
    world.attach(pipe.transformer)
    memory = configure_pipeline_memory(pipe, output)
    execution = dict(**signature, memory_mode=memory['mode'])
    if (output / 'EXECUTION.json').is_file() and read(output / 'EXECUTION.json') != execution:
        raise ValueError('Placement changed; use a NEW --output')
    atomic_json(output / 'EXECUTION.json', execution)
    counts = {key: 0 for key in world.branches}
    def counter(key):
        def hook(module, args, value): counts[key] += 1
        return hook
    handles = [branch.register_forward_hook(counter(key)) for key, branch in world.branches.items()]
    jobs = pending(output, protocol)
    try:
        for index, (case, mode) in enumerate(jobs, 1):
            start = time.monotonic()
            row = byid[case['id']]
            directory = output / case['id']
            directory.mkdir(exist_ok=True)
            local = local_image(identity(row))
            local.save(directory / 'local.png')
            state = states[case['id']][mode]
            tensors = None if state is None else tuple(t.cuda() for t in tensorize(state, plan['max_objects']))
            world.clear_context()
            counts.update({k: 0 for k in counts})
            with torch.inference_mode():
                world.set_world(tensors)  # Never call set_supervision.
                with world_cfg_policy(pipe.transformer, world, 'both') as calls:
                    image = pipe(image=local, prompt=plan['prompt'], negative_prompt=' ',
                        height=plan['height'], width=2 * plan['height'], num_inference_steps=28, true_cfg_scale=4.,
                        generator=torch.Generator(device='cpu').manual_seed(case['seed'])).images[0]
            wanted = expected(protocol, case, mode)
            if calls != wanted['branch_calls'] or counts != wanted['object_branch_calls']:
                raise ValueError('Object branch was not enabled/disabled as requested')
            tmp = directory / (mode + '.tmp.png')
            image.save(tmp)
            tmp.replace(directory / (mode + '.png'))
            atomic_json(directory / (mode + '.json'), dict(**wanted, execution=execution,
                seconds=time.monotonic() - start, GT_forward=False))
            world.clear_context()
            del tensors
            print(dict(stage='native_condition_render', completed=index, total_pending=len(jobs),
                       split=case['split'], id=case['id'], mode=mode, seconds=time.monotonic() - start), flush=True)
    finally:
        world.clear_context()
        for handle in handles: handle.remove()


def summarize(plan, byid, protocol, output):
    from qwen_pano.caupano.world_view import local_rays, sample_erp
    from qwen_pano.geometry import perspective
    if pending(output, protocol):
        raise ValueError('Complete all 18 images before summarizing')
    rows, sections, sources = [], [], {}
    for case in protocol['cases']:
        sid = case['id']
        row, directory = byid[sid], output / sid
        target_image(row).save(directory / 'gt.png')  # Only after ALL inference finishes.
        with Image.open(directory / 'local.png') as im:
            local = np.asarray(im.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32) / 255
        images = {}
        for mode in ('gt', *MODES):
            with Image.open(directory / (mode + '.png')) as im:
                images[mode] = np.asarray(im.convert('RGB'), dtype=np.float32) / 255
            if images[mode].shape != (protocol['height'], protocol['width'], 3):
                raise ValueError('Invalid output image dimensions')
        chosen = select_objects(row)
        wanted = [(o['slot'], o['instance_id'], o['supported_pixels']) for o in case['objects']]
        if [(slot, obj['instance_id'], area) for area, slot, obj, _ in chosen] != wanted:
            raise ValueError('GT review-object selection changed')
        for mode in MODES:
            rows.append(dict(id=sid, split=case['split'], mode=mode, metric='local_RGB_MAE',
                value=float(np.abs(sample_erp(images[mode], local_rays(512)) - local).mean())))
        sheet = Image.new('RGB', (4 * 384, 412 * len(chosen)), '#eeeeee')
        draw = ImageDraw.Draw(sheet)
        for index, (area, slot, obj, mask) in enumerate(chosen):
            yy, xx = np.nonzero(mask)
            lat = np.pi / 2 - (yy + .5) / mask.shape[0] * np.pi
            lon = (xx + .5) / mask.shape[1] * 2 * np.pi - np.pi
            x, y, z = np.mean(np.cos(lat) * np.sin(lon)), np.mean(np.sin(lat)), np.mean(np.cos(lat) * np.cos(lon))
            yaw, pitch = math.degrees(math.atan2(x, z)), math.degrees(math.atan2(y, math.hypot(x, z)))
            full = np.repeat(np.repeat(mask, plan['height'] // mask.shape[0], 0), 2 * plan['height'] // mask.shape[1], 1)
            for col, mode in enumerate(('gt', *MODES)):
                with torch.inference_mode():
                    crop = perspective(torch.from_numpy(images[mode]).permute(2, 0, 1)[None], yaw, pitch, 70., 384)
                view = Image.fromarray((crop[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8))
                draw.text((col * 384 + 4, index * 412 + 5), plan['names'][str(obj['category_id'])] + ' | ' + mode, fill='black')
                sheet.paste(view, (col * 384, index * 412 + 28))
                if mode != 'gt':
                    rows.append(dict(id=sid, split=case['split'], mode=mode, metric='GT_instance_RGB_MAE',
                        instance_id=obj['instance_id'], category=plan['names'][str(obj['category_id'])],
                        value=float(np.abs(images[mode] - images['gt'])[full].mean())))
        sheet.save(directory / 'objects.jpg', quality=96)
        sources[sid] = {mode: directory / (mode + '.png') for mode in ('gt', *MODES)}
        sections.append('<h2>' + html.escape(case['split'] + ' / ' + sid) + '</h2><p>Training exposures: ' +
            str(case['training_exposures']) + '</p><img width="200" src="' + sid + '/local.png">' +
            '<p><a href="' + sid + '/input_states.json">Exact states / changes</a></p>' +
            '<img style="max-width:100%" src="quality_views/' + sid + '/cube90.jpg">' +
            '<img style="max-width:100%" src="' + sid + '/objects.jpg">')
    quality_views(sources, output / 'quality_views',
        'GT | correct | wrong_offscreen | world_off; frozen native10000, 3 TRAIN + 3 DEV VAL views, '
        'same seed/Local, Panorama0.5, CFG4, 28steps. Wrong state jointly changes offscreen class and position.')
    atomic_json(output / 'METRICS.json', dict(rows=rows,
        note='RGB diagnostics only, not recognition/position accuracy. Compare splits separately; '
             'wrong-state image has no edited GT and original GT errors are not editing success metrics.'))
    (output / 'comparison.html').write_text('<!doctype html><meta charset="utf-8"><h1>Frozen native state-use check</h1>' +
        '<p>Columns: GT | correct | wrong_offscreen | world_off. Training reconstruction is not generalization. '
        'Inspect GT-supported offscreen major-object presence, category, direction and quality. '
        'Joint wrong-state sensitivity does not isolate class vs geometry or certify state control.</p>' + ''.join(sections))
    atomic_json(output / 'COMPLETE.json', dict(version=VERSION, images=len(protocol['cases']) * len(MODES),
        train_images=sum(c['split'] == 'train' for c in protocol['cases']),
        val_images=sum(c['split'] == 'val' for c in protocol['cases']),
        optimizer_steps=0, hashes_computed=False, object_success_certified=False))
    print(output / 'comparison.html', flush=True)


def run(root, output, preflight=False, report_only=False):
    torch.set_num_threads(4)
    plan, byid, states, protocol = prepare(root)
    jobs = pending(output, protocol)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending(output, protocol)
        atomic_json(output / 'PROTOCOL.json', protocol)
        for case in protocol['cases']:
            directory = output / case['id']
            directory.mkdir(exist_ok=True)
            value = dict(states=states[case['id']], changes=case['wrong_condition'])
            path = directory / 'input_states.json'
            if path.is_file() and read(path) != value:
                raise ValueError('Saved exact input states differ')
            atomic_json(path, value)
        budget = dict(train_images=3, val_images=3, requested_images=18, pending=len(jobs), training=False,
            optimizer_steps=0, hashes_computed=False,
            cases=[dict(id=c['id'], split=c['split'], exposures=c['training_exposures'],
                        changed_objects=len(c['wrong_condition']['changes'])) for c in protocol['cases']])
        atomic_json(output / 'PREFLIGHT.json', budget)
        print(dict(stage='native_condition_preflight', **budget), flush=True)
        if preflight:
            return
        if jobs and report_only:
            raise ValueError('Images incomplete; report-only cannot generate')
        if jobs:
            render(plan, byid, states, protocol, output)
        summarize(plan, byid, protocol, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=d.OUTPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve(), args.preflight, args.report_only)


if __name__ == '__main__':
    main()
