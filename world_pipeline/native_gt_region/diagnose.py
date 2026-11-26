"""User-run inference ablation of the completed 2000-step regional LoRA.

Three validation cases: native no-state, same GT interface at scale0/.5/1.
One additional wood-hall case moves only the pool-table center to the rear.
Reuse six existing images and all entity features; generate seven new images.
"""
import argparse
import copy
import fcntl
import html
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from . import evaluate as e
from . import data as d
from ..native_layout.layout import draw_layout

VERSION = 'native_region_2000_scale_and_position_diagnostic_v1'
OUTPUT = d.ROOT / 'qwen_edit_pano/outputs/native_gt_region_diagnose2000_v1'
HOUSES = ('EU6Fwq7SyZv', 'QUCTc6BB5sX', 'oLBMNvg9in8')
SETTINGS = dict(no_state=dict(state=None, scale=0.),
    gt_interface_only=dict(state='gt_state', scale=0.),
    gt_control_05=dict(state='gt_state', scale=.5),
    gt_control_1=dict(state='gt_state', scale=1.),
    pool_moved_control_1=dict(state='moved_state', scale=1.))
DISPLAY = dict(no_state='no_state', gt_interface_only='GT_interface_0',
    gt_control_05='GT_LoRA_0.5', gt_control_1='GT_LoRA_1.0', pool_moved_control_1='moved_LoRA_1.0')


def move_pool(objects):
    """Only center changes. Class, ID, size, count and other objects are fixed."""
    result = copy.deepcopy(objects)
    indices = [i for i, o in enumerate(result) if o['name'] == 'pool table']
    if len(indices) != 1: raise ValueError('Expected exactly one GT pool table')
    index = indices[0]; before = copy.deepcopy(result[index]); x, y, z = before['center_local_m']
    # +90 degrees about camera up: right -> rear. This changes position only;
    # keep the original camera-axis AABB side lengths, without rotating the box.
    result[index]['center_local_m'] = [z, y, -x]
    if not result[index]['center_local_m'][2] < -result[index]['size_aabb_local_m'][2] / 2:
        raise ValueError('Moved box must be entirely behind the Local camera')
    return result, dict(object_id=before['id'], name=before['name'], index=index,
        original=before, modified=copy.deepcopy(result[index]), center_yaw_delta_degrees=90,
        changed_fields=['center_local_m'], labels_unchanged=True, size_unchanged=True,
        all_other_objects_unchanged=True,
        GT_RGB='original scene reference only; no RGB ground truth exists for the moved state')


def copy_file(source, target):
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def verify_record(protocol, case, arm, record):
    if any(record.get(k) != v for k, v in e.expected(protocol, case, arm).items()):
        raise ValueError('Existing inference protocol differs: ' + case['id'] + '/' + arm)
    e.native.validate_observation(record['observed'], 1, protocol['steps'])
    condition = e.arm_condition(protocol, arm); active = condition['state'] is not None
    calls = protocol['steps'] * 60
    if record['routing'] != {'regional_cond' if active else 'native_cond': calls, 'native_uncond': calls}:
        raise ValueError('Recorded region routing differs')
    scales = {str(('cond', condition['scale'] if active else 0.)): protocol['steps'],
        str(('uncond', 0.)): protocol['steps']}
    if record['branch_scales'] != scales: raise ValueError('Recorded CFG LoRA scales differ')


def prepare(output, source=e.OUTPUT):
    original = d.read(source / 'PROTOCOL.json')
    if original['version'] != e.VERSION or original['checkpoint_step'] != 2000 or e.pending(source, original):
        raise ValueError('Finish the original 2000-step three-arm validation first')
    if e.native.stat(Path(original['checkpoint']) / 'control.safetensors') != original['control_file']:
        raise ValueError('The evaluated control checkpoint changed')
    if e.native.stat(Path(original['base_checkpoint']) / 'adapter_resume.safetensors') != original['pano_file']:
        raise ValueError('The evaluated Panorama checkpoint changed')
    selected = [next(c for c in original['cases'] if c['id'].startswith(h + '_')) for h in HOUSES]
    cases = []
    for old in selected:
        sid = old['id']; folder = output / 'inputs' / sid; folder.mkdir(parents=True, exist_ok=True)
        old_folder = source / 'inputs' / sid
        case = {k: copy.deepcopy(old[k]) for k in ('id', 'seed', 'source')}
        case.update(local=str(folder / 'Local.png'), GT=str(folder / 'GT.png'),
            objects=dict(gt_state=copy.deepcopy(old['objects']['gt_state'])),
            arms=list(SETTINGS)[:-1])
        copy_file(old['local'], folder / 'Local.png'); copy_file(old['GT'], folder / 'GT.png')
        support, _ = e.supports(case['objects']['gt_state'], original['plan'])
        old_support = np.load(old_folder / 'gt_state_support.npy')
        if not np.array_equal(support.numpy(), old_support): raise ValueError('Original GT projection changed')
        features = load_file(str(old_folder / 'gt_state_entities.safetensors'))
        if len(features['entity_lengths']) != len(case['objects']['gt_state']):
            raise ValueError('GT feature groups and object order differ')
        for name in ('gt_state_support.npy', 'gt_state_entities.safetensors', 'gt_state_layout.png'):
            copy_file(old_folder / name, folder / name)
        d.atomic_json(folder / 'gt_state_objects.json', case['objects']['gt_state'])
        if sid.startswith(HOUSES[0] + '_'):
            moved, change = move_pool(case['objects']['gt_state']); case['objects']['moved_state'] = moved
            case['arms'].append('pool_moved_control_1'); case['intervention'] = change
            moved_support, details = e.supports(moved, original['plan'])
            index = change['index']; others = [i for i in range(len(moved)) if i != index]
            if not torch.equal(support[:, others], moved_support[:, others]): raise AssertionError('Other regions changed')
            if torch.equal(support[:, index], moved_support[:, index]): raise AssertionError('Pool region did not move')
            from qwen_pano.caupano.world_view import erp_rays
            rays = erp_rays(64, 128); x, y, z = np.moveaxis(rays, -1, 0)
            local_fov = (z > 0) & (np.abs(x) <= z) & (np.abs(y) <= z)
            core = moved_support[:, index].numpy().reshape(64, 130)[:, 1:-1]
            if (core & local_fov).any(): raise AssertionError('Moved pool entered observed Local FOV')
            np.save(folder / 'moved_state_support.npy', moved_support.numpy())
            # Entity encoding depends on Local/task/name, not geometry. Retain
            # the exact groups/offsets; no VL recache is required for this move.
            copy_file(old_folder / 'gt_state_entities.safetensors', folder / 'moved_state_entities.safetensors')
            d.atomic_json(folder / 'moved_state_objects.json', moved)
            d.atomic_json(folder / 'INTERVENTION.json', dict(**change, projection=details[index],
                projected_support_changed=True, other_supports_unchanged=True, Local_overlap_tokens=0))
            pictures = []
            for key in ('original', 'modified'):
                obj = change[key]; pictures.append(draw_layout([{**obj, 'text': key + ': pool table'}])[0])
            canvas = Image.new('RGB', (4096, 1024), 'white')
            canvas.paste(pictures[0], (0, 0)); canvas.paste(pictures[1], (2048, 0)); canvas.save(folder / 'pool_move_layout.png')
        cases.append(case)
    protocol = {k: copy.deepcopy(v) for k, v in original.items()
        if k not in ('cases', 'arms', 'images', 'version', 'source_protocol', 'note', 'state_branch')}
    protocol.update(version=VERSION, cases=cases, arms=list(SETTINGS), arm_settings=SETTINGS,
        source_evaluation=e.native.stat(source / 'PROTOCOL.json'), images=sum(len(c['arms']) for c in cases),
        expected_reused_images=6, expected_new_images=7, entity_features_reused=True,
        state_branch='same full-GT regional interface at LoRA scales0/.5/1; all conditional steps; negative control0',
        note='Inference diagnostic only. No training, loss, mask policy, prompt or CFG changes. '
            'Moved state is a controlled counterfactual and has no matching GT RGB target.')
    if (output / 'PROTOCOL.json').exists() and d.read(output / 'PROTOCOL.json') != protocol:
        raise ValueError('Diagnostic protocol changed; choose a new output')
    d.atomic_json(output / 'PROTOCOL.json', protocol)
    copy_file(source / 'SPLIT_AUDIT.json', output / 'SOURCE_SPLIT_AUDIT.json')
    reused = []
    for old, case in zip(selected, cases):
        for previous, arm in [('no_state', 'no_state'), ('gt_state', 'gt_control_1')]:
            previous_stem = source / 'generation' / case['id'] / previous
            record = d.read(previous_stem.with_suffix('.json')); verify_record(original, old, previous, record)
            stem = output / 'generation' / case['id'] / arm
            copy_file(previous_stem.with_suffix('.png'), stem.with_suffix('.png'))
            reused_record = dict(record); reused_record.update(e.expected(protocol, case, arm))
            reused_record['reused_from'] = dict(image=e.native.stat(previous_stem.with_suffix('.png')),
                record=e.native.stat(previous_stem.with_suffix('.json')))
            if not stem.with_suffix('.json').exists(): d.atomic_json(stem.with_suffix('.json'), reused_record)
            verify_record(protocol, case, arm, d.read(stem.with_suffix('.json')))
            reused.append(dict(id=case['id'], arm=arm))
    d.atomic_json(output / 'PREPARED.json', dict(cases=len(cases), images=protocol['images'], reused=reused,
        pending=len(e.pending(output, protocol)), GPU=False, training=False, hashes_computed=False))
    preview = ['<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:24px}img{max-width:100%}</style>',
        '<h1>2000-step regional LoRA: inference diagnostic</h1><p>Same Local, fixed task, seed, 28 steps, CFG4. '
        'GT interface remains active when control scale is zero. No training or GT RGB model input.</p>']
    for case in cases:
        sid = case['id']; preview.append('<h2>' + sid + '</h2><img style="max-width:300px" src="inputs/' + sid + '/Local.png">'
            '<p>Original aligned GT (reference only)</p><img src="inputs/' + sid + '/GT.png">')
        if 'intervention' in case:
            preview.append('<p>Original / moved pool-table box. Only its center changes; it moves behind the camera.</p>'
                '<img src="inputs/' + sid + '/pool_move_layout.png">')
    (output / 'input_preview.html').write_text(''.join(preview))
    return protocol


def summarize(output, protocol):
    if e.pending(output, protocol): raise ValueError('Complete all diagnostic arms first')
    from ..grounded_world.old_panel_compare import quality_views
    from qwen_pano.caupano.world_view import local_rays, sample_erp
    sources = {}; metrics = []; sections = []
    for case in protocol['cases']:
        sid = case['id']; folder = output / 'generation' / sid; arms = case['arms']
        sources[sid] = {'GT_original': case['GT'], **{DISPLAY[a]: str(folder / (a + '.png')) for a in arms}}
        with Image.open(case['local']) as im: local = np.asarray(im.resize((512, 512)), dtype=np.float32) / 255
        with Image.open(case['GT']) as im: gt = np.asarray(im, dtype=np.float32) / 255
        records = {}; pixels = {}
        for arm in arms:
            records[arm] = d.read(folder / (arm + '.json')); verify_record(protocol, case, arm, records[arm])
            if records[arm]['timesteps'] != records['no_state']['timesteps']: raise ValueError('Scheduler changed')
            with Image.open(folder / (arm + '.png')) as im: pixels[arm] = np.asarray(im, dtype=np.float32) / 255
        metrics.append(dict(id=sid, Local_RGB_MAE={a: float(np.abs(sample_erp(im, local_rays(512)) - local).mean())
                for a, im in pixels.items()}, GT_RGB_MAE={a: float(np.abs(im - gt).mean())
                for a, im in pixels.items() if a != 'pool_moved_control_1'},
            difference_from_trained_GT={a: float(np.abs(im - pixels['gt_control_1']).mean()) for a, im in pixels.items()},
            moved_state_GT_target_available=False if 'intervention' in case else None))
        sections.append('<h2>' + sid + '</h2><img style="max-width:300px" src="inputs/' + sid + '/Local.png">'
            '<p>Rows: ' + html.escape(' / '.join(sources[sid])) + '</p>'
            '<a href="quality_views/' + sid + '/erp.jpg"><img loading="lazy" style="max-width:100%" '
            'src="quality_views/' + sid + '/erp.jpg"></a>')
        if 'intervention' in case:
            sections.append('<p>The moved state changes only the pool-table center; all other state entries are fixed. '
                'GT original is not a target for this counterfactual.</p><img style="max-width:100%" src="inputs/' + sid + '/pool_move_layout.png">')
    quality_views(sources, output / 'quality_views',
        'Same 2000-step control checkpoint; Panorama0.5; negative branch control0; same noise and 28 steps/CFG4. '
        'GT_interface_0 keeps object tokens and region routing with learned control disabled. '
        'GT original is a reference for the original scene, not a target for the moved pool table.')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:24px}</style>'
        '<h1>Regional LoRA scale and pool-table position diagnostic</h1>'
        '<p><a href="quality_views/quality.html">Six faces, front/back512 and source PNGs</a> | '
        '<a href="input_preview.html">Input and movement preview</a></p>' + ''.join(sections))
    d.atomic_json(output / 'METRICS.json', dict(rows=metrics,
        note='Pixel fidelity/sensitivity only. Verify whether the pool table moves from right to rear; '
            'image difference alone is not successful position control.'))
    d.atomic_json(output / 'COMPLETE.json', dict(version=VERSION, images=protocol['images'],
        reused_images=6, new_images=7, training=False, checkpoint=protocol['checkpoint'],
        visualization=str(output / 'index.html')))
    print(dict(complete=True, visualization=str(output / 'index.html')), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('all', 'prepare', 'render', 'summarize'), default='all')
    p.add_argument('--output', type=Path, default=OUTPUT); p.add_argument('--source', type=Path, default=e.OUTPUT)
    args = p.parse_args(); torch.set_num_threads(4)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('render', 'summarize'):
        protocol = d.read(output / 'PROTOCOL.json')
        (e.render if args.stage == 'render' else summarize)(output, protocol); return
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, args.source.resolve())
        print(dict(cases=len(protocol['cases']), images=protocol['images'], reused=6,
            pending=len(e.pending(output, protocol)), training=False, output=str(output)), flush=True)
        if args.stage == 'prepare': return
        subprocess.run([sys.executable, '-u', '-m', __spec__.name, '--stage', 'render', '--output', str(output)], check=True)
        summarize(output, protocol)


if __name__ == '__main__': main()
