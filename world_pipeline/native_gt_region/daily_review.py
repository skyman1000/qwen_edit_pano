"""Daily validation scenes: GT, Panorama, predicted/GT state and interventions.

Layouts are drawn from the exact compiled model inputs, never supplied as RGB.
All CUDA work is in user-run cache/render workers; CPU preparation pins inputs.
"""
import argparse
import copy
import fcntl
import html
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from safetensors.torch import load_file, save_file

from . import data as d
from . import evaluate as e
from . import diagnose as diag
from ..native_layout.layout import draw_layout
from ..native_layout.run import CATALOG, stat

VERSION = 'native_daily_predicted_state_review_v1'
CHECKPOINT = d.OUTPUT / 'train/checkpoint-step003800'
OUTPUT = d.ROOT / 'qwen_edit_pano/outputs/native_daily_review_step003800_v1'
CASES = (
    ('bedroom', '2azQ1b91cZZ_499d247ee57b40c793ed54b50c8fb408', 'anchored_scm_v6'),
    ('living_room', '2azQ1b91cZZ_4dbaf3f1a80b401dad9fc7a8bcb297d4', 'cross_building70_current'),
    ('kitchen', 'TbHJrupSAjP_636f342993354af99714f2f5881138c1', 'cross_building70_current'),
    ('dining_room', 'TbHJrupSAjP_5ec5dd4b73a34fdab5735118235801a2', 'cross_building70_current'),
)
EDITS = ('pred_add', 'pred_delete', 'pred_move', 'pred_replace')
SETTINGS = dict(no_state=dict(state=None, scale=0.), predicted_state=dict(state='predicted_state', scale=1.),
    gt_state=dict(state='gt_state', scale=1.), **{a: dict(state=a, scale=1.) for a in EDITS})


def fixed_json(path, value):
    if path.exists():
        if d.read(path) != value: raise ValueError('Prepared inputs differ; choose a new output: ' + str(path))
    else: d.atomic_json(path, value)


def variants(objects, target_id, added):
    """Independent one-factor interventions, all relative to full predicted state."""
    before = next(o for o in objects if o['id'] == target_id)
    changed = {}; notes = {}
    for arm in EDITS:
        items = copy.deepcopy(objects)
        if arm == 'pred_add':
            if added['id'] in {o['id'] for o in items}: raise ValueError('Added object ID already exists')
            items.append(copy.deepcopy(added)); old = None; new = added; fields = ['added_instance']
        elif arm == 'pred_delete':
            items = [o for o in items if o['id'] != target_id]; old = before; new = None; fields = ['removed_instance']
        else:
            obj = next(o for o in items if o['id'] == target_id); old = before
            if arm == 'pred_replace': obj['name'] = 'refrigerator'; fields = ['name']
            else: obj['center_local_m'] = [2.5, obj['center_local_m'][1], -1.0]; fields = ['center_local_m']
            new = obj
        changed[arm] = items
        notes[arm] = dict(base='predicted_state', before=copy.deepcopy(old), after=copy.deepcopy(new),
            changed_fields=fields, GT_RGB_target_available=False,
            note='Independent intervention on predicted state; no Local pixels, prompt or other objects edited. '
                'Deletion removes a positive condition; it is not a negative prompt or guaranteed object erasure.')
    return changed, notes


def layout(objects, path):
    named = [{**o, 'text': o['id'] + ' ' + o['name'],
        'colour_index': sum((i + 1) * ord(c) for i, c in enumerate(o['id']))} for o in objects]
    if named: image, metadata = draw_layout(named)
    else: image = Image.new('RGB', (2048, 1024), 'white'); metadata = dict(objects=[])
    image.save(path)
    d.atomic_json(path.with_suffix('.json'), dict(exact_model_condition_objects=objects, diagram=metadata,
        role='display only; same camera/ERP frame as generation; not an RGB model input'))


def prepare(output=OUTPUT, checkpoint=CHECKPOINT):
    panel = output / 'source_panel'; panel.mkdir(parents=True, exist_ok=True)
    catalog = d.read_rows(CATALOG); old = d.read(e.OUTPUT / 'PROTOCOL.json')
    previous = {c['id']: c for c in old['cases']}; sources = []; snapshots = {}
    for i, (label, sid, collection) in enumerate(CASES):
        source = next(r for r in catalog if r['id'] == sid and r['collection'] == collection)
        snapshot = panel / (sid + '.json')
        # Freeze the actual prediction once; later causal runs may replace their
        # own outputs while this generation review is still running.
        if not snapshot.exists(): d.atomic_json(snapshot, d.read(Path(source['state'])))
        origin = panel / (sid + '.SOURCE.json')
        if not origin.exists(): d.atomic_json(origin, stat(source['state']))
        state = d.read(snapshot); observed = [o for o in state['objects'] if o.get('local_evidence') == 'visible']
        if len(observed) < 4: raise ValueError('Daily review requires a substantive observed inventory: ' + sid)
        snapshots[sid] = dict(label=label, observed=[dict(id=o['track_id'], name=o.get('raw_category'),
            bbox=o.get('bbox2d_visible_xyxy_norm')) for o in observed], original_state=d.read(origin))
        sources.append(dict(id=sid, seed=previous[sid]['seed'] if sid in previous else 20261120 + i,
            local=stat(source['local_rgb']), state=stat(snapshot), hfov_degrees=90))
    fixed_json(panel / 'PROTOCOL.json', dict(cases=sources, selection='CPU-inspected daily scenes with >=4 observed objects'))
    base = e.prepare(output / 'base', checkpoint, panel, '1,2,3,4')
    cases = []
    for original in base['cases']:
        case = copy.deepcopy(original); sid = case['id']; folder = output / 'inputs' / sid
        folder.mkdir(parents=True, exist_ok=True)
        diag.copy_file(case['local'], folder / 'Local.png'); diag.copy_file(case['GT'], folder / 'GT.png')
        case.update(local=str(folder / 'Local.png'), GT=str(folder / 'GT.png'), **snapshots[sid],
            arms=['no_state', 'predicted_state', 'gt_state'], predicted_condition_states=['predicted_state'], interventions={})
        if len({o['id'] for o in case['observed']} & {o['id'] for o in case['objects']['predicted_state']}) < 4:
            raise ValueError('Too few observed objects have usable state fields: ' + sid)
        if case['label'] in ('bedroom', 'dining_room'):
            added = dict(id='diagnostic_added_000', name='sofa' if case['label'] == 'bedroom' else 'television',
                center_local_m=[-2., -.9 if case['label'] == 'bedroom' else .1, -1.5],
                size_aabb_local_m=[1.6, .9, .75] if case['label'] == 'bedroom' else [1.6, .9, .1])
            target_name = 'cabinet' if case['label'] == 'bedroom' else 'hallway shelf'
            targets = [o for o in case['objects']['predicted_state'] if o['name'] == target_name]
            if len(targets) != 1: raise ValueError('Expected one clear intervention target: ' + target_name)
            edited, notes = variants(case['objects']['predicted_state'], targets[0]['id'], added)
            case['objects'].update(edited); case['interventions'] = notes
            case['arms'].extend(EDITS); case['predicted_condition_states'].extend(EDITS)
            # Target/add/moved boxes are outside the observed Local. This is
            # intervention selection only; all base observed objects stay input.
            for note in notes.values():
                for obj in (note['before'], note['after']):
                    if obj is not None and obj['center_local_m'][2] + obj['size_aabb_local_m'][2] / 2 >= 0:
                        raise ValueError('Diagnostic target must stay fully behind the input camera')
        for state, objects in case['objects'].items():
            support, details = e.supports(objects, base['plan'])
            np.save(folder / (state + '_support.npy'), support.numpy()); case['projections'][state] = details
            d.atomic_json(folder / (state + '_objects.json'), objects)
            layout(objects, folder / (state + '_layout.png'))
        fixed_json(folder / 'INTERVENTIONS.json', case['interventions'])
        cases.append(case)
    protocol = {k: copy.deepcopy(v) for k, v in base.items() if k not in ('cases', 'version', 'arms', 'images', 'note')}
    protocol.update(version=VERSION, cases=cases, arms=list(SETTINGS), arm_settings=SETTINGS,
        images=sum(len(c['arms']) for c in cases), actual_predicted_layout=True,
        selection='Four CPU-inspected daily validation viewpoints in two held-out buildings; qualitative development review.',
        note='GT and all layout images are display references only. Predicted state and variants use exact displayed fields. '
            'No RGB ground truth exists for edited predictions; no scene captions, reasons or negative object prompts.')
    fixed_json(output / 'PROTOCOL.json', protocol)
    diag.copy_file(output / 'base/SPLIT_AUDIT.json', output / 'SPLIT_AUDIT.json')
    # Frozen VL features are independent of the newly trained control weights.
    # Reuse only identical original objects, source identity and fixed task.
    for case in cases:
        prior = previous.get(case['id'])
        if prior is None: continue
        with Image.open(prior['local']) as im: old_local = np.asarray(im.convert('RGB'))
        with Image.open(case['local']) as im: new_local = np.asarray(im.convert('RGB'))
        if not np.array_equal(old_local, new_local): continue
        if any(base[k] != old[k] for k in ('base_snapshot', 'prompt', 'pano_file', 'steps', 'text_cfg')):
            raise ValueError('Reusable base settings differ')
        for state in ('gt_state', 'predicted_state'):
            if case['objects'][state] == prior['objects'][state]:
                diag.copy_file(e.OUTPUT / 'inputs' / case['id'] / (state + '_entities.safetensors'),
                    output / 'inputs' / case['id'] / (state + '_entities.safetensors'))
        if case['seed'] == prior['seed'] and case['source'] == prior['source']:
            old_stem = e.OUTPUT / 'generation' / case['id'] / 'no_state'
            record = d.read(old_stem.with_suffix('.json')); diag.verify_record(old, prior, 'no_state', record)
            stem = output / 'generation' / case['id'] / 'no_state'
            diag.copy_file(old_stem.with_suffix('.png'), stem.with_suffix('.png'))
            if not stem.with_suffix('.json').exists():
                record.update(e.expected(protocol, case, 'no_state'))
                record['reused_from'] = dict(image=stat(old_stem.with_suffix('.png')), original_inactive_control_checkpoint=old['checkpoint'],
                    reason='same frozen Panorama, Local, seed and settings; control0 and no regional interface')
                d.atomic_json(stem.with_suffix('.json'), record)
    preview(output, protocol)
    d.atomic_json(output / 'PREPARED.json', dict(checkpoint=base['checkpoint'], step=base['checkpoint_step'],
        cases=len(cases), images=protocol['images'], pending=len(e.pending(output, protocol)), GPU=False,
        observed_counts={c['label']: len(c['observed']) for c in cases}, hashes_computed=False))
    return protocol


def relative(path, output):
    return html.escape(os.path.relpath(path, output), quote=True)


def preview(output, protocol):
    body = ['<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:24px}img{max-width:100%}</style>',
        '<h1>日常验证场景与真实输入布局</h1><p>Local是唯一图像输入。GT、布局、观测框只用于展示。布局名称与几何直接来自实际条件字段。</p>']
    for case in protocol['cases']:
        folder = output / 'inputs' / case['id']
        body.append('<h2>' + case['label'] + ' / ' + case['id'] + '</h2><img style="max-width:360px" src="' + relative(case['local'], output) + '">'
            '<p>观测对象：' + html.escape(', '.join(str(o['name']) for o in case['observed'])) + '</p>'
            '<p>原GT全景</p><img src="' + relative(case['GT'], output) + '">'
            '<p>因果推理的实际输入布局（框为三维AABB投影，含原有观测对象）</p><img src="' + relative(folder / 'predicted_state_layout.png', output) + '">')
    (output / 'input_preview.html').write_text(''.join(body))


def cache(output, protocol):
    # One frozen VL-only process. Reuse unchanged object-name embeddings across
    # states of the same Local, while retaining separate instance token groups.
    pending = [(c, state) for c in protocol['cases'] for state in c['objects']
        if not (output / 'inputs' / c['id'] / (state + '_entities.safetensors')).exists()]
    if not pending: return
    from ..cuda_check import require_cuda
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, CONDITION_IMAGE_SIZE
    require_cuda('daily_review_entity_cache', output)
    pipe = QwenImageEditPlusPipeline.from_pretrained(protocol['base_snapshot'], transformer=None, vae=None,
        torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    pipe.text_encoder.requires_grad_(False).eval().to('cuda:0')
    for case in protocol['cases']:
        folder = output / 'inputs' / case['id']; registry = {}; missing_states = []
        for state in ['predicted_state', 'gt_state', *EDITS]:
            if state not in case['objects']: continue
            file = folder / (state + '_entities.safetensors')
            if not file.exists(): missing_states.append(state); continue
            values = load_file(str(file)); features = values['entities'].split(values['entity_lengths'].tolist())
            for obj, feature, offset in zip(case['objects'][state], features, values['entity_offsets'].tolist()):
                registry.setdefault(obj['name'], (feature, offset))
        names = list(dict.fromkeys(o['name'] for state in missing_states for o in case['objects'][state] if o['name'] not in registry))
        if names:
            with Image.open(case['local']) as im: local = im.convert('RGB')
            w, h = calculate_dimensions(CONDITION_IMAGE_SIZE, local.width / local.height)
            local = pipe.image_processor.resize(local, h, w)
            with torch.inference_mode(): values = e.encode_entities(pipe, local, [{'name': n} for n in names], protocol['prompt'], 'cuda:0')
            features = values['entities'].split(values['entity_lengths'].tolist())
            registry.update({n: (f, off) for n, f, off in zip(names, features, values['entity_offsets'].tolist())})
        for state in missing_states:
            values = pack_entities(case['objects'][state], registry)
            file = folder / (state + '_entities.safetensors'); temp = file.with_suffix('.tmp.safetensors')
            save_file(values, str(temp)); temp.replace(file)
        print(dict(stage='daily_review_cache', id=case['id'], new_names=len(names), states_completed=missing_states), flush=True)


def pack_entities(objects, registry):
    parts = [registry[o['name']] for o in objects]
    return dict(entities=torch.cat([f for f, _ in parts]),
        entity_lengths=torch.tensor([len(f) for f, _ in parts], dtype=torch.long),
        entity_offsets=torch.tensor([off for _, off in parts], dtype=torch.long))


def rays(center, size=384):
    from qwen_pano.caupano.world_view import local_rays
    forward = np.array(center, dtype=float); forward /= np.linalg.norm(forward)
    right = np.cross([0., 1., 0.], forward); right /= np.linalg.norm(right)
    basis = np.stack([right, np.cross(forward, right), forward], axis=1)
    return local_rays(size) @ basis.T


def roi_views(before, after, note, path):
    from qwen_pano.caupano.world_view import sample_erp
    centers = [note['before']['center_local_m']] if note['before'] is not None else []
    if note['after'] is not None and (not centers or note['after']['center_local_m'] != centers[0]):
        centers.append(note['after']['center_local_m'])
    canvas = Image.new('RGB', (768, 412 * len(centers)), '#eee'); draw = ImageDraw.Draw(canvas)
    for i, center in enumerate(centers):
        directions = rays(center)
        for j, (label, file) in enumerate([('Original predicted state', before), ('Edited predicted state', after)]):
            draw.text((j * 384 + 4, i * 412 + 5), label + ' / direction ' + str(i + 1), fill='black')
            with Image.open(file) as im: pixels = np.asarray(im.convert('RGB'))
            canvas.paste(Image.fromarray(sample_erp(pixels, directions)), (j * 384, i * 412 + 28))
    canvas.save(path, quality=96)


def summarize(output, protocol):
    if e.pending(output, protocol): raise ValueError('Finish all daily-review arms')
    from ..grounded_world.old_panel_compare import quality_views
    from qwen_pano.caupano.world_view import local_rays, sample_erp
    sources = {}; body = []; metrics = []; font = ImageFont.truetype('DejaVuSans.ttf', 20)
    for case in protocol['cases']:
        sid = case['id']; folder = output / 'generation' / sid; inputs = output / 'inputs' / sid
        paths = dict(GT_original=case['GT'], panorama_only=str(folder / 'no_state.png'),
            predicted_state=str(folder / 'predicted_state.png'), GT_state=str(folder / 'gt_state.png'))
        sources[sid] = paths
        with Image.open(case['local']) as im: local = np.asarray(im.resize((512, 512)), dtype=np.float32) / 255
        with Image.open(case['GT']) as im: gt = np.asarray(im, dtype=np.float32) / 255
        panels = {**paths, 'Predicted_layout_exact_input': str(inputs / 'predicted_state_layout.png')}
        sheet = Image.new('RGB', (1024, 542 * len(panels)), '#eee'); draw = ImageDraw.Draw(sheet)
        for i, (name, file) in enumerate(panels.items()):
            draw.text((8, i * 542 + 4), name, fill='black', font=font)
            with Image.open(file) as im: sheet.paste(im.convert('RGB').resize((1024, 512)), (0, i * 542 + 30))
        sheet.save(folder / 'comparison.jpg', quality=96)
        body.append('<article><h2>' + case['label'] + ' / ' + sid + '</h2><img class="local" src="' + relative(case['local'], output) + '">'
            '<p>观测对象：' + html.escape(', '.join(str(o['name']) for o in case['observed'])) + '</p>'
            '<p><a href="' + relative(inputs / 'predicted_state_objects.json', output) + '">实际输入字段</a> | '
            '<a href="' + relative(output / 'source_panel' / (sid + '.json'), output) + '">原始因果状态</a>；'
            '未输入的泛类或未知几何对象：' + str(len(case['excluded_predicted'])) + '。</p>'
            '<p>从上到下：原GT／仅全景微调／当前模型＋因果预测状态／当前模型＋GT状态／实际预测布局。</p>'
            '<a href="' + relative(folder / 'comparison.jpg', output) + '"><img loading="lazy" src="' + relative(folder / 'comparison.jpg', output) + '"></a>'
            '<details><summary>生成图与预测布局叠加检查（显示层，不改原图）</summary>'
            '<p>滑动调整布局透明度。名称可能通过引线偏移；按框和引线端点检查。</p>'
            '<input type="range" min="0" max="1" step="0.05" value="0.65" oninput="this.nextElementSibling.lastElementChild.style.opacity=this.value">'
            '<div class="overlay"><img src="' + relative(folder / 'predicted_state.png', output) + '"><img class="layout" src="' +
            relative(inputs / 'predicted_state_layout.png', output) + '"></div></details>')
        row_metrics = dict(id=sid, label=case['label'], arms={})
        for arm in case['arms']:
            record = d.read(folder / (arm + '.json')); diag.verify_record(protocol, case, arm, record)
            with Image.open(folder / (arm + '.png')) as im: pixels = np.asarray(im, dtype=np.float32) / 255
            row_metrics['arms'][arm] = dict(Local_RGB_MAE=float(np.abs(sample_erp(pixels, local_rays(512)) - local).mean()),
                GT_RGB_MAE=float(np.abs(pixels - gt).mean()) if arm not in EDITS else None)
        for arm, note in case['interventions'].items():
            crop = folder / (arm + '_roi.jpg')
            roi_views(folder / 'predicted_state.png', folder / (arm + '.png'), note, crop)
            body.append('<details><summary>' + html.escape(arm + ' — ' + str(note['changed_fields'])) + '</summary><pre>' +
                html.escape(json.dumps(note, ensure_ascii=False, indent=2)) + '</pre><p>左：原预测状态；右：干预状态。移动时分别检查原位置、新位置。</p>'
                '<img loading="lazy" src="' + relative(crop, output) + '"><div class="pair">'
                '<figure><figcaption>干预后原始生成</figcaption><img src="' + relative(folder / (arm + '.png'), output) + '"></figure>'
                '<figure><figcaption>送入模型的干预布局</figcaption><img src="' + relative(inputs / (arm + '_layout.png'), output) + '"></figure></div></details>')
        body.append('</article>'); metrics.append(row_metrics)
    quality_views(sources, output / 'quality_views', 'Original GT / Panorama only / new predicted state / new GT state. '
        'Same Local, fixed task, seed, 28 steps, CFG4 and Panorama0.5. Layout images are display only.')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:24px}img{max-width:100%}'
        '.local{max-width:360px}.pair{display:flex}.pair figure{width:50%;margin:4px}.overlay{position:relative}.overlay>img{display:block;width:100%}'
        '.overlay>.layout{position:absolute;inset:0;opacity:.65;mix-blend-mode:multiply}pre{white-space:pre-wrap}</style>'
        '<h1>日常场景状态控制验证 — step' + str(protocol['checkpoint_step']) + '</h1>'
        '<p>全景LoRA0.5；当前区域LoRA1。预测布局由实际输入字段绘制，非模型图像输入。GT及布局都只用于对照。</p>'
        '<p>替换、增加、删除、移动均以同一预测状态独立修改。删除仅移除正向对象条件；干预组没有对应GT照片。</p>'
        '<p><a href="quality_views/quality.html">六面透视及原始PNG</a> | <a href="input_preview.html">输入预览</a> | '
        '<a href="SPLIT_AUDIT.json">验证集划分</a></p>' + ''.join(body))
    d.atomic_json(output / 'METRICS.json', dict(rows=metrics, note='Pixel metrics only, not semantic or location success; edited states have no GT RGB target.'))
    d.atomic_json(output / 'COMPLETE.json', dict(version=VERSION, checkpoint=protocol['checkpoint'],
        images=protocol['images'], cases=len(protocol['cases']), visualization=str(output / 'index.html'), training=False))
    print(dict(complete=True, visualization=str(output / 'index.html')), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT); p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--stage', choices=('all', 'prepare', 'cache', 'render', 'summarize'), default='all')
    args = p.parse_args(); torch.set_num_threads(4); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('cache', 'render', 'summarize'):
        protocol = d.read(output / 'PROTOCOL.json')
        {'cache': cache, 'render': e.render, 'summarize': summarize}[args.stage](output, protocol); return
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, args.checkpoint.resolve())
        print(dict(checkpoint=protocol['checkpoint'], cases=4, images=protocol['images'], pending=len(e.pending(output, protocol))), flush=True)
        if args.stage == 'prepare': return
        for stage in ('cache', 'render'):
            subprocess.run([sys.executable, '-u', '-m', __spec__.name, '--stage', stage, '--output', str(output)], check=True)
        summarize(output, protocol)


if __name__ == '__main__': main()
