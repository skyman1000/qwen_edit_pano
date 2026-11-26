"""Validation-only no-state / v1 / early full regional attention, with GT views."""
import argparse
import fcntl
import io
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from PIL import Image
import torch

from ..build_polished_world import ROOT, read, atomic_json
from ..object_world.data import target_image, identity
from . import regional as r

OUTPUT = ROOT / 'qwen_edit_pano/outputs/native_regional_validation6_v2'
OLD = r.OUTPUT
DATA = ROOT / 'qwen_edit_pano/data'
VERSION = 'edit2511_validation_regional_binding_v2'


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)


def split_audit(cases, checkpoint):
    config = read(Path(checkpoint).parent / 'training_config.json')
    train_path = Path(config['panorama_manifest'])
    train_ids = set(); train_houses = set()
    for row in rows(train_path):
        train_ids.add(row['id']); train_houses.add(row['scene_id'])
    world_train = DATA / 'world_polished_repair_v2/train.jsonl'
    world_ids = set(); world_houses = set()
    for row in rows(world_train):
        world_ids.add(row['id']); world_houses.add(row['scene_id'])
    wanted = {case['id'] for case in cases}
    val_path = DATA / 'world_polished_repair_v2/val.jsonl'
    val = {row['id']: row for row in rows(val_path) if row['id'] in wanted}
    official_path = DATA / 'official_building_split/val.available.jsonl'
    official_ids = {row['id'] for row in rows(official_path)}
    report = dict(panorama_train_manifest=str(train_path), panorama_train_count=len(train_ids),
        world_train_manifest=str(world_train), world_train_count=len(world_ids),
        val_manifest=str(val_path), official_val_manifest=str(official_path), cases=[], hashes_computed=False,
        scope='project training manifests and building splits; foundation-model pretraining membership is unknown')
    for case in cases:
        sid = case['id']; house = sid.split('_')[0]
        row = val[sid]
        proof = dict(id=sid, in_official_val=sid in official_ids, in_world_val=row['split'] == 'val',
            in_panorama_train=sid in train_ids, house_in_panorama_train=house in train_houses,
            in_world_train=sid in world_ids, house_in_world_train=house in world_houses)
        assert proof['in_official_val'] and proof['in_world_val']
        assert not any(proof[k] for k in ('in_panorama_train', 'house_in_panorama_train', 'in_world_train', 'house_in_world_train'))
        # Check actual Local pixels against the validation record, not merely a
        # G_full string saying "validation". No hashing or extra annotation.
        condition = row['local_condition']
        with zipfile.ZipFile(condition['archive']) as archive:
            raw = archive.read(condition['member'])
        with Image.open(io.BytesIO(raw)) as image: official_local = np.asarray(image.convert('RGB'))
        with Image.open(case['local']['path']) as image: actual_local = np.asarray(image.convert('RGB'))
        proof['Local_matches_validation_face2_pixels'] = np.array_equal(actual_local, official_local)
        assert proof['Local_matches_validation_face2_pixels'], sid + ': Local is not the matched validation face2'
        report['cases'].append(proof)
    return val, report


def reuse_old(output, protocol):
    original = read(OLD / 'PROTOCOL.json')
    for item in original['base_files'].values():
        assert r.native.stat(item['path']) == item, 'Frozen panorama files changed since the reusable inference'
    for key in ('prompt', 'negative_prompt', 'base_snapshot', 'base_checkpoint', 'base_files',
            'height', 'width', 'padding_columns', 'steps', 'text_cfg', 'pano_lora_scale'):
        assert original[key] == protocol[key]
    previous_cases = {case['id']: case for case in original['cases']}
    for case in protocol['cases']:
        if case['id'] not in previous_cases: continue
        previous = previous_cases[case['id']]
        assert all(case[k] == v for k, v in previous.items())
        for arm in ('no_state', 'regional_state'):
            src = OLD / 'generation' / case['id'] / arm
            if not (src.with_suffix('.json').exists() and src.with_suffix('.png').exists()): continue
            saved = read(src.with_suffix('.json'))
            assert all(saved[k] == v for k, v in r.expected(original, previous, arm).items())
            r.native.validate_observation(saved['observed'], 1, protocol['steps'])
            r.validate_routing(saved['routing'], arm, protocol['steps'])
            dst = output / 'generation' / case['id'] / arm
            if dst.with_suffix('.json').exists() and dst.with_suffix('.png').exists(): continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src.with_suffix('.png'), dst.with_suffix('.png'))
            record = {**saved, **r.expected(protocol, case, arm),
                'reused_from': dict(image=r.native.stat(src.with_suffix('.png')), record=r.native.stat(src.with_suffix('.json')))}
            atomic_json(dst.with_suffix('.json'), record)


def old_gt_views(output, protocol):
    from ..grounded_world.old_panel_compare import quality_views
    sources = {}
    for case in protocol['cases']:
        folder = output / 'generation' / case['id']
        if not all((folder / (arm + '.json')).exists() and (folder / (arm + '.png')).exists()
                for arm in ('no_state', 'regional_state')): continue
        sources[case['id']] = dict(GT_polished_aligned=case['GT']['path'], predicted_state_visualization=case['layout']['path'],
            no_state=str(folder / 'no_state.png'), regional_v1=str(folder / 'regional_state.png'))
    if sources:
        quality_views(sources, output / 'old_pairs_with_GT',
            'Verified validation samples. GT polished is the aligned dataset target, used only for comparison. '
            'No state = Edit2511 + panorama epoch015 LoRA0.5. Prior regional v1 results are reused unchanged.')


def prepare(output, source, indices):
    with tempfile.TemporaryDirectory() as directory:
        staged = Path(directory)
        protocol = r.prepare(staged, source, indices)
        val, audit = split_audit(protocol['cases'], protocol['base_checkpoint'])
        protocol.update(version=VERSION, arms=['no_state', 'regional_state', 'regional_bound'],
            images=len(protocol['cases']) * 3, validation_only=True,
            regional_bound=dict(active_steps=10, base_ratio=.5, entity_RoPE='restart per independently encoded phrase',
                region_stream='entity text + target keys sharing any object region; no direct Local/global keys',
                base_stream='native global text + all target/Local image keys; no entity keys',
                late_steps='remove entity embeddings before transformer, original processor and original RoPE'),
            note='Validation development comparison, not an untouched test set. Old v1 keeps its exact original method. '
                 'Predicted G_full may differ from true scene. GT images are evaluation-only.')
        for case in protocol['cases']:
            case['GT'] = dict(path=str(output / 'inputs' / case['id'] / 'GT_polished_aligned.png'),
                source=identity(val[case['id']]), role='evaluation only, never a generation image or caption input')
        if (output / 'PROTOCOL.json').exists() and read(output / 'PROTOCOL.json') != protocol:
            raise ValueError('Existing output uses another protocol; choose a new --output')
        atomic_json(output / 'PROTOCOL.json', protocol)
        atomic_json(output / 'SPLIT_AUDIT.json', audit)
        for case in protocol['cases']:
            folder = output / 'inputs' / case['id']; folder.mkdir(parents=True, exist_ok=True)
            for name in ('regions.npy', 'REGIONS.json'):
                shutil.copyfile(staged / 'inputs' / case['id'] / name, folder / name)
            image = target_image(val[case['id']]).resize((protocol['width'], protocol['height']), Image.Resampling.BICUBIC)
            image.save(case['GT']['path'])
    reuse_old(output, protocol)
    old_gt_views(output, protocol)
    atomic_json(output / 'PREPARED.json', dict(version=VERSION, cases=len(protocol['cases']),
        images=protocol['images'], pending=len(r.pending(output, protocol)), GPU=False, validation_only=True))
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--source', type=Path, default=r.native.OUTPUT)
    parser.add_argument('--case-indices', default='1,2,3,4,5,6')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(4)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output, args.source.resolve(), args.case_indices)
        print(dict(cases=len(protocol['cases']), images=protocol['images'],
            pending=len(r.pending(output, protocol)), output=str(output), prepare_only=args.prepare_only), flush=True)
        if args.prepare_only: return
        if not args.summarize_only: r.render(output, protocol)
        r.summarize(output, protocol)


if __name__ == '__main__': main()
