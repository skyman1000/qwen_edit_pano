"""CPU data compiler; no image hashes, observation flags or target-image inputs."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..build_polished_world import ROOT, read, read_rows, atomic_json
from ..object_world.data import DEFAULT_PACK, load_pack, identity, write_rows
VERSION = 'native_full_gt_fixed_region_lora_v1'
PACK = ROOT/'qwen_edit_pano/data/native_gt_region_fixed_v1'
OUTPUT = ROOT/'qwen_edit_pano/outputs/native_gt_region_fixed_v1'
GENERIC = {'object','objects','misc','miscellaneous','miscellaneous object','unknown','unlabeled',
    'unlabelled','other','others','none','void','unclassified','decoration','decorations',
    'furniture','stuff','thing','things'}


def normalize(name):
    return ' '.join(str(name).lower().replace('_', ' ').split())


def concrete(name):
    name = normalize(name)
    return bool(name) and name not in GENERIC and not any(c in name for c in ('/', ';', '|'))


def source_names(house, mapping):
    path = ROOT/'benchmark_assets/Matterport3D_raw/v1/scans'/house/'house_segmentations.zip'
    with ZipFile(path) as z:
        members = [n for n in z.namelist() if n.endswith('/'+house+'.house') or n == house+'.house']
        if len(members) != 1: raise ValueError('Ambiguous house metadata: '+house)
        lines = z.read(members[0]).decode().splitlines()
    categories = {}; objects = {}
    for line in lines:
        p = line.split()
        if p and p[0] == 'C': categories[int(p[1])] = int(p[2])
    for line in lines:
        p = line.split()
        if p and p[0] == 'O':
            category = int(p[3])
            objects[str(int(p[1])+1)] = mapping[categories[category]] if category >= 0 else None
    return objects


def compile_objects(row, metadata, coarse):
    objects = []; excluded = []
    for obj in row['objects']:
        raw = metadata[obj['instance_id']]
        if raw is not None and int(raw['mpcat40index']) != obj['category_id']:
            raise ValueError('Source class mismatch: '+row['id']+'/'+obj['instance_id'])
        candidates = [] if raw is None else [raw['raw_category'], raw['category']]
        candidates.append(coarse[str(obj['category_id'])])
        name = next((normalize(n) for n in candidates if concrete(n)), None)
        reason = None
        if name is None: reason = 'generic_or_ambiguous_name'
        elif not (obj['center_valid'] and obj['size_valid']): reason = 'invalid_geometry'
        center = np.asarray(obj['center_local_m'], dtype=float)
        size = np.asarray(obj['size_aabb_local_m'], dtype=float)
        if reason is None and (center.shape != (3,) or size.shape != (3,) or
                not np.isfinite([center,size]).all() or (size <= 0).any()):
            raise ValueError('Malformed valid geometry: '+row['id'])
        item = dict(id=obj['instance_id'], name=name, category_id=obj['category_id'],
            raw_category=raw['raw_category'] if raw else None,
            center_local_m=obj['center_local_m'], size_aabb_local_m=obj['size_aabb_local_m'])
        if reason: excluded.append(dict(**item, reason=reason))
        else: objects.append(item)
    return objects, excluded


def prepare(pack=PACK):
    plan, source = load_pack(DEFAULT_PACK)
    with (ROOT/'benchmark_assets/Matterport3D_metadata/official/category_mapping.tsv').open() as f:
        mapping = {int(r['index']):r for r in csv.DictReader(f, delimiter='\t')}
    houses = {h:source_names(h,mapping) for h in sorted({r['scene_id'] for r in source})}
    rows = []
    for row in source:
        objects, excluded = compile_objects(row, houses[row['scene_id']], plan['names'])
        rows.append(dict(**row, control_objects=objects, excluded_objects=excluded,
            prompt=plan['prompt'],
            native_cache=str(pack/'conditions'/(row['id']+'.safetensors'))))
    config = dict(version=VERSION, source=str(DEFAULT_PACK), base_snapshot=plan['base_snapshot'],
        base_checkpoint=plan['base_checkpoint'], height=plan['height'], padding_columns=plan['padding_columns'],
        instruction=plan['prompt'], prompt_policy='fixed expansion instruction only; no per-image scene caption',
        Local='single face2', state='all concrete valid GT objects; no observation filter or Local clipping',
        target='aligned polished ERP', region_weight=.25, projection_supersample=4,
        train=sum(r['split']=='train' for r in rows), val=sum(r['split']=='val' for r in rows),
        hashes_computed=False)
    pack.mkdir(parents=True, exist_ok=True)
    if (pack/'PLAN.json').exists() and read(pack/'PLAN.json') != config:
        raise ValueError('Use a new pack for a changed protocol')
    manifest = pack/'samples.jsonl'
    if manifest.exists() and read_rows(manifest) != rows: raise ValueError('Prepared source changed')
    write_rows(manifest, rows); atomic_json(pack/'PLAN.json', config)
    summary = dict(train=config['train'], val=config['val'],
        input_objects=sum(len(r['objects']) for r in rows),
        conditioned_objects=sum(len(r['control_objects']) for r in rows),
        generic_exclusions=sum(o['reason']=='generic_or_ambiguous_name' for r in rows for o in r['excluded_objects']),
        invalid_geometry_exclusions=sum(o['reason']=='invalid_geometry' for r in rows for o in r['excluded_objects']),
        empty_condition_samples=sum(not r['control_objects'] for r in rows),
        scene_captions_read=0, unique_global_prompts=len({r['prompt'] for r in rows}),
        filtered_RGB_pixels=0, observations_required=False, hashes_computed=False, GPU=False)
    atomic_json(pack/'PREPARED.json',summary); print(summary,flush=True)
    return config, rows


def inputs(pack=PACK):
    return read(pack/'PLAN.json'), read_rows(pack/'samples.jsonl')


def selected(rows, smoke=False):
    train = [r for r in rows if r['split']=='train']
    if not smoke: return train
    return list({r['id']:r for r in (train[0],max(train,key=lambda r:len(r['control_objects'])))}.values())


def cache_meta(row, plan):
    return dict(version=VERSION, id=row['id'], source=identity(row), prompt=row['prompt'],
        objects=row['control_objects'], base_snapshot=plan['base_snapshot'])


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--pack',type=Path,default=PACK)
    prepare(p.parse_args().pack)
