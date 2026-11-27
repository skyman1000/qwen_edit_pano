"""Generate matched val923 panoramas with GT or precomputed predicted states."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageChops
import torch

from qwen_edit_pano.common import sample_seed, write_jsonl
from . import data as d
from . import evaluate as e
from ..object_world.data import identity

OUTPUTS = d.ROOT / 'qwen_edit_pano/outputs'
BENCHMARK = OUTPUTS / 'native_pano_gt_A10000_val923_v1'
PREDICTIONS = OUTPUTS / 'functional_pano_v6_17_observed_val923_20261120_001'
REPLAY = OUTPUTS / 'functional_pano_v6_17_replay31_20261119_001'
OUTPUT = OUTPUTS / 'native_gt_region_step004400_val923_v1'
CHECKPOINT = d.OUTPUT / 'train/checkpoint-step004400'
ARMS = dict(gt='gt_state', predicted='predicted_state', replay='predicted_state')


def replay_ids():
    return [c['id'] for c in d.read(REPLAY / 'suite.json')['scenes']]


def benchmark_ids():
    ids = d.read(BENCHMARK / 'plan.json')['ids']
    pilot = replay_ids()
    if len(ids) != 923 or len(set(ids)) != 923 or not set(pilot).issubset(ids):
        raise ValueError('Expected the matched validation benchmark and replay subset')
    # Keep these IDs first for the early matched visual review.
    remaining = set(ids) - set(pilot)
    return pilot + [sid for sid in ids if sid in remaining]


def load_prediction(scene, sid, local):
    path = scene / 'completion/world_01/G_full.json'
    receipt = scene / 'completion/summary.json'
    if not receipt.is_file():
        return None
    if d.read(receipt)['world_exported'] is not True:
        return None
    state = d.read(path)
    if (state['id'] != sid or state['scope'] != 'full' or state['stage'] != 'prediction'
            or state['completion_model_variant'] != 'functional_open_expansion_panorama_v6_17'):
        raise ValueError('Unexpected completion state: ' + str(path))
    observer = scene / 'observation/input.png'
    config = d.read(observer.with_name('experiment.json'))
    if config['id'] != sid or config['hfov'] != 90:
        raise ValueError('Prediction uses a different camera: ' + str(path))
    with Image.open(observer) as a, Image.open(local) as b:
        if a.size != b.size or ImageChops.difference(a.convert('RGB'), b.convert('RGB')).getbbox():
            raise ValueError('Prediction uses different Local pixels: ' + str(path))
    objects, excluded = e.predicted_objects(state)
    return objects, excluded, e.native.stat(path)


def prepare(arm, output, checkpoint, shard=None, shards=2):
    config = d.read(checkpoint / 'config.json')
    complete = d.read(checkpoint / 'COMPLETE.json')
    pack = Path(config['pack'])
    plan = d.read(pack / 'PLAN.json')
    if config['version'] != d.VERSION or config['smoke'] or plan != config['plan']:
        raise ValueError('Expected a production native region checkpoint and its training pack')
    benchmark = d.read(BENCHMARK / 'plan.json')
    requested = replay_ids() if arm == 'replay' else benchmark_ids()
    if shard is not None:
        # Assign before filtering for available states so resuming cannot move IDs.
        requested = requested[shard::shards]
    refs = {r['id']: r['image'] for r in d.read_rows(BENCHMARK / 'manifests/reference.jsonl')}
    locals_by_id = {r['id']: r for r in d.read_rows(PREDICTIONS / 'inputs.jsonl')}
    baseline = d.read(Path(benchmark['baseline_run']) / 'plan.json')
    paired = {r['id']: r for r in d.read_rows(Path(baseline['manifest']))}
    reference_source = {r['id']: r for r in d.read(Path(benchmark['pack']) / 'PLAN.json')['sources']}
    # Stream the 199-MiB training pack and retain only the evaluation rows.
    rows = {}
    wanted = set(requested)
    with (pack / 'samples.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['id'] in wanted:
                rows[row['id']] = row
    train_ids = set(config['train_ids'])
    panorama = Path(plan['base_checkpoint'])
    panorama_train = d.read(panorama.parent / 'training_config.json')['panorama_manifest']
    train_houses = {sid.split('_', 1)[0] for sid in train_ids}
    train_houses.update(r['scene_id'] for r in d.read_rows(Path(panorama_train)))
    cases, missing = [], []
    state_arm = ARMS[arm]
    for sid in requested:
        row, item = rows[sid], locals_by_id[sid]
        local = item['local_rgb']
        if (row['split'] != 'val' or row['scene_id'] in train_houses or sid in train_ids
                or row['local_condition']['face_index'] != 2 or item['hfov_degrees'] != 90
                or row['local_condition'] != {k: paired[sid]['local_condition'][k] for k in row['local_condition']}
                or paired[sid]['local_condition']['sha256'] != item['local_sha256']
                or identity(row) != reference_source[sid]):
            raise ValueError('Validation split/Local source mismatch: ' + sid)
        if not Path(local).is_file() or not Path(refs[sid]).is_file():
            raise FileNotFoundError('Missing benchmark image for ' + sid)
        source = None
        if arm == 'gt':
            objects, excluded = row['control_objects'], row['excluded_objects']
        else:
            source_suite = REPLAY if arm == 'replay' else PREDICTIONS / 'suite'
            pred = load_prediction(source_suite / 'scenes' / sid, sid, local)
            if pred is None:
                missing.append(sid)
                continue
            objects, excluded, source = pred
        cases.append(dict(id=sid, local=local, GT=refs[sid], source=identity(row),
            predicted_source=source, excluded_objects=excluded, objects={state_arm: objects},
            seed=sample_seed(benchmark['seed'], sid, benchmark['seed_mode'])))
    model = d.read(Path(plan['base_snapshot']) / 'transformer/config.json')
    protocol = dict(version='native_gt_region_matched_val923_v1', checkpoint=str(checkpoint),
        checkpoint_step=complete['step'], control_file=e.native.stat(checkpoint / 'control.safetensors'),
        control_rank=config['rank'], control_alpha=config['alpha'], control_scale=config['control_scale'],
        base_snapshot=plan['base_snapshot'], base_checkpoint=str(panorama),
        pano_file=e.native.stat(panorama / 'adapter_resume.safetensors'), pano_lora_scale=config['pano_scale'],
        height=plan['height'], width=2 * plan['height'], padding_columns=plan['padding_columns'],
        latent_channels=model['in_channels'] // 4, prompt=plan['instruction'], negative_prompt=' ',
        steps=28, text_cfg=4., chunk_size=1024, plan=plan, project_on_render=True, arms=[state_arm],
        validation_only=True, GT_RGB_input=False, GT_masks_input=False, scene_caption=False,
        source_arm=arm, requested_ids=requested, cases=cases)
    path = output / 'PROTOCOL.json'
    if path.exists():
        old = d.read(path)
        if {k:v for k,v in old.items() if k != 'cases'} != {k:v for k,v in protocol.items() if k != 'cases'}:
            raise ValueError('Existing protocol has different generation settings')
        current = {c['id']: c for c in cases}
        if any(current.get(c['id']) != c for c in old['cases']):
            raise ValueError('A previously scheduled input changed or disappeared')
    d.atomic_json(path, protocol)
    coverage = dict(requested=len(requested), ready=len(cases), missing_prediction_ids=missing)
    d.atomic_json(output / 'COVERAGE.json', coverage)
    print(dict(arm=arm, requested=len(requested), ready=len(cases), missing=len(missing),
        checkpoint_step=complete['step'], output=str(output)), flush=True)
    return protocol


def rendered_rows(output, protocol):
    arm = protocol['arms'][0]
    pending = {c['id'] for c, _ in e.pending(output, protocol)}
    return [dict(id=c['id'], image=str(output / 'generation' / c['id'] / (arm + '.png')),
        prompt=protocol['prompt'], seed=c['seed'], reference=c['GT'], local=c['local'])
        for c in protocol['cases'] if c['id'] not in pending]


def reuse_entity_caches(output, protocol, source):
    """Frozen VL features can be reused across control checkpoints."""
    available = {}
    for directory in sorted(source.glob('shard*')):
        previous = d.read(directory / 'PROTOCOL.json')
        keys = ('base_snapshot', 'prompt', 'source_arm')
        if any(previous[key] != protocol[key] for key in keys):
            raise ValueError('Entity cache source uses different frozen conditioning')
        for case in previous['cases']:
            sid = case['id']
            if sid in available:
                raise ValueError('Duplicate sample in entity cache source: ' + sid)
            available[sid] = (case, directory / 'inputs' / sid / 'predicted_state_entities.safetensors')
    reused = 0
    for case in protocol['cases']:
        sid = case['id']
        if sid not in available:
            continue
        previous_case, source_file = available[sid]
        if previous_case != case:
            raise ValueError('Entity cache source has different inputs: ' + sid)
        if source_file.is_file():
            destination = output / 'inputs' / sid / source_file.name
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.link(source_file, destination)
            reused += destination.samefile(source_file)
    print(dict(stage='reuse_prediction_entities', reused=reused, cases=len(protocol['cases'])), flush=True)


def publish(output, protocol):
    rows = rendered_rows(output, protocol)
    write_jsonl(output / 'manifest.jsonl', rows)
    result = dict(arm=protocol['arms'][0], images=len(rows), requested=len(protocol['requested_ids']),
        checkpoint=protocol['checkpoint'], manifest=str(output / 'manifest.jsonl'))
    d.atomic_json(output / 'PROGRESS.json', result)
    if result['images'] == result['requested']:
        d.atomic_json(output / 'COMPLETE.json', result)
    print(result, flush=True)


def merge(output, shards):
    requested = benchmark_ids()
    merged = {}
    settings = None
    for shard in range(shards):
        directory = output / f'shard{shard}'
        protocol = d.read(directory / 'PROTOCOL.json')
        if protocol['source_arm'] != 'predicted' or protocol['requested_ids'] != requested[shard::shards]:
            raise ValueError('Prediction shard differs from the validation schedule')
        current = {k: v for k, v in protocol.items() if k not in ('cases', 'requested_ids')}
        if settings is None:
            settings = current
        elif current != settings:
            raise ValueError('Prediction shards use different generation settings')
        merged.update((r['id'], r) for r in rendered_rows(directory, protocol))
    manifest = output / 'manifest_sharded.jsonl'
    write_jsonl(manifest, [merged[sid] for sid in requested if sid in merged])
    result = dict(images=len(merged), requested=len(requested), checkpoint=settings['checkpoint'],
        missing_ids=[sid for sid in requested if sid not in merged], manifest=str(manifest))
    d.atomic_json(output / 'SHARDED_PROGRESS.json', result)
    if result['images'] == result['requested']:
        d.atomic_json(output / 'SHARDED_COMPLETE.json', result)
    print(dict(images=result['images'], requested=result['requested'], manifest=str(manifest)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=ARMS)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    p.add_argument('--stage', choices=('run', 'prepare', 'cache', 'render', 'merge'), default='run')
    p.add_argument('--shards', type=int, choices=(2, 3), default=2)
    p.add_argument('--shard', type=int, help='Zero-based prediction shard index')
    p.add_argument('--load-once', action=argparse.BooleanOptionalAction, default=None,
        help='Cache the whole shard first, then use one render process (default for prediction shards)')
    p.add_argument('--reuse-entities-from', type=Path, help='Previous predicted benchmark directory containing shards')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int)
    args = p.parse_args()
    if args.arm != 'predicted' and (args.shard is not None or args.stage == 'merge' or args.shards != 2):
        p.error('Only the predicted arm supports sharding')
    if args.stage == 'merge' and args.shard is not None:
        p.error('Merge all shards without --shard')
    if args.shard is not None and not 0 <= args.shard < args.shards:
        p.error('--shard must be between 0 and --shards minus one')
    if args.shards == 3 and args.shard is None and args.stage != 'merge':
        p.error('--shards 3 requires --shard or --stage merge')
    if args.reuse_entities_from and (args.arm != 'predicted' or args.stage not in ('run', 'prepare')):
        p.error('--reuse-entities-from requires predicted run or prepare')
    torch.set_num_threads(4)
    output = args.output.resolve() / args.arm
    if args.shards == 3:
        output /= 'shards3'
    if args.stage == 'merge':
        merge(output, args.shards)
        return
    shard_args = []
    if args.shard is not None:
        output /= f'shard{args.shard}'
        shard_args = ['--shard', str(args.shard), '--shards', str(args.shards)]
    output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('cache', 'render'):
        protocol = d.read(output / 'PROTOCOL.json')
        protocol['cases'] = protocol['cases'][args.start:args.stop]
        if args.stage == 'cache':
            e.cache_entities(output, protocol)
        else:
            e.render(output, protocol)
        return
    with (output / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(args.arm, output, args.checkpoint.resolve(), args.shard, args.shards)
        if args.reuse_entities_from:
            reuse_entity_caches(output, protocol, args.reuse_entities_from)
        if args.stage == 'prepare':
            return
        total = len(protocol['cases'])
        if not total:
            publish(output, protocol)
            p.exit(1, 'No completed states are available for this shard. Check the completion jobs before resubmitting.\n')
        d.atomic_json(output / 'PROGRESS.json', dict(
            images=total-len(e.pending(output, protocol)), requested=len(protocol['requested_ids'])))
        start = 0
        first_batch = len(replay_ids()) if args.shard is None else 16
        load_once = args.load_once if args.load_once is not None else (
            args.arm == 'predicted' and args.shard is not None)
        batch_ends = [total] if load_once else [*range(first_batch, total, 128), total]
        for stop in batch_ends:
            batch = dict(protocol, cases=protocol['cases'][start:stop])
            if e.pending(output, batch):
                for stage in ('cache', 'render'):
                    subprocess.run([sys.executable, '-u', '-m', __spec__.name, args.arm,
                        '--output', str(args.output.resolve()), '--stage', stage,
                        '--start', str(start), '--stop', str(stop), *shard_args], check=True)
                publish(output, protocol)
            start = stop
        publish(output, protocol)


if __name__ == '__main__':
    main()
