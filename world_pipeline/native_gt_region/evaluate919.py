"""Evaluate the shared 919 validation IDs with the existing project metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from PIL import Image, ImageChops

from qwen_edit_pano.benchmark import EVAL_PY, evaluation_options
from qwen_edit_pano.common import ROOT, atomic_json, read_jsonl, write_jsonl
from .benchmark923 import BENCHMARK, OUTPUT
from .data import read

RENDERS = OUTPUT / 'predicted/shards3'
OUT = OUTPUT / 'evaluation_common919_v1'
ARMS = ('finetuned', 'predicted_state')


def rows_by_id(path):
    rows = read_jsonl(path)
    result = {row['id']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate image ID in ' + str(path))
    return result


def verify_images(item):
    sid, pred, baseline = item
    if Path(pred['reference']).resolve() != Path(baseline['gt']).resolve():
        raise ValueError('Aligned GT mismatch: ' + sid)
    with Image.open(pred['local']) as a, Image.open(baseline['local']) as b:
        if a.size != b.size or ImageChops.difference(a.convert('RGB'), b.convert('RGB')).getbbox():
            raise ValueError('Local pixel mismatch: ' + sid)
    for name in (pred['image'], baseline['image'], baseline['gt']):
        with Image.open(name) as im:
            if im.size != (2048, 1024):
                raise ValueError('Expected full 2:1 ERP: ' + name)
            im.verify()


def prepare(output):
    coverage = read(RENDERS / 'SHARDED_PROGRESS.json')
    pred = rows_by_id(RENDERS / 'manifest_sharded.jsonl')
    base = rows_by_id(BENCHMARK / 'manifests/finetuned.jsonl')
    baseline_sources = read(BENCHMARK / 'GENERATION_COMPLETE.json')['sources']['finetuned']
    ids = [sid for sid in read(BENCHMARK / 'plan.json')['ids'] if sid in pred]
    if (len(ids) != len(pred) or len(ids) != coverage['images'] or len(ids) != 919
            or set(base) - set(ids) != set(coverage['missing_ids'])):
        raise ValueError('Expected all 919 renders with an available predicted state')
    for sid in ids:
        if any(pred[sid][key] != base[sid][key] for key in ('seed', 'prompt')):
            raise ValueError('Seed or prompt mismatch: ' + sid)
        if base[sid]['image'] != baseline_sources[sid]['image']:
            raise ValueError('Baseline manifest and completed image inventory differ: ' + sid)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(verify_images, ((sid, pred[sid], baseline_sources[sid]) for sid in ids)):
            pass

    output.mkdir(parents=True, exist_ok=True)
    manifests = output / 'manifests'
    manifests.mkdir(exist_ok=True)
    reference = [dict(id=sid, image=baseline_sources[sid]['gt']) for sid in ids]
    sources = dict(finetuned={sid: baseline_sources[sid] for sid in ids},
        predicted_state={sid: dict(image=pred[sid]['image'], gt=baseline_sources[sid]['gt'],
            local=baseline_sources[sid]['local']) for sid in ids})
    plan = dict(ids=ids, samples=len(ids), houses=sorted({sid.split('_', 1)[0] for sid in ids}),
        arms=list(ARMS), checkpoint=coverage['checkpoint'], missing_prediction_ids=coverage['missing_ids'])
    plan_file = output / 'plan.json'
    if plan_file.is_file() and read(plan_file) != plan:
        raise ValueError('The matched evaluation plan changed')
    atomic_json(plan_file, plan)
    write_jsonl(manifests / 'reference.jsonl', reference)
    for arm, rows in (('finetuned', base), ('predicted_state', pred)):
        write_jsonl(manifests / (arm + '.jsonl'),
            [{key: rows[sid][key] for key in ('id', 'image', 'seed', 'prompt')} for sid in ids])
    atomic_json(output / 'GENERATION_COMPLETE.json', dict(samples=len(ids), arms=list(ARMS), sources=sources))

    # Preserve the historical per-image metrics by taking the same subset.
    target = output / 'paired_metrics_512_cube/finetuned/per_sample.jsonl'
    old = BENCHMARK / 'paired_metrics_512_cube/finetuned/per_sample.jsonl'
    if not target.is_file():
        rows = [row for row in read_jsonl(old) if row['id'] in pred]
        if {(row['id'], row['arm'], row['region']) for row in rows} != {
                (sid, 'finetuned', region) for sid in ids for region in ('local_diagnostic', 'cubemap')
                } or len(rows) != 2 * len(ids):
            raise ValueError('Missing or duplicate paired baseline records')
        target.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(target, rows)
    print(dict(ready=True, matched=len(ids), reused_baseline_pairs=2*len(ids), output=str(output)), flush=True)


def global_metrics(output, arm, dry):
    opts = evaluation_options()
    opts[opts.index('--reference-manifest') + 1] = str(output / 'manifests/reference.jsonl')
    opts[opts.index('--reference-label') + 1] = '919 shared polished validation ERPs; 11 buildings; four incomplete observations excluded'
    target = output / ('global_preflight' if dry else 'global') / arm
    subprocess.run([str(EVAL_PY), '-u', '-m', 'evaluation.evaluate',
        '--generated-manifest', str(output / 'manifests' / (arm + '.jsonl')),
        '--output', str(target), *opts, '--dry-run' if dry else '--resume'], cwd=ROOT/'DiT360', check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'paired', 'global', 'all'))
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--device', default='cuda:0', help='Device for paired metrics')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    output = args.output.resolve()
    if args.stage == 'prepare':
        prepare(output)
        return
    if not (output / 'GENERATION_COMPLETE.json').is_file():
        p.error('Run prepare before evaluation')
    arms = (args.arm,) if args.arm else ARMS
    if args.stage in ('paired', 'all'):
        for arm in arms:
            subprocess.run([str(EVAL_PY), '-u', '-m', 'qwen_edit_pano.benchmark_reference_metrics',
                '--benchmark', str(output), '--arm', arm, '--device', args.device,
                *(['--preflight'] if args.dry_run else [])], cwd=ROOT, check=True)
    if args.stage in ('global', 'all'):
        for arm in arms:
            global_metrics(output, arm, args.dry_run)


if __name__ == '__main__':
    main()
