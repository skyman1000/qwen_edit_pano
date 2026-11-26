"""Publish a local browse-and-select gallery for every matched validation view."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import quote

from PIL import Image

from build_val923_state_meeting import BENCHMARK, GENERATION, OUT, STATES, checked_case, read, rows


def relative_file(path, output):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return quote(os.path.relpath(path, output), safe='/')


def publish(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    index = read(BENCHMARK / 'plan.json')
    ids = index['ids']
    required = set(ids)
    results = {row['scene']: row for row in read(STATES / 'results.json')['records'] if row.get('world_exported')}
    generated = rows(GENERATION / 'manifest_sharded.jsonl')
    references = rows(BENCHMARK / 'manifests/reference.jsonl')
    baselines = read(BENCHMARK / 'GENERATION_COMPLETE.json')['sources']
    baseline_plan = read(Path(index['baseline_run']) / 'plan.json')
    protocols = {}
    for shard in range(3):
        config = read(GENERATION / f'shard{shard}/PROTOCOL.json')
        protocols.update((case['id'], (config, case)) for case in config['cases'])
    if len(required) != 923 or any(set(arm) != required for arm in
            (results, generated, references, protocols, *baselines.values())):
        raise ValueError('Expected the same complete 923-view set for every method')

    data = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='val923_gallery_', dir=output.parent) as temp:
        staging = Path(temp) / 'gallery'
        thumbnails = staging / 'thumbnails'
        thumbnails.mkdir(parents=True)
        for number, sid in enumerate(ids, 1):
            record = results[sid]
            case = checked_case(record, generated[sid], references[sid]['image'],
                                baselines['finetuned'][sid], protocols, baseline_plan)
            # Paths are relative to the final gallery, so the page works from the same
            # workspace in a browser without a server or copying full-resolution outputs.
            images = {key: relative_file(case[key], output) for key in ('local', 'predicted', 'baseline', 'reference')}
            for key in ('native', 'gt_state'):
                entry = baselines[key][sid]
                if Path(entry['image']).parent.name != sid or Path(entry['gt']).parent.name != sid:
                    raise ValueError(f'Unexpected {key} image identity for {sid}')
                images[key] = relative_file(entry['image'], output)
            with Image.open(case['local']) as image:
                image.thumbnail((136, 136), getattr(Image, 'Resampling', Image).LANCZOS)
                image.convert('RGB').save(thumbnails / f'{sid}.jpg', quality=83)
            with Image.open(case['predicted']) as image:
                if image.size != (2048, 1024):
                    raise ValueError(f'Unexpected generated ERP size for {sid}')
                image.thumbnail((360, 180), getattr(Image, 'Resampling', Image).LANCZOS)
                image.convert('RGB').save(thumbnails / f'{sid}_predicted.jpg', quality=83)
            data.append(dict(
                id=sid, number=number, building=sid.split('_', 1)[0], images=images,
                state=relative_file(case['state'], output),
                generation=relative_file(case['predicted_metadata'], output),
                thumbnail=f'thumbnails/{sid}.jpg', generated_thumbnail=f'thumbnails/{sid}_predicted.jpg', boxes=[
                    [o['name'], o['observed'], *o['center_local_m'], *o['size_aabb_local_m']]
                    for o in case['objects']
                ],
                observed=record['observed'], inferred=record['new'], excluded=len(case['excluded']),
                directions=record['actual_offscreen_centers_by_region'],
                gap=record['status'] == 'complete_with_layout_gaps'))
            if number % 100 == 0:
                print(f'{number}/{len(ids)} matched views checked', flush=True)
        inventory = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
        (staging / 'cases.js').write_text('const CASES = ' + inventory + ';\n', encoding='utf-8')
        template = Path(__file__).parent
        copyfile(template / 'val923_state_gallery.html', staging / 'index.html')
        copyfile(template / 'val923_state_gallery.js', staging / 'gallery.js')
        staging.rename(output)
    print(output / 'index.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT / 'meeting_val923_gallery_20261122')
    publish(parser.parse_args().output)
