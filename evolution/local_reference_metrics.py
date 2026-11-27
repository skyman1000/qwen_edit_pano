"""Reference metrics on existing val168 images. Never loads a generator.

Local compares a fixed perspective reprojection with the actual input RGB.
Optional cubemap compares six fixed faces with aligned GT (appearance, not 3D).
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'qwen_edit_pano/outputs/oracle_epoch015_scale05_indoor6_step000750_fourier_v1/native_vs_gt_val168_v1'
sys.path.insert(0, str(ROOT / 'benchmark_assets/PanFusion/external'))
import py360convert


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def project(image, size, yaw=0, pitch=0):
    # Same fixed 90-degree camera as qwen_edit_pano.pair_alignment.front.
    x = py360convert.e2p(np.asarray(image, dtype=np.float32), (90, 90),
                        yaw, pitch, (size, size), mode='bilinear')
    return np.clip(x / 255., 0, 1).astype(np.float32)


def rgb(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', type=Path, default=DEFAULT)
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--cubemap', action='store_true', help='Also score six fixed faces against paired GT')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--preflight', action='store_true', help='CPU validation/projection previews; no metric weights')
    p.add_argument('--limit', type=int, default=0, help='Use a separate output for a small pilot')
    args = p.parse_args()
    if args.size < 64 or args.limit < 0:
        p.error('size must be >=64 and limit >=0')
    benchmark = args.benchmark.resolve()
    complete = json.loads((benchmark / 'GENERATION_COMPLETE.json').read_text())
    ids = json.loads((benchmark / 'plan.json').read_text())['ids']
    source = complete['sources']
    if any(set(source[a]) != set(ids) for a in ('native', 'correct')):
        raise ValueError('A/B IDs do not match the completed benchmark')
    if args.limit:
        ids = ids[:args.limit]
    suffix = f'paired_metrics_{args.size}' + ('_cube' if args.cubemap else '_local')
    if args.limit:
        suffix += f'_pilot{args.limit}'
    out = benchmark / suffix
    out.mkdir(exist_ok=True)
    hashes = {}
    for sid in ids:
        pair = source['native'][sid], source['correct'][sid]
        for row in pair:
            for k in ('image', 'local', 'gt'):
                path = row[k]
                if path not in hashes:
                    hashes[path] = digest(path)
            if rgb(row['image']).size != (2048, 1024):
                raise ValueError(f'Unexpected ERP resolution: {row["image"]}')
        for k in ('local', 'gt'):
            if hashes[pair[0][k]] != hashes[pair[1][k]]:
                raise ValueError(f'A/B {k} mismatch: {sid}')
    protocol = dict(version=1, size=args.size, ids=ids, image_hashes=hashes,
                    code_sha256=digest(__file__),
                    metrics=['pyiqa:lpips(alex,v0.1)', 'pyiqa:ssimc(RGB,no-downsample)', 'pyiqa:dists'],
                    regions=['local'] + (['cubemap'] if args.cubemap else []),
                    input_range='RGB float32 [0,1]; no autocast',
                    projection='py360convert e2p, FOV90x90, bilinear; local yaw0 pitch0; no alignment search',
                    local_reference='Actual Local RGB, PIL bicubic resize; gt_projection is calibration, not a model',
                    cube_reference='Aligned GT ERP; six face arithmetic mean, not sphere-area weighting',
                    packages={k: importlib.metadata.version(k) for k in ('torch', 'torchvision', 'pyiqa', 'numpy', 'Pillow')})
    path = out / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Existing protocol changed; choose a new output/version before resuming')
    path.write_text(json.dumps(protocol, indent=2))
    # Preview includes the exact input and projections, avoiding any visual registration.
    tiles = []
    for sid in ids[:3]:
        s = source['native'][sid]
        tiles.append(np.asarray(rgb(s['local']).resize((args.size, args.size), Image.Resampling.BICUBIC)))
        for image in (s['gt'], s['image'], source['correct'][sid]['image']):
            tiles.append((project(rgb(image), args.size) * 255).round().astype(np.uint8))
    preview = np.concatenate([np.concatenate(tiles[i:i+4], axis=1) for i in range(0, len(tiles), 4)], axis=0)
    Image.fromarray(preview).save(out / 'projection_preview.jpg')
    print(dict(samples=len(ids), output=str(out), preview_columns=['Local', 'GT projection', 'A projection', 'B projection']), flush=True)
    if args.preflight:
        return
    import torch
    import pyiqa
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; run inside your GPU allocation')
    metrics = {k: pyiqa.create_metric(name, device=device).eval() for k, name in
               [('lpips', 'lpips'), ('ssim', 'ssimc'), ('dists', 'dists')]}
    def score(x, ref):
        def tensor(a):
            return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).unsqueeze(0).to(device)
        x, ref = tensor(x), tensor(ref)
        with torch.inference_mode():
            result = {k: float(m(x, ref).item()) for k, m in metrics.items()}
        if not all(math.isfinite(v) for v in result.values()):
            raise ValueError(f'Non-finite metric: {result}')
        return result
    cache = out / 'per_sample.jsonl'
    results = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            row = json.loads(line)
            results[(row['id'], row['arm'], row['region'])] = row
    faces = [('front', 0, 0), ('right', 90, 0), ('back', 180, 0), ('left', -90, 0), ('up', 0, 90), ('down', 0, -90)]
    with cache.open('a') as handle:
        for i, sid in enumerate(ids):
            s = source['native'][sid]
            local = np.asarray(rgb(s['local']).resize((args.size, args.size), Image.Resampling.BICUBIC), dtype=np.float32) / 255
            gt = rgb(s['gt'])
            for arm in ('gt_projection', 'native', 'correct'):
                image = gt if arm == 'gt_projection' else rgb(source[arm][sid]['image'])
                for region in protocol['regions']:
                    if region == 'cubemap' and arm == 'gt_projection':
                        continue
                    key = sid, arm, region
                    if key in results:
                        continue
                    if region == 'local':
                        values = score(project(image, args.size), local)
                        detail = {}
                    else:
                        detail = {name: score(project(image, args.size, yaw, pitch), project(gt, args.size, yaw, pitch))
                                  for name, yaw, pitch in faces}
                        values = {m: float(np.mean([v[m] for v in detail.values()])) for m in metrics}
                    row = dict(id=sid, house=sid.split('_')[0], arm=arm, region=region, **values, faces=detail)
                    handle.write(json.dumps(row) + '\n')
                    handle.flush()
                    results[key] = row
            print(f'{i+1}/{len(ids)} {sid}', flush=True)
    per_sample = [dict((k,v) for k,v in r.items() if k != 'faces') for r in results.values()]
    save_csv(out / 'per_sample.csv', per_sample)
    summary = []
    for region in protocol['regions']:
        for arm in ('native', 'correct', 'gt_projection'):
            rows = [r for r in per_sample if r['arm'] == arm and r['region'] == region]
            if not rows:
                continue
            summary.append(dict(region=region, arm=arm, n=len(rows), **{m: float(np.mean([r[m] for r in rows])) for m in metrics}))
    save_csv(out / 'summary.csv', summary)
    (out / 'summary.json').write_text(json.dumps(dict(complete=True, protocol=protocol, results=summary), indent=2))
    lines = ['| Region | Arm | n | LPIPS ↓ | SSIM RGB ↑ | DISTS ↓ |', '|---|---|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['region']} | {r['arm']} | {r['n']} | {r['lpips']:.4f} | {r['ssim']:.4f} | {r['dists']:.4f} |")
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
