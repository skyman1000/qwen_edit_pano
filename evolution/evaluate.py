"""Evaluate supplemental panorama metrics on the completed seven-method val923 registry."""

import argparse
import csv
import fcntl
import importlib.metadata
import json
from pathlib import Path
import sys
from types import ModuleType
from urllib.parse import urlparse

import numpy as np
from PIL import Image
import torch

from research.world_evaluation import adapter4400_val923 as benchmark
from . import dino_erp_benchmark as dino
from .dino_cube_benchmark import FACES
from .local_reference_metrics import project, rgb
from .metrics.supplemental import frechet, kid, omni_fid, prdc, psnr, seam_ds, ws_psnr

ROOT = benchmark.ROOT
OUT = ROOT / 'research/outputs/panorama_extra_val923_v1'
EXTRA_WEIGHTS = ROOT / 'benchmark_assets/weights/panorama_extra'
PREVIOUS = benchmark.OUT / 'parallel2/comparison_all_methods.csv'
METHODS = benchmark.METHODS
DEVICE_MODELS = ('paired', 'clip', 'dino', 'distribution', 'quality', 'perspective')
METRICS = {
    'paired': ['Local-PSNR', 'Local-MS-SSIM', 'Cube-PSNR', 'Cube-MS-SSIM',
               'Nonfront-PSNR', 'Nonfront-MS-SSIM', 'WS-PSNR-RGB', 'DS'],
    'clip': ['Local-CLIP-I', 'Cube-CLIP-I', 'Nonfront-CLIP-I', 'ERP-CLIP-I', 'CLIP-FID'],
    'dino': ['Local-DINO'],
    'distribution': ['KID', 'Precision', 'Recall', 'Density', 'Coverage', 'OmniFID',
                     'OmniFID-Survey-Pooling'],
    'quality': ['MUSIQ', 'CLIP-IQA'],
    'perspective': ['Perspective-QAquality', 'Perspective-QAaesthetic'],
}
LOWER = {'DS', 'KID', 'CLIP-FID', 'OmniFID', 'OmniFID-Survey-Pooling'}
PROTOCOL = {
    'paired': '512px RGB float; fixed project() camera and 6 directions; PSNR mean in dB, exact match 120 dB; TorchMetrics MS-SSIM RGB data_range=1 relu',
    'sphere_seam': '2048x1024 ERP, PIL Lanczos; WS-PSNR cos(latitude) RGB; DS eqs. 5–6, 3+3 columns, Scharr c=0.1, grayscale [0,1]',
    'clip': 'OpenAI CLIP ViT-B/16, fp32, full ERP to 224x224 bicubic with no crop; image cosine unclamped; Fréchet on raw projected embeddings',
    'dino': 'DINOv2 ViT-B/14 CLS cosine, front 90-degree camera and original Local, both 518x518',
    'distribution': 'pytorch-fid InceptionV3 pool3; ERP native images, cube faces 512; full-set unbiased cubic KID; PRDC k=5; three-group OmniFID plus survey pooling',
    'quality': 'pyiqa MUSIQ-KonIQ and CLIPIQA RN50 five prompt pairs; full ERP 1024x512 Lanczos',
    'perspective': 'Q-Align quality and aesthetic modes; 6 fixed 90-degree 512px views, equal mean; one model per job',
    'aliases': {'IS': 'Places365-IS', 'CLIP-T': 'CLIPScore-ERP-B16',
                'QAquality': 'QAquality', 'BRISQUE': 'BRISQUE'},
}

def prior_plan():
    """Use frozen image identities, independent of subsequent edits to old evaluators."""
    plan = benchmark.data.read(benchmark.OUT / 'plan.json')
    status = benchmark.data.read(PREVIOUS.with_name('EVALUATION_COMPLETE.json'))
    ids = plan['ids']
    if len(ids) != 923 or len(set(ids)) != 923 or status['samples_per_method'] != 923:
        raise ValueError('Expected the fixed 923 paired inputs')
    if not status['complete'] or status['methods'] != METHODS:
        raise ValueError('Previous seven-method comparison is incomplete')
    for name in ['reference', *METHODS]:
        if set(plan['images'][name]) != set(ids):
            raise ValueError(f'Image registry mismatch: {name}')
    for path, info in plan['input_stats'].items():
        st = Path(path).stat()
        if (st.st_size, st.st_mtime_ns) != (info['bytes'], info['mtime_ns']):
            raise ValueError(f'Benchmark input changed: {path}')
    plan['images']['local'] = {sid: plan['sources']['finetuned'][sid]['local'] for sid in ids}
    return plan


def freeze_stage(out, stage, ids, checkpoints, device):
    filename = out / stage / 'protocol.json'
    package = Path(__file__).resolve().parent
    code_files = [package / 'evaluate.py', package / 'metrics/supplemental.py',
                  package / 'local_reference_metrics.py', package / 'dino_cube_benchmark.py']
    code_files.extend(package / name for name in {
        'clip': ('metrics/clip_score.py', 'common.py'),
        'dino': ('dino_erp_benchmark.py',),
        'perspective': ('metrics/qalign_local.py',),
    }.get(stage, ()))
    record = dict(protocol=PROTOCOL, ids=ids, package_versions={
        name: importlib.metadata.version(name)
        for name in ('torch', 'torchmetrics', 'torchvision', 'numpy', 'scipy', 'Pillow',
                     'transformers', 'pyiqa', 'pytorch-fid', 'py360convert')
    }, checkpoints=checkpoints, registry=benchmark.data.sha(benchmark.OUT / 'plan.json'),
        code={str(path): benchmark.data.sha(path) for path in code_files},
        device_type=torch.device(device).type)
    if filename.exists():
        if benchmark.data.read(filename) != record:
            raise ValueError(f'Metric protocol changed: {filename}. Use a new --output.')
    else:
        benchmark.save(filename, record)


def paths_for_models():
    from pytorch_fid.inception import FID_WEIGHTS_URL
    from pyiqa.archs.clip_model import _MODELS
    from pyiqa.archs.musiq_arch import default_model_urls
    from .clip_score_val923 import MODEL as clip_path
    from qwen_edit_pano.benchmark import evaluation_options

    opts = evaluation_options()
    qalign = Path(opts[opts.index('--qalign-model-path') + 1])
    hub = Path(torch.hub.get_dir())
    musiq_url, clipiqa_url = default_model_urls['koniq10k'], _MODELS['RN50']
    return {
        'inception': hub / 'checkpoints' / Path(urlparse(FID_WEIGHTS_URL).path).name,
        'clip': clip_path, 'dino': dino.MODEL_DIR, 'qalign': qalign,
        'musiq': EXTRA_WEIGHTS / Path(urlparse(musiq_url).path).name,
        'clipiqa': EXTRA_WEIGHTS / 'RN50.pt',
    }, {'musiq': musiq_url, 'clipiqa': clipiqa_url}


def prepare_weights(paths, urls):
    for key, url in urls.items():
        path = paths[key]
        if path.is_file():
            print(f'Present: {path}', flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        hash_prefix = Path(urlparse(url).path).parent.name if key == 'clipiqa' else 'e95806b9'
        torch.hub.download_url_to_file(url, str(path), hash_prefix=hash_prefix)


def model_receipts(stage, paths):
    keys = {'paired': [], 'clip': ['clip'], 'dino': ['dino'], 'distribution': ['inception'],
            'quality': ['musiq', 'clipiqa'], 'perspective': ['qalign']}[stage]
    receipts = {}
    for key in keys:
        path = paths[key]
        if not path.exists():
            raise FileNotFoundError(f'{key} weights missing: {path}. Run the weights stage before evaluation.')
        files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
        receipts[key] = {str(item): [item.stat().st_size, item.stat().st_mtime_ns] for item in files}
    return receipts


def tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))).to(device)


def panels(image, size):
    return [project(image, size, yaw, pitch) for _, yaw, pitch in FACES]


def resize(image, size):
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255


def rgb_square(array, side=224):
    image = Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))
    return image.resize((side, side), Image.Resampling.BICUBIC)


def reference_images(plan, sid, method):
    paths = plan['images']
    return rgb(paths[method][sid]), rgb(paths['reference'][sid]), rgb(paths['local'][sid])


def paired_scores(images, device):
    from torchmetrics.functional.image import multiscale_structural_similarity_index_measure

    generated, reference, local = images
    faces = panels(generated, 512)
    paired = panels(reference, 512)
    local = np.asarray(local.resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    a, b = tensor(faces + [faces[0]], device), tensor(paired + [local], device)
    snr = psnr((a - b).square().mean(dim=(1, 2, 3)).cpu().numpy())
    ssim = multiscale_structural_similarity_index_measure(
        a, b, data_range=1.0, normalize='relu', reduction='none').cpu().numpy()
    gen_rgb = resize(generated, (2048, 1024))
    real_rgb = resize(reference, (2048, 1024))
    return dict(zip(METRICS['paired'], map(float, (
        snr[-1], ssim[-1], snr[:6].mean(), ssim[:6].mean(), snr[1:6].mean(),
        ssim[1:6].mean(), ws_psnr(real_rgb, gen_rgb), seam_ds(gen_rgb)
    ))))


def write_features(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def feature_chunks(out, stage, ids, sources, extractor, batch_size):
    """Extract one resident model, writing ordered batches for safe resume."""
    for method, paths in sources.items():
        for start in range(0, len(ids), batch_size):
            subset = ids[start:start + batch_size]
            path = out / stage / 'features' / method / f'{start:04d}.npz'
            if path.exists():
                continue
            arrays = extractor([paths[sid] for sid in subset], method)
            if any(len(values) != len(subset) or not np.isfinite(values).all() for values in arrays.values()):
                raise ValueError(f'Invalid features: {stage}/{method}/{start}')
            write_features(path, {'ids': np.asarray(subset), **arrays})
            if start % (batch_size * 25) == 0:
                print(f'{stage} {method}: {start + len(subset)}/{len(ids)}', flush=True)


def load_features(out, stage, method, ids):
    order, arrays = [], {}
    for path in sorted((out / stage / 'features' / method).glob('*.npz')):
        with np.load(path, allow_pickle=False) as shard:
            order.extend(shard['ids'].tolist())
            for key in shard.files:
                if key != 'ids':
                    arrays.setdefault(key, []).append(shard[key])
    if order != ids:
        raise ValueError(f'Missing or unordered feature cache: {stage}/{method}')
    return {key: np.concatenate(values) for key, values in arrays.items()}


def scoped_sources(plan, methods, references=()):
    return {method: plan['images'][method] for method in [*references, *methods]}


def save_rows(out, stage, method, ids, rows, sets=None):
    if len(rows) != len(ids):
        raise ValueError(f'Wrong per-image score count: {stage}/{method}')
    benchmark.jsonl(out / stage / method / 'per_sample.jsonl',
                    [dict(id=sid, scores=record) for sid, record in zip(ids, rows)])
    scores = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]} if rows else {}
    scores.update(sets or {})
    if set(scores) != set(METRICS[stage]) or not np.isfinite(list(scores.values())).all():
        raise ValueError(f'Incomplete stage summary: {stage}/{method}')
    benchmark.save(out / stage / method / 'summary.json', dict(ids=ids, scores=scores))


def stage_clip(out, plan, ids, methods, paths, device):
    from .metrics.clip_score import local_clip_factory

    model, processor = local_clip_factory(paths['clip'])()
    model = model.eval().to(device).float()

    def extract(files, method):
        packed = []
        for file in files:
            image = rgb(file)
            erp = image.resize((224, 224), Image.Resampling.BICUBIC)
            packed.extend([erp] if method == 'local' else
                          [erp, *[rgb_square(face) for face in panels(image, 512)]])
        pixels = processor(images=packed, do_resize=False, do_center_crop=False,
                           return_tensors='pt')['pixel_values'].to(device)
        values = model.get_image_features(pixel_values=pixels).float().cpu().numpy()
        return {'vectors': values.reshape(len(files), -1, values.shape[-1])}

    feature_chunks(out, 'clip', ids, scoped_sources(plan, methods, ('local', 'reference')), extract, 4)
    local = load_features(out, 'clip', 'local', ids)['vectors'][:, 0]
    real = load_features(out, 'clip', 'reference', ids)['vectors']
    for method in methods:
        generated = load_features(out, 'clip', method, ids)['vectors']
        scores = cosine(generated, real)
        values = zip(cosine(generated[:, 1], local), scores[:, 1:].mean(1),
                     scores[:, 2:].mean(1), scores[:, 0])
        rows = [dict(zip(METRICS['clip'][:-1], map(float, values_i))) for values_i in values]
        save_rows(out, 'clip', method, ids, rows, {'CLIP-FID': frechet(real[:, 0], generated[:, 0])})


def cosine(a, b):
    nn = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if (nn <= 0).any():
        raise ValueError('Zero norm feature')
    return np.clip((a * b).sum(-1) / nn, -1, 1)


def stage_dino(out, plan, ids, methods, paths, device):
    from transformers import AutoModel

    dino.model_record(paths['dino'])
    model = AutoModel.from_pretrained(paths['dino'], local_files_only=True, attn_implementation='sdpa').eval().to(device)

    def extract(files, method):
        arrays = []
        for file in files:
            image = rgb(file)
            pixels = resize(image, (518, 518)) if method == 'local' else project(image, 518)
            arrays.append((pixels - dino.MEAN) / dino.STD)
        return {'vectors': dino.normalized_features(model, tensor(arrays, device), device)}

    feature_chunks(out, 'dino', ids, scoped_sources(plan, methods, ('local',)), extract, 4)
    local = load_features(out, 'dino', 'local', ids)['vectors']
    for method in methods:
        scores = cosine(load_features(out, 'dino', method, ids)['vectors'], local)
        save_rows(out, 'dino', method, ids, [{'Local-DINO': float(score)} for score in scores])


def stage_distribution(out, plan, ids, methods, _paths, device):
    from pytorch_fid.inception import InceptionV3

    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(device)

    def extract(files, _method):
        import torch.nn.functional as F

        erp, faces = [], []
        for file in files:
            image = rgb(file)
            native = tensor([np.asarray(image, dtype=np.float32) / 255], device)
            erp.append(F.interpolate(native, size=(299, 299), mode='bilinear', align_corners=False))
            # Match the quantized RGB cubemap input of the existing Inception FID.
            faces.extend(np.rint(face * 255) / 255 for face in panels(image, 512))
        features_erp = model(torch.cat(erp))[0].flatten(1).cpu().numpy()
        features_faces = [model(batch)[0].flatten(1).cpu().numpy()
                          for batch in tensor(faces, device).split(12)]
        return {'erp': features_erp, 'faces': np.concatenate(features_faces).reshape(len(files), 6, 2048)}

    feature_chunks(out, 'distribution', ids, scoped_sources(plan, methods, ('reference',)), extract, 4)
    real = load_features(out, 'distribution', 'reference', ids)
    for method in methods:
        generated = load_features(out, 'distribution', method, ids)
        metrics = dict(KID=kid(real['erp'], generated['erp']),
                       **prdc(real['erp'], generated['erp']),
                       **omni_fid(real['faces'], generated['faces']))
        benchmark.save(out / 'distribution' / method / 'summary.json', dict(ids=ids, scores=metrics))


def per_image_stage(out, stage, plan, ids, methods, score):
    for method in methods:
        rows = []
        for i, sid in enumerate(ids, 1):
            path = out / stage / method / 'records' / f'{sid}.json'
            if path.exists():
                row = benchmark.data.read(path)
            else:
                row = score(plan, sid, method)
                if set(row) != set(METRICS[stage]) or not np.isfinite(list(row.values())).all():
                    raise ValueError(f'Invalid {stage} scores for {method}/{sid}: {row}')
                benchmark.save(path, row)
            rows.append(row)
            if i == len(ids) or i % 50 == 0:
                print(f'{stage} {method}: {i}/{len(ids)}', flush=True)
        save_rows(out, stage, method, ids, rows)


def stage_quality(out, plan, ids, methods, paths, device):
    import pyiqa
    try:
        import clip
    except ModuleNotFoundError as error:
        if error.name != 'pkg_resources':
            raise
        # OpenAI CLIP only uses pkg_resources to access packaging.version.
        # Recent setuptools releases no longer ship pkg_resources.
        import packaging.version
        shim = ModuleType('pkg_resources')
        shim.packaging = packaging
        sys.modules['pkg_resources'] = shim
        try:
            import clip
        finally:
            del sys.modules['pkg_resources']
    from pyiqa.archs import clipiqa_arch

    musiq = pyiqa.create_metric('musiq', pretrained_model_path=str(paths['musiq']), device=device).eval()
    # The PyIQA CLIP-IQA constructor takes a backbone name. Its model loader
    # also accepts a file; scope that substitution to this metric creation.
    backbone_loader = clipiqa_arch.load
    clipiqa_arch.load = lambda _name, *args, **kwargs: backbone_loader(str(paths['clipiqa']), *args, **kwargs)
    try:
        clipiqa = pyiqa.create_metric('clipiqa', device=device).eval()
    finally:
        clipiqa_arch.load = backbone_loader

    def score(plan, sid, method):
        image = tensor([resize(rgb(plan['images'][method][sid]), (1024, 512))], device)
        return {'MUSIQ': float(musiq(image).item()), 'CLIP-IQA': float(clipiqa(image).item())}

    per_image_stage(out, 'quality', plan, ids, methods, score)


def stage_perspective(out, plan, ids, methods, paths, device):
    from .metrics.qalign_local import create_local_metric

    model = create_local_metric(paths['qalign'], device)

    def score(plan, sid, method):
        views = tensor(panels(rgb(plan['images'][method][sid]), 512), device)
        return {f'Perspective-QA{task}': float(np.mean([
            model(face.unsqueeze(0), task_=task).item() for face in views
        ])) for task in ('quality', 'aesthetic')}

    per_image_stage(out, 'perspective', plan, ids, methods, score)


def merge(out, ids, methods):
    out.mkdir(parents=True, exist_ok=True)
    with PREVIOUS.open() as stream:
        old_rows = list(csv.DictReader(stream))
    scores = {name: {} for stage in METRICS.values() for name in stage}
    for stage, metrics in METRICS.items():
        for method in methods:
            path = out / stage / method / 'summary.json'
            if path.exists():
                record = benchmark.data.read(path)
                if record['ids'] != ids or set(record['scores']) != set(metrics):
                    raise ValueError(f'Mixed samples or metrics: {path}')
                for metric in metrics:
                    scores[metric][method] = record['scores'][metric]
    # Historical values are set means for 923; never copy them into small pilots.
    previous = old_rows if len(ids) == 923 else []
    rows = [{k: r[k] for k in ['metric', 'direction', 'samples', *methods]} for r in previous]
    rows.extend(dict(metric=name, direction='lower' if name in LOWER else 'higher', samples=len(ids),
                     **{m: values.get(m) for m in methods}) for name, values in scores.items())
    target = out / 'comparison_extended.csv'
    tmp = target.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)
    missing = {name: [m for m in methods if m not in values] for name, values in scores.items()
               if set(values) != set(methods)}
    benchmark.save(out / 'EVALUATION_COMPLETE.json', dict(complete=not missing, samples=len(ids),
        previous_metrics=len(previous), new_metrics=len(scores), total_metrics=len(rows),
        methods=methods, missing=missing, aliases=PROTOCOL['aliases']))
    print(f'{target} | {len(missing)} supplemental metric rows with missing results', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'weights', *DEVICE_MODELS, 'merge', 'all'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--limit', type=int, default=0, help='Use first N IDs, in a separate pilot directory')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not 0 <= args.limit <= 923 or len(set(args.methods)) != len(args.methods):
        parser.error('Invalid sample limit or duplicate methods')
    paths, urls = paths_for_models()
    if args.stage == 'weights':
        prepare_weights(paths, urls)
        return
    plan = prior_plan()
    ids = plan['ids'][:args.limit or None]
    out = args.output if not args.limit else args.output.with_name(f'{args.output.name}_pilot{args.limit}')
    if args.stage == 'preflight':
        print(json.dumps(dict(samples=len(ids), methods=args.methods, new_metrics=METRICS,
              protocol=PROTOCOL, weights={k: dict(path=str(p), present=p.exists()) for k,p in paths.items()}),
              indent=2))
        return
    if args.stage == 'merge':
        merge(out, ids, args.methods)
        return
    stages = DEVICE_MODELS if args.stage == 'all' else (args.stage,)
    if 'distribution' in stages and len(ids) < 6:
        parser.error('Use at least six IDs for distribution pilot (PRDC k=5)')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        with (out / f'.{stage}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            freeze_stage(out, stage, ids, model_receipts(stage, paths), args.device)
            with torch.inference_mode():
                if stage == 'paired':
                    per_image_stage(out, stage, plan, ids, args.methods,
                                    lambda p, sid, m: paired_scores(reference_images(p, sid, m), args.device))
                else:
                    globals()[f'stage_{stage}'](out, plan, ids, args.methods, paths, args.device)
    if args.stage == 'all':
        merge(out, ids, args.methods)


if __name__ == '__main__':
    main()
