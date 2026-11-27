"""Independent CPU audit; existing benchmark images and scores are read-only.

Run with DiT360/.venv/bin/python -m research.world_evaluation.verify_reference_metrics.
Original author sources/linear calibration weights must already be in official_sources.
No package installation, model download or CUDA execution is performed here.
"""
import argparse
import ast
import csv
import importlib.metadata
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.metrics import structural_similarity

from .local_reference_metrics import ROOT, project, rgb, py360convert

ARMS = ('native', 'finetuned', 'gt_state')
METRICS = ('lpips', 'ssim', 'dists')
FACES = [('front', 0, 0), ('right', 90, 0), ('back', 180, 0),
         ('left', -90, 0), ('up', 0, 90), ('down', 0, -90)]
DEFAULT = ROOT / 'qwen_edit_pano/outputs/native_pano_gt_A10000_val923_v1'
OUT = ROOT / 'research/audits/metric_verification_2026-10-27'


def independent_ssim(a, b, *, quantize=False, clip_negative_cs=False):
    """Wang SSIM formula: Gaussian11/sigma1.5, population cov, valid, RGB mean.

    Float projected pixels are retained by default. Options reproduce the two
    additional operations in pyiqa 0.1.15's historical SSIMc implementation.
    """
    if a.shape != b.shape or a.ndim != 3 or min(a.shape[:2]) < 11:
        raise ValueError('Expected same-shaped HWC RGB arrays of size >=11')
    # Historical pyiqa multiplies/rounds in float32 before casting to float64.
    if quantize:
        x = np.rint(a.astype(np.float32) * 255).astype(np.float64) / 255
        y = np.rint(b.astype(np.float32) * 255).astype(np.float64) / 255
    else:
        x, y = a.astype(np.float64), b.astype(np.float64)
    def filt(z):
        return gaussian_filter(z, sigma=(1.5, 1.5, 0), truncate=3.5)[5:-5, 5:-5]
    ux, uy = filt(x), filt(y)
    vx, vy = filt(x*x)-ux*ux, filt(y*y)-uy*uy
    cov = filt(x*y)-ux*uy
    cs = (2*cov + .03**2) / (vx+vy + .03**2)
    negative_fraction = float(np.mean(cs < 0))
    if clip_negative_cs:
        cs = np.maximum(cs, 0)
    return float(np.mean((2*ux*uy+.01**2)/(ux*ux+uy*uy+.01**2)*cs)), negative_fraction


def independent_front(image, size=512):
    # Independent pinhole construction, without calling py360convert utilities.
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(1, -1, size))
    lon, lat = np.arctan2(x, 1), np.arctan2(y, np.sqrt(1+x*x))
    coords = [(0.5-lat/np.pi)*image.height-.5, (0.5+lon/(2*np.pi))*image.width-.5]
    arr = np.asarray(image, dtype=np.float32)
    return np.stack([map_coordinates(arr[..., c], coords, order=1, mode='wrap')
                     for c in range(3)], -1)/255


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', type=Path, default=DEFAULT)
    p.add_argument('--output', type=Path, default=OUT)
    args = p.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    official = OUT / 'official_sources'
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.hub.set_dir('/data-nfs/gpu1-2/u13529658780/.cache/torch/hub')
    def blocked(*a, **k):
        raise RuntimeError('Audit forbids network/model downloads')
    torch.hub.download_url_to_file = blocked
    import pyiqa
    import pyiqa.utils.download_util as download
    download.download_url_to_file = blocked
    models = {k: pyiqa.create_metric(v, device='cpu').eval()
              for k, v in [('lpips', 'lpips'), ('ssim', 'ssimc'), ('dists', 'dists')]}

    # Load original LPIPS forward/network files unchanged. Its package __init__
    # imports unrelated training utilities; only its exact normalize_tensor
    # function is needed by the metric. Extract that definition verbatim via AST.
    lpdir = official / 'lpips/lpips'
    package = types.ModuleType('lpips'); package.__path__ = [str(lpdir)]
    tree = ast.parse((lpdir/'__init__.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'normalize_tensor')
    package.__dict__['torch'] = torch
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(lpdir/'__init__.py'), 'exec'), package.__dict__)
    sys.modules['lpips'] = package
    from lpips.lpips import LPIPS
    original_lpips = LPIPS(net='alex', version='0.1',
                           model_path=str(lpdir/'weights/v0.1/alex.pth'), verbose=False).eval()
    spec = importlib.util.spec_from_file_location('original_dists', official/'dists/DISTS_pytorch/DISTS_pt.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    original_dists = module.DISTS(load_weights=False).eval()
    weights = torch.load(official/'dists/DISTS_pytorch/weights.pt', map_location='cpu', weights_only=True)
    original_dists.alpha.data.copy_(weights['alpha'])
    original_dists.beta.data.copy_(weights['beta'])
    hub = Path(torch.hub.get_dir())/'pyiqa'
    official_lw = torch.load(lpdir/'weights/v0.1/alex.pth', map_location='cpu', weights_only=True)
    cached_lw = torch.load(hub/'LPIPS_v0.1_alex-df73285e.pth', map_location='cpu', weights_only=True)
    cached_dw = torch.load(hub/'DISTS_weights-f5e65c96.pth', map_location='cpu', weights_only=True)

    root = args.benchmark.resolve()
    ids = json.loads((root/'plan.json').read_text())['ids']
    sources = json.loads((root/'GENERATION_COMPLETE.json').read_text())['sources']
    saved = {}
    checks = dict(benchmark=str(root), device='cpu', samples=len(ids),
                  versions={k: importlib.metadata.version(k) for k in ['torch', 'torchvision', 'pyiqa', 'scikit-image', 'scipy', 'Pillow']},
                  projection_module=str(Path(py360convert.__file__).resolve()),
                  official_sources=json.loads((official/'sources.json').read_text()),
                  official_lpips_calibration_equals_cached=all(torch.equal(v, cached_lw[k]) for k,v in official_lw.items()),
                  official_dists_calibration_equals_cached=all(torch.equal(v, cached_dw[k]) for k,v in weights.items()),
                  lpips_backbone_equals_official=all(torch.equal(v, original_lpips.net.state_dict()[k]) for k,v in models['lpips'].net.net.state_dict().items()),
                  dists_stages_equal_official=all(torch.equal(v, original_dists.state_dict()[k]) for k,v in models['dists'].net.state_dict().items()),
                  ssim_actual=dict(downsample=models['ssim'].net.downsample, test_y_channel=models['ssim'].net.test_y_channel,
                                   data_range=models['ssim'].net.data_range, internal_dtype='float64 after round(float32*255)',
                                   negative_cs_clipped=True), aggregation={})
    for arm in ARMS:
        rows=[json.loads(l) for l in (root/'paired_metrics_512_cube'/arm/'per_sample.jsonl').read_text().splitlines() if l.strip()]
        saved[arm]={(r['id'],r['region']):r for r in rows}
        expected={(sid,region) for sid in ids for region in ['local_diagnostic','cubemap']}
        assert set(saved[arm]) == expected and len(rows) == len(expected)
        assert set(sources[arm]) == set(ids)
        assert all(r['arm']==arm and all(np.isfinite(r[k]) for k in METRICS) for r in rows)
        cube=[r for r in rows if r['region']=='cubemap']
        assert all(set(r['faces'])=={f[0] for f in FACES} for r in cube)
        means={}
        for region, saved_region in [('local_diagnostic','local_diagnostic'),('cube_mean','cubemap')]:
            means[region]={m:float(np.mean([r[m] for r in rows if r['region']==saved_region])) for m in METRICS}
        for face,_,_ in FACES:
            means[face]={m:float(np.mean([r['faces'][face][m] for r in cube])) for m in METRICS}
        means['nonfront_mean']={m:float(np.mean([r['faces'][face][m] for r in cube for face,_,_ in FACES if face!='front'])) for m in METRICS}
        summary=json.loads((root/'paired_metrics_512_cube'/arm/'summary.json').read_text())
        checks['aggregation'][arm]=dict(rows=len(rows),unique_rows=len(saved[arm]),
            summary_max_abs_error=max(abs(means[r][m]-summary['means'][r][m]) for r in means for m in METRICS),
            face_mean_max_abs_error=max(abs(r[m]-np.mean([v[m] for v in r['faces'].values()])) for r in cube for m in METRICS))

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1))).unsqueeze(0)
    def score(a,b):
        x,y=tensor(a),tensor(b)
        with torch.inference_mode():
            return {k:float(model(x,y).item()) for k,model in models.items()}
    def original(a,b):
        x,y=tensor(a),tensor(b)
        with torch.inference_mode():
            return dict(lpips=float(original_lpips(x,y,normalize=True).item()),
                        dists=float(original_dists(x,y).item()))

    rng=np.random.default_rng(20261027)
    x=rng.random((64,64,3),dtype=np.float32);y=1-x
    checks['controls']=dict(identity=score(x,x), different=score(x,y),reverse=score(y,x),
                            original_different=original(x,y),
                            formula_ssim=independent_ssim(x,y)[0],
                            historical_reimplementation=independent_ssim(x,y,quantize=True,clip_negative_cs=True)[0])
    checks['controls']['independent_skimage_ssim']=float(structural_similarity(x.astype(np.float64),y.astype(np.float64),
        data_range=1,channel_axis=2,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
    # Fixed preselection: first sorted ID from first, middle and last house.
    houses=sorted({sid.split('_')[0] for sid in ids})
    chosen=[min(sid for sid in ids if sid.startswith(house+'_')) for house in [houses[0],houses[len(houses)//2],houses[-1]]]
    checks['chosen_ids']=chosen
    result=[];errors=[]
    for i,sid in enumerate(chosen):
        # All 6 faces plus Local on first ID; Local/back/up on the other two.
        targets=[('local_diagnostic',0,0)]+(FACES if i==0 else [f for f in FACES if f[0] in ('back','up')])
        local=rgb(sources['native'][sid]['local'])
        gt=rgb(sources['native'][sid]['gt'])
        assert all(np.array_equal(np.asarray(local),np.asarray(rgb(sources[arm][sid]['local']))) and
                   np.array_equal(np.asarray(gt),np.asarray(rgb(sources[arm][sid]['gt']))) for arm in ARMS)
        for arm in ARMS:
            image=rgb(sources[arm][sid]['image'])
            errors.append(float(np.max(np.abs(project(image,512)-independent_front(image)))))
            for region,yaw,pitch in targets:
                a=project(image,512,yaw,pitch)
                b=(np.asarray(local.resize((512,512),Image.Resampling.BICUBIC),dtype=np.float32)/255
                   if region=='local_diagnostic' else project(gt,512,yaw,pitch))
                values=score(a,b); original_values=original(a,b)
                cached=(saved[arm][(sid,'local_diagnostic')] if region=='local_diagnostic'
                        else saved[arm][(sid,'cubemap')]['faces'][region])
                standard,negative=independent_ssim(a,b)
                quantized,_=independent_ssim(a,b,quantize=True)
                historical,_=independent_ssim(a,b,quantize=True,clip_negative_cs=True)
                sk=float(structural_similarity(a.astype(np.float64),b.astype(np.float64),data_range=1,channel_axis=2,
                         gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
                row=dict(id=sid,arm=arm,region=region,ssim_formula_float=standard,ssim_formula_quantized=quantized,
                         ssim_historical_independent=historical,ssim_skimage=sk,negative_cs_fraction=negative,
                         ssim_total_variant_difference=values['ssim']-standard,
                         ssim_rounding_difference=quantized-standard,ssim_clip_difference=historical-quantized)
                for k in METRICS:
                    row['cpu_'+k]=values[k];row['saved_'+k]=cached[k];row['saved_abs_error_'+k]=abs(values[k]-cached[k])
                for k in original_values:
                    row['official_'+k]=original_values[k];row['official_abs_error_'+k]=abs(original_values[k]-values[k])
                result.append(row)
                (out/'progress.json').write_text(json.dumps(dict(done=len(result),total=39,last=dict(id=sid,arm=arm,region=region)),indent=2)+'\n')
                print(len(result),sid,arm,region,'SSIM',values['ssim'],'formula',standard,flush=True)
    checks['projection_independent_front_max_abs_error']=max(errors)
    checks['real_pairs']=dict(count=len(result),
        saved_max_abs_error={m:max(r['saved_abs_error_'+m] for r in result) for m in METRICS},
        official_max_abs_error={m:max(r['official_abs_error_'+m] for r in result) for m in ('lpips','dists')},
        ssim_historical_reimplementation_max_abs_error=max(abs(r['cpu_ssim']-r['ssim_historical_independent']) for r in result),
        standard_vs_skimage_max_abs_error=max(abs(r['ssim_formula_float']-r['ssim_skimage']) for r in result),
        ssim_variant_diff_mean=float(np.mean([r['ssim_total_variant_difference'] for r in result])),
        ssim_variant_diff_min=min(r['ssim_total_variant_difference'] for r in result),
        ssim_variant_diff_max=max(r['ssim_total_variant_difference'] for r in result))
    with (out/'real_pair_checks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    (out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps({k:checks[k] for k in ['aggregation','controls','real_pairs']},indent=2),flush=True)


if __name__=='__main__':
    main()
