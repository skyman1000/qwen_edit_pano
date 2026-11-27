"""Recompute unclipped Wang-formula RGB SSIM on existing paired ERP outputs.

This is an explicitly separate protocol: float projected pixels, no rounding,
no negative-covariance clipping, RGB channel mean, no scale downsampling.
Historical LPIPS/DISTS/SSIM files remain untouched. No Torch/CUDA/weights needed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib.metadata
import json
import math
import multiprocessing
import os
import fcntl
import hashlib
import inspect
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .verify_reference_metrics import ARMS, DEFAULT, FACES, independent_ssim, project, rgb, py360convert


def compute(task, size, generated_size=(2048,1024)):
    sid, arm, source = task
    image, gt, local = (rgb(source[k]) for k in ('image', 'gt', 'local'))
    if image.size != tuple(generated_size) or gt.size != (2048,1024):
        raise ValueError(f'Unexpected ERP size: {sid} {arm}')
    if local.width != local.height:
        raise ValueError(f'Expected square Local RGB: {sid} {arm}')
    a = project(image, size)
    b = np.asarray(local.resize((size,size), Image.Resampling.BICUBIC),dtype=np.float32)/255
    value, _ = independent_ssim(a,b)
    faces = {name:independent_ssim(project(image,size,yaw,pitch),project(gt,size,yaw,pitch))[0]
             for name,yaw,pitch in FACES}
    return dict(id=sid,arm=arm,local_diagnostic=value,cube_mean=float(np.mean(list(faces.values()))),
                nonfront_mean=float(np.mean([v for k,v in faces.items() if k!='front'])),faces=faces)


def atomic_json(path,content):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(content,indent=2)+'\n')
    temporary.replace(path)


def read_cache(cache,expected):
    records={}
    if not cache.exists():return records
    data=cache.read_bytes();lines=data.splitlines(keepends=True);offset=0
    for index,line in enumerate(lines):
        if not line.strip():offset+=len(line);continue
        try:row=json.loads(line)
        except (ValueError,UnicodeDecodeError):
            if index!=len(lines)-1:raise ValueError('Corrupt interior SSIM cache record')
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            cache.with_name(cache.name+'.interrupted-'+stamp).write_bytes(data)
            with cache.open('r+b') as stream:stream.truncate(offset);stream.flush();os.fsync(stream.fileno())
            print('Recovered interrupted final SSIM record.',flush=True)
            break
        key=(row['id'],row['arm'])
        if key not in expected or key in records:raise ValueError('Unexpected or duplicate cached SSIM sample/arm')
        if set(row['faces'])!={name for name,_,_ in FACES}:raise ValueError('Incomplete SSIM cube faces')
        if not all(math.isfinite(value) for value in [row[k] for k in ('local_diagnostic','cube_mean','nonfront_mean')]+list(row['faces'].values())):
            raise ValueError('Nonfinite cached SSIM score')
        if abs(row['cube_mean']-float(np.mean(list(row['faces'].values()))))>1e-12:
            raise ValueError('Cached SSIM cube aggregation mismatch')
        if abs(row['nonfront_mean']-float(np.mean([v for k,v in row['faces'].items() if k!='front'])))>1e-12:
            raise ValueError('Cached SSIM nonfront aggregation mismatch')
        records[key]=row;offset+=len(line)
    if cache.stat().st_size and not cache.read_bytes().endswith(b'\n'):
        with cache.open('ab') as stream:stream.write(b'\n');stream.flush();os.fsync(stream.fileno())
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--limit',type=int,default=0,help='First N plan IDs; separate pilot output directory')
    p.add_argument('--arms',nargs='+',choices=(*ARMS,'mvd','gimbal360','panodiffusion_fullerp','diffusion360','hunyuanworld'),help='Selected methods; defaults to the original three Qwen arms')
    p.add_argument('--generated-size',type=int,nargs=2,metavar=('WIDTH','HEIGHT'),help='Generated ERP dimensions; default2048x1024; MVD4096x2048 is supported')
    args=p.parse_args()
    if args.workers<1 or args.limit<0:
        p.error('workers >= 1, limit >= 0 required')
    arms=tuple(args.arms) if args.arms is not None else ARMS
    generated_size=tuple(args.generated_size or (2048,1024))
    if len(arms)!=len(set(arms)) or generated_size[0]!=2*generated_size[1] or generated_size[1]<=0:
        p.error('Unique arms and positive 2:1 generated-size required')
    root=args.benchmark.resolve()
    plan=json.loads((root/'plan.json').read_text())
    sources=json.loads((root/'GENERATION_COMPLETE.json').read_text())['sources']
    for arm in arms:
        if set(sources[arm]) != set(plan['ids']):
            raise ValueError(f'Generation IDs differ from plan: {arm}')
    ids=plan['ids'][:args.limit] if args.limit else plan['ids']
    out=root/('ssim_wang_rgb_float_512_v1'+(f'_pilot{args.limit}' if args.limit else ''))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.ssim.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another corrected-SSIM process owns '+str(out))
        run(args,root,ids,sources,out,arms,generated_size)


def run(args,root,ids,sources,out,arms,generated_size):
    protocol=dict(version=1,benchmark=str(root),ids=ids,arms=list(arms),size=512,
        metric='SSIM RGB channel mean; Wang 2004 local formula',gaussian_window=11,sigma=1.5,K1=.01,K2=.03,
        data_range=1,covariance='population',border='valid: remove 5px from each edge',
        quantize=False,clip_negative_cs=False,downsample=False,
        input='fixed-camera bilinear RGB float32 [0,1], promoted to float64 for SSIM',
        local='front FOV90 yaw0 pitch0 vs actual Local resized PIL bicubic; camera-dependent diagnostic',
        cube='mean of six independently scored FOV90 512sq faces; no alignment search',
        projection_module=str(Path(py360convert.__file__).resolve()),
        versions={k:importlib.metadata.version(k) for k in ('numpy','scipy','Pillow')})
    if args.generated_size is not None:
        protocol.update(generated_size=list(generated_size),reference_size=[2048,1024])
    if any(arm in ('gimbal360','panodiffusion_fullerp','diffusion360','hunyuanworld') for arm in arms):
        # These new arms have no historical corrected cache. Freeze the actual
        # functions so a later formula/projection edit cannot reuse old scores.
        protocol.update(version=2, function_sha256={
            fn.__name__:hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
            for fn in (independent_ssim,project,rgb,compute)})
    pp=out/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:
        raise ValueError('Protocol differs; choose a new version/output directory')
    if not pp.exists():atomic_json(pp,protocol)
    # Lightweight source identity, not whole-dataset hashing. Detect replacement
    # of an input file before reusing a cached score in this output directory.
    stats={}
    for sid in ids:
        for arm in arms:
            for key in ('image','gt','local'):
                path=str(Path(sources[arm][sid][key]).resolve());st=Path(path).stat()
                stats[path]=dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)
    sp=out/'input_stats.json'
    if sp.exists() and json.loads(sp.read_text())!=stats:
        raise ValueError('Input file sizes/times changed; use a new output version')
    if not sp.exists():atomic_json(sp,stats)
    cache=out/'per_sample.jsonl'
    expected={(sid,arm) for sid in ids for arm in arms}
    records=read_cache(cache,expected)
    tasks=[(sid,arm,sources[arm][sid]) for sid in ids for arm in arms if (sid,arm) not in records]
    print(f'Corrected SSIM: {len(records)}/{len(expected)} verified cached samples; {len(tasks)} pending.',flush=True)
    worker=partial(compute,size=512,generated_size=generated_size)
    if tasks:
        executor=ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'))
        try:
            with cache.open('a') as f:
                for row in executor.map(worker,tasks,chunksize=1):
                    records[(row['id'],row['arm'])]=row
                    f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                    atomic_json(out/'progress.json',dict(completed=len(records),total=len(expected),remaining=len(expected)-len(records)))
                    print(f'SSIM {len(records)}/{len(expected)} {row["arm"]} {row["id"]}',flush=True)
        except BaseException:
            executor.shutdown(wait=False,cancel_futures=True)
            raise
        else:executor.shutdown(wait=True)
    if set(records)!=expected:raise ValueError('Incomplete outputs')
    atomic_json(out/'progress.json',dict(completed=len(expected),total=len(expected),remaining=0))
    means={}
    for arm in arms:
        rows=[records[(sid,arm)] for sid in ids]
        means[arm]={k:float(np.mean([r[k] for r in rows])) for k in ('local_diagnostic','cube_mean','nonfront_mean')}
        means[arm].update({name:float(np.mean([r['faces'][name] for r in rows])) for name,_,_ in FACES})
    summary=dict(complete=True,samples_per_arm=len(ids),protocol=protocol,means=means)
    atomic_json(out/'summary.json',summary)
    labels={'native':'Native','finetuned':'Panorama LoRA','gt_state':'Panorama + GT state','mvd':'MVD original8',
            'gimbal360':'Gimbal360','panodiffusion_fullerp':'PanoDiffusion fullERP','diffusion360':'Diffusion360',
            'hunyuanworld':'HunyuanWorld 1.0'}
    lines=['| Region | '+' | '.join(labels[arm] for arm in arms)+' |','|---|'+'---:|'*len(arms)]
    for region in means[arms[0]]:
        values=' | '.join(f'{means[arm][region]:.6f}' for arm in arms)
        lines.append(f'| {region} | {values} |')
    (out/'comparison.md').write_text('SSIM ↑; Wang-formula RGB, float projection, no downsampling.\n\n'+'\n'.join(lines)+'\n')
    print(json.dumps(summary['means'],indent=2));print(out)


if __name__=='__main__':
    main()
