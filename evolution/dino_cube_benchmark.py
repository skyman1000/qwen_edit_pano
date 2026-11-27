"""High-resolution six-face and five-nonfront paired DINOv2 evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path

import numpy as np

from . import dino_erp_benchmark as base
from .local_reference_metrics import project, rgb, py360convert

FACES = [('front',0,0),('right',90,0),('back',180,0),('left',-90,0),('up',0,90),('down',0,-90)]
FACE_NAMES = [face for face,_,_ in FACES]
NONFRONT = [1,2,3,4,5]


def metric_names(size):
    return [f'Cube-DINOv2-CosSim@{size}',f'Nonfront-DINOv2-CosSim@{size}']


def project_faces(task, size):
    path, needed = task
    image = rgb(path)
    base.require(image.width==image.height*2, 'Expected 2:1 ERP: '+str(path))
    return {i:np.ascontiguousarray(((project(image,size,FACES[i][1],FACES[i][2])-base.MEAN)/base.STD).transpose(2,0,1))
            for i in needed}


def create_memmap(path, shape, dtype):
    temp=path.with_name(path.name+'.tmp')
    array=np.lib.format.open_memmap(temp,mode='w+',dtype=dtype,shape=shape)
    array[:]=0;array.flush();del array
    temp.replace(path)


def load_cache(directory, ids, dim=768):
    directory.mkdir(parents=True,exist_ok=True)
    expected=dict(ids=ids,faces=FACE_NAMES,dim=dim)
    meta=directory/'identity.json'
    fp,dp=directory/'features.npy',directory/'done.npy'
    if meta.exists():
        base.require(base.read(meta)==expected, 'Feature-cache IDs/faces differ')
        base.require(fp.exists() and dp.exists(), 'Incomplete feature cache files')
    else:
        # Inference starts only after identity.json is committed. If interrupted
        # during initialization, these arrays contain no committed inference.
        create_memmap(fp,(len(ids),6,dim),np.float32)
        create_memmap(dp,(len(ids),6),np.bool_)
        base.atomic_json(meta,expected)
    features=np.load(fp,mmap_mode='r+',allow_pickle=False)
    done=np.load(dp,mmap_mode='r+',allow_pickle=False)
    base.require(features.shape==(len(ids),6,dim) and features.dtype==np.float32 and
                 done.shape==(len(ids),6) and done.dtype==np.bool_, 'Invalid cube cache shape/dtype')
    committed=features[done]
    base.require(np.isfinite(committed).all() and
                 np.allclose(np.linalg.norm(committed,axis=1),1,atol=2e-5),'Invalid cached unit features')
    return features,done


def commit(features, done, locations, values):
    indices=tuple(np.asarray(v) for v in zip(*locations))
    base.require(values.shape==(len(locations),features.shape[-1]),'Invalid feature batch shape')
    base.require(np.isfinite(values).all() and np.allclose(np.linalg.norm(values,axis=1),1,atol=2e-5),
                 'Invalid computed unit features')
    features[indices]=values
    # Flush vectors before flags: interrupted batches remain pending until their
    # complete feature vectors are durable. Only derived caches are written.
    features.flush()
    done[indices]=True
    done.flush()


def region_scores(generated, reference):
    base.require(generated.shape==reference.shape and generated.ndim==3 and generated.shape[1]==6,
                 'Expected paired [N,6,D] features')
    scores=base.pair_scores(generated.reshape(-1,generated.shape[-1]),
                            reference.reshape(-1,reference.shape[-1])).reshape(-1,6)
    return scores, scores.mean(axis=1),scores[:,NONFRONT].mean(axis=1)


def csv_file(path, records):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    temp.replace(path)


def joined_comparison(out, arms, summaries, size, base_dir=None):
    base_dir=base_dir or base.ROOT/'research/audits/panorama_baselines_20261104'
    primary,regional=base_dir/'metrics_standard_ssim.csv',base_dir/'regional_metrics.csv'
    with primary.open(newline='') as f:previous=list(csv.DictReader(f))
    with regional.open(newline='') as f:regions={r['method']:r for r in csv.DictReader(f) if r['region']=='nonfront_mean'}
    mapping={arm:('qwen_gt_oracle' if arm=='qwen_gt_state' else arm) for arm in arms}
    rows=[dict(metric=r['metric'],direction=r['direction'],**{a:r[s] for a,s in mapping.items()}) for r in previous]
    for m in ('lpips','ssim','dists'):
        rows.append(dict(metric='Nonfront-'+m.upper(),direction='higher' if m=='ssim' else 'lower',
                         **{a:regions[s][m] for a,s in mapping.items()}))
    for metric,region in zip(metric_names(size),('cube_mean','nonfront_mean')):
        rows.append(dict(metric=metric,direction='higher',**{a:summaries[a]['means'][region] for a in arms}))
    # Keep the completed ERP result as a separately named protocol if available.
    erp=base.OUT/'summary.json'
    if erp.exists():
        old=base.read(erp)
        if old.get('complete') and old.get('samples_per_method')==923 and not old['protocol']['pilot']:
            common=all(a in old['methods'] for a in arms)
            same_ids=old['protocol']['ids']==next(iter(summaries.values()))['ids']
            if common and same_ids:
                rows.append(dict(metric=base.METRIC,direction='higher',**{a:old['methods'][a]['mean'] for a in arms}))
    csv_file(out/'comparison_with_dino.csv',rows)
    return {str(p):base.sha(p) for p in (primary,regional,*([erp] if erp.exists() else []))}


def summarize(out, ids, sources, arms, matrices, protocol):
    size=protocol['face_size'];names=metric_names(size)
    details,rows,per_image,per_face={},[],[],[]
    for arm in arms:
        scores,cube,nonfront=region_scores(matrices[arm],matrices['reference'])
        means={name:float(scores[:,i].mean()) for i,name in enumerate(FACE_NAMES)}
        means.update(cube_mean=float(cube.mean()),nonfront_mean=float(nonfront.mean()))
        row=dict(method=arm,label=base.SPECS[arm][0],samples=len(ids),cube_mean=means['cube_mean'],
                 nonfront_mean=means['nonfront_mean'],cube_std=float(cube.std(ddof=0)),
                 nonfront_std=float(nonfront.std(ddof=0)),**{name:means[name] for name in FACE_NAMES})
        rows.append(row)
        details[arm]=dict(ids=ids,means=means,samples=len(ids),
            per_building={h:dict(samples=sum(s.startswith(h+'_') for s in ids),
                cube_mean=float(cube[[s.startswith(h+'_') for s in ids]].mean()),
                nonfront_mean=float(nonfront[[s.startswith(h+'_') for s in ids]].mean()))
                for h in sorted({s.split('_')[0] for s in ids})})
        for i,sid in enumerate(ids):
            per_image.append(dict(method=arm,id=sid,cube_mean=float(cube[i]),nonfront_mean=float(nonfront[i]),
                                  **{face:float(scores[i,j]) for j,face in enumerate(FACE_NAMES)}))
            per_face.extend(dict(method=arm,id=sid,face=face,cosine=float(scores[i,j]),
                                 generated=sources[arm][sid],gt=sources['reference'][sid]) for j,face in enumerate(FACE_NAMES))
    csv_file(out/'summary.csv',rows);csv_file(out/'per_sample.csv',per_image);csv_file(out/'per_face.csv',per_face)
    main=[arm for arm in arms if arm not in ('qwen_finetuned','qwen_native')]
    csv_file(out/'main_table_rows.csv',[
        dict(metric=metric+' ↑',**{arm:details[arm]['means'][region] for arm in main})
        for metric,region in zip(names,('cube_mean','nonfront_mean'))])
    joined=joined_comparison(out,arms,details,size) if not protocol['pilot'] else {}
    base.atomic_json(out/'summary.json',dict(complete=True,samples_per_method=len(ids),metrics=names,
                    methods=details,protocol=protocol,joined_table_sources_sha256=joined))
    lines=[f'DINOv2 face size {size}; paired CLS cosine ↑; '+('PILOT ONLY' if protocol['pilot'] else '923 fixed IDs'),'',
           '| Method | n | Cube mean ↑ | Nonfront mean ↑ |','|---|---:|---:|---:|']
    lines += [f"| {r['label']} | {r['samples']} | {r['cube_mean']:.6f} | {r['nonfront_mean']:.6f} |" for r in rows]
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def evaluate(args, ids, sources, manifests, stats, out):
    import torch
    from transformers import AutoModel
    model_record=base.model_record(args.model_dir)
    torch.set_num_threads(args.workers)
    device_name='CPU'
    if args.device.startswith('cuda'):
        base.require(torch.cuda.is_available(),'CUDA unavailable in this allocation')
        device_name=torch.cuda.get_device_name(torch.device(args.device))
    if args.require_gpu_name:
        base.require(args.require_gpu_name.lower() in device_name.lower(),
                     f'Expected GPU containing {args.require_gpu_name!r}, allocated device is {device_name!r}')
    print('Evaluation device:',device_name,flush=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    projection_dir=Path(py360convert.__file__).parent
    protocol=dict(version=1,ids=ids,arms=args.arms,pilot=bool(args.limit),metrics=metric_names(args.face_size),
        face_size=args.face_size,faces=FACES,nonfront_faces=[FACE_NAMES[i] for i in NONFRONT],
        projection='Existing vendored py360convert e2p; FOV90x90; bilinear; float RGB; no yaw search',
        projection_wrapper_sha256=hashlib.sha256(inspect.getsource(project).encode()).hexdigest(),
        projection_code_sha256={str(p):base.sha(p) for p in sorted(projection_dir.glob('*.py'))},
        model=model_record,feature='768-D final CLS token, L2 normalized; per-face cosine',
        normalization=dict(mean=base.MEAN.tolist(),std=base.STD.tolist()),
        preprocessing='Project directly from native RGB ERP to square face; no center crop or extra resizing/quantization',
        aggregation='Mean of six independently scored faces; Nonfront is arithmetic mean of R/B/L/U/D; then mean across IDs',
        dtype='FP32, no autocast, TF32 disabled',attention=args.attention,device_type=device_name,
        batch_size_faces=args.batch_size,images_per_chunk=args.images_per_chunk,
        packages={k:importlib.metadata.version(k) for k in ('torch','transformers','numpy','Pillow','safetensors','scipy')},
        script_sha256=base.sha(Path(__file__)),base_script_sha256=base.sha(Path(base.__file__)),
        source_manifests_sha256=manifests,
        input_inventory_sha256=hashlib.sha256(json.dumps(stats,sort_keys=True).encode()).hexdigest(),
        notes={'qwen_gt_state':'Main user method; Local RGB + full GT scene state',
               'panodiffusion_fullerp':'Full GT ERP encoded before latent mask',
               'mvd':'original8 with white uncovered poles; these remain in U/D scoring',
               'nonfront':'Five complete cube faces; not the exact complement of an arbitrary input mask',
               'resolution':'518 is feature-input sampling size, not a claim of new native detail in low-resolution generators'})
    pp=out/'protocol.json'
    if pp.exists():base.require(base.read(pp)==json.loads(json.dumps(protocol)), 'Protocol/input/model changed; choose a new --output')
    else:base.atomic_json(pp,protocol)
    ip=out/'input_inventory.json'
    if ip.exists():base.require(base.read(ip)==stats,'Input inventory changed')
    else:base.atomic_json(ip,stats)
    matrices={};model=None
    for arm in ['reference',*args.arms]:
        features,done=load_cache(out/'features'/arm,ids)
        pending=np.flatnonzero(~done.all(axis=1)).tolist()
        print(f'{arm}: {int(done.sum())}/{len(ids)*6} face features cached',flush=True)
        if pending and model is None:
            model=AutoModel.from_pretrained(str(args.model_dir),local_files_only=True,use_safetensors=True,
                    torch_dtype=torch.float32,attn_implementation=args.attention).eval().to(args.device)
            base.require(model.config.patch_size==14 and model.config.hidden_size==768,'Wrong DINO encoder')
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0,len(pending),args.images_per_chunk):
                batch=pending[start:start+args.images_per_chunk]
                tasks=[(sources[arm][ids[i]],np.flatnonzero(~done[i]).tolist()) for i in batch]
                projections=list(pool.map(lambda task:project_faces(task,args.face_size),tasks))
                locations=[(i,face) for i,views in zip(batch,projections) for face in views]
                views=[pixels for per_image in projections for pixels in per_image.values()]
                for offset in range(0,len(locations),args.batch_size):
                    pixels=torch.from_numpy(np.stack(views[offset:offset+args.batch_size]))
                    values=base.normalized_features(model,pixels,args.device)
                    commit(features,done,locations[offset:offset+args.batch_size],values)
                base.atomic_json(out/'progress.json',dict(current_method=arm,face_features_complete=int(done.sum()),
                    face_features_total=len(ids)*6,panoramas_complete=int(done.all(axis=1).sum()),panoramas_total=len(ids)))
                print(f'{arm}: {int(done.sum())}/{len(ids)*6} faces; {int(done.all(axis=1).sum())}/{len(ids)} ERPs',flush=True)
        base.require(bool(done.all()),'Incomplete cube feature extraction')
        matrices[arm]=features
    summarize(out,ids,sources,args.arms,matrices,protocol)
    base.atomic_json(out/'COMPLETE.json',dict(complete=True,samples_per_method=len(ids),faces_per_image=6,
        metrics=metric_names(args.face_size),arms=args.arms,main_method='qwen_gt_state',pilot=bool(args.limit)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('preflight','run'))
    p.add_argument('--model-dir',type=Path,default=base.MODEL_DIR)
    p.add_argument('--output',type=Path)
    p.add_argument('--arms',nargs='+',choices=tuple(base.SPECS),default=list(base.SPECS))
    p.add_argument('--face-size',type=int,default=518)
    p.add_argument('--batch-size',type=int,default=4,help='Number of square faces per forward, NOT panoramas')
    p.add_argument('--images-per-chunk',type=int,default=4)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--attention',choices=('sdpa','eager'),default='sdpa')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--require-gpu-name',help='Optional allocation check, e.g. L40')
    p.add_argument('--limit',type=int,default=0,help='Separate pilot output; 0 means all923')
    a=p.parse_args()
    base.require(a.face_size>=224 and a.face_size%14==0,'Face size must be >=224 and divisible by14 (recommended518)')
    base.require(a.batch_size>0 and a.images_per_chunk>0 and a.workers>0 and 0<=a.limit<=923,'Invalid execution parameters')
    base.require(len(a.arms)==len(set(a.arms)),'Duplicate methods')
    a.model_dir=a.model_dir.absolute()
    ids,sources,manifests=base.collect(a.arms,a.limit)
    stats=base.inventory(sources,a.workers)
    if a.action=='preflight':
        record=base.model_record(a.model_dir)
        sample=project_faces((sources['reference'][ids[0]],list(range(6))),a.face_size)
        base.require(all(v.shape==(3,a.face_size,a.face_size) and np.isfinite(v).all() for v in sample.values()),'Projection failure')
        print(json.dumps(dict(ready=True,samples_per_method=len(ids),methods=a.arms,face_size=a.face_size,
            faces=FACE_NAMES,nonfront=[FACE_NAMES[i] for i in NONFRONT],unique_image_headers_checked=len(stats),
            model_sha256=record['sha256']['model.safetensors'],first_gt_six_face_projection_checked=True),indent=2));return
    out=a.output.absolute() if a.output else base.ROOT/f'research/outputs/dinov2_cube{a.face_size}_val923_v1'
    if a.limit:out=out.with_name(out.name+f'_pilot{a.limit}')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluate(a,ids,sources,manifests,stats,out)


if __name__=='__main__':main()
