"""Paired DINOv2 CLS cosine on full 2:1 ERPs. Does not run panorama generators."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
Q = ROOT/'qwen_edit_pano/outputs/native_pano_gt_A10000_val923_v1'
MODEL_ID = 'facebook/dinov2-base'
REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
MODEL_DIR = ROOT/'benchmark_assets/weights/dinov2-base'
OUT = ROOT/'research/outputs/dinov2_erp_val923_v1'
METRIC = 'DINOv2-ERP-CosSim'
SIZE = (448, 224)
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
MODEL_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')
# The user's main method is the full-GT-state arm. The last two arms are controls.
SPECS = {
    'qwen_gt_state': ('Ours + GT state', Q/'manifests/gt_state.jsonl', Q/'manifests/reference.jsonl', (2048,1024)),
    'gimbal360': ('Gimbal360', ROOT/'Gimbal360/outputs/m3d/evaluation/generated.jsonl', ROOT/'Gimbal360/outputs/m3d/evaluation/reference.jsonl', (1920,960)),
    'dit360': ('DiT360', ROOT/'DiT360/outputs/local_official_caption_val923_s50_g35_v1/manifests/generated.jsonl', ROOT/'DiT360/outputs/local_official_caption_val923_s50_g35_v1/manifests/reference.jsonl', (2048,1024)),
    'spnd': ('SpND', ROOT/'SpND/outputs/local_rgb_val923_official_core_v1/evaluation_native_v1/manifests/generated.jsonl', ROOT/'SpND/outputs/local_rgb_val923_official_core_v1/evaluation_native_v1/manifests/reference.jsonl', (1024,512)),
    'mvd': ('MVDiffusion original8', ROOT/'MVDiffusion/outputs/mvd_val923_erp4096/generated.jsonl', ROOT/'MVDiffusion/outputs/mvd_val923_erp4096/reference.jsonl', (4096,2048)),
    'panodiffusion_fullerp': ('PanoDiffusion full GT ERP', ROOT/'PanoDiffusion/PanoDiffusion/matterport_fullerp923_official_v2_v1/manifests/panodiffusion_fullerp.jsonl', ROOT/'PanoDiffusion/PanoDiffusion/matterport_fullerp923_official_v2_v1/manifests/reference.jsonl', (1024,512)),
    'qwen_finetuned': ('Qwen panorama without GT state', Q/'manifests/finetuned.jsonl', Q/'manifests/reference.jsonl', (2048,1024)),
    'qwen_native': ('Qwen Native', Q/'manifests/native.jsonl', Q/'manifests/reference.jsonl', (2048,1024)),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


def manifest(path, expected):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    indexed = {r['id']:r['image'] for r in rows}
    require(len(rows)==len(indexed)==len(expected) and set(indexed)==set(expected),
            'Missing, duplicate, or unexpected manifest IDs: '+str(path))
    require(all(Path(p).is_absolute() for p in indexed.values()), 'Manifest paths must be absolute')
    return indexed


def collect(arms, limit=0):
    plan = read(Q/'plan.json')
    all_ids = plan['ids']
    require(len(all_ids)==len(set(all_ids))==923, 'Expected fixed 923-image benchmark')
    require(read(Q/'GENERATION_COMPLETE.json')['state_conditioning']['gt_state'] is True,
            'The main method must have GT-state conditioning enabled')
    ids = all_ids[:limit] if limit else all_ids
    ref_path = Q/'manifests/reference.jsonl'
    refs = manifest(ref_path, all_ids)
    sources = {'reference':{sid:refs[sid] for sid in ids}}
    hashes = {str(ref_path):sha(ref_path), str(Q/'plan.json'):sha(Q/'plan.json')}
    for arm in arms:
        _, gen_path, paired_ref, _ = SPECS[arm]
        gen, local_refs = manifest(gen_path, all_ids), manifest(paired_ref, all_ids)
        require(local_refs==refs, 'Reference paths differ for '+arm)
        sources[arm] = {sid:gen[sid] for sid in ids}
        hashes[str(gen_path)], hashes[str(paired_ref)] = sha(gen_path), sha(paired_ref)
    return ids, sources, hashes


def inventory(sources, workers):
    expected = {}
    for arm, paths in sources.items():
        size = (2048,1024) if arm=='reference' else SPECS[arm][3]
        for path in paths.values():
            require(path not in expected or expected[path]==size, 'Conflicting image size')
            expected[path] = size
    def inspect(item):
        name, size = item
        path = Path(name)
        st = path.stat()
        with Image.open(path) as image:
            require(image.size==size and image.mode=='RGB', 'Unexpected image dimensions/mode: '+name)
        return name, dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns,size=list(size))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(inspect, expected.items()))


def preprocess(path):
    # Explicit full-ERP adaptation: same 2:1 resize for every model and GT.
    # The model's default square center crop is deliberately not called.
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        require(image.width==2*image.height, 'DINO ERP input must be 2:1')
        pixels = np.asarray(image.resize(SIZE,Image.Resampling.BICUBIC),dtype=np.float32)/255.
    return np.ascontiguousarray(((pixels-MEAN)/STD).transpose(2,0,1))


def model_record(directory):
    path = directory/'DINO_MODEL.json'
    require(path.is_file(), 'DINOv2 weights missing; run the download action first: '+str(directory))
    record = read(path)
    require(record['repo_id']==MODEL_ID and record['revision']==REVISION, 'Wrong DINO checkpoint revision')
    for name in MODEL_FILES:
        require((directory/name).is_file() and sha(directory/name)==record['sha256'][name],
                'Model file changed or incomplete: '+name)
    return record


def download(directory):
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.download.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (directory/'DINO_MODEL.json').exists():
            model_record(directory)
            print('Verified existing DINOv2 checkpoint:',directory)
            return
        # Only the explicit download action uses network access.
        os.environ['HF_HUB_OFFLINE']='0'
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=MODEL_ID,revision=REVISION,local_dir=str(directory),
                          allow_patterns=list(MODEL_FILES),local_files_only=False,max_workers=2)
        config, processor = read(directory/'config.json'), read(directory/'preprocessor_config.json')
        require(config['model_type']=='dinov2' and config['hidden_size']==768 and config['patch_size']==14,
                'Expected DINOv2 ViT-B/14 feature encoder')
        require(np.allclose(processor['image_mean'],MEAN), 'Unexpected normalization mean')
        require(np.allclose(processor['image_std'],STD), 'Unexpected normalization std')
        atomic_json(directory/'DINO_MODEL.json',dict(repo_id=MODEL_ID,revision=REVISION,
                    sha256={name:sha(directory/name) for name in MODEL_FILES}))
    print('Prepared fixed DINOv2 checkpoint:',directory)


def normalized_features(model, pixels, device):
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        output = model(pixel_values=pixels.to(device,dtype=torch.float32))
        cls = output.last_hidden_state[:,0,:].float()
        require(bool(torch.isfinite(cls).all()), 'Nonfinite DINO CLS features')
        require(bool((cls.norm(dim=1)>1e-8).all()), 'Zero DINO feature norm')
        return F.normalize(cls,p=2,dim=1).cpu().numpy()


def load_features(path, ids, dim=768):
    features = np.zeros((len(ids),dim),dtype=np.float32)
    done = np.zeros(len(ids),dtype=bool)
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            require(data['ids'].tolist()==ids, 'Feature-cache IDs differ')
            features, done = data['features'], data['done']
        require(features.shape==(len(ids),dim) and features.dtype==np.float32 and
                done.shape==(len(ids),) and done.dtype==np.bool_, 'Invalid feature-cache shape/dtype')
        require(np.isfinite(features).all(), 'Nonfinite feature cache')
        require(np.allclose(np.linalg.norm(features[done],axis=1),1,atol=2e-5), 'Cached features are not unit vectors')
    return features, done


def save_features(path, ids, features, done):
    temp = path.with_name(path.name+'.tmp')
    with temp.open('wb') as f:
        np.savez(f,ids=np.array(ids),features=features,done=done)
    temp.replace(path)


def pair_scores(generated, reference):
    require(generated.shape==reference.shape and generated.ndim==2, 'Unpaired DINO feature arrays')
    require(np.isfinite(generated).all() and np.isfinite(reference).all(), 'Nonfinite features')
    scores = (generated.astype(np.float64)*reference.astype(np.float64)).sum(axis=1)
    require(np.all(np.abs(scores)<=1+2e-5), 'Invalid cosine similarity')
    return np.clip(scores,-1.,1.)


def write_comparison(out, rows, base_dir=None):
    """Join previous 20 scores with DINO; map the user's method to the GT column."""
    base_dir=base_dir or ROOT/'research/audits/panorama_baselines_20261104'
    primary=base_dir/'metrics_standard_ssim.csv'
    regional=base_dir/'regional_metrics.csv'
    with primary.open(newline='') as f:
        previous=list(csv.DictReader(f))
    with regional.open(newline='') as f:
        regions={r['method']:r for r in csv.DictReader(f) if r['region']=='nonfront_mean'}
    mapping={r['method']:('qwen_gt_oracle' if r['method']=='qwen_gt_state' else r['method']) for r in rows}
    joined=[]
    for old in previous:
        joined.append(dict(metric=old['metric'],direction=old['direction'],
                           **{arm:old[source] for arm,source in mapping.items()}))
    for metric in ('lpips','ssim','dists'):
        joined.append(dict(metric='Nonfront-'+metric.upper(),direction='higher' if metric=='ssim' else 'lower',
                           **{arm:regions[source][metric] for arm,source in mapping.items()}))
    joined.append(dict(metric=METRIC,direction='higher',**{r['method']:r['mean'] for r in rows}))
    temp=out/'comparison_with_dino.csv.tmp'
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['metric','direction',*mapping]);w.writeheader();w.writerows(joined)
    temp.replace(out/'comparison_with_dino.csv')
    return {str(path):sha(path) for path in (primary,regional)}


def summarize(out, ids, sources, arms, matrices, protocol):
    reference = matrices['reference']
    rows, details, per_sample = [], {}, []
    for arm in arms:
        scores = pair_scores(matrices[arm],reference)
        row = dict(method=arm,label=SPECS[arm][0],samples=len(ids),metric=METRIC,
                   direction='higher',mean=float(scores.mean()),std=float(scores.std(ddof=0)),
                   scope='pilot' if protocol['pilot'] else 'full923')
        rows.append(row)
        houses = sorted({sid.split('_')[0] for sid in ids})
        details[arm] = dict(row, per_building={house:dict(samples=sum(s.startswith(house+'_') for s in ids),
            mean=float(scores[[s.startswith(house+'_') for s in ids]].mean())) for house in houses})
        per_sample += [dict(method=arm,id=sid,cosine=float(score),generated=sources[arm][sid],gt=sources['reference'][sid])
                       for sid,score in zip(ids,scores)]
    for name, records in [('summary.csv',rows),('per_sample.csv',per_sample)]:
        temp = out/(name+'.tmp')
        with temp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
        temp.replace(out/name)
    table_sources=write_comparison(out,rows) if not protocol['pilot'] else {}
    atomic_json(out/'summary.json',dict(complete=True,metric=METRIC,samples_per_method=len(ids),
                methods=details,protocol=protocol,joined_table_sources_sha256=table_sources))
    lines=['DINOv2-ERP-CosSim ↑; paired full ERP CLS cosine; '+('PILOT ONLY' if protocol['pilot'] else '923 fixed IDs'),
           '', '| Method | n | Mean ↑ | Std |','|---|---:|---:|---:|']
    lines += [f"| {r['label']} | {r['samples']} | {r['mean']:.6f} | {r['std']:.6f} |" for r in rows]
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    # Main paper table: user's GT-state method plus five reproduced baselines.
    main = [r for r in rows if r['method'] not in ('qwen_finetuned','qwen_native')]
    with (out/'main_table_row.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['metric',*[r['method'] for r in main]])
        w.writeheader();w.writerow(dict(metric=METRIC+' ↑',**{r['method']:r['mean'] for r in main}))
    print('\n'.join(lines),flush=True)


def evaluate(args, ids, sources, manifests, stats, out):
    import torch
    from transformers import AutoModel
    record = model_record(args.model_dir)
    torch.set_num_threads(args.workers)
    if args.device.startswith('cuda'):
        require(torch.cuda.is_available(), 'CUDA unavailable in this Slurm allocation')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    protocol = dict(version=1,metric=METRIC,direction='higher',ids=ids,arms=args.arms,
        pilot=bool(args.limit),model=record,input_size_width_height=list(SIZE),
        resize='PIL bicubic, preserve full 2:1 ERP, no crop, no yaw alignment/search',
        normalization=dict(mean=MEAN.tolist(),std=STD.tolist(),rescale=1/255),
        feature='last_hidden_state CLS token, 768-D, L2 normalized',
        aggregation='mean of cosine for each matching ID; std is population std, not confidence interval',
        dtype='FP32, no autocast, TF32 disabled',attention='eager',batch_size=args.batch_size,
        generated_native_sizes={arm:list(SPECS[arm][3]) for arm in args.arms},
        packages={k:importlib.metadata.version(k) for k in ('torch','transformers','numpy','Pillow','safetensors')},
        source_manifests_sha256=manifests,script_sha256=sha(Path(__file__)),
        input_inventory_sha256=hashlib.sha256(json.dumps(stats,sort_keys=True).encode()).hexdigest(),
        conditioning_notes={'qwen_gt_state':'Local + complete GT scene state; main user method',
                            'panodiffusion_fullerp':'Full GT RGB ERP encoded before latent mask',
                            'mvd':'original8; uncovered white regions are included'})
    pp=out/'protocol.json'
    if pp.exists():require(read(pp)==protocol, 'Protocol/input/model changed; choose a new --output')
    else:atomic_json(pp,protocol)
    inv=out/'input_inventory.json'
    if inv.exists():require(read(inv)==stats, 'Inputs changed; choose a new --output')
    else:atomic_json(inv,stats)
    cache=out/'features';cache.mkdir(exist_ok=True)
    matrices={};model=None
    for arm in ['reference',*args.arms]:
        feature_path=cache/(arm+'.npz')
        features,done=load_features(feature_path,ids)
        pending=np.flatnonzero(~done).tolist()
        print(f'{arm}: {int(done.sum())}/{len(ids)} cached; {len(pending)} pending',flush=True)
        if pending and model is None:
            model=AutoModel.from_pretrained(str(args.model_dir),local_files_only=True,use_safetensors=True,
                    torch_dtype=torch.float32,attn_implementation='eager').eval().to(args.device)
            require(model.config.hidden_size==768 and model.config.patch_size==14,'Wrong DINO architecture')
        if pending:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for start in range(0,len(pending),args.batch_size):
                    batch=pending[start:start+args.batch_size]
                    pixels=torch.from_numpy(np.stack(list(pool.map(preprocess,[sources[arm][ids[i]] for i in batch]))))
                    features[batch]=normalized_features(model,pixels,args.device)
                    done[batch]=True
                    save_features(feature_path,ids,features,done)
                    atomic_json(out/'progress.json',dict(current_method=arm,completed=int(done.sum()),total=len(ids)))
                    print(f'{arm}: {int(done.sum())}/{len(ids)}',flush=True)
        require(bool(done.all()),'Feature extraction incomplete')
        matrices[arm]=features
    summarize(out,ids,sources,args.arms,matrices,protocol)
    atomic_json(out/'COMPLETE.json',dict(complete=True,metric=METRIC,samples_per_method=len(ids),
                arms=args.arms,pilot=bool(args.limit),main_method='qwen_gt_state'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('download','preflight','run'))
    p.add_argument('--model-dir',type=Path,default=MODEL_DIR)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--arms',nargs='+',choices=tuple(SPECS),default=list(SPECS))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--limit',type=int,default=0,help='Separate pilot directory; 0 uses full923')
    args=p.parse_args()
    require(args.batch_size>0 and args.workers>0 and 0<=args.limit<=923,'Invalid batch/workers/limit')
    require(len(args.arms)==len(set(args.arms)),'Duplicate arms')
    args.model_dir=args.model_dir.absolute()
    if args.action=='download':download(args.model_dir);return
    ids,sources,manifests=collect(args.arms,args.limit)
    stats=inventory(sources,args.workers)
    if args.action=='preflight':
        print(json.dumps(dict(ready=True,samples_per_method=len(ids),methods={a:SPECS[a][0] for a in args.arms},
            paired_references_identical=True,unique_images=len(stats),model_downloaded=(args.model_dir/'DINO_MODEL.json').exists(),
            metric=METRIC,full_erp_input_size=list(SIZE)),indent=2,ensure_ascii=False));return
    out=args.output.absolute()
    if args.limit:out=out.with_name(out.name+f'_pilot{args.limit}')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluate(args,ids,sources,manifests,stats,out)


if __name__=='__main__':main()
