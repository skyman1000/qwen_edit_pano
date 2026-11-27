"""One resident CLIP-B16 model, full ERP + the same dataset caption, seven methods."""
import fcntl
import importlib.metadata
import math
from pathlib import Path

from research.world_evaluation import adapter4400_val923 as b

MODEL = Path('/data-nfs/gpu1-2/u13529658780/.cache/huggingface/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3')
POLICY = 'ViT-B/16; full ERP bicubic resize224x224; resize=False, center_crop=False; unchanged panorama caption, no prefix; 77 tokens EOS; 100*max(cosine,0); HF fp32'
PACKAGES = ['torch','transformers','Pillow','numpy']


def model_files():
    return {p.name:[p.stat().st_size,p.stat().st_mtime_ns,b.data.sha(p) if p.suffix=='.json' else None]
            for p in sorted(MODEL.iterdir()) if p.is_file()}


def versions(): return {p:importlib.metadata.version(p) for p in PACKAGES}


def record_path(out,arm,sid): return out/'records'/arm/(sid+'.json')


def prepare(root,p):
    out = root/'clip'; out.mkdir(exist_ok=True)
    old = b.data.read(b.ROOT/'research/outputs/panorama_text_alignment_val923_v5_single/plan.json')
    plan = dict(ids=p['ids'],images={a:p['images'][a] for a in b.METHODS},captions=p['captions'],
        clip_model=str(MODEL),clip_model_files=model_files(),clip_versions=versions(),policy=POLICY,
        source_plan_sha256=b.data.sha(root/'plan.json'))
    b.data.require(plan['clip_model_files']==old['clip_model_files'] and plan['clip_versions']==old['clip_versions'], 'CLIP model/environment changed')
    if (out/'plan.json').exists(): b.data.require(b.data.read(out/'plan.json')==plan,'Frozen CLIP protocol changed')
    else: b.save(out/'plan.json',plan)
    return out,plan


def validate_record(row,sid,arm):
    b.data.require((row['id'],row['arm'],row['metric'])==(sid,arm,'clipscore'), 'CLIP cache identity differs')
    value=row['result']['score']
    b.data.require(isinstance(value,(float,int)) and math.isfinite(value) and 0<=value<=100.001,'Invalid CLIP score')
    return value


def reuse(root,p):
    out,plan = prepare(root,p); count = 0
    parents = sorted((b.ROOT/'research/outputs').glob('panorama_text_alignment_val923_v5*'))+[b.OLD919/'text']
    for parent in parents:
        if not (parent/'plan.json').exists(): continue
        old = b.data.read(parent/'plan.json')
        if (old.get('clip_model')!=plan['clip_model'] or old.get('clip_model_files')!=plan['clip_model_files']
            or old.get('clip_versions')!=plan['clip_versions'] or old.get('protocol',{}).get('clip')!=POLICY): continue
        codes = old.get('code_sha256',{})
        required = [b.ROOT/'research/world_evaluation/panorama_text_alignment_metrics.py', b.ROOT/'DiT360/evaluation/metrics/clip_score.py']
        if any(codes.get(str(path))!=b.data.sha(path) for path in required): continue
        for arm in b.METHODS:
            alias = 'qwen_finetuned' if arm=='finetuned' and 'qwen_finetuned' in old['images'] else arm
            if alias not in old['images']: continue
            for source in (parent/'records'/alias).glob('*/clipscore.json'):
                sid=source.parent.name
                if sid not in plan['captions'] or old['captions'][sid]!=plan['captions'][sid]: continue
                path=plan['images'][arm][sid]; st=p['input_stats'][path]
                if old['source_stats'][alias][sid]!=dict(path=path,bytes=st['bytes'],mtime_ns=st['mtime_ns']): continue
                r=b.data.read(source); validate_record(r,sid,alias)
                target=record_path(out,arm,sid)
                if target.exists(): continue
                r.update(arm=arm,reused_from=str(source)); b.save(target,r); count+=1
    b.save(out/'reuse_latest.json',dict(copied_records=count))
    summarize(root,p)


def full_erp_pixels(image,processor):
    from PIL import Image
    b.data.require(image.width==2*image.height,'Expected full2:1 ERP')
    full=image.resize((224,224),Image.Resampling.BICUBIC)
    return processor(images=full,do_resize=False,do_center_crop=False,return_tensors='pt')['pixel_values']


def summarize(root,p,methods=None):
    from research.world_evaluation.adapter4400_val923_summary import write_csv
    methods = b.METHODS if methods is None else methods
    out=root/'clip'; rows=[]
    for arm in methods:
        values=[]
        for sid in p['ids']:
            path=record_path(out,arm,sid)
            if path.exists(): values.append(validate_record(b.data.read(path),sid,arm))
        rows.append(dict(metric='CLIPScore-ERP-B16',method=arm,expected=len(p['ids']),finished=len(values),
            mean=sum(values)/len(values) if values else None))
    write_csv(out/'summary.csv',rows)
    b.save(out/'COMPLETE.json',dict(complete=all(r['finished']==r['expected'] for r in rows),samples=len(p['ids']),
        methods=methods,policy=POLICY))


def run(args):
    root,p=b.load(args); out,plan=prepare(root,p)
    score_images(out,plan,b.METHODS)
    summarize(root,p)


def score_images(out,plan,methods):
    with (out/'.clip.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if all(record_path(out,a,s).exists() for a in methods for s in plan['ids']):
            return
        import torch
        from PIL import Image
        from qwen_edit_pano.evolution.metrics.clip_score import local_clip_factory,encode_text,cosine_score
        b.data.require(torch.cuda.is_available(),'Allocate a Slurm GPU')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        model,processor=local_clip_factory(plan['clip_model'])()
        model=model.float().cuda().eval()
        b.data.require(model.config.vision_config.patch_size==16 and model.config.vision_config.image_size==224
            and model.config.text_config.max_position_embeddings==77, 'Wrong CLIP configuration')
        with torch.inference_mode():
            for i,sid in enumerate(plan['ids'],1):
                pending=[a for a in methods if not record_path(out,a,sid).exists()]
                if not pending: continue
                text,audit=encode_text(processor,plan['captions'][sid],77)
                feature=model.get_text_features(**{k:v.cuda() for k,v in text.items()}).float()
                for arm in pending:
                    with Image.open(plan['images'][arm][sid]) as im: pixels=full_erp_pixels(im.convert('RGB'),processor)
                    image=model.get_image_features(pixel_values=pixels.cuda()).float()
                    score=float(cosine_score(image,feature).item())
                    row=dict(id=sid,arm=arm,metric='clipscore',result=dict(score=score,text_audit=audit))
                    validate_record(row,sid,arm); b.save(record_path(out,arm,sid),row)
                print(f'CLIP fullERP {i}/{len(plan["ids"])}: {len(pending)} methods',flush=True)
