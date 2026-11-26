"""User-run frozen Panorama: Local alone versus Local + named predicted ERP."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import gc
import html
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from ..build_polished_world import ROOT,read,atomic_json
from . import VERSION
from .layout import POLICY,named_objects,draw_layout

CATALOG=ROOT/'research/audits/native_layout_inputs_2026-11-15/INPUTS.jsonl'
OUTPUT=ROOT/'qwen_edit_pano/outputs/native_local_ERP_reference_dev6_v1'
BASE=ROOT/'qwen_edit_pano/outputs/paired_full_63637/checkpoint-epoch015'
ARMS=('pano_only','pano_layout')
PROMPT=('Expand the photograph in Picture 1 into a complete 360-degree equirectangular panorama, '
    'with width twice the height. Preserve its visible scene and keep the input viewing direction '
    'at the center of the panorama. If a labelled ERP layout reference is supplied, use its named '
    'objects and their positions to guide the surroundings. The center of an ERP is forward and '
    'its left and right edges meet behind the camera. Colored boxes and their connected names '
    'are approximate object-layout guides, not object surfaces or materials; blank areas are unspecified. '
    'Create a photorealistic panorama without diagram panels, colored lines, boxes, grids, or text labels.')


def stat(path):
    p=Path(path);s=p.stat()
    return dict(path=str(p.resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns)


def select(records,n):
    special=[r for r in records if r['collection']=='anchored_scm_v6']
    if len(special)!=1:raise ValueError('Expected the one reviewed v6 input bundle')
    chosen=special.copy();seen={chosen[0]['id']};groups=defaultdict(list)
    for row in sorted(records,key=lambda r:r['id']):
        if row['collection']=='cross_building70_current' and row['id'] not in seen:
            groups[row['id'].split('_')[0]].append(row)
    if not 1<=n<=1+sum(len(rs) for rs in groups.values()):raise ValueError('Invalid distinct sample count')
    rng=random.Random(20261115)
    for house in sorted(groups):rng.shuffle(groups[house])
    counts={h:0 for h in groups};counts[chosen[0]['id'].split('_')[0]]=1
    while len(chosen)<n:
        house=min((h for h in groups if groups[h]),key=lambda h:(counts[h],h))
        row=groups[house].pop();chosen.append(row);seen.add(row['id']);counts[house]+=1
    if len(seen)!=n:raise ValueError('Repeated input IDs across versions')
    return chosen


def prepare(output,n):
    source=[json.loads(line) for line in CATALOG.open() if line.strip()]
    selected=select(source,n);pano=read(BASE/'pano_config.json')
    if pano['conditioning']!='edit2511_native_local_rgb_face2_v1' or pano['height']!=1024 or pano['width']!=2048:
        raise ValueError('Frozen Panorama input/resolution contract differs')
    cases=[]
    for index,row in enumerate(selected):
        state=read(Path(row['state']));labels=read(Path(row['labels']))
        if state['id']!=row['id']:raise ValueError('State/input ID mismatch')
        objects=named_objects(state,labels)
        if {x['id'] for x in objects}!={x['id'] for x in labels}:raise ValueError('Labels and final objects differ')
        folder=output/'inputs'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        contract=dict(policy=POLICY,state=stat(row['state']),labels=stat(row['labels']),objects=objects)
        png=folder/'layout_named.png';meta=folder/'LAYOUT.json'
        if meta.exists():
            saved=read(meta)
            if saved['contract']!=contract:raise ValueError('Prepared layout changed; choose a new output')
        else:
            image,details=draw_layout(objects);tmp=folder/'layout_named.tmp.png';image.save(tmp);tmp.replace(png)
            atomic_json(meta,dict(contract=contract,**details))
        with Image.open(png) as image:
            if image.size!=(2048,1024):raise ValueError('Wrong layout dimensions')
            image.verify()
        with Image.open(row['local_rgb']) as local:
            local.convert('RGB')  # Decode the existing Local; never edit/replace it.
        cases.append(dict(id=row['id'],collection=row['collection'],seed=20261115+index,
            local=stat(row['local_rgb']),state=stat(row['state']),labels=stat(row['labels']),
            layout=stat(png),layout_metadata=stat(meta),objects=len(objects),hfov_degrees=row['hfov_degrees']))
    architecture=read(Path(pano['base_snapshot'])/'transformer/config.json')
    protocol=dict(version=VERSION,cases=cases,arms=list(ARMS),images=n*2,
        base_snapshot=pano['base_snapshot'],base_checkpoint=str(BASE),
        base_files={name:stat(BASE/name) for name in ('pano_config.json','pytorch_lora_weights.safetensors','COMPLETE.json')},
        height=1024,width=2048,padding_columns=pano['padding_columns'],latent_channels=architecture['in_channels']//4,
        prompt=PROMPT,negative_prompt=' ',steps=28,text_cfg=4.,pano_lora_scale=.5,
        initial_noise='explicit same CPU BF16 unpadded packed tensor per case, cloned for each arm',
        scene_specific_text=False,completion_reason=False,GT_images=False,GT_masks=False,World_adapter=False,
        training_steps=0,hashes_computed=False,selection='v6 example then seeded house-balanced final cross-building states; no RGB quality selection',
        baseline='one native reference: Local',comparison='two native references: Local + freshly named ERP',
        note='Predicted states are hypotheses; visual comparison is not a state-control or causal certification')
    if (output/'PROTOCOL.json').exists() and read(output/'PROTOCOL.json')!=protocol:
        raise ValueError('Output protocol/source changed; use a new --output')
    atomic_json(output/'PROTOCOL.json',protocol)
    atomic_json(output/'PREPARED.json',dict(version=VERSION,cases=n,images=n*2,GPU=False,
        references=[str(output/'inputs'/c['id']/'layout_named.png') for c in cases]))
    import os
    preview=['<!doctype html><meta charset="utf-8"><title>Prepared Local and named ERP references</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%}.local{max-width:300px}article{margin:28px 0}</style>',
        '<h1>Prepared input images</h1><p>Original Local and newly drawn named ERP. Predicted geometry is unchanged; no generation has been performed by this preparation.</p>']
    for case in cases:
        local=os.path.relpath(case['local']['path'],output);layout=os.path.relpath(case['layout']['path'],output)
        preview.append('<article><h2>'+html.escape(case['id'])+'</h2><img class="local" src="'+html.escape(local,quote=True)+'">'+
            '<p>Named ERP reference</p><img src="'+html.escape(layout,quote=True)+'"></article>')
    (output/'input_preview.html').write_text(''.join(preview))
    return protocol


def expected(protocol,case,arm):
    return dict(version=VERSION,id=case['id'],seed=case['seed'],arm=arm,source=case,
        prompt=protocol['prompt'],negative_prompt=protocol['negative_prompt'],steps=protocol['steps'],
        text_cfg=protocol['text_cfg'],pano_lora_scale=protocol['pano_lora_scale'],
        base_snapshot=protocol['base_snapshot'],base_checkpoint=protocol['base_checkpoint'],base_files=protocol['base_files'],
        reference_images=1 if arm=='pano_only' else 2,World_adapter=False,scene_specific_text=False)


def pending(output,protocol):
    result=[]
    for case in protocol['cases']:
        for arm in ARMS:
            stem=output/'generation'/case['id']/arm;meta=stem.with_suffix('.json');png=stem.with_suffix('.png')
            if meta.exists():
                row=read(meta)
                if any(row.get(k)!=v for k,v in expected(protocol,case,arm).items()):
                    raise ValueError('Saved inference has another input/protocol')
                if not (output/'EXECUTION.json').exists() or row['execution']!=read(output/'EXECUTION.json'):
                    raise ValueError('Saved inference GPU/runtime differs')
                validate_observation(row['observed'],1 if arm=='pano_only' else 2,protocol['steps'])
            if not (png.exists() and meta.exists()):result.append((case,arm))
    return result


def initial_noise(protocol,seed):
    # Matches native _pack_latents layout, before the inherited target-only padding.
    h,w=protocol['height']//8,protocol['width']//8;c=protocol['latent_channels']
    z=torch.randn((1,1,c,h,w),generator=torch.Generator(device='cpu').manual_seed(seed),dtype=torch.bfloat16)
    return z.view(1,1,c,h//2,2,w//2,2).permute(0,1,3,5,2,4,6).reshape(1,(h//2)*(w//2),c*4)


def validate_observation(observed,nrefs,steps):
    if (observed['cfg_calls']!=dict(cond=steps,uncond=steps) or observed['forward_calls']!=2*steps
            or observed['reference_counts']!=[nrefs] or observed['first_target_matches_explicit_noise'] is not True
            or observed['VL_image_counts']!=[nrefs,nrefs]):
        raise ValueError('Actual native image/CFG/noise observations do not match the requested two-arm comparison')


class NativeProbe:
    """Observe native inputs, never replace a forward output or insert World."""
    def __init__(self,pipe):
        self.pipe=pipe;self.model=pipe.transformer;self.original=self.model.cache_context
        self.had_instance='cache_context' in self.model.__dict__;self.instance=self.model.__dict__.get('cache_context')
        @contextmanager
        def counted(name):
            if name not in ('cond','uncond'):raise ValueError('Unexpected CFG context')
            self.cfg[name]+=1
            with self.original(name):yield
        self.model.cache_context=counted
        self.handles=[self.model.register_forward_pre_hook(self.before,with_kwargs=True),
            pipe.text_encoder.register_forward_pre_hook(self.text_before,with_kwargs=True)]

    def reset(self,noise,height,width,padding):
        from qwen_edit_pano.circular import pad_columns
        self.noise=pad_columns(noise,height//16,width//16,padding) if padding else noise
        self.cfg=dict(cond=0,uncond=0);self.calls=0;self.refs=set();self.shapes=[];self.vl=[];self.noise_ok=None

    def text_before(self,module,args,kwargs):
        grid=kwargs.get('image_grid_thw')
        self.vl.append(0 if grid is None else int(grid.shape[0]))

    def before(self,module,args,kwargs):
        shapes=kwargs['img_shapes'];shape=shapes[0]
        if any(s!=shape for s in shapes) or len(shape)<2:raise ValueError('Unexpected native multi-reference shapes')
        target=math.prod(shape[0]);x=kwargs['hidden_states']
        if x.shape[1]!=sum(math.prod(s) for s in shape):raise ValueError('Target/reference boundary differs')
        self.calls+=1;self.refs.add(len(shape)-1)
        if self.calls==1:
            self.noise_ok=torch.equal(x[:,:target].detach().cpu(),self.noise)
            self.shapes=[list(s) for s in shape]

    def result(self):
        return dict(cfg_calls=self.cfg,forward_calls=self.calls,reference_counts=sorted(self.refs),
            first_target_matches_explicit_noise=self.noise_ok,VL_image_counts=self.vl,first_image_shapes=self.shapes)

    def close(self):
        for h in self.handles:h.remove()
        if self.had_instance:self.model.cache_context=self.instance
        else:del self.model.cache_context
        self.noise=None


def render(output,protocol):
    jobs=pending(output,protocol)
    if not jobs:return
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from ..scaled_world.binding import apply_scale,check_scale
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.inference_state import enforce_inference_eval
    require_cuda('native_local_layout_reference',output)
    props=torch.cuda.get_device_properties(0)
    signature=dict(gpu=torch.cuda.get_device_name(0),uuid=str(props.uuid),torch=torch.__version__,cuda=torch.version.cuda,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32)
    if (output/'EXECUTION.json').exists() and read(output/'EXECUTION.json')['signature']!=signature:
        raise ValueError('Resume requires the same GPU UUID/runtime; use a new --output on another GPU')
    vae=AutoencoderKLQwenImage.from_pretrained(protocol['base_snapshot'],subfolder='vae',torch_dtype=torch.float32,
        local_files_only=True,low_cpu_mem_usage=True)
    pipe=PairedPanoPipeline.from_pretrained(protocol['base_snapshot'],vae=vae,torch_dtype=torch.bfloat16,
        local_files_only=True,low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32)
    pipe.load_lora_weights(protocol['base_checkpoint'],weight_name='pytorch_lora_weights.safetensors',
        adapter_name='pano',local_files_only=True,use_safetensors=True)
    apply_scale(pipe.transformer,.5,'pano');pipe.enable_pano(protocol['padding_columns'])
    if getattr(pipe.transformer,'_oracle_world_attached',False):raise ValueError('No custom World may be attached')
    for module in (pipe.transformer,pipe.vae,pipe.text_encoder):
        enforce_inference_eval(module);module.requires_grad_(False)
    atomic_json(output/'PANO_SCALE.json',check_scale(pipe.transformer,.5,'pano'))
    memory=configure_pipeline_memory(pipe,output);execution=dict(signature=signature,memory=memory['mode'])
    if (output/'EXECUTION.json').exists() and read(output/'EXECUTION.json')!=execution:
        raise ValueError('Resume inference placement changed; use a new --output')
    atomic_json(output/'EXECUTION.json',execution)
    probe=NativeProbe(pipe)
    try:
        for index,(case,arm) in enumerate(jobs,1):
            tick=time.monotonic();folder=output/'generation'/case['id'];folder.mkdir(parents=True,exist_ok=True)
            noise=initial_noise(protocol,case['seed'])
            probe.reset(noise,protocol['height'],protocol['width'],protocol['padding_columns'])
            with Image.open(case['local']['path']) as image:local=image.convert('RGB')
            if arm=='pano_only':images=local
            else:
                with Image.open(case['layout']['path']) as image:layout=image.convert('RGB')
                images=[local,layout]
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result=pipe(image=images,prompt=protocol['prompt'],negative_prompt=' ',height=protocol['height'],width=protocol['width'],
                    num_inference_steps=protocol['steps'],true_cfg_scale=protocol['text_cfg'],
                    generator=torch.Generator(device='cpu').manual_seed(case['seed']),latents=noise.clone()).images[0]
            observed=probe.result();validate_observation(observed,1 if arm=='pano_only' else 2,protocol['steps'])
            timesteps=pipe.scheduler.timesteps.detach().float().cpu().tolist()
            other=folder/(('pano_layout' if arm=='pano_only' else 'pano_only')+'.json')
            if other.exists() and read(other)['timesteps']!=timesteps:raise ValueError('Sampling timesteps differ between arms')
            if result.size!=(2048,1024):raise ValueError('Wrong generated ERP resolution')
            tmp=folder/(arm+'.tmp.png');result.save(tmp);tmp.replace(folder/(arm+'.png'))
            atomic_json(folder/(arm+'.json'),dict(**expected(protocol,case,arm),execution=execution,observed=observed,
                timesteps=timesteps,seconds=time.monotonic()-tick,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3))
            print(dict(stage='native_layout_render',completed=index,total=len(jobs),id=case['id'],arm=arm,
                seconds=time.monotonic()-tick,observed=observed),flush=True)
            del images,noise,result;gc.collect()
    finally:probe.close()
    del pipe,vae;gc.collect();torch.cuda.empty_cache()


def summarize(output,protocol):
    if pending(output,protocol):raise ValueError('Finish both arms before comparison')
    from ..grounded_world.old_panel_compare import quality_views
    from qwen_pano.caupano.world_view import local_rays,sample_erp
    sources={};metrics=[];cards=[]
    for case in protocol['cases']:
        sid=case['id'];folder=output/'generation'/sid
        sources[sid]={'predicted_layout':case['layout']['path'],**{arm:str(folder/(arm+'.png')) for arm in ARMS}}
        with Image.open(case['local']['path']) as image:
            local=np.asarray(image.convert('RGB').resize((512,512),Image.Resampling.BICUBIC),dtype=np.float32)/255
        pixels={}
        for arm in ARMS:
            with Image.open(folder/(arm+'.png')) as image:
                if image.size!=(2048,1024):raise ValueError('Invalid generated image dimensions')
                pixels[arm]=np.asarray(image.convert('RGB'),dtype=np.float32)/255
            metrics.append(dict(id=sid,arm=arm,Local_RGB_MAE=float(np.abs(sample_erp(pixels[arm],local_rays(512))-local).mean())))
        difference=float(np.abs(pixels[ARMS[0]]-pixels[ARMS[1]]).mean())
        cards.append(dict(id=sid,Local=str(case['local']['path']),layout=case['layout']['path'],output_pixel_difference=difference))
    quality_views(sources,output/'quality_views','Predicted named ERP layout | frozen Panorama Local-only | same model Local+layout. '
        'Same fixed prompt, explicit initial noise, CFG4,28steps, Panorama LoRA0.5; no World, per-scene caption or GT. '
        'Layout is a hypothesis, not a GT photograph. Changes do not certify correct object placement.')
    import os
    body=['<!doctype html><meta charset="utf-8"><title>Local + ERP reference comparison</title>',
        '<style>body{font:16px system-ui;margin:24px}img{max-width:100%;height:auto}article{margin:30px 0} .local{max-width:320px}</style>',
        '<h1>Local-only / Local + named ERP reference</h1><p>Same frozen Panorama LoRA0.5, prompt and initial noise; no custom World or scene description.</p>',
        '<p><a href="quality_views/quality.html">ERP and all six rectilinear faces</a></p>']
    for card in cards:
        sid=card['id'];local=os.path.relpath(card['Local'],output)
        body.append('<article><h2>'+html.escape(sid)+'</h2><p>Original Local</p><img class="local" src="'+html.escape(local,quote=True)+'">'+
            '<p>Named layout / Local-only / Local+layout</p><a href="quality_views/'+sid+'/erp.jpg"><img loading="lazy" src="quality_views/'+sid+'/erp.jpg"></a></article>')
    (output/'index.html').write_text(''.join(body))
    atomic_json(output/'METRICS.json',dict(rows=metrics,cases=cards,
        note='Local RGB reconstruction and output change only; no GT layout/recognition/causal metric'))
    atomic_json(output/'COMPLETE.json',dict(version=VERSION,images=protocol['images'],cases=len(cards),
        native_reference_counts_verified=True,explicit_target_noise_verified=True,
        training=False,World_adapter=False,scene_specific_text=False,visualization=str(output/'index.html')))
    print(dict(complete=True,images=protocol['images'],visualization=str(output/'index.html')),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT);p.add_argument('--samples',type=int,default=6)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--summarize-only',action='store_true')
    a=p.parse_args();torch.set_num_threads(4);output=a.output.resolve();allowed=ROOT/'qwen_edit_pano/outputs'
    if output==allowed or not output.is_relative_to(allowed):raise ValueError('Use a separate directory below outputs')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'RUN.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);protocol=prepare(output,a.samples)
        print(dict(cases=a.samples,images=protocol['images'],pending=len(pending(output,protocol)),prepare_only=a.prepare_only,
            scene_specific_text=False,World_adapter=False,output=str(output)),flush=True)
        if a.prepare_only:return
        if not a.summarize_only:render(output,protocol)
        summarize(output,protocol)


if __name__=='__main__':main()
