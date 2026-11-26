"""User-run joint10000 vs original A10000: six dev val views, 30 new images.

Two fresh sequential model processes on the same GPU. Every case uses the
historical A seed; no historical generated RGB is reused. GT RGB/masks are read
only after all generation. The wrong state is a sensitivity test, not an edit GT.
"""
import argparse
from collections import Counter,defaultdict
import copy
import fcntl
from pathlib import Path
import random
import statistics as st
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from ..build_polished_world import ROOT, read, atomic_json
from ..object_world.data import load_pack, identity, target_image
from ..id_binding_world.runtime import VERSION as A_VERSION
from ..grounded_world.old_panel_compare import OLD, BENCH, CASES, quality_views
from ..grounded_world.state_evaluate import select_objects
from ..native_world.condition_check import variants
from . import data as d, inference as e

OUTPUT=ROOT/'qwen_edit_pano/outputs/joint10000_vs_A10000_val6_v1'
MODELS=('A10000','joint10000')
MODES={'A10000':('world_off','full_correct','full_wrong'),
       'joint10000':('full_correct','full_wrong')}


def expanded_cases(rows,count):
    """Retain known6 then balance houses, independent of generated RGB/errors."""
    available=[r for r in rows if r['split']=='val']
    if not 6<=count<=len(available):raise ValueError(f'Use 6..{len(available)} validation images')
    result=list(CASES);byid={r['id']:r for r in available}
    if not all(sid in byid for _,sid in result):raise ValueError('Historical panel is not current validation')
    selected={sid for _,sid in result};counts=Counter(byid[sid]['scene_id'] for sid in selected)
    groups=defaultdict(list)
    for row in sorted(available,key=lambda r:r['id']):
        if row['id'] not in selected:groups[row['scene_id']].append(row['id'])
    rng=random.Random(20261111)
    for house in sorted(groups):rng.shuffle(groups[house])
    while len(result)<count:
        house=min((h for h in groups if groups[h]),key=lambda h:(counts[h],h))
        result.append(('additional_val',groups[house].pop()));counts[house]+=1
    return result


def prepare(samples=6,natural_only=False):
    plan,train=d.inputs();_,rows=load_pack(d.native.DEFAULT_PACK)
    byid={r['id']:r for r in rows};trainids={r['id'] for r in train}
    trainhouses={r['scene_id'] for r in train}
    finished=read(d.OUTPUT/'FINISHED.json');joint=Path(finished['checkpoint']).resolve()
    config=d.configuration(plan,False)
    if (finished['target']!=10000 or d.resume_step(joint,config)!=10000
            or not joint.is_relative_to(d.OUTPUT/'train')):
        raise ValueError('Need the completed formal joint10000, not an intermediate/smoke checkpoint')
    ac=read(OLD/'config.json')
    required=dict(version=A_VERSION,group='A',condition='full',smoke=False,
                  pano_lora_scale=.5,region_weight=.25,binding_weight=0.,
                  blocks=[20,40,59],width=256,pack_plan=plan)
    if any(ac.get(k)!=v for k,v in required.items()) or read(OLD/'COMPLETE.json')['step']!=10000:
        raise ValueError('Original A10000 checkpoint/configuration differs from the reviewed model')
    benchmark=read(BENCH/'plan.json')
    required_bench=dict(checkpoint=str(OLD),steps=28,cfg=4.,lora_scale=.5,
                        model=plan['base_snapshot'],base_checkpoint=plan['base_checkpoint'],prompt=plan['prompt'])
    if any(benchmark.get(k)!=v for k,v in required_bench.items()):
        raise ValueError('Historical A validation protocol differs from the frozen base/sampling settings')
    # Read provenance and original seeds, never historical generated image pixels.
    historical=read(BENCH/'GENERATION_COMPLETE.json')['sources']
    cases=[];states={}
    for label,sid in expanded_cases(rows,samples):
        row=byid[sid]
        if row['split']!='val' or sid in trainids or row['scene_id'] in trainhouses or sid not in benchmark['ids']:
            raise ValueError('Selected case is not building-disjoint validation in both experiments')
        original=read(Path(historical['gt_state'][sid]['image']).with_suffix('.json'))
        if not original['oracle'] or original['world_source']!=sid:
            raise ValueError('Historical A source is not this validation state')
        if natural_only:
            states[sid]=dict(correct=dict(id=sid,frame=row['frame'],objects=copy.deepcopy(row['objects'])),world_off=None)
            changes=None
        else:
            states[sid],changes=variants(row,plan['names'],plan['max_objects'])
        cases.append(dict(id=sid,label=label,split='val',seed=original['seed'],source=identity(row),changes=changes))
    if len(cases)!=samples or len({c['id'] for c in cases})!=samples:raise ValueError('Wrong validation panel size')
    paths={'A10000':OLD,'joint10000':joint};configs={'A10000':ac,'joint10000':config}
    workers={}
    for name in MODELS:
        arm='A10000' if name=='A10000' else 'joint';checkpoint=paths[name]
        checked=e.construct(arm,checkpoint,configs[name]);del checked
        modes=('world_off','full_correct') if name=='A10000' else ('full_correct',)
        modes=modes if natural_only else MODES[name]
        version=f'joint_vs_original_A10000_val{samples}_natural_v1' if natural_only else f'joint_vs_original_A10000_val{samples}_v1'
        workers[name]=dict(version=version,arm=arm,
            checkpoint=str(checkpoint),step=10000,
            checkpoint_files={n:d.stat(checkpoint/n) for n in ('config.json','COMPLETE.json','world.safetensors')},
            cases=cases,modes=list(modes),images=samples*len(modes),generation_steps=28,early_steps=9,
            height=plan['height'],width=2*plan['height'],prompt=plan['prompt'],negative_prompt=' ',
            text_cfg=4.,world_cfg_policy='both',pano_lora_scale=.5,padding_columns=plan['padding_columns'],
            base_snapshot=plan['base_snapshot'],base_checkpoint=plan['base_checkpoint'],
            GT_forward=False,GT_caption=False,hashes_computed=False,optimizer_steps=0,
            note='All active modes use all28 steps. Same Local/state/seed; fresh generation on the same GPU.')
    protocol=dict(version=version,cases=cases,workers=workers,images=sum(w['images'] for w in workers.values()),
        optimizer_steps=0,hashes_computed=False,GT_RGB_and_masks_enter_forward=False,
        note=f'{samples} development validation images, not a blind test. Full schedules only. '
             'Wrong-state RGB has no edited target; object recognition is not established by RGB MAE. '
             'Architecture/category/region policies differ; this is a practical model comparison, not a single-factor ablation.')
    # Preserve the original six-image protocol byte-for-byte in its existing directory.
    if samples==6 and not natural_only:
        protocol['note']='Six exposed development validation images, not a blind test. Full schedules only. '+\
            'Wrong-state RGB has no edited target; object recognition is not established by RGB MAE. '+\
            'Architecture/category/region policies differ; this is a practical model comparison, not a single-factor ablation.'
    else:
        protocol.update(selection=dict(seed=20261111,policy='retain historical6, then house-balanced seeded selection; no generated RGB selection',
            houses=dict(Counter(byid[c['id']]['scene_id'] for c in cases))),natural_only=natural_only)
    return plan,byid,states,configs,protocol


def checked_folder(output,protocol):
    output.mkdir(parents=True,exist_ok=True)
    if (output/'PROTOCOL.json').exists() and read(output/'PROTOCOL.json')!=protocol:
        raise ValueError('Output has another protocol; choose a new --output')
    atomic_json(output/'PROTOCOL.json',protocol)


def validate_records(output,protocol):
    if e.pending(output,protocol):raise ValueError('Render all scheduled images before scoring')
    execution=read(output/'EXECUTION.json')
    for case in protocol['cases']:
        for mode in protocol['modes']:
            r=read(output/case['id']/(mode+'.json'));wanted=e.expected(protocol,case,mode)
            if (r['execution']!=execution or r['actual_object_branch_calls']!=wanted['branch_calls']
                    or r['actual_cfg_calls']!=dict(policy='both',cond=28,uncond=28,disabled_uncond=0)
                    or r['schedule']!=[dict(step=i,world_enabled=i<wanted['enabled_steps']) for i in range(28)]):
                raise ValueError('Saved image runtime/actual World schedule differs from the requested protocol')
    return execution


def summarize(plan,byid,protocol,output):
    executions=[validate_records(output/name,protocol['workers'][name]) for name in MODELS]
    if executions[0]!=executions[1]:raise ValueError('Both models must use the same GPU UUID/runtime/placement')
    from qwen_edit_pano.paired_data import local_image
    from qwen_pano.caupano.world_view import local_rays,sample_erp
    h,w=plan['height'],2*plan['height']
    lat=np.pi/2-(np.arange(h,dtype=np.float32)+.5)/h*np.pi
    lon=(np.arange(w,dtype=np.float32)+.5)/w*2*np.pi-np.pi
    x=np.cos(lat[:,None])*np.sin(lon[None,:]);z=np.cos(lat[:,None])*np.cos(lon[None,:])
    y=np.broadcast_to(np.sin(lat[:,None]),(h,w))
    outside=~((z>0)&(np.abs(x)<=z)&(np.abs(y)<=z));area=np.cos(lat[:,None])*outside
    rows=[];sensitivity=[];natural={};controls={};object_support=[]
    for case in protocol['cases']:
        sid=case['id'];row=byid[sid];directory=output/'references'/sid;directory.mkdir(parents=True,exist_ok=True)
        # First access to GT RGB/instance support, after all model processes exit.
        gt=target_image(row).convert('RGB');gt.save(directory/'gt.png')
        local=local_image(identity(row)).convert('RGB');local.save(directory/'local.png')
        natural[sid]={'GT':directory/'gt.png','pano_only':output/'A10000'/sid/'world_off.png',
            'A10000_correct':output/'A10000'/sid/'full_correct.png',
            'joint10000_correct':output/'joint10000'/sid/'full_correct.png'}
        if all('full_wrong' in protocol['workers'][name]['modes'] for name in MODELS):
            controls[sid]={'GT':directory/'gt.png',**{name+'_'+mode:output/name/sid/(mode+'.png')
                for name in MODELS for mode in ('full_correct','full_wrong')}}
        target=np.asarray(gt,dtype=np.float32)/255
        local512=np.asarray(local.resize((512,512),Image.Resampling.BICUBIC),dtype=np.float32)/255
        chosen=select_objects(row)
        object_support.append(dict(id=sid,objects=[dict(instance_id=o['instance_id'],category_id=o['category_id'],
            category_name=plan['names'][str(o['category_id'])],supported_pixels=n) for n,slot,o,mask in chosen]))
        for name in MODELS:
            images={}
            for mode in protocol['workers'][name]['modes']:
                folder=output/name/sid
                with Image.open(folder/'local.png') as saved:
                    if not np.array_equal(np.asarray(saved.convert('RGB')),np.asarray(local)):
                        raise ValueError('Saved conditioning Local differs from the requested input')
                with Image.open(folder/(mode+'.png')) as im:
                    if im.size!=(w,h):raise ValueError('Wrong ERP dimensions')
                    pixels=np.asarray(im.convert('RGB'));images[mode]=pixels
                values=pixels.astype(np.float32)/255;error=np.abs(values-target).mean(-1);obj=[]
                for n,slot,o,mask in chosen:
                    if h%mask.shape[0] or w%mask.shape[1]:raise ValueError('Unsupported supervision-map resolution')
                    full=np.repeat(np.repeat(mask,h//mask.shape[0],axis=0),w//mask.shape[1],axis=1)
                    obj.append(float(error[full].mean()))
                # A wrong state has no corresponding target; do not score it as a valid oracle reconstruction.
                if mode!='full_wrong':
                    rows.append(dict(id=sid,label=case['label'],model=name,mode=mode,
                        Local_RGB_MAE=float(np.abs(sample_erp(values,local_rays(512))-local512).mean()),
                        outside_Local_sphere_RGB_MAE=float((error*area).sum()/area.sum()),
                        selected_instance_RGB_MAE=st.mean(obj) if obj else None,
                        selected_instances=len(obj)))
            if 'full_wrong' in images:
                correct=images['full_correct'];wrong=images['full_wrong']
                error=np.abs(correct.astype(np.float32)-wrong.astype(np.float32)).mean(-1)/255
                sensitivity.append(dict(id=sid,model=name,changed_objects=len(case['changes']['changes']),
                    exact_pixels_equal=bool(np.array_equal(correct,wrong)),changed_RGB_values=int(np.count_nonzero(correct!=wrong)),
                    all_RGB_MAE=float(error.mean()),outside_Local_sphere_RGB_MAE=float((error*area).sum()/area.sum())))
    aggregate=[]
    for name,mode in (('A10000','world_off'),('A10000','full_correct'),('joint10000','full_correct')):
        subset=[r for r in rows if (r['model'],r['mode'])==(name,mode)]
        aggregate.append(dict(model=name,mode=mode,cases=len(subset),**{k:st.mean(r[k] for r in subset if r[k] is not None)
            if any(r[k] is not None for r in subset) else None
            for k in ('Local_RGB_MAE','outside_Local_sphere_RGB_MAE','selected_instance_RGB_MAE')}))
    atomic_json(output/'METRICS.json',dict(rows=rows,aggregate=aggregate,sensitivity=sensitivity,
        object_support=object_support,execution=executions[0],hashes_computed=False,
        note='RGB differences are auxiliary reconstruction/sensitivity diagnostics, not category/location correctness. '
             'Instance metrics use up to3 supported, offscreen major categories per case; masks never enter generation.'))
    quality_views(natural,output/'quality_views','GT | Panorama-only | original A10000 | joint10000. '
        'Same historical validation Local, state, seed, frozen Panorama LoRA0.5, CFG4,28steps. All active World steps enabled.')
    if controls:
        quality_views(controls,output/'state_views','GT | A correct/wrong | joint correct/wrong. '
            'Only offscreen categories/centers change. Wrong states test sensitivity; GT is only the original reference.')
    images=sum(len(wp['cases'])*len(wp['modes']) for wp in protocol['workers'].values())
    atomic_json(output/'COMPLETE.json',dict(images=images,val_images=len(protocol['cases']),optimizer_steps=0,
        correct_vs_wrong='full28 for both models' if controls else 'not requested',same_GPU_runtime_verified=True,
        visualization=str(output/'quality_views/quality.html'),
        state_visualization=str(output/'state_views/quality.html') if controls else None))
    print(dict(complete=True,images=images,visualization=str(output/'quality_views/quality.html'),aggregate=aggregate),flush=True)


def run(output,preflight=False,worker=None,summary_only=False,samples=6,natural_only=False):
    torch.set_num_threads(4);plan,byid,states,configs,protocol=prepare(samples,natural_only)
    if worker:
        if read(output/'PROTOCOL.json')!=protocol:raise ValueError('Worker protocol differs from driver')
        folder=output/worker;wp=protocol['workers'][worker];checked_folder(folder,wp)
        for case in wp['cases']:
            directory=folder/case['id'];directory.mkdir(exist_ok=True)
            atomic_json(directory/'input_states.json',states[case['id']])
        required=read(output/'EXECUTION.json') if (output/'EXECUTION.json').is_file() else None
        e.render(plan,byid,states,configs[worker],wp,folder,required_execution=required)
        execution=validate_records(folder,wp)
        if required is not None and execution!=required:raise ValueError('Worker GPU/runtime differs')
        atomic_json(output/'EXECUTION.json',execution)
        return
    with (output/'DRIVER.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);checked_folder(output,protocol)
        pending={name:len(e.pending(output/name,protocol['workers'][name])) for name in MODELS}
        print(dict(images=protocol['images'],val_images=samples,pending=pending,preflight=preflight,
            checkpoints={name:p['checkpoint'] for name,p in protocol['workers'].items()},
            training=False,GT_RGB_and_masks_enter_forward=False,hashes_computed=False),flush=True)
        if preflight:return
        if not summary_only:
            for name in MODELS:
                if pending[name]:subprocess.run([sys.executable,'-u','-m',__package__+'.compare_a',
                    '--output',str(output),'--worker',name,'--samples',str(samples),
                    *(['--natural-only'] if natural_only else [])],check=True)
                execution=validate_records(output/name,protocol['workers'][name])
                if (output/'EXECUTION.json').exists() and read(output/'EXECUTION.json')!=execution:
                    raise ValueError('Saved comparison used another GPU/runtime')
                atomic_json(output/'EXECUTION.json',execution)
        summarize(plan,byid,protocol,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path);p.add_argument('--preflight',action='store_true')
    p.add_argument('--samples',type=int,default=6);p.add_argument('--natural-only',action='store_true')
    p.add_argument('--summarize-only',action='store_true')
    p.add_argument('--worker',choices=MODELS,help=argparse.SUPPRESS)
    a=p.parse_args()
    default=OUTPUT if a.samples==6 and not a.natural_only else ROOT/f'qwen_edit_pano/outputs/joint10000_vs_A10000_val{a.samples}{"_natural" if a.natural_only else ""}_v1'
    output=(a.output or default).resolve();allowed=ROOT/'qwen_edit_pano/outputs'
    if output==allowed or not output.is_relative_to(allowed):raise ValueError('Use a separate directory below outputs')
    output.mkdir(parents=True,exist_ok=True)
    run(output,a.preflight,a.worker,a.summarize_only,a.samples,a.natural_only)


if __name__=='__main__':main()
