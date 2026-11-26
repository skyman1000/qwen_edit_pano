"""User-run early/full inference on two fixed development views, no training."""
import argparse
import fcntl
import gc
from pathlib import Path
import time

import torch
from safetensors.torch import load_file

from ..build_polished_world import ROOT, read, atomic_json
from ..object_world.data import load_pack, identity, tensorize, target_image
from ..native_world import data as native
from ..native_world.condition_check import variants
from ..native_world.evaluate import make_world as native_world
from ..grounded_world.cfg_policy import world_cfg_policy
from ..grounded_world.old_panel_compare import quality_views
from .runtime import WorldBranch
from .schedule import WorldSchedule
from . import data as d

MODES=('full_correct','early_correct','early_wrong','world_off')
IDS=('82sE5b5pLXE_1cff77491b994646b1614e45c8fef2e7',
     'zsNo4HB9uLZ_aabf649f606a48a1b16d5bdcd5970602')


def construct(arm, checkpoint, config):
    state=load_file(str(checkpoint/'world.safetensors'),device='cpu')
    if not all(torch.isfinite(t).all() for t in state.values()):raise ValueError('Nonfinite checkpoint')
    if arm in ('native','A10000'):
        return native_world('native10000' if arm=='native' else arm,state,config)
    world=WorldBranch(3072,d.load_features(),tuple(config['blocks']),config['width'],config['heads'])
    world.load_state_dict(state,strict=True)
    return world


def prepare(arm, root, checkpoint, early_steps, path_probe=False):
    plan,_=native.inputs();_,rows=load_pack(native.DEFAULT_PACK);byid={r['id']:r for r in rows}
    if arm=='native':
        checkpoint=checkpoint or Path(read(native.OUTPUT/'FINISHED.json')['checkpoint'])
        config=native.configuration(plan,False);step=native.resume_step(checkpoint,config)
    else:
        config=d.configuration(plan,False)
        checkpoint=checkpoint or d.latest(root/'train',config)
        if checkpoint is None:raise ValueError('No completed joint checkpoint exists yet')
        step=d.resume_step(checkpoint,config)
    checkpoint=checkpoint.resolve()
    # Reject malformed weights on CPU before loading the expensive pipeline.
    checked=construct(arm,checkpoint,config)
    del checked
    old=read(native.OUTPUT/'condition_check/train3-val3-step10000-v1/PROTOCOL.json')
    cases=[];states={}
    for sid in IDS:
        saved=next(c for c in old['cases'] if c['id']==sid);row=byid[sid]
        if identity(row)!=saved['source']:raise ValueError('Development panel source/alignment changed')
        values,changes=variants(row,plan['names'],plan['max_objects'])
        cases.append(dict(id=sid,split=row['split'],seed=saved['seed'],source=identity(row),changes=changes))
        states[sid]=values
    protocol=dict(version='early_joint_world_fixed_dev2_v1',arm=arm,checkpoint=str(checkpoint),step=step,
        checkpoint_files={n:d.stat(checkpoint/n) for n in ('config.json','COMPLETE.json','world.safetensors')},
        cases=cases,modes=list(MODES),images=8,generation_steps=28,early_steps=early_steps,
        height=plan['height'],width=2*plan['height'],prompt=plan['prompt'],negative_prompt=' ',
        text_cfg=4.,world_cfg_policy='both',pano_lora_scale=.5,padding_columns=plan['padding_columns'],
        base_snapshot=plan['base_snapshot'],base_checkpoint=plan['base_checkpoint'],
        GT_forward=False,GT_caption=False,hashes_computed=False,optimizer_steps=0,
        note='Two fixed development views (one train, one val); not a blind benchmark. '
             'Wrong state only changes fully offscreen categories/centers; not an editing GT.')
    if path_probe:
        from .path_probe import VERSION as probe_version
        if arm!='joint':raise ValueError('Image path scale probe is for joint World only')
        protocol['path_probe']=probe_version
    return plan,byid,states,config,protocol


def expected(protocol, case, mode):
    active=28 if mode in ('full_correct','full_wrong') else 0 if mode=='world_off' else protocol['early_steps']
    value=dict(protocol_version=protocol['version'],arm=protocol['arm'],checkpoint=protocol['checkpoint'],
        checkpoint_files=protocol['checkpoint_files'],id=case['id'],source=case['source'],seed=case['seed'],
        mode=mode,enabled_steps=active,steps=28,text_cfg=4.,pano_lora_scale=.5,
        branch_calls={str(i):2*active for i in (20,40,59)},GT_forward=False)
    if protocol.get('path_probe'):value['path_probe_version']=protocol['path_probe']
    return value


def pending(output, protocol):
    jobs=[]
    for case in protocol['cases']:
        for mode in protocol.get('modes',MODES):
            folder=output/case['id'];png=folder/(mode+'.png');meta=folder/(mode+'.json')
            if png.is_file() and meta.is_file():
                saved=read(meta)
                if any(saved.get(k)!=v for k,v in expected(protocol,case,mode).items()):
                    raise ValueError('Existing inference has different conditions: '+str(meta))
            else:jobs.append((case,mode))
    return jobs


def render(plan, byid, states, config, protocol, output, required_execution=None):
    jobs=pending(output,protocol)
    if not jobs:return
    from ..cuda_check import require_cuda
    from ..render_memory import configure_pipeline_memory
    from ..scaled_world.binding import apply_scale, check_scale
    from diffusers import AutoencoderKLQwenImage
    from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
    from qwen_edit_pano.paired_data import local_image
    from qwen_edit_pano.inference_state import enforce_inference_eval
    require_cuda('early_joint_world_inference',output)
    props=torch.cuda.get_device_properties(0)
    signature=dict(gpu=torch.cuda.get_device_name(0),uuid=str(props.uuid),torch=torch.__version__,
                   cuda=torch.version.cuda,tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                   tf32_cudnn=torch.backends.cudnn.allow_tf32)
    if required_execution is not None and required_execution['signature']!=signature:
        raise ValueError('Comparison requires the same GPU UUID/runtime; use a new --output')
    if (output/'EXECUTION.json').is_file() and read(output/'EXECUTION.json')['signature']!=signature:
        raise ValueError('Resume requires the same GPU UUID/runtime; choose a new --output')
    vae=AutoencoderKLQwenImage.from_pretrained(plan['base_snapshot'],subfolder='vae',
        torch_dtype=torch.float32,local_files_only=True,low_cpu_mem_usage=True)
    pipe=PairedPanoPipeline.from_pretrained(plan['base_snapshot'],vae=vae,torch_dtype=torch.bfloat16,
        local_files_only=True,low_cpu_mem_usage=True)
    pipe.vae.to(dtype=torch.float32)
    pipe.load_lora_weights(plan['base_checkpoint'],weight_name='pytorch_lora_weights.safetensors',
        adapter_name='pano',local_files_only=True,use_safetensors=True)
    apply_scale(pipe.transformer,.5,'pano');pipe.enable_pano(plan['padding_columns'])
    for module in (pipe.transformer,pipe.vae,pipe.text_encoder):
        enforce_inference_eval(module);module.requires_grad_(False)
    atomic_json(output/'PANO_SCALE.json',check_scale(pipe.transformer,.5,'pano'))
    world=construct(protocol['arm'],Path(protocol['checkpoint']),config)
    world=world.cuda().eval().requires_grad_(False);world.attach(pipe.transformer)
    memory=configure_pipeline_memory(pipe,output)
    execution=dict(signature=signature,memory=memory['mode'])
    if required_execution is not None and required_execution!=execution:
        raise ValueError('Comparison inference placement changed; use a new --output')
    if (output/'EXECUTION.json').is_file() and read(output/'EXECUTION.json')!=execution:
        raise ValueError('Inference placement changed; use a new --output')
    atomic_json(output/'EXECUTION.json',execution)
    counts=dict.fromkeys(world.branches,0)
    def counter(key):
        def count(*args):counts[key]+=1
        return count
    handles=[b.register_forward_hook(counter(k)) for k,b in world.branches.items()]
    observer=None
    if protocol.get('path_probe'):
        from .path_probe import JointPathProbe
        observer=JointPathProbe(world,pipe.transformer)
    try:
        for index,(case,mode) in enumerate(jobs,1):
            tick=time.monotonic();folder=output/case['id'];folder.mkdir(exist_ok=True)
            selected=states[case['id']]['wrong_offscreen' if mode in ('early_wrong','full_wrong') else 'correct']
            tensors=None if mode=='world_off' else tuple(t.cuda() for t in tensorize(selected,plan['max_objects']))
            wanted=expected(protocol,case,mode);world.clear_context();counts.update(dict.fromkeys(counts,0))
            if observer is not None:observer.reset()
            local=local_image(identity(byid[case['id']]));local.save(folder/'local.png')
            with torch.inference_mode():
                with WorldSchedule(world,tensors,28,wanted['enabled_steps']) as schedule:
                    with world_cfg_policy(pipe.transformer,world,'both') as calls:
                        image=pipe(image=local,prompt=plan['prompt'],negative_prompt=' ',height=plan['height'],
                            width=2*plan['height'],num_inference_steps=28,true_cfg_scale=4.,
                            generator=torch.Generator(device='cpu').manual_seed(case['seed']),
                            callback_on_step_end=schedule).images[0]
            if counts!=wanted['branch_calls'] or calls!=dict(policy='both',cond=28,uncond=28,disabled_uncond=0):
                raise ValueError('Actual World/CFG calls differ from requested schedule')
            tmp=folder/(mode+'.tmp.png');image.save(tmp);tmp.replace(folder/(mode+'.png'))
            observed={} if observer is None else dict(joint_path_probe=observer.records,probe_calls=observer.calls)
            if observer is not None and observer.calls!=counts:raise ValueError('Scale observer call count differs')
            atomic_json(folder/(mode+'.json'),dict(**wanted,execution=execution,**observed,
                actual_cfg_calls=dict(calls),actual_object_branch_calls=dict(counts),
                schedule=schedule.records,seconds=time.monotonic()-tick))
            world.clear_context();del tensors
            print(dict(stage='early_World_render',completed=index,total=len(jobs),id=case['id'],mode=mode),flush=True)
    finally:
        world.clear_context()
        for h in handles:h.remove()
        if observer is not None:observer.close()
    del pipe,world,vae;gc.collect();torch.cuda.empty_cache()


def summarize(plan, byid, protocol, output):
    from PIL import Image
    if pending(output,protocol):raise ValueError('Complete all scheduled images first')
    sources={}
    for case in protocol['cases']:
        folder=output/case['id'];target_image(byid[case['id']]).save(folder/'gt.png')
        for mode in MODES:
            with Image.open(folder/(mode+'.png')) as im:
                if im.size!=(protocol['width'],protocol['height']):raise ValueError('Wrong ERP output dimensions')
        sources[case['id']]={'GT':str(folder/'gt.png'),**{m:str(folder/(m+'.png')) for m in MODES}}
    quality_views(sources,output/'quality_views','Fixed state/prompt/noise; compare ERP and rectilinear views. '
        'Attention changes or visual differences alone do not certify correct object control.')
    atomic_json(output/'COMPLETE.json',dict(version=protocol['version'],images=8,GPU_training=False,
        visualization=str(output/'quality_views/quality.html')))
    print(dict(complete=True,images=8,visualization=str(output/'quality_views/quality.html')),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=('native','joint'),default='native');p.add_argument('--root',type=Path,default=d.OUTPUT)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--early-steps',type=int,default=9);p.add_argument('--preflight',action='store_true')
    p.add_argument('--path-probe',action='store_true',help='Read-only joint input/message scale observations')
    a=p.parse_args();torch.set_num_threads(4)
    if not 1<=a.early_steps<28:p.error('Use 1..27 early steps')
    if a.path_probe and a.arm!='joint':p.error('--path-probe requires --arm joint')
    root=a.root.resolve();plan,byid,states,config,protocol=prepare(a.arm,root,a.checkpoint,a.early_steps,a.path_probe)
    suffix='-pathprobe-v1' if a.path_probe else ''
    output=(a.output or root/'inference'/f'{a.arm}-step{protocol["step"]:06d}-early{a.early_steps}-dev2-v1{suffix}').resolve()
    allowed=ROOT/'qwen_edit_pano/outputs'
    if output==allowed or not output.is_relative_to(allowed):raise ValueError('Use a separate output below outputs')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'INFERENCE.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (output/'PROTOCOL.json').is_file() and read(output/'PROTOCOL.json')!=protocol:
            raise ValueError('Existing output uses another protocol')
        atomic_json(output/'PROTOCOL.json',protocol)
        for case in protocol['cases']:
            folder=output/case['id'];folder.mkdir(exist_ok=True)
            atomic_json(folder/'input_states.json',states[case['id']])
        print(dict(arm=a.arm,images=8,pending=len(pending(output,protocol)),output=str(output),
                   preflight=a.preflight,GT_forward=False),flush=True)
        if a.preflight:return
        render(plan,byid,states,config,protocol,output);summarize(plan,byid,protocol,output)


if __name__=='__main__':main()
