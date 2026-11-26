"""User-run: six fixed val images x A / previous binding / new native = 18.

Each arm uses a fresh sequential subprocess/pipeline on the SAME allocated GPU.
Different World implementations therefore cannot leave stacked hooks/processors.
GT support only observes actual Q/K and scores images; it never conditions them.
"""
import argparse
import fcntl
import math
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch
from safetensors.torch import load_file

from ..build_polished_world import read,atomic_json
from ..object_world.data import tensorize,identity
from ..id_binding_world.runtime import WorldBranch as IDWorld
from ..binding_fresh_world import data as previous
from ..binding_fresh_world.evaluate import prepare as prior_prepare,SamplingProbe,attention_stats
from ..binding_refine_world.supervision import sample_binding,binding_terms
from ..grounded_world.state_evaluate import checked_pending,expected_record,summarize,VERSION as PANEL_VERSION
from ..grounded_world.old_panel_compare import quality_views
from ..grounded_world.cfg_policy import world_cfg_policy
from .runtime import WorldBranch as NativeWorld
from . import data as d


def make_world(arm,state,config=None):
    if arm=='native10000':
        c=config
        world=NativeWorld(state['encoder.semantic_base'],blocks=tuple(c['blocks']),
            binding_block=c['binding_block'],rank=c['rank'],connector_rank=c['connector_rank'],
            geometry_width=c['geometry_width'])
    elif arm in ('A10000','binding10000'):
        world=IDWorld(3072)
    else:
        raise ValueError('Unknown evaluation arm: '+arm)
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Nonfinite evaluation checkpoint')
    world.load_state_dict(state,strict=True)
    return world


def prepare(root):
    plan,train=d.inputs();config=d.configuration(plan,False)
    finished=read(root/'FINISHED.json');native=Path(finished['checkpoint'])
    if finished['target']!=10000 or d.resume_step(native,config)!=10000 or not native.is_relative_to(root/'train'):
        raise ValueError('Need the completed native formal10000 checkpoint')
    oldplan,byid,old=prior_prepare(previous.OUTPUT,10000)
    if plan!=oldplan:
        raise ValueError('Native and prior evaluations use different data/base')
    arms=dict(A10000=old['arms']['A10000'],binding10000=old['arms']['fresh_binding10000'],native10000=str(native))
    for arm,path in arms.items():
        state=load_file(str(Path(path)/'world.safetensors'),device='cpu')
        make_world(arm,state,config)
    trainids={r['id'] for r in train}
    if len(old['cases'])!=6 or len({c['id'] for c in old['cases']})!=6:
        raise ValueError('Use exactly six validation images')
    for c in old['cases']:
        if c['id'] in trainids or byid[c['id']]['split']!='val' or identity(byid[c['id']])!=c['source']:
            raise ValueError('Evaluation entered training or source changed')
    protocol=dict(version=PANEL_VERSION,experiment='native_projection_natural_val6_v1',cases=old['cases'],arms=arms,
        checkpoint_files={arm:{n:d.stat(Path(path)/n) for n in ('config.json','COMPLETE.json','world.safetensors')}
            for arm,path in arms.items()},
        height=plan['height'],width=2*plan['height'],padding_columns=plan['padding_columns'],
        prompt=plan['prompt'],negative_prompt=' ',generation_steps=28,text_cfg=4.,pano_lora_scale=.5,
        world_cfg_policy='both',base_snapshot=plan['base_snapshot'],base_checkpoint=plan['base_checkpoint'],
        images=18,optimizer_steps=0,GT_RGB_and_masks_enter_forward=False,GT_caption_enters_forward=False,
        sampling_probe='read-only block40 actual Q/K, calls0/1/28/29/54/55; not image recognition',
        isolation='sequential arm subprocesses, same GPU UUID/runtime, fresh pipeline per architecture',
        note='Six repeatedly used development val images, not six buildings or a blind test. Correct natural states only.')
    return plan,byid,protocol


class NativeSamplingProbe:
    """Capture real normalized side-pass Q/K without recomputing the forward."""
    def __init__(self,world,attn):
        branch=world.branches[str(world.binding_block)]
        self.handles=[branch.register_forward_pre_hook(self.before),
            attn.norm_q.register_forward_hook(self.q_hook),
            attn.norm_added_k.register_forward_hook(self.k_hook),
            branch.register_forward_hook(self.finish)]
        self.reset(None)

    def reset(self,labels,categories=None):
        self.labels=None if labels is None else tuple(t.cpu() for t in labels)
        self.categories=categories
        self.calls=0;self.records=[];self.saved={};self.inside=False;self.capture=False

    def before(self,module,args):
        self.inside=self.labels is not None
        if not self.inside:return
        self.index=self.calls;self.calls+=1
        self.capture=self.index in (0,1,28,29,54,55)
        if self.capture:self.saved['mask']=args[3].detach().cpu()

    def q_hook(self,module,args,output):
        if self.inside and self.capture:
            self.saved['q']=output[:,self.labels[0].to(output.device)].detach().transpose(1,2).float().cpu()

    def k_hook(self,module,args,output):
        if self.inside and self.capture:
            self.saved['k']=output.detach().transpose(1,2).float().cpu()

    def finish(self,module,args,output):
        if self.inside and self.capture:
            q,k,mask=(self.saved[n] for n in ('q','k','mask'))
            labels=(torch.arange(q.shape[-2]),*self.labels[1:])
            with torch.no_grad(),torch.autocast('cpu',enabled=False):
                ce,neg=binding_terms(q,k,mask,labels)
                stats=attention_stats(q,k,mask,labels,self.categories)
            self.records.append(dict(call_index=self.index,coverage=float(ce),concentration=float(neg),
                positive_probability_geomean=math.exp(-float(ce)),queries=q.shape[-2],tokens=k.shape[-2],**stats))
            self.saved={}
        self.inside=False

    def close(self):
        for handle in self.handles:handle.remove()


class LegacySamplingProbe(SamplingProbe):
    def finish(self,branch,args,output):
        # CPU probability diagnostics must stay FP32, including CPU regression
        # runs inside an outer BF16 scope. Forward hooks never return a tensor.
        with torch.autocast('cpu',enabled=False):
            super().finish(branch,args,output)


def worker(root,output,arm):
    torch.set_num_threads(4)
    plan,byid,protocol=prepare(root)
    if read(output/'PROTOCOL.json')!=protocol:raise ValueError('Worker protocol differs')
    pending=[(case,name) for case,name in checked_pending(output,protocol) if name==arm]
    if not pending:return
    with (output/(arm+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from ..cuda_check import require_cuda
        from ..render_memory import configure_pipeline_memory
        from diffusers import AutoencoderKLQwenImage
        from qwen_edit_pano.paired_pipeline import PairedPanoPipeline
        from qwen_edit_pano.paired_data import local_image
        from qwen_edit_pano.inference_state import enforce_inference_eval
        from ..scaled_world.binding import apply_scale,check_scale
        status=require_cuda('native_val6_'+arm,output)
        props=torch.cuda.get_device_properties(0)
        gpu_signature=dict(device=status['device0'],device_uuid=str(getattr(props,'uuid','unavailable')),
            hostname=socket.gethostname(),torch=status['torch_version'],cuda=status['torch_cuda_build'],
            allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,allow_tf32_cudnn=torch.backends.cudnn.allow_tf32)
        if (output/'EXECUTION.json').is_file():
            previous_run=read(output/'EXECUTION.json')
            if any(previous_run[k]!=v for k,v in gpu_signature.items()):
                raise ValueError('Same GPU UUID/runtime required; use a new --output on another GPU')
        vae=AutoencoderKLQwenImage.from_pretrained(plan['base_snapshot'],subfolder='vae',torch_dtype=torch.float32,
            local_files_only=True,low_cpu_mem_usage=True)
        pipe=PairedPanoPipeline.from_pretrained(plan['base_snapshot'],vae=vae,torch_dtype=torch.bfloat16,
            local_files_only=True,low_cpu_mem_usage=True)
        pipe.vae.to(dtype=torch.float32)
        pipe.load_lora_weights(plan['base_checkpoint'],weight_name='pytorch_lora_weights.safetensors',
            adapter_name='pano',local_files_only=True,use_safetensors=True)
        apply_scale(pipe.transformer,.5,'pano');pipe.enable_pano(plan['padding_columns'])
        for module in (pipe.transformer,pipe.vae,pipe.text_encoder):
            enforce_inference_eval(module);module.requires_grad_(False)
        scale=check_scale(pipe.transformer,.5,'pano')
        atomic_json(output/(arm+'_pano_scale_check.json'),scale)
        path=Path(protocol['arms'][arm]);weights=load_file(str(path/'world.safetensors'),device='cpu')
        world=make_world(arm,weights,read(path/'config.json')).cuda().eval().requires_grad_(False)
        del weights
        world.attach(pipe.transformer)
        memory=configure_pipeline_memory(pipe,output)
        atomic_json(output/(arm+'_memory.json'),memory)
        execution=dict(**gpu_signature,memory_mode=memory['mode'])
        if (output/'EXECUTION.json').is_file() and read(output/'EXECUTION.json')!=execution:
            raise ValueError('Placement/runtime changed; use a new --output')
        atomic_json(output/'EXECUTION.json',execution)
        probe=(NativeSamplingProbe(world,pipe.transformer.transformer_blocks[40].attn)
               if arm=='native10000' else LegacySamplingProbe(world))
        for i,(case,_) in enumerate(pending,1):
            tick=time.monotonic();row=byid[case['id']];directory=output/case['id'];directory.mkdir(exist_ok=True)
            state=tuple(t.cuda() for t in tensorize(row,plan['max_objects']))
            labels,meta=sample_binding(row,plan['height'],plan['padding_columns'],case['seed'])
            probe.reset(labels,state[0].cpu())
            local=local_image(identity(row));local.save(directory/'local.png')
            world.clear_context()
            with torch.inference_mode():
                world.set_world(state)  # No GT mask/labels passed to World.
                with world_cfg_policy(pipe.transformer,world,'both') as calls:
                    image=pipe(image=local,prompt=plan['prompt'],negative_prompt=' ',height=plan['height'],width=2*plan['height'],
                        num_inference_steps=28,true_cfg_scale=4.,generator=torch.Generator(device='cpu').manual_seed(case['seed'])).images[0]
            if calls!=dict(policy='both',cond=28,uncond=28,disabled_uncond=0):raise ValueError('Unexpected CFG calls')
            if probe.calls!=56 or len(probe.records)!=6:raise ValueError('Unexpected actual sampling observation count')
            tmp=directory/(arm+'.tmp.png');image.save(tmp);tmp.replace(directory/(arm+'.png'))
            atomic_json(directory/(arm+'.json'),dict(**expected_record(protocol,case,arm),execution=execution,
                branch_calls=calls,sampling_attention=probe.records,probe_support=meta,seconds=time.monotonic()-tick,
                note='Correct state, fixed prompt; GT masks read by hooks only, never by generation; proxy is not object recognition'))
            world.clear_context();probe.reset(None);del state
            print(dict(stage='native_val6_render',arm=arm,completed=i,total=len(pending),id=case['id'],
                       seconds=time.monotonic()-tick),flush=True)
        probe.close()


def run(root,output,preflight=False):
    torch.set_num_threads(4);plan,byid,protocol=prepare(root)
    pending=checked_pending(output,protocol)
    print(dict(stage='native_eval_preflight',val_images=6,images=18,pending=len(pending),arms=protocol['arms'],
               training=False,hashes_computed=False),flush=True)
    if preflight:return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'RUN.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic_json(output/'PROTOCOL.json',protocol)
        for arm in protocol['arms']:
            if any(name==arm for _,name in checked_pending(output,protocol)):
                subprocess.run([sys.executable,'-u','-m','qwen_edit_pano.world_pipeline.native_world.evaluate',
                    '--root',str(root),'--output',str(output),'--worker-arm',arm],check=True)
        summarize(output,plan,byid,protocol)
        sources={c['id']:{arm:output/c['id']/(arm+'.png') for arm in ('gt',*protocol['arms'])} for c in protocol['cases']}
        quality_views(sources,output/'quality_views',
            'GT | A10000 | binding10000 | native10000. Same Local, state, seed, prompt, LoRA0.5, CFG4 and28steps; no edits.')
        records={c['id']:{arm:read(output/c['id']/(arm+'.json'))['sampling_attention'] for arm in protocol['arms']}
                 for c in protocol['cases']}
        atomic_json(output/'SAMPLING_ATTENTION.json',dict(cases=records,
            note='Actual branch Q/K. Different architectures/heads; token matching is not generated object recognition.'))
        atomic_json(output/'NATIVE_EVALUATION_COMPLETE.json',dict(images=18,val_images=6,training=False,optimizer_steps=0,
            natural_GT_state=True,GT_caption=False,quality_views=True,step=10000))
        print(output/'quality_views/quality.html',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=d.OUTPUT);p.add_argument('--output',type=Path)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--worker-arm',choices=('A10000','binding10000','native10000'),help=argparse.SUPPRESS)
    a=p.parse_args();root=a.root.resolve();output=(a.output or root/'evaluation/natural-val6-step10000-v1').resolve()
    if a.worker_arm:worker(root,output,a.worker_arm)
    else:run(root,output,a.preflight)


if __name__=='__main__':main()
