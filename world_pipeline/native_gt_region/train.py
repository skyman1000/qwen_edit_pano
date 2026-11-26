"""Synchronous one/two GPU control-LoRA training; no automatic generation."""
import argparse
import json
import math
from pathlib import Path
import random
import tempfile
import time
from datetime import datetime,timezone

import torch
from safetensors.torch import load_file,save_file
from peft import get_peft_model_state_dict,set_peft_model_state_dict

from . import data as d
from .cache import check
from .model import load_model,make_context,validate_adapters,freeze_base
from ..id_binding_world.parallel import Parallel,micro_indices,average_gradients,check_replicas
from ..scaled_world.runtime import EpochSampler,learning_rate
from ..grounded_world.train import draw_latents
from ..oracle_memory import ActivationStorage,training_autocast
from ..object_world.runtime import object_region_loss
from .parallel import average_control_gradients,maximum


BASE_LOSS = 'flow + .25 equal-instance region; no binding/cube/yaw'
YAW_ANGLES = (60, 180, 300)


def loss_description(cube_weight, cube_start_step, yaw_weight=0.):
    if not cube_weight:
        return BASE_LOSS
    geometry = f'{cube_weight:g} cube'
    if yaw_weight:
        geometry += f' + {yaw_weight:g} yaw'
    timing = f' from optimizer step {cube_start_step}' if cube_start_step != 1 else ''
    exclusions = 'no binding' if yaw_weight else 'no binding/yaw'
    return f'flow + .25 equal-instance region + {geometry}{timing}; {exclusions}'


def cpu_tree(value):
    if isinstance(value,torch.Tensor): return value.detach().cpu()
    if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu_tree(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_tree(v) for v in value)
    return value


def latest(output):
    checkpoints=sorted(p for p in output.glob('checkpoint-step*') if (p/'COMPLETE.json').is_file())
    return checkpoints[-1] if checkpoints else None


def save_checkpoint(output,step,model,optimizer,config,runtime=None):
    path=Path(tempfile.mkdtemp(prefix='.partial-step',dir=output))
    state={k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(model,adapter_name='control').items()}
    save_file(state,str(path/'control.safetensors'))
    torch.save(cpu_tree(optimizer.state_dict()),path/'optimizer.pt')
    d.atomic_json(path/'config.json',config)
    if runtime is not None:d.atomic_json(path/'runtime.json',runtime)
    # Sampler, noise and sigma are random-access functions of
    # global microbatch index. Dropouts in the frozen model/control are off.
    torch.save(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),path/'rng.pt')
    d.atomic_json(path/'COMPLETE.json',dict(version=d.VERSION,step=step,
        next_microbatch=step*config['effective_batch'],rng_policy=config['random_policy']))
    path.rename(output/f'checkpoint-step{step:06d}')


def check_resume_contract(saved,proposed):
    # Only a storage choice is removed from legacy configs. Data, loss, batch,
    # rank, optimizer and sample ordering still require exact agreement.
    def semantic(config):return {k:v for k,v in config.items() if k!='activation_storage'}
    if semantic(saved)!=semantic(proposed):raise ValueError('Training contract changed; use a separate experiment')


def check_cube_branch(checkpoint, config):
    """Import replicated weights and Adam state, preserving the global batch."""
    saved = d.read(checkpoint / 'config.json')
    baseline = {k: v for k, v in config.items() if k not in (
        'cube_weight', 'cube_start_step', 'cube_branch_from', 'yaw_weight', 'yaw_angle_policy')}
    baseline['loss'] = BASE_LOSS
    # The checkpoint stores full, unsharded weights and optimizer state.
    # On the first fork, changing ranks only repartitions the same microbatches.
    baseline['world_size'] = saved['world_size']
    check_resume_contract(saved, baseline)


def check_yaw_branch(checkpoint, config):
    """Reuse a Cube-only checkpoint before either geometric loss contributes."""
    cube_only = {k: v for k, v in config.items() if k not in ('yaw_weight', 'yaw_angle_policy', 'yaw_branch_from')}
    first_geometry_step = config['cube_start_step']
    cube_only['loss'] = loss_description(config['cube_weight'], first_geometry_step)
    check_resume_contract(d.read(checkpoint / 'config.json'), cube_only)
    if d.read(checkpoint / 'COMPLETE.json')['step'] >= first_geometry_step:
        raise ValueError('Use a Cube-only checkpoint saved before the geometry start step')


def cube_velocity_loss(prediction, noise, clean):
    from qwen_pano.vendor.dit360.cube_map import cube_map_from_equirectangular as to_cube

    target_faces = to_cube(noise[:, :, 0].float()) - to_cube(clean[:, :, 0].float())
    prediction_faces = to_cube(prediction[:, :, 0].float())
    return (prediction_faces - target_faces).square().mean()


def yaw_velocity_loss(prediction, noise, clean, angle):
    from qwen_pano.vendor.dit360.yaw_rotate import equirectangular_rotate_yaw as rotate

    # The rotation matrix multiply otherwise inherits BF16 from the model forward.
    with torch.autocast(prediction.device.type, enabled=False):
        target_velocity = rotate(noise[:, :, 0].float(), angle) - rotate(clean[:, :, 0].float(), angle)
        return (rotate(prediction[:, :, 0].float(), angle) - target_velocity).square().mean()


def runtime_config(args):
    return dict(activation_storage=args.activation_storage,attention_chunk=args.attention_chunk,
        gradient_bucket_mib=args.gradient_bucket_mib,save_every=args.save_every,
        physical_batch_per_gpu=1,gradient_checkpointing=True,benchmark_steps=args.benchmark_steps)


def benchmark_schedule(path, count, batch, rows, start):
    """Explicit samples are allowed only in a discarded benchmark process."""
    if path is None: return None
    if not count: raise ValueError('A benchmark schedule requires --benchmark-steps; never use in formal training')
    schedule=d.read(path)
    if schedule['resume_step']!=start or schedule['effective_batch']!=batch or len(schedule['steps'])!=count:
        raise ValueError('Benchmark schedule step/batch differs from the resumed run')
    ids={r['id'] for r in rows}
    for entry in schedule['steps']:
        if len(entry['ids'])!=batch or not set(entry['ids'])<=ids:
            raise ValueError('Benchmark schedule must contain full batches of existing training samples')
    if not any(x['phase']=='normal' for x in schedule['steps']):
        raise ValueError('Benchmark needs ordinary samples for a representative speed estimate')
    return schedule


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack',type=Path,default=d.PACK);p.add_argument('--output',type=Path,default=d.OUTPUT/'train')
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--rank',type=int,default=16)
    p.add_argument('--effective-batch',type=int,default=8);p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--activation-storage',choices=('cpu','gpu'),default='cpu')
    p.add_argument('--attention-chunk',type=int,default=256)
    p.add_argument('--gradient-bucket-mib',type=float,default=0.)
    origin = p.add_mutually_exclusive_group()
    origin.add_argument('--resume',type=Path,help='Explicit complete checkpoint; default: latest in output')
    p.add_argument('--cube-weight', type=float, default=0.)
    p.add_argument('--cube-start-step', type=int, default=1,
        help='First optimizer step (1-based) that uses Cube and optional Yaw loss')
    origin.add_argument('--cube-branch-from', type=Path, help='Baseline checkpoint to fork into a separate Cube experiment')
    p.add_argument('--yaw-weight', type=float, default=0., help='Yaw weight, enabled together with Cube')
    origin.add_argument('--yaw-branch-from', type=Path, help='Cube-only checkpoint saved before geometry losses start')
    p.add_argument('--benchmark-steps',type=int,default=0,help='Discard updates after timing, never save training weights')
    p.add_argument('--benchmark-schedule',type=Path,help='Explicit normal/stress samples; discarded benchmarks only')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.rank,a.save_every,a.attention_chunk)<1 or a.gradient_bucket_mib<0 or a.benchmark_steps<0:
        p.error('Invalid training settings')
    if not math.isfinite(a.cube_weight) or a.cube_weight < 0:
        p.error('--cube-weight must be finite and nonnegative')
    if a.cube_start_step < 1 or (a.cube_start_step != 1 and not a.cube_weight):
        p.error('--cube-start-step must be positive and a delayed start requires positive --cube-weight')
    if a.cube_branch_from and not a.cube_weight:
        p.error('--cube-branch-from requires positive --cube-weight')
    if not math.isfinite(a.yaw_weight) or a.yaw_weight < 0 or (a.yaw_weight and not a.cube_weight):
        p.error('--yaw-weight must be finite and nonnegative; positive Yaw requires positive Cube')
    if a.yaw_branch_from and (not a.yaw_weight or a.cube_start_step == 1):
        p.error('--yaw-branch-from requires positive --yaw-weight and delayed geometry losses')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise ValueError('Allocate BF16 CUDA GPUs')
    par=Parallel();torch.set_num_threads(4);plan,allrows=d.inputs(a.pack);rows=d.selected(allrows,a.smoke)
    # Explicit global batch; two GPUs each accumulate four batch-one samples.
    list(micro_indices(0,a.effective_batch,par.rank,par.size))
    config=dict(version=d.VERSION,plan=plan,pack=str(a.pack.resolve()),rank=a.rank,alpha=a.rank,
        lr=5e-5,warmup=0 if a.smoke else 100,betas=[.9,.999],weight_decay=1e-5,clip_norm=1.,
        effective_batch=a.effective_batch,prompt_policy=plan['prompt_policy'],pano_scale=.5,control_scale=1.,
        region_weight=.25,loss=BASE_LOSS,
        train_ids=[r['id'] for r in rows],world_size=par.size,smoke=a.smoke,
        random_policy='epoch permutation seed0; CPU posterior/noise/sigma seed=global_microbatch',
        gradient_policy='local microbatch mean, then all-reduce mean of control gradients only',
        activation_storage=a.activation_storage.upper(),frozen_dropout=False,optimizer_master_dtype='FP32',hashes_computed=False)
    output=a.output.resolve()
    if a.cube_weight:
        config.update(cube_weight=a.cube_weight, loss=loss_description(a.cube_weight, a.cube_start_step, a.yaw_weight))
        if a.cube_start_step != 1:
            config['cube_start_step'] = a.cube_start_step
    if a.yaw_weight:
        config.update(yaw_weight=a.yaw_weight, yaw_angle_policy='uniform 60/180/300; seed=global_microbatch')
    branch_arg = a.cube_branch_from or a.yaw_branch_from
    branch_from = branch_arg.resolve() if branch_arg else None
    if branch_from is not None:
        if output in (branch_from, branch_from.parent):
            raise ValueError('Branch requires a separate output directory')
        config['yaw_branch_from' if a.yaw_branch_from else 'cube_branch_from'] = str(branch_from)
    existing=latest(output);checkpoint=a.resume.resolve() if a.resume else existing or branch_from
    if checkpoint is not None:
        if not (checkpoint/'COMPLETE.json').is_file():raise ValueError('Incomplete resume checkpoint')
        if branch_from is not None and existing is None:
            if a.yaw_branch_from:
                check_yaw_branch(checkpoint, config)
            else:
                check_cube_branch(checkpoint, config)
        else:
            check_resume_contract(d.read(checkpoint/'config.json'),config)
    if existing is not None and checkpoint!=existing:
        raise ValueError('Use a new output when branching from an older checkpoint')
    start=d.read(checkpoint/'COMPLETE.json')['step'] if checkpoint else 0
    schedule=benchmark_schedule(a.benchmark_schedule,a.benchmark_steps,a.effective_batch,rows,start)
    byid={r['id']:r for r in rows} if schedule else None
    runtime=runtime_config(a)
    if par.main:
        output.mkdir(parents=True,exist_ok=True)
        if (output/'config.json').exists():
            previous=d.read(output/'config.json');check_resume_contract(previous,config)
            if previous!=config:
                archive=output/f'config_before_runtime_step{start:06d}.json'
                if not archive.exists():d.atomic_json(archive,previous)
                d.atomic_json(output/'config.json',config)
        else:d.atomic_json(output/'config.json',config)
    par.barrier()
    stop_step=start+a.benchmark_steps if a.benchmark_steps else a.steps
    if start>=stop_step:
        if par.main:print(dict(already_reached=start,requested=a.steps),flush=True)
        par.close();return
    if par.main:
        history=dict(**runtime,resume=str(checkpoint) if checkpoint else None,start_step=start,target_step=stop_step,
            created_UTC=datetime.now(timezone.utc).isoformat())
        d.atomic_json(output/'RUNTIME_LATEST.json',history)
        with (output/'runtime_history.jsonl').open('a') as f:f.write(json.dumps(history)+'\n')
    for row in rows:
        if not check(row,plan): raise ValueError('Missing new native cache: '+row['id'])
        if not Path(row['posterior_cache']).is_file() or not Path(row['condition_cache']).is_file():
            raise ValueError('Missing original reference/posterior cache: '+row['id'])
    model=load_model(plan,a.rank,par.device);parameters=validate_adapters(model)
    control_parameters=torch.nn.ParameterList(parameters)
    optimizer=torch.optim.AdamW(parameters,lr=config['lr'],betas=tuple(config['betas']),
        eps=1e-8,weight_decay=config['weight_decay'],foreach=False)
    if checkpoint:
        result=set_peft_model_state_dict(model,load_file(str(checkpoint/'control.safetensors')),adapter_name='control')
        if result.unexpected_keys or any('.control.' in k for k in result.missing_keys): raise ValueError('Incomplete control checkpoint')
        optimizer.load_state_dict(torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=True))
    check_replicas(control_parameters)
    if par.main:
        d.atomic_json(output/'parameters.json',dict(control=sum(p.numel() for p in parameters),
            frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),base_trainable=0,
            gpu=torch.cuda.get_device_name(par.device),gpus=par.size))
    from diffusers import AutoencoderKLQwenImage,FlowMatchEulerDiscreteScheduler,QwenImageEditPlusPipeline as Pipe
    vae=AutoencoderKLQwenImage.load_config(plan['base_snapshot'],subfolder='vae',local_files_only=True)
    mean=torch.tensor(vae['latents_mean']).reshape(1,-1,1,1,1);std=torch.tensor(vae['latents_std']).reshape(1,-1,1,1,1)
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(plan['base_snapshot'],subfolder='scheduler',local_files_only=True)
    sampler=EpochSampler(len(rows),0);started=time.monotonic();times=[];post_step_free=[]
    for step in range(start,stop_step):
        if a.benchmark_steps:torch.cuda.synchronize(par.device)
        tick=time.monotonic();optimizer.zero_grad(set_to_none=True)
        lr=learning_rate(config['lr'],config['warmup'],step)
        cube_weight = a.cube_weight if step + 1 >= a.cube_start_step else 0.
        yaw_weight = a.yaw_weight if cube_weight else 0.
        for group in optimizer.param_groups:group['lr']=lr
        indices=list(micro_indices(step,a.effective_batch,par.rank,par.size));local=[];total=0.;region_total=0.;offloaded=0
        flow_total = cube_total = yaw_total = 0.
        for index in indices:
            row=(byid[schedule['steps'][step-start]['ids'][index-step*a.effective_batch]]
                if schedule else rows[sampler.index(index)])
            cache=load_file(row['native_cache'],device='cpu');native=load_file(row['condition_cache'],device=str(par.device))
            posterior=load_file(row['posterior_cache'],device='cpu')
            clean,noise,idx=draw_latents(posterior,mean,std,0,index,len(scheduler.timesteps))
            clean=clean.to(par.device);noise=noise.to(par.device)
            sigma=scheduler.sigmas[idx].to(device=par.device,dtype=clean.dtype)
            noisy=(1-sigma)*clean+sigma*noise
            packed=Pipe._pack_latents(noisy,1,clean.shape[1],clean.shape[3],clean.shape[4]);boundary=packed.shape[1]
            global_embedding=cache['global_embeddings'].to(par.device)
            embeddings,ctx=make_context(cache,global_embedding,a.attention_chunk)
            kwargs=dict(hidden_states=torch.cat([packed,native['reference'][None]],dim=1),
                timestep=scheduler.timesteps[idx:idx+1].to(par.device)/1000,encoder_hidden_states=embeddings,
                img_shapes=[[(1,clean.shape[3]//2,clean.shape[4]//2),tuple(native['ref_shape'].tolist())]],
                attention_kwargs={'regional_context':ctx},return_dict=False)
            if a.smoke and step==0 and index==indices[0]:
                # Same region protocol: zero-initialized control must equal
                # control scale0. Regional step0 need not equal native no_state.
                with torch.no_grad(),training_autocast('cuda'):
                    zero_initialized=model(**kwargs)[0]
                    model.set_adapters(['pano','control'],weights=[.5,0.]);freeze_base(model)
                    scale_zero=model(**kwargs)[0]
                    torch.testing.assert_close(zero_initialized,scale_zero,rtol=0,atol=0)
                model.set_adapters(['pano','control'],weights=[.5,1.]);freeze_base(model);validate_adapters(model)
                del zero_initialized,scale_zero
            storage=ActivationStorage(enabled=a.activation_storage=='cpu')
            with storage.context():
                with training_autocast('cuda'):
                    prediction=model(**kwargs)[0][:,:boundary]
                    prediction=Pipe._unpack_latents(prediction,plan['height'],2*plan['height'],8)
                    target=noise-clean
                    flow=(prediction.float()-target.float()).square().mean()
                    region=object_region_loss(prediction,target,cache['region_weights'].to(par.device))
                    loss=flow+.25*region
                    if cube_weight:
                        cube = cube_velocity_loss(prediction, noise, clean)
                        loss = loss + cube_weight * cube
                    if yaw_weight:
                        angle = random.Random(index).choice(YAW_ANGLES)
                        yaw = yaw_velocity_loss(prediction, noise, clean, angle)
                        loss = loss + yaw_weight * yaw
                if not torch.isfinite(loss): raise FloatingPointError(row['id'])
                (loss/len(indices)).backward()
            offloaded+=storage.bytes
            local.append(dict(id=row['id'],global_microbatch=index,sigma=float(sigma)))
            total+=float(loss.detach())/len(indices);region_total+=float(region.detach())/len(indices)
            if a.cube_weight:
                flow_total += float(flow.detach()) / len(indices)
            if cube_weight:
                cube_total += float(cube.detach()) / len(indices)
                del cube
            if yaw_weight:
                yaw_total += float(yaw.detach()) / len(indices)
                del yaw
            del prediction,target,flow,region,loss,kwargs,ctx,embeddings,global_embedding,cache,native,posterior,packed,noisy,clean,noise
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad): raise AssertionError('Frozen weights got gradients')
        if a.gradient_bucket_mib:average_control_gradients(control_parameters,a.gradient_bucket_mib)
        else:average_gradients(control_parameters)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters): raise FloatingPointError('Nonfinite control gradients')
        image_grad=any(p.grad is not None and p.grad.count_nonzero() for n,p in model.named_parameters() if '.to_v.' in n and '.control.' in n)
        text_grad=any(p.grad is not None and p.grad.count_nonzero() for n,p in model.named_parameters() if '.add_k_proj.' in n and '.control.' in n)
        if a.smoke and not (image_grad and text_grad): raise AssertionError('Native image/text control paths lack gradients')
        norm=torch.nn.utils.clip_grad_norm_(parameters,config['clip_norm']);optimizer.step()
        loss_mean=par.mean(total);region_mean=par.mean(region_total);records=par.gather(local)
        if a.cube_weight:
            flow_mean = par.mean(flow_total)
            cube_mean = par.mean(cube_total) if cube_weight else None
        if a.yaw_weight:
            yaw_mean = par.mean(yaw_total) if yaw_weight else None
        if a.benchmark_steps:torch.cuda.synchronize(par.device)
        times.append(maximum(time.monotonic()-tick,par.device))
        if a.benchmark_steps:
            free,_=torch.cuda.mem_get_info(par.device)
            post_step_free.append(-maximum(-free/2**30,par.device))
        stop=par.any((output/'STOP').is_file())
        if par.main:
            recent=sum(times[-10:])/len(times[-10:])
            log=dict(step=step+1,loss=loss_mean,region=region_mean,lr=lr,grad_norm=float(norm),
                image_control_gradient=bool(image_grad),text_control_gradient=bool(text_grad),
                samples=[x for entries in records for x in entries],passes=(step+1)*a.effective_batch/len(rows),
                seconds_per_step=recent,eta_seconds=(stop_step-step-1)*recent,elapsed_seconds=time.monotonic()-started,
                peak_gpu_gib=torch.cuda.max_memory_allocated(par.device)/2**30,gpus=par.size,
                activation_storage=a.activation_storage,attention_chunk=a.attention_chunk,
                offloaded_activation_gib=offloaded/2**30)
            if schedule:log['benchmark_phase']=schedule['steps'][step-start]['phase']
            if a.cube_weight:log.update(flow=flow_mean, cube=cube_mean, cube_weight=cube_weight)
            if a.yaw_weight:log.update(yaw=yaw_mean, yaw_weight=yaw_weight)
            with (output/'train_log.jsonl').open('a') as f:f.write(json.dumps(log,allow_nan=False)+'\n')
            print(log,flush=True)
            if not a.benchmark_steps and ((step+1)%a.save_every==0 or step+1==stop_step or stop):
                validate_adapters(model);save_checkpoint(output,step+1,model,optimizer,config,runtime)
                d.atomic_json(output/'PROGRESS.json',dict(step=step+1,requested=a.steps,checkpoint=str(latest(output))))
        par.barrier()
        if stop:break
    if a.benchmark_steps:
        peak=maximum(torch.cuda.max_memory_allocated(par.device)/2**30,par.device)
        reserved=maximum(torch.cuda.max_memory_reserved(par.device)/2**30,par.device)
        capacity=-maximum(-torch.cuda.get_device_properties(par.device).total_memory/2**30,par.device)
        if par.main:
            measured=([seconds for seconds,entry in zip(times,schedule['steps']) if entry['phase']=='normal']
                if schedule else (times[1:] or times))
            d.atomic_json(output/'BENCHMARK.json',dict(resume=str(checkpoint),start_step=start,
                warmup_steps=1 if len(times)>1 else 0,measured_seconds_per_step=measured,
                mean_seconds_per_step=sum(measured)/len(measured),runtime=runtime,
                peak_allocated_gib=peak,peak_reserved_gib=reserved,
                gpu_total_gib=capacity,
                gpu=torch.cuda.get_device_name(par.device),optimizer_updates_discarded=True,
                global_microbatch_start=start*a.effective_batch,
                all_step_seconds=times,
                benchmark_phases=[x['phase'] for x in schedule['steps']] if schedule else None,
                minimum_post_step_free_gib=min(post_step_free)))
    elif par.main:
        d.atomic_json(output/('STOPPED.json' if stop else 'COMPLETE.json'),dict(steps=step+1,
            checkpoint=str(latest(output)),smoke=a.smoke,semantic_quality_certified=False,
            zero_control_checked=a.smoke,finite_gradients=True,image_and_text_gradients=bool(image_grad and text_grad)))
    par.close()


if __name__=='__main__':main()
