"""Reuse existing Local/VAE/name caches; prepare versioned region weights on CPU."""
import fcntl
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from ..build_polished_world import ROOT, read, atomic_json
from ..native_world import data as native
from ..binding_refine_world.data import stat, optimizer_step, restore, smoke_rows
from ..object_world.data import atomic_tensors
from ..object_world.runtime import region_weights
from . import VERSION

OUTPUT = ROOT/'qwen_edit_pano/outputs/object_world_joint_layout_dual_v1'
REGIONS = ROOT/'qwen_edit_pano/data/object_world_joint_regions_v1'
POLICY = dict(version='nongeneric_supported_instance_balanced_region_v1', excluded_categories=[39,40],
              minimum_pixels_at_512x1024=64, threshold_scaling='ceil by supervision-map pixel area',
              normalization='equal eligible instance mass before area pooling; latent mean1 or all0',
              no_eligible='zero auxiliary; full panorama losses retained', inputs_pruned=False)
inputs = native.inputs
load_features = native.load_features


def region_path(row):
    return REGIONS/(row['id']+'.safetensors')


def region_contract(row, height):
    return dict(policy=POLICY, source=stat(row['object_region_supervision']['path']),
        objects=[[o['instance_id'],o['category_id']] for o in row['objects']],
        latent_size=[height//8,height//4])


def reliable_weights(instance, valid, objects, size):
    threshold=math.ceil(POLICY['minimum_pixels_at_512x1024']*instance.size/(512*1024))
    ids, counts=np.unique(instance[valid],return_counts=True)
    areas=dict(zip(ids.tolist(),counts.tolist()))
    eligible=[int(o['instance_id']) for o in objects if o['category_id'] not in POLICY['excluded_categories']
              and areas.get(int(o['instance_id']),0)>=threshold]
    weights=region_weights(instance,valid,eligible,size)
    return weights,dict(eligible_instances=len(eligible), minimum_supported_pixels=threshold,
                        no_eligible_instances=not eligible)


def prepare():
    torch.set_num_threads(2)
    plan, rows=inputs();REGIONS.mkdir(parents=True,exist_ok=True)
    with (REGIONS/'PREPARE.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        built=reused=empty=0
        for index,row in enumerate(rows,1):
            path=region_path(row);meta=path.with_suffix('.json');contract=region_contract(row,plan['height'])
            if path.is_file() and meta.is_file():
                saved=read(meta)
                if saved['contract']!=contract:raise ValueError('Changed region source/policy: '+row['id'])
                reused+=1
            else:
                with np.load(row['object_region_supervision']['path'],allow_pickle=False) as arrays:
                    weights, summary=reliable_weights(arrays['instance'],arrays['object_loss_valid'],
                                                       row['objects'],contract['latent_size'])
                atomic_tensors(path,dict(weights=weights))
                saved=dict(contract=contract,**summary)
                atomic_json(meta,saved);built+=1
            empty+=int(saved['no_eligible_instances'])
            if index%250==0 or index==len(rows):
                print(dict(stage='CPU_joint_regions',completed=index,total=len(rows),new=built,reused=reused),flush=True)
        atomic_json(REGIONS/'COMPLETE.json',dict(version=VERSION,policy=POLICY,samples=len(rows),
            pack_samples=stat(native.DEFAULT_PACK/'samples.jsonl'),height=plan['height'],
            empty_auxiliary_samples=empty,GPU=False,hashes_computed=False,old_caches_modified=False))
    print('CPU regions ready; Local/VAE/name caches unchanged. No training performed.',flush=True)


def configuration(plan, smoke=False):
    config=native.configuration(plan,smoke)
    for key in ('rank','connector_rank','geometry_width','binding_block','coverage_weight',
                'concentration_weight','binding_ramp_steps','policy','object_modulation'):
        config.pop(key,None)
    config.update(version=VERSION,group='joint_layout',width=256,heads=8,
        region_policy=POLICY,region_directory=str(REGIONS),binding_weight=0.,
        category_encoding='frozen_normalized_Qwen_names_learned_projection_concat_geometry_MLP',
        forward='independent image-object joint SDPA; explicit per-call object carry; target-only block residual',
        fusion_location='side reads pre-block target; residual added after frozen block output',
        rotary_policy='native image/text/reference RoPE unchanged; no new side RoPE or ray embedding',
        global_token='slot0 ignored; real objects only; empty state bypasses World',
        initialization='fresh World/Adam; zero output projection, control scale1; never zero gate times zero projection',
        loss='flow+.5cube+.5yaw+.25reliable_region; binding0',
        inference_schedule_default='first ceil(.3*N) denoising steps; training conditions all sampled timesteps',
        attention_backend='CUDA flash/efficient SDPA only; no quadratic math fallback')
    return config


def resume_step(checkpoint, config):
    if checkpoint is None:return 0
    marker=read(checkpoint/'COMPLETE.json');step=marker.get('step')
    if (marker.get('version')!=VERSION or type(step) is not int or step<1
            or marker.get('optimizer_step')!=step or checkpoint.name!=f'checkpoint-step{step:06d}'
            or read(checkpoint/'config.json')!=config
            or any(not (checkpoint/n).is_file() for n in ('world.safetensors','optimizer.pt'))):
        raise ValueError('Resume requires a complete same-version joint World/Adam checkpoint')
    return step


def latest(folder, config):
    paths=[(resume_step(p.parent,config),str(p.parent),p.parent)
           for p in Path(folder).glob('run-*/checkpoint-step*/COMPLETE.json')]
    return max(paths)[2] if paths else None


def check(root):
    plan, rows=inputs()
    complete=read(REGIONS/'COMPLETE.json')
    if (complete['version']!=VERSION or complete['policy']!=POLICY or complete['samples']!=len(rows)
            or complete['height']!=plan['height']
            or complete['pack_samples']!=stat(native.DEFAULT_PACK/'samples.jsonl')):
        raise ValueError('Prepare complete CPU joint regions first')
    for row in rows:
        for key in ('condition_cache','posterior_cache','object_region_supervision'):
            path=row[key]['path'] if key=='object_region_supervision' else row[key]
            if not Path(path).is_file():raise ValueError('Missing existing cache: '+str(path))
        path=region_path(row)
        if not path.is_file() or read(path.with_suffix('.json'))['contract']!=region_contract(row,plan['height']):
            raise ValueError('Missing/stale joint region: '+row['id'])
    for row in smoke_rows(rows):
        native.check_condition(row['condition_cache']);native.check_posterior(row['posterior_cache'],plan['height'])
        with safe_open(str(region_path(row)),framework='pt',device='cpu') as tensors:
            if tensors.get_slice('weights').get_shape()!=[plan['height']//8,plan['height']//4]:
                raise ValueError('Wrong joint region grid')
    result=dict(version=VERSION,train=len(rows),val=plan['val_count'],replicas=2,global_batch=4,
        region_policy=POLICY,missing_caches=0,GPU=False,hashes_computed=False,
        old_World_loaded=False,fresh_Adam=True,automatic_evaluation=False)
    root=Path(root);root.mkdir(parents=True,exist_ok=True);atomic_json(root/'CPU_CHECK.json',result)
    print(result,flush=True);return result


if __name__=='__main__':prepare()
