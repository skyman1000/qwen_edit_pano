"""User-run entity caching; reuse fixed Local/task features and posterior."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from . import data as d
from ..native_layout.regional_attention import project_regions
from ..object_world.runtime import region_weights


def clause_start(base_ids,entity_ids,vision_end,prefix_drop):
    a=base_ids.tolist();b=entity_ids.tolist();common=0
    for x,y in zip(a,b):
        if x!=y: break
        common+=1
    after_vision=max(i for i,x in enumerate(b) if x==vision_end)+1
    start=max(common,after_vision)
    if start>=len(b) or start<prefix_drop: raise ValueError('Cannot locate entity clause')
    return start,start-prefix_drop


def encode_entities(pipe,local,objects,instruction,device):
    prefix='Picture 1: <|vision_start|><|image_pad|><|vision_end|>'
    def inputs(text):
        return pipe.processor(text=[pipe.prompt_template_encode.format(prefix+text)],images=[local],
            padding=True,return_tensors='pt').to(device)
    baseline=inputs(instruction);base_ids=baseline.input_ids[0,baseline.attention_mask[0].bool()]
    vision=pipe.tokenizer.convert_tokens_to_ids('<|vision_end|>')
    byname={};features=[];offsets=[];names=list(dict.fromkeys(o['name'] for o in objects))
    # Small native VL batches avoid one full image encoding per instance.
    # Same-name instances share frozen features, but remain separate DiT groups.
    for first in range(0,len(names),4):
        group=names[first:first+4]
        texts=[pipe.prompt_template_encode.format(prefix+instruction+'\nObject: '+name+'.') for name in group]
        batch=pipe.processor(text=texts,images=[local]*len(group),padding=True,return_tensors='pt').to(device)
        hidden=pipe.text_encoder.model(input_ids=batch.input_ids,attention_mask=batch.attention_mask,
            pixel_values=batch.pixel_values,image_grid_thw=batch.image_grid_thw,use_cache=False,return_dict=True).last_hidden_state
        for index,name in enumerate(group):
            valid=batch.attention_mask[index].bool();ids=batch.input_ids[index,valid]
            start,offset=clause_start(base_ids,ids,vision,pipe.prompt_template_encode_start_idx)
            feature=hidden[index,valid][start:].detach().cpu().contiguous()
            byname[name]=(feature,offset)
    for obj in objects:
        name=obj['name']
        feature,offset=byname[name];features.append(feature);offsets.append(offset)
    dim=pipe.text_encoder.config.text_config.hidden_size
    return dict(entities=torch.cat(features) if features else torch.empty(0,dim,dtype=torch.bfloat16),
        entity_lengths=torch.tensor([len(f) for f in features],dtype=torch.long),
        entity_offsets=torch.tensor(offsets,dtype=torch.long))


def check(row,plan):
    path=Path(row['native_cache'])
    if not path.is_file(): return False
    with safe_open(str(path),framework='pt',device='cpu') as f:
        if json.loads(f.metadata()['contract'])!=d.cache_meta(row,plan): raise ValueError('Cache protocol changed')
        n=len(row['control_objects']);h=plan['height']//16;w=2*h+2*plan['padding_columns']
        if f.get_slice('support').get_shape()!=[h*w,n]: raise ValueError('Wrong condition supports')
        if f.get_slice('entity_lengths').get_shape()!=[n]: raise ValueError('Wrong entity groups')
    return True


def run(pack=d.PACK,smoke=False):
    plan,rows=d.inputs(pack);rows=d.selected(rows,smoke)
    size=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'));lr=int(os.environ.get('LOCAL_RANK','0'))
    missing=[r for r in rows[rank::size] if not check(r,plan)]
    if not missing: print(dict(cache_rank=rank,pending=0),flush=True);return
    if not torch.cuda.is_available(): raise ValueError('Allocate CUDA GPUs for feature caching')
    torch.cuda.set_device(lr);device=torch.device('cuda',lr);torch.set_num_threads(4)
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions,CONDITION_IMAGE_SIZE
    from qwen_edit_pano.paired_data import local_image
    pipe=QwenImageEditPlusPipeline.from_pretrained(plan['base_snapshot'],transformer=None,vae=None,
        torch_dtype=torch.bfloat16,local_files_only=True,low_cpu_mem_usage=True)
    pipe.text_encoder.requires_grad_(False).eval().to(device)
    for index,row in enumerate(missing,1):
        tick=time.monotonic()
        if not Path(row['condition_cache']).is_file() or not Path(row['posterior_cache']).is_file():
            raise ValueError('Missing reusable native Local/posterior cache: '+row['id'])
        local=local_image(row);w,h=calculate_dimensions(CONDITION_IMAGE_SIZE,local.width/local.height)
        local=pipe.image_processor.resize(local,h,w)
        with torch.no_grad():
            entity=encode_entities(pipe,local,row['control_objects'],plan['instruction'],device)
        native=load_file(row['condition_cache'],device='cpu')
        emb=native['embeddings'][native['mask'].bool()].contiguous()
        h=plan['height']//16;w=2*h
        if row['control_objects']:
            support,details=project_regions(row['control_objects'],h,w,plan['padding_columns'],plan['projection_supersample'])
        else: support=torch.zeros(h*(w+2*plan['padding_columns']),0,dtype=torch.bool);details=[]
        with np.load(row['object_region_supervision']['path'],allow_pickle=False) as masks:
            weights=region_weights(masks['instance'],masks['object_loss_valid'],
                [int(o['id']) for o in row['control_objects']],(plan['height']//8,plan['height']//4))
        values=dict(global_embeddings=emb,support=support,region_weights=weights,**entity)
        if not all(torch.isfinite(v).all() for v in values.values()): raise FloatingPointError(row['id'])
        path=Path(row['native_cache']);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp.safetensors')
        save_file(values,str(tmp),metadata={'contract':json.dumps(d.cache_meta(row,plan),sort_keys=True)})
        tmp.replace(path)
        d.atomic_json(path.with_suffix('.json'),dict(id=row['id'],objects=details,entity_tokens=int(entity['entities'].shape[0]),
            global_tokens=int(emb.shape[0]),GT_RGB_input=False,exact_GT_masks_input=False,
            scene_caption_input=False,global_features_reused=True))
        print(dict(stage='native_full_GT_cache',rank=rank,id=row['id'],completed=index,total=len(missing),
            seconds=time.monotonic()-tick),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pack',type=Path,default=d.PACK);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();run(a.pack,a.smoke)
