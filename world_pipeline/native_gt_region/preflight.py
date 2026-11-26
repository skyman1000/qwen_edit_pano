"""CPU source/header checks; no model weights, hashing, CUDA or downloads."""
import argparse
from pathlib import Path

from . import data as d
from ..object_world.cache import check_condition,check_posterior


def check(pack=d.PACK):
    plan,rows=d.inputs(pack)
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    if {r['scene_id'] for r in train}&{r['scene_id'] for r in val}:raise ValueError('Train/val building overlap')
    for i,row in enumerate(train,1):
        check_condition(row['condition_cache']);check_posterior(row['posterior_cache'],plan['height'])
        if row['local_condition']['face_index']!=2 or row['frame']!='local_view_x_right_y_image_up_z_forward_metres':
            raise ValueError('Frame/Local convention changed')
        if not Path(row['object_region_supervision']['path']).is_file(): raise ValueError('Missing instance supervision')
        if len({o['id'] for o in row['control_objects']})!=len(row['control_objects']):raise ValueError('Duplicate instance')
        if i%1000==0:print(dict(CPU_headers=i,total=len(train)),flush=True)
    result=dict(train=len(train),val=len(val),train_val_house_overlap=0,
        original_native_reference_headers_checked=len(train),target_posterior_headers_checked=len(train),
        new_VL_condition_caches_complete=all(Path(r['native_cache']).is_file() for r in train),
        GPU_tested=False,hashes_computed=False,
        note='Fixed Local/task features reused; new entity caches are created by the user-run GPU stage; CPU checks do not certify image quality or VRAM')
    d.atomic_json(pack/'CPU_PREFLIGHT.json',result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pack',type=Path,default=d.PACK);check(p.parse_args().pack)
