"""v11.1: separate original visual cues from registered instance references.

Original RGB is used only to abduct F; hidden C is text-conditioned on F/O.
No group transforms, room shell, object quota, world sampling, or adapter.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

from PIL import Image

from ..common import read, sha
from . import functional_pano_contracts_v11 as c
from . import functional_pano_io_v11_1 as io
from . import functional_pano_abduction_v11_1 as abduction
from . import world_generation as provider
from .assembly_taxonomy import vocabulary
from .assembly_presentation_visual import label_rows
from .functional_pano_visual_v11 import preview

GREEDY=dict(do_sample=False,num_beams=1,num_return_sequences=1,temperature=None,top_p=None,top_k=None,repetition_penalty=1.)


class GreedyLocalJSON(provider.MatchedLocalJSON):
    generation_profile=c.KIND+'_greedy'
    def ask(self,*args,**kwargs):
        with patch.object(provider,'MATCHED_OPTIONS',GREEDY):return super().ask(*args,**kwargs)


class DeferredLocalJSON:
    def __init__(self,model):self.model,self.client=model,None
    def ask(self,*args,**kwargs):
        if self.client is None:self.client=GreedyLocalJSON(self.model)
        return self.client.ask(*args,**kwargs)


EDIT_ITEM=c.obj(dict(path=dict(type='array',items=dict(anyOf=[dict(type='string'),dict(type='integer',minimum=0)])),value={}))
EDIT_SCHEMA=c.obj(dict(edits=dict(type='array',minItems=1,items=EDIT_ITEM)))


def edit_draft(draft,reply):
    c.wire(reply,EDIT_SCHEMA);result=deepcopy(draft)
    for edit in reply['edits']:
        path=edit['path'];value=deepcopy(edit['value'])
        if not path:result=value;continue
        target=result
        for key in path[:-1]:target=target[key]
        last=path[-1]
        if isinstance(target,list):
            if type(last) is not int or not 0<=last<len(target):raise ValueError('Edit list index does not exist')
        elif not isinstance(target,dict) or not isinstance(last,str):raise ValueError('Edit path does not address a JSON field')
        target[last]=value
    return result


class Questions:
    """Validated checkpoints; a failed draft gets one explicit JSON edit call."""
    def __init__(self,client,out,seed):self.client,self.out,self.seed=client,out,seed;(out/'calls').mkdir(parents=True,exist_ok=True)
    def __call__(self,stage,instruction,inputs,validator,budget,image=None,*,schema=None):
        schema=c.SCHEMAS[stage] if schema is None else schema
        prompt=instruction+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(schema,ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(inputs,ensure_ascii=False,allow_nan=False)
        signature=io.digest(dict(prompt=prompt,seed=self.seed,budget=budget,image=provider.image_bytes(image).hex() if image is not None else None))
        cache=self.out/'calls'/(stage+'.accepted.json')
        if cache.exists():
            saved=read(cache)
            if saved['input_sha256']!=signature or saved['value_sha256']!=io.digest(saved['value']):raise ValueError('Checkpoint changed: '+stage)
            return validator(saved['value'])
        folder=self.out/'calls'/stage;folder.mkdir(exist_ok=True);n=1
        while (folder/f'attempt_{n:03d}').exists():n+=1
        folder=folder/f'attempt_{n:03d}';folder.mkdir();path=folder/(stage+'.txt');draft=None
        print(json.dumps(dict(stage=stage,attempt=1,text_only=image is None)),flush=True)
        try:
            draft=self.client.ask(image,prompt,path,seed=self.seed,max_tokens=budget)
            gen=path.with_suffix('.generation.json')
            if gen.exists() and read(gen).get('finish_reason')=='length':raise ValueError('Unfinished response reached token limit')
            result=validator(draft)
        except (ValueError,KeyError,TypeError) as exc:
            error=type(exc).__name__+': '+str(exc);io.atomic_write(path.with_suffix('.validation.json'),dict(error=error))
            if 'token limit' in str(exc).lower() or draft is None:raise
            repair='''TASK: Return JSON field replacements that correct the invalid draft. Return ONLY
{"edits":[{"path":[...],"value":...}]}, not another full scene response. Paths are dictionary field
names / zero-based array indices; [] replaces the root. No deletion operation exists. Correct the
reported error using the exact existing references. Do not default coordinates to zero, delete
objects to pass validation, or invent observed IDs. To merge a proven physical duplicate in a
review, replace its invalid action with an explicit alias action. Group and object identifiers
are assigned by program, not names invented from the image. Preserve compatible choices.
EDIT_REPLY_SCHEMA:\n'''+json.dumps(EDIT_SCHEMA,ensure_ascii=False)+'\nTARGET_SCHEMA:\n'+json.dumps(schema,ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(dict(stage=stage,error=error,draft=draft,context=inputs),ensure_ascii=False,allow_nan=False)
            print(json.dumps(dict(stage=stage,attempt=2,protocol_edit=True,text_only=True)),flush=True)
            reply=self.client.ask(None,repair,folder/(stage+'_edits.txt'),seed=self.seed,max_tokens=budget)
            gen=(folder/(stage+'_edits.txt')).with_suffix('.generation.json')
            if gen.exists() and read(gen).get('finish_reason')=='length':raise ValueError('Unfinished edit response reached token limit')
            corrected=edit_draft(draft,reply);result=validator(corrected);draft=corrected
        io.atomic_write(cache,dict(input_sha256=signature,value=draft,value_sha256=io.digest(draft)))
        return result


F_PROMPT=abduction.PROMPT

C_FORMAT='''
Return world_reason,groups,objects matching the schema. Groups have activity,reason,function_ref,members.
function_ref is a zero-based F.activity_groups index or null for compatible everyday contents.
Group row i automatically has local reference g0,g1,...; groups contain NO coordinates or anchors.
members:[{ref,role}] references already observed/shared instances. New primary members are automatic.
objects contains ONLY NEW hidden instances, each defined once. Object row i automatically has local
reference n0,n1,... . NEVER output key or id fields. Same-class distinct instances are allowed; do not
reconstruct B.observed in objects. An observed instance serves its role through obs_ID membership.
Each object has category_id,description,reason,group_ref,role,size_m,yaw_deg,facing_ref,placement.
Choose category_id FIRST from DATASET_OBJECT_CLASSES; retain the concrete subtype in description.
Rooms/zones are not objects. group_ref is g0/g1/... or null; size_m is FULL [width,height,depth] in m.
yaw_deg is ALWAYS camera yaw: 0 faces +Z, +90 faces +X; facing_ref is null or an exact physical instance
reference and requests useful-front orientation. Groups never rotate or translate anything.
Placement is exactly ONE of the following modes, with actual parameters chosen for this scene:
 mode=polar: supply numeric azimuth_deg, distance_m, bottom_y_m. distance_m is actual horizontal
 centre distance r, not a frustum clearance. X=r*sin(a), Z=r*cos(a), Y=bottom_y_m+height/2.
 0=forward,+90=right,-90=left,+/-180=behind. bottom_y_m is the object's
 camera-Y box bottom, NOT a known floor height. Use observed furniture bottoms only as rough level clues.
 mode=on_top: supply exact physical parent_ref and numeric offset_xz_m:[dx,dz].
 This places this item's bottom on the parent's approximate camera-Y box top and uses explicit camera XZ
 offsets. Several belongings on the same host need different surface positions, not the same centre.
 mode=beside: supply exact physical parent_ref, side, numeric gap_m and shift_m.
 This puts it outside the parent's corresponding camera-axis box side at a SURFACE gap, aligns their box
 bottoms, and shifts along the other horizontal axis. left/right mean camera -X/+X; front/back +Z/-Z.
Use polar for a composition's main hidden furniture; on_top/beside for related members. Physical
parents are exact obs_ID or n-row references, never g-group references, floor/wall names or invented
names such as door_1. Do not copy an observed centre as an offset: no generic XYZ offset exists.
The box-top and same-bottom rules are approximations; gravity, floor, walls and exact surfaces are unknown.
There are no default scene coordinates. Choose each root's bearing/range/level to express the selected
surrounding organization, rather than placing unrelated roots at one repeated point.
'''

C_PROMPT='''Use ONE functional organization F and the immutable partial observation B to infer a coherent,
reasonably complete hidden continuation AROUND the camera. This is scene completion, not redetection of
the local photograph. The original image has already been interpreted in F. Ordinary furnishings and
belongings may exist outside the narrow view even if observed activities already work. Do not restrict
the world to missing essentials, choose a number from the composition with no quota or required sector.
Do not copy observed furniture or its surface belongings to new positions. Distinct unseen instances
can exist when they form an independent compatible continuation. Describe their contribution rather
than saying they were observed. Complete unseen compositions, not extra accessories on visible hosts.
Choose plausible metric distances and camera bearings for hidden roots, informed by F and the observed
scale. Normally a hidden independent root belongs outside the photographed forward sector; account
for partial visibility/occlusion where justified without inventing a precise room boundary. All objects
coexist in one world. Use explicit physical relations so related things move together.
''' + C_FORMAT

R_PROMPT='''Review this SAME compiled surrounding world. The image is an XZ HYPOTHESIS plot, NOT new visual
evidence. Original evidence is in F/B. Compare actual objects, functional memberships, requested layouts
and numeric diagnostics. Correct real problems: copying a specific observed instance; accidental
same-centre furniture; camera penetration; missed whole surrounding compositions; incompatible support
or beside relations. AABB overlap alone does not establish a real collision. Do not remove distinct
same-class objects or shrink the inventory to essential deficits. No quantity/direction quotas.
Return review_notes,additional_groups,additional_objects,actions. [] means no operation. Existing
things use stable grp_/hidden_/obs_ IDs. Additional object row i has local a0,a1,...; additional group
row i has ag0,ag1,... . Additions otherwise follow the initial record schema. One world, one review.
Actions are explicit typed operations on NEW objects only (never O):
 place: {type:"place",id,reason,placement}; orient: {type:"orient",id,reason,yaw_deg,facing_ref};
 resize: {type:"resize",id,reason,size_m}; regroup: {type:"regroup",id,reason,group_ref};
 alias: {type:"alias",id:duplicate_new_id,reason:physical_identity_evidence,canonical_id:exact_known_id}.
To keep an object send no action. Null placement is never an action. Aliases require the SAME physical
instance, not just the same category. Check actual XYZ, not only the written intention. Do not invent
original visual facts from orange boxes. Changes and additions all use the same numeric compiler.
ADDITIONS ONLY: additional_groups have activity,reason,function_ref,members, with implicit ag0,ag1,...
references. additional_objects have category_id,description,reason,group_ref,role,size_m,yaw_deg,
facing_ref,placement, with implicit a0,a1,... references. Do not put key/id fields in addition records.
group_ref is an existing grp_ID, a new ag-row reference, or null. Physical parent/facing references
are exact existing obs_/hidden_ IDs or a-row references. Never refer to initial objects as n0 here.
For polar placement distance_m is the actual camera-centre horizontal range and bottom_y_m the box
bottom in camera image-up Y. For on_top use a physical parent and camera offset_xz_m. For beside use
a physical parent, camera-axis side, surface gap_m and perpendicular shift_m; bottoms align by program.
The schema gives all required fields. All new instances must be genuine hidden additions, not copies
of B.observed. Groups never introduce a coordinate system or extra position offset.
'''


def execute(scene,client,seed,override=None):
    observed,b=io.context(scene);out=scene/'completion';out.mkdir(exist_ok=True);dest=out/'world_01';dest.mkdir(exist_ok=True)
    ask=Questions(client,out,seed)
    with Image.open(scene/'observation/input.png') as im:original=im.convert('RGB').copy()
    f=c.functional_answer(override,observed) if override is not None else ask(
        'functional_organization',F_PROMPT,
        dict(evidence_context=b,observed_instance_ids=[o['track_id'] for o in observed['objects']]),
        lambda v:abduction.decode(v,observed),3072,original,schema=abduction.schema_for(observed))
    inputs=dict(F=f,B=b,DATASET_OBJECT_CLASSES={k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE})
    def proposal(raw):
        config=c.proposal_answer(raw,observed,f);c.compile_world(observed,config,b['hfov'],b['image_size']);return config
    initial=ask('joint_world_configuration',C_PROMPT,inputs,proposal,10240,None)
    first,audit0=c.compile_world(observed,initial,b['hfov'],b['image_size']);folder=out/'initial_world';folder.mkdir(exist_ok=True)
    io.atomic_write(folder/'G_full.json',first);io.atomic_write(folder/'audit.json',audit0);image=preview(first,b['hfov'],folder)
    actual=[dict(id=o['track_id'],description=o.get('description'),center_m=o['center_local_m']['value'],
        size_aabb_m=o['size_aabb_local_m']['value'],observed=o['local_evidence']=='visible',display_code=label['code']) for o,label in zip(first['objects'],label_rows(first))]
    packet=dict(configuration=initial,actual_objects=actual,diagnostics=audit0)
    def reviewed(raw):
        config=c.apply_review(raw,initial,observed,f);c.compile_world(observed,config,b['hfov'],b['image_size']);return deepcopy(raw)
    review=ask('compiled_world_review',R_PROMPT,dict(inputs,WORLD=packet),reviewed,7168,image)
    config=c.apply_review(review,initial,observed,f);state,audit=c.compile_world(observed,config,b['hfov'],b['image_size'])
    state.update(completion_model_variant=c.KIND,functional_structure=f,functional_compositions=audit['functional_memberships'],
        observed_object_count=len(observed['objects']),new_object_count=len(config['objects']),completion_reason=config['world_reason'],
        world_state_ready=True,world_state_ready_scope='schema_and_approximate_object_state',semantics_verified=False,
        physical_validity_verified=False,causal_structure_identified=False)
    c.frozen(observed,state)
    trace=dict(kind=c.KIND,abduction_protocol=abduction.PROTOCOL,
        original_evidence=dict(rgb_sha256=b['rgb_sha256'],observed_instance_ids=[o['track_id'] for o in observed['objects']]),
        parents=c.PARENTS,values=dict(F=f,C=config),initial_configuration=initial,
        compiled_world_review=review,initial_diagnostics=audit0,B_sha256=io.digest(b),
        U=dict(seed=seed,decoding=GREEDY,root_F=f),hidden_configuration_used_original_RGB=False,
        function_origin='model_internal_override' if override is not None else 'original_visual_abduction',
        causal_structure_identified=False,real_world_counterfactual_claimed=False,one_world_only=True)
    for name,value in [('G_full.json',state),('final_audit.json',audit),('scm_trace.json',trace)]:io.atomic_write(dest/name,value)
    summary=dict(status='complete_needs_review',world_exported=True,observed=len(observed['objects']),initial_new=len(initial['objects']),
        content_added=len(review['additional_objects']),new=len(config['objects']),duplicate_aliases=len(config['aliases']),
        actions=len(review['actions']),observed_preserved=True,geometry_removed=0,
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),coincident_center_pairs=len(audit['coincident_centers']),
        compiled_relations=len(audit['compiled_relations']),unresolved_relations=len(audit['unresolved_relations']),
        support_adjustments=sum(e['adjusted'] for e in audit['support_packing']),one_world_only=True,
        semantics_verified=False,physical_validity_verified=False,
        output_files={name:sha(dest/name) for name in ('G_full.json','final_audit.json','scm_trace.json')})
    io.atomic_write(out/'summary.json',summary);(out/'last_failure.json').unlink(missing_ok=True);return summary


def generate(root,backend=None):
    root=Path(root).resolve();suite=io.check(root);m=read(root/io.META);client=backend;records=[]
    overrides=read(m['functional_override_file']) if m['functional_override_file'] else {};blocked={s['scene']:s for s in suite['blocked']}
    with io.run_lock(root):
        for item in suite['scenes']:
            scene=root/'scenes'/item['id']
            if item['id'] in blocked:result=dict(status='blocked_observation',world_exported=False,error=blocked[item['id']]['error'])
            else:
                result=io.saved_summary(scene)
                if result is None:
                    try:
                        if client is None:client=DeferredLocalJSON(suite['local_model'])
                        result=execute(scene,client,suite['seed'],overrides.get(item['id']))
                    except Exception as exc:
                        out=scene/'completion';out.mkdir(exist_ok=True);(out/'error.txt').write_text(traceback.format_exc())
                        result=dict(status='failed',world_exported=False,error=type(exc).__name__+': '+str(exc));io.atomic_write(out/'last_failure.json',result)
            records.append(dict(scene=item['id'],**result));print(json.dumps(records[-1],ensure_ascii=False),flush=True)
        io.check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def status(root):
    root=Path(root).resolve();suite=io.check(root);records=[];blocked={s['scene']:s for s in suite['blocked']}
    for item in suite['scenes']:
        scene=root/'scenes'/item['id'];v=io.saved_summary(scene) if item['id'] not in blocked else dict(status='blocked_observation',world_exported=False,error=blocked[item['id']]['error'])
        if v is None:
            p=scene/'completion/last_failure.json';v=read(p) if p.exists() else dict(status='pending',world_exported=False)
        records.append(dict(scene=item['id'],**v))
    return dict(status='checked_no_inference',scheduled=len(records),exported=sum(r['world_exported'] for r in records),records=records)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','repair-prepare','check','status','generate'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--observations-from',type=Path);p.add_argument('--scene',action='append')
    p.add_argument('--repair-from',type=Path)
    p.add_argument('--scene-plan',type=Path);p.add_argument('--subset',choices=('dev','heldout','all'),default='dev')
    p.add_argument('--model',type=Path);p.add_argument('--seed',type=int,default=3407);p.add_argument('--functional-override',type=Path)
    a=p.parse_args()
    try:
        if a.action=='repair-prepare':
            if not a.repair_from:p.error('repair-prepare requires --repair-from')
            if a.observations_from or a.scene or a.scene_plan or a.model or a.functional_override:
                p.error('repair uses the source schedule, model and fixed observations')
            result=io.repair_prepare(a.root,a.repair_from)
        elif a.action=='prepare':
            if a.repair_from:p.error('Use repair-prepare with --repair-from')
            if not a.observations_from:p.error('prepare requires --observations-from')
            if a.scene and a.scene_plan:p.error('Choose --scene or --scene-plan')
            selected=a.scene
            if a.scene_plan:
                plan=read(a.scene_plan);selected=plan['dev']+plan['heldout'] if a.subset=='all' else plan[a.subset]
            result=io.prepare(a.root,a.observations_from,selected,a.model,a.seed,a.scene_plan,a.functional_override)
        else:
            if a.observations_from or a.scene or a.scene_plan or a.model or a.functional_override or a.repair_from:p.error('Input selection is for prepare only')
            if a.action=='generate':result=generate(a.root)
            elif a.action=='status':result=status(a.root)
            else:
                s=io.check(a.root);result=dict(status='verified_no_model_calls',ready=len(s['ready']),blocked=len(s['blocked']))
        print(json.dumps(result,ensure_ascii=False),flush=True);return int(result['status']=='partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
