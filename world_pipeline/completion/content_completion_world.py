"""One functional content extension of a saved world; original objects immutable."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import traceback

from ..common import ROOT,read,write,sha,validate_graph,finite_vector
from . import placement_program_world as v1
from . import functional_relation_world as horizontal
from . import joint_translation_world as joint
from . import content_completion_contracts as contract
from . import content_completion_report as presentation

base,flat,placement=v1.base,v1.flat,v1.contract
KIND='functional_contents_single_extension_v1'
META='content_completion_run.json'
SCRIPT=ROOT/'qwen_edit_pano/scripts/complete_world_contents.sh'
DEFAULT_SOURCE=ROOT/'qwen_edit_pano/outputs/functional_relation_20261109_194729_MBVsVG'


class BackendFailure(RuntimeError):pass


def sources():
    return {str(p):sha(p) for p in (Path(__file__).resolve(),Path(contract.__file__).resolve(),Path(presentation.__file__).resolve(),
        Path(horizontal.__file__).resolve(),Path(joint.__file__).resolve(),Path(joint.contract.__file__).resolve(),SCRIPT)}


def source_check(root):
    if (root/horizontal.META).exists():return horizontal.check(root),'E1b'
    if (root/joint.META).exists():return joint.check(root),'E1'
    return v1.check(root),'v1'


def observed(scene):return read(scene/'observation/qwen/observer3d/G_obs.json')
def initial(scene):return read(scene/'initial/G_full.json')


def prepare(root,source):
    root,source=Path(root).resolve(),Path(source).resolve();suite,source_kind=source_check(source);bindings={};copies={}
    paths={}
    for s in suite['scenes']:
        scene=source/'scenes'/s['id'];summary=read(scene/'completion/summary.json')
        if not summary.get('world_exported'):raise ValueError('Require a valid exported source world: '+s['id'])
        if source_kind=='E1b':horizontal.verify(scene)
        elif source_kind=='E1':joint.verify_completion(scene)
        state=validate_graph(read(scene/'completion/world_01/G_full.json'));obs=observed(scene);case=base.load_case(scene/'observation','qwen')
        if state['scope']!='full' or not state.get('world_state_ready'):raise ValueError('Require a ready source world')
        contract.preserve(state,state,obs,case['hfov'],case['image_size'])
        fp=scene/'completion/scene_context.json'
        if not fp.exists():fp=scene/'initial/F.json'
        placement.context_answer(read(fp))
        paths[s['id']]=dict(G_full=scene/'completion/world_01/G_full.json',F=fp,summary=scene/'completion/summary.json')
        for p in paths[s['id']].values():bindings[str(p)]=sha(p)
    result=flat.prepare(root,source,source)
    for sid,files in paths.items():
        dest=root/'scenes'/sid/'initial';dest.mkdir()
        for name,p in files.items():
            q=dest/(name+'.json');shutil.copyfile(p,q);copies[str(q)]=sha(q)
    structure=dict(kind=KIND,worlds_per_scene=1,
        edges=[['saved_I/O/F/H','select_one_compatible_content_extension_Tplus'],
               ['specific_entity_names','dataset_category_mapping_K'],
               ['F/O/H/Tplus','joint_approximate_sizes_and_placements'],
               ['valid_fields','deterministic_XYZ_and_outside_view_checks'],
               ['immutable_O/H/valid_additions','one_G_full']],
        O_is_measured_H_is_hypothesized=True,existing_objects_frozen=True,
        world_sampling_used=False,probabilities_estimated=False,causal_structure_identified=False,
        training_performed=False,architecture_predicted=False,required_dependency_graph=False,
        object_count_quota=False,content_extension_passes=1)
    write(root/'content_model_structure.json',structure);copies[str(root/'content_model_structure.json')]=sha(root/'content_model_structure.json')
    write(root/META,dict(kind=KIND,source=str(source),source_kind=source_kind,source_sha256=sources(),
        original_files=bindings,copied_files=copies,worlds_per_scene=1,decoding=base.GREEDY,
        inherited_objects_immutable=True,overlap_policy='advisory_no_all_pair_optimization',
        pending_additions_policy='retain_in_audit_export_valid_subset_and_original_world'))
    check(root);return dict(result,method=KIND,source_kind=source_kind)


def check(root):
    suite=flat.check(root);meta=read(root/META)
    if meta.get('kind')!=KIND or meta['source_sha256']!=sources():raise ValueError('Content method changed; use a new directory')
    source_check(Path(meta['source']))
    for name,digest in {**meta['original_files'],**meta['copied_files']}.items():
        if sha(Path(name))!=digest:raise ValueError('Bound source/F changed: '+name)
    return suite


def packet(scene,state,obs):
    n=len(obs['objects']);caption=scene/'observation/qwen/observer2d/grounding.json'
    evidence=read(caption).get('evidence_description') if caption.exists() else None
    return dict(F=read(scene/'initial/F.json'),local_caption_fallible=evidence,
        evidence_policy='Caption is semantic context, not additional measured 3D state; do not relocate visible instances.',
        existing_objects=[dict(id=o['track_id'],name=o.get('description') or o.get('raw_category'),
            epistemic_status='measured_observation' if i<n else 'chosen_hidden_hypothesis_unmeasured',
            category_id=o['category_id']['value'],center_m=o['center_local_m']['value'],
            size_aabb_m=o['size_aabb_local_m']['value']) for i,o in enumerate(state['objects'])])


def output_files(scene):
    c=scene/'completion'
    return [c/'summary.json',c/'content_inventory.json',c/'addition_audit.json',c/'extension_diagnostics.json',
            c/'world_01/G_full.json',c/'world_01/numeric_review.json']


def verify(scene):
    receipt=read(scene/'completion/content_export_binding.json')
    if receipt!={str(p.relative_to(scene)):sha(p) for p in output_files(scene)}:raise ValueError('Saved content completion changed: '+scene.name)
    before=initial(scene);after=read(scene/'completion/world_01/G_full.json');obs=observed(scene);case=base.load_case(scene/'observation','qwen')
    contract.preserve(before,after,obs,case['hfov'],case['image_size'])
    sm=read(scene/'completion/summary.json')
    if sm['new']!=len(after['objects'])-len(obs['objects']) or sm['added_objects']!=len(after['objects'])-len(before['objects']):
        raise ValueError('Exported content counts disagree')
    return sm


def run_scene(scene,client):
    out=scene/'completion';dest=out/'world_01';dest.mkdir(parents=True,exist_ok=True);(out/'calls').mkdir(exist_ok=True)
    before=initial(scene);obs=observed(scene);case=base.load_case(scene/'observation','qwen')
    state=deepcopy(before);records=[];errors=[];calls=0;raw_inventory=None;layout_errors=[]
    metric_obs=dict(objects=[o for o in obs['objects'] if finite_vector(o['center_local_m']['value'],3)
        and finite_vector(o['size_aabb_local_m']['value'],3) and min(o['size_aabb_local_m']['value'])>0])
    bank=placement.reference_bank(metric_obs);context=packet(scene,before,obs)
    condition='\nFROZEN_CHOSEN_WORLD: '+json.dumps(context,ensure_ascii=False)+'\nOBSERVED_Y_REFERENCES: '+json.dumps(bank,ensure_ascii=False)+'\nORIGINAL_CAMERA_HFOV_DEG: '+str(case['hfov'])
    def ask(stage,prompt,validator,budget,attempts=1):
        nonlocal calls
        calls+=1;print(json.dumps(dict(scene=scene.name,stage=stage)),flush=True)
        try:return base.compact_ask(client,None,prompt,out/'calls'/(stage+'.txt'),validator,budget,attempts=attempts)
        except (ValueError,KeyError,TypeError):raise
        except Exception as exc:
            errors.append(dict(stage=stage,backend_failure=True,error=type(exc).__name__+': '+str(exc)))
            raise BackendFailure(str(exc)) from exc
    def make_object(record):
        actual,pose,audit=placement.realize(record['accepted'],bank,case['hfov'])
        oid=record['id'];entry=dict(id=oid,name=record['name'],category_id=record['category_id'],category_source=record['category_source'])
        tiny,_=flat.make_state(obs,[entry],{oid:dict(size_m=actual['intrinsic_size'])},{oid:pose},case['hfov'],case['image_size'])
        obj=tiny['objects'][-1]
        if max(abs(a-b) for a,b in zip(obj['center_local_m']['value'],actual['center']))>1e-7:raise ValueError('Unexpected coordinate change during export')
        record['coordinate_audit']=audit;return obj
    try:
        raw_inventory=ask('content_inventory',contract.CONTENT_PROMPT+condition,lambda v:v,4096,attempts=1)
        records=contract.inventory(raw_inventory,{o['track_id'] for o in before['objects']})
        for record in records:
            if record['outcome']=='deferred':continue
            try:
                decision=placement.name_review(record['name'])
                if decision['status']=='needs_name':
                    record['name']=ask('name_'+record['id'],'Clarify only this SAME chosen physical entity, return {"name": concrete noun or null}. No replacement inventory.\nTARGET: '+json.dumps(record,ensure_ascii=False)+condition,placement.name_answer,256)
                    decision=placement.name_review(record['name'])
                if decision['status']=='excluded':record.update(outcome='excluded',eligibility=decision);continue
                if decision['status']=='needs_name':record.update(outcome='deferred',error='No identifiable concrete physical noun');continue
                if decision['status']=='needs_category':
                    mapped=ask('category_'+record['id'],
                        'Map ONLY this complete physical noun to the dataset table. Return category_id (integer or null), entity_kind (physical_object,spatial_region,uncertain). '
                        'Do not replace the entity or map only a modifier. A room/zone is not an object; use null for it. No forced misc fallback.\nNOUN: '+
                        decision['classification_name']+'\nCATEGORY_TABLE: '+json.dumps(base.vocabulary()['categories']),placement.category_answer,384)
                    cid=mapped['category_id'];source='model_physical_noun_mapping_unverified'
                    decision.update(category_id=cid,entity_kind=mapped['entity_kind'])
                else:cid=decision['category_id'];source=decision['category_source']
                record['eligibility']=decision
                if cid is None:record.update(outcome='excluded',error='No eligible table mapping for chosen noun');continue
                record.update(category_id=cid,category_source=source,outcome='eligible',accepted={},field_errors={k:'not_placed' for k in placement.FIELDS})
            except BackendFailure:record.update(outcome='deferred',error='Backend failed during noun/mapping stage');raise
            except (ValueError,KeyError,TypeError) as exc:record.update(outcome='deferred',error=str(exc))
        eligible=[r for r in records if r['outcome']=='eligible']
        if eligible:
            targets=[{k:r[k] for k in ('id','name','contribution','distinct_instance')} for r in eligible]
            geometry_condition=condition+'\nFIXED_ADDITIONAL_INSTANCES: '+json.dumps(targets,ensure_ascii=False)
            try:
                fields,layout_errors=ask('content_layout',contract.LAYOUT_PROMPT+placement.EXPLANATION+geometry_condition,
                    lambda v:contract.layout_rows(v,[r['id'] for r in eligible],bank),8192,attempts=1)
                for r in eligible:r.update(fields[r['id']])
            except (ValueError,KeyError,TypeError) as exc:layout_errors.append(str(exc))
            for record in eligible:
                try:
                    v1.recover_fields(record,bank,ask,geometry_condition)
                    if record['field_errors']:raise ValueError('Unresolved numeric fields: '+str(record['field_errors']))
                    obj=make_object(record)
                    duplicate=contract.exact_duplicate(obj,state['objects'])
                    if duplicate:
                        patch_value=ask('duplicate_'+record['id'],
                            'Keep this SAME additional instance, name, dimensions and Y. Its same-noun complete box is identical to another frozen instance. '
                            'Return id and ONLY view_side,along_m,clearance_m,yaw_deg for a plausible distinct placement. No inventory changes. '+placement.EXPLANATION+
                            '\nTARGET: '+json.dumps(dict(id=record['id'],name=record['name'],accepted=record['accepted'],duplicate_of=duplicate))+geometry_condition,
                            lambda v:placement.extract_target(v,record['id'],placement.PLACEMENT),1024)
                        accepted,bad=placement.collect_fields(dict(record['accepted'],**patch_value),bank)
                        if bad:raise ValueError(str(bad))
                        record['accepted']=accepted;obj=make_object(record);duplicate=contract.exact_duplicate(obj,state['objects'])
                        if duplicate:raise ValueError('Exact same-noun box still duplicates '+duplicate)
                    state['objects'].append(obj)
                    contract.preserve(before,state,obs,case['hfov'],case['image_size'])
                    record.update(outcome='exported',exported_object=deepcopy(obj))
                except BackendFailure:record.update(outcome='deferred',error='Backend failed while placing this fixed instance');raise
                except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                    if state['objects'][-1]['track_id']==record['id']:state['objects'].pop()
                    record.update(outcome='deferred',error=str(exc))
    except BackendFailure:
        pass
    except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
        errors.append(dict(stage='content_extension',backend_failure=False,error=str(exc)))
    except Exception as exc:
        errors.append(dict(stage='content_extension',backend_failure=True,error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc()))
    for r in records:
        if r['outcome'] in ('pending','eligible'):r.update(outcome='deferred',error='Placement not completed; original world retained')
    n=len(obs['objects']);added=len(state['objects'])-len(before['objects']);counts=Counter(r['outcome'] for r in records)
    state['inherited_placement_metadata']={k:before[k] for k in ('coordinate_program_status','coordinate_program_audit','joint_placement_audit','vertical_layout_status') if k in before}
    state.pop('joint_placement_audit',None)
    state.update(completion_model_variant=KIND,world_state_ready=True,observed_object_count=n,new_object_count=len(state['objects'])-n,
        coordinate_program_status='frozen_prior_geometry_plus_addition_field_compilation',coordinate_program_audit='../addition_audit.json',
        vertical_layout_status='frozen_prior_Y_plus_approximate_addition_Y',
        content_extension_audit='../addition_audit.json',prior_hidden_object_count=len(before['objects'])-n,
        additional_content_count=added,deferred_content_count=counts['deferred'],semantics_verified=False,physical_validity_verified=False)
    review=contract.preserve(before,state,obs,case['hfov'],case['image_size'])
    write(out/'content_inventory.json',dict(raw=raw_inventory,records=[{k:r.get(k) for k in ('id','name','contribution','distinct_instance','metadata_warnings')} for r in records]))
    write(out/'addition_audit.json',records);write(out/'extension_diagnostics.json',dict(errors=errors,layout_errors=layout_errors))
    write(dest/'G_full.json',state);write(dest/'numeric_review.json',review)
    backend_failed=any(e['backend_failure'] for e in errors)
    sm=dict(status='complete_needs_review',method=KIND,world_exported=True,observed=n,
        prior_hidden=len(before['objects'])-n,new=len(state['objects'])-n,added_objects=added,
        proposed_additions=len(records),excluded_additions=counts['excluded'],deferred_additions=counts['deferred'],
        extension_status='backend_failed_valid_world_retained' if backend_failed else 'extended_with_deferred_items' if counts['deferred'] else 'contents_extended_needs_review' if added else 'unchanged_no_exported_additions',
        protocol_errors=len(errors)+len(layout_errors),model_stages=calls,backend_failed=backend_failed,
        original_world_preserved=True,one_world_only=True,world_sampling_used=False,probabilities_estimated=False,
        object_count_quota=False,overlap_candidates=len(review['overlap_candidates']),semantics_verified=False,physical_validity_verified=False)
    write(out/'summary.json',sm);write(out/'content_export_binding.json',{str(p.relative_to(scene)):sha(p) for p in output_files(scene)})
    return sm


def generate(root,backend=None):
    suite=check(root);client=backend;rows=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id']
        if (scene/'completion/summary.json').exists():sm=verify(scene)
        else:
            if client is None:client=base.GreedyLocalJSON(suite['local_model'])
            sm=run_scene(scene,client)
        rows.append(dict(scene=s['id'],**sm));print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    check(root)
    return dict(status='partial_or_failed' if any(r['backend_failed'] for r in rows) else 'complete_needs_review',records=rows,worlds_per_scene=1)


def report(root):
    suite=check(root)
    for s in suite['scenes']:
        p=root/'scenes'/s['id']
        if (p/'completion/summary.json').exists():verify(p)
    return presentation.report(root,suite,flat,base,initial,observed)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,default=DEFAULT_SOURCE);a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':r=prepare(root,a.source)
        elif a.action=='check':check(root);r=dict(status='verified_no_model_calls')
        elif a.action=='generate':r=generate(root)
        else:r=report(root)
        print(json.dumps({k:v for k,v in r.items() if k!='records'},ensure_ascii=False),flush=True)
        return int(r['status']=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
