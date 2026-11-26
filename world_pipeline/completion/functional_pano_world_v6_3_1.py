"""RGB/frozen O -> one functional AABB world; fresh F/C/review, no orientation."""
import argparse
from copy import deepcopy
from datetime import datetime
from html import escape
import json
from pathlib import Path
import shutil
import sys
import traceback

from PIL import Image

from ..common import read, sha, validate_new_output, write
from . import functional_pano_contracts_v6_3_1 as c
from . import functional_pano_io_v6_3_1 as io
from . import functional_pano_runtime_v6_3_1 as runtime
from . import functional_pano_reporting_v6_3_1 as reporting
from .functional_pano_visual_v6_3 import preview
from .assembly_taxonomy import vocabulary

GROUPS=('baseline9','validation_a6','validation_b6')


def execute(scene,client,seed=3407,override=None):
    observed,b=io.context(scene);out=scene/'completion';out.mkdir(exist_ok=True)
    dest=out/'world_01';dest.mkdir(exist_ok=True)
    ask=runtime.Questions(client,out,seed,observed)
    with Image.open(scene/'observation/input.png') as im:original=im.convert('RGB').copy()
    f=c.functional(override,observed) if override is not None else ask('functional_organization',runtime.F_PROMPT,dict(B=b),
        lambda v:c.functional(v,observed),3072,original)
    inputs=dict(F=f,B=c.generation_context(b),ALLOWED_NEW_CATEGORIES=list(c.LABEL_TO_ID),
        RETURN_TASK='Predict inferred new_objects only. B.observed stays read-only; never echo its records.')
    def proposal(raw):
        result=c.proposal(raw,observed,f);c.compile_world(observed,result,b['hfov'],b['image_size']);return result
    recovered=out/'recovered_v6_3_initial.json'
    if recovered.exists():
        initial=c.original.proposal(read(recovered)['raw_value'],observed,f)
        initial_origin='revalidated_v6_3_checkpoint'
    else:
        initial=ask('joint_world_configuration',runtime.C_PROMPT,inputs,proposal,8192,original)
        initial_origin='new_delta_generation'
    first,initial_audit=c.compile_world(observed,initial,b['hfov'],b['image_size'])
    folder=out/'initial_world';folder.mkdir(exist_ok=True)
    io.atomic_write(folder/'G_full.json',first);io.atomic_write(folder/'audit.json',initial_audit)
    review_image=preview(first,b['hfov'],original,folder)
    actual=[dict(id=o['track_id'],category=c.classes()[str(o['category_id']['value'])],
        center_m=o['center_local_m']['value'],size_aabb_m=o['size_aabb_local_m']['value'],
        observed=False) for o in first['objects'][len(observed['objects']):]]
    packet=dict(configuration=c.snapshot(initial),inferred_actual_objects=actual,diagnostics=initial_audit,
                preview_is_hypothesis_not_original_evidence=True)
    def review(raw):
        result=c.review(raw,initial,observed,f);c.compile_world(observed,result,b['hfov'],b['image_size']);return deepcopy(raw)
    reviewed=ask('compiled_world_review',runtime.R_PROMPT,dict(inputs,WORLD=packet),review,8192,review_image)
    config=c.review(reviewed,initial,observed,f)
    state,audit=c.compile_world(observed,config,b['hfov'],b['image_size'])
    state.update(completion_model_variant=c.KIND,functional_structure=f,
        functional_compositions=audit['functional_memberships'],observed_object_count=len(observed['objects']),
        new_object_count=len(config['objects']),completion_reason=config['world_reason'],
        orientation_predicted=False,size_semantics='full camera-axis AABB edge lengths',
        world_state_ready=True,world_state_ready_scope='schema_categories_finite_AABB_layout',
        semantics_verified=False,physical_validity_verified=False,causal_structure_identified=False)
    flat=dict(frame=state['frame'],size_semantics=state['size_semantics'],orientation_predicted=False,
        excluded_new_categories=c.EXCLUDED,
        objects=[dict(id=o['track_id'],name=vocabulary()['categories'].get(str(o['category_id']['value']),'unmapped'),
            category_id=o['category_id']['value'],category_valid=o['category_id']['valid'],
            allowed_for_new=o['category_id']['value'] in c.ALLOWED,
            center_local_m=o['center_local_m']['value'],size_aabb_local_m=o['size_aabb_local_m']['value']) for o in state['objects']])
    trace=dict(kind=c.KIND,parents={'F':[],'C':['F'],'X':['C']},values=dict(F=f,C=config),
        error_feedback_protocol=c.PROTOCOL,
        initial_configuration=initial,compiled_world_review=reviewed,initial_diagnostics=initial_audit,
        initial_origin=initial_origin,
        original_evidence=dict(rgb_sha256=b['rgb_sha256'],observed_ids=[o['track_id'] for o in observed['objects']]),
        B_sha256=io.digest(b),U=dict(seed=seed,decoding=runtime.DECODING),
        execution_order=['F','C0','X0','review_C1','X1'],orientation_predicted=False,
        functional_origin='model_internal_override' if override is not None else 'original_visual_abduction',
        causal_structure_identified=False,real_world_counterfactual_claimed=False,one_world_only=True)
    for name,value in [('G_full.json',state),('objects_aabb.json',flat),('final_audit.json',audit),('scm_trace.json',trace)]:
        io.atomic_write(dest/name,value)
    before={o['id']:o for o in initial['objects']};after={o['id']:o for o in config['objects']}
    changed=sum(any(before[k][field]!=after[k][field] for field in ('category_id','role','size_m','placement'))
                for k in before.keys()&after.keys())
    summary=dict(status='complete_needs_review',world_exported=True,observed=len(observed['objects']),
        initial_new=len(initial['objects']),content_added=len(after.keys()-before.keys()),new=len(config['objects']),
        duplicate_aliases=len(config['aliases']),updates=changed,observed_preserved=True,
        orientation_predicted=False,compiled_relations=len(audit['compiled_relations']),
        unresolved_relations=len(audit['unresolved_relations']),exact_record_candidates=len(audit['exact_record_candidates']),
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),geometry_removed=0,
        unmapped_observed=sum(not o['category_id']['valid'] for o in observed['objects']),
        semantics_verified=False,physical_validity_verified=False,one_world_only=True,
        output_files={n:sha(dest/n) for n in ('G_full.json','objects_aabb.json','final_audit.json','scm_trace.json')})
    io.atomic_write(out/'summary.json',summary);(out/'last_failure.json').unlink(missing_ok=True)
    return summary


def generate(root,backend=None):
    root=Path(root).resolve();suite=io.check(root);meta=read(root/io.META)
    overrides=read(meta['functional_override_file']) if meta['functional_override_file'] else {}
    client=backend;records=[]
    with io.run_lock(root):
        for item in suite['scenes']:
            scene=root/'scenes'/item['id'];result=io.saved_summary(scene)
            if result is None:
                try:
                    if client is None:client=runtime.DeferredLocalJSON(suite['local_model'])
                    result=execute(scene,client,suite['seed'],overrides.get(item['id']))
                except Exception as exc:
                    out=scene/'completion';out.mkdir(exist_ok=True);(out/'error.txt').write_text(traceback.format_exc())
                    result=dict(status='failed',world_exported=False,error=type(exc).__name__+': '+str(exc))
                    io.atomic_write(out/'last_failure.json',result)
            records.append(dict(scene=item['id'],**result));print(json.dumps(records[-1],ensure_ascii=False),flush=True)
        io.check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def prepare_batch(root,source,seed=None,functional_override=None):
    root=validate_new_output(root);source=Path(source).resolve()
    # Read the existing schedule only. Never carry old F/C/exports into this run.
    suites={name:read(source/name/'suite.json') for name in GROUPS}
    all_overrides=read(functional_override) if functional_override else {}
    known={s['id'] for suite in suites.values() for s in suite['scenes']}
    if set(all_overrides)-known:raise ValueError('F override contains an unscheduled scene ID')
    root.mkdir(parents=True);records=[]
    for name in GROUPS:
        overrides=None
        if functional_override:
            selected={s['id'] for s in read(source/name/'suite.json')['scenes']}
            overrides=root/(name+'_F_override.json')
            write(overrides,{k:v for k,v in all_overrides.items() if k in selected})
        records.append(dict(group=name,**io.prepare(root/name,source/name,seed,overrides)))
    write(root/'batch.json',dict(kind=c.KIND,groups=list(GROUPS),observations_from=str(source),
        orientation_predicted=False,fresh_F_C_review=True,completion_outputs_reused=False,records=records))
    write_index(root,records)
    return dict(status='prepared_no_model_calls',root=str(root),scheduled=sum(r['scheduled'] for r in records),records=records)


def write_index(root,records):
    cards=[]
    for record in records:
        name=record['group'];report=record.get('report',name+'_report')
        cards.append('<li><a href="'+escape(report)+'/index.html">'+escape(name)+'</a><pre>'+escape(json.dumps(record,ensure_ascii=False,indent=2))+'</pre></li>')
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.3.1</title>'
        '<h1>功能组合 → 类别、位置、相机轴 AABB 尺寸</h1><p>明确新增清单与只读观测；修复模式保留成功世界。新增排除 furniture/objects/misc；无朝向，编号＋类别短标签。'
        '观测固定。报告在各组运行后可用。ERP 是对象状态投影。</p><ul>'+''.join(cards)+'</ul>')


def generate_batch(root,backend=None):
    root=Path(root).resolve()
    if read(root/'batch.json')['kind']!=c.KIND:raise ValueError('Use a prepared v6.3.1 batch')
    client=backend or runtime.DeferredLocalJSON(read(root/GROUPS[0]/'suite.json')['local_model'])
    records=[]
    for name in GROUPS:
        dest=root/name;output=root/(name+'_report')
        if output.exists():result=reporting.report_saved(dest,output)
        else:
            result=generate(dest,client)
            if result['status']=='partial_or_failed':output=root/(name+'_report_partial_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            result=reporting.report_saved(dest,output,expected_records=result['records'])
        record=dict(group=name,status=result['status'],scheduled=result['scheduled'],exported=result['exported'],report=output.name)
        records.append(record);print(json.dumps(record,ensure_ascii=False),flush=True);write_index(root,records)
    result=dict(status='complete_needs_review' if all(r['status']=='complete_needs_review' for r in records) else 'partial_or_failed',records=records)
    write(root/'batch_results.json',result);return result


def repair_batch(root,source):
    """Snapshot immutable exports/checkpoints; do not copy an in-progress tree."""
    from . import functional_pano_io_v6_3 as previous
    root=validate_new_output(root);source=Path(source).resolve();suites={};old_metas={}
    for name in GROUPS:
        suites[name]=previous.check(source/name);old_metas[name]=read(source/name/previous.META)
    root.mkdir(parents=True);records=[]
    for name in GROUPS:
        result=io.prepare(root/name,source/name,functional_override=old_metas[name]['functional_override_file'])
        bindings={};complete=0;recovered=0;functional=0
        overrides=read(old_metas[name]['functional_override_file']) if old_metas[name]['functional_override_file'] else {}
        for item in suites[name]['scenes']:
            oldscene=source/name/'scenes'/item['id'];scene=root/name/'scenes'/item['id'];out=scene/'completion'
            saved=previous.saved_summary(oldscene)
            if saved is not None:
                out.mkdir();world=out/'world_01';world.mkdir()
                for filename in saved['output_files']:
                    p=oldscene/'completion/world_01'/filename;shutil.copyfile(p,world/filename);bindings[str(p)]=sha(p)
                p=oldscene/'completion/summary.json';shutil.copyfile(p,out/'summary.json');bindings[str(p)]=sha(p)
                io.saved_summary(scene);complete+=1
                continue
            fp=oldscene/'completion/calls/functional_organization.accepted.json'
            f=overrides.get(item['id'])
            if fp.exists():
                cached=read(fp)
                if io.digest(cached['value'])!=cached['value_sha256']:raise ValueError('Original F checkpoint changed')
                folder=out/'calls';folder.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(fp,folder/fp.name);bindings[str(fp)]=sha(fp);functional+=1;f=cached['value']
            cp=oldscene/'completion/calls/joint_world_configuration.accepted.json'
            if cp.exists() and f is not None:
                cached=read(cp)
                if io.digest(cached['value'])!=cached['value_sha256']:raise ValueError('Original C checkpoint changed')
                observed,_=io.context(scene)
                c.original.proposal(cached['value'],observed,c.functional(f,observed))
                out.mkdir(exist_ok=True);p=out/'recovered_v6_3_initial.json'
                write(p,dict(source=str(cp),source_sha256=sha(cp),raw_value=cached['value']))
                bindings[str(cp)]=sha(cp);bindings[str(p)]=sha(p);recovered+=1
        meta=read(root/name/io.META);meta['input_sha256'].update(bindings)
        meta.update(repair_from=str(source/name),completion_outputs_reused=True,
            inherited_completed=complete,recovered_initial_configurations=recovered)
        write(root/name/io.META,meta);io.check(root/name)
        records.append(dict(group=name,**result,inherited_complete=complete,
            reused_functional_checkpoints=functional,recovered_initial_configurations=recovered,
            pending=len(suites[name]['scenes'])-complete))
    write(root/'batch.json',dict(kind=c.KIND,groups=list(GROUPS),repair_from=str(source),
        protocol=c.PROTOCOL,completion_outputs_reused=True,fresh_F_C_review=False,records=records))
    write_index(root,records)
    return dict(status='prepared_repair_no_model_calls',root=str(root),records=records)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','repair','check','resume','status'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--observations-from',type=Path)
    p.add_argument('--repair-from',type=Path)
    p.add_argument('--seed',type=int);p.add_argument('--functional-override',type=Path)
    a=p.parse_args()
    try:
        if a.action=='prepare':
            if not a.observations_from:p.error('prepare requires --observations-from ORIGINAL_BATCH')
            result=prepare_batch(a.root,a.observations_from,a.seed,a.functional_override)
        elif a.action=='repair':
            if not a.repair_from:p.error('repair requires --repair-from ORIGINAL_V6_3_BATCH')
            result=repair_batch(a.root,a.repair_from)
        elif a.action=='resume':result=generate_batch(a.root)
        else:
            groups=[]
            for name in GROUPS:
                suite=io.check(a.root/name);saved=[io.saved_summary(a.root/name/'scenes'/s['id']) for s in suite['scenes']]
                groups.append(dict(group=name,scheduled=len(suite['scenes']),exported=sum(v is not None for v in saved)))
            result=dict(status='checked_no_inference',groups=groups)
        print(json.dumps(result,ensure_ascii=False),flush=True);return int(result['status']=='partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
