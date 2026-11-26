"""One object world conditioned on local observations; no room/wall model.

Reuse successful semantic/metric stages when available. Only an incompatible
placement hypothesis may be explicitly revised, once, at fixed inventory/size.
"""
import argparse
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import shutil
import sys
import traceback

from ..common import ROOT,read,write,sha,validate_graph
from . import functional_program_slots as slots
from . import assembly_parametric as parametric,assembly_spatial as spatial
from .assembly_panorama_geometry import region_satisfied

core=slots.core
base=slots.base
KIND='functional_object_world_without_architecture_v1'
META='object_world_run.json'
CACHE_FILES=('functional_outline.json','functional_plan.json','classification.json',
    'world_01/scene_frame.json','world_01/dimension_stage.json','world_01/geometry_world.json','world_01/execution.json')


def sources():return {str(p):sha(p) for p in (Path(__file__).resolve(),ROOT/'qwen_edit_pano/scripts/functional_object_world.sh')}


def prepare(root,source):
    root=Path(root).resolve();source=Path(source).resolve()
    if (source/slots.META).exists():slots.check(source)
    result=slots.prepare(root,source);suite=read(root/'suite.json');cache={};reused=0
    for s in suite['scenes']:
        old=source/'scenes'/s['id']/'completion';dest=root/'scenes'/s['id']/'reused_inputs'
        if not all((old/name).is_file() for name in CACHE_FILES):continue
        for name in CACHE_FILES:
            p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old/name,p)
            cache[str(p.relative_to(root))]=dict(sha256=sha(p),source=str(old/name))
        reused+=1
    write(root/META,dict(kind=KIND,source_sha256=sources(),reused_files=cache,architecture_model_used=False,
        room_bounds_used=False,wall_planes_predicted=False,worlds_per_scene=1,placement_revision_rounds=1))
    graph=dict(kind=KIND,edges=[['RGB/observed_state','functional_hypothesis'],['functional_hypothesis/observed_state','hidden_inventory'],
        ['inventory/form/observed_state','metric_hypothesis'],['metric/observed_state','object_constraints'],
        ['incompatible_placement','bounded_same_inventory_placement_revision'],['observed_state/hidden_objects','one_object_world']],
        architecture_model_used=False,real_causal_structure_identified=False,world_sampling_used=False,probabilities_estimated=False)
    write(root/'object_world_model.json',graph)
    # The inherited file name is retained for tooling, with the actual graph.
    write(root/'grounded_mechanism_graph.json',graph)
    check(root);return dict(result,method=KIND,reused_semantic_metric_scenes=reused)


def check(root):
    suite=slots.check(root);m=read(root/META)
    if m.get('kind')!=KIND or m['source_sha256']!=sources():raise ValueError('Object world source changed; use a new output directory')
    for name,b in m['reused_files'].items():
        if sha(root/name)!=b['sha256']:raise ValueError('Reused semantic/metric input changed')
    return suite


def compile_objects(case,observed,world,layout,plane):
    """No finite room bounds. Do not force a nominal region on observed hosts."""
    contracts={o['id']:o for o in world['objects']};groups={g['key']:g for g in world['groups']};fixed={}
    for o in world['objects']:
        root=o
        while root['attachment']['host'] in contracts:root=contracts[root['attachment']['host']]
        if root['attachment']['host'] is None:fixed[o['id']]=groups[o['group']]['layout_region']
    repair=partial(spatial.articulated_repair,support_centres=True,fixed_regions=fixed,surface_proximity=True)
    result=parametric.compile_layout(case,observed,world,layout,plane,repairer=repair)
    r=result['review'];solver=r['program_solver'];boxes={o['id']:o for o in result['items']}
    wrong=[oid for oid,region in fixed.items() if not region_satisfied(boxes[oid],region,case['hfov'])]
    passed=(not r['hard_violations'] and not solver['contact_and_frustum_linear_violations'] and
        not solver['final_overlaps'] and not r['attachment_contact_failures'] and not wrong)
    r.update(geometry_contract_passed=bool(passed),fixed_region_by_object=fixed,spatial_program_violations=wrong,
        observed_host_nominal_regions_enforced=False,room_bounds_used=False,wall_planes_predicted=False,
        scope='AABB_visibility_contact_and_overlap_checks_not_architecture_or_physical_certification')
    return result


def review_objects(observed,world,solved,frame):
    rows=core.installation_review(observed,world,solved,frame)
    by={o['id']:o for o in world['objects']};items={o['id']:o for o in solved['items']};warnings=[];blocking=[]
    for row in rows:
        obj=by[row['id']];box=items[row['id']];kind=obj.get('declared_installation',obj['attachment'])['kind']
        optional=kind in ('wall','ceiling','unknown')
        below=box['center'][1]-box['size'][1]/2<frame['floor']['floor_y_m']-2e-5
        row.update(required_for_world_export=not optional or below,declared_kind=kind)
        if optional and not below:
            row.update(resolved_under_declared_hypotheses=False,verification='not_evaluated_no_architecture_model',
                error='Installation is a declared assumption; no wall/ceiling model is constructed')
            warnings.append(row['id'])
        elif not row['resolved_under_declared_hypotheses']:blocking.append(row['id'])
    ready=bool(solved['review']['geometry_contract_passed']) and not blocking
    return dict(installation_review=rows,installation_assumptions_unverified=warnings,blocking_installations=blocking,
        layout_proxy_passed=ready,physical_geometry_verified=False,semantics_verified=False,architecture_model_used=False)


def revision_targets(world,solved,review):
    contracts={o['id']:o for o in world['objects']};bad=set(review['blocking_installations'])
    faces=solved['review']['program_solver'].get('observed_host_region_search',{})
    for root,row in faces.items():
        if row['selected'] is None:
            for oid in contracts:
                node=oid
                while node in contracts:
                    if node==root:bad.add(oid);break
                    node=contracts[node]['attachment']['host']
    if not bad:
        bad.update(r['id'] for r in solved['review']['objects'] if r['intersects_input_box_proxy'] or r['camera_inside_box_proxy'])
        for pair in solved['review']['program_solver']['final_overlaps']:bad.update(i for i in (pair['a'],pair['b']) if i in contracts)
    return sorted(bad)


def revise_placements(program,categories,case,dimensions,targets,solved,ask):
    revised=deepcopy(program);changes=[]
    for gid_key in targets:
        found=[(a,o) for a in revised['assemblies'] for o in a['new_instances'] if a['id']+'_'+o['key']==gid_key]
        if len(found)!=1:raise ValueError('Unknown placement revision target')
        a,obj=found[0];others=[o for o in a['new_instances'] if o['key']!=obj['key']]
        group=dict(objects=a['new_instances']);options=slots.host_options(case,others)
        prompt=('Correct ONLY the placement/installation of CURRENT_OBJECT in the SAME object world. '
            'Its previous support+size cannot realize the hidden pose. Preserve object type, category, identity and intrinsic dimensions. '
            'Return JSON with exactly kind,host,placement,form. No other objects or fields. '
            'kind is floor/wall/ceiling/unknown/top/seat/shelf/hang; floor/wall/ceiling/unknown require host=null. '
            'Hosted choices must use an exact kind+host in HOST_OPTIONS without creating a support cycle. '
            'A spare floor placement is allowed when appropriate to this concrete object; do not call ordinary floor objects wall mounted. '
            'form must describe the same physical configuration/dimensions, updating only incompatible placement/use wording. '
            'The object must be wholly outside the original camera. Do not move an observed host, shrink the object, '
            'add a room boundary, or keep the incompatible host merely to repeat the old text. '
            '\nCURRENT_OBJECT: '+json.dumps(obj,ensure_ascii=False)+'\nFUNCTION: '+a['function']+
            '\nFIXED_DIMENSIONS: '+json.dumps(dimensions[gid_key])+'\nASSEMBLY: '+json.dumps(a,ensure_ascii=False)+
            '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False)+
            '\nHOST_OPTIONS: '+json.dumps(options,ensure_ascii=False)+
            '\nINFEASIBLE_SUPPORT_TREES: '+json.dumps(solved['review']['program_solver'].get('observed_host_region_search',{})))
        def answer(v):
            if not isinstance(v,dict) or set(v)!={'kind','host','placement','form'}:raise ValueError('Return kind,host,placement,form only')
            base.text(v['form'],'form');item={k:deepcopy(obj[k]) for k in ('key','concrete_type','purpose')};item['form']=v['form']
            value={k:v[k] for k in ('kind','host','placement')};value.update(affordances=obj['affordances'],use_target=obj.get('use_target'))
            record=slots.installation_answer(value,item,case,others,group)
            candidate=deepcopy(revised)
            ca=next(g for g in candidate['assemblies'] if g['id']==a['id']);ca['new_instances']=[record if o['key']==obj['key'] else o for o in ca['new_instances']]
            core.program_answer(candidate,case);return record
        record=ask('placement_revision_'+gid_key,None,prompt,answer,768)
        changes.append(dict(id=gid_key,before=deepcopy(obj),after=deepcopy(record),intrinsic_dimensions_changed=False))
        a['new_instances']=[record if o['key']==obj['key'] else o for o in a['new_instances']]
    if [(a['id'],[(o['key'],o['concrete_type'],categories[a['id']][o['key']]['category_id']) for o in a['new_instances']]) for a in revised['assemblies']]!=[
        (a['id'],[(o['key'],o['concrete_type'],categories[a['id']][o['key']]['category_id']) for o in a['new_instances']]) for a in program['assemblies']]:raise AssertionError('Placement revision changed inventory')
    return revised,changes


def run_scene(scene,provider,allow_model):
    out=scene/'completion';out.mkdir(exist_ok=True);(out/'calls').mkdir(exist_ok=True);dest=out/'world_01';dest.mkdir(exist_ok=True)
    status=dict(status='failed',method=KIND,world_exported=False,one_world_only=True,world_sampling_used=False,
        probabilities_estimated=False,observed_preserved=True,new=0,proposed=0,stage='prepare',architecture_model_used=False)
    def ask(name,image,prompt,validator,budget=4096):
        status['stage']=name;print(json.dumps(dict(scene=scene.name,stage=name)),flush=True)
        if not allow_model:raise RuntimeError('CPU replay requires cached input for '+name)
        return base.compact_ask(provider,image,prompt,out/'calls'/(name+'.txt'),validator,budget,1 if '_coordinates_' in name else 2)
    try:
        case=base.load_case(scene/'observation','qwen');observed=validate_graph(read(case['state']));status['observed']=len(observed['objects'])
        case['observed_support_domains']=base.host_domains(case,observed);write(out/'case.json',case)
        cached=scene/'reused_inputs';reused=(cached/'world_01/execution.json').exists();board=None
        if reused:
            outline=read(cached/'functional_outline.json');program=core.program_answer(read(cached/'functional_plan.json'),case)
            categories=read(cached/'classification.json');frame=read(cached/'world_01/scene_frame.json');frame['ceiling_y_m']=None
            geometric=read(cached/'world_01/geometry_world.json');layout=read(cached/'world_01/execution.json')['layout']
            dims=read(cached/'world_01/dimension_stage.json')['dimensions']
        else:
            _,board=base.observation_board(case,observed,out/'observation_board.png')
            outline=ask('functional_outline',board,core.outline_prompt(case),core.outline_answer,1536);write(out/'functional_outline.json',outline)
            program=ask('realization_program',None,'One object program',lambda v:core.program_answer(v,case),8192)
            categories=core.classify(program,ask)
            # Floor level is a metric prior. No wall, room or ceiling inference.
            frame=core.scene_frame(case,observed,dict(assemblies=[]),board,ask)
            geometric=None;layout=None;dims=None
        world=core.compile_world(program,categories,case)
        status['proposed']=status['new']=len(world['objects'])
        write(out/'functional_outline.json',outline);write(out/'functional_plan_initial.json',program);write(out/'classification.json',categories)
        write(dest/'scene_frame.json',frame)
        if not world['objects']:
            state=deepcopy(observed);state.update(world_state_ready=False,completion_scope='observed_only');write(dest/'G_diagnostic.json',state)
            status.update(status='observed_only',error='No hidden instances proposed');write(out/'summary.json',status);return status
        if board is None and not reused:_,board=base.observation_board(case,observed,out/'observation_board.png')
        def metric(destination,prefix,fixed_dims=None):
            def request(name,image,prompt,validator):
                if name=='layout_dimensions' and fixed_dims is not None:
                    return validator(dict(objects=list(fixed_dims.values())))
                forms=[dict(id=o['id'],form=o['form'],type=o['variant'],attachment=o['attachment']) for o in world['objects']]
                prompt+='\nFROZEN_FORM_AND_USE: '+json.dumps(forms,ensure_ascii=False)+'\nFLOOR_LEVEL_PRIOR: '+json.dumps(frame['floor'])
                return ask(prefix+name,image,prompt,validator,512 if name.startswith('origin_') else 4096)
            destination.mkdir(exist_ok=True)
            return core.v2.infer_layout(case,observed,world,frame['floor'],board,request,destination)
        if not reused:
            geometric,layout=metric(dest,'');dims=read(dest/'dimension_stage.json')['dimensions']
        else:
            numeric=base.geometry.geometry
            dims=numeric.dimensions_answer(dict(objects=list(dims.values())),geometric)
            if {o['id']:o['attachment'] for o in geometric['objects']}!={o['id']:o['attachment'] for o in world['objects']}:raise ValueError('Cached metric contracts differ from semantic program')
        frozen_dims=deepcopy(dims)
        solved=compile_objects(case,observed,geometric,layout,frame['floor']);review=review_objects(observed,world,solved,frame)
        write(dest/'initial_object_review.json',dict(numeric=solved['review'],**review))
        if not review['layout_proxy_passed'] and allow_model:
            targets=revision_targets(world,solved,review)
            if targets:
                program,changes=revise_placements(program,categories,case,dims,targets,solved,ask)
                write(out/'placement_revision.json',dict(targets=targets,changes=changes,inventory_resampled=False))
                world=core.compile_world(program,categories,case)
                _,board=base.observation_board(case,observed,out/'observation_board.png')
                geometric,layout=metric(dest/'placement_revision','revision_',fixed_dims=dims)
                solved=compile_objects(case,observed,geometric,layout,frame['floor']);review=review_objects(observed,world,solved,frame)
        status['stage']='object_layout_validation';ready=review['layout_proxy_passed']
        solved['review']['layout_proxy_passed']=ready
        solved['review']['installation_assumptions_unverified']=review['installation_assumptions_unverified']
        state,_,_=base.export_states(observed,solved['plan'],solved['items'],solved['mappings'],solved['review'])
        state=base.annotate(state,world);state=base.geometry.annotate_state(state,layout);by={o['id']:o for o in world['objects']}
        for obj in state['objects'][len(observed['objects']):]:
            src=by[obj['track_id']];obj.update(variant=src['variant'],form=src['form'],attachment=deepcopy(src['attachment']))
            if obj['intrinsic_size_m']['value']!=frozen_dims[obj['track_id']]['full_size_m']:raise ValueError('Intrinsic dimensions changed')
            expected=next(int(k) for k,v in base.vocabulary()['categories'].items() if v==src['category'])
            if not obj['category_id']['valid'] or obj['category_id']['value']!=expected:raise ValueError('Dataset category changed')
        if state['objects'][:len(observed['objects'])]!=observed['objects'] or {o['track_id'] for o in state['objects'][len(observed['objects']):]}!=set(by):raise ValueError('Observed state or inventory changed')
        if ready:base.validate_world(observed,state,solved['items'],len(state['objects']))
        state.update(world_state_ready=ready,completion_model_variant=KIND,scene_frame_hypotheses=frame,
            world_state_ready_scope='object_state_numeric_consistency_with_explicit_unverified_installation_assumptions_not_physical_certification',
            installation_assumptions_unverified=review['installation_assumptions_unverified'],architecture_model_used=False)
        write(out/'functional_plan.json',program);write(dest/'semantic_world.json',world);write(dest/'geometry_world.json',geometric)
        write(dest/'dimension_stage.json',dict(dimensions=frozen_dims,dimensions_frozen=True));write(dest/'execution.json',dict(layout=layout,solved=solved))
        write(dest/'numeric_review.json',dict(numeric=solved['review'],**review));write(dest/('G_full.json' if ready else 'G_diagnostic.json'),state)
        status.update(status='complete_needs_review' if ready else 'diagnostic_only',world_exported=ready,layout_proxy_passed=ready,
            installation_assumptions_unverified=review['installation_assumptions_unverified'],blocking_installations=review['blocking_installations'],
            reused_semantic_metric_inputs=reused,placement_revised=(out/'placement_revision.json').exists(),
            physical_geometry_verified=False,semantics_verified=False)
        if not ready:status['error']='Object placement remains incompatible; inventory retained for diagnosis, no room model involved'
    except Exception as exc:
        status['error']=type(exc).__name__+': '+str(exc);(out/'error.txt').write_text(traceback.format_exc())
    write(out/'summary.json',status);return status


def generate(root,backend=None,allow_model=True):
    suite=check(root);provider=slots.Provider(suite['local_model'],backend);rows=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id'];p=scene/'completion/summary.json'
        result=read(p) if p.exists() else run_scene(scene,provider,allow_model)
        rows.append(dict(scene=s['id'],**result));print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    check(root);return dict(status='complete_needs_review' if all(r['world_exported'] for r in rows) else 'partial_or_failed',records=rows)


def report(root):
    check(root);result=base.report(root);result['method']=KIND;write(root/'report/results.json',result)
    p=root/'report/index.html';p.write_text(p.read_text()+'<p>对象世界补全：不生成墙体、矩形房间或墙面接触平面。墙面/顶面安装仅为未验证假设，不作为建筑认证；原观测、类别、尺寸、视锥与碰撞检查保留。</p>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--observations-from',type=Path);p.add_argument('--no-model-calls',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':
            if a.observations_from is None:p.error('prepare requires --observations-from')
            result=prepare(root,a.observations_from)
        elif a.action=='check':check(root);result=dict(status='verified_no_model_calls')
        elif a.action=='generate':result=generate(root,allow_model=not a.no_model_calls)
        else:result=report(root)
        print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True);return int(result['status']=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
