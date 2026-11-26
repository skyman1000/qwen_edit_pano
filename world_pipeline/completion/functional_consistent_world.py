"""One functional hypothesis, frozen realization program, explicit scene frame.

Training-free point prediction. No candidate worlds, votes, CPTs or world draws.
Known/unknown taxonomy, semantic installation, and metric placement have separate
contracts. Original sources and runs remain immutable.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import traceback

from ..common import ROOT,read,write,sha,validate_graph
from . import functional_binding_fix as previous

v2=previous.engine
base=v2.base
KIND='functional_program_realization_consistency_v1'
META='functional_consistent_run.json'
INSTALLATIONS={'floor','top','seat','shelf','hang','wall','ceiling','unknown'}


def sources():
    return {str(p):sha(p) for p in (Path(__file__).resolve(),ROOT/'qwen_edit_pano/scripts/functional_consistent_world.sh')}


def prepare(root,source):
    result=previous.prepare(root,source)
    write(root/META,dict(kind=KIND,source_sha256=sources(),worlds_per_scene=1,world_sampling_used=False,
        installations_frozen_before_geometry=True,classification_separate=True,observation_updates=False))
    check(root);return dict(result,method=KIND)


def check(root):
    suite=previous.check(root);meta=read(root/META)
    if meta.get('kind')!=KIND or meta['source_sha256']!=sources():raise ValueError('Consistency workflow changed; preserve the run and use a new directory')
    return suite


def outline_prompt(case):
    return ('Infer ONE concise functional hypothesis for the EXISTING whole indoor surroundings from this partial view. '
        'The task is a plausible 360-degree world, not unique truth or minimum extra equipment. '
        'Separate photographed facts from unseen assumptions. Unknown space is not measured empty space. '
        'Think jointly about coexisting uses, furniture-scale organization, and ordinary possessions. '
        'Do not require a new activity zone, density, object count or rear quota. No resident biography. '
        'Do not enumerate alternative worlds or inventory yet. Return exactly '
        '{"scene_use":"room use", "activities":["coexisting use"],'
        '"surroundings_assumption":"one whole-room organization", "visible_coverage_notes":[]}.'
        ' Missing photographed objects belong in visible_coverage_notes, not hidden duplicates. '
        '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False))


def outline_answer(value):
    if not isinstance(value,dict) or set(value)!={'scene_use','activities','surroundings_assumption','visible_coverage_notes'}:
        raise ValueError('Return one functional outline with exactly the requested fields')
    for k in ('scene_use','surroundings_assumption'):base.text(value[k],k)
    for k in ('activities','visible_coverage_notes'):
        if not isinstance(value[k],list) or any(not isinstance(v,str) or not v.strip() for v in value[k]):raise ValueError(k+' must be text records')
    return deepcopy(value)


def program_prompt(case,outline):
    return ('Execute this ONE whole-surroundings functional hypothesis as ONE coexisting hidden-world program. '
        'Preserve all observed instances. Propose a coherent surrounding organization, not only one missing accessory '
        'or minimum necessities. An observed activity may have further unseen furniture and ordinary belongings. '
        'No count, fullness or direction quota; do not invent objects just to obtain success. '
        'All listed instances coexist. Every key denotes ONE distinct hypothesized NEW instance, never a visible object alias. '
        'Declare each concrete type, its current physical FORM, use purpose, and installation TOGETHER. '
        'Examples of form are upright, folded spare, unfolded in use; they are not requested objects. '
        'A spare blanket can be folded in an unseen storage arrangement; do not move photographed bedding to the floor '
        'while claiming it extends the visible bed. If an unseen item needs a new host, declare that host in the SAME assembly. '
        'Use original observed IDs only as references/hosts; use local new keys for new hosts. '
        'Observe OBSERVED_SUPPORT_DOMAINS: an empty contact domain cannot hold a strictly outside-frustum new item. '
        'Floor-standing furniture uses floor, not top of another stool, wall merely because nearby, or free. '
        'wall means mounted; ceiling means overhead. Respect explicit mounting words in concrete_type. '
        'unknown records unresolved installation and will remain diagnostic, never an escape to successful completion. '
        'No free installation. No positions, sizes, probabilities, scores, alternatives or biography. '
        'Optional use_target is a local key or observed ID for a meaningful non-support association; omit or null otherwise. '
        'Support is expressed only by attachment. No full dependency graph is required. '
        'Return exactly {"scene_use":"current one use", "assemblies":[{"id":"a0","function":"use",'
        '"intent":"coexisting organization", "observed_refs":[], "new_instances":['
        '{"key":"n0","concrete_type":"specific noun", "purpose":"why this distinct instance fits",'
        '"form":"its current physical/use form", "placement":"qualitative relation to the arrangement",'
        '"attachment":{"kind":"one exact installation string","host":null},"affordances":[],"use_target":null}]}],'
        '"visible_coverage_notes":[]}. Affordances offered to OTHER items: top/seat/shelf/hanging; often []. '
        'Installation kinds: floor/top/seat/shelf/hang/wall/ceiling/unknown. top/seat/shelf/hang require a host; others null. '
        'Capacity only: 8 assemblies, 24 instances each, 64 total. Empty additions are legal but observation-only. '
        'Concise records; close the JSON. '
        '\nFUNCTIONAL_OUTLINE: '+json.dumps(outline,ensure_ascii=False)+
        '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False)+
        '\nOBSERVED_SUPPORT_DOMAINS: '+json.dumps(case['observed_support_domains']))


def simple_program(program):
    value=deepcopy(program)
    for a in value['assemblies']:
        a['new_instances']=[{k:o[k] for k in ('key','concrete_type','purpose')} for o in a['new_instances']]
    return value


def installation_rows(a,case,categories=None):
    rows=[];known={o['id'] for o in case['context']}
    for o in a['new_instances']:
        attachment=deepcopy(o['attachment'])
        if attachment['kind']=='unknown':attachment['kind']='free' # tagged uncertainty, never completed support
        category=categories[o['key']]['category'] if categories is not None else 'objects'
        rows.append(dict(key=o['key'],name=o['concrete_type'],category=category,variant=o['concrete_type'],
            distinct_instance_reason=o['purpose'],placement_hint=o['placement'],attachment=attachment,affordances=o['affordances']))
    clean=base.typed.objects_answer(rows,known,max_objects=24,host_scope='THIS FUNCTIONAL ASSEMBLY')
    base.check_observed_attachments(clean,case['observed_support_domains'])
    return clean


def program_answer(value,case):
    # First validate the original identity/capacity contract without geometry.
    if not isinstance(value,dict) or 'assemblies' not in value:raise ValueError('Return one assemblies program')
    try:v2.program_answer(simple_program(value),case)
    except (KeyError,TypeError) as exc:raise ValueError('Incomplete functional program: '+str(exc))
    known={o['id'] for o in case['context']}
    for a in value['assemblies']:
        previous.class_contracts(a) # reject known out-of-vocabulary types before the program is frozen
        keys={o['key'] for o in a['new_instances']}
        for o in a['new_instances']:
            required={'key','concrete_type','purpose','form','placement','attachment','affordances'}
            if not required<=set(o) or not set(o)<=required|{'use_target'}:raise ValueError(o['key']+': declare only the realization fields')
            for k in ('form','placement'):base.text(o[k],k)
            at=o['attachment']
            if not isinstance(at,dict) or set(at)!={'kind','host'} or at['kind'] not in INSTALLATIONS:
                raise ValueError(o['key']+': explicit installation required; free is not a support model')
            noun=o['concrete_type'].lower().replace('-',' ')
            for phrase,kind in [('wall mounted','wall'),('ceiling mounted','ceiling'),('floor standing','floor')]:
                if phrase in noun and at['kind']!=kind:raise ValueError(o['key']+': explicit concrete mounting type conflicts with attachment')
            target=o.get('use_target')
            if target is not None and (not isinstance(target,str) or target not in keys|known or target==o['key']):raise ValueError('use_target must reference another declared or observed instance')
        installation_rows(a,case) # cycles, exact hosts, affordances, observed visibility, all BEFORE freezing
    return deepcopy(value)


def classification_answer(value,key):
    if not isinstance(value,dict) or set(value)!={'key','category_id'} or value['key']!=key:raise ValueError('Return only the requested key and category_id')
    cid=value['category_id']
    if type(cid) is not int or str(cid) not in base.vocabulary()['categories']:raise ValueError('category_id must be one dataset integer')
    return cid


def classify(program,ask):
    result={}
    for a in program['assemblies']:
        contracts=previous.class_contracts(a);result[a['id']]={}
        for o in a['new_instances']:
            c=contracts[o['key']];cid=c['fixed_category_id']
            if cid is None:
                prompt=('Classify ONLY this fixed object type into the EXISTING dataset taxonomy. No installation, identity, '
                    'new objects, explanations or positions. Return exactly {"key":'+json.dumps(o['key'])+',"category_id":INTEGER}. '
                    'The concrete type must stay unchanged. No invented category, automatic misc or confidence. '
                    '\nFIXED_TYPE: '+json.dumps(o,ensure_ascii=False)+'\nDATASET_CATEGORIES: '+json.dumps(base.vocabulary()['categories']))
                cid=ask('class_'+a['id']+'_'+o['key'],None,prompt,lambda v,key=o['key']:classification_answer(v,key),512)
            result[a['id']][o['key']]=dict(category_id=cid,category=base.vocabulary()['categories'][str(cid)],
                source=c['category_source'],semantics_verified=False)
    return result


def compile_world(program,categories,case):
    bindings={}
    for a in program['assemblies']:
        rows=installation_rows(a,case,categories[a['id']]);mapping={o['key']:a['id']+'_'+o['key'] for o in rows}
        for row,o in zip(rows,a['new_instances']):
            row['key']=mapping[row['key']]
            if row['attachment']['host'] in mapping:row['attachment']['host']=mapping[row['attachment']['host']]
            row.update(form=o['form'],declared_installation=deepcopy(o['attachment']),installation_unknown=o['attachment']['kind']=='unknown')
            target=o.get('use_target');row['use_target']=mapping.get(target,target)
        bindings[a['id']]=rows
    world=v2.compile_world(simple_program(program),bindings);relations=[]
    for o in world['objects']:
        target=o.get('use_target')
        if target is not None and target!=o['attachment']['host']:
            relations.append(dict(source=o['id'],target=target,kind='near',reason='declared optional functional association'))
    world.update(inference_kind=KIND,relations=relations)
    return world


def anchors_answer(value,observed):
    if not isinstance(value,dict) or set(value)!={'floor_anchor_ids'} or not isinstance(value['floor_anchor_ids'],list):raise ValueError('Return floor_anchor_ids only')
    ids=value['floor_anchor_ids'];known={o['track_id'] for o in observed['objects']}
    if any(not isinstance(i,str) or i not in known for i in ids) or len(set(ids))!=len(ids):raise ValueError('Use unique existing observation IDs as floor anchors')
    return ids


def height_answer(value,key,sign):
    if not isinstance(value,dict) or set(value)!={key}:raise ValueError('Return only '+key)
    y=value[key]
    if type(y) not in (int,float) or not math.isfinite(y) or sign*y<=0:raise ValueError(key+' must be finite and '+('above' if sign>0 else 'below')+' camera Y=0 under the upright-camera hypothesis')
    return y


def scene_frame(case,observed,program,board,ask):
    # Do not trust the old on_floor flag as an exhaustive list: actual kitchen
    # stools had no flag. Select anchors explicitly; retain all original boxes.
    prompt=('Choose fixed observed objects whose PREDICTED FULL BOX BASE can serve as a common floor-level prior. '
        'Use the image and box form: floor-standing stools/furniture can be anchors; a wall-mounted basin, shelf or '
        'small tabletop object is not. Do not change observations or use their top as floor. '
        'Return exactly {"floor_anchor_ids":["existing ID"]}; [] is legal when no suitable bases exist. '
        '\nOBSERVED: '+json.dumps(observed,ensure_ascii=False))
    ids=ask('floor_anchors',board,prompt,lambda v:anchors_answer(v,observed),512)
    plane=base.support_plane(observed,ids)
    if plane['floor_y_m'] is None:
        prompt=('Propose ONE explicit floor-height HYPOTHESIS, not a measurement. Camera axes are x-right/y-up/z-forward, '
            'with camera Y=0 inside the room. Use image context and existing box geometry; do not return zero or a vector. '
            'Return exactly {"floor_y_m": a negative finite metre value}. '
            '\nFIXED_OBSERVATIONS: '+json.dumps(observed,ensure_ascii=False))
        plane['floor_y_m']=ask('floor_height_hypothesis',board,prompt,lambda v:height_answer(v,'floor_y_m',-1),512)
        plane['kind']='explicit_unanchored_floor_height_hypothesis'
    if plane['floor_y_m']>=0:raise ValueError('Declared floor is not below the camera under this frame hypothesis')
    frame=dict(floor=plane,ceiling_y_m=None,measured=False,frame_assumption='camera_Y_approximately_vertical',calibrated_uncertainty=False)
    if any(o['attachment']['kind']=='ceiling' for a in program['assemblies'] for o in a['new_instances']):
        prompt=('Propose ONE shared ceiling-height HYPOTHESIS in original camera coordinates. It must be above camera '
            'Y=0 and above observed object boxes. Not a measured room boundary. Return exactly {"ceiling_y_m": positive metres}. '
            '\nFLOOR_HYPOTHESIS: '+json.dumps(plane)+'\nFIXED_OBSERVATIONS: '+json.dumps(observed,ensure_ascii=False))
        def answer(v):
            y=height_answer(v,'ceiling_y_m',1)
            if y<max(o['center_local_m']['value'][1]+o['size_aabb_local_m']['value'][1]/2 for o in observed['objects']):raise ValueError('Ceiling hypothesis cuts through a fixed observed object')
            return y
        frame['ceiling_y_m']=ask('ceiling_height_hypothesis',board,prompt,answer,512)
    return frame


def bind_plane_heights(world,layout,frame):
    by={o['id']:o for o in world['objects']};audit=[]
    for g in layout.values():
        for row in g['objects']:
            if by[row['id']]['attachment']['kind']=='ceiling':
                before=row['offset_m'][1];row['offset_m'][1]=frame['ceiling_y_m']-row['size'][1]/2
                audit.append(dict(id=row['id'],original_unused_y=before,derived_y=row['offset_m'][1],source='shared_ceiling_hypothesis_minus_half_height'))
    return audit


def installation_review(observed,world,solved,frame):
    boxes={o['track_id']:dict(center=o['center_local_m']['value'],size=o['size_aabb_local_m']['value']) for o in observed['objects']}
    boxes.update({o['id']:o for o in solved['items']});rows=[];tol=2e-5
    for o in world['objects']:
        box=boxes[o['id']];c=box['center'];s=box['size'];a=o['attachment'];kind=a['kind'];host=a['host'];resolved=False;error=None
        if o['installation_unknown']:error='Installation explicitly unknown; independent pose is not resolved support'
        elif kind=='floor':resolved=abs(c[1]-s[1]/2-frame['floor']['floor_y_m'])<=tol
        elif kind=='ceiling':resolved=frame['ceiling_y_m'] is not None and abs(c[1]+s[1]/2-frame['ceiling_y_m'])<=tol
        elif kind in ('top','seat','shelf') and host in boxes:
            parent=boxes[host];inside=all(abs(c[d]-parent['center'][d])<=parent['size'][d]/2+tol for d in (0,2))
            contact=abs(c[1]-s[1]/2-parent['center'][1]-parent['size'][1]/2)<=tol if kind=='top' else \
                parent['center'][1]-parent['size'][1]/2-tol<=c[1]-s[1]/2<=parent['center'][1]+parent['size'][1]/2+tol
            resolved=inside and contact
        elif kind=='hang' and host in boxes:resolved=c[1]+s[1]/2<=boxes[host]['center'][1]+tol
        elif kind=='wall':error='Wall mounting declared consistently but no independent mounting-plane hypothesis is available'
        if c[1]-s[1]/2<frame['floor']['floor_y_m']-tol:
            resolved=False;error='New box penetrates the declared shared floor hypothesis'
        if frame['ceiling_y_m'] is not None and c[1]+s[1]/2>frame['ceiling_y_m']+tol:
            resolved=False;error='New box penetrates the declared shared ceiling hypothesis'
        if not resolved and error is None:error='Declared installation not realized by the final boxes'
        rows.append(dict(id=o['id'],kind=kind,host=host,resolved_under_declared_hypotheses=bool(resolved),error=error,physical_verified=False))
    return rows


def run_scene(scene,client):
    out=scene/'completion';out.mkdir(exist_ok=True);(out/'calls').mkdir(exist_ok=True)
    if (out/'summary.json').exists():return read(out/'summary.json')
    status=dict(status='failed',method=KIND,world_exported=False,one_world_only=True,world_sampling_used=False,
        probabilities_estimated=False,stage='prepare',new=0,proposed=0,observed_preserved=True)
    try:
        case=base.load_case(scene/'observation','qwen');observed=validate_graph(read(case['state']));status['observed']=len(observed['objects'])
        case['observed_support_domains']=base.host_domains(case,observed);write(out/'case.json',case)
        _,board=base.observation_board(case,observed,out/'observation_board.png')
        def ask(name,image,prompt,validator,budget=4096):
            status['stage']=name;print(json.dumps(dict(scene=scene.name,stage=name)),flush=True)
            return base.compact_ask(client,image,prompt,out/'calls'/(name+'.txt'),validator,budget,1 if '_coordinates_' in name else 2)
        outline=ask('functional_outline',board,outline_prompt(case),outline_answer,1536);write(out/'functional_outline.json',outline)
        program=ask('realization_program',board,program_prompt(case,outline),lambda v:program_answer(v,case),8192)
        write(out/'functional_plan.json',program);program_hash=sha(out/'functional_plan.json')
        status['proposed']=sum(len(a['new_instances']) for a in program['assemblies']);dest=out/'world_01';dest.mkdir(exist_ok=True)
        if not status['proposed']:
            state=deepcopy(observed);state.update(world_state_ready=False,completion_scope='observed_only')
            write(dest/'G_diagnostic.json',state);status.update(status='observed_only',stage='semantic_scope',error='No hidden instances declared; not counted as completion')
        else:
            categories=classify(program,ask);write(out/'classification.json',categories)
            world=compile_world(program,categories,case);write(dest/'semantic_world.json',world);frozen=sha(dest/'semantic_world.json')
            frame=scene_frame(case,observed,program,board,ask);write(dest/'scene_frame.json',frame);write(dest/'support_plane.json',frame['floor'])
            forms=[dict(id=o['id'],type=o['variant'],form=o['form'],purpose=o['distinct_instance_reason'],attachment=o['attachment']) for o in world['objects']]
            def metric(name,image,prompt,validator):
                prompt+='\nFROZEN_FORM_AND_USE: '+json.dumps(forms,ensure_ascii=False)+'\nSHARED_FRAME_HYPOTHESES: '+json.dumps(frame)
                prompt+='\nPredict dimensions for the declared form (folded/unfolded/upright), not an unspecified category box. Never change inventory or installation.'
                return ask(name,image,prompt,validator,512 if name.startswith('origin_') else 4096)
            geometric,layout=v2.infer_layout(case,observed,world,frame['floor'],board,metric,dest)
            write(dest/'plane_derived_heights.json',bind_plane_heights(geometric,layout,frame))
            status['stage']='numeric_layout';solved=base.geometry.compile_layout(case,observed,geometric,layout,frame['floor'])
            if sha(dest/'semantic_world.json')!=frozen or sha(out/'functional_plan.json')!=program_hash:raise ValueError('Frozen program/inventory changed')
            install=installation_review(observed,world,solved,frame);unresolved=[r['id'] for r in install if not r['resolved_under_declared_hypotheses']]
            numeric=bool(solved['review']['geometry_contract_passed'])
            ready=numeric and not unresolved
            review=dict(legacy_numeric_review=solved['review'],geometry_contract_passed=numeric,
                layout_proxy_passed=ready,installation_review=install,unresolved_installations=unresolved,
                ready_under_declared_hypotheses=ready,physical_geometry_verified=False,semantics_verified=False,
                mounting_hypotheses_not_measured=True)
            write(dest/'numeric_review.json',review);write(dest/'execution.json',dict(layout=layout,solved=solved))
            state,_,_=base.export_states(observed,solved['plan'],solved['items'],solved['mappings'],solved['review'])
            state=base.annotate(state,world);state=base.geometry.annotate_state(state,layout);by={o['id']:o for o in world['objects']}
            for o in state['objects'][len(observed['objects']):]:
                src=by[o['track_id']];o.update(variant=src['variant'],form=src['form'],attachment=deepcopy(src['attachment']))
                expected=next(int(k) for k,v in base.vocabulary()['categories'].items() if v==src['category'])
                if not o['category_id']['valid'] or o['category_id']['value']!=expected:raise ValueError('Declared dataset category changed')
            if state['objects'][:len(observed['objects'])]!=observed['objects'] or {o['track_id'] for o in state['objects'][len(observed['objects']):]}!=set(by):raise ValueError('Output changed observed prefix or committed inventory')
            if ready:base.validate_world(observed,state,solved['items'],len(observed['objects'])+len(by))
            state.update(world_state_ready=ready,completion_model_variant=KIND,scene_frame_hypotheses=frame,
                world_state_ready_scope='numeric_and_installation_consistency_under_hypotheses_not_physical_or_semantic_certification')
            write(dest/('G_full.json' if ready else 'G_diagnostic.json'),state)
            write(out/'mechanism_graph.json',dict(kind=KIND,edges=[['I/O','functional_outline'],['functional_outline/O','realization_program'],
                ['program','fixed_instances_and_installations'],['instances/frame/form','layout'],['observed/layout','G_full']],
                real_causal_structure_identified=False,world_sampling_used=False,probabilities_estimated=False))
            status.update(status='complete_needs_review' if ready else 'diagnostic_only',world_exported=ready,new=len(by),
                layout_proxy_passed=ready,unresolved_installations=unresolved,semantics_verified=False,physical_geometry_verified=False,
                visible_coverage_notes=program['visible_coverage_notes']+outline['visible_coverage_notes'])
            if not ready:status['error']='Single inventory retained; numeric or installation consistency is unresolved'
    except Exception as exc:
        status['error']=type(exc).__name__+': '+str(exc);(out/'error.txt').write_text(traceback.format_exc())
    write(out/'summary.json',status);return status


def generate(root,backend=None):
    suite=check(root);client=previous.NewInstanceProvider(suite['local_model'],backend);records=[]
    for s in suite['scenes']:
        r=run_scene(root/'scenes'/s['id'],client);records.append(dict(scene=s['id'],**r));print(json.dumps(records[-1],ensure_ascii=False),flush=True)
    check(root);return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def report(root):
    check(root);result=base.report(root);result.update(method=KIND,proposed=sum(r.get('proposed',0) for r in result['records']))
    write(root/'report/results.json',result);p=root/'report/index.html'
    p.write_text(p.read_text()+'<p>改进：整体功能假设→带安装及形态的冻结程序→单独类别分类→共享空间假设→数值执行。'
        '完成同时要求库存与安装一致，仍不代表语义或真实物理已认证。没有候选世界或数量/后方配额。</p>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',required=True,type=Path);p.add_argument('--observations-from',type=Path)
    a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':
            if a.observations_from is None:p.error('prepare requires --observations-from')
            result=prepare(root,a.observations_from)
        elif a.action=='check':check(root);result=dict(status='verified_no_model_calls')
        elif a.action=='generate':result=generate(root)
        else:result=report(root)
        print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True)
        return 1 if result['status']=='partial_or_failed' else 0
    except (ValueError,FileExistsError,FileNotFoundError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
