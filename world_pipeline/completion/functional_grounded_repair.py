"""Repair observed-vs-hidden planning, typed installations, local errors and walls.

One world, greedy decoding, immutable observations. No silent identity clearing,
taxonomy fallback, object deletion, or retry-until-dense loop.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

from ..common import ROOT,read,write,sha,validate_graph
from . import functional_consistent_world as core
from . import functional_room_solver as room_solver

base=core.base
KIND='grounded_functional_program_with_room_constraints_v1'
META='grounded_functional_run.json'


def sources():return {str(p):sha(p) for p in (Path(__file__).resolve(),Path(room_solver.__file__).resolve(),ROOT/'qwen_edit_pano/scripts/functional_grounded_repair.sh')}


def prepare(root,source):
    r=core.prepare(root,source);write(root/META,dict(kind=KIND,source_sha256=sources(),worlds_per_scene=1,
        planning_modality='text_conditioned_on_visual_outline_and_frozen_observations',world_sampling_used=False))
    write(root/'grounded_mechanism_graph.json',dict(kind=KIND,edges=[
        ['RGB/frozen_observations','visual_functional_hypothesis'],
        ['functional_hypothesis/frozen_observations/category_table','text_only_typed_hidden_program'],
        ['typed_program','fixed_inventory_installations_and_categories'],
        ['RGB/fixed_inventory/form','initial_metric_hypothesis'],
        ['functional_hypothesis/frozen_observations/fixed_dimensions','room_envelope_hypothesis'],
        ['fixed_inventory/initial_metric/room_hypothesis','constrained_numeric_refinement'],
        ['frozen_observations/refined_hidden_state','one_full_world_or_diagnostic']],
        real_causal_structure_identified=False,world_sampling_used=False,probabilities_estimated=False,
        scope='computational_dependency_graph_not_an_identified_real_world_causal_graph'))
    check(root);return dict(r,method=KIND)


def check(root):
    suite=core.check(root);m=read(root/META)
    if m.get('kind')!=KIND or m['source_sha256']!=sources():raise ValueError('Grounded repair source changed; use a new directory')
    return suite


def outline_prompt(case):
    return ('Infer ONE functional hypothesis from the photographed local room and fixed observed states. '
        'Return JSON with exactly scene_use (actual room use), activities (nonempty list of actual activity names), '
        'and unseen_assumptions (list of plausible functional organization OUTSIDE the camera, not a list of visible objects). '
        'This is a hypothesis, not unique truth. Do not copy schema words or caption the furniture inventory. '
        'No object count, alternatives, biography, positions or probabilities. '
        '\nALREADY_OBSERVED_READ_ONLY: '+json.dumps(case['context'],ensure_ascii=False))


def outline_answer(v):
    if not isinstance(v,dict) or set(v)!={'scene_use','activities','unseen_assumptions'}:raise ValueError('Use the three outline fields')
    base.text(v['scene_use'],'scene_use')
    for k in ('activities','unseen_assumptions'):
        if not isinstance(v[k],list) or any(not isinstance(x,str) or not x.strip() for x in v[k]):raise ValueError(k+' must contain text')
    if not v['activities']:raise ValueError('Name at least one actual room activity, not the placeholder use')
    if any(x.strip().lower() in ('use','activity','coexisting organization','one whole-room organization') for x in v['activities']+[v['scene_use']]):raise ValueError('Provide actual functions, not schema placeholders')
    return dict(scene_use=v['scene_use'],activities=v['activities'],surroundings_assumption='; '.join(v['unseen_assumptions']),visible_coverage_notes=[])


def program_prompt(outline,case):
    return ('Generate ONE plausible UNOBSERVED surrounding-world state conditional on the functional hypothesis and fixed inventory. '
        'You are extending the existing world, not describing the photograph or furnishing a new room. '
        'Do not reproduce photographed text, colors, lamps, beds, pillows or object counts as new instances. '
        'Another same-category instance is allowed only as a distinct unseen hypothesis. All groups coexist; no alternatives. '
        'Each group references ONE activity_index from ACTIVITY_INDEX, so its function is executable, not a copied label. '
        'Use two typed lists: roots are floor/wall/ceiling/unknown installations and NEVER have a host field. '
        'hosted are top/seat/shelf/hang installations and REQUIRE an exact local new host or existing observed ID. '
        'Being near an object is not physical hosting. A wall-mounted object is attached to a room wall, not to a thermostat or mirror. '
        'A photographed host with an EMPTY allowed contact region cannot hold a wholly outside-frustum addition. '
        'Return exactly {"groups":[{"id":string,"activity_index":integer,"roots":[records],"hosted":[records]}]}. '
        'EVERY record requires key (short identifier), category_id (integer from DATASET_CATEGORIES), variant (specific object type), '
        'purpose, form, placement (short qualitative relation), affordances (offered surfaces, list). '
        'A ROOT record additionally requires mount, one of floor/wall/ceiling/unknown, with NO host/contact field. '
        'A HOSTED record additionally requires contact (top/seat/shelf/hang) and host, with NO mount field. '
        'Optional use_target names a meaningful association to a local new key or observed ID, not a substitute for support. '
        'Affordances: top/seat/shelf/hanging, often []. New hosts and contents are declared together in their group. '
        'Retain a concrete use form (folded spare versus unfolded in use), not just a generic category box. '
        'Only project vocabulary categories are eligible: do not propose known structural floor/rug/mat types that map outside this object vocabulary. '
        'Do not relabel an unsupported type as misc/objects merely to pass. No measured-wall claim, metric coordinates, scores, '
        'density target, minimum objects or rear quota. Empty groups are legal but observation-only. Capacity: 8 groups, 24 objects/group, 64 total. '
        'The words string/integer/records above describe types: output real values, never these placeholders. '
        '\nFUNCTIONAL_HYPOTHESIS: '+json.dumps(outline,ensure_ascii=False)+
        '\nACTIVITY_INDEX: '+json.dumps(dict(enumerate(outline['activities'])),ensure_ascii=False)+
        '\nALREADY_OBSERVED_DO_NOT_GENERATE: '+json.dumps(case['context'],ensure_ascii=False)+
        '\nOBSERVED_HOST_CONTACT_DOMAINS: '+json.dumps(case['observed_support_domains'])+
        '\nDATASET_CATEGORIES: '+json.dumps(base.vocabulary()['categories']))


def capture(value,outline,case):
    if not isinstance(value,dict) or set(value)!={'groups'} or not isinstance(value['groups'],list) or len(value['groups'])>8:raise ValueError('Return a groups list, not candidate worlds')
    canonical=dict(scene_use=outline['scene_use'],assemblies=[],visible_coverage_notes=[]);categories={};errors={};locations={};gids=[];count=0
    known={o['id'] for o in case['context']};cats=base.vocabulary()['categories']
    for g in value['groups']:
        if not isinstance(g,dict) or set(g)!={'id','activity_index','roots','hosted'}:raise ValueError('Group requires id/activity_index/roots/hosted')
        gid=base.identifier(g['id']);gids.append(gid);ix=g['activity_index']
        if type(ix) is not int or not 0<=ix<len(outline['activities']):raise ValueError('activity_index must reference the current functional hypothesis')
        if not isinstance(g['roots'],list) or not isinstance(g['hosted'],list) or len(g['roots'])+len(g['hosted'])>24:raise ValueError('Use typed object lists within capacity')
        allrows=g['roots']+g['hosted'];keys=[base.identifier(o.get('key')) for o in allrows if isinstance(o,dict)]
        if len(keys)!=len(allrows) or len(set(keys))!=len(keys):raise ValueError('Unique identifiable object keys required before local repair')
        a=dict(id=gid,function=outline['activities'][ix],intent=outline['surroundings_assumption'] or outline['activities'][ix],observed_refs=[],new_instances=[])
        canonical['assemblies'].append(a);categories[gid]={};available=set(keys)|known;records={o['key']:o for o in allrows};count+=len(allrows)
        for label in ('roots','hosted'):
            for row in g[label]:
                key=row['key'];token=gid+'/'+key;locations[token]=(gid,label,key)
                try:
                    required={'key','category_id','variant','purpose','form','placement','affordances'}|({'mount'} if label=='roots' else {'contact','host'})
                    if not required<=set(row) or not set(row)<=required|{'use_target'}:raise ValueError('Use the fields of this typed list only; roots have no host')
                    for k in ('variant','purpose','form','placement'):base.text(row[k],k)
                    cid=row['category_id']
                    if type(cid) is not int or str(cid) not in cats:raise ValueError('category_id must be one project table integer')
                    lexical=core.previous.class_contracts(dict(new_instances=[dict(key=key,concrete_type=row['variant'])]))[key]
                    if lexical['fixed_category_id'] is not None and lexical['fixed_category_id']!=cid:raise ValueError('Category conflicts with the bound dictionary: '+str(lexical['fixed_category_id']))
                    kind=row['mount'] if label=='roots' else row['contact'];host=None if label=='roots' else row['host']
                    allowed={'floor','wall','ceiling','unknown'} if label=='roots' else {'top','seat','shelf','hang'}
                    if kind not in allowed:raise ValueError('Invalid installation type for '+label)
                    noun=row['variant'].lower().replace('-',' ')
                    for phrase,expected_kind in [('wall mounted','wall'),('ceiling mounted','ceiling'),('floor standing','floor')]:
                        if phrase in noun and kind!=expected_kind:raise ValueError('Concrete mounting type conflicts with installation')
                    if label=='hosted' and (not isinstance(host,str) or host not in available or host==key):raise ValueError('Exact distinct host in this group or observations required')
                    if key in known:raise ValueError('A new key cannot be an existing observed ID')
                    if not isinstance(row['affordances'],list) or any(v not in base.typed.AFFORDANCES for v in row['affordances']):raise ValueError('Use valid offered affordances')
                    target=row.get('use_target')
                    if target is not None and (not isinstance(target,str) or target not in available or target==key):raise ValueError('Invalid use_target')
                    obj=dict(key=key,concrete_type=row['variant'],purpose=row['purpose'],form=row['form'],placement=row['placement'],attachment=dict(kind=kind,host=host),affordances=row['affordances'],use_target=target)
                    base.check_observed_attachments([dict(key=key,attachment=obj['attachment'])],case['observed_support_domains'])
                    a['new_instances'].append(obj);categories[gid][key]=cid
                except (ValueError,TypeError,KeyError) as exc:errors[token]=str(exc)
        for row in g['hosted']:
            key=row['key'];host=row.get('host');need='hanging' if row.get('contact')=='hang' else row.get('contact')
            offered=records.get(host,{}).get('affordances',[]) if isinstance(host,str) else []
            if isinstance(host,str) and host in records and (not isinstance(offered,list) or need not in offered):
                errors[gid+'/'+key]='Declared new host does not offer the required surface';errors[gid+'/'+host]='Offer the declared child surface or repair the dependent placement'
            seen=set();node=key
            while isinstance(node,str) and node in records:
                if node in seen:
                    for bad in seen:errors[gid+'/'+bad]='Support cycle in this group'
                    break
                seen.add(node);node=records[node].get('host')
    if len(set(gids))!=len(gids) or count>64:raise ValueError('Duplicate group IDs or total object capacity exceeded')
    if not errors:core.program_answer(canonical,case)
    return canonical,categories,errors,locations


def merge_repairs(value,reply,errors,locations):
    if not isinstance(reply,dict) or set(reply)!={'repairs'} or not isinstance(reply['repairs'],list):raise ValueError('Return repairs only')
    tokens=[]
    for r in reply['repairs']:
        if not isinstance(r,dict) or set(r)!={'group_id','key','record'}:raise ValueError('Repair requires group_id/key/record')
        tokens.append(str(r['group_id'])+'/'+str(r['key']))
    if len(tokens)!=len(set(tokens)) or set(tokens)!=set(errors):raise ValueError('Repair exactly the invalid records, not the whole inventory')
    result=deepcopy(value)
    for token,r in zip(tokens,reply['repairs']):
        gid,label,key=locations[token];replacement=r['record']
        if not isinstance(replacement,dict) or replacement.get('key')!=key:raise ValueError('Repair must preserve the instance key')
        group=next(g for g in result['groups'] if g['id']==gid);idx=next(i for i,o in enumerate(group[label]) if o['key']==key);group[label][idx]=deepcopy(replacement)
    for g0,g1 in zip(value['groups'],result['groups']):
        for label in ('roots','hosted'):
            for before,after in zip(g0[label],g1[label]):
                if g0['id']+'/'+before['key'] not in errors and before!=after:raise AssertionError('Local repair changed a valid record')
    return result


class Provider(core.previous.NewInstanceProvider):
    def ask(self,image,prompt,path,**kwargs):
        path=Path(path);out=path.parent.parent;case=read(out/'case.json')
        if path.stem.startswith('functional_outline'):
            feedback=prompt.rsplit('\nCorrect the SAME stage,',1)[1] if '\nCorrect the SAME stage,' in prompt else ''
            actual=path.with_name(path.stem+'_visual_context.txt');v=self.raw(image,outline_prompt(case)+'\nFIELD_ERROR: '+feedback[-1200:],actual,**kwargs)
            return outline_answer(v)
        if path.stem.startswith('realization_program'):
            outline=read(out/'functional_outline.json');cache=out/'program_capture.json';actual=path.with_name(path.stem+'_typed.txt')
            if '_repair' in path.stem and cache.exists():
                saved=read(cache);value=saved['raw'];errors=saved['errors'];locations=saved['locations']
                task=('Repair ONLY these invalid records of the ONE provisional program. Keep every other record, group and key unchanged. '
                    'Return {"repairs":[{"group_id":actual ID,"key":actual key,"record":full corrected typed record}]}. '
                    'Do not delete instances, move records between typed lists, change an unsupported type to a fake category, or return the full program. '
                    'For a root, explicitly return a corrected root record without forbidden host/contact fields. '
                    'For a hosted record, retain a genuine exact host; never clear its host to bypass support. '
                    'An unsupported type must be reconsidered as an eligible hypothesis at this still-uncommitted key. '
                    '\nINVALID_RECORDS: '+json.dumps(errors,ensure_ascii=False)+'\nPROVISIONAL_PROGRAM: '+json.dumps(value,ensure_ascii=False)+
                    '\nTYPED_CONTRACT: '+program_prompt(outline,case))
                reply=self.raw(None,task,actual,**kwargs);value=merge_repairs(value,reply,errors,locations)
            else:
                feedback=prompt.rsplit('\nCorrect the SAME stage,',1)[1] if '\nCorrect the SAME stage,' in prompt else ''
                value=self.raw(None,program_prompt(outline,case)+'\nFIELD_ERROR: '+feedback[-1200:],actual,**kwargs)
            canonical,categories,errors,locations=capture(value,outline,case)
            write(out/'program_capture.json',dict(raw=value,errors=errors,locations=locations))
            if errors:raise ValueError('Local program conflicts: '+json.dumps(errors,ensure_ascii=False))
            write(out/'typed_program_manifest.json',dict(raw=value,canonical=canonical,categories=categories,valid_records_preserved=True))
            return canonical
        if path.stem.startswith('class_'):
            m=read(out/'typed_program_manifest.json')
            for gid,rows in m['categories'].items():
                for key,cid in rows.items():
                    if path.stem=='class_'+gid+'_'+key:
                        result=dict(key=key,category_id=cid);write(path.with_suffix('.program_category.json'),dict(result=result,source='validated_typed_program_not_new_model_call'));return result
            raise ValueError('Classification key missing from frozen typed program')
        return self.raw(image,prompt,path,**kwargs)


def finish_scene(scene,provider):
    out=scene/'completion';dest=out/'world_01';summary=read(out/'summary.json')
    if summary.get('method')==KIND and summary['status']!='room_pending':return summary
    if not (dest/'semantic_world.json').exists() or not any((dest/n).exists() for n in ('G_full.json','G_diagnostic.json','G_initial.json')):
        summary['method']=KIND;write(out/'summary.json',summary);return summary
    if not (out/'summary_before_room_refinement.json').exists():write(out/'summary_before_room_refinement.json',summary)
    summary.update(method=KIND,status='room_pending',world_exported=False,stage='room_envelope');write(out/'summary.json',summary)
    initial=dest/'G_initial.json'
    if not initial.exists():
        p=dest/('G_full.json' if (dest/'G_full.json').exists() else 'G_diagnostic.json');p.rename(initial)
    try:
        case=read(out/'case.json');observed=read(case['state']);world=read(dest/'semantic_world.json');frame=read(dest/'scene_frame.json')
        prompt=('Propose ONE plausible local rectangular room-envelope hypothesis around the CAMERA and fixed observed AABBs. '
            'The envelope is not a measured floorplan. Return exactly four finite positive metre margins: '
            'left_margin_m,right_margin_m,rear_margin_m,front_margin_m. These extend the bounding envelope of the observations '
            'and camera, not absolute coordinates. Use current room functions and object dimensions; no candidate rooms, '
            'object changes, density quota, probabilities or automatic expansion until fit. '
            '\nFUNCTIONAL_CONTEXT: '+json.dumps(read(out/'functional_outline.json'),ensure_ascii=False)+
            '\nFIXED_OBSERVATIONS: '+json.dumps(observed,ensure_ascii=False)+'\nFIXED_DIMENSIONS: '+json.dumps(read(dest/'dimension_stage.json')))
        envelope=base.compact_ask(provider,None,prompt,out/'calls/room_envelope.txt',lambda v:room_solver.room_from_margins(v,observed),512)
        write(dest/'room_envelope.json',envelope)
        state,room_review=room_solver.refine(read(initial),observed,world,read(dest/'geometry_world.json'),envelope,case['hfov'])
        items=[dict(id=o['track_id'],center=o['center_local_m']['value'],size=o['size_aabb_local_m']['value']) for o in state['objects'][len(observed['objects']):]]
        installation=core.installation_review(observed,world,dict(items=items),frame)
        for r in installation:
            if r['kind']=='wall' and room_review['passed'] and r['id'] in room_review.get('wall_contacts',{}):
                # The solver now enforces an independently declared plane,
                # rather than changing a readiness flag on the old geometry.
                box=next(i for i in items if i['id']==r['id']);inside_y=box['center'][1]-box['size'][1]/2>=frame['floor']['floor_y_m']-2e-5
                if frame['ceiling_y_m'] is not None:inside_y=inside_y and box['center'][1]+box['size'][1]/2<=frame['ceiling_y_m']+2e-5
                r.update(resolved_under_declared_hypotheses=bool(inside_y),error=None if inside_y else 'Wall box violates shared height planes',scope='contact_with_declared_room_wall_hypothesis_not_real_wall_reconstruction')
        unresolved=[r['id'] for r in installation if not r['resolved_under_declared_hypotheses']];ready=room_review['passed'] and not unresolved
        if state['objects'][:len(observed['objects'])]!=observed['objects']:raise ValueError('Room refinement changed observations')
        if {o['track_id'] for o in state['objects'][len(observed['objects']):]}!={o['id'] for o in world['objects']}:raise ValueError('Room refinement changed inventory')
        before_objects={o['track_id']:o for o in read(initial)['objects'][len(observed['objects']):]}
        for obj in state['objects'][len(observed['objects']):]:
            before=before_objects[obj['track_id']]
            for field in ('category_id','intrinsic_size_m','variant','form','attachment'):
                if obj[field]!=before[field]:raise ValueError('Room refinement changed frozen '+field)
        state.update(world_state_ready=ready,completion_model_variant=KIND,room_envelope_hypothesis=envelope,
            world_state_ready_scope='numeric_installation_and_room_consistency_under_assumptions_not_semantic_or_physical_certification')
        if ready:base.validate_world(observed,state,items,len(state['objects']))
        write(dest/('G_full.json' if ready else 'G_diagnostic.json'),state)
        before=dest/'numeric_review_before_room_refinement.json'
        if not before.exists():write(before,read(dest/'numeric_review.json'))
        write(dest/'numeric_review.json',dict(initial_realization_review=read(before),room_solver=room_review,installation_review=installation,
            geometry_contract_passed=room_review['passed'],layout_proxy_passed=ready,unresolved_installations=unresolved,
            physical_geometry_verified=False,semantics_verified=False))
        summary.update(status='complete_needs_review' if ready else 'diagnostic_only',world_exported=ready,layout_proxy_passed=ready,
            unresolved_installations=unresolved,stage='room_refinement',room_refinement_performed=True)
        if ready:summary.pop('error',None)
        else:summary['error']='One fixed inventory retained; declared room or installation constraints remain unresolved'
    except Exception as exc:
        summary.update(status='failed',world_exported=False,error=type(exc).__name__+': '+str(exc));(out/'room_error.txt').write_text(traceback.format_exc())
    write(out/'summary.json',summary);return summary


def generate(root,backend=None):
    suite=check(root);provider=Provider(suite['local_model'],backend);records=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id'];summary=scene/'completion/summary.json'
        if not summary.exists():core.run_scene(scene,provider)
        result=finish_scene(scene,provider);records.append(dict(scene=s['id'],**result));print(json.dumps(records[-1],ensure_ascii=False),flush=True)
    check(root);return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def report(root):
    check(root);result=core.report(root);result['method']=KIND;write(root/'report/results.json',result)
    p=root/'report/index.html';p.write_text(p.read_text()+'<p>修正：读图提取功能，文本条件生成隐藏程序；根安装与物体宿主分型，局部纠错保留合法声明。'
        '墙面来自显式房间假设并由数值约束实现，不是实测墙体。状态通过仍需人工语义核验。</p>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'));p.add_argument('--root',type=Path,required=True);p.add_argument('--observations-from',type=Path)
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
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
