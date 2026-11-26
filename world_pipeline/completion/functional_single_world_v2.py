"""Single executable functional program, exact instance binding, late geometry.

No world candidates, empirical CPTs, token sampling or world sampling. Keeps
the v1 source/results intact and reuses its observation and numeric contracts.
"""
import argparse
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import sys
import traceback

from ..common import ROOT,read,write,sha,validate_graph
from . import functional_single_world as base
from .assembly_parametric import bearings

KIND='functional_single_world_executable_program_v2'
META='single_world_v2.json'


def sources():
    return {str(p):sha(p) for p in (Path(__file__).resolve(),ROOT/'qwen_edit_pano/scripts/functional_single_world_v2.sh')}


def prepare(root,source):
    result=base.prepare(root,source)
    write(root/META,dict(kind=KIND,source_sha256=sources(),worlds_per_scene=1,
        semantic_region_selection=False,world_sampling_used=False,empty_is_completion=False))
    check(root);return dict(result,method=KIND)


def check(root):
    suite=base.check(root);meta=read(root/META)
    if meta.get('kind')!=KIND or meta['source_sha256']!=sources():
        raise ValueError('v2 source changed; preserve the run and use a new directory')
    return suite


def program_prompt(case):
    return ('Propose ONE plausible EXISTING full surrounding indoor world from this partial RGB and fixed observed inventory. '
        'This is conditional GENERATION of unknown surroundings, not detection or a list of only provable objects. '
        'Unknown space is not measured empty space. A hypothesis may extend already observed activities and ordinary '
        'possessions; no new activity, minimum unmet need, object count, fullness or rear quota is required. '
        'Preserve photographed instances and photographed empty space. Do not recreate a visible or partly visible '
        'instance as an unseen duplicate; missing visible objects belong in visible_coverage_notes. '
        'Produce ONE executable functional program. All assemblies and all declared new_instances coexist. '
        'Each new_instances record commits ONE distinct plausible unseen instance, not an option, category menu, '
        'uncertain multiplicity or requirement that the object is necessary. Include furniture and ordinary belongings '
        'when appropriate. Functional intent must be expressed in concrete instances; do not merely describe visible groups. '
        'A same-function extension is allowed. Specific optional/decorative items can have ordinary contextual purposes. '
        'New support hosts and their belongings must be declared together in the same assembly. '
        'Do NOT predict directions, coordinates, distances, probabilities or resident biographies. '
        'Spatial realization happens AFTER concrete instances and their support are known. '
        'Return exactly {"scene_use":"one concise uncertain room use",'
        '"assemblies":[{"id":"a0","function":"activity or contextual purpose",'
        '"intent":"one coexisting extension", "observed_refs":[], "new_instances":'
        '[{"key":"n0","concrete_type":"specific object noun","purpose":"why this distinct instance fits"}]}],'
        '"visible_coverage_notes":[]}. Syntax is not a requested object. Keys start with a letter, letters/digits/underscore. '
        'No alternatives. Empty new_instances is allowed if no extension is proposed, but will be reported as '
        'observation-only, not successful 360 completion. Do not invent objects simply to obtain a success status. '
        'Capacity only: 8 assemblies, 24 instances each, 64 total. Close the JSON, concise records. '
        '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False))


def program_answer(value,case):
    if not isinstance(value,dict) or set(value)!={'scene_use','assemblies','visible_coverage_notes'}:
        raise ValueError('Return one scene_use/assemblies/visible_coverage_notes program, no alternatives')
    base.text(value['scene_use'],'scene_use');rows=value['assemblies'];known={o['id'] for o in case['context']}
    if not isinstance(rows,list) or len(rows)>base.MAX_ASSEMBLIES:raise ValueError('At most 8 assemblies')
    ids=[];total=0
    for a in rows:
        if not isinstance(a,dict) or set(a)!={'id','function','intent','observed_refs','new_instances'}:
            raise ValueError('Each assembly requires id/function/intent/observed_refs/new_instances; geometry is later')
        ids.append(base.identifier(a['id']));base.text(a['function'],'function');base.text(a['intent'],'intent')
        refs=a['observed_refs']
        if not isinstance(refs,list) or any(not isinstance(r,str) or r not in known for r in refs) or len(set(refs))!=len(refs):
            raise ValueError('observed_refs must be unique existing observation IDs')
        objects=a['new_instances']
        if not isinstance(objects,list) or len(objects)>24:raise ValueError('new_instances must be a list of at most 24 declarations')
        keys=[]
        for o in objects:
            if not isinstance(o,dict) or set(o)!={'key','concrete_type','purpose'}:raise ValueError('Declare key/concrete_type/purpose for one instance')
            keys.append(base.identifier(o['key']));base.text(o['concrete_type'],'concrete_type');base.text(o['purpose'],'purpose')
        if len(set(keys))!=len(keys):raise ValueError('Unique local instance keys required')
        total+=len(objects)
    if len(set(ids))!=len(ids) or total>base.MAX_OBJECTS:raise ValueError('Duplicate assembly IDs or total capacity exceeded')
    if not isinstance(value['visible_coverage_notes'],list) or any(not isinstance(v,str) for v in value['visible_coverage_notes']):
        raise ValueError('visible_coverage_notes must be a string list')
    return deepcopy(value)


def binding_prompt(case,program,assembly,committed):
    template=[dict(key=o['key'],category_id=None,observed_match=None,placement='qualitative intent',
        attachment=dict(kind='floor/top/seat/shelf/hang/wall/ceiling/free',host=None),affordances=[]) for o in assembly['new_instances']]
    return ('Bind the already committed instances of CURRENT_ASSEMBLY in the ONE frozen functional program. '
        'Return ONE objects list with EVERY declared key exactly once. This is typed realization, not another '
        'decision whether the declared objects exist. Do not add, omit, replace or rename instances or their concrete types. '
        'If an instance actually describes a photographed object, set observed_match to its exact observed ID; '
        'validation will flag a semantic identity error rather than move or duplicate it. For a new hypothesis use null. '
        'category_id is an integer from DATASET_CATEGORIES for the fixed concrete_type, never a new label. '
        'Predict only coarse installation and qualitative placement. No sizes, directions enum or coordinates. '
        'Floor-standing furniture beside a wall uses floor, not wall; wall means mounted. '
        'floor/wall/ceiling/free require host=null; top/seat/shelf/hang require an exact local new key or observed ID. '
        'A required new host must already be declared in this SAME assembly. '
        'free is an explicit independent pose hypothesis, never a fallback for missing support. '
        'affordances are surfaces OFFERED to other objects: top/seat/shelf/hanging, often []. '
        'No strict functional dependency graph required. Other committed assemblies coexist; do not copy their instances. '
        'Return exactly {"objects":'+json.dumps(template)+'}. Fill category_id, attachment and placement; '
        'do not copy placeholder kind alternatives. '
        '\nONE_WORLD_PROGRAM: '+json.dumps(program,ensure_ascii=False)+
        '\nCURRENT_ASSEMBLY: '+json.dumps(assembly,ensure_ascii=False)+
        '\nCOMMITTED_BINDINGS: '+json.dumps(committed,ensure_ascii=False)+
        '\nDATASET_CATEGORIES: '+json.dumps(base.vocabulary()['categories'])+
        '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False)+
        '\nOBSERVED_SUPPORT_DOMAINS: '+json.dumps(case['observed_support_domains']))


def binding_answer(value,case,assembly):
    if not isinstance(value,dict) or set(value)!={'objects'} or not isinstance(value['objects'],list):raise ValueError('Return one objects list')
    declared={o['key']:o for o in assembly['new_instances']};rows=value['objects']
    ids=[r.get('key') for r in rows if isinstance(r,dict)]
    if len(ids)!=len(rows) or any(not isinstance(i,str) for i in ids) or len(set(ids))!=len(ids) or set(ids)!=set(declared):
        raise ValueError('Realize every committed instance exactly once: '+json.dumps(list(declared)))
    bound=[]
    for row in rows:
        o=declared[row['key']]
        if 'observed_match' not in row:raise ValueError('Explicit observed_match required')
        bound.append(dict(key=row['key'],category_id=row.get('category_id'),variant=o['concrete_type'],
            reason=o['purpose'],origin='hidden_new',observed_match=row['observed_match'],
            placement=row.get('placement'),attachment=deepcopy(row.get('attachment')),affordances=row.get('affordances',[])))
    return base.inventory_answer(dict(objects=bound),case,assembly)


def compile_world(program,bindings):
    # The temporary unspecified label is NOT a geometric decision and is not
    # passed to the numerical executor; it keeps the original union compiler.
    plan=deepcopy(program)
    for a in plan['assemblies']:a['region']='unspecified'
    world=base.compile_world(plan,bindings)
    world.update(inference_kind=KIND,spatial_program={})
    for g in world['groups']:g.pop('layout_region')
    expected={a['id']+'_'+o['key'] for a in program['assemblies'] for o in a['new_instances']}
    if {o['id'] for o in world['objects']}!=expected:raise ValueError('Executable program lost a committed instance')
    return world


def support_groups(world):
    """Separate functional ownership from geometric support components."""
    result=deepcopy(world);objects={o['id']:o for o in result['objects']};groups={g['key']:g for g in world['groups']};roots={}
    for oid in objects:
        root=oid
        while objects[root]['attachment']['host'] in objects:root=objects[root]['attachment']['host']
        roots[oid]=root
    result['groups']=[]
    for j,root in enumerate(sorted(set(roots.values()))):
        gid='g'+str(j);original=objects[root]['group'];members=[objects[k] for k in objects if roots[k]==root]
        g=deepcopy(groups[original]);g.update(key=gid,functional_assembly=original,root=root,objects=members)
        for o in members:o.update(functional_assembly=original,group=gid)
        result['groups'].append(g)
    return result


def origin_prompt(case,observed,world,group,dimensions,committed):
    root=next(o for o in world['objects'] if o['id']==group['root']);required=root['attachment']['host'] is None
    schema=dict(region='left/right/rear')
    if required:schema['range_m']=None
    return ('Choose ONE geometric origin for CURRENT_SUPPORT_COMPONENT within this ONE fixed world. '
        'The functional plan has no region assignment. This component is one support tree, not an entire activity zone. '
        'Use original CAMERA directions: rear means behind camera, not behind furniture. No direction quota or alternate worlds. '
        'Return exactly '+json.dumps(schema)+'. Choose ONE exact region string left/right/rear, never center/unspecified. '
        +('range_m must be ONE finite positive NUMBER in metres, the horizontal distance to this component origin. '
          'It is NOT [x,y,z], not a size vector, and not room extent. Do not return object offsets or dimensions. ' if required else
          'This component is attached to an observed host, so its group distance is unused. Do NOT predict range_m. ')+
        '\nCURRENT_SUPPORT_COMPONENT: '+json.dumps(group,ensure_ascii=False)+
        '\nFIXED_WORLD: '+json.dumps(world,ensure_ascii=False)+
        '\nFROZEN_DIMENSIONS: '+json.dumps(dimensions)+
        '\nFIXED_OBSERVED_GEOMETRY: '+json.dumps(observed,ensure_ascii=False)+
        '\nCAMERA_HFOV: '+str(case['hfov'])+
        '\nCOMMITTED_ORIGINS: '+json.dumps(committed))


def origin_answer(value,required):
    keys={'region','range_m'} if required else {'region'}
    if not isinstance(value,dict) or set(value)!=keys:raise ValueError('Return exactly '+str(sorted(keys)))
    if value['region'] not in base.REGIONS:raise ValueError('Use one CAMERA region left/right/rear; center is not hidden')
    if required and (not base.geometry.geometry.number(value['range_m']) or value['range_m']<=0):
        raise ValueError('range_m must be ONE positive finite NUMBER, never a coordinate/size vector')
    return deepcopy(value)


def infer_layout(case,observed,semantic,plane,board,ask,dest):
    world=support_groups(semantic)
    numeric=base.geometry.geometry
    dims=ask('layout_dimensions',None,numeric.dimensions_prompt(world),lambda v:numeric.dimensions_answer(v,world))
    write(dest/'dimension_stage.json',dict(dimensions=dims,dimensions_frozen=True))
    origins={};ranges={};sources_map={}
    for g in world['groups']:
        root=next(o for o in world['objects'] if o['id']==g['root']);required=root['attachment']['host'] is None
        row=ask('origin_'+g['key'],board,origin_prompt(case,observed,world,g,dims,origins),lambda v,required=required:origin_answer(v,required))
        origins[g['key']]=row;g['layout_region']=row['region']
        world['spatial_program'][g['key']]=dict(region=row['region'],source='single_late_geometric_origin')
        # Gauge value required by the shared API, with no positional effect for
        # observed-host trees. It is explicitly NOT an inferred distance.
        ranges[g['key']]=row['range_m'] if required else 1.
        sources_map['range:'+g['key']]='predicted_origin' if required else 'unused_observed_host_gauge'
        write(dest/'origins.json',dict(origins=origins,distance_sources=sources_map))
    write(dest/'geometry_world.json',world)
    layout=base.geometry.placement(case,observed,world,plane,dims,board,ask,dest,1,({},{**ranges},sources_map,[],[]))
    angles=bearings(case['hfov'])
    for gid,row in layout.items():
        region=origins[gid]['region'];row.update(region_domain=[region],region_response=region,azimuth_deg=angles[region])
    return world,layout


def run_scene(scene,client):
    out=scene/'completion';out.mkdir(exist_ok=True);(out/'calls').mkdir(exist_ok=True)
    if (out/'summary.json').exists():return read(out/'summary.json')
    status=dict(status='failed',method=KIND,one_world_only=True,world_sampling_used=False,probabilities_estimated=False,
        world_exported=False,observed_preserved=True,stage='prepare',new=0,proposed=0)
    try:
        case=base.load_case(scene/'observation','qwen');observed=validate_graph(read(case['state']))
        status['observed']=len(observed['objects']);case['observed_support_domains']=base.host_domains(case,observed)
        _,board=base.observation_board(case,observed,out/'observation_board.png');write(out/'case.json',case)
        status['stage']='functional_program'
        program=base.compact_ask(client,board,program_prompt(case),out/'calls/functional_program.txt',lambda v:program_answer(v,case),4096)
        write(out/'functional_plan.json',program);program_hash=sha(out/'functional_plan.json');bindings={}
        status['proposed']=sum(len(a['new_instances']) for a in program['assemblies'])
        dest=out/'world_01';dest.mkdir(exist_ok=True)
        if not status['proposed']:
            state=deepcopy(observed);state.update(completion_model_variant=KIND,world_state_ready=False,completion_scope='observed_only')
            write(dest/'G_diagnostic.json',state)
            status.update(status='observed_only',stage='semantic_scope',error='No unseen instances declared; valid observation-only result, not a completed 360 world')
        else:
            for a in program['assemblies']:
                status['stage']='binding_'+a['id']
                bindings[a['id']]=base.compact_ask(client,board,binding_prompt(case,program,a,bindings),out/'calls'/('binding_'+a['id']+'.txt'),
                    lambda v,a=a:binding_answer(v,case,a),4096) if a['new_instances'] else []
                write(out/'inventories.json',bindings)
            world=compile_world(program,bindings);write(dest/'semantic_world.json',world);frozen=sha(dest/'semantic_world.json')
            grounding=read(scene/'observation/qwen/observer2d/grounding.json')
            plane=base.support_plane(observed,[o['id'] for o in grounding['instances'] if o['on_floor']]);write(dest/'support_plane.json',plane)
            write(out/'mechanism_graph.json',dict(kind=KIND,computational_edges=[['I/O','functional_program'],
                ['functional_program','exact_instance_bindings'],['bindings/O','late_support_component_origins'],
                ['origins/bindings/dimensions/O','numeric_layout'],['numeric_layout/O','G_full']],
                formation_structure_assumed=True,real_causal_structure_identified=False,probabilities_estimated=False,world_sampling_used=False))
            def ask(name,image,prompt,validator):
                status['stage']=name;print(json.dumps(dict(scene=scene.name,stage=name)),flush=True)
                return base.compact_ask(client,image,prompt,out/'calls'/(name+'.txt'),validator,
                    512 if name.startswith('origin_') else 4096,1 if '_coordinates_' in name else 2)
            geometric,layout=infer_layout(case,observed,world,plane,board,ask,dest)
            status['stage']='numeric_layout';solved=base.geometry.compile_layout(case,observed,geometric,layout,plane)
            if sha(dest/'semantic_world.json')!=frozen or sha(out/'functional_plan.json')!=program_hash:raise ValueError('Frozen program or inventory changed')
            write(dest/'execution.json',dict(layout=layout,solved=solved));write(dest/'numeric_review.json',solved['review'])
            state,_,_=base.export_states(observed,solved['plan'],solved['items'],solved['mappings'],solved['review'])
            state=base.annotate(state,world);state=base.geometry.annotate_state(state,layout);by={o['id']:o for o in world['objects']}
            cats=base.vocabulary()['categories']
            for o in state['objects'][len(observed['objects']):]:
                src=by[o['track_id']];o.update(variant=src['variant'],attachment=deepcopy(src['attachment']),functional_assembly=src['group'])
                expected=next(int(k) for k,v in cats.items() if v==src['category'])
                if not o['category_id']['valid'] or o['category_id']['value']!=expected:raise ValueError('Declared category changed at export')
            if state['objects'][:len(observed['objects'])]!=observed['objects'] or {o['track_id'] for o in state['objects'][len(observed['objects']):]}!=set(by):
                raise ValueError('Fixed observations or committed instances changed')
            passed=solved['review']['geometry_contract_passed']
            state.update(completion_model_variant=KIND,world_state_ready=passed,world_sampling_used=False,
                world_state_ready_scope='numeric_hypothesis_not_semantic_or_physical_certification')
            if passed:base.validate_world(observed,state,solved['items'],len(observed['objects'])+len(by))
            write(dest/('G_full.json' if passed else 'G_diagnostic.json'),state)
            status.update(status='complete_needs_review' if passed else 'failed',world_exported=passed,new=len(by),
                visible_coverage_notes=program['visible_coverage_notes'],layout_proxy_passed=solved['review']['layout_proxy_passed'],
                unresolved_installations=solved['review']['unresolved_installations'],semantics_verified=False,geometry_verified=False)
            if not passed:status['error']='Numeric layout failed; the single unchanged inventory is retained for diagnosis'
    except Exception as exc:
        status['error']=type(exc).__name__+': '+str(exc);(out/'error.txt').write_text(traceback.format_exc())
    write(out/'summary.json',status);return status


def generate(root,client=None):
    suite=check(root);records=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id'];path=scene/'completion/summary.json'
        if path.exists():result=read(path)
        else:
            if client is None:client=base.GreedyLocalJSON(suite['local_model'])
            result=run_scene(scene,client)
        records.append(dict(scene=s['id'],**result));print(json.dumps(records[-1],ensure_ascii=False),flush=True)
    check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def report(root):
    check(root);result=base.report(root);result['method']=KIND
    result['proposed']=sum(r.get('proposed',0) for r in result['records'])
    result['observed_only_scenes']=sum(r['status']=='observed_only' for r in result['records'])
    write(root/'report/results.json',result)
    path=root/'report/index.html';html=path.read_text();extra='<h2>单世界修正与固定语义库存</h2><p>功能程序逐实例兑现；几何方位在对象与支撑确定后预测。零增量单列为 observed_only，未完成全景补全。</p>'
    for row in result['records']:
        p=root/'scenes'/row['scene']/'completion/functional_plan.json'
        if p.exists():extra+='<details><summary>'+escape(row['scene'])+'：固定功能程序（不是备选世界）</summary><pre>'+escape(json.dumps(read(p),ensure_ascii=False,indent=2))+'</pre></details>'
    path.write_text(html+extra);return result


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
        return 1 if result['status'] in ('failed','partial_or_failed') else 0
    except (ValueError,FileExistsError,FileNotFoundError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
