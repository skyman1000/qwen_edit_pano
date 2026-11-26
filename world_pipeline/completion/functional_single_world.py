"""One functional plan -> one inventory -> one layout; no world sampling/CPTs.

Independent, opt-in point prediction. Reuse frozen observations and the numeric
layout solver, not the old candidate domain, empirical votes or SCM sampler.
"""
import argparse
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import re
import shutil
import sys
import traceback
from unittest.mock import patch

from PIL import Image

from ..common import ROOT, read, write, sha, validate_new_output, validate_graph
from . import organized_local_world as observations
from . import assembly_model as typed
from . import assembly_coordinate_transport as geometry
from . import assembly_presentation_visual as visual
from . import world_generation as generation
from .assembly_parametric import bearings
from .assembly_modular import FUNCTIONS
from .assembly_observation import host_domains, check_observed_attachments
from .assembly_taxonomy import vocabulary, VOCABULARY, annotate
from .category_bridge import MAPPING
from .conditional_world_geometry import support_plane
from .fresh_observer import load_case
from .off_fov_completion import validate_world
from .scene_completion import export_states
from .scene_program_world import observation_board
from .semantic_categories import resolve_noun, GENERIC
from .v13_workflow import verify, MANIFEST

KIND='functional_single_world_point_prediction_v1'
META='single_world_run.json'
GREEDY=dict(do_sample=False,num_beams=1,num_return_sequences=1,
    temperature=None,top_p=None,top_k=None,repetition_penalty=1.)
REGIONS=('left','right','rear')
MAX_ASSEMBLIES=8
MAX_OBJECTS=64


def sources():
    verify()
    return dict(read(MANIFEST)['source_sha256'], **{str(p):sha(p) for p in (
        Path(__file__).resolve(), ROOT/'qwen_edit_pano/scripts/functional_single_world.sh', VOCABULARY,MAPPING)})


class GreedyLocalJSON(generation.MatchedLocalJSON):
    generation_profile='functional_single_world_greedy_v1'

    def ask(self,image,prompt,path,**kwargs):
        # The base provider records the ACTUAL options in *.request.json.
        # Scope the change to this synchronous call, restoring the old provider.
        with patch.object(generation,'MATCHED_OPTIONS',GREEDY):
            return super().ask(image,prompt,path,**kwargs)


def text(value,name):
    if not isinstance(value,str) or not value.strip(): raise ValueError(name+' requires nonempty text')
    return value.strip()


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,30}',value):
        raise ValueError('Use a short alphanumeric identifier starting with a letter')
    return value


def plan_answer(value,case):
    if not isinstance(value,dict) or set(value)!={'scene_use','assemblies','visible_coverage_notes'}:
        raise ValueError('Return scene_use, assemblies, visible_coverage_notes only; no alternatives')
    text(value['scene_use'],'scene_use')
    rows=value['assemblies']; known={o['id'] for o in case['context']}
    if not isinstance(rows,list) or len(rows)>MAX_ASSEMBLIES: raise ValueError('assemblies capacity is 8, not a target')
    ids=[]
    for row in rows:
        if not isinstance(row,dict): raise ValueError('Each assembly is an object')
        ids.append(identifier(row.get('id')))
        if row.get('function') not in FUNCTIONS: raise ValueError('Use an exact allowed function')
        if row.get('region') not in REGIONS: raise ValueError('Choose one camera region per assembly')
        text(row.get('intent'),'intent')
        refs=row.get('observed_refs')
        if not isinstance(refs,list) or any(not isinstance(v,str) or v not in known for v in refs) or len(set(refs))!=len(refs):
            raise ValueError('observed_refs must contain unique existing observation IDs')
    if len(set(ids))!=len(ids): raise ValueError('Duplicate assembly IDs')
    if not isinstance(value['visible_coverage_notes'],list) or any(not isinstance(v,str) for v in value['visible_coverage_notes']):
        raise ValueError('visible_coverage_notes is a string array')
    return deepcopy(value)


def plan_prompt(case):
    return ('Infer ONE coherent functional organization of the current room around the camera, '
        'from the local indoor RGB/observation board and immutable observed inventory. '
        'Return ONE plan whose listed hidden assemblies ALL coexist; no alternatives, candidate worlds, '
        'probabilities, scores, biography or multiple choices. A plan is a plausible assumption, not unique truth. '
        'Consider the surrounding room and ordinary possessions at multiple scales, beyond the visible anchors. '
        'An already observed activity can have further unseen objects; a second activity zone is not required. '
        'Do not restrict the world to minimum unmet necessities or impose a furniture count or rear quota. '
        'Each assembly describes the intended function/arrangement of a possible hidden extension, not an object list yet. '
        'Several assemblies of one function may coexist. Choose a qualitative CAMERA region left/right/rear for each; '
        'behind CAMERA differs from behind an object. Regions are hypotheses, not recovered wall boundaries. '
        'If image-visible major objects are missing from the fixed inventory, briefly note them in visible_coverage_notes; '
        'do not relabel them as hidden additions or move the fixed observations. '
        'Return ONLY {"scene_use":"short uncertain room use",'
        '"assemblies":[{"id":"a0","function":"storage","region":"left",'
        '"intent":"short functional arrangement intent","observed_refs":[]}],'
        '"visible_coverage_notes":[]}. The example is syntax, not requested storage. '
        'An empty assemblies list is legal. At most 8 assemblies is a response capacity, not a target. '
        'Keep intent concise, no long repeated explanations. '
        '\nALLOWED_FUNCTIONS: '+json.dumps(FUNCTIONS)+
        '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False))


def inventory_prompt(case,plan,assembly,committed=None):
    return ('Instantiate ONLY CURRENT_ASSEMBLY within the ONE fixed surrounding-world plan. '
        'All assemblies coexist; this is not another candidate world. ALREADY_COMMITTED_ASSEMBLIES are fixed '
        'parts of this SAME world; coordinate with them, do not instantiate their same instances again. '
        'Predict the CURRENT assembly\'s complete useful objects '
        'and ordinary belongings jointly, including a needed NEW host in this assembly. '
        'Do not list alternative versions, scores or probabilities. No minimum count. '
        'Preserve photographed instances and visible empty space; only independently hypothesized objects outside '
        'the ORIGINAL input frustum can be hidden_new. Lack of direct visual proof alone does not forbid a hypothesis. '
        'observed_match must be null for a genuinely new instance. If describing a photographed instance, '
        'use its observed ID in observed_match; validation will flag the identity error, not duplicate it. '
        'Visible-but-missed objects belong in observation review, never in hidden_new. '
        'Return exactly {"objects":[{"key":"n0","category_id":7,"variant":"wooden cabinet",'
        '"origin":"hidden_new","observed_match":null,"reason":"why this distinct unseen instance fits",'
        '"placement":"qualitative placement within the assembly",'
        '"attachment":{"kind":"floor","host":null},"affordances":["top"]}]}. '
        'The example is syntax, not required furniture. category_id is an INTEGER from DATASET_CATEGORIES; '
        'variant retains the concrete type. No invented IDs or vague objects/furniture as the concrete variant. '
        'Each record is one instance, with a unique local key. Repeated types are permitted when the arrangement warrants them; '
        'do not keep repeating numbered copies to fill the response capacity. [] is legal. '
        'Installation is a prediction: ordinary floor-standing furniture uses floor, not wall merely because it is against a wall. '
        'floor/wall/ceiling/free have host=null; top/seat/shelf/hang require an exact observed ID or local new key. '
        'free means an explicitly assumed independent pose, not missing support. Never invent an eligible observed support domain. '
        'affordances are surfaces offered to other objects: top/seat/shelf/hanging; [] is enough. '
        'A general dependency/relation graph is not required. No metric geometry at this stage. '
        'Use concise records and close the JSON; at most 24 objects per assembly is capacity, not a target. '
        '\nONE_WORLD_PLAN: '+json.dumps(plan,ensure_ascii=False)+
        '\nCURRENT_ASSEMBLY: '+json.dumps(assembly,ensure_ascii=False)+
        '\nALREADY_COMMITTED_ASSEMBLIES: '+json.dumps(committed or {},ensure_ascii=False)+
        '\nDATASET_CATEGORIES: '+json.dumps(vocabulary()['categories'])+
        '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False)+
        '\nOBSERVED_SUPPORT_DOMAINS: '+json.dumps(case['observed_support_domains'],ensure_ascii=False))


def inventory_answer(value,case,assembly):
    if not isinstance(value,dict) or set(value)!={'objects'} or not isinstance(value['objects'],list):
        raise ValueError('Return one objects array, no alternatives')
    rows=value['objects']; known={o['id'] for o in case['context']}; cats=vocabulary()['categories']
    keys=[identifier(o.get('key')) for o in rows if isinstance(o,dict)]
    if len(keys)!=len(rows) or len(set(keys))!=len(keys): raise ValueError('Distinct object keys required')
    mapping={k:assembly['id']+'_'+k for k in keys}; bound=[]
    for o in rows:
        if o.get('origin')!='hidden_new' or o.get('observed_match') is not None:
            raise ValueError(o['key']+': visible/observed instance is not a new hidden instance')
        cid=o.get('category_id')
        if type(cid) is not int or str(cid) not in cats: raise ValueError('category_id must be an integer from the dataset table')
        noun=text(o.get('variant'),'variant'); specific=resolve_noun(noun)['category']; label=cats[str(cid)]
        if noun.casefold() in set(GENERIC)|{'object','lighting','fixture','decoration'}:
            raise ValueError('Keep a concrete variant, not a coarse label')
        if specific and specific not in GENERIC and specific!=label: raise ValueError(noun+': conflicts with declared category_id')
        a=deepcopy(o.get('attachment'))
        if not isinstance(a,dict): raise ValueError(o['key']+': predict installation explicitly; missing is unknown, not free')
        host=a.get('host')
        if host in mapping: a['host']=mapping[host]
        elif host is not None and host not in known: raise ValueError('Host must be observed or in the SAME assembly')
        bound.append(dict(key=mapping[o['key']],name=noun,category=label,variant=noun,
            distinct_instance_reason=text(o.get('reason'),'reason'),placement_hint=text(o.get('placement'),'placement'),
            attachment=a,affordances=o.get('affordances',[])))
    objects=typed.objects_answer(bound,known,max_objects=24,host_scope='THIS ASSEMBLY')
    check_observed_attachments(objects,case['observed_support_domains'])
    return objects


def compile_world(plan,inventories):
    """Execute every coexisting program exactly once. No role selection/no RNG."""
    objects=[]; groups=[]; spatial={}
    for a in plan['assemblies']:
        rows=deepcopy(inventories[a['id']])
        if not rows: continue
        for o in rows: o.update(id=o['key'],group=a['id'])
        groups.append(dict(key=a['id'],function=a['function'],reason=a['intent'],
            observed_refs=a['observed_refs'],layout_region=a['region'],objects=rows))
        objects.extend(rows);spatial[a['id']]=dict(region=a['region'],source='one_functional_plan_no_region_draw')
    if len(objects)>MAX_OBJECTS: raise ValueError('Single-world object capacity exceeded; do not silently truncate')
    return dict(configuration='one_functional_world',hypothesis=dict(id='h_single',description=plan['scene_use'],
        functions=sorted({a['function'] for a in plan['assemblies']}),assumptions=['One uncertain surrounding-world hypothesis.']),
        groups=groups,objects=objects,relations=[],spatial_program=spatial,
        functional_links=[],unresolved_functional_links=[],unresolved_installations=[],
        inference_kind=KIND,world_sampling_used=False,probabilities_estimated=False)


def compact_ask(client,image,prompt,path,validator,budget,attempts=2):
    """Same-stage correction only. Never append an entire rejected long reply."""
    current=prompt
    for attempt in range(attempts):
        dest=path if not attempt else path.with_name(path.stem+'_repair.txt')
        try: return validator(client.ask(image,current,dest,max_tokens=budget))
        except (ValueError,KeyError,TypeError) as exc:
            write(dest.with_suffix('.validation.json'),dict(error=type(exc).__name__+': '+str(exc)))
            if attempt+1==attempts: raise
            current=prompt+'\nCorrect the SAME stage, return only its compact JSON, no repetition. ERROR: '+str(exc)[:1200]


def prepare(root,source):
    root=validate_new_output(root);source=Path(source).resolve();suite=read(source/'suite.json')
    bindings=[]
    for s in suite['scenes']:
        obs,state=observations.observed_source(source,s)
        bindings.append(dict(scene=s['id'],source=str(obs),observed=len(state['objects']),
            files={str(p.relative_to(obs)):sha(p) for p in obs.rglob('*') if p.is_file()}))
    bound_sources=sources();root.mkdir(parents=True)
    write(root/'suite.json',dict(kind=KIND,scenes=deepcopy(suite['scenes']),local_model=suite['local_model'],
        worlds_per_scene=1,world_sampling_used=False,mechanism_votes=0,API_used=False))
    for b in bindings: shutil.copytree(b['source'],root/'scenes'/b['scene']/'observation')
    write(root/META,dict(kind=KIND,source_sha256=bound_sources,source_suite=str(source/'suite.json'),
        source_suite_sha256=sha(source/'suite.json'),observation_bindings=bindings,suite_sha256=sha(root/'suite.json'),
        no_candidate_worlds=True,no_CPT=True,decoding=GREEDY,training_performed=False))
    check(root)
    return dict(status='prepared_no_model_calls',scenes=len(bindings),observed=sum(b['observed'] for b in bindings),worlds_per_scene=1)


def check(root):
    meta=read(root/META)
    if meta.get('kind')!=KIND or meta['source_sha256']!=sources(): raise ValueError('Single-world source changed; use a new run directory')
    if sha(meta['source_suite'])!=meta['source_suite_sha256'] or sha(root/'suite.json')!=meta['suite_sha256']:
        raise ValueError('Bound input suite changed')
    for b in meta['observation_bindings']:
        for base in (Path(b['source']),root/'scenes'/b['scene']/'observation'):
            if any(sha(base/p)!=digest for p,digest in b['files'].items()): raise ValueError('Frozen observation changed')
    return read(root/'suite.json')


def run_scene(scene,client):
    out=scene/'completion';out.mkdir(exist_ok=True);(out/'calls').mkdir(exist_ok=True)
    if (out/'summary.json').exists(): return read(out/'summary.json')
    status=dict(status='failed',method=KIND,world_sampling_used=False,probabilities_estimated=False,
        one_world_only=True,observed_preserved=True,world_exported=False,stage='prepare')
    try:
        case=load_case(scene/'observation','qwen');observed=validate_graph(read(case['state']))
        case['observed_support_domains']=host_domains(case,observed)
        _,board=observation_board(case,observed,out/'observation_board.png')
        write(out/'case.json',case)
        status['stage']='functional_plan'
        plan=compact_ask(client,board,plan_prompt(case),out/'calls/functional_plan.txt',lambda v:plan_answer(v,case),2048)
        write(out/'functional_plan.json',plan);inventories={}
        for a in plan['assemblies']:
            status['stage']='inventory_'+a['id']
            inventories[a['id']]=compact_ask(client,board,inventory_prompt(case,plan,a,inventories),out/'calls'/('inventory_'+a['id']+'.txt'),
                lambda v,a=a:inventory_answer(v,case,a),4096)
            write(out/'inventories.json',inventories)
        world=compile_world(plan,inventories);dest=out/'world_01';dest.mkdir(exist_ok=True)
        write(dest/'semantic_world.json',world)
        frozen=sha(dest/'semantic_world.json')
        grounding=read(scene/'observation/qwen/observer2d/grounding.json')
        plane=support_plane(observed,[o['id'] for o in grounding['instances'] if o['on_floor']])
        write(dest/'support_plane.json',plane)
        write(out/'mechanism_graph.json',dict(kind=KIND,computational_edges=[['RGB/O','F'],['F','assembly_inventory'],
            ['assembly_inventory','instances'],['instances/O','geometry'],['O/geometry','G_full']],
            scene_formation_structure_assumed=True,real_causal_structure_identified=False,
            functions_execute_as_coexisting_programs=True,probabilities_calibrated=False,probabilities_estimated=False,
            greedy_is_not_global_MAP=True,world_sampling_used=False))
        def ask(name,image,prompt,validator):
            status['stage']=name;print(json.dumps(dict(scene=scene.name,stage=name)),flush=True)
            # Coordinate transport already has a two-pass local field repair.
            attempts=1 if '_coordinates_' in name else 2
            return compact_ask(client,image,prompt,out/'calls'/(name+'.txt'),validator,4096,attempts)
        layout=geometry.infer_layout(case,observed,world,plane,board,ask,dest,1) if world['objects'] else {}
        # The shared typed-coordinate parser omits regions and initializes an
        # unspecified domain. Bind it to THIS plan before any numeric search;
        # otherwise a legacy direction domain would contradict point prediction.
        angles=bearings(case['hfov'])
        for gid,row in layout.items():
            region=world['spatial_program'][gid]['region']
            row.update(region_domain=[region],region_response=region,azimuth_deg=angles[region])
        status['stage']='numeric_layout'
        solved=geometry.compile_layout(case,observed,world,layout,plane)
        if sha(dest/'semantic_world.json')!=frozen: raise ValueError('Geometry changed the fixed semantic inventory')
        write(dest/'execution.json',dict(layout=layout,solved=solved));write(dest/'numeric_review.json',solved['review'])
        state,_,_=export_states(observed,solved['plan'],solved['items'],solved['mappings'],solved['review'])
        state=annotate(state,world);state=geometry.annotate_state(state,layout)
        by={o['id']:o for o in world['objects']};cats=vocabulary()['categories']
        for o in state['objects'][len(observed['objects']):]:
            src=by[o['track_id']];o.update(variant=src['variant'],attachment=deepcopy(src['attachment']))
            expected=next(int(k) for k,v in cats.items() if v==src['category'])
            if not o['category_id']['valid'] or o['category_id']['value']!=expected: raise ValueError('Export changed the declared dataset category')
        if state['objects'][:len(observed['objects'])]!=observed['objects'] or {o['track_id'] for o in state['objects'][len(observed['objects']):]}!=set(by):
            raise ValueError('Output inventory differs from frozen observations plus planned instances')
        passed=solved['review']['geometry_contract_passed']
        state.update(completion_model_variant=KIND,world_state_ready=passed,world_sampling_used=False,
            world_state_ready_scope='numeric_hypothesis_not_semantic_or_physical_certification')
        if passed: validate_world(observed,state,solved['items'],len(observed['objects'])+len(by))
        write(dest/('G_full.json' if passed else 'G_diagnostic.json'),state)
        status.update(status='complete_needs_review' if passed else 'failed',world_exported=passed,
            observed=len(observed['objects']),new=len(by),state_path=str(dest/('G_full.json' if passed else 'G_diagnostic.json')),
            layout_proxy_passed=solved['review']['layout_proxy_passed'],unresolved_installations=solved['review']['unresolved_installations'],
            visible_coverage_notes=plan['visible_coverage_notes'],semantic_inventory_sha256=frozen,
            geometry_verified=False,semantics_verified=False)
        if not passed:status['error']='Numeric layout failed; the one unchanged inventory is retained for diagnosis'
    except Exception as exc:
        status['error']=type(exc).__name__+': '+str(exc)
        (out/'error.txt').write_text(traceback.format_exc())
    write(out/'summary.json',status);return status


def generate(root,client=None):
    suite=check(root);results=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id']; summary=scene/'completion/summary.json'
        if summary.exists():result=read(summary)
        else:
            if client is None:client=GreedyLocalJSON(suite['local_model'])
            result=run_scene(scene,client)
        results.append(dict(scene=s['id'],**result));print(json.dumps(results[-1],ensure_ascii=False),flush=True)
    check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in results) else 'partial_or_failed',records=results)


def render_labels(state,image,hfov,dest):
    base=visual.label_rows
    def labels(graph):
        rows=base(graph)
        for r,o in zip(rows,graph['objects']):
            if r['mapped']:r['label']=r['code']+' '+str(o['category_id']['value'])+':'+r['label'].split(' ',1)[1]
        return rows
    with patch.object(visual,'label_rows',labels):return visual.render_world(state,image,hfov,dest)


def report(root):
    suite=check(root);out=root/'report';out.mkdir(exist_ok=True);rows=[];cards=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id'];summary=scene/'completion/summary.json'
        r=read(summary) if summary.exists() else dict(status='not_run',world_exported=False)
        row=dict(scene=s['id'],**r)
        row['input_observed']=len(read(scene/'observation/qwen/observer3d/G_obs.json')['objects'])
        rows.append(row)
        card='<article><h2>'+escape(s['id'])+'</h2><p>'+escape(json.dumps(r,ensure_ascii=False))+'</p>'
        world=scene/'completion/world_01'
        path=world/'G_full.json' if r['world_exported'] else world/'G_diagnostic.json'
        if path.is_file():
            state=validate_graph(read(path));obs=read(scene/'observation/qwen/observer3d/G_obs.json')
            if state['objects'][:len(obs['objects'])]!=obs['objects']:raise ValueError('Report found changed observations')
            dest=out/s['id'];dest.mkdir(exist_ok=True)
            with Image.open(scene/'observation/input.png') as im:render_labels(state,im,s['hfov'],dest/'views')
            card+='<a href="'+escape(s['id'])+'/views/index.html"><img loading="lazy" src="'+escape(s['id'])+'/views/overview.png"></a>'
        else:
            card+='<p>尚无可展示的世界；保留原输入供排查。</p><img loading="lazy" src="../scenes/'+escape(s['id'])+'/observation/input.png">'
        for name,p in [('功能计划',scene/'completion/functional_plan.json'),('对象库存',world/'semantic_world.json'),('数值检查',world/'numeric_review.json')]:
            if p.exists():card+=' <a href="'+str(Path('..')/'scenes'/s['id']/'completion'/p.relative_to(scene/'completion'))+'">'+name+'</a>'
        cards.append(card+'</article>')
    result=dict(status='complete_needs_review' if all(r['world_exported'] for r in rows) else 'partial_or_failed',records=rows,
        worlds_per_scene=1,world_sampling_used=False,probabilities_estimated=False,API_used=False,
        observed=sum(r['input_observed'] for r in rows),new=sum(r.get('new',0) for r in rows if r['world_exported']))
    write(out/'results.json',result)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>单假设功能场景补全</title>'
        '<style>body{font:16px/1.6 system-ui;margin:24px}img{max-width:100%}h2,p{overflow-wrap:anywhere}article{border-top:1px solid #ccc;padding:16px}</style>'
        '<h1>一张局部观测 → 一份全景世界状态</h1><p>一个功能计划，所有装配共存；不生成备选世界、不投票、不构建CPT、不抽样。'
        '蓝色观测、橙色合法类别新增、红色未映射观测。ERP是状态框投影。数值通过仍需语义和空间核验；诊断状态不是完成世界。</p>'+''.join(cards))
    (root/'index.html').write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="0;url=report/index.html"><a href="report/index.html">单世界结果</a>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--observations-from',type=Path)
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
