"""E1b controlled experiment: function -> horizontal intent -> review -> positions."""
import argparse
from collections import Counter
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import shutil
import sys
import traceback
from unittest.mock import patch

from PIL import Image

from ..common import ROOT, read, write, sha
from . import joint_translation_world as e1
from . import functional_relation_contracts as contract

KIND='v1_fixed_inventory_reviewed_horizontal_intents_e1b'
META='functional_relation_run.json'
SCRIPT=ROOT/'qwen_edit_pano/scripts/refine_functional_world.sh'
DEFAULT_COMPARISON=ROOT/'qwen_edit_pano/outputs/joint_translation_20261109_185527_1xNtuY'
base,flat=e1.base,e1.flat


def sources():
    return {str(p):sha(p) for p in (Path(__file__).resolve(),Path(contract.__file__).resolve(),SCRIPT)}


def prepare(root, source, comparison=None):
    root,source=Path(root).resolve(),Path(source).resolve(); suite=e1.v1.check(source); bindings={}
    if comparison is not None:
        comparison=Path(comparison).resolve(); other=e1.check(comparison)
        if suite['scenes']!=other['scenes']: raise ValueError('E1 comparison scene/camera suite differs')
        for s in suite['scenes']:
            old=comparison/'scenes'/s['id']; e1.verify_completion(old)
            new=source/'scenes'/s['id']; case=base.load_case(new/'observation','qwen')
            original=read(new/'completion/world_01/G_full.json')
            if read(old/'initial/G_full.json')!=original:raise ValueError('Comparison does not start from the same v1 world')
            if read(old/'initial/F.json')!=read(new/'completion/scene_context.json'):raise ValueError('Comparison F differs')
            e1.contract.preserve_invariants(original,read(old/'completion/world_01/G_full.json'),e1.observed(new),case['hfov'],case['image_size'])
            for rel in ('completion/world_01/G_full.json','completion/summary.json'):
                p=old/rel; bindings[str(p)]=sha(p)
    result=e1.prepare(root,source)
    # Preserve inherited manifests; their model_structure.json is frozen too.
    structure=dict(kind=KIND,reused='v1 O/F/inventory/labels/sizes/yaw/Y and original XZ',
        edges=[['F/O/fixed_objects/XZ0','optional_horizontal_intents'],
               ['F/fixed_objects/intents','fresh_model_semantic_review'],
               ['explicit_allow_intents','linear_feasibility_then_nearest_XZ'],
               ['O/fixed_objects/final_XZ','one_G_full']],
        worlds_per_scene=1,training_performed=False,probabilities_estimated=False,
        causal_structure_identified=False,review_is_fallible=True,Y_frozen=True)
    write(root/'functional_model_structure.json',structure)
    write(root/META,dict(kind=KIND,source_sha256=sources(),comparison=str(comparison) if comparison else None,
        comparison_files=bindings,structure_sha256=sha(root/'functional_model_structure.json'),
        policy=contract.POLICY,max_model_calls_per_gated_scene=2))
    check(root);return dict(result,method=KIND,three_way_comparison=bool(comparison))


def check(root):
    suite=e1.check(root);meta=read(root/META)
    if meta.get('kind')!=KIND or meta['source_sha256']!=sources():raise ValueError('E1b source changed; prepare a new output directory')
    if sha(root/'functional_model_structure.json')!=meta['structure_sha256']:raise ValueError('Model structure changed')
    if meta['comparison']:e1.check(Path(meta['comparison']))
    for name,digest in meta['comparison_files'].items():
        if sha(Path(name))!=digest:raise ValueError('E1 comparison output changed')
    return suite


def output_files(scene):
    c=scene/'completion'
    return [c/'summary.json',c/'intent_plan.json',c/'semantic_review.json',
            c/'world_01/G_full.json',c/'world_01/joint_translation.json',c/'world_01/numeric_review.json']


def verify(scene):
    receipt=read(scene/'completion/functional_export_binding.json')
    if receipt!={str(p.relative_to(scene)):sha(p) for p in output_files(scene)}:raise ValueError('E1b cached completion changed: '+scene.name)
    case=base.load_case(scene/'observation','qwen');state=read(scene/'completion/world_01/G_full.json')
    contract.preserve(e1.initial(scene),state,e1.observed(scene),case['hfov'],case['image_size'])
    summary=read(scene/'completion/summary.json')
    if summary.get('new')!=len(state['objects'])-len(e1.observed(scene)['objects']):raise ValueError('Cached inventory count disagrees')
    return summary


def run_scene(scene, client):
    c=scene/'completion';dest=c/'world_01';dest.mkdir(parents=True,exist_ok=True);(c/'calls').mkdir(exist_ok=True)
    state,obs=e1.initial(scene),e1.observed(scene);case=base.load_case(scene/'observation','qwen')
    gated=bool(e1.contract.overlaps(state,obs)); calls=0; failures=[]; raw=dict(intents=[])
    parsed=contract.proposal(raw,state,obs); review=contract.review_answer(dict(decisions=[]),[])
    raw_review=dict(decisions=[]); planner='not_needed'; reviewer='not_needed'
    def ask(stage,prompt,budget):
        nonlocal calls
        calls+=1;print(json.dumps(dict(scene=scene.name,stage=stage)),flush=True)
        return base.compact_ask(client,None,prompt,c/'calls'/(stage+'.txt'),lambda v:v,budget,attempts=1)
    if gated:
        try:
            packet=e1.packet(scene,state,obs)
            raw=ask('functional_intents',contract.PROPOSE+'\nFIXED_WORLD: '+json.dumps(packet,ensure_ascii=False),4096)
            parsed=contract.proposal(raw,state,obs);planner='returned'
        except (ValueError,KeyError,TypeError) as exc:
            planner='invalid_original_retained';failures.append(dict(stage='propose',backend_failure=False,error=str(exc)))
        except Exception as exc:
            planner='backend_failed_original_retained';failures.append(dict(stage='propose',backend_failure=True,error=str(exc),traceback=traceback.format_exc()))
        intents=[r['accepted'] for r in parsed['records'] if r['accepted']]
        if intents:
            try:
                prompt=contract.REVIEW+'\nFIXED_WORLD: '+json.dumps(packet,ensure_ascii=False)+'\nUNTRUSTED_INTENTS: '+json.dumps(intents,ensure_ascii=False)
                raw_review=ask('intent_semantic_review',prompt,4096)
                review=contract.review_answer(raw_review,intents);reviewer='returned'
            except (ValueError,KeyError,TypeError) as exc:
                reviewer='invalid_no_intents_executed';failures.append(dict(stage='review',backend_failure=False,error=str(exc)))
                review=contract.review_answer(dict(decisions=[]),intents)
            except Exception as exc:
                reviewer='backend_failed_no_intents_executed';failures.append(dict(stage='review',backend_failure=True,error=str(exc),traceback=traceback.format_exc()))
                review=contract.review_answer(dict(decisions=[]),intents)
        else:reviewer='no_valid_intents'
    selected=contract.gate(parsed,review)
    final,audit=contract.solve(state,obs,selected,case['hfov'],case['image_size'])
    audit.update(planner_status=planner,reviewer_status=reviewer,model_review=review,
        proposal_errors=parsed['errors'],inventory_changed=False,semantic_model_approval_is_not_ground_truth=True)
    final.update(completion_model_variant=KIND,coordinate_program_status='v1_Y_frozen_reviewed_horizontal_refinement',
        vertical_layout_status='v1_Y_frozen',coordinate_program_audit='joint_translation.json',
        joint_placement_audit='joint_translation.json',world_state_ready=True,
        semantics_verified=False,physical_validity_verified=False)
    numeric=contract.preserve(state,final,obs,case['hfov'],case['image_size'])
    write(c/'intent_plan.json',dict(planner_status=planner,raw=raw,parsed=parsed))
    write(c/'semantic_review.json',dict(reviewer_status=reviewer,raw=raw_review,review=review,selected_ids=[r['id'] for r in selected],failures=failures))
    write(dest/'G_full.json',final);write(dest/'joint_translation.json',audit);write(dest/'numeric_review.json',numeric)
    backend_failed=any(f['backend_failure'] for f in failures); moved=len(audit['changes'])
    status=('backend_failed_original_retained' if backend_failed else
        'no_valid_intents_original_retained' if gated and not any(r['accepted'] for r in parsed['records']) else
        'no_model_approved_intents_original_retained' if gated and not selected else
        'partial_components_retained' if audit['rejected_components'] else 'positions_changed_needs_review' if moved else 'unchanged')
    summary=dict(status='complete_needs_review',method=KIND,world_exported=True,observed=len(obs['objects']),
        new=len(state['objects'])-len(obs['objects']),gate_triggered=gated,model_calls=calls,
        refinement_status=status,planner_status=planner,reviewer_status=reviewer,
        proposed_intents=len(parsed['records']),valid_intents=sum(bool(r['accepted']) for r in parsed['records']),
        model_allowed_intents=len(selected),proposal_errors=len(parsed['errors']),review_errors=len(review['errors']),
        model_decision_counts=dict(Counter(r['decision'] for r in review['decisions'])),
        rejected_components=audit['rejected_components'],moved_objects=moved,
        initial_overlap_candidates=len(audit['before_overlap_pairs']),overlap_candidates=len(audit['after_overlap_pairs']),
        Y_preserved=True,observed_preserved=True,inventory_preserved=True,sizes_and_yaw_preserved=True,
        one_world_only=True,world_sampling_used=False,probabilities_estimated=False,
        semantics_verified=False,physical_validity_verified=False,backend_failed=backend_failed,
        remaining_candidates_are_unresolved_diagnostics=True,errors=failures)
    write(c/'summary.json',summary)
    write(c/'functional_export_binding.json',{str(p.relative_to(scene)):sha(p) for p in output_files(scene)})
    return summary


def generate(root, backend=None):
    suite=check(root);client=backend;rows=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id']
        if (scene/'completion/summary.json').exists():r=verify(scene)
        else:
            if client is None and e1.contract.overlaps(e1.initial(scene),e1.observed(scene)):client=base.GreedyLocalJSON(suite['local_model'])
            r=run_scene(scene,client)
        rows.append(dict(scene=s['id'],**r));print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    check(root)
    return dict(status='partial_or_failed' if any(r['backend_failed'] for r in rows) else 'complete_needs_review',records=rows,worlds_per_scene=1)


def render_focus(state,bounds,folder,s):
    folder.mkdir(parents=True,exist_ok=True);marker=dict(state=state,bounds=bounds,hfov=s['hfov'])
    required=('plan.png','scene_3d.png','scene_3d.html','labels.json')
    if (folder/'binding.json').exists() and read(folder/'binding.json')==marker and all((folder/k).exists() for k in required):return
    labels=base.visual.label_rows(state)
    for r,o in zip(labels,state['objects']):
        if r['mapped']:r['label']=r['code']+' '+str(o['category_id']['value'])+':'+r['label'].split(' ',1)[1]
    flat.plan_view(state,labels,bounds,s['hfov'],folder/'plan.png')
    with Image.open(s['input']) as im:base.visual.scene3d(state,labels,bounds,s['hfov'],im.size,folder)
    write(folder/'labels.json',labels);write(folder/'binding.json',marker)


def report(root):
    suite=check(root);meta=read(root/META);folder=root/'report';folder.mkdir(exist_ok=True)
    old_ratings={r['scene']:r for r in read(folder/'paired_review.json')['records']} if (folder/'paired_review.json').exists() else {}
    full_cards=[];focus_cards=[];rows=[]
    for s in suite['scenes']:
        sid=s['id'];scene=root/'scenes'/sid;before=e1.initial(scene);n=len(e1.observed(scene)['objects'])
        sm=verify(scene) if (scene/'completion/summary.json').exists() else dict(status='not_run',world_exported=False,new=0,moved_objects=0,backend_failed=False)
        current=read(scene/'completion/world_01/G_full.json') if sm['world_exported'] else None
        states=[('v1',before)]
        if meta['comparison']:states.append(('E1',read(Path(meta['comparison'])/'scenes'/sid/'completion/world_01/G_full.json')))
        states.append(('E1b',current));actual=[v for _,v in states if v]
        bounds=base.visual.shared_bounds(actual); displays=[]
        for _,v in states:
            if v:
                d=deepcopy(v);d.update(objects=d['objects'][n:],scope='hidden',display_only=True);displays.append(d)
        focus_bounds=e1.focus_bounds(displays);full=[];focus=[];j=0
        for tag,state in states:
            title='<h3>'+tag+'</h3>'
            if state:
                dest=folder/'threeway'/sid/tag
                with Image.open(scene/'observation/input.png') as im,patch.object(base.visual,'shared_bounds',return_value=bounds):flat.render_views(state,im,s['hfov'],dest)
                url='threeway/'+sid+'/'+tag+'/'
                full.append('<section>'+title+'<a href="'+url+'index.html"><img loading="lazy" src="'+url+'overview.png"></a></section>')
                dest=folder/'focus'/sid/tag;render_focus(displays[j],focus_bounds,dest,dict(s,input=scene/'observation/input.png'));j+=1
                url='focus/'+sid+'/'+tag+'/'
                focus.append('<section>'+title+'<img loading="lazy" src="'+url+'plan.png"><a href="'+url+'scene_3d.html">交互3D</a><img loading="lazy" src="'+url+'scene_3d.png"></section>')
            else:
                full.append('<section>'+title+'尚未生成</section>');focus.append('<section>'+title+'尚未生成</section>')
        ratings=old_ratings.get(sid,{})
        rows.append(dict(scene=sid,manual_semantics=ratings.get('manual_semantics'),manual_layout=ratings.get('manual_layout'),**sm))
        intro='<article><h2>'+escape(sid)+'</h2><p>'+escape(json.dumps(sm,ensure_ascii=False))+'</p>'
        if sm['world_exported']:
            intro+='<p><a href="../scenes/'+sid+'/completion/intent_plan.json">意图</a> · <a href="../scenes/'+sid+'/completion/semantic_review.json">模型语义审核与拦截</a> · <a href="../scenes/'+sid+'/completion/world_01/joint_translation.json">数值约束与回退</a></p>'
        full_cards.append(intro+'<div class="pair">'+''.join(full)+'</div></article>')
        focus_cards.append(intro+'<div class="pair">'+''.join(focus)+'</div></article>')
    header=('<!doctype html><meta charset="utf-8"><title>功能关系与水平位置实验</title>'
        '<style>body{font:15px/1.6 system-ui;margin:24px}.pair{display:grid;grid-template-columns:repeat('+str(3 if meta['comparison'] else 2)+',minmax(0,1fr));gap:14px}img{width:100%}p{overflow-wrap:anywhere}article{border-top:1px solid #ccc}</style>'
        '<h1>固定库存：v1 / E1 / E1b</h1><p><a href="threeway.html">完整世界、原图、投影、ERP与3D</a> · <a href="focus.html">仅新增物体同尺度放大</a></p>'
        '<p>同一观测、F、库存、类别、尺寸和朝向。E1b从v1出发并固定v1的Y，只调整经过模型复核的水平意图。'
        '三列是方法对照，各方法每图只有一个世界。模型allow只代表其判断，不是语义、因果或物理认证。相交为复核线索，空意图或回退不算质量通过。'
        '放大页仅不显示观测，实际状态保留所有观测；每组三列共享范围。标签为编号+类别数字与名称。</p>')
    (folder/'threeway.html').write_text(header+''.join(full_cards));(folder/'focus.html').write_text(header+''.join(focus_cards))
    (root/'index.html').write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="0;url=report/threeway.html"><a href="report/threeway.html">对照</a>')
    result=dict(status='complete_needs_review' if all(r['world_exported'] and not r['backend_failed'] for r in rows) else 'partial_or_failed',
        method=KIND,records=rows,worlds_per_scene=1,new=sum(r['new'] for r in rows),observed=sum(len(e1.observed(root/'scenes'/s['id'])['objects']) for s in suite['scenes']),
        moved_objects=sum(r['moved_objects'] for r in rows),manual_quality_verified=False,
        refinement_status_counts=dict(Counter(r.get('refinement_status','not_run') for r in rows)))
    write(folder/'results.json',result);write(folder/'paired_review.json',dict(kind=KIND,records=rows,independent_validation=False))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,default=e1.DEFAULT_SOURCE)
    p.add_argument('--compare-e1',default=str(DEFAULT_COMPARISON));a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':r=prepare(root,a.source,None if a.compare_e1=='none' else Path(a.compare_e1))
        elif a.action=='check':check(root);r=dict(status='verified_no_model_calls')
        elif a.action=='generate':r=generate(root)
        else:r=report(root)
        print(json.dumps({k:v for k,v in r.items() if k!='records'},ensure_ascii=False),flush=True)
        return int(r['status']=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
