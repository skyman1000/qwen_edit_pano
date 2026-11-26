"""Independent E1: reuse ONE v1 world, refine only new-object translations."""
import argparse
from collections import Counter
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import scipy

from ..common import ROOT, read, write, sha, validate_graph
from . import placement_program_world as v1
from . import joint_translation_contracts as contract

flat, base = v1.flat, v1.base
KIND = 'v1_fixed_inventory_optional_joint_translation_e1'
META = 'joint_translation_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/refine_joint_world.sh'
DEFAULT_SOURCE = ROOT / 'qwen_edit_pano/outputs/placement_validation25_20261109_153318_nb06mU/worlds'


def sources():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), Path(contract.__file__).resolve(), SCRIPT)}


def versions():
    return dict(numpy=np.__version__, scipy=scipy.__version__)


def initial(scene):
    return read(scene / 'initial/G_full.json')


def observed(scene):
    return read(scene / 'observation/qwen/observer3d/G_obs.json')


def prepare(root, source):
    root, source = Path(root).resolve(), Path(source).resolve()
    suite = v1.check(source)
    # Fail before creating anything when an input is not an exported v1 world.
    bindings = {}
    for s in suite['scenes']:
        scene = source / 'scenes' / s['id']; c = scene / 'completion'
        summary = read(c / 'summary.json'); state = validate_graph(read(c / 'world_01/G_full.json'))
        if not summary.get('world_exported') or not state.get('world_state_ready') or state['scope'] != 'full':
            raise ValueError('Require a completed v1 world: ' + s['id'])
        obs = observed(scene); case = base.load_case(scene / 'observation', 'qwen')
        contract.preserve_invariants(state, state, obs, case['hfov'], case['image_size'])
        for name, p in dict(G_full=c/'world_01/G_full.json', summary=c/'summary.json', F=c/'scene_context.json').items():
            read(p); bindings[str(p)] = sha(p)
    result = flat.prepare(root, source, source)
    copies = {}
    for s in suite['scenes']:
        dest = root / 'scenes' / s['id'] / 'initial'; dest.mkdir()
        old = source / 'scenes' / s['id'] / 'completion'
        for name, p in dict(G_full=old/'world_01/G_full.json', summary=old/'summary.json', F=old/'scene_context.json').items():
            target = dest / (name + '.json'); shutil.copyfile(p, target); copies[str(target)] = sha(target)
    write(root / 'model_structure.json', dict(kind=KIND,
        original_inference='I/O -> F -> fixed object inventory/types/sizes/yaw and initial positions X0 (v1, reused)',
        new_edges=[['F/O/fixed_inventory/X0', 'optional_placement_intent_R'],
                   ['R/X0/fixed_sizes/fixed_yaw', 'deterministic_joint_translation_X'],
                   ['O/fixed_inventory/X', 'one_G_full']],
        original_objects_and_F_reused=True, only_new_positions_mutable=True,
        causal_structure_identified=False, probabilities_estimated=False,
        training_performed=False, world_sampling_used=False, architecture_predicted=False))
    copies[str(root/'model_structure.json')] = sha(root/'model_structure.json')
    write(root / META, dict(kind=KIND, source=str(source), source_sha256=sources(),
        initial_files=bindings, copied_files=copies, numerical_versions=versions(),
        gate='at_least_one_initial_AABB_overlap_candidate_involving_new_object',
        gate_is_not_a_physical_collision_test=True, worlds_per_scene=1, policy=contract.POLICY,
        decoding=base.GREEDY, relation_calls_per_gated_scene=1,
        immutable=['O','F','inventory','names','category_id','sizes','yaw'],
        manual_semantic_and_layout_review_required=True))
    check(root)
    return dict(result, method=KIND, source=str(source), initial_worlds=len(suite['scenes']))


def check(root):
    root = Path(root).resolve(); suite = flat.check(root); meta = read(root/META)
    if meta.get('kind') != KIND or meta['source_sha256'] != sources():
        raise ValueError('E1 method changed; use a new output directory')
    if meta['numerical_versions'] != versions():
        raise ValueError('Numerical library versions changed; use the prepared environment')
    v1.check(Path(meta['source']))
    for name, digest in {**meta['initial_files'], **meta['copied_files']}.items():
        if sha(Path(name)) != digest:
            raise ValueError('Frozen input changed: ' + name)
    return suite


def packet(scene, state, obs):
    n = len(obs['objects'])
    case = base.load_case(scene/'observation','qwen')
    return dict(F=read(scene/'initial/F.json'),
        camera=dict(hfov=case['hfov'], image_size=case['image_size'], frame=state['frame']),
        scope='ONE existing world; fixed objects, intrinsic dimensions, yaw and observations',
        objects=[dict(id=o['track_id'], observed=i<n, description=o.get('description'),
            category_id=o['category_id']['value'], center=o['center_local_m']['value'],
            size_aabb=o['size_aabb_local_m']['value'], intrinsic_size=o.get('intrinsic_size_m'),
            yaw=o.get('orientation_yaw_camera_deg')) for i,o in enumerate(state['objects'])],
        initial_AABB_overlap_candidates=[list(p) for p in sorted(contract.overlaps(state,obs))])


def completion_files(scene):
    out = scene/'completion'
    return [out/'summary.json', out/'world_01/G_full.json', out/'world_01/joint_translation.json',
            out/'world_01/numeric_review.json', out/'relation_plan.json']


def verify_completion(scene):
    receipt = read(scene/'completion/export_binding.json')
    expected = {str(p.relative_to(scene)): sha(p) for p in completion_files(scene)}
    if receipt != expected:
        raise ValueError('Saved completion changed; refusing silent cache reuse: '+scene.name)
    case = base.load_case(scene/'observation', 'qwen')
    state = read(scene/'completion/world_01/G_full.json')
    contract.preserve_invariants(initial(scene),state,observed(scene),case['hfov'],case['image_size'])
    summary = read(scene/'completion/summary.json')
    if summary.get('new') != len(state['objects'])-len(observed(scene)['objects']):
        raise ValueError('Exported inventory count disagrees with summary')
    return summary


def run_scene(scene, client):
    out=scene/'completion'; dest=out/'world_01'; dest.mkdir(parents=True,exist_ok=True)
    (out/'calls').mkdir(exist_ok=True)
    state, obs = initial(scene), observed(scene); case=base.load_case(scene/'observation','qwen')
    gated=bool(contract.overlaps(state,obs)); planner_status='not_needed'; raw=dict(relations=[])
    backend_error=None
    if gated:
        try:
            prompt=contract.INSTRUCTION+'\nFIXED_STATE: '+json.dumps(packet(scene,state,obs),ensure_ascii=False)
            raw=base.compact_ask(client,None,prompt,out/'calls/relation_plan.txt',
                lambda value: value,4096,attempts=1)
            # Per-row validation is atomic by connected component, not whole-plan rejection.
            plan=contract.plan_answer(raw,state,obs); planner_status='returned'
        except (ValueError,KeyError,TypeError) as exc:
            planner_status='invalid_plan_original_retained'; backend_error=str(exc)
            write(out/'planner_error.json',dict(error=str(exc),backend_failure=False))
            plan=contract.plan_answer(dict(relations=[]),state,obs)
        except Exception as exc:
            planner_status='backend_failed_original_retained'; backend_error=type(exc).__name__+': '+str(exc)
            write(out/'planner_error.json',dict(error=backend_error,backend_failure=True,traceback=traceback.format_exc()))
            plan=contract.plan_answer(dict(relations=[]),state,obs)
    else:
        plan=contract.plan_answer(raw,state,obs)
    write(out/'relation_plan.json',dict(planner_status=planner_status,raw=raw,parsed=plan,error=backend_error))
    final,audit=contract.solve(state,obs,plan,case['hfov'],case['image_size'])
    audit.update(planner_status=planner_status,gate_triggered=gated,inventory_changed=False,
                 initial_v1_coordinate_program_status=state.get('coordinate_program_status'))
    final.update(completion_model_variant=KIND, joint_placement_audit='joint_translation.json',
        initial_v1_coordinate_program_status=state.get('coordinate_program_status'),
        coordinate_program_status='initial_v1_program_then_joint_translation',
        coordinate_program_audit='joint_translation.json',
        vertical_layout_status='initial_v1_program_then_joint_translation',
        world_state_ready=True, semantics_verified=False, physical_validity_verified=False)
    review=contract.preserve_invariants(state,final,obs,case['hfov'],case['image_size'])
    write(dest/'G_full.json',final); write(dest/'joint_translation.json',audit); write(dest/'numeric_review.json',review)
    n=len(obs['objects']); moved=len(audit['changes'])
    refinement=('backend_failed_original_retained' if planner_status.startswith('backend_failed') else
                'invalid_plan_original_retained' if planner_status.startswith('invalid_plan') else
                'partial_components_retained' if audit['rejected_components'] else
                'positions_changed_needs_review' if moved else 'unchanged')
    summary=dict(status='complete_needs_review',method=KIND,world_exported=True,
        observed=n,new=len(state['objects'])-n,proposed=len(state['objects'])-n,excluded=0,unresolved=0,
        refinement_status=refinement,planner_status=planner_status,gate_triggered=gated,
        moved_objects=moved,rejected_components=audit['rejected_components'],
        overlap_candidates=len(review['overlap_candidates']),initial_overlap_candidates=len(audit['before_overlap_pairs']),
        observed_preserved=True,inventory_preserved=True,sizes_and_yaw_preserved=True,
        one_world_only=True,world_sampling_used=False,probabilities_estimated=False,
        semantics_verified=False,physical_validity_verified=False,
        backend_failed=planner_status.startswith('backend_failed'),error=backend_error)
    write(out/'summary.json',summary)
    write(out/'export_binding.json',{str(p.relative_to(scene)):sha(p) for p in completion_files(scene)})
    return summary


def generate(root, backend=None):
    suite=check(root); records=[]; client=backend
    for s in suite['scenes']:
        scene=root/'scenes'/s['id']; cached=scene/'completion/summary.json'
        if cached.exists():
            r=verify_completion(scene)
        else:
            if client is None and contract.overlaps(initial(scene),observed(scene)):
                # The user runs this branch on GPU. No GPU is needed for prepare/check/report.
                client=base.GreedyLocalJSON(suite['local_model'])
            r=run_scene(scene,client)
        records.append(dict(scene=s['id'],**r)); print(json.dumps(records[-1],ensure_ascii=False),flush=True)
    check(root)
    return dict(status='partial_or_failed' if any(r['backend_failed'] for r in records) else 'complete_needs_review',
        records=records,model_calls='one_per_gated_uncached_scene',worlds_per_scene=1)


def focus_bounds(states):
    objs=[o for state in states for o in state['objects']]
    if not objs: return dict(x=[-1.,1.],y=[-1.,1.],z=[-1.,1.])
    bounds={}
    for axis,key in enumerate(('x','y','z')):
        low=min(o['center_local_m']['value'][axis]-o['size_aabb_local_m']['value'][axis]/2 for o in objs)
        high=max(o['center_local_m']['value'][axis]+o['size_aabb_local_m']['value'][axis]/2 for o in objs)
        pad=max(.15,(high-low)*.08); bounds[key]=[low-pad,high+pad]
    return bounds


def focus_report(root, suite):
    cards=[]; rows=[]
    review_path=root/'report/paired_review.json'
    previous={r['scene']:r for r in read(review_path)['records']} if review_path.exists() else {}
    for s in suite['scenes']:
        sid=s['id']; scene=root/'scenes'/sid
        if not (scene/'completion/summary.json').exists(): continue
        summary=verify_completion(scene); before=initial(scene); after=read(scene/'completion/world_01/G_full.json')
        n=len(observed(scene)['objects']); display=[]
        for state in (before,after):
            v=deepcopy(state); v.update(objects=v['objects'][n:],scope='hidden',observed_count=0,display_only=True)
            display.append(v)
        bounds=focus_bounds(display); panels=[]
        for tag,state in zip(('before','after'),display):
            folder=root/'report/focus'/sid/tag; folder.mkdir(parents=True,exist_ok=True)
            marker=dict(state=state,bounds=bounds,hfov=s['hfov'])
            needed=('plan.png','scene_3d.png','scene_3d.html','labels.json')
            cached=folder/'view_binding.json'
            if not cached.exists() or read(cached)!=marker or not all((folder/k).exists() for k in needed):
                labels=base.visual.label_rows(state)
                for r,o in zip(labels,state['objects']):
                    if r['mapped']: r['label']=r['code']+' '+str(o['category_id']['value'])+':'+r['label'].split(' ',1)[1]
                flat.plan_view(state,labels,bounds,s['hfov'],folder/'plan.png')
                case=base.load_case(scene/'observation','qwen')
                base.visual.scene3d(state,labels,bounds,s['hfov'],case['image_size'],folder)
                write(folder/'labels.json',labels); write(cached,marker)
            url='focus/'+sid+'/'+tag+'/'
            panels.append('<section><h3>'+tag+'</h3><img loading="lazy" src="'+url+'plan.png"><a href="'+url+'scene_3d.html">交互3D</a><img loading="lazy" src="'+url+'scene_3d.png"></section>')
        ratings=previous.get(sid,{})
        row=dict(scene=sid,manual_semantics=ratings.get('manual_semantics'),
                 manual_layout=ratings.get('manual_layout'),**summary); rows.append(row)
        audit='../scenes/'+sid+'/completion/world_01/joint_translation.json'
        cards.append('<article><h2>'+escape(sid)+'</h2><p>'+escape(json.dumps(summary,ensure_ascii=False))+'</p>'
            '<a href="'+audit+'">关系、逐对象位移与回退</a> · <a href="../scenes/'+sid+'/initial/F.json">冻结的功能假设 F</a>'
            '<div class="pair">'+''.join(panels)+'</div></article>')
    page=('<!doctype html><meta charset="utf-8"><title>固定库存联合位置对照</title>'
        '<style>body{font:15px/1.6 system-ui;margin:24px}img{width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}article{border-top:1px solid #ccc}p{overflow-wrap:anywhere}</style>'
        '<h1>仅新增物体：同尺度放大对比</h1><p><a href="comparison.html">完整世界、原图、投影、ERP和3D对照</a></p>'
        '<p>此页仅隐藏蓝色观测以便放大查看；实际 G_full 保留全部观测。坐标仍是原相机坐标，每对共享范围。'
        '左右是同一个世界修正前后，不是多个候选。数量、类别、尺寸、朝向固定；框相交仅是复核线索。未人工检查不计为通过。</p>'+''.join(cards))
    (root/'report/focus.html').write_text(page)
    write(review_path,dict(kind=KIND,records=rows,
        ratings_filled=bool(rows) and all(r['manual_semantics'] is not None and r['manual_layout'] is not None for r in rows),
        development_regression_set=True,independent_validation=False))
    return rows


def report(root):
    suite=check(root)
    for s in suite['scenes']:
        scene=root/'scenes'/s['id']
        if (scene/'completion/summary.json').exists(): verify_completion(scene)
    result=flat.report(root); rows=focus_report(root,suite)
    result.update(method=KIND,refinement_status_counts=dict(Counter(r['refinement_status'] for r in rows)),
        moved_objects=sum(r['moved_objects'] for r in rows),backend_failures=sum(r['backend_failed'] for r in rows),
        fixed_inventory=True,manual_quality_verified=False)
    if result['backend_failures']: result['status']='partial_or_failed'
    write(root/'report/results.json',result)
    note=('<p><a href="focus.html">仅新增物体：同尺度放大与逐项审计</a>。本实验只调整既有新增位置；F、库存、类别、尺寸、朝向及观测冻结。'
          'v1是左侧，本实验是右侧；优化迭代不是世界采样。局部关系可为空，冲突时保留原位置。导出成功不代表语义或真实物理通过。</p>')
    for path in (root/'report/index.html',root/'report/comparison.html'):
        text=path.read_text().replace('一个功能计划，所有装配共存；','一个功能假设，固定库存；')
        path.write_text(text.replace('<h1>',note+'<h1>',1))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','check','generate','report'))
    p.add_argument('--root',type=Path,required=True); p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    a=p.parse_args(); root=a.root.resolve()
    try:
        if a.action=='prepare': result=prepare(root,a.source)
        elif a.action=='check': check(root); result=dict(status='verified_no_model_calls')
        elif a.action=='generate': result=generate(root)
        else: result=report(root)
        print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True)
        return int(result['status']=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:
        p.exit(2,str(exc)+'\n')


if __name__=='__main__': sys.exit(main())
