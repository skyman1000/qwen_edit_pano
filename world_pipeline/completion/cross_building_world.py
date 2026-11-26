"""Frozen current method on new buildings; RGB-only selection, final-state gallery.

Each view is independent. No old-world comparison, GT/ERP/caption conditioning,
method changes, automatic semantic pass, or retry-until-success is introduced.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from html import escape
import hashlib
import io
import json
from os.path import relpath
from pathlib import Path
import re
import shutil
import sys
import traceback
from urllib.parse import quote
import zipfile

from PIL import Image

from ..common import ROOT, read, rows, write, write_rows, sha, new_output
from . import content_completion_world as model
from . import review_content_world as review
from . import evaluate_placement_world as evaluation
from . import local_observation as observer

KIND = 'frozen_current_world_cross_building_v1'
SOURCE = ROOT/'qwen_edit_pano/outputs/content_validation10_20261109_001/contents'
MANIFEST = ROOT/'qwen_edit_pano/data/official_building_split/val.available.jsonl'
SCRIPT = ROOT/'qwen_edit_pano/scripts/validate_cross_building_world.sh'
RATINGS = review.RATINGS


def entry_sources():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), SCRIPT)}


def registry(outputs):
    """Input IDs only. Do not open generated states or inspect quality scores."""
    ids, buildings, files = set(), set(), {}
    for p in sorted(Path(outputs).rglob('suite.json')):
        value = read(p)
        if not isinstance(value, dict):
            raise ValueError('Invalid registry suite: '+str(p))
        files[str(p.resolve())] = sha(p)
        for s in value.get('scenes', []):
            if isinstance(s, dict) and isinstance(s.get('id'), str):
                ids.add(s['id']); buildings.add(s.get('building') or s['id'].split('_')[0])
    return dict(ids=sorted(ids), buildings=sorted(buildings), suite_sha256=files)


def candidate_rows(manifest):
    """Whitelist input metadata; discard full panorama, captions and GT fields."""
    result = []
    for r in rows(manifest):
        c = r['local_condition']
        b, sid, view = r['scene_id'], r['id'], r['source_view_id']
        if not all(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9_-]+', x) for x in (b,sid,view)):
            raise ValueError('Unsafe input ID')
        expected = [b, 'matterport_skybox_images', view+'_skybox2_sami.jpg']
        if sid != b+'_'+view or c['face_index'] != 2 or [x for x in c['member'].split('/') if x] != expected:
            raise ValueError('Require original face2 and consistent building/view: '+sid)
        if r['split'] not in ('val', 'test'):
            raise ValueError('Only explicit official val/test inputs are supported')
        result.append(dict(id=sid, building=b, source_view_id=view, split=r['split'],
            archive=str(Path(c['archive']).resolve()), member=c['member'], face_index=2,
            expected_member_sha256=c.get('sha256')))
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('Duplicate candidate IDs')
    return result


def grouped_candidates(candidates, registered, views, seed=3407, policy='unseen', buildings=None):
    if type(views) is not int or views <= 0 or policy not in ('unseen','all'):
        raise ValueError('views must be positive; policy needs unseen/all')
    ids, seen = set(registered['ids']), set(registered['buildings'])
    groups = defaultdict(list)
    for r in candidates:
        if r['id'] in ids or (policy == 'unseen' and r['building'] in seen):
            continue
        groups[r['building']].append(r)
    chosen = sorted(set(buildings) if buildings is not None else groups)
    if not chosen:
        raise ValueError('No eligible buildings; never silently reuse development buildings')
    for b in chosen:
        if len(groups[b]) < views:
            raise ValueError(f'{b}: only {len(groups[b])} unused views, requested {views}; no silent reuse/drop')
        groups[b].sort(key=lambda r: hashlib.sha256(f'{seed}:{r["id"]}'.encode()).hexdigest())
    return {b: groups[b] for b in chosen}


def face(row):
    with zipfile.ZipFile(row['archive']) as archive:
        raw = archive.read(row['member'])
    digest = hashlib.sha256(raw).hexdigest()
    if row.get('expected_member_sha256') and digest != row['expected_member_sha256']:
        raise ValueError('Original face bytes changed: '+row['id'])
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert('RGB')
        if im.size != (1024,1024):
            raise ValueError('Expected native 1024x1024 face2: '+row['id'])
        return im.copy(), digest


def plan(root, manifest=MANIFEST, source=SOURCE, views=10, policy='unseen', buildings=None,
         outputs=None, seed=3407):
    root=Path(root).resolve();manifest=Path(manifest).resolve();source=Path(source).resolve()
    if root.exists(): raise FileExistsError('Use a new root: '+str(root))
    registered=registry(outputs or ROOT/'qwen_edit_pano/outputs')
    groups=grouped_candidates(candidate_rows(manifest),registered,views,seed,policy,buildings)
    snapshot=review.freeze(source)
    frozen_sources=dict(evaluation.bound_sources(evaluation.DEVELOPMENT), **entry_sources())
    root=new_output(root);selected=[];pixels=set();deduplicated=[]
    for b, candidates in groups.items():
        count=0
        for r in candidates:
            image,digest=face(r)
            pixel=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
            if pixel in pixels:
                deduplicated.append(r['id']);continue
            dest=root/'inputs'/b/(r['id']+'.png');dest.parent.mkdir(parents=True,exist_ok=True)
            image.save(dest);pixels.add(pixel);count+=1
            stat=Path(r['archive']).stat()
            selected.append(dict(id=r['id'],building=b,source_view_id=r['source_view_id'],split=r['split'],
                local_rgb=str(dest),local_sha256=sha(dest),pixel_sha256=pixel,width=1024,height=1024,hfov_degrees=90,
                source_face=dict(archive=r['archive'],member=r['member'],face_index=2,member_sha256=digest,
                                 archive_size=stat.st_size,archive_mtime_ns=stat.st_mtime_ns)))
            if count==views:break
        if count!=views:raise ValueError(f'{b}: insufficient distinct pixel views; partial preparation retained at {root}')
    write_rows(root/'inputs.jsonl',selected)
    write(root/'plan.json',dict(kind=KIND,source_manifest=str(manifest),source_manifest_sha256=sha(manifest),
        candidate=snapshot,source_sha256=frozen_sources,inputs_sha256=sha(root/'inputs.jsonl'),
        policy=policy,views_per_building=views,buildings=list(groups),scheduled_views=len(selected),seed=seed,
        registered_inputs=registered,selected_duplicate_pixels_skipped=deduplicated,
        selection='fixed_hash_order_per_building_unique_capture_ids_and_pixels_no_semantic_or_world_score_selection',
        local_model=read(source/'suite.json')['local_model'],worlds_per_view=1,
        full_panorama_opened=False,full_caption_used=False,GT_world_used=False,training_performed=False,
        cross_dataset=False,pretraining_contamination_audited=False,
        failure_policy='retain_every_scheduled_view_continue_other_views_and_buildings_no_success_resampling'))
    write(root/'manual_review.json',[dict(scene=s['id'],building=s['building'],scope=None,notes='',
          **{k:None for k in RATINGS}) for s in selected])
    for b in groups:
        p=root/'buildings'/b;p.mkdir(parents=True)
        write_rows(p/'inputs.jsonl',[s for s in selected if s['building']==b])
        observer.prepare(p/'observations',p/'inputs.jsonl')
    check(root);report(root,render=False)
    return dict(status='prepared_no_model_calls',root=str(root),buildings=list(groups),views_per_building=views,
                scheduled_views=len(selected))


def check(root):
    root=Path(root).resolve();config=read(root/'plan.json')
    if config['kind']!=KIND or sha(root/'inputs.jsonl')!=config['inputs_sha256']:
        raise ValueError('Plan/input manifest changed')
    for p,h in config['source_sha256'].items():
        if sha(p)!=h:raise ValueError('Frozen method/evaluation source changed: '+p)
    review.verify_frozen(config['candidate'])
    if sha(config['source_manifest'])!=config['source_manifest_sha256']:
        raise ValueError('Candidate metadata manifest changed')
    selected=rows(root/'inputs.jsonl');counts=Counter(s['building'] for s in selected)
    if len(selected)!=config['scheduled_views'] or dict(counts)!={b:config['views_per_building'] for b in config['buildings']}:
        raise ValueError('Every scheduled building/view must be retained')
    if len({s['id'] for s in selected})!=len(selected) or len({s['pixel_sha256'] for s in selected})!=len(selected):
        raise ValueError('Duplicate scheduled input')
    ids=set(config['registered_inputs']['ids']);seen=set(config['registered_inputs']['buildings'])
    for s in selected:
        if s['id'] in ids or config['policy']=='unseen' and s['building'] in seen:
            raise ValueError('Input violates frozen novelty policy')
        if sha(s['local_rgb'])!=s['local_sha256'] or evaluation.pixel_digest(s['local_rgb'])!=s['pixel_sha256']:
            raise ValueError('Frozen RGB changed: '+s['id'])
    for b in config['buildings']:
        p=root/'buildings'/b
        if rows(p/'inputs.jsonl')!=[s for s in selected if s['building']==b]:
            raise ValueError('Building input manifest changed')
        suite=observer.check_run(p/'observations')
        if suite['local_model']!=config['local_model'] or suite['seed']!=config['seed']:
            raise ValueError('Checkpoint/seed differs from frozen method')
        expected=[s for s in selected if s['building']==b]
        if len(suite['scenes'])!=len(expected):raise ValueError('Observation schedule shrank')
        for a,s in zip(suite['scenes'],expected):
            if a['id']!=s['id'] or a['hfov']!=s['hfov_degrees'] or a['image_sha256']!=s['local_sha256'] or a['split']!=s['split']:
                raise ValueError('Observation input differs from plan')
    return config,selected


def view_root(root,s):return Path(root)/'buildings'/s['building']/'views'/s['id']


def generate(root,building,backend=None):
    config,selected=check(root)
    if building not in config['buildings']:raise ValueError('Building not scheduled')
    obsroot=Path(root)/'buildings'/building/'observations';suite=observer.check_run(obsroot)
    bank={s['id']:s for s in suite['scenes']};client=backend;results=[]
    for s in [s for s in selected if s['building']==building]:
        work=view_root(root,s);work.mkdir(parents=True,exist_ok=True)
        status=dict(scene=s['id'],status='blocked_observation',world_exported=False,phase='observation')
        try:
            original,state=model.base.observations.observed_source(obsroot,bank[s['id']])
            source=work/'observation_source'
            if not (source/'suite.json').exists():
                if source.exists():raise ValueError('Interrupted observation copy retained; inspect before reuse: '+str(source))
                shutil.copytree(original,source/'scenes'/s['id']/'observation')
                write(source/'suite.json',dict(local_model=config['local_model'],scenes=[bank[s['id']]]))
            model.base.observations.observed_source(source,bank[s['id']])
            copied=source/'scenes'/s['id']/'observation'
            for f in original.rglob('*'):
                if f.is_file() and sha(f)!=sha(copied/f.relative_to(original)):
                    raise ValueError('Copied observation differs from this view: '+str(f))
            for module,name,upstream in ((model.v1,'initial',source),
                                         (model.horizontal,'horizontal',work/'initial'),
                                         (model,'current',work/'horizontal')):
                status['phase']=name;dest=work/name
                if not (dest/module.META).exists():
                    if dest.exists():raise ValueError('Interrupted stage preparation retained: '+str(dest))
                    module.prepare(dest,upstream)
                else:module.check(dest)
                summary=dest/'scenes'/s['id']/'completion/summary.json'
                if not summary.exists() and client is None:client=model.base.GreedyLocalJSON(config['local_model'])
                module.generate(dest,backend=client)
                sm=read(summary)
                if not sm.get('world_exported') or sm.get('backend_failed'):
                    raise ValueError('Stage incomplete; cached failure retained without resampling: '+json.dumps(sm,ensure_ascii=False))
            model.verify(work/'current/scenes'/s['id'])
            status.update(status='complete_needs_review',world_exported=True,phase='current')
        except Exception as exc:
            status.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
            if status['phase']!='observation':status['status']='incomplete_current_pipeline'
        write(work/'execution.json',status);results.append(status)
        print(json.dumps({k:v for k,v in status.items() if k!='traceback'},ensure_ascii=False),flush=True)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in results) else 'partial_or_failed',records=results)


def record_exit(root,building,phase,code):
    config=read(Path(root)/'plan.json')
    if building not in config['buildings'] or phase not in ('observer2d','observer3d','worlds'):
        raise ValueError('Unknown building/stage')
    p=Path(root)/'buildings'/building/'stage_exits.json';data=read(p) if p.exists() else {}
    data.setdefault('history',[]).append(dict(phase=phase,exit_code=code));data[phase]=code;write(p,data)


def diagnostics(state,n):
    objects=state['objects'];pairs=[]
    for i,a in enumerate(objects):
        for j,b in enumerate(objects[i+1:],i+1):
            if i<n and j<n:continue
            ca,cb=a['center_local_m']['value'],b['center_local_m']['value']
            sa,sb=a['size_aabb_local_m']['value'],b['size_aabb_local_m']['value']
            if all(v is not None for v in (ca,cb,sa,sb)) and max(abs(x-y) for x,y in zip(ca+sa,cb+sb))<1e-7:
                pairs.append([a['track_id'],b['track_id']])
    return dict(exact_complete_AABB_pairs=pairs,proxy_only_not_semantic_or_mesh_collision_verdict=True)


def report(root,render=True,renderer=None):
    root=Path(root).resolve();config,selected=check(root);manual=read(root/'manual_review.json')
    scores={x['scene']:x for x in manual}
    if len(manual)!=len(selected) or set(scores)!={x['id'] for x in selected}:
        raise ValueError('Manual review must retain all scheduled views')
    if any(x.get(k) not in (None,'pass','fail','uncertain') for x in manual for k in RATINGS):
        raise ValueError('Manual ratings need null/pass/fail/uncertain')
    renderer=renderer or model.flat.render_views;records=[];cards=defaultdict(list)
    for s in selected:
        work=view_root(root,s);scene=work/'current/scenes'/s['id'];summary=scene/'completion/summary.json'
        rec=dict(scene=s['id'],building=s['building'],world_exported=False,status='not_run',manual=scores[s['id']])
        if (work/'execution.json').exists():rec.update({k:v for k,v in read(work/'execution.json').items() if k not in ('traceback','world_exported')})
        visual=None
        if summary.exists():
            sm=model.verify(scene);model.check(work/'current')
            state=read(scene/'completion/world_01/G_full.json')
            rec.update(world_exported=True,status='backend_failed_valid_world_retained' if sm['backend_failed'] else 'complete_needs_review',
                       observed=sm['observed'],hidden=sm['new'],added=sm['added_objects'],backend_failed=sm['backend_failed'],
                       diagnostics=diagnostics(state,sm['observed']))
            if render:
                dest=root/'gallery'/s['building']/s['id']
                with Image.open(s['local_rgb']) as image:renderer(state,image,s['hfov_degrees'],dest)
                visual=quote(relpath(dest,root))
        obs=root/'buildings'/s['building']/'observations/scenes'/s['id']/'observation/qwen'
        rec['observation_status']={p:read(obs/p/'summary.json') if (obs/p/'summary.json').exists() else dict(status='not_run')
                                   for p in ('observer2d','observer3d')}
        records.append(rec);url=quote(relpath(Path(s['local_rgb']),root))
        body='<img loading="lazy" src="'+url+'" alt="输入局部RGB">'
        if visual:
            body='<a href="'+visual+'/index.html">完整当前状态与交互3D</a><div class="grid">'+body+''.join(
                '<a href="'+visual+'/'+name+'"><img loading="lazy" src="'+visual+'/'+name+'" alt="'+label+'"></a>'
                for name,label in [('layout_xz.png','状态平面图'),('scene_3d.png','3D状态'),('erp_overlay.png','2:1 ERP投影')])+'</div>'
            body+='<p><a href="'+visual+'/direction_projections.png">方向投影</a> · <a href="'+visual+'/scene_3d.html">交互3D</a></p>'
        cards[s['building']].append('<article id="'+s['id']+'"><h3>'+escape(s['id'])+'</h3>'+body+'<details><summary>运行状态与诊断</summary><pre>'+
             escape(json.dumps(rec,ensure_ascii=False,indent=2))+'</pre></details></article>')
    buildings=[]
    for b in config['buildings']:
        items=[r for r in records if r['building']==b];exported=[r for r in items if r['world_exported']]
        bpath=root/'buildings'/b/'stage_exits.json';exits=read(bpath) if bpath.exists() else {}
        buildings.append(dict(building=b,scheduled=len(items),exported=len(exported),
            complete=sum(r['world_exported'] and not r.get('backend_failed',False) for r in items),
            observed=sum(r.get('observed',0) for r in exported),hidden=sum(r.get('hidden',0) for r in exported),
            mean_hidden_among_exported=sum(r.get('hidden',0) for r in exported)/len(exported) if exported else None,
            manually_fully_reviewed=sum(all(r['manual'].get(k) is not None for k in RATINGS) for r in items),stage_exits=exits))
    result=dict(kind=KIND,scheduled=len(selected),buildings=buildings,final_worlds=sum(r['world_exported'] for r in records),
        complete=sum(r['world_exported'] and not r.get('backend_failed',False) for r in records),records=records,
        manual_quality_verified=False,semantic_pass_rate=None,one_world_per_independent_view=True,
        cross_building_scope='not registered in this project before planning' if config['policy']=='unseen' else 'new views; buildings may recur',
        cross_dataset=False,causal_effect_verified=False,method_changed=False)
    write(root/'results.json',result)
    style='<style>body{font:15px/1.6 system-ui;margin:24px}img{width:100%;max-width:600px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}article{border-top:1px solid #ccc;padding:14px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}</style>'
    header='<!doctype html><meta charset="utf-8"><title>当前版本：跨建筑验证</title>'+style+'<h1>当前版本：跨建筑独立单图补全</h1>'
    header+='<p>仅显示当前方法最终状态，无前置版本对照。同一建筑的视角分别推断，不互相提供观测。保留全部计划输入及失败；空观测合法。建筑新颖性仅相对本项目登记结果，不代表预训练数据审计或跨数据集。</p>'
    header+='<p>蓝色为观测，表内生成对象为橙色；标签为编号+类别。框相交与重框仅是复核线索。运行成功不等于语义通过，人工未评分不算通过；数量和方向没有配额。</p>'
    table='<table><tr><th>建筑</th><th>计划</th><th>最终导出</th><th>完整运行</th><th>隐藏均值（仅导出）</th><th>完整人工评分</th></tr>'
    for b in buildings:
        table+='<tr><td><a href="#'+b['building']+'">'+b['building']+'</a></td>'+''.join('<td>'+escape(str(b[k]))+'</td>' for k in ('scheduled','exported','complete','mean_hidden_among_exported','manually_fully_reviewed'))+'</tr>'
    text=header+table+'</table>'
    for b in config['buildings']:text+='<section id="'+b+'"><h2>'+b+'</h2>'+''.join(cards[b])+'</section>'
    (root/'index.html').write_text(text)
    return {k:v for k,v in result.items() if k not in ('records','buildings')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('plan','check','list-buildings','generate','record-exit','report','final-check'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--manifest',type=Path,default=MANIFEST);p.add_argument('--views',type=int,default=10)
    p.add_argument('--policy',choices=('unseen','all'),default='unseen');p.add_argument('--buildings')
    p.add_argument('--building');p.add_argument('--phase');p.add_argument('--exit-code',type=int)
    a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='plan':r=plan(root,a.manifest,a.source,a.views,a.policy,a.buildings.split(',') if a.buildings else None)
        elif a.action=='check':check(root);r=dict(status='frozen_plan_verified_no_model_calls')
        elif a.action=='list-buildings':
            for b in read(root/'plan.json')['buildings']:print(b)
            return 0
        elif a.action=='generate':
            if not a.building:p.error('generate requires --building')
            r=generate(root,a.building)
        elif a.action=='record-exit':
            if a.exit_code is None:p.error('record-exit requires --exit-code')
            record_exit(root,a.building,a.phase,a.exit_code);return 0
        else:r=report(root)
        print(json.dumps({k:v for k,v in r.items() if k!='records'},ensure_ascii=False),flush=True)
        if a.action=='final-check':return int(r['complete']!=r['scheduled'])
        return int(r.get('status')=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
