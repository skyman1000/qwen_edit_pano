"""Read-only saved-world review and fixed-method new-view validation planning.

No generated state, prompt, probability, class mapping or placement is changed.
Numerical/text-reference diagnostics are evidence for review, not semantic verdicts.
"""
import argparse
from collections import Counter
from copy import deepcopy
from html import escape
import json
import math
from os.path import relpath
from pathlib import Path
import re
import sys
from urllib.parse import quote

from ..common import ROOT,read,write,sha,new_output
from . import content_completion_world as model
from . import evaluate_placement_world as evaluation

SOURCE=ROOT/'qwen_edit_pano/outputs/world_contents_20261109_214026_eRALcj'
SCRIPT=ROOT/'qwen_edit_pano/scripts/validate_world_contents10.sh'
RATINGS=('content_compatibility','distinct_instances','coarse_spatial_consistency','scale_plausibility','overall')


def entry_sources():
    return {str(p):sha(p) for p in (Path(__file__).resolve(),SCRIPT)}


def noun(value):return ' '.join(re.findall(r'[a-z0-9]+',str(value or '').casefold()))


def box_evidence(a,b):
    ca,cb=a['center_local_m']['value'],b['center_local_m']['value']
    sa,sb=a['size_aabb_local_m']['value'],b['size_aabb_local_m']['value']
    if any(v is None for v in (ca,cb,sa,sb)):return None
    overlap=[max(0.,min(ca[i]+sa[i]/2,cb[i]+sb[i]/2)-max(ca[i]-sa[i]/2,cb[i]-sb[i]/2)) for i in range(3)]
    gaps=[max(0.,abs(ca[i]-cb[i])-(sa[i]+sb[i])/2) for i in range(3)]
    return dict(centre_distance_m=math.dist(ca,cb),aabb_minimum_gap_m=math.sqrt(sum(x*x for x in gaps)),
        aabb_overlap_volume_m3=math.prod(overlap),camera_Y_bottom_a_minus_top_b_m=ca[1]-sa[1]/2-cb[1]-sb[1]/2,
        proxy_only_not_gravity_support_or_mesh_collision=True)


def freeze(source):
    source=Path(source).resolve();suite=model.check(source);bindings={}
    for s in suite['scenes']:
        p=source/'scenes'/s['id'];model.verify(p)
        for f in model.output_files(p)+[p/'completion/content_export_binding.json',p/'initial/F.json',p/'initial/G_full.json']:
            bindings[str(f)]=sha(f)
    for f in (source/model.META,source/'suite.json'):bindings[str(f)]=sha(f)
    return dict(source=str(source),source_files=bindings,method_files=model.sources(),
        entry_files=entry_sources(),worlds_per_view=1,training_performed=False,
        snapshot_scope='source/code hashes; no model weights copied or exhaustively hashed')


def verify_frozen(snapshot):
    for key in ('source_files','method_files','entry_files'):
        for name,digest in snapshot[key].items():
            if sha(Path(name))!=digest:raise ValueError('Frozen candidate/evaluation changed: '+name)
    model.check(Path(snapshot['source']))


def audit(root,source=SOURCE):
    snapshot=freeze(source);source=Path(snapshot['source']);suite=read(source/'suite.json');rows=[];name_frequency=Counter();cards=[]
    for index,s in enumerate(suite['scenes'],1):
        p=source/'scenes'/s['id'];summary=model.verify(p);before=model.initial(p);obs=model.observed(p)
        final=read(p/'completion/world_01/G_full.json');ledger=read(p/'completion/addition_audit.json')
        prior=before['objects'][len(obs['objects']):];prior_names=Counter(noun(o.get('description')) for o in prior)
        proposed_names=[noun(r.get('name')) for r in ledger if r.get('name')]
        reuse=sum(bool(prior_names[n]) for n in proposed_names);items=[]
        for record in ledger:
            item=deepcopy(record);obj=record.get('exported_object');matches=[];claims=[]
            if obj:
                name_frequency[noun(obj.get('description'))]+=1
                for b in final['objects']:
                    if b['track_id']==obj['track_id']:continue
                    name=noun(b.get('description') or b.get('raw_category'))
                    if not name:continue
                    if b['track_id'] in {o['track_id'] for o in prior} and name==noun(obj.get('description')):
                        matches.append(dict(id=b['track_id'],name=name,evidence=box_evidence(obj,b)))
                    text=noun((record.get('contribution') or '')+' '+(record.get('distinct_instance') or ''))
                    if re.search(r'\b(?:on|on top of) (?:the )?'+re.escape(name)+r'\b',text):
                        claims.append(dict(id=b['track_id'],name=name,evidence=box_evidence(obj,b),
                            reference_grounding='heuristic_text_match_may_be_ambiguous'))
            item.update(same_named_prior_instances=matches,text_on_reference_candidates=claims)
            items.append(item)
        row=dict(index=index,scene=s['id'],summary=summary,F=read(p/'initial/F.json'),
            prior_overlap_candidates=read(p/'initial/summary.json').get('overlap_candidates'),
            proposed_name_reuse_count=reuse,proposed_named_count=len(proposed_names),
            name_reuse_is_not_duplicate_instance_verdict=True,items=items)
        rows.append(row)
    result=dict(source=str(source),no_model_calls=True,scenes=len(rows),
        observed=sum(r['summary']['observed'] for r in rows),prior_hidden=sum(r['summary']['prior_hidden'] for r in rows),
        final_hidden=sum(r['summary']['new'] for r in rows),added=sum(r['summary']['added_objects'] for r in rows),
        proposed=sum(r['summary']['proposed_additions'] for r in rows),excluded=sum(r['summary']['excluded_additions'] for r in rows),
        deferred=sum(r['summary']['deferred_additions'] for r in rows),
        before_aabb_pairs=sum(r['prior_overlap_candidates'] or 0 for r in rows),after_aabb_pairs=sum(r['summary']['overlap_candidates'] for r in rows),
        final_hidden_range=[min(r['summary']['new'] for r in rows),max(r['summary']['new'] for r in rows)],
        added_name_frequency=dict(name_frequency.most_common()),human_quality_pass_rate=None,records=rows)
    root=new_output(root);write(root/'frozen_candidate.json',snapshot);write(root/'analysis.json',result)
    source_url=quote(relpath(source,root))
    for row in rows:
        sid=row['scene'];parts=[]
        for r in row['items']:
            obj=r.get('exported_object');numbers=dict(center=obj['center_local_m']['value'],full_size=obj['intrinsic_size_m']['value']) if obj else None
            parts.append('<tr>'+''.join('<td>'+escape(json.dumps(x,ensure_ascii=False))+'</td>' for x in
                (r['id'],r.get('name'),r['outcome'],r.get('category_id'),r.get('contribution'),r.get('distinct_instance'),numbers,
                 r['same_named_prior_instances'],r['text_on_reference_candidates'],r.get('error')) )+'</tr>')
        base=source_url+'/report/content_focus/'+sid+'/'
        cards.append('<article><h2>'+str(row['index'])+' '+escape(sid)+'</h2><p>'+escape(json.dumps(row['F'],ensure_ascii=False))+'</p>'
            '<p>'+escape(json.dumps(row['summary'],ensure_ascii=False))+'</p><a href="'+source_url+'/report/content_focus.html">完整原始对照</a>'
            '<div class="pair">'+''.join('<section><h3>'+tag+'</h3><a href="'+base+tag+'/scene_3d.html"><img loading="lazy" src="'+base+tag+'/scene_3d.png"></a></section>' for tag in ('before','after'))+'</div>'
            '<div style="overflow:auto"><table><tr>'+''.join('<th>'+v+'</th>' for v in ('ID','物体','结果','类别','用途','实例说明','坐标与尺寸','同名旧实例证据','文字on关系候选与框证据','错误'))+'</tr>'+''.join(parts)+'</table></div></article>')
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>内容扩充结果复核</title>'
        '<style>body{font:15px/1.6 system-ui;margin:24px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:5px;min-width:120px}article{border-top:1px solid #ccc}</style>'
        '<h1>同一输出的只读复核</h1><p>没有新推断或状态修改。同名不等于同一个实例；文字引用是启发式候选，可能有歧义。'
        '框距离和相交是数值证据，不是真实支撑/网格碰撞判断，Camera Y也未认证为重力。不能以这些指标自动给语义通过率。</p>'
        '<p>'+escape(json.dumps({k:v for k,v in result.items() if k not in ('records','added_name_frequency')},ensure_ascii=False))+'</p>'+''.join(cards))
    return {k:v for k,v in result.items() if k not in ('records','added_name_frequency')}


def plan(root,source=SOURCE,count=10):
    snapshot=freeze(source);root=new_output(root)
    r=evaluation.create_plan(root/'plan',count=count)
    write(root/'validation.json',dict(kind='fixed_content_pipeline_new_views_v1',candidate=snapshot,
        plan_sha256=sha(root/'plan/plan.json'),stages=['v1','E1b','one_content_extension'],
        failure_policy='stop_and_keep_all_scheduled_inputs_no_silent_substitution',worlds_per_view=1))
    selected=evaluation.rows(root/'plan/inputs.jsonl')
    write(root/'manual_review.json',[dict(scene=s['id'],scope=None,notes='',**{k:None for k in RATINGS}) for s in selected])
    evaluation_report(root)
    return dict(r,root=str(root),status='new_view_plan_prepared_no_model_calls')


def check_plan(root):
    config=read(root/'validation.json');verify_frozen(config['candidate'])
    if sha(root/'plan/plan.json')!=config['plan_sha256']:raise ValueError('New-view plan changed')
    _,selected=evaluation.check_plan(root/'plan')
    return config,selected


def evaluation_report(root):
    config,selected=check_plan(root);manual=read(root/'manual_review.json');bank={r['scene']:r for r in manual}
    if len(manual)!=len(selected) or set(bank)!={s['id'] for s in selected}:raise ValueError('Review must retain all scheduled inputs')
    if any(r.get(k) not in (None,'pass','fail','uncertain') for r in manual for k in RATINGS):raise ValueError('Ratings need null/pass/fail/uncertain')
    records=[];cards=[]
    for s in selected:
        sid=s['id'];stages={}
        for tag,folder in (('v1','baseline/worlds'),('E1b','horizontal'),('contents','contents')):
            p=root/folder/'scenes'/sid/'completion/summary.json'
            if p.exists():
                q=read(p)
                if tag=='contents':model.verify(p.parents[1])
                elif tag=='E1b':model.horizontal.verify(p.parents[1])
                stages[tag]=q
            else:stages[tag]=dict(status='not_exported_or_not_run',world_exported=False)
        records.append(dict(scene=sid,stages=stages,manual=bank[sid]))
        cards.append('<article><h2>'+escape(sid)+'</h2><img style="max-width:400px" src="'+quote(relpath(Path(s['local_rgb']),root))+'"><pre>'+escape(json.dumps(records[-1],ensure_ascii=False,indent=2))+'</pre></article>')
    result=dict(scheduled=len(selected),final_worlds=sum(r['stages']['contents'].get('world_exported',False) for r in records),
        final_backend_failures=sum(r['stages']['contents'].get('backend_failed',False) for r in records),
        manual_fully_reviewed=sum(all(r['manual'].get(k) is not None for k in RATINGS) for r in records),
        records=records,manual_quality_verified=False,independent_validation_scope='new views excluded by registered IDs/pixels; buildings may recur')
    write(root/'results.json',result)
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>冻结方法的新10图验证</h1>'
        '<p>保留全部计划输入及失败。每阶段继承同一个世界，各图仅一份最终状态。人工评分未填不算通过；允许标为室外/范围不确定，不事后替换输入。</p>'
        '<p><a href="baseline/index.html">观测与v1报告</a> · <a href="horizontal/index.html">水平阶段对照</a> · '
        '<a href="contents/index.html">完整内容补充对照</a> · <a href="contents/report/content_focus.html">隐藏对象放大</a></p>'+''.join(cards))
    return {k:v for k,v in result.items() if k!='records'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('audit','plan','check-plan','evaluation-report','final-check'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--count',type=int,default=10)
    a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='audit':r=audit(root,a.source)
        elif a.action=='plan':r=plan(root,a.source,a.count)
        elif a.action=='check-plan':check_plan(root);r=dict(status='fixed_plan_verified_no_model_calls')
        else:r=evaluation_report(root)
        print(json.dumps(r,ensure_ascii=False),flush=True)
        if a.action=='final-check':return int(r['final_worlds']!=r['scheduled'] or r['final_backend_failures']>0)
        return 0
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
