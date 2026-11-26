"""Before/after full-state and hidden-only views, with explicit added-instance ledger."""
from collections import Counter
from copy import deepcopy
from html import escape

from ..common import read,write
from . import joint_translation_world as joint
from . import functional_relation_world as horizontal


def report(root,suite,flat,base,initial,observed):
    result=flat.report(root);cards=[];review_path=root/'report/content_review.json'
    previous={r['scene']:r for r in read(review_path)['records']} if review_path.exists() else {};manual=[]
    for s in suite['scenes']:
        sid=s['id'];scene=root/'scenes'/sid;sm_path=scene/'completion/summary.json'
        if not sm_path.exists():continue
        sm=read(sm_path);before=initial(scene);after=read(scene/'completion/world_01/G_full.json');n=len(observed(scene)['objects'])
        display=[]
        for state in (before,after):
            d=deepcopy(state);d.update(objects=d['objects'][n:],scope='hidden',display_only=True);display.append(d)
        bounds=joint.focus_bounds(display);panels=[]
        for tag,d in zip(('before','after'),display):
            dest=root/'report/content_focus'/sid/tag
            horizontal.render_focus(d,bounds,dest,dict(s,input=scene/'observation/input.png'))
            url='content_focus/'+sid+'/'+tag+'/'
            panels.append('<section><h3>'+tag+'</h3><img loading="lazy" src="'+url+'plan.png"><a href="'+url+'scene_3d.html">交互3D</a><img loading="lazy" src="'+url+'scene_3d.png"></section>')
        audit=read(scene/'completion/addition_audit.json');lines=[]
        for r in audit:
            cid=r.get('category_id');status=r['outcome']
            lines.append('<tr>'+''.join('<td>'+escape(str(v if v is not None else ''))+'</td>' for v in
                (r['id'],r.get('name'),cid,r.get('contribution'),r.get('distinct_instance'),status,r.get('error')) )+'</tr>')
        ledger='<table><tr><th>ID</th><th>具体物体</th><th>类别ID</th><th>用途/内容贡献</th><th>独立实例说明</th><th>结果</th><th>原因</th></tr>'+''.join(lines)+'</table>'
        ratings=previous.get(sid,{})
        manual.append(dict(scene=sid,manual_content=ratings.get('manual_content'),manual_layout=ratings.get('manual_layout'),
            manual_visible_instance_duplication=ratings.get('manual_visible_instance_duplication'),**sm))
        cards.append('<article><h2>'+escape(sid)+'</h2><p>'+escape(str(sm))+'</p><a href="../scenes/'+sid+'/completion/addition_audit.json">逐对象导出/排除/待修复记录</a>'+ledger+'<div class="pair">'+''.join(panels)+'</div></article>')
    header=('<!doctype html><meta charset="utf-8"><title>功能内容补全对照</title><style>'
        'body{font:15px/1.6 system-ui;margin:24px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}img{width:100%}'
        'article{border-top:1px solid #ccc}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:5px}p{overflow-wrap:anywhere}</style>'
        '<h1>同一个世界的内容补充</h1><p><a href="comparison.html">完整世界、RGB、投影、3D、ERP对照</a></p>'
        '<p>左为上一版，右包含左侧全部原对象和本轮有效补充。此页仅不显示蓝色观测以便放大，实际G_full保留全部观测。'
        '两侧共享范围与原相机坐标；类别表内的原有和新补充对象均为橙色，标签为编号+类别数字与名称。'
        '内容贡献是模型选择理由，不是存在概率或隐藏真值证据。未放入世界的提案明确保留在表中；数量增加不自动算语义改善。</p>')
    (root/'report/content_focus.html').write_text(header+''.join(cards))
    write(review_path,dict(records=manual,manual_quality_verified=False,independent_validation=False))
    rows=result['records'];result.update(method='functional_contents_single_extension_v1',
        prior_hidden=sum(r.get('prior_hidden',0) for r in rows),added_objects=sum(r.get('added_objects',0) for r in rows),
        proposed_additions=sum(r.get('proposed_additions',0) for r in rows),excluded_additions=sum(r.get('excluded_additions',0) for r in rows),
        deferred_additions=sum(r.get('deferred_additions',0) for r in rows),
        extension_status_counts=dict(Counter(r.get('extension_status','not_run') for r in rows)),
        manual_quality_verified=False,one_world_only=True)
    if any(r.get('backend_failed') for r in rows):result['status']='partial_or_failed'
    write(root/'report/results.json',result)
    note=('<p><a href="content_focus.html">新增内容清单及隐藏对象同尺度放大对比</a>。本轮仅补充内容，原有观测和隐藏对象状态全部固定。'
          '不设对象数量和方向配额，不运行全局精确布局优化；相交是复核提示，导出不是语义或物理认证。</p>')
    for page in (root/'report/index.html',root/'report/comparison.html'):
        html=page.read_text().replace('一个功能计划，所有装配共存；','一个功能假设，原有对象与补充对象共存；')
        page.write_text(html.replace('<h1>',note+'<h1>',1))
    return result
