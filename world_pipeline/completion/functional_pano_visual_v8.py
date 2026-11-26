"""One registry: observed references, new instances, executable object-local placement."""
from ..common import read
from .functional_pano_visual_v7 import review_canvas
from .anchored_scm_visual_v1 import cell,table


def write_explanation(world,gallery):
    trace,state,audit=(read(world/name) for name in ('scm_trace.json','G_full.json','final_audit.json'))
    f,config=trace['values']['F'],trace['values']['C']
    page='<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:7px}pre{white-space:pre-wrap}</style><h1>一个周围世界：功能、实例与实际位置</h1><p><a href="index.html">返回可视化</a></p>'
    page+='<p>观测蓝色，新增橙色；ERP 为状态投影。原观测冻结，功能是可相容假设，语义尚待评审。</p>'
    page+='<h2>原图依据与功能假设</h2><p>'+cell(f['scene_use'])+'</p>'
    page+=table(['可见线索','原观测引用'],[[r['cue'],r['observed_ids']] for r in f['visual_basis']])
    page+='<pre>'+cell(f['unseen_organization'])+'</pre><p>假设：'+cell(f['assumptions'])+'</p><p>可见遗漏：'+cell(f['visible_omissions'])+'</p>'
    page+='<h2>完整组织与实例共享</h2><p>'+cell(config['world_reason'])+'</p>'
    page+=table(['功能组','实例与角色'],[[g['key'],g['members']] for g in state['functional_compositions']])
    bank={o['track_id']:o for o in state['objects']}
    page+='<h2>新增内容与实际布局</h2>'+table(['实例','训练类别','子型','理由','角色','位置意图','实际中心','朝向'],
        [[o['id'],o['category_id'],o['description'],o['reason'],o['roles'],o['placement'],
          bank[o['id']]['center_local_m']['value'],bank[o['id']]['orientation_yaw_camera_deg']['value']] for o in config['objects']])
    page+='<p>复核：'+cell(config['review_notes'])+'</p><p>身份合并：'+cell(config['aliases'])+'</p>'
    page+='<h2>支撑与朝向测量</h2>'+table(['关系','对象','目标','实际残差','近似满足'],
        [[r['type'],r['a'],r['b'],r['residual'],r['satisfied']] for r in audit['compiled_relations']])
    page+='<h2>视域与布局诊断</h2><pre>'+cell(audit)+'</pre><p>自由物体的射线距离只保证粗框离开原视域，不代表已知墙界。支撑仅为 camera-Y 框顶近似；框重叠不直接等于碰撞。未移动观测，也未靠删物通过检查。</p>'
    (gallery/'scm_explanation.html').write_text(page)
    index=gallery/'index.html';index.write_text(index.read_text()+'<p><a href="scm_explanation.html">功能、共享实例、隐藏位置与支撑测量</a></p>')
