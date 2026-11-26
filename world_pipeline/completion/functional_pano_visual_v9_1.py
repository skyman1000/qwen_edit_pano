"""Inventory, real content delta, category evidence and numeric layout explanation."""
from ..common import read
from .functional_pano_visual_v7 import review_canvas
from .anchored_scm_visual_v1 import cell,table


def write_explanation(world,gallery):
    trace,state,audit=(read(world/name) for name in ('scm_trace.json','G_full.json','final_audit.json'))
    f,config=trace['values']['F'],trace['values']['C'];initial={o['id'] for o in trace['initial_configuration']['objects']}
    page='<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:7px}pre{white-space:pre-wrap}</style><h1>功能组织、隐藏实例与实际布局</h1><p><a href="index.html">返回可视化</a></p>'
    page+='<p>蓝色观测、橙色新增。ERP 是对象状态投影；原观测冻结，功能组织是补全假设。</p>'
    page+='<h2>图像依据与周围组织</h2><p>'+cell(f['scene_use'])+'</p>'
    page+=table(['原图线索','观测引用'],[[r['cue'],r['observed_ids']] for r in f['visual_basis']])
    page+='<p>'+cell(f['unseen_organization'])+'</p><h2>具体隐藏内容</h2>'
    bank={o['track_id']:o for o in state['objects']}
    page+=table(['ID','对象','功能','位置理由','来源','训练类别','实际中心','位置定义'],
        [[o['id'],o['name'],o['function'],o['placement_note'],'初始' if o['id'] in initial else '内容补充',
          bank[o['id']]['dataset_category_label'],bank[o['id']]['center_local_m']['value'],o['geometry']] for o in config['objects']])
    page+='<p>补充说明：'+cell(config['extension_assessment'])+'</p>'
    page+='<h2>实例区别与类别范围</h2><p>初稿中缺少区别的实例描述组：'+cell(trace['pre_identity_inventory']['ambiguous_instance_groups'])+'</p>'
    page+=table(['未编译对象','原因'],[[r['name'],r['decision']] for r in audit['excluded_objects']])
    page+='<h2>类别依据与数值诊断</h2><pre>'+cell(audit)+'</pre>'
    page+='<p>新增数为零、视域无相交或无关系违反均不代表补全质量通过。框重叠、框顶支撑与同底面仅为近似诊断，未认证地面、墙体、重力或真实接触。</p>'
    (gallery/'scm_explanation.html').write_text(page)
    index=gallery/'index.html';index.write_text(index.read_text()+'<p><a href="scm_explanation.html">功能、具体内容补充、类别与实际坐标</a></p>')
