"""State-only layout feedback; the original photograph is evidence only in F."""
from html import escape
import json

from PIL import Image

from ..common import read, sha, write
from .assembly_presentation_visual import plan, label_rows, shared_bounds
from .functional_pano_io_v11 import digest


def preview(state,hfov,folder):
    folder.mkdir(parents=True,exist_ok=True);p=folder/'layout_xz.png';marker=folder/'preview_binding.json'
    binding=dict(state_sha256=digest(state),hfov=hfov)
    if marker.exists():
        m=read(marker)
        if m['inputs']!=binding or m['image_sha256']!=sha(p):raise ValueError('Compiled preview changed')
    else:
        plan(state,label_rows(state),shared_bounds([state]),hfov,p)
        write(marker,dict(inputs=binding,image_sha256=sha(p)))
    with Image.open(p) as im:return im.convert('RGB').copy()


def write_explanation(world,gallery):
    trace=read(world/'scm_trace.json');audit=read(world/'final_audit.json')
    def block(v):return '<pre>'+escape(json.dumps(v,ensure_ascii=False,indent=2))+'</pre>'
    page='<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;margin:24px}pre{white-space:pre-wrap}</style><h1>功能组织、隐藏配置与相机坐标布局</h1><a href="index.html">返回</a>'
    page+='<p>F 从原局部 RGB/O 溯因；C 只读取 F 和固定 O 的文本状态，推断周围隐藏世界。组合不再引入位置变换。主实例用真实方位/距离，桌上与旁边关系由程序执行。</p>'
    page+='<h2>原始证据与功能假设</h2>'+block(trace['values']['F'])
    page+='<h2>完整功能组合的实例引用</h2>'+block(audit['functional_memberships'])
    page+='<h2>最终隐藏实例与位置程序</h2>'+block(trace['values']['C'])
    page+='<h2>一次编译后复核</h2>'+block(trace['compiled_world_review'])
    page+='<h2>实际空间关系与局部支撑放置</h2>'+block(audit['compiled_relations'])+block(audit['support_packing'])
    page+='<h2>仍需人工判断的问题</h2>'+block(dict(unresolved_relations=audit['unresolved_relations'],
        coincident_centers=audit['coincident_centers'],geometry_advisory=audit['geometry_advisory']))
    page+='<p>没有修改观测、估计完整房间边界或认证地面/重力。框是粗略代理，几何检测不删除对象。ERP 是状态投影，没有生成隐藏区域 RGB。语义和真实因果结构未获证明。</p>'
    (gallery/'scm_explanation.html').write_text(page)
    index=gallery/'index.html';index.write_text(index.read_text()+'<p><a href="scm_explanation.html">功能、实例与布局计算依据</a></p>')
