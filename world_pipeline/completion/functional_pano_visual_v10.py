"""A real compiled XZ preview for review, and read-only final explanations."""
from html import escape
import json

from PIL import Image, ImageDraw, ImageOps

from ..common import read, sha, write
from .anchored_scm_contracts_v1 import digest
from .assembly_presentation_visual import label_rows, plan, shared_bounds


def review_image(state, original, hfov, folder):
    folder.mkdir(parents=True, exist_ok=True)
    binding = dict(state_sha256=digest(state), original_rgb_sha256=digest(original.tobytes().hex()), hfov=hfov)
    marker = folder/'preview_binding.json'; path = folder/'review_image.png'
    if marker.exists():
        saved = read(marker)
        if saved['inputs'] != binding or saved['image_sha256'] != sha(path):
            raise ValueError('Compiled preview or its bound inputs changed')
        with Image.open(path) as im: return im.convert('RGB').copy()
    layout = folder/'layout_xz.png'
    plan(state, label_rows(state), shared_bounds([state]), hfov, layout)
    canvas = Image.new('RGB', (1536, 800), 'white'); draw = ImageDraw.Draw(canvas)
    draw.text((16,10), 'LEFT: original local RGB (visual evidence)', fill='black')
    draw.text((780,10), 'RIGHT: compiled XZ state (hypothesis, NOT evidence)', fill='black')
    left = ImageOps.contain(original.convert('RGB'), (744,750))
    canvas.paste(left, (12+(744-left.width)//2,40+(750-left.height)//2))
    with Image.open(layout) as im: right = ImageOps.contain(im.convert('RGB'), (756,750))
    canvas.paste(right, (768+(756-right.width)//2,40+(750-right.height)//2))
    canvas.save(path); write(marker,dict(inputs=binding,image_sha256=sha(path)))
    return canvas


def write_explanation(world, gallery):
    trace = read(world/'scm_trace.json'); audit = read(world/'final_audit.json')
    state = read(world/'G_full.json'); f = trace['values']['F']
    def block(value): return '<pre>'+escape(json.dumps(value,ensure_ascii=False,indent=2))+'</pre>'
    page = '<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;margin:24px}pre{white-space:pre-wrap}</style>'
    page += '<h1>功能组织、实例组合与实际布局</h1><p><a href="index.html">返回世界状态</a></p>'
    page += '<p>原观测为蓝色，新增假设为橙色。功能假设来自原图；新增物体和布局图不作为视觉证据。ERP 是状态投影。</p>'
    page += '<h2>原始证据与功能假设 F</h2>'+block(f)
    page += '<h2>完整组合及具体实例角色</h2>'+block(audit['functional_memberships'])
    page += '<h2>实际执行的空间关系与数值残差</h2>'+block(audit['compiled_relations'])
    page += '<h2>编译后的一次内容与布局复核</h2>'+block(trace['compiled_world_review'])
    page += '<h2>复核前后的实际诊断</h2>'+block(dict(before=trace['initial_diagnostics'],after=dict(
        unresolved_relations=audit['unresolved_relations'],coincident_centers=audit['coincident_centers'],
        geometry_advisory=audit['geometry_advisory'])))
    page += '<h2>最终对象与坐标</h2>'+block([dict(id=o['track_id'],description=o.get('description'),
        category_id=o['category_id']['value'],center_m=o['center_local_m']['value'],size_m=o['size_aabb_local_m']['value']) for o in state['objects']])
    page += '<p>相机坐标和观测对象冻结。支撑仅为 camera-Y 粗框顶面近似；地面、重力、墙界及真实物理有效性未认证。未解决问题如实保留，不以删物取得通过。</p>'
    (gallery/'scm_explanation.html').write_text(page)
    index = gallery/'index.html'
    index.write_text(index.read_text()+'<p><a href="scm_explanation.html">功能组合、实例引用与关系残差</a></p>')
