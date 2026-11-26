"""AABB plots and functional trace display without object-orientation fields."""
from html import escape
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from ..common import read, write, sha
from .assembly_presentation_visual import plan, label_rows, shared_bounds
from .functional_pano_io_v11 import digest


def preview(state,hfov,original,folder):
    folder.mkdir(exist_ok=True)
    target=folder/'layout_xz.png'
    plan(state,label_rows(state),shared_bounds([state]),hfov,target)
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    axes[0].imshow(original);axes[0].set_title('ORIGINAL RGB: visual evidence')
    with Image.open(target) as im:axes[1].imshow(im)
    axes[1].set_title('PREDICTED XZ: hypothesis, not evidence')
    for ax in axes:ax.axis('off')
    fig.tight_layout();image=folder/'review_input.png';fig.savefig(image,dpi=110);plt.close(fig)
    write(folder/'preview_binding.json',dict(state_sha256=digest(state),review_image_sha256=sha(image),
        object_geometry_modified=False,original_and_prediction_panels_labeled=True))
    with Image.open(image) as im:return im.convert('RGB').copy()


def write_explanation(world,gallery):
    trace=read(world/'scm_trace.json');audit=read(world/'final_audit.json')
    def block(value):return '<pre>'+escape(json.dumps(value,ensure_ascii=False,indent=2))+'</pre>'
    page='<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:24px}pre{white-space:pre-wrap}</style>'
    page+='<h1>功能组合 → 类别、位置、AABB 尺寸</h1><p><a href="index.html">返回世界状态</a></p>'
    page+='<p>不预测物体朝向。原图/O 是证据；新增对象和布局图是未验证假设。组合没有坐标变换。</p>'
    for title,data in [('原图功能溯因',trace['values']['F']),('实例组成与角色',audit['functional_memberships']),
        ('最终配置',trace['values']['C']),('编译后的一次复核',trace['compiled_world_review']),
        ('支撑关系与诊断',audit)]:page+='<h2>'+title+'</h2>'+block(data)
    page+='<p>观测对象保持不变；未确认房间边界、地面、重力或精确接触面。ERP 是状态投影，没有运行 RGB 全景生成。</p>'
    (gallery/'scm_explanation.html').write_text(page)
    index=gallery/'index.html';index.write_text(index.read_text()+'<p><a href="scm_explanation.html">功能组合与位置依据（无物体朝向）</a></p>')
