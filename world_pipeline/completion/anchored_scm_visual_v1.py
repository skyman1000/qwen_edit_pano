"""Read-only explanation of the actual SCM trace and measured rule residuals."""
from html import escape
import json
import math

import numpy as np

from ..common import read


def cell(value):
    return escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))


def table(headers, rows):
    return '<table><tr>'+''.join('<th>'+cell(h)+'</th>' for h in headers)+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+cell(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'


def relation_svg(state, checks):
    objects = {o['track_id']: o for o in state['objects']}
    if not objects:
        return '<p>没有对象。</p>'
    centers = np.array([o['center_local_m']['value'] for o in objects.values()])
    sizes = np.array([o['size_aabb_local_m']['value'] for o in objects.values()])
    lo = np.minimum(np.min(centers-sizes/2, axis=0), 0.)-.8
    hi = np.maximum(np.max(centers+sizes/2, axis=0), 0.)+.8
    scale = min(1000/(hi[0]-lo[0]), 640/(hi[2]-lo[2]))

    def xy(center):
        return 40+(center[0]-lo[0])*scale, 700-(center[2]-lo[2])*scale

    svg = ['<svg viewBox="0 0 1120 760" xmlns="http://www.w3.org/2000/svg">',
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#267445"/></marker></defs>']
    for check in checks:
        r = check['relation']; a, b = (xy(objects[i]['center_local_m']['value']) for i in (r['a'],r['b']))
        color = '#267445' if check['passed'] else '#bd2c32'
        svg.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{color}" stroke-dasharray="6 4"/>')
        svg.append(f'<text x="{(a[0]+b[0])/2+3}" y="{(a[1]+b[1])/2-3}" fill="{color}" font-size="11">{cell(r["type"])}</text>')
    for oid, obj in objects.items():
        center = obj['center_local_m']['value']; size = obj['size_aabb_local_m']['value']; x, y = xy(center)
        color = '#287db5' if obj['local_evidence'] == 'visible' else '#e88c13'
        svg.append(f'<rect x="{x-size[0]*scale/2}" y="{y-size[2]*scale/2}" width="{size[0]*scale}" height="{size[2]*scale}" fill="{color}" fill-opacity=".15" stroke="{color}"/>')
        svg.append(f'<text x="{x+3}" y="{y-4}" font-size="11" fill="{color}">{cell(oid)}</text>')
        yaw = obj.get('orientation_yaw_camera_deg', {}).get('value')
        if obj['local_evidence'] == 'unobserved' and yaw is not None:
            theta = math.radians(yaw); length = max(18., min(55., max(size[0],size[2])*scale/2))
            svg.append(f'<line x1="{x}" y1="{y}" x2="{x+length*math.sin(theta)}" y2="{y-length*math.cos(theta)}" stroke="#267445" stroke-width="2" marker-end="url(#arrow)"/>')
    x, y = xy([0.,0.,0.])
    svg.append(f'<circle cx="{x}" cy="{y}" r="5"/><text x="{x+8}" y="{y}">camera; +Z ↑, +X →</text></svg>')
    return ''.join(svg)


def write_explanation(state, dest, gallery):
    trace = read(dest/'scm_trace.json'); audit = read(dest/'final_audit.json')
    functional = trace['values']['F']; inventory = trace['values']['V']; evidence = trace['values']['E']
    page = '<!doctype html><meta charset="utf-8"><title>CauPano SCM trace</title><style>body{font:16px/1.6 system-ui;margin:24px;color:#17263d}table{border-collapse:collapse;width:100%;margin:18px 0}td,th{border:1px solid #ccd;padding:8px;text-align:left;vertical-align:top}svg{width:100%;border:1px solid #ccd}pre{white-space:pre-wrap}</style>'
    page += '<h1>功能依据 → 实例 → 关系 → 坐标</h1><p><a href="index.html">返回世界状态图</a>。视觉线索是模型解释，三维观测是估计值；隐藏对象都是假设。</p>'
    page += '<h2>功能假设</h2><p>'+cell(functional['scene_use'])+'</p><pre>'+cell(functional['assumptions'])+'</pre>'
    page += table(['原始线索 ID','局部图像解释','观测实例','图像区域'],
                  [[r['id'],r['claim'],r['observed_ids'],r['bbox_xyxy_norm']] for r in evidence['cues']])
    page += '<p>图像局限：'+cell(evidence['limitations'])+'</p>'
    bindings = {g['id']:g['fulfillments'] for g in inventory['groups']}
    for group in functional['groups']:
        page += '<h3>'+cell(group['id'])+'：'+cell(group['activity'])+'</h3><p>证据 '+cell(group['evidence_refs'])+'；假设 '+cell(group['assumptions'])+'</p>'
        byrole = {r['role_id']:r for r in bindings[group['id']]}
        page += table(['角色','作用','需要程度','满足角色的实例','未满足原因'], [[r['id'],r['purpose'],r['necessity'],
            byrole[r['id']]['instance_ids'],byrole[r['id']]['unmet_reason']] for r in group['roles']])
    page += '<h2>XZ 关系与假设朝向</h2><p>绿箭头是新增对象 local +Z 假设朝向，虚线是关系；绿色通过、红色未满足。Y 支撑请查下表，不能从俯视重叠判断碰撞。</p>'
    page += relation_svg(state, audit['relation_checks'])
    page += table(['新增实例','具体名称','数据集类别 ID','功能组','尺寸 W/H/D','为何是独立实例'],
        [[o['id'],o['name'],o['category_id'],o['group_id'],o['size_m'],o['distinct_reason']] for o in inventory['objects']])
    page += '<h2>最终坐标上的逐关系检查</h2>'
    page += '<p>功能结构中尚未满足的 essential 角色：'+cell(audit.get('unmet_essential_roles', []))+'</p>'
    page += table(['关系','a → b','功能理由','是否满足','超出容差的量','单位'],
        [[r['relation']['type'],r['relation']['a']+' → '+r['relation']['b'],r['relation']['reason'],r['passed'],r['violation'],r['unit']]
         for r in audit['relation_checks']])
    page += '<p>on_top 只检查 camera-Y 框接触和 XZ 足迹，不认证真实支撑面。没有声明支撑的物体不自动判为悬空。框重叠候选 '+cell(audit['geometry']['overlap_candidates'])+'</p>'
    page += '<h2>机制与干预来源</h2>'+table(['节点','父节点','来源','输出摘要哈希'],
        [[r['node'],r['parents'],r['origin'],r['output_sha256']] for r in trace['records']])
    (gallery/'scm_explanation.html').write_text(page)
