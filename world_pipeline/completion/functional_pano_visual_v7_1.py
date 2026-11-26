"""CPU preview and explanations; original pixels and hypothesized plan are labeled separately."""
import math
from PIL import Image, ImageDraw, ImageFont

from ..common import read
from .anchored_scm_visual_v1 import cell, table


def review_canvas(image, state, n_observed, hfov):
    canvas = Image.new('RGB',(1440,760),'white'); draw = ImageDraw.Draw(canvas)
    try: font = ImageFont.truetype('DejaVuSans.ttf',14)
    except OSError: font = ImageFont.load_default()
    original = image.copy(); original.thumbnail((690,690))
    ox,oy = 10+(690-original.width)//2,45+(690-original.height)//2
    canvas.paste(original,(ox,oy))
    draw.text((12,12),'ORIGINAL RGB (blue labels = fixed observed identities)',fill='black',font=font)
    draw.text((725,12),'PROPOSED XZ BOX PLAN (not new visual evidence)',fill='black',font=font)
    objects = state['objects']; bounds = [[0.,0.]]
    for i,obj in enumerate(objects):
        c,s = obj['center_local_m']['value'],obj['size_aabb_local_m']['value']
        bounds.extend([[c[0]-s[0]/2,c[2]-s[2]/2],[c[0]+s[0]/2,c[2]+s[2]/2]])
        if i<n_observed:
            box = obj['bbox2d_visible_xyxy_norm']['value']
            if box:
                rect = (ox+box[0]*original.width,oy+box[1]*original.height,
                        ox+box[2]*original.width,oy+box[3]*original.height)
                draw.rectangle(rect,outline='#2474bc',width=2)
                draw.text((rect[0],rect[1]),obj['track_id'],fill='#12519a',font=font)
    xmin,xmax = min(p[0] for p in bounds)-.8,max(p[0] for p in bounds)+.8
    zmin,zmax = min(p[1] for p in bounds)-.8,max(p[1] for p in bounds)+.8
    scale = min(650/(xmax-xmin),630/(zmax-zmin))
    def project(x,z): return (745+(x-xmin)*scale,700-(z-zmin)*scale)
    camera = project(0,0)
    draw.ellipse((camera[0]-4,camera[1]-4,camera[0]+4,camera[1]+4),fill='black')
    draw.text(camera,'camera',fill='black',font=font)
    for angle in (-hfov/2,hfov/2):
        a = math.radians(angle); tip = project(1.2*math.sin(a),1.2*math.cos(a))
        draw.line((camera,tip),fill='#999999',width=2)
    for i,obj in enumerate(objects):
        c,s = obj['center_local_m']['value'],obj['size_aabb_local_m']['value']
        color = '#2474bc' if i<n_observed else '#d27510'
        p1,p2 = project(c[0]-s[0]/2,c[2]+s[2]/2),project(c[0]+s[0]/2,c[2]-s[2]/2)
        draw.rectangle((*p1,*p2),outline=color,width=2)
        draw.text(project(c[0],c[2]),obj['track_id'],fill=color,font=font)
    draw.text((725,725),'Metres; X right, Z forward/up in plan. Blue observed; orange proposed.',fill='black',font=font)
    return canvas


def write_explanation(world, gallery):
    trace,state,audit = (read(world/name) for name in ('scm_trace.json','G_full.json','final_audit.json'))
    f,config = trace['values']['F'],trace['values']['C']
    page = '<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:7px}pre{white-space:pre-wrap}</style><h1>功能机制、共享实例与实际布局</h1><p><a href="index.html">返回可视化</a></p>'
    page += '<p>一个条件补全世界；人工构建机制，尚未识别真实场景因果结构。ERP 为对象状态投影。</p><h2>原始证据与功能假设</h2>'
    page += '<p>'+cell(f['scene_use'])+'</p>'+table(['原始线索','观测引用'],[[r['cue'],r['observed_ids']] for r in f['visual_basis']])
    page += '<p>'+cell(f['unseen_organization'])+'</p>'+table(['活动','角色提示','关系意图','观测锚'],
        [[g['activity'],g['object_roles'],g['relation_intent'],g['observed_anchor_ids']] for g in f['unseen_organization']['activity_groups']])
    page += '<p>假设：'+cell(f['assumptions'])+'</p><p>可见遗漏：'+cell(f['visible_omissions'])+'</p><h2>完整组合与共享成员</h2>'
    page += table(['组合','活动','F 引用','实例与角色'],[[g['key'],g['activity'],g['function_ref'],g['members']] for g in config['groups']])
    page += '<p>'+cell(config['world_reason'])+'</p><p>实际布局复核：'+cell(config['review_notes'])+'</p>'
    bank = {o['track_id']:o for o in state['objects']}
    page += table(['新增实例','训练类别','子型','角色','最终中心','最终朝向'],
        [[o['id'],o['category_id'],o['description'],o['role'],bank[o['id']]['center_local_m']['value'],
          bank[o['id']]['orientation_yaw_camera_deg']['value']] for o in config['objects']])
    page += '<h2>同实例合并</h2><pre>'+cell(config['aliases'])+'</pre><h2>关系意图与实际测量</h2>'
    page += table(['关系','对象','目标','理由','实际残差','近似满足','源对象可移动'],
        [[r['type'],r['a'],r['b'],r['reason'],r['residual'],r['satisfied'],r['movable']] for r in audit['compiled_relations']])
    page += '<p>满足仅指当前代理几何。地面、重力、墙界和真实支撑面未经认证；框重叠不等于真实碰撞。</p><h2>程序检查</h2><pre>'+cell(audit)+'</pre>'
    (gallery/'scm_explanation.html').write_text(page)
    index = gallery/'index.html'
    index.write_text(index.read_text()+'<p><a href="scm_explanation.html">功能组合、共享实例与关系测量</a></p>')
