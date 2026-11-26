"""Deterministic CPU drawing from final predicted fields; no GT or image edits."""
import colorsys
import itertools
import math
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH,HEIGHT=2048,1024
SIGNS=np.array(list(itertools.product((-1.,1.),repeat=3)))
EDGES=[(i,j) for i,j in itertools.combinations(range(8),2) if (SIGNS[i]!=SIGNS[j]).sum()==1]
POLICY=dict(version='named_camera_AABB_ERP_v1',width=WIDTH,height=HEIGHT,font_size=42,
    name='full object description, else raw_category, else dataset label; no truncation',
    coordinates='camera x right, y image up, z forward; full AABB edge lengths',
    geometry='original centers/sizes unchanged; sampled box edges; split longitude seam',
    labels='wrapped names, white backing, greedy overlap avoidance, leader to projected center',
    colour='instance identity only, not material or category; no filled visibility masks',
    GT_used=False,completion_reason_used=False)


def value(obj,key):
    field=obj.get(key)
    if isinstance(field,dict):
        return field.get('value') if field.get('valid',True) else None
    return field


def project(points,width=WIDTH,height=HEIGHT):
    p=np.asarray(points,dtype=np.float64);x,y,z=p.T
    u=(.5+np.arctan2(x,z)/(2*np.pi))%1
    v=.5-np.arctan2(y,np.hypot(x,z))/np.pi
    return np.column_stack((u*width,np.clip(v*height,0,height-1)))


def named_objects(state,labels):
    if state.get('frame')!='local_view_x_right_y_image_up_z_forward_metres' or state.get('scene_gt_used') is not False:
        raise ValueError('Use predicted state in the supported Local camera frame; no scene GT')
    labels={row['id']:row for row in labels};objects=[]
    if len({o['track_id'] for o in state['objects']})!=len(state['objects']):raise ValueError('Duplicate object IDs')
    for obj in state['objects']:
        center,size=value(obj,'center_local_m'),value(obj,'size_aabb_local_m')
        if center is None or size is None:raise ValueError('Missing valid geometry: '+obj['track_id'])
        center,size=np.asarray(center,dtype=float),np.asarray(size,dtype=float)
        if center.shape!=(3,) or size.shape!=(3,) or not np.isfinite([center,size]).all() or (size<=0).any():
            raise ValueError('Invalid geometry: '+obj['track_id'])
        if np.linalg.norm(center)<1e-8:raise ValueError('Cannot locate a label for an object centered exactly at the camera')
        name=next((str(x).strip() for x in (obj.get('description'),obj.get('raw_category'),
            labels.get(obj['track_id'],{}).get('category')) if x and str(x).strip()),None)
        if name is None:raise ValueError('No name supplied for '+obj['track_id'])
        name=' '.join(name.split())
        code=labels.get(obj['track_id'],{}).get('code',str(len(objects)+1))
        objects.append(dict(id=obj['track_id'],name=name,text=code+' '+name,
            center_local_m=center.tolist(),size_aabb_local_m=size.tolist(),
            camera_inside_AABB=bool((np.abs(center)<=size/2).all())))
    if not objects:raise ValueError('Empty predicted object state')
    return objects


def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def label_position(anchor,size,placed,width,height):
    x,y=anchor;bw,bh=size;candidates=[]
    for radius in (0,60,120,200,320,480,680):
        for angle in np.linspace(0,2*np.pi,16,endpoint=False):
            cx=x+radius*math.cos(angle);cy=y+radius*math.sin(angle)
            left=min(max(4,cx-bw/2),width-bw-4);top=min(max(4,cy-bh/2),height-bh-4)
            box=(left,top,left+bw,top+bh)
            # Prefer moving a label to hiding another full name. Geometry never moves.
            cost=100*sum(overlap(box,b) for b in placed)+(left+bw/2-x)**2+(top+bh/2-y)**2
            candidates.append((cost,box))
    return min(candidates,key=lambda p:p[0])[1]


def seam_line(draw,a,b,colour,width,height,line_width=3):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if abs(a[0]-b[0])<=width/2:
        draw.line([tuple(a),tuple(b)],fill=colour,width=line_width);return
    # Route the leader across the left/right seam, never across the ERP middle.
    if a[0]>b[0]:a,b=b,a
    other=b.copy();other[0]-=width
    t=(0-a[0])/(other[0]-a[0]);cross=a[1]+t*(other[1]-a[1])
    draw.line([tuple(a),(0,cross)],fill=colour,width=line_width)
    draw.line([(width-1,cross),tuple(b)],fill=colour,width=line_width)


def draw_layout(objects):
    try:font=ImageFont.truetype('DejaVuSans-Bold.ttf',POLICY['font_size'])
    except OSError:raise ValueError('Need DejaVuSans-Bold.ttf to draw readable full object names')
    canvas=Image.new('RGB',(WIDTH,HEIGHT),'white');draw=ImageDraw.Draw(canvas)
    saved=[]
    for index,obj in enumerate(objects):
        rgb=colorsys.hsv_to_rgb((obj.get('colour_index',index)*.61803398875)%1,.8,.58)
        colour=tuple(round(255*c) for c in rgb);c=np.array(obj['center_local_m']);size=np.array(obj['size_aabb_local_m'])
        corners=c+SIGNS*size/2
        for i,j in EDGES:
            xyz=np.linspace(corners[i],corners[j],65);uv=project(xyz)
            for p,q,normp,normq in zip(uv[:-1],uv[1:],np.linalg.norm(xyz[:-1],axis=-1),np.linalg.norm(xyz[1:],axis=-1)):
                if normp>1e-8 and normq>1e-8 and abs(p[0]-q[0])<WIDTH/2:
                    draw.line([tuple(p),tuple(q)],fill=colour,width=3)
        text='\n'.join(textwrap.wrap(obj['text'],width=23,break_long_words=True,break_on_hyphens=False))
        box=draw.multiline_textbbox((0,0),text,font=font,spacing=4)
        bw,bh=box[2]-box[0]+16,box[3]-box[1]+16
        if bw>WIDTH-8 or bh>HEIGHT-8:raise ValueError('Object name exceeds label canvas; do not truncate')
        saved.append(dict(**obj,anchor=project([c])[0].tolist(),colour=list(colour),wrapped=text,
            text_bbox_offset=[box[0],box[1]],size=[bw,bh]))
    placed=[]
    for item in saved:
        box=label_position(item['anchor'],item['size'],placed,WIDTH,HEIGHT);placed.append(box)
        item['label_bbox']=list(box)
    # Leaders and opaque labels are drawn after all edges so names stay readable.
    for item in saved:
        box=item['label_bbox'];anchor=item['anchor'];colour=tuple(item['colour'])
        dest=[np.clip(anchor[0],box[0],box[2]),np.clip(anchor[1],box[1],box[3])]
        seam_line(draw,anchor,dest,colour,WIDTH,HEIGHT)
        draw.ellipse((anchor[0]-4,anchor[1]-4,anchor[0]+4,anchor[1]+4),fill=colour)
    for item in saved:
        box=item['label_bbox'];offset=item['text_bbox_offset']
        draw.rectangle(box,fill='white',outline=tuple(item['colour']),width=3)
        draw.multiline_text((box[0]+8-offset[0],box[1]+8-offset[1]),item['wrapped'],font=font,fill='black',spacing=4)
    overlaps=[dict(a=saved[i]['id'],b=saved[j]['id'],pixels=overlap(a,b))
        for i,a in enumerate(placed) for j,b in enumerate(placed) if i<j and overlap(a,b)>0]
    return canvas,dict(policy=POLICY,objects=saved,object_count=len(saved),labels_drawn=len(saved),
        label_overlaps=overlaps,geometry_changed=False,objects_removed=False,
        note='Proxy boxes and label leaders; no visibility, wall, gravity or physical correctness claim')
