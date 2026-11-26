"""CPU gallery: unchanged polished GT, retained/dropped labels and box supports."""
import argparse
import colorsys
import html
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from . import data as d
from ..object_world.data import target_image
from ..native_layout.regional_attention import project_regions

REVIEW=d.ROOT/'research/audits/native_gt_region_fixed_2026-11-16/visualization'


def choose(rows):
    result=[]
    for split in ('train','val'):
        used=set()
        for names in ({'bed'},{'sofa','couch'},{'toilet'},{'chair'},{'tv','television','tv monitor'},{'sink'}):
            candidates=[r for r in rows if r['split']==split and r['scene_id'] not in used and
                any(o['name'] in names for o in r['control_objects'])]
            if not candidates: candidates=[r for r in rows if r['split']==split and r['scene_id'] not in used]
            row=candidates[0];used.add(row['scene_id']);result.append(row)
    return result


def colour(index):
    return np.array(colorsys.hsv_to_rgb((index*.61803398875)%1,.8,1.))*255


def overlay(rgb,instance,objects,alpha=.3):
    output=rgb.copy()
    for i,obj in enumerate(objects):
        mask=instance==int(obj['id'])
        output[mask]=(1-alpha)*rgb[mask]+alpha*colour(i)
    return Image.fromarray(output.astype('uint8'))


def crop_region(rgb,mask):
    yy,xx=np.where(mask)
    if not len(xx): return None
    cols=np.unique(xx);gaps=np.diff(np.r_[cols,cols[0]+mask.shape[1]])
    first=int(cols[(int(gaps.argmax())+1)%len(cols)])
    shifted=np.roll(mask,-first,axis=1);y,x=np.where(shifted)
    # Periodic crop includes context on both sides, including the ERP seam.
    margin=12;left=max(0,int(x.min())-margin);right=min(mask.shape[1],int(x.max())+margin+1)
    # Move seam away from the object to keep left and right context when possible.
    first=(first-margin)%mask.shape[1]
    shifted=np.roll(mask,-first,axis=1);y,x=np.where(shifted)
    top=max(0,int(y.min())-margin);bottom=min(mask.shape[0],int(y.max())+margin+1)
    right=min(mask.shape[1],int(x.max())+margin+1)
    return Image.fromarray(np.roll(rgb,-first,axis=1)[top:bottom,0:right])


def review(pack=d.PACK,output=REVIEW):
    _,rows=d.inputs(pack);rows=choose(rows);output.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('DejaVuSans.ttf',16);sections=[];overview=[];summaries=[]
    for row in rows:
        directory=output/row['id'];directory.mkdir(exist_ok=True)
        image=target_image(row).resize((1024,512),Image.Resampling.BICUBIC);image.save(directory/'GT.jpg')
        from qwen_edit_pano.paired_data import local_image
        local=local_image(row);local.thumbnail((512,512));local.save(directory/'Local.jpg')
        rgb=np.asarray(image).copy()
        with np.load(row['object_region_supervision']['path'],allow_pickle=False) as f:
            instance=f['instance'].copy();valid=f['object_loss_valid'].copy()
        kept=overlay(rgb,instance,row['control_objects']);kept.save(directory/'retained.jpg')
        dropped=overlay(rgb,instance,row['excluded_objects'],.5);dropped.save(directory/'excluded.jpg')
        support,_=project_regions(row['control_objects'],64,128,0,4)
        cards=[];stats=[]
        allobjects=[(o,True,i) for i,o in enumerate(row['control_objects'])]+[(o,False,None) for o in row['excluded_objects']]
        allobjects.sort(key=lambda x:-(instance==int(x[0]['id'])).sum())
        for obj,keep,index in allobjects:
            mask=instance==int(obj['id']);pixels=int(mask.sum());loss_pixels=int((mask&valid).sum())
            info=dict(**obj,retained=keep,projected_visible_pixels=pixels,loss_valid_pixels=loss_pixels)
            stats.append(info);name=obj['name'] or obj['raw_category'] or 'generic object'
            if pixels:
                crop=crop_region(rgb,mask);crop.thumbnail((384,256));crop.save(directory/('object_'+obj['id']+'.jpg'))
                link=f'{row["id"]}/object_{obj["id"]}.jpg'
                picture=f'<img src="{link}">'
            else: picture='<p>No visible proxy pixels in this ERP</p>'
            if keep:
                active=support[:,index].reshape(64,128).numpy().astype('uint8')*255
                active=Image.fromarray(active).resize(image.size,Image.Resampling.NEAREST)
                region=np.asarray(active)>0;proxy=rgb.copy()
                info['input_support_covers_visible_proxy_fraction']=float((region&mask).sum()/pixels) if pixels else None
                proxy[region]=.65*proxy[region]+.35*np.array([255,40,40])
                Image.fromarray(proxy).save(directory/('support_'+obj['id']+'.jpg'))
                picture+=f'<a href="{row["id"]}/support_{obj["id"]}.jpg">Input box projection</a>'
            label='RETAINED' if keep else 'EXCLUDED: '+obj['reason']
            cards.append(f'<article><b>{html.escape(obj["id"]+" "+name)}</b><p>{label}; visible proxy pixels={pixels}, loss-valid={loss_pixels}</p>{picture}</article>')
        d.atomic_json(directory/'OBJECTS.json',dict(id=row['id'],split=row['split'],prompt=row['prompt'],
            objects=stats,target_alignment=row['target_alignment'],target_RGB_filtered=False))
        coverage=[s['input_support_covers_visible_proxy_fraction'] for s in stats
            if s['retained'] and s['projected_visible_pixels']]
        summaries.append(dict(id=row['id'],split=row['split'],kept=len(row['control_objects']),excluded=len(row['excluded_objects']),
            zero_visible_kept=sum(s['retained'] and s['projected_visible_pixels']==0 for s in stats),
            mean_proxy_coverage=float(np.mean(coverage)),minimum_proxy_coverage=min(coverage),
            proxy_coverage_below_80_percent=sum(c<.8 for c in coverage)))
        prefix=row['id']+'/'
        sections.append(f'<section><h2>{row["split"]}: {row["id"]}</h2><p>{html.escape(row["prompt"])}</p>'
            +'<div class="panels">'+''.join(f'<figure><figcaption>{label}</figcaption><a href="{prefix+file}"><img src="{prefix+file}"></a></figure>'
                for label,file in [('Local','Local.jpg'),('Unchanged polished GT','GT.jpg'),('Retained instance overlay','retained.jpg'),('Excluded instance overlay','excluded.jpg')])
            +'</div><details><summary>Every instance: name, actual RGB crop and input support</summary><div class="cards">'+''.join(cards)+'</div></details></section>')
        sheet=Image.new('RGB',(1536,290),'white');draw=ImageDraw.Draw(sheet)
        draw.text((5,3),row['split']+' '+row['id']+' | Fixed expansion instruction',font=font,fill='black')
        for col,panel in enumerate((image,kept,dropped)):
            panel=panel.resize((512,256));sheet.paste(panel,(col*512,30))
        overview.append(sheet)
    combined=Image.new('RGB',(1536,290*len(overview)),'white')
    for i,panel in enumerate(overview):combined.paste(panel,(0,290*i))
    combined.save(output/'overview.jpg',quality=90)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Full GT pairing review</title>'
        '<style>body{font:16px sans-serif;margin:20px}.panels,.cards{display:flex;flex-wrap:wrap}figure{width:46%;margin:1%}figure img{width:100%}article{width:350px;padding:10px;border:1px solid #aaa}article img{max-width:100%;display:block}section{border-top:3px solid #555}</style>'
        '<h1>Local + full GT objects -> unchanged polished target</h1><p>Left-to-right overview: GT / retained / excluded. '
        'Colours identify proxy instances, not model inputs or generated objects. Excluding an ambiguous label never erases target RGB. '
        '3D scans and polished images can disagree; these overlays are not certified polished segmentations. '
        'Input supports are AABB angle regions, not visible object silhouettes. Zero-visible objects are explicitly listed.</p>'
        +''.join(sections))
    d.atomic_json(output/'SUMMARY.json',dict(samples=summaries,train=6,val=6,GPU=False,hashes_computed=False,
        warning='A visual review, not automatic certification of every annotation. No GT pixels removed.'))
    print(output/'index.html',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pack',type=Path,default=d.PACK);p.add_argument('--output',type=Path,default=REVIEW)
    a=p.parse_args();review(a.pack,a.output)
