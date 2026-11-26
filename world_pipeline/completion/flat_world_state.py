"""Fixed local observations -> one plausible flat panoramic object state.

Generate scene-use context, object names, categories, sizes and joint poses.
No roles, anchors, contents, dependencies, installations or room reconstruction.
"""
import argparse
from copy import deepcopy
import hashlib
from html import escape
import json
from pathlib import Path
import re
import shutil
import sys
import traceback
from unittest.mock import patch

from PIL import Image

from ..common import ROOT,read,write,sha,field,validate_graph
from . import functional_single_world as base
from .assembly_taxonomy import review as noun_review
from . import flat_world_geometry as geometry

KIND='scene_use_conditioned_flat_world_state_v1'
META='flat_world_run.json'
ORIGINAL_RENDER=base.render_labels


def sources():return {str(p):sha(p) for p in (Path(__file__).resolve(),Path(geometry.__file__).resolve(),ROOT/'qwen_edit_pano/scripts/complete_world_state.sh')}


def prepare(root,source,compare=None):
    root=Path(root).resolve();r=base.prepare(root,source);baseline_files={}
    if compare is not None:
        compare=Path(compare).resolve();old={s['id']:s for s in read(compare/'suite.json')['scenes']}
        for s in read(root/'suite.json')['scenes']:
            if s['id'] not in old or old[s['id']]['hfov']!=s['hfov']:raise ValueError('Baseline scene/camera differs')
            for rel in ('observation/input.png','observation/qwen/observer3d/G_obs.json'):
                if sha(compare/'scenes'/s['id']/rel)!=sha(root/'scenes'/s['id']/rel):raise ValueError('Baseline observations differ')
            for p in (compare/'scenes'/s['id']/'completion').rglob('*.json'):
                if p.name in ('summary.json','G_full.json','G_diagnostic.json'):baseline_files[str(p)]=sha(p)
    write(root/META,dict(kind=KIND,source_sha256=sources(),comparison=str(compare) if compare else None,baseline_files=baseline_files,
        worlds_per_scene=1,dependencies_predicted=False,architecture_predicted=False,input_mode='fixed_observed_state_text_only'))
    write(root/'model_structure.json',dict(edges=[['observed_state','scene_use_hypothesis'],['observed_state/scene_use','hidden_object_inventory'],
        ['object_types','dataset_categories_and_sizes'],['observed_state/inventory/sizes/scene_use','joint_object_poses'],
        ['observed_state/object_attributes','one_full_object_state']],causal_structure_identified=False,probabilities_estimated=False,
        world_sampling_used=False,dependencies_predicted=False,architecture_predicted=False))
    check(root);return dict(r,method=KIND)


def check(root):
    suite=base.check(root);m=read(root/META)
    if m.get('kind')!=KIND or m['source_sha256']!=sources():raise ValueError('Flat-state source changed; use a new directory')
    for name,digest in m['baseline_files'].items():
        if sha(Path(name))!=digest:raise ValueError('Baseline state changed')
    return suite


def context_answer(v):
    if not isinstance(v,dict) or any(not isinstance(v.get(k),str) or not v[k].strip() for k in ('scene_use','world_intent')):raise ValueError('Return scene_use and world_intent as text')
    return {k:v[k] for k in ('scene_use','world_intent')}


def inventory_answer(v):
    rows=v.get('objects') if isinstance(v,dict) else None
    if not isinstance(rows,list) or len(rows)>128:raise ValueError('Return objects, a list of concrete object names within response capacity')
    out=[]
    for row in rows:
        names=[row[k] for k in ('name','type','concrete_type') if k in row] if isinstance(row,dict) else [row]
        if not names or any(n!=names[0] for n in names) or not isinstance(names[0],str) or not names[0].strip():raise ValueError('Each item must give one unambiguous concrete object name')
        # Repeated names can be distinct instances. Never deduplicate them by type.
        out.append(dict(id='new_'+str(len(out)).zfill(3),name=names[0].strip()))
    return out


def category_answer(v):
    if not isinstance(v,dict) or 'category_id' not in v:raise ValueError('Return category_id only')
    cid=v['category_id']
    if isinstance(cid,str) and re.fullmatch(r'[0-9]+',cid):cid=int(cid)
    if type(cid) is not int or str(cid) not in base.vocabulary()['categories']:raise ValueError('category_id must be an integer in the project object table')
    return cid


def category_contract(name):
    r=noun_review(name)
    if r['mapping_status']=='known_outside_object_vocabulary':raise ValueError('Name is outside the project object vocabulary')
    words=re.findall(r'[a-z]+',name.casefold())
    if words:
        head=words[-1];head=head[:-1] if head in ('walls','ceilings','floors','rugs','mats','carpets') else head
        if head in ('wall','ceiling','floor','rug','mat','carpet') and noun_review(head)['mapping_status']=='known_outside_object_vocabulary':
            raise ValueError('Structural object head is outside the project object vocabulary')
    return r


def collect(value,ids,validator):
    """Losslessly bind exact IDs; ignore unrequested descriptive metadata.

    No missing numeric values are fabricated; conflicting duplicates require a
    focused correction. The model never chooses the set of repair identities.
    """
    payload=value.get('objects') if isinstance(value,dict) else None;rows=[];errors=[]
    if isinstance(payload,dict):
        for oid,r in payload.items():
            if not isinstance(r,dict):errors.append('Invalid keyed record '+str(oid));continue
            if 'id' in r and r['id']!=oid:errors.append('Conflicting key/id '+str(oid));continue
            rows.append(dict(r,id=oid))
    elif isinstance(payload,list):rows=payload
    else:return {},['objects must be a list or an exact-ID dictionary']
    good={};conflicts=set()
    for row in rows:
        oid=row.get('id',row.get('object_id')) if isinstance(row,dict) else None
        if not isinstance(oid,str) or oid not in ids:errors.append('Unknown/missing object ID '+str(oid));continue
        if 'object_id' in row and row['object_id']!=oid:errors.append('Conflicting explicit ID '+str(oid));conflicts.add(oid);continue
        try:clean=validator(row)
        except (ValueError,KeyError,TypeError) as e:errors.append(oid+': '+str(e));continue
        if oid in good and good[oid]!=clean:conflicts.add(oid);errors.append('Conflicting numeric records '+oid)
        else:good[oid]=clean
    for oid in conflicts:good.pop(oid,None)
    return good,errors


def numeric_stage(ask,out,stage,prompt,inventory,validator,field_prompt):
    ids={o['id'] for o in inventory}
    result=ask(stage,prompt,lambda v:collect(v,ids,validator),8192)
    good,errors=result;write(out/(stage+'_capture.json'),dict(accepted=good,errors=errors))
    for obj in inventory:
        oid=obj['id']
        if oid in good:continue
        # Only the missing/invalid object's values are requested. No IDs to
        # copy, dependency fields, inventory rewriting or scene resampling.
        p=field_prompt(obj)+'\nFIELD_ERRORS: '+json.dumps(errors,ensure_ascii=False)+'\nACCEPTED_READ_ONLY: '+json.dumps(good)
        good[oid]=ask(stage+'_'+oid,p,validator,512)
        write(out/(stage+'_capture.json'),dict(accepted=good,errors=errors))
    return good


def make_state(observed,inventory,sizes,poses,hfov,image_size=None):
    state=deepcopy(observed);state['scope']='full';new=[];certificates={}
    for obj in inventory:
        oid=obj['id'];r,certificate=geometry.realize(sizes[oid]['size_m'],poses[oid],hfov);certificates[oid]=certificate;cid=obj['category_id']
        new.append(dict(track_id=oid,raw_category=obj['name'],description=obj['name'],object_type=base.vocabulary()['categories'][str(cid)],
            category_id=field(cid,'validated_dataset_object_table',obj['category_source']),
            center_local_m=field(r['center'],'conditional_world_state'),size_aabb_local_m=field(r['size_aabb'],'intrinsic_size_and_yaw'),
            intrinsic_size_m=field(r['intrinsic_size'],'predicted_full_dimensions'),orientation_yaw_camera_deg=field(r['yaw_deg'],'predicted_yaw'),
            bbox2d_visible_xyxy_norm=field(None,reason='outside_original_input_view'),in_primary_room=field(None,reason='not_inferred'),
            local_evidence='unobserved',visual_color='#e88c13',dataset_category_label=base.vocabulary()['categories'][str(cid)]))
    state['objects'].extend(new);review=geometry.review(observed,new,hfov,image_size or [1024,1024])
    state.update(completion_model_variant=KIND,world_state_ready=review['object_geometry_passed'],
        world_state_ready_scope='valid_object_attributes_and_outside_view_boxes_not_semantic_or_physical_certification',
        dependencies_predicted=False,architecture_predicted=False,semantics_verified=False,physical_validity_verified=False,
        observed_object_count=len(observed['objects']),new_object_count=len(new),observation_inventory_completeness_verified=False)
    if state['objects'][:len(observed['objects'])]!=observed['objects']:raise ValueError('Observed state changed')
    if {o['track_id'] for o in new}!={o['id'] for o in inventory}:raise ValueError('Inventory changed')
    validate_graph(state);return state,dict(**review,visibility_certificates=certificates)


def run_scene(scene,client):
    out=scene/'completion';out.mkdir(exist_ok=True);(out/'calls').mkdir(exist_ok=True);dest=out/'world_01';dest.mkdir(exist_ok=True)
    status=dict(status='failed',method=KIND,world_exported=False,new=0,proposed=0,observed_preserved=True,
        dependencies_predicted=False,architecture_predicted=False,world_sampling_used=False,probabilities_estimated=False,one_world_only=True,stage='prepare')
    def ask(stage,prompt,validator,budget):
        status['stage']=stage;print(json.dumps(dict(scene=scene.name,stage=stage)),flush=True)
        return base.compact_ask(client,None,prompt,out/'calls'/(stage+'.txt'),validator,budget)
    try:
        case=base.load_case(scene/'observation','qwen');observed=validate_graph(read(case['state']));status['observed']=len(observed['objects']);write(out/'case.json',case)
        obs_text=json.dumps(case['context'],ensure_ascii=False)
        context=ask('scene_context','Infer a plausible scene use and ONE coherent unseen surrounding organization from the fixed local object states. '
            'Return scene_use and world_intent as concise text fields. This is an uncertain hypothesis, not a recovered resident history or ongoing action. '
            'No object quotas, dependency graph, installation, architecture or alternative worlds.\nOBSERVED_STATE: '+obs_text,context_answer,1024)
        write(out/'scene_context.json',context)
        inventory=ask('hidden_inventory','Complete the ONE surrounding 360-degree object world conditional on the local observed state and scene-use hypothesis. '
            'Return only objects, a list of concrete object names; one entry is one independent unseen instance. '
            'All listed instances coexist. Include a plausible room-scale arrangement and ordinary belongings when warranted; '
            'do not merely repeat photographed instances or add props for one invented momentary action. '
            'A further instance of an observed category is allowed as a distinct hidden hypothesis. Do not fill a preset count or direction. '
            'Do not output roles, hosts, installation, affordances, relations, positions or a new room shell. '
            'The examples in a user discussion are not a required inventory; derive contents from this scene. '
            '\nSCENE_USE_HYPOTHESIS: '+json.dumps(context,ensure_ascii=False)+'\nOBSERVED_STATE_READ_ONLY: '+obs_text+
            '\nELIGIBLE_CATEGORY_TABLE: '+json.dumps(base.vocabulary()['categories']),inventory_answer,4096)
        status['proposed']=len(inventory);write(out/'inventory_initial.json',inventory)
        for obj in inventory:
            try:contract=category_contract(obj['name'])
            except ValueError as exc:
                def rename(v):
                    if not isinstance(v,dict) or not isinstance(v.get('name'),str) or not v['name'].strip():raise ValueError('Return one concrete name')
                    name=v['name'].strip();category_contract(name);return name
                obj['name']=ask('eligible_name_'+obj['id'],'Reconsider ONLY this uncommitted out-of-vocabulary proposal. Return one name from an eligible object category, '
                    'not a structural label or a fake misc alias.\nPROPOSAL: '+json.dumps(obj)+'\nERROR: '+str(exc)+
                    '\nCONTEXT: '+json.dumps(context)+'\nCATEGORIES: '+json.dumps(base.vocabulary()['categories']),rename,256)
                contract=category_contract(obj['name'])
            cid=contract['dataset_category_id'];source='project_dictionary'
            if cid is None:
                cid=ask('category_'+obj['id'],'Classify ONLY this fixed concrete object into the project table. Return category_id (one integer). '
                    'No other objects or installation fields.\nNAME: '+obj['name']+'\nCATEGORIES: '+json.dumps(base.vocabulary()['categories']),category_answer,256);source='model_classification_unverified'
            obj.update(category_id=cid,category_source=source)
        write(out/'inventory.json',inventory)
        if not inventory:
            state=deepcopy(observed);state.update(scope='full',world_state_ready=False,completion_scope='observed_only');write(dest/'G_diagnostic.json',state)
            status.update(status='observed_only',error='No unseen objects proposed');write(out/'summary.json',status);return status
        packet=json.dumps(inventory,ensure_ascii=False)
        dims_prompt='Estimate realistic FULL intrinsic dimensions in metres [width,height,depth] for every fixed new object. Return objects, a list of id and size_m. '
        dims_prompt+='No positions, dependencies, architecture, or changing the inventory. Do not shrink sizes to fit geometry.\nFIXED_OBJECTS: '+packet+'\nSCENE_CONTEXT: '+json.dumps(context)
        sizes=numeric_stage(ask,out,'object_sizes',dims_prompt,inventory,geometry.size_answer,
            lambda o:'Return only size_m: [width,height,depth] in finite positive metres for this fixed object.\nOBJECT: '+json.dumps(o))
        write(dest/'sizes.json',sizes)
        prompt=('Place ALL fixed new objects jointly as ONE plausible surrounding arrangement. Return objects, a list with id,azimuth_deg,distance_m,center_y_m,yaw_deg. '
            'Original camera: x=right,y=up,z=forward; azimuth 0=front, +90=right,-90=left,+/-180=rear. '
            'azimuth_deg must be outside the original horizontal view sector. distance_m is positive XZ distance, not size or room extent. '
            'center_y_m is the actual object centre height in the SAME camera coordinates as the observations. yaw_deg is camera-Y rotation. '
            'Use realistic consistent vertical levels and meaningful placement of the whole set using the observed metric context. '
            'Consider the surrounding unseen space, including behind camera, but impose no direction or object-count quota. '
            'Do not output hosts, roles, dependencies, installation, walls, floor estimates, sizes or alternative worlds. '
            '\nCAMERA_HFOV: '+str(case['hfov'])+'\nOBSERVED_STATE_READ_ONLY: '+obs_text+
            '\nSCENE_CONTEXT: '+json.dumps(context,ensure_ascii=False)+'\nFIXED_OBJECTS: '+packet+'\nFROZEN_SIZES: '+json.dumps(sizes))
        poses=numeric_stage(ask,out,'object_poses',prompt,inventory,lambda v:geometry.pose_answer(v,case['hfov']),
            lambda o:'Return only azimuth_deg,distance_m,center_y_m,yaw_deg for this fixed unseen object, retaining other objects. '
                'The bearing must be outside +/-'+str(case['hfov']/2)+' degrees. Use the SAME camera frame.\nOBJECT: '+json.dumps(o)+
                '\nOBSERVED_STATE: '+obs_text+'\nSIZES: '+json.dumps(sizes)+'\nSCENE_CONTEXT: '+json.dumps(context))
        write(dest/'poses.json',poses)
        state,review=make_state(observed,inventory,sizes,poses,case['hfov'],case['image_size']);write(dest/'numeric_review.json',review)
        ready=review['object_geometry_passed'];write(dest/('G_full.json' if ready else 'G_diagnostic.json'),state)
        status.update(status='complete_needs_review' if ready else 'diagnostic_only',world_exported=ready,new=len(inventory),stage='object_state_export',
            overlap_candidates=len(review['overlap_candidates']),semantics_verified=False,physical_validity_verified=False,
            observation_inventory_completeness_verified=False)
        if not ready:status['error']='Object visibility check failed; one unchanged inventory retained for diagnosis'
    except Exception as exc:status['error']=type(exc).__name__+': '+str(exc);(out/'error.txt').write_text(traceback.format_exc())
    write(out/'summary.json',status);return status


def generate(root,backend=None):
    suite=check(root);client=backend;records=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id'];p=scene/'completion/summary.json'
        if p.exists():r=read(p)
        else:
            if client is None:client=base.GreedyLocalJSON(suite['local_model'])
            r=run_scene(scene,client)
        records.append(dict(scene=s['id'],**r));print(json.dumps(records[-1],ensure_ascii=False),flush=True)
    check(root);return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def plan_view(state,labels,bounds,hfov,path):
    import math
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,ax=plt.subplots(figsize=(11,10));ax.set_aspect('equal');ax.set_xlim(bounds['x']);ax.set_ylim(bounds['z']);ax.grid(alpha=.2)
    for obj,label in zip(state['objects'],labels):
        c=obj['center_local_m']['value'];s=obj['size_aabb_local_m']['value']
        if c is None or s is None:continue
        color=label['color'];ax.add_patch(Rectangle((c[0]-s[0]/2,c[2]-s[2]/2),s[0],s[2],facecolor=color,edgecolor=color,alpha=.22))
        ax.text(c[0],c[2],label['label'],fontsize=6,color=color,bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
    ax.plot(0,0,'ko');length=min(bounds['z'][1],3.)
    for sign in (-1,1):ax.plot([0,sign*length*math.tan(math.radians(hfov)/2)],[0,length],color='gray',linewidth=1)
    ax.set(xlabel='Camera X right / m',ylabel='Camera Z forward / m',title='Observed objects and predicted surrounding world state')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def render_views(state,image,hfov,dest):
    """Idempotent generated views; never delete a saved world or old results."""
    dest=Path(dest);bounds=base.visual.shared_bounds([state])
    binding=dict(state_sha256=hashlib.sha256(json.dumps(state,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
        rgb_sha256=hashlib.sha256(image.convert('RGB').tobytes()).hexdigest(),hfov=hfov,bounds=bounds)
    marker=dest/'flat_view_binding.json';required=('overview.png','labels.json','scene_3d.html','erp_overlay.png','index.html','visual_validation.json')
    if marker.exists() and read(marker)==binding and all((dest/p).exists() for p in required):return read(dest/'visual_validation.json')
    target=dest
    if dest.exists():
        i=1
        while dest.with_name(dest.name+'_render_'+str(i)).exists():i+=1
        target=dest.with_name(dest.name+'_render_'+str(i))
    with patch.object(base.visual,'plan',plan_view),patch.object(base.visual,'shared_bounds',return_value=bounds):
        result=ORIGINAL_RENDER(state,image,hfov,target)
    if target!=dest:shutil.copytree(target,dest,dirs_exist_ok=True)
    write(marker,binding);return result


def report(root):
    suite=check(root)
    with patch.object(base,'render_labels',render_views):result=base.report(root)
    result.update(method=KIND,dependencies_predicted=False,architecture_predicted=False);write(root/'report/results.json',result)
    compare=read(root/META)['comparison']
    if compare:
        cards=[];baseline=Path(compare)
        for s in suite['scenes']:
            sid=s['id'];states=[];summaries=[]
            for source in (baseline,root):
                c=source/'scenes'/sid/'completion';r=read(c/'summary.json') if (c/'summary.json').exists() else dict(status='not_run',world_exported=False)
                p=c/'world_01'/('G_full.json' if r['world_exported'] else 'G_diagnostic.json');states.append(read(p) if p.exists() else None);summaries.append(r)
            valid=[v for v in states if v];bounds=base.visual.shared_bounds(valid) if valid else None;parts=[]
            for tag,state,r in zip(('before','after'),states,summaries):
                card='<section><h3>'+tag+'</h3><p>'+escape(json.dumps(r,ensure_ascii=False))+'</p>'
                if state:
                    dest=root/'report/comparison'/sid/tag
                    with Image.open(root/'scenes'/sid/'observation/input.png') as im,patch.object(base.visual,'shared_bounds',return_value=bounds):render_views(state,im,s['hfov'],dest)
                    url=f'comparison/{sid}/{tag}/';card+='<a href="'+url+'index.html"><img loading="lazy" src="'+url+'overview.png"></a>'
                parts.append(card+'</section>')
            cards.append('<article><h2>'+escape(sid)+'</h2><div class="pair">'+''.join(parts)+'</div></article>')
        (root/'report/comparison.html').write_text('<!doctype html><meta charset="utf-8"><title>全景对象状态补全对比</title><style>body{font:15px system-ui;margin:20px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%}p{overflow-wrap:anywhere}</style><h1>固定局部观测 → 一份周围对象状态</h1><p>相同观测、相机和显示尺度。新结果仅预测对象类别、位置、尺寸和朝向；不生成依赖或建筑。框交叠为复核提示，导出不代表真实物理或语义认证。ERP为状态框投影。</p>'+''.join(cards))
        (root/'index.html').write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="0;url=report/comparison.html"><a href="report/comparison.html">对比页面</a>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--observations-from',type=Path);p.add_argument('--compare-to',type=Path);a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':
            if a.observations_from is None:p.error('prepare requires --observations-from')
            r=prepare(root,a.observations_from,a.compare_to)
        elif a.action=='check':check(root);r=dict(status='verified_no_model_calls')
        elif a.action=='generate':r=generate(root)
        else:r=report(root)
        print(json.dumps({k:v for k,v in r.items() if k!='records'},ensure_ascii=False),flush=True);return int(r['status']=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
