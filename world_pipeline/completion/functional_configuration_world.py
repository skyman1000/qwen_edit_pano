"""Persistent functional configurations -> one joint surrounding object world.

No training, candidate worlds, architecture, quotas, or calibrated probabilities.
Known observations are fixed. Roles condition actual support and joint geometry.
"""
import argparse
from copy import deepcopy
from functools import partial
from html import escape
import json
import math
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

from PIL import Image

from ..common import ROOT,read,write,sha,validate_graph
from . import functional_object_world as previous
from . import assembly_layout,assembly_spatial

core=previous.core
base=previous.base
slots=previous.slots
numeric=base.geometry.geometry
KIND='persistent_functional_configuration_joint_world_v1'
META='functional_configuration_run.json'


def sources():return {str(p):sha(p) for p in (Path(__file__).resolve(),ROOT/'qwen_edit_pano/scripts/functional_configuration_world.sh')}


def prepare(root,source,compare=None):
    root=Path(root).resolve();result=previous.prepare(root,source)
    # Old semantic/metric snapshots are deliberately not consumed by this entry.
    binding={}
    if compare is not None:
        compare=Path(compare).resolve()
        suite=read(root/'suite.json');old=read(compare/'suite.json')
        if {s['id'] for s in suite['scenes']}!={s['id'] for s in old['scenes']}:raise ValueError('Comparison requires the same scene IDs')
        old_by={s['id']:s for s in old['scenes']}
        for s in suite['scenes']:
            sid=s['id']
            if s['hfov']!=old_by[sid]['hfov']:raise ValueError('Comparison camera HFOV differs')
            for rel in ('observation/input.png','observation/qwen/observer3d/G_obs.json'):
                p=compare/'scenes'/sid/rel
                if sha(p)!=sha(root/'scenes'/sid/rel):raise ValueError('Comparison requires identical RGB and observed state')
            for p in (compare/'scenes'/sid/'completion').rglob('*.json'):
                if p.name in ('G_full.json','G_diagnostic.json','summary.json'):binding[str(p)]=sha(p)
    write(root/META,dict(kind=KIND,source_sha256=sources(),comparison=str(compare) if compare else None,
        comparison_sha256=binding,fresh_functional_context=True,old_inventory_reused=False,
        functional_group_split_by_support_tree=False,continuous_component_origins=True,worlds_per_scene=1))
    graph=dict(kind=KIND,edges=[['RGB/O','persistent_functional_context'],['context/O','configuration_roles'],
        ['roles/type/form','fixed_intrinsic_dimensions'],['role/dimensions/O','eligible_installations'],
        ['configuration/O','continuous_group_origin'],['configuration/dimensions/installations','joint_relative_layout'],
        ['O/joint_layout','object_constraint_execution'],['O/new_objects','one_world']],
        real_causal_structure_identified=False,probabilities_estimated=False,world_sampling_used=False,architecture_model_used=False)
    write(root/'object_world_model.json',graph);write(root/'grounded_mechanism_graph.json',graph)
    check(root);return dict(result,method=KIND,fresh_semantics=True)


def check(root):
    suite=previous.check(root);m=read(root/META)
    if m.get('kind')!=KIND or m['source_sha256']!=sources():raise ValueError('Configuration source changed; use a new output directory')
    for name,digest in m['comparison_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Comparison source changed')
    return suite


class Client(core.previous.NewInstanceProvider):
    def ask(self,image,prompt,path,**kwargs):return self.raw(image,prompt,path,**kwargs)


def context_prompt(case):
    return ('Infer ONE persistent functional organization of the surrounding indoor space from the local image and fixed objects. '
        'The task is completing a room-scale object world, not predicting the next action or narrating an ongoing event. '
        'Return exactly room_use (text), configurations (list), visible_coverage_notes (list of text). '
        'Each configuration has exactly function, configuration, evidence_ids, why_unseen. '
        'function names a durable scene use; configuration describes the usable arrangement of furniture, storage, lighting '
        'and ordinary belongings needed to realize it, accounting for roles already served by visible objects. '
        'evidence_ids is a list of actual observed IDs. why_unseen is a concise plausible continuation, not certainty. '
        'All configurations coexist as ONE surrounding world. Consider the entire unseen surrounding space, including behind the camera, '
        'without requiring objects in any direction or any object count. Existing functions may continue outside view. '
        'A decorated room does not imply ongoing painting; do not infer paint work, half-eaten meals, page-turning or resident history without evidence. '
        'Do not restrict completion to a few hand-held props for one imagined action. Do not copy visible instances as new objects. '
        'Record visibly missed major objects in visible_coverage_notes; they are not hidden additions. '
        'No architecture, coordinates, probabilities or alternative worlds. '
        '\nFIXED_OBSERVED_STATE: '+json.dumps(case['context'],ensure_ascii=False))


def context_answer(value,case):
    if not isinstance(value,dict) or set(value)!={'room_use','configurations','visible_coverage_notes'}:raise ValueError('Return room_use/configurations/visible_coverage_notes')
    base.text(value['room_use'],'room_use');rows=value['configurations'];known={o['id'] for o in case['context']}
    if not isinstance(rows,list) or len(rows)>8:raise ValueError('configurations must be a list within response capacity')
    for row in rows:
        if not isinstance(row,dict) or set(row)!={'function','configuration','evidence_ids','why_unseen'}:raise ValueError('Use the four configuration fields')
        for k in ('function','configuration','why_unseen'):base.text(row[k],k)
        if not isinstance(row['evidence_ids'],list) or any(not isinstance(i,str) or i not in known for i in row['evidence_ids']):raise ValueError('evidence_ids must be observed IDs')
        if row['function'].strip().lower() in ('use','activity','function','configuration'):raise ValueError('Name an actual persistent scene use')
    if not isinstance(value['visible_coverage_notes'],list) or any(not isinstance(x,str) for x in value['visible_coverage_notes']):raise ValueError('visible_coverage_notes must be text list')
    return deepcopy(value)


def roles_prompt(config,case,committed):
    return ('Realize ONLY CURRENT_CONFIGURATION as a useful unseen object arrangement within the ONE world. '
        'Return exactly anchors and contents, both lists. Each record has exactly role,type,purpose,form, all concise text. '
        'anchors are independent fixtures/furniture or independently placed possessions. contents require a declared support surface. '
        'The lists describe functional roles, not installation fields. Do not output IDs, numbers, hosts, mounts or coordinates. '
        'Use concrete object types from the project vocabulary; not generic objects/furniture/misc. '
        'form describes geometry/use configuration, not an invented ongoing story. '
        'Plan the whole usable configuration jointly: include necessary new surfaces, seating or storage when not already supplied '
        'by usable observations. Do not reduce dining to a table plus cutlery with no seating provision, or reading to a book on the floor. '
        'Account for visible roles and already committed additions without duplicating their instances. '
        'A visible surface fully inside the camera cannot hold a wholly hidden addition. If needed, declare a plausible independent hidden host. '
        'A configuration may also consist only of independent furniture, or only contents if an eligible observed support exists. '
        'Ordinary stored possessions are allowed, not just objects required for a current action. No quantities, density/rear quota, '
        'alternative configurations or unsupported structural floor/rug/mat objects. Empty lists are legal. '
        '\nCURRENT_CONFIGURATION: '+json.dumps(config,ensure_ascii=False)+
        '\nFIXED_OBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False)+
        '\nCOMMITTED_ADDITIONS: '+json.dumps(committed,ensure_ascii=False)+
        '\nDATASET_CATEGORIES: '+json.dumps(base.vocabulary()['categories']))


def roles_answer(value):
    if not isinstance(value,dict) or set(value)!={'anchors','contents'}:raise ValueError('Return anchors and contents lists only')
    rows=[]
    for section in ('anchors','contents'):
        if not isinstance(value[section],list):raise ValueError(section+' must be a list')
        for row in value[section]:
            if not isinstance(row,dict) or set(row)!={'role','type','purpose','form'}:raise ValueError('Each role requires role/type/purpose/form only')
            for k in row:base.text(row[k],k)
            rows.append(dict(key='n'+str(len(rows)),concrete_type=row['type'],role=row['role'],purpose=row['purpose'],form=row['form'],
                requires_surface=section=='contents'))
    if len(rows)>24:raise ValueError('Configuration object capacity exceeded; never truncate')
    return rows


def observed_top_options(case,observed,size):
    """Conservative finite-size witness, valid for every yaw, not just a point.

    Contact-centre-inside-AABB is a proxy; no measured physical affordance.
    """
    tx=math.tan(math.radians(case['hfov'])/2);ty=tx*case['image_size'][1]/case['image_size'][0]
    sx=sz=math.hypot(size[0],size[2]);sy=size[1];out=[]
    for obj in observed['objects']:
        c=obj['center_local_m']['value'];s=obj['size_aabb_local_m']['value'];y=c[1]+(s[1]+sy)/2
        bounds=[(c[d]-s[d]/2+1e-5,c[d]+s[d]/2-1e-5) for d in (0,2)]
        constraints=[('left',-1.,-tx,(sx+tx*sz)/2),('right',1.,-tx,(sx+tx*sz)/2),
            ('rear',0.,-1.,sz/2),('above',0.,-ty,(sy+ty*sz)/2-y),('below',0.,-ty,(sy+ty*sz)/2+y)]
        for face,a,b,rhs in constraints:
            x=bounds[0][1 if a>0 else 0];z=bounds[1][1 if b>0 else 0]
            if a*x+b*z>=rhs+1e-4:
                out.append(dict(kind='top',host=obj['track_id'],witness_face=face,witness_center_m=[x,y,z],
                    finite_size_test=True,physical_affordance_verified=False));break
    return out


def install_answer(v,obj,bound,case,observed,size):
    required={'kind','host','placement','affordances'}
    if not isinstance(v,dict) or set(v)!=required:raise ValueError('Return exactly kind/host/placement/affordances for this object')
    kind=v['kind'];host=v['host'];root={'floor','wall','ceiling','unknown'}
    if obj['requires_surface']:
        options=observed_top_options(case,observed,size)
        options += [dict(kind='hang' if a=='hanging' else a,host=o['key']) for o in bound for a in o['affordances']]
        if not isinstance(kind,str) or not any(o['kind']==kind and o['host']==host for o in options):raise ValueError('This contents role requires a genuine eligible host; floor is not a raised surface')
    elif not isinstance(kind,str) or kind not in root or host is not None:raise ValueError('Independent anchor needs floor/wall/ceiling/unknown and host=null')
    base.text(v['placement'],'placement')
    if not isinstance(v['affordances'],list) or any(a not in base.typed.AFFORDANCES for a in v['affordances']):raise ValueError('Offered surfaces: top/seat/shelf/hanging only')
    noun=obj['concrete_type'].lower().replace('_',' ').replace('-',' ')
    for phrase,expected in [('wall mounted','wall'),('ceiling mounted','ceiling'),('floor standing','floor')]:
        if phrase in noun and kind!=expected:raise ValueError('Concrete type requires '+expected)
    return {**{k:obj[k] for k in ('key','concrete_type','purpose','form')},'placement':v['placement'],
        'attachment':dict(kind=kind,host=host),'affordances':list(dict.fromkeys(v['affordances'])),'use_target':None}


def build_program(context,case,observed,ask,out):
    program=dict(scene_use=context['room_use'],assemblies=[],visible_coverage_notes=context['visible_coverage_notes']);categories={};dims={};roles=[]
    for i,config in enumerate(context['configurations']):
        gid='a'+str(i);rows=ask('configuration_inventory_'+gid,None,roles_prompt(config,case,program['assemblies']),roles_answer,4096)
        if sum(len(a['new_instances']) for a in program['assemblies'])+len(rows)>64:raise ValueError('World response capacity exceeded')
        a=dict(id=gid,function=config['function'],intent=config['configuration']+' '+config['why_unseen'],observed_refs=config['evidence_ids'],new_instances=[])
        program['assemblies'].append(a);categories[gid]={}
        for row in rows:
            # Resolve only this node before dimensions are frozen. Never rewrite
            # other configurations because one concrete noun is unsupported.
            try:contract=slots.content_contract(row)
            except ValueError as exc:
                prompt=('Reconsider only this unsupported concrete noun. Return exactly type/purpose/form, concise text, '
                    'for the SAME role; no other objects, labels or installation.\nROLE: '+json.dumps(row,ensure_ascii=False)+
                    '\nERROR: '+str(exc)+'\nCONFIGURATION: '+json.dumps(config,ensure_ascii=False)+
                    '\nCATEGORIES: '+json.dumps(base.vocabulary()['categories']))
                def content(v):
                    if not isinstance(v,dict) or set(v)!={'type','purpose','form'}:raise ValueError('Return type/purpose/form')
                    for k in v:base.text(v[k],k)
                    result={**row,**dict(concrete_type=v['type'],purpose=v['purpose'],form=v['form'])};slots.content_contract(result);return result
                row.update(ask('configuration_type_'+gid+'_'+row['key'],None,prompt,content,512));contract=slots.content_contract(row)
            cid=contract['fixed_category_id']
            if cid is None:
                prompt=('Return only category_id, one integer from the table, for this fixed concrete object. No type changes. '
                    '\nOBJECT: '+json.dumps(row,ensure_ascii=False)+'\nCATEGORIES: '+json.dumps(base.vocabulary()['categories']))
                def cls(v):
                    if not isinstance(v,dict) or set(v)!={'category_id'}:raise ValueError('Return category_id only')
                    return core.classification_answer(dict(key=row['key'],category_id=v['category_id']),row['key'])
                cid=ask('configuration_class_'+gid+'_'+row['key'],None,prompt,cls,256)
            categories[gid][row['key']]=dict(category_id=cid,category=base.vocabulary()['categories'][str(cid)],source=contract['category_source'],semantics_verified=False)
        if not rows:continue
        fixed=[dict(id=gid+'_'+o['key'],type=o['concrete_type'],form=o['form'],role=o['role']) for o in rows]
        prompt=('Estimate FULL intrinsic dimensions in metres [width,height,depth] for the fixed role objects. '
            'No position, support fitting or shrinking; dimensions will be frozen. Return exactly objects, a list of records '
            'with id and full_size_m.\nFIXED_ROLE_OBJECTS: '+json.dumps(fixed,ensure_ascii=False))
        measured=ask('configuration_dimensions_'+gid,None,prompt,lambda v:numeric.dimensions_answer(v,dict(objects=fixed)),4096);dims.update(measured)
        for row in rows:
            oid=gid+'_'+row['key'];size=dims[oid]['full_size_m'];options=observed_top_options(case,observed,size)
            options += [dict(kind='hang' if s=='hanging' else s,host=o['key'],host_type=o['concrete_type']) for o in a['new_instances'] for s in o['affordances']]
            prompt=('Install ONLY this role object in CURRENT_CONFIGURATION. Return exactly kind,host,placement,affordances. '
                'For independent anchors choose floor/wall/ceiling/unknown with host=null. Being near a wall does not mean wall mounting. '
                'For contents choose an exact kind+host in HOST_OPTIONS; do not put a declared supported-use role on the floor. '
                'placement is qualitative. affordances lists actual surfaces OFFERED to later objects: top/seat/shelf/hanging or []. '
                'Do not give books a seat or a towel a tabletop merely to host another object. '
                'Unknown structural installation is an unverified assumption, not a request to create walls. '
                'Existing observed hosts are offered only after a conservative finite-box test; do not invent another observed host. '
                '\nROLE_OBJECT: '+json.dumps(row,ensure_ascii=False)+'\nCONFIGURATION: '+json.dumps(config,ensure_ascii=False)+
                '\nFIXED_SIZE: '+json.dumps(size)+'\nHOST_OPTIONS: '+json.dumps(options,ensure_ascii=False)+
                '\nBOUND_NEW_OBJECTS: '+json.dumps(a['new_instances'],ensure_ascii=False))
            record=ask('configuration_install_'+oid,None,prompt,lambda v:install_answer(v,row,a['new_instances'],case,observed,size),768)
            a['new_instances'].append(record);roles.append(dict(id=oid,role=row['role'],requires_surface=row['requires_surface'],configuration=gid))
            write(out/'role_execution.json',dict(roles=roles,dimensions=dims,categories=categories,program=program))
    core.program_answer(program,case);return program,categories,dims,roles


def origin_answer(v,case):
    if not isinstance(v,dict) or set(v)!={'center_x_m','center_z_m'} or any(not numeric.number(x) for x in v.values()):raise ValueError('Return finite center_x_m and center_z_m scalars')
    x,z=v['center_x_m'],v['center_z_m'];r=math.hypot(x,z);angle=math.degrees(math.atan2(x,z))
    if r<=0 or abs(angle)<=case['hfov']/2+1e-5:raise ValueError('The continuous group origin must be outside the original horizontal view sector')
    return dict(center_x_m=x,center_z_m=z,range_m=r,azimuth_deg=angle)


def joint_layout(case,observed,world,dims,roles,plane,board,ask,dest):
    origins={};rawgroups=[];contracts={o['id']:o for o in world['objects']}
    for group in world['groups']:
        gid=group['key'];members=[o for o in world['objects'] if o['group']==gid]
        if not members:continue
        if any(o['attachment']['host'] is None for o in members):
            prompt=('Choose ONE continuous original-camera XZ origin for this functional configuration. Return only center_x_m,center_z_m '
                '(finite scalar metres). x=right, z=forward. The local image observes the forward sector; '
                'negative z is behind the camera. Consider the full surrounding space, existing geometry and other groups. '
                'Do not choose a side label or snap all origins to the camera X axis. No rear quota, room boundary or candidate origins. '
                '\nCONFIGURATION: '+json.dumps(group,ensure_ascii=False)+'\nFIXED_MEMBERS: '+json.dumps(members,ensure_ascii=False)+
                '\nOBSERVATIONS: '+json.dumps(case['context'],ensure_ascii=False)+'\nCOMMITTED_ORIGINS: '+json.dumps(origins)+
                '\nCAMERA_HFOV: '+str(case['hfov']))
            origin=ask('configuration_origin_'+gid,board,prompt,lambda v:origin_answer(v,case),512)
        else:origin=dict(center_x_m=None,center_z_m=None,range_m=1.,azimuth_deg=180.,nonpositional_observed_host_gauge=True)
        origins[gid]=origin
        # One complete functional group is decoded jointly. It is not split
        # into an independent origin for each physical support component.
        template=[]
        for o in members:
            r=dict(id=o['id'],yaw_deg=None);a=o['attachment']
            if a['host']:r['host_offset_uv']=[None,None]
            else:r['root_offset_m']=[None,None,None]
            if a['kind'] in ('seat','shelf'):r['surface_fraction']=None
            if a['kind']=='hang':r['hanging_drop_m']=None
            template.append(r)
        prompt=('Arrange ALL fixed objects of this functional configuration JOINTLY as a usable composition. '
            'Return exactly objects, a list matching TEMPLATE. No sizes, group IDs or origin changes. '
            'yaw_deg is absolute camera-Y degrees. root_offset_m is [dx,dy,dz] from the shared XZ group origin in camera axes. '
            'For hosted objects host_offset_uv is [u,v] relative to half the host footprint, in the new host intrinsic axes '
            '(observed hosts use camera AABB axes). It is not absolute XYZ. '
            'Floor/top height is derived. seat/shelf require surface_fraction in [0,1]; hang needs nonnegative hanging_drop_m. '
            'Preserve the configuration: chairs face the usable surface, content belongs on real declared hosts, independent furniture '
            'has distinct positions and access space; do not initialize every independent item at identical zero offsets. '
            'Root wall/ceiling/unknown Y is a signed pose assumption; no structural plane is created. '
            '\nTEMPLATE: '+json.dumps(template)+'\nSHARED_ORIGIN: '+json.dumps(origin)+
            '\nCONFIGURATION: '+json.dumps(group,ensure_ascii=False)+'\nFIXED_OBJECTS: '+json.dumps(members,ensure_ascii=False)+
            '\nFIXED_DIMENSIONS: '+json.dumps({o['id']:dims[o['id']] for o in members})+
            '\nROLE_REQUIREMENTS: '+json.dumps([r for r in roles if r['configuration']==gid])+
            '\nOBSERVED_GEOMETRY: '+json.dumps(observed,ensure_ascii=False)+'\nOTHER_GROUP_LAYOUTS: '+json.dumps(rawgroups))
        def answer(v):
            if not isinstance(v,dict) or set(v)!={'objects'}:raise ValueError('Return only objects for this functional group')
            packet=dict(group_id=gid,objects=v['objects'])
            result=base.geometry.response(packet,group,members)
            if result['errors'] or set(result['rows'])!={o['id'] for o in members}:raise ValueError('Complete exact typed coordinates required: '+json.dumps(result['errors']))
            # Reuse the established typed coordinate decoder with dimensions
            # and origin inserted by the server, never regenerated by the LM.
            local=dict(objects=members,groups=[group]);typed=dict(groups=[dict(id=gid,range_m=origin['range_m'],objects=list(result['rows'].values()))])
            return numeric._placement_parts(typed,local,observed,dims)[0][0]
        converted=ask('configuration_pose_'+gid,board,prompt,answer,4096)
        rows=[]
        for o in converted['objects']:
            a=contracts[o['id']]['attachment'];size=o['full_size_m']
            rows.append(dict(id=o['id'],width_m=size[0],height_m=size[1],depth_m=size[2],yaw_deg=o['yaw_deg'],offset_m=o['offset_m'],
                offset_frame='host_local' if a['host'] in contracts else 'camera',surface_fraction=o.get('surface_fraction'),hanging_drop_m=o.get('hanging_drop_m')))
        rawgroups.append(dict(id=gid,azimuth_deg=origin['azimuth_deg'],range_m=origin['range_m'],objects=rows))
    layout=assembly_spatial.layout_answer(dict(groups=rawgroups),world,case['hfov'])
    write(dest/'continuous_origins.json',origins);write(dest/'joint_layout.json',layout);return layout


def compile_joint(case,observed,world,layout,plane):
    repair=partial(assembly_spatial.articulated_repair,support_centres=True,surface_proximity=False)
    solved=assembly_layout.compile_layout(case,observed,world,layout,plane,instantiator=assembly_spatial.instantiate,repairer=repair)
    r=solved['review'];p=r['program_solver']
    r['geometry_contract_passed']=not r['hard_violations'] and not p['contact_and_frustum_linear_violations'] and not p['final_overlaps'] and not r['attachment_contact_failures']
    r.update(continuous_origins_preserved_at_initialization=True,functional_groups_split=False,architecture_model_used=False,
        pose_objective='relative_initial_pose_plus_soft_relations_not_surface_gap_collapse',physical_geometry_verified=False)
    return solved


def run_scene(scene,client):
    out=scene/'completion';out.mkdir(exist_ok=True);(out/'calls').mkdir(exist_ok=True);dest=out/'world_01';dest.mkdir(exist_ok=True)
    status=dict(status='failed',method=KIND,world_exported=False,observed_preserved=True,new=0,proposed=0,one_world_only=True,
        architecture_model_used=False,world_sampling_used=False,probabilities_estimated=False,stage='prepare')
    def ask(name,image,prompt,validator,budget):
        status['stage']=name;print(json.dumps(dict(scene=scene.name,stage=name)),flush=True)
        return base.compact_ask(client,image,prompt,out/'calls'/(name+'.txt'),validator,budget)
    try:
        case=base.load_case(scene/'observation','qwen');observed=validate_graph(read(case['state']));status['observed']=len(observed['objects'])
        case['observed_support_domains']=base.host_domains(case,observed);write(out/'case.json',case)
        _,board=base.observation_board(case,observed,out/'observation_board.png')
        context=ask('functional_context',board,context_prompt(case),lambda v:context_answer(v,case),2048);write(out/'functional_context.json',context)
        frame=core.scene_frame(case,observed,dict(assemblies=[]),board,ask)
        program,categories,dims,roles=build_program(context,case,observed,ask,out)
        write(out/'functional_plan.json',program);write(out/'classification.json',categories);write(dest/'dimension_stage.json',dict(dimensions=dims,dimensions_frozen=True))
        world=core.compile_world(program,categories,case);write(dest/'semantic_world.json',world);status['new']=status['proposed']=len(world['objects'])
        if not world['objects']:
            state=deepcopy(observed);state.update(world_state_ready=False,completion_scope='observed_only');write(dest/'G_diagnostic.json',state)
            status.update(status='observed_only',error='No hidden configuration instantiated')
        else:
            layout=joint_layout(case,observed,world,dims,roles,frame['floor'],board,ask,dest)
            solved=compile_joint(case,observed,world,layout,frame['floor']);review=previous.review_objects(observed,world,solved,frame);ready=review['layout_proxy_passed']
            solved['review']['layout_proxy_passed']=ready
            state,_,_=base.export_states(observed,solved['plan'],solved['items'],solved['mappings'],solved['review'])
            state=base.annotate(state,world);state=base.geometry.annotate_state(state,layout);by={o['id']:o for o in world['objects']}
            for obj in state['objects'][len(observed['objects']):]:
                src=by[obj['track_id']];obj.update(variant=src['variant'],form=src['form'],attachment=deepcopy(src['attachment']))
                expected=next(int(k) for k,v in base.vocabulary()['categories'].items() if v==src['category'])
                if not obj['category_id']['valid'] or obj['category_id']['value']!=expected or obj['intrinsic_size_m']['value']!=dims[obj['track_id']]['full_size_m']:raise ValueError('Frozen category or dimensions changed')
            if state['objects'][:len(observed['objects'])]!=observed['objects'] or {o['track_id'] for o in state['objects'][len(observed['objects']):]}!=set(by):raise ValueError('Observed state or inventory changed')
            if ready:base.validate_world(observed,state,solved['items'],len(state['objects']))
            state.update(world_state_ready=ready,completion_model_variant=KIND,architecture_model_used=False,
                world_state_ready_scope='object_geometry_conditioned_on_provided_observations_not_complete_RGB_recovery_or_semantic_physical_certification',
                observation_inventory_completeness_verified=False)
            write(dest/('G_full.json' if ready else 'G_diagnostic.json'),state);write(dest/'execution.json',dict(layout=layout,solved=solved))
            write(dest/'numeric_review.json',dict(numeric=solved['review'],**review));write(dest/'scene_frame.json',frame)
            status.update(status='complete_needs_review' if ready else 'diagnostic_only',world_exported=ready,layout_proxy_passed=ready,
                visible_coverage_notes=context['visible_coverage_notes'],independent_roles=sum(not r['requires_surface'] for r in roles),supported_roles=sum(r['requires_surface'] for r in roles),
                installation_assumptions_unverified=review['installation_assumptions_unverified'],semantics_verified=False,physical_geometry_verified=False)
            status['observation_inventory_completeness_verified']=False
            if not ready:status['error']='The one configuration inventory has unresolved object geometry; no resampling or deletion'
    except Exception as exc:status['error']=type(exc).__name__+': '+str(exc);(out/'error.txt').write_text(traceback.format_exc())
    write(out/'summary.json',status);return status


def generate(root,backend=None):
    suite=check(root);client=Client(suite['local_model'],backend);rows=[]
    for s in suite['scenes']:
        scene=root/'scenes'/s['id'];p=scene/'completion/summary.json';result=read(p) if p.exists() else run_scene(scene,client)
        rows.append(dict(scene=s['id'],**result));print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
    check(root);return dict(status='complete_needs_review' if all(r['world_exported'] for r in rows) else 'partial_or_failed',records=rows)


def report(root):
    suite=check(root);result=base.report(root);result['method']=KIND;write(root/'report/results.json',result)
    meta=read(root/META)
    if meta['comparison']:
        old=Path(meta['comparison']);cards=[]
        for s in suite['scenes']:
            sid=s['id'];states=[];summaries=[]
            for r in (old,root):
                c=r/'scenes'/sid/'completion';summary=read(c/'summary.json') if (c/'summary.json').exists() else dict(status='not_run',world_exported=False)
                p=c/'world_01'/('G_full.json' if summary['world_exported'] else 'G_diagnostic.json')
                states.append(read(p) if p.exists() else None);summaries.append(summary)
            valid=[v for v in states if v];bounds=base.visual.shared_bounds(valid) if valid else None;parts=[]
            for tag,state,summary in zip(('before','after'),states,summaries):
                if state:
                    dest=root/'report/comparison'/sid/tag
                    with Image.open(root/'scenes'/sid/'observation/input.png') as im,patch.object(base.visual,'shared_bounds',return_value=bounds):base.render_labels(state,im,s['hfov'],dest)
                    pic=f'comparison/{sid}/{tag}/overview.png';link=f'comparison/{sid}/{tag}/index.html'
                    parts.append('<section><h3>'+tag+'</h3><p>'+escape(json.dumps(summary,ensure_ascii=False))+'</p><a href="'+link+'"><img loading="lazy" src="'+pic+'"></a></section>')
                else:parts.append('<section><h3>'+tag+'</h3><pre>'+escape(json.dumps(summary,ensure_ascii=False))+'</pre></section>')
            cards.append('<article><h2>'+escape(sid)+'</h2><div class="pair">'+''.join(parts)+'</div></article>')
        (root/'report/comparison.html').write_text('<!doctype html><meta charset="utf-8"><title>功能配置补全对比</title><style>body{font:15px system-ui;margin:20px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%}p,pre{overflow-wrap:anywhere;white-space:pre-wrap}</style><h1>同观测：原状态与功能配置补全</h1><p>同场景、相机、观测、平面与3D显示范围。诊断结果明确保留；对象数量不是质量评分。ERP为框投影。所有配置在同一世界共存。</p>'+''.join(cards))
        (root/'index.html').write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="0;url=report/comparison.html"><a href="report/comparison.html">前后对比</a>')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','check','generate','report'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--observations-from',type=Path);p.add_argument('--compare-to',type=Path);a=p.parse_args();root=a.root.resolve()
    try:
        if a.action=='prepare':
            if a.observations_from is None:p.error('prepare requires --observations-from')
            result=prepare(root,a.observations_from,a.compare_to)
        elif a.action=='check':check(root);result=dict(status='verified_no_model_calls')
        elif a.action=='generate':result=generate(root)
        else:result=report(root)
        print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True);return int(result['status']=='partial_or_failed')
    except (ValueError,FileNotFoundError,FileExistsError) as exc:p.exit(2,str(exc)+'\n')


if __name__=='__main__':sys.exit(main())
