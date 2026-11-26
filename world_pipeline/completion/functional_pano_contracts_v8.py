"""One typed instance registry and object-local placement, without relation lists.

Observed records are references only. A new instance is free in an unseen
bearing or supported by one named instance; no near intervals/offset equations.
"""
from copy import deepcopy
import math

from ..common import ELIGIBLE, field, validate_graph
from .anchored_scm_contracts_v1 import digest, frozen_observation
from .assembly_taxonomy import vocabulary
from .functional_pano_protocol_v7_1 import (
    STRING,NUMBER,VEC2,FUNCTIONAL_SCHEMA,LEGACY_FUNCTIONAL_SCHEMA,
    obj,arr,validate_wire,functional_answer,
)
from .functional_pano_contracts_v7 import yaw_size
from . import flat_world_geometry as geometry

KIND='functional_instance_local_placement_v8'
PARENTS={'F':[],'C':['F'],'X':['C']}
CONTEXT={'F':[],'C':['RGB','O','camera'],'X':['O','camera']}
ROLE=obj(dict(group=STRING,role=STRING))
ROLES=arr(ROLE)
SIZE=dict(type='array',items=dict(type='number',exclusiveMinimum=0),minItems=3,maxItems=3)
ALIAS=obj(dict(duplicate_id=STRING,canonical_id=STRING,reason=STRING))


def output_schema(stage,inputs):
    if stage=='functional_organization':return FUNCTIONAL_SCHEMA
    context=inputs['B'];known=[o['id'] for o in context['observed']]
    observed_ref=dict(type='string',enum=known) if known else False
    free=obj(dict(kind=dict(const='free'),azimuth_deg=dict(type='number',minimum=-180,maximum=180,
        anyOf=[dict(exclusiveMaximum=-context['hfov']/2-1e-5),dict(exclusiveMinimum=context['hfov']/2+1e-5)]),
        distance_m=dict(type='number',exclusiveMinimum=0),center_y_m=NUMBER))
    supported=obj(dict(kind=dict(const='on_top'),support_ref=STRING,offset_xz=VEC2),required=['kind','support_ref'])
    observed=obj(dict(origin=dict(const='observed'),ref=observed_ref,roles=ROLES))
    new=obj(dict(origin=dict(const='new'),key=dict(STRING,**({'not':dict(enum=known)} if known else {})),
        category_id=dict(type='integer',enum=sorted(ELIGIBLE)),description=STRING,reason=STRING,
        roles=dict(ROLES,minItems=1),size_m=SIZE,yaw_deg=NUMBER,
        placement=dict(oneOf=[free,supported]),facing_ref=dict(type=['string','null'])),
        required=['origin','key','category_id','description','reason','roles','size_m','yaw_deg','placement'])
    properties=dict(world_reason=STRING,instances=arr(dict(oneOf=[observed,new])))
    if stage=='compiled_world_review':
        properties.update(review_notes=STRING,aliases=arr(ALIAS))
        return obj(properties,required=['world_reason','instances','review_notes'])
    if stage!='joint_world_configuration':raise ValueError('Unknown stage '+stage)
    return obj(properties)


def configuration_answer(value,observed,functional=None,previous=None,hfov=90.):
    context=dict(observed=[dict(id=o['track_id']) for o in observed['objects']],hfov=hfov)
    validate_wire(value,output_schema('compiled_world_review' if previous is not None else 'joint_world_configuration',dict(B=context)))
    fixed={o['track_id']:o for o in observed['objects']};old={o['id']:o for o in (previous or {}).get('objects',[])}
    local={};used=set(fixed)|set(old);objects=[];bindings={};next_id=0
    def add_roles(ref,roles):
        target=bindings.setdefault(ref,[])
        for role in roles:
            if role not in target:target.append(deepcopy(role))
    for row in value['instances']:
        if row['origin']=='observed':
            add_roles(row['ref'],row['roles']);continue
        key=row['key']
        if key in fixed or key in local:raise ValueError('A NEW key must be unique and must not redefine an observed ID; use origin=observed and ref for O: '+key)
        if key in old:oid=key
        else:
            while f'hidden_{next_id:03d}' in used:next_id+=1
            oid=f'hidden_{next_id:03d}';next_id+=1;used.add(oid)
        local[key]=oid
        size=geometry.size_answer(dict(size_m=row['size_m']))['size_m']
        pose=deepcopy(row['placement'])
        if pose['kind']=='free':
            geometry.pose_answer(dict(pose,yaw_deg=row['yaw_deg']),hfov)
        if not geometry.number(row['yaw_deg']):raise ValueError('yaw_deg must be finite')
        objects.append(dict(id=oid,category_id=row['category_id'],description=row['description'],reason=row['reason'],
            roles=deepcopy(row['roles']),size_m=size,yaw_deg=row['yaw_deg'],placement=pose,facing_ref=row.get('facing_ref')))
    current={o['id'] for o in objects};known=set(fixed)|current|set(old)
    def resolve(raw):
        if raw in local:return local[raw]
        if raw in known:return raw
        raise ValueError('Unknown instance reference '+str(raw)+'; available observed IDs '+str(sorted(fixed))+
            ' and current new keys '+str(list(local))+'. Do not invent missing visible IDs.')
    aliases={};alias_rows=[]
    for row in value.get('aliases',[]):
        a,b=resolve(row['duplicate_id']),resolve(row['canonical_id'])
        if a in fixed or a==b or a in aliases:raise ValueError('An alias must identify one NEW duplicate and a different known physical instance')
        aliases[a]=b;alias_rows.append(dict(duplicate_id=a,canonical_id=b,reason=row['reason']))
    def follow(ref):
        seen=set()
        while ref in aliases:
            if ref in seen:raise ValueError('Cyclic same-instance aliases')
            seen.add(ref);ref=aliases[ref]
        if ref not in current|set(fixed):raise ValueError('Reference targets an omitted instance: '+ref)
        return ref
    for a in aliases:follow(a)
    missing=set(old)-current-set(aliases)
    if missing:raise ValueError('Review must retain previous NEW IDs or explicitly identify same-instance aliases: '+str(sorted(missing)))
    bank={o['id']:o for o in objects}
    for src in aliases:
        original=bank.get(src,old.get(src));dest=follow(src)
        if original is None:continue
        if dest in fixed:add_roles(dest,original['roles'])
        else:
            for role in original['roles']:
                if role not in bank[dest]['roles']:bank[dest]['roles'].append(deepcopy(role))
    objects=[o for o in objects if o['id'] not in aliases]
    for o in objects:
        if o['placement']['kind']=='on_top':
            support=follow(resolve(o['placement']['support_ref']))
            if support==o['id']:raise ValueError('An object cannot support itself: '+support)
            o['placement']['support_ref']=support
        if o['facing_ref'] is not None:
            o['facing_ref']=follow(resolve(o['facing_ref']))
            if o['facing_ref']==o['id']:raise ValueError('An object cannot face itself')
    support={o['id']:o['placement']['support_ref'] for o in objects if o['placement']['kind']=='on_top'}
    for oid in support:
        trail=[];node=oid
        while node in support:
            if node in trail:raise ValueError('Cyclic support references: '+' -> '.join(trail+[node]))
            trail.append(node);node=support[node]
    order={oid:i for i,oid in enumerate(list(old)+[o['id'] for o in objects if o['id'] not in old])}
    objects.sort(key=lambda o:order[o['id']])
    return dict(world_reason=value['world_reason'],objects=objects,observed_roles=[dict(ref=k,roles=v) for k,v in bindings.items()],
        aliases=alias_rows,review_notes=value.get('review_notes','initial joint world configuration'))


def model_configuration(config):
    return dict(world_reason=config['world_reason'],instances=[dict(origin='observed',**deepcopy(b)) for b in config['observed_roles']]+
        [dict(origin='new',key=o['id'],**{k:deepcopy(v) for k,v in o.items() if k!='id'}) for o in config['objects']])


def compile_world(observed,config,hfov,image_size):
    state=deepcopy(observed);state['scope']='full';fixed={o['track_id']:o for o in observed['objects']}
    spec={o['id']:o for o in config['objects']};yaws={k:o['yaw_deg'] for k,o in spec.items()}
    sizes={k:yaw_size(o['size_m'],yaws[k]) for k,o in spec.items()};clipped=set();certificates={}
    def positions_for_current_yaw():
        positions={k:list(o['center_local_m']['value']) for k,o in fixed.items()}
        def place(oid):
            if oid in positions:return positions[oid]
            o=spec[oid];p=o['placement']
            if p['kind']=='free':
                pose=dict(p,yaw_deg=yaws[oid]);actual,certificate=geometry.realize(o['size_m'],pose,hfov)
                positions[oid]=actual['center'];certificates[oid]=certificate
            else:
                host=p['support_ref'];hc=place(host)
                hs=sizes[host] if host in spec else fixed[host]['size_aabb_local_m']['value']
                offsets=list(p.get('offset_xz',[0.,0.]))
                for i,k in enumerate((0,2)):
                    limit=(hs[k]-sizes[oid][k])/2
                    if limit>=0:
                        actual=min(max(offsets[i],-limit),limit)
                        if abs(actual-offsets[i])>1e-8:clipped.add(oid)
                        offsets[i]=actual
                positions[oid]=[hc[0]+offsets[0],hc[1]+(hs[1]+sizes[oid][1])/2,hc[2]+offsets[1]]
            return positions[oid]
        for oid in spec:place(oid)
        return positions
    positions=positions_for_current_yaw()
    for _ in range(8):
        before=deepcopy(positions)
        for oid,o in spec.items():
            target=o['facing_ref']
            if target is None:continue
            a,b=positions[oid],positions[target];dx,dz=b[0]-a[0],b[2]-a[2]
            if math.hypot(dx,dz)>1e-8:
                yaws[oid]=math.degrees(math.atan2(dx,dz));sizes[oid]=yaw_size(o['size_m'],yaws[oid])
        # Recompute the full outside-view bound AFTER facing changes the footprint.
        positions=positions_for_current_yaw()
        if max((math.dist(before[k],positions[k]) for k in spec),default=0.)<1e-7:break
    groups={}
    def register(ref,roles):
        for role in roles:
            g=groups.setdefault(role['group'],dict(key=role['group'],activity=role['group'],members=[]))
            member=dict(ref=ref,role=role['role'])
            if member not in g['members']:g['members'].append(member)
    for binding in config['observed_roles']:register(binding['ref'],binding['roles'])
    for oid,o in spec.items():
        register(oid,o['roles']);label=vocabulary()['categories'][str(o['category_id'])]
        state['objects'].append(dict(track_id=oid,raw_category=label,description=o['description'],object_type=label,
            dataset_category_label=label,category_id=field(o['category_id'],'joint_dataset_category_selection'),
            center_local_m=field(positions[oid],'typed_free_or_support_placement'),
            size_aabb_local_m=field(sizes[oid],'intrinsic_size_and_final_yaw'),
            intrinsic_size_m=field(o['size_m'],'joint_approximate_size'),
            orientation_yaw_camera_deg=field(yaws[oid],'approximate_yaw_and_facing'),
            bbox2d_visible_xyxy_norm=field(None,reason='unobserved_instance_hypothesis'),
            in_primary_room=field(None,reason='unknown_room_boundary'),local_evidence='unobserved',
            functional_group_id=o['roles'][0]['group'],functional_roles=deepcopy(o['roles']),functional_reason=o['reason'],visual_color='#e88c13'))
    frozen_observation(observed,state);validate_graph(state)
    bank={o['track_id']:o for o in state['objects']};measurements=[];intents=[]
    for oid,o in spec.items():
        a=bank[oid];ac,az=a['center_local_m']['value'],a['size_aabb_local_m']['value']
        if o['placement']['kind']=='on_top':
            host=o['placement']['support_ref'];b=bank[host];bc,bz=b['center_local_m']['value'],b['size_aabb_local_m']['value']
            contact=ac[1]-az[1]/2-bc[1]-bz[1]/2
            overhang=[max(0.,abs(ac[k]-bc[k])+(az[k]-bz[k])/2) for k in (0,2)]
            rel=dict(type='on_top',a=oid,b=host,reason=o['reason']);intents.append(rel)
            measurements.append(dict(rel,movable=True,adjustable=True,residual=dict(contact_y_m=contact,overhang_xz_m=overhang),
                satisfied=abs(contact)<1e-5 and max(overhang)<1e-5,interpretation='camera-Y box-top approximation, not certified surface or gravity'))
        if o['facing_ref'] is not None:
            b=o['facing_ref'];bc=positions[b];dx,dz=bc[0]-ac[0],bc[2]-ac[2]
            error=abs((yaws[oid]-math.degrees(math.atan2(dx,dz))+180)%360-180) if math.hypot(dx,dz)>1e-8 else None
            rel=dict(type='facing',a=oid,b=b,reason=o['reason']);intents.append(rel)
            measurements.append(dict(rel,movable=True,adjustable=True,residual=dict(yaw_error_deg=error),satisfied=error is not None and error<1.))
    geometric=geometry.review(observed,state['objects'][len(observed['objects']):],hfov,image_size)
    audit=dict(observed_preserved=True,new_categories_valid=True,finite_geometry=True,
        unmapped_observed_ids=[o['track_id'] for o in observed['objects'] if not o['category_id']['valid']],
        retained_new_ids=list(spec),compiled_relations=measurements,relation_intents=intents,
        unresolved_movable_relations=[r for r in measurements if not r['satisfied']],
        support_footprint_clamped_ids=sorted(clipped),geometry_advisory=geometric,
        free_placement_certificates=certificates,objects_removed_by_geometry=[],geometry_is_advisory=True,
        gravity_verified=False,floor_verified=False,semantics_verified=False,physical_validity_verified=False)
    state.update(functional_compositions=list(groups.values()),observed_functional_roles=deepcopy(config['observed_roles']),
        intended_relations=intents,relation_measurements=measurements)
    return state,audit


def preview_packet(state,audit):
    return dict(new_instances=[dict(id=o['track_id'],description=o['description'],category_id=o['category_id']['value'],
        center_m=o['center_local_m']['value'],size_aabb_m=o['size_aabb_local_m']['value'],
        yaw_deg=o['orientation_yaw_camera_deg']['value'],roles=o['functional_roles']) for o in state['objects'] if o['track_id'] in audit['retained_new_ids']],
        observed_ids_already_in_world=[o['track_id'] for o in state['objects'] if o['local_evidence']=='visible'],
        new_instances_intersecting_input_view=audit['geometry_advisory']['blocking_visibility_ids'],
        relation_measurements=audit['compiled_relations'],geometry_advisory=audit['geometry_advisory'],
        interpretation='Hypothesized state for review, not new visual evidence; task is unseen surrounding content, not visible re-description')
