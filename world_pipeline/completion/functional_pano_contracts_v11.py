"""One functional world, program-assigned identity, one camera coordinate frame.

Groups describe functional membership, never another coordinate transform.
Polar distances are centre distances; bottom_y is a camera-Y box bottom,
not a known floor. Relations act on explicit physical parents only.
"""
from collections import defaultdict
from copy import deepcopy
import math

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from ..common import ELIGIBLE, field, finite_vector, validate_graph
from .assembly_taxonomy import vocabulary
from . import flat_world_geometry

KIND='functional_camera_polar_relations_v11'
PARENTS={'F':[],'C':['F'],'X':['C']}


def obj(p, required=None):return dict(type='object',properties=p,required=list(p if required is None else required),additionalProperties=False)
def arr(v):return dict(type='array',items=v)
S=dict(type='string',minLength=1,pattern=r'\S');N=dict(type='number');REF=dict(type=['string','null'])
V2=dict(type='array',items=N,minItems=2,maxItems=2)
SIZE=dict(type='array',items=dict(type='number',exclusiveMinimum=0),minItems=3,maxItems=3)
F_SCHEMA=obj(dict(scene_use=S,visual_basis=arr(obj(dict(observed_ids=arr(S),cue=S))),unseen_organization=S,
    activity_groups=arr(obj(dict(activity=S,organization=S,observed_anchor_ids=arr(S)))),assumptions=arr(S),visible_omissions=dict(type='string')))
GROUP=obj(dict(activity=S,reason=S,function_ref=dict(type=['integer','null'],minimum=0),members=arr(obj(dict(ref=S,role=S)))))
PLACEMENT=dict(oneOf=[
    obj(dict(mode=dict(const='polar'),azimuth_deg=dict(type='number',minimum=-180,maximum=180),
             distance_m=dict(type='number',exclusiveMinimum=0),bottom_y_m=N)),
    obj(dict(mode=dict(const='on_top'),parent_ref=S,offset_xz_m=V2)),
    obj(dict(mode=dict(const='beside'),parent_ref=S,side=dict(enum=['left','right','front','back']),
             gap_m=dict(type='number',minimum=0),shift_m=N))])
ENTITY=obj(dict(category_id=dict(type='integer',enum=sorted(ELIGIBLE)),description=S,reason=S,
    group_ref=REF,role=S,size_m=SIZE,yaw_deg=N,facing_ref=REF,placement=PLACEMENT))
C_SCHEMA=obj(dict(world_reason=S,groups=arr(GROUP),objects=arr(ENTITY)))
def operation(kind, fields):return obj(dict(type=dict(const=kind),id=S,reason=S,**fields))
ACTION=dict(oneOf=[operation('place',dict(placement=PLACEMENT)),operation('orient',dict(yaw_deg=N,facing_ref=REF)),
    operation('resize',dict(size_m=SIZE)),operation('alias',dict(canonical_id=S)),operation('regroup',dict(group_ref=REF))])
R_SCHEMA=obj(dict(review_notes=S,additional_groups=arr(GROUP),additional_objects=arr(ENTITY),actions=arr(ACTION)))
SCHEMAS=dict(functional_organization=F_SCHEMA,joint_world_configuration=C_SCHEMA,compiled_world_review=R_SCHEMA)
for _s in SCHEMAS.values():Draft202012Validator.check_schema(_s)


def wire(v,schema):
    error=best_match(list(Draft202012Validator(schema).iter_errors(v)))
    if error:
        prefix=[]
        # For tagged placements/actions show the error in the selected branch,
        # rather than hiding a missing field behind "not valid under oneOf".
        while error.validator=='oneOf' and isinstance(error.instance,dict):
            tag=next((k for k in ('mode','type') if k in error.instance),None)
            branches=[b for b in error.schema['oneOf'] if tag and b.get('properties',{}).get(tag,{}).get('const')==error.instance[tag]]
            if len(branches)!=1:break
            child=best_match(list(Draft202012Validator(branches[0]).iter_errors(error.instance)))
            if child is None:break
            prefix+=list(error.absolute_path);error=child
        path='$'+''.join('['+str(p)+']' if isinstance(p,int) else '.'+p for p in prefix+list(error.absolute_path))
        raise ValueError(path+': '+error.message)
    def finite(x):
        if isinstance(x,float) and not math.isfinite(x):raise ValueError('Nonfinite number')
        if isinstance(x,dict):
            for q in x.values():finite(q)
        elif isinstance(x,list):
            for q in x:finite(q)
    finite(v);return v


def frozen(observed,state):
    if state['frame']!=observed['frame'] or state['objects'][:len(observed['objects'])]!=observed['objects']:
        raise ValueError('Observed objects/camera frame changed')


def functional_answer(value,observed):
    wire(value,F_SCHEMA);known={o['track_id'] for o in observed['objects']}
    for row in value['visual_basis']+value['activity_groups']:
        refs=row.get('observed_ids',row.get('observed_anchor_ids'))
        if set(refs)-known:raise ValueError('Evidence must use exact original observed IDs; available='+str(sorted(known)))
    return deepcopy(value)


def _records(groups,objects,observed,previous=None,addition=False):
    previous=previous or dict(groups=[],objects=[])
    ng=max([int(g['id'].split('_')[-1]) for g in previous['groups']]+[-1])+1
    no=max([int(o['id'].split('_')[-1]) for o in previous['objects']]+[-1])+1
    gs=[dict(deepcopy(g),id=f'grp_{ng+i:03d}') for i,g in enumerate(groups)]
    os=[dict(deepcopy(o),id=f'hidden_{no+i:03d}') for i,o in enumerate(objects)]
    if len(os)+len(previous['objects'])>128:raise ValueError('Response capacity exceeded; never silently truncate')
    gm={('ag' if addition else 'g')+str(i):g['id'] for i,g in enumerate(gs)}
    om={('a' if addition else 'n')+str(i):o['id'] for i,o in enumerate(os)}
    known_o={o['track_id'] for o in observed['objects']}|{o['id'] for o in previous['objects']}|set(om.values())
    known_g={g['id'] for g in previous['groups']}|set(gm.values())
    def ref(v,groups=False):
        if v is None:return None
        value=(gm if groups else om).get(v,v)
        if value not in (known_g if groups else known_o):raise ValueError('Unknown reference '+repr(v)+'; available='+str(sorted((known_g|set(gm)) if groups else (known_o|set(om)))))
        return value
    def placement(p):
        p=deepcopy(p)
        if 'parent_ref' in p:p['parent_ref']=ref(p['parent_ref'])
        return p
    for g in gs:
        for m in g['members']:m['ref']=ref(m['ref'])
    for o in os:
        o['group_ref']=ref(o['group_ref'],True);o['facing_ref']=ref(o['facing_ref']);o['placement']=placement(o['placement'])
    return gs,os,ref,placement


def validate(config,observed,functional):
    obs={o['track_id'] for o in observed['objects']};bank={o['id']:o for o in config['objects']};groups={g['id'] for g in config['groups']}
    if len(bank)!=len(config['objects']) or len(groups)!=len(config['groups']) or set(bank)&obs:raise ValueError('Duplicate world ID')
    for g in config['groups']:
        f=g['function_ref']
        if f is not None and not 0<=f<len(functional['activity_groups']):raise ValueError('function_ref is a zero-based F activity index or null')
        if any(m['ref'] not in obs|set(bank) for m in g['members']):raise ValueError('Unknown group member')
    for o in bank.values():
        if o['group_ref'] is not None and o['group_ref'] not in groups:raise ValueError('Unknown functional group')
        if str(o['category_id']) not in vocabulary()['categories']:raise ValueError('Category not in pinned dataset table')
        refs=[o['facing_ref'],o['placement'].get('parent_ref')]
        if any(r is not None and (r not in obs|set(bank) or r==o['id']) for r in refs):raise ValueError('Unknown or self physical reference')
    done=set()
    def visit(oid,stack):
        if oid in obs or oid in done:return
        if oid in stack:raise ValueError('Cyclic primary placement dependencies')
        parent=bank[oid]['placement'].get('parent_ref')
        if parent:visit(parent,stack|{oid})
        done.add(oid)
    for oid in bank:visit(oid,set())
    return config


def proposal_answer(value,observed,functional):
    wire(value,C_SCHEMA);groups,objects,*_=_records(value['groups'],value['objects'],observed)
    return validate(dict(world_reason=value['world_reason'],groups=groups,objects=objects,aliases=[],review_notes='initial'),observed,functional)


def apply_review(value,initial,observed,functional):
    wire(value,R_SCHEMA)
    gs,os,ref,placement=_records(value['additional_groups'],value['additional_objects'],observed,initial,True)
    result=deepcopy(initial);result['groups'].extend(gs);result['objects'].extend(os)
    bank={o['id']:o for o in result['objects']};aliases={};reasons={}
    for a in value['actions']:
        oid=ref(a['id'])
        if oid not in bank:raise ValueError('Actions may modify only NEW instances, never O')
        o=bank[oid];kind=a['type']
        if kind=='place':o['placement']=placement(a['placement'])
        elif kind=='orient':o['yaw_deg']=a['yaw_deg'];o['facing_ref']=ref(a['facing_ref'])
        elif kind=='resize':o['size_m']=list(a['size_m'])
        elif kind=='regroup':o['group_ref']=ref(a['group_ref'],True)
        elif kind=='alias':
            if oid in aliases:raise ValueError('Repeated alias source')
            aliases[oid]=ref(a['canonical_id']);reasons[oid]=a['reason']
    def canonical(oid):
        seen=set()
        while oid in aliases:
            if oid in seen:raise ValueError('Cyclic identity aliases')
            seen.add(oid);oid=aliases[oid]
        return oid
    for oid in aliases:canonical(oid)
    groups={g['id']:g for g in result['groups']}
    for o in result['objects']:
        if o['group_ref']:groups[o['group_ref']]['members'].append(dict(ref=canonical(o['id']),role=o['role']))
    result['objects']=[o for o in result['objects'] if o['id'] not in aliases]
    for o in result['objects']:
        o['facing_ref']=canonical(o['facing_ref'])
        if 'parent_ref' in o['placement']:o['placement']['parent_ref']=canonical(o['placement']['parent_ref'])
    for g in result['groups']:
        members={(canonical(m['ref']),m['role']) for m in g['members']}
        g['members']=[dict(ref=r,role=role) for r,role in sorted(members)]
    result['aliases']=[dict(duplicate_id=oid,canonical_id=canonical(oid),reason=reasons[oid]) for oid in aliases]
    result['review_notes']=value['review_notes']
    return validate(result,observed,functional)


def aabb(size,yaw):
    w,h,d=size;t=math.radians(yaw)
    return [abs(math.cos(t))*w+abs(math.sin(t))*d,h,abs(math.sin(t))*w+abs(math.cos(t))*d]


def _support_offsets(specs,obs):
    """Only repair identical on_top offsets on the SAME host; no world packing.

    Candidate points are rectangle contact coordinates, not sampled worlds.
    Never resize/remove an object if the proxy support cannot accommodate it.
    """
    offsets={};events=[];hosts=defaultdict(list)
    size=lambda oid:aabb(specs[oid]['size_m'],specs[oid]['yaw_deg']) if oid in specs else obs[oid]['size_aabb_local_m']['value']
    for o in specs.values():
        if o['placement']['mode']=='on_top':hosts[o['placement']['parent_ref']].append(o)
    for host,items in hosts.items():
        hs=size(host);used=[]
        counts=defaultdict(int)
        for o in items:counts[tuple(o['placement']['offset_xz_m'])]+=1
        # Preserve already distinct requested placements while resolving ties.
        for o in items:
            p=o['placement']['offset_xz_m']
            if counts[tuple(p)]==1:used.append((list(p),size(o['id'])))
        for o in sorted(items,key=lambda q:q['id']):
            oid=o['id'];wanted=list(o['placement']['offset_xz_m']);s=size(oid);chosen=wanted[:]
            if counts[tuple(wanted)]==1:offsets[oid]=chosen;continue
            def overlaps(p):return any(abs(p[0]-q[0])<(s[0]+sz[0])/2-1e-8 and abs(p[1]-q[1])<(s[2]+sz[2])/2-1e-8 for q,sz in used)
            if counts[tuple(wanted)]>1 and overlaps(wanted):
                bx=(hs[0]-s[0])/2;bz=(hs[2]-s[2])/2
                xs={wanted[0],0.,-bx,bx};zs={wanted[1],0.,-bz,bz}
                for q,sz in used:
                    xs.update([q[0]-(sz[0]+s[0])/2,q[0]+(sz[0]+s[0])/2])
                    zs.update([q[1]-(sz[2]+s[2])/2,q[1]+(sz[2]+s[2])/2])
                candidates=[(x,z) for x in xs for z in zs if bx>=0 and bz>=0 and abs(x)<=bx+1e-8 and abs(z)<=bz+1e-8 and not overlaps((x,z))]
                if candidates:chosen=list(min(candidates,key=lambda p:((p[0]-wanted[0])**2+(p[1]-wanted[1])**2,p[0],p[1])))
                events.append(dict(id=oid,parent=host,requested_offset_xz_m=wanted,used_offset_xz_m=chosen,
                    adjusted=chosen!=wanted,scope='identical declared top placements only; preliminary yaw AABB proxy'))
            offsets[oid]=chosen;used.append((chosen,s))
    return offsets,events


def compile_world(observed,config,hfov,image_size):
    state=deepcopy(observed);state['scope']='full';obs={o['track_id']:o for o in observed['objects']}
    specs={o['id']:o for o in config['objects']};centers={};visiting=set();offsets,packing=_support_offsets(specs,obs)
    def size(oid):return aabb(specs[oid]['size_m'],specs[oid]['yaw_deg']) if oid in specs else obs[oid]['size_aabb_local_m']['value']
    def position(oid):
        if oid in obs:return obs[oid]['center_local_m']['value']
        if oid in centers:return centers[oid]
        if oid in visiting:raise ValueError('Cyclic placement')
        visiting.add(oid);o=specs[oid];p=o['placement'];s=size(oid)
        if p['mode']=='polar':
            t=math.radians(p['azimuth_deg']);r=p['distance_m']
            c=[r*math.sin(t),p['bottom_y_m']+s[1]/2,r*math.cos(t)]
        else:
            host=p['parent_ref'];hc=position(host);hs=size(host)
            if not finite_vector(hc,3) or not finite_vector(hs,3):raise ValueError('Explicit physical parent lacks metric geometry')
            if p['mode']=='on_top':
                dx,dz=offsets[oid];c=[hc[0]+dx,hc[1]+(hs[1]+s[1])/2,hc[2]+dz]
            else:
                side=p['side'];axis=0 if side in ('left','right') else 2;cross=2 if axis==0 else 0
                sign=-1 if side in ('left','back') else 1
                c=list(hc);c[axis]+=sign*((hs[axis]+s[axis])/2+p['gap_m']);c[cross]+=p['shift_m']
                c[1]=hc[1]-hs[1]/2+s[1]/2
        if not finite_vector(c,3):raise ValueError('Nonfinite compiled position')
        visiting.remove(oid);centers[oid]=c;return c
    for oid in specs:position(oid)
    yaw={};degenerate=[]
    for oid,o in specs.items():
        angle=o['yaw_deg']
        if o['facing_ref']:
            target=position(o['facing_ref']);dx,dz=target[0]-centers[oid][0],target[2]-centers[oid][2]
            if math.hypot(dx,dz)>1e-8:angle=math.degrees(math.atan2(dx,dz))
            else:degenerate.append(oid)
        yaw[oid]=(angle+180)%360-180
        label=vocabulary()['categories'][str(o['category_id'])]
        state['objects'].append(dict(track_id=oid,raw_category=label,description=o['description'],object_type=label,
            dataset_category_label=label,category_id=field(o['category_id'],'pinned_training_category'),
            center_local_m=field(centers[oid],'single_camera_coordinate_program'),size_aabb_local_m=field(aabb(o['size_m'],yaw[oid]),'final_yaw_AABB'),
            intrinsic_size_m=field(list(o['size_m']),'approximate_full_size'),orientation_yaw_camera_deg=field(yaw[oid],'camera_yaw'),
            bbox2d_visible_xyxy_norm=field(None,reason='unobserved_hypothesis'),in_primary_room=field(None,reason='unknown_room_boundary'),
            local_evidence='unobserved',functional_group_id=o['group_ref'],functional_role=o['role'],functional_reason=o['reason']))
    frozen(observed,state);validate_graph(state);actual={o['track_id']:o for o in state['objects']};relations=[]
    for oid,o in specs.items():
        p=o['placement'];c=centers[oid];s=actual[oid]['size_aabb_local_m']['value']
        if p['mode']!='polar':
            h=actual[p['parent_ref']];hc=h['center_local_m']['value'];hs=h['size_aabb_local_m']['value']
            if p['mode']=='on_top':
                gap=c[1]-s[1]/2-hc[1]-hs[1]/2
                contact=all(min(c[k]+s[k]/2,hc[k]+hs[k]/2)>max(c[k]-s[k]/2,hc[k]-hs[k]/2) for k in (0,2))
                relations.append(dict(type='on_top',a=oid,b=p['parent_ref'],vertical_gap_m=gap,xz_contact_proxy=contact,
                    satisfied=abs(gap)<1e-6 and contact,requested_offset_xz_m=p['offset_xz_m'],used_offset_xz_m=offsets[oid]))
            else:
                axis=0 if p['side'] in ('left','right') else 2;sign=-1 if p['side'] in ('left','back') else 1
                gap=sign*(c[axis]-hc[axis])-(s[axis]+hs[axis])/2
                level=(c[1]-s[1]/2)-(hc[1]-hs[1]/2)
                relations.append(dict(type='beside',a=oid,b=p['parent_ref'],actual_gap_m=gap,bottom_level_error_m=level,
                    satisfied=gap>=-1e-6 and abs(level)<1e-6,final_yaw_can_change_proxy_gap=True))
        if o['facing_ref']:relations.append(dict(type='facing',a=oid,b=o['facing_ref'],satisfied=oid not in degenerate))
    geometry=flat_world_geometry.review(observed,state['objects'][len(observed['objects']):],hfov,image_size)
    geometry['dependencies_predicted']=bool(relations);coincident=[]
    values=list(actual.values());new=set(specs)
    for i,a in enumerate(values):
        for b in values[i+1:]:
            if a['track_id'] not in new and b['track_id'] not in new:continue
            ca,cb=a['center_local_m']['value'],b['center_local_m']['value']
            if finite_vector(ca,3) and finite_vector(cb,3) and math.dist(ca,cb)<1e-6:coincident.append(dict(a=a['track_id'],b=b['track_id']))
    groups=deepcopy(config['groups'])
    for o in config['objects']:
        if o['group_ref']:
            g=next(g for g in groups if g['id']==o['group_ref']);member=dict(ref=o['id'],role=o['role'])
            if member not in g['members']:g['members'].append(member)
    audit=dict(observed_preserved=True,new_categories_valid=True,finite_geometry=True,
        compiled_relations=relations,unresolved_relations=[r for r in relations if not r['satisfied']],
        geometry_advisory=geometry,coincident_centers=coincident,functional_memberships=groups,support_packing=packing,
        objects_removed_by_geometry=[],geometry_is_advisory=True,gravity_verified=False,floor_verified=False,
        semantics_verified=False,physical_validity_verified=False)
    return state,audit
