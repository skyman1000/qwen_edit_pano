"""One functional world of camera-axis AABBs; no predicted object orientation.

Groups express membership, never coordinate transforms. Only an explicit physical
support parent affects another instance's coordinates. Observed records are fixed.
"""
from copy import deepcopy
import math

from ..common import ELIGIBLE, field, validate_graph
from .assembly_taxonomy import vocabulary
from .functional_pano_contracts_v11 import obj, arr, wire, S, N, V2
from .functional_pano_contracts_v6 import functional_answer, frozen_observation
from . import flat_world_geometry

KIND = 'functional_compositions_camera_AABB_v6_2'
PLACEMENT = dict(oneOf=[
    obj(dict(mode=dict(const='view'), view_side=dict(enum=['left','right','rear']),
             along_m=N, clearance_m=dict(type='number',minimum=0), center_y_m=N)),
    obj(dict(mode=dict(const='on_top'), parent_ref=S, offset_xz_m=V2)),
])
SIZE = dict(type='array',items=dict(type='number',exclusiveMinimum=0),minItems=3,maxItems=3)
GROUP = obj(dict(key=S,activity=S,reason=S,function_ref=dict(type=['integer','null'],minimum=0),
                 members=arr(obj(dict(ref=S,role=S)))))
ENTITY = obj(dict(key=S,category_id=dict(type='integer',enum=sorted(ELIGIBLE)),
    description=S,group_ref=dict(type=['string','null']),role=S,reason=S,
    size_m=SIZE,placement=PLACEMENT))
C_SCHEMA = obj(dict(world_reason=S,groups=arr(GROUP),objects=arr(ENTITY)))
UPDATE = obj(dict(id=S,reason=S,category_id=dict(type='integer',enum=sorted(ELIGIBLE)),
    description=S,group_ref=dict(type=['string','null']),role=S,size_m=SIZE,placement=PLACEMENT),
    required=['id','reason'])
UPDATE['minProperties'] = 3
R_SCHEMA = obj(dict(review_notes=S,additional_groups=arr(GROUP),additional_objects=arr(ENTITY),
    updates=arr(UPDATE),aliases=arr(obj(dict(duplicate_id=S,canonical_id=S,reason=S)))))


def schema_for(stage, observed):
    if stage=='joint_world_configuration':return deepcopy(C_SCHEMA)
    if stage=='compiled_world_review':return deepcopy(R_SCHEMA)
    ids=[o['track_id'] for o in observed['objects']]
    refs=arr(dict(type='string',enum=ids) if ids else False)
    return obj(dict(scene_use=S,visual_basis=arr(obj(dict(observed_ids=refs,cue=S))),
        unseen_organization=S,activity_groups=arr(obj(dict(activity=S,organization=S,observed_anchor_ids=refs))),
        assumptions=arr(S),visible_omissions=S))


def functional(value, observed):
    wire(value,schema_for('functional_organization',observed))
    return functional_answer(value,observed)


def _records(raw_groups, raw_objects, observed, previous=None):
    previous=previous or dict(groups=[],objects=[])
    gs=deepcopy(raw_groups);os=deepcopy(raw_objects)
    known_o={o['track_id'] for o in observed['objects']}|{o['id'] for o in previous['objects']}
    known_g={g['id'] for g in previous['groups']}
    def assign(rows,known,prefix,prior):
        keys=[r['key'] for r in rows]
        if len(set(keys))!=len(keys) or set(keys)&known:
            raise ValueError('Local keys must be unique in this response and distinct from existing IDs: '+str(keys))
        start=max([int(r['id'].rsplit('_',1)[1]) for r in prior]+[-1])+1
        table={k:f'{prefix}_{start+i:03d}' for i,k in enumerate(keys)}
        for r in rows:r['id']=table[r['key']]
        return table
    gm=assign(gs,known_g,'grp',previous['groups'])
    om=assign(os,known_o,'hidden',previous['objects'])
    def ref(value,group=False):
        if value is None:return None
        mapped=(gm if group else om).get(value,value)
        known=(known_g|set(gm.values())) if group else (known_o|set(om.values()))
        if mapped not in known:
            raise ValueError('Unknown '+('group' if group else 'physical instance')+' reference '+repr(value)+'; available='+str(sorted(known)))
        return mapped
    def placement(p):
        p=deepcopy(p)
        if 'parent_ref' in p:p['parent_ref']=ref(p['parent_ref'])
        return p
    for g in gs:
        for m in g['members']:m['ref']=ref(m['ref'])
    for o in os:
        o['group_ref']=ref(o['group_ref'],True)
        o['placement']=placement(o['placement'])
    return gs,os,ref,placement


def validate(config,observed,functional):
    bank={o['id']:o for o in config['objects']}
    obs={o['track_id'] for o in observed['objects']}
    groups={g['id'] for g in config['groups']}
    if len(bank)!=len(config['objects']) or len(groups)!=len(config['groups']) or set(bank)&obs:
        raise ValueError('Duplicate instance/group identity')
    for g in config['groups']:
        f=g['function_ref']
        if f is not None and not 0<=f<len(functional['activity_groups']):raise ValueError('Unknown F.activity_groups index')
        if any(m['ref'] not in obs|set(bank) for m in g['members']):raise ValueError('Unknown composition member')
    for o in bank.values():
        if o['group_ref'] is not None and o['group_ref'] not in groups:raise ValueError('Unknown composition ID')
        if str(o['category_id']) not in vocabulary()['categories']:raise ValueError('Class absent from dataset table')
        parent=o['placement'].get('parent_ref')
        if parent is not None and (parent==o['id'] or parent not in obs|set(bank)):
            raise ValueError('Invalid support parent for '+o['id']+': '+str(parent)+'; use another physical instance')
    done=set()
    def visit(oid,stack):
        if oid in obs or oid in done:return
        if oid in stack:raise ValueError('Cyclic support dependencies: '+str(sorted(stack|{oid})))
        parent=bank[oid]['placement'].get('parent_ref')
        if parent:visit(parent,stack|{oid})
        done.add(oid)
    for oid in bank:visit(oid,set())
    return config


def proposal(value,observed,functional):
    wire(value,C_SCHEMA)
    gs,os,*_=_records(value['groups'],value['objects'],observed)
    return validate(dict(world_reason=value['world_reason'],groups=gs,objects=os,aliases=[],review_notes='initial'),observed,functional)


def review(value,initial,observed,functional):
    wire(value,R_SCHEMA)
    gs,os,ref,placement=_records(value['additional_groups'],value['additional_objects'],observed,initial)
    result=deepcopy(initial);result['groups']+=gs;result['objects']+=os
    bank={o['id']:o for o in result['objects']};changed=set()
    for update in value['updates']:
        oid=ref(update['id'])
        if oid not in bank:raise ValueError('Only inferred instances may be updated; O is frozen: '+str(oid))
        if oid in changed:raise ValueError('Combine updates for the same instance: '+oid)
        changed.add(oid)
        for k,v in update.items():
            if k in ('id','reason'):continue
            bank[oid][k]=placement(v) if k=='placement' else ref(v,True) if k=='group_ref' else deepcopy(v)
    aliases={};reasons={}
    for a in value['aliases']:
        source,target=ref(a['duplicate_id']),ref(a['canonical_id'])
        if source not in bank or source==target or source in aliases:raise ValueError('Alias requires one inferred duplicate and a different known instance')
        aliases[source]=target;reasons[source]=a['reason']
    def canonical(oid):
        seen=set()
        while oid in aliases:
            if oid in seen:raise ValueError('Cyclic aliases')
            seen.add(oid);oid=aliases[oid]
        return oid
    for oid in aliases:canonical(oid)
    # Carry membership across explicit identity merges; never merge by class/name.
    gb={g['id']:g for g in result['groups']}
    for o in result['objects']:
        if o['group_ref']:gb[o['group_ref']]['members'].append(dict(ref=canonical(o['id']),role=o['role']))
    result['objects']=[o for o in result['objects'] if o['id'] not in aliases]
    for o in result['objects']:
        if 'parent_ref' in o['placement']:o['placement']['parent_ref']=canonical(o['placement']['parent_ref'])
    for g in result['groups']:
        g['members']=[dict(ref=r,role=role) for r,role in sorted({(canonical(m['ref']),m['role']) for m in g['members']})]
    result['aliases']=[dict(duplicate_id=k,canonical_id=canonical(k),reason=reasons[k]) for k in aliases]
    result['review_notes']=value['review_notes']
    return validate(result,observed,functional)


def view_center(placement,size,hfov):
    """Original v6 chart with camera-axis dimensions; no object rotation."""
    w,h,d=size;p=placement;gap=max(p['clearance_m'],1e-4)
    if p['view_side']=='rear':return [p['along_m'],p['center_y_m'],-d/2-gap]
    z=p['along_m'];x=math.tan(math.radians(hfov)/2)*max(z+d/2,0.)+w/2+gap
    return [(-x if p['view_side']=='left' else x),p['center_y_m'],z]


def compile_world(observed,config,hfov,image_size):
    state=deepcopy(observed);state['scope']='full'
    bank={o['track_id']:o for o in observed['objects']};specs={o['id']:o for o in config['objects']};resolved={};relations=[]
    def place(oid):
        if oid in bank:return bank[oid]
        if oid in resolved:return resolved[oid]
        o=specs[oid];p=o['placement'];size=o['size_m']
        if p['mode']=='view':center=view_center(p,size,hfov)
        else:
            host=place(p['parent_ref']);hc=host['center_local_m']['value'];hs=host['size_aabb_local_m']['value'];dx,dz=p['offset_xz_m']
            center=[hc[0]+dx,hc[1]+(hs[1]+size[1])/2,hc[2]+dz]
            contact=all(abs(center[k]-hc[k])<(size[k]+hs[k])/2 for k in (0,2))
            relations.append(dict(type='on_top',a=oid,b=p['parent_ref'],vertical_gap_m=center[1]-size[1]/2-hc[1]-hs[1]/2,
                xz_contact_proxy=contact,satisfied=contact,interpretation='camera-Y AABB top approximation'))
        label=vocabulary()['categories'][str(o['category_id'])]
        result=dict(track_id=oid,raw_category=label,description=o['description'],object_type=label,
            dataset_category_label=label,category_id=field(o['category_id'],'pinned_training_category'),
            center_local_m=field(center,'functional_AABB_layout'),size_aabb_local_m=field(list(size),'direct_camera_axis_full_size'),
            bbox2d_visible_xyxy_norm=field(None,reason='inferred_instance_without_registered_2D_box'),
            in_primary_room=field(None,reason='unknown_room_boundary'),local_evidence='unobserved',
            functional_group_id=o['group_ref'],functional_role=o['role'],functional_reason=o['reason'])
        resolved[oid]=result;return result
    for oid in specs:place(oid)
    state['objects'].extend(resolved[o['id']] for o in config['objects'])
    frozen_observation(observed,state);validate_graph(state)
    groups=deepcopy(config['groups']);gb={g['id']:g for g in groups}
    for o in config['objects']:
        if o['group_ref']:
            member=dict(ref=o['id'],role=o['role'])
            if member not in gb[o['group_ref']]['members']:gb[o['group_ref']]['members'].append(member)
    new=state['objects'][len(observed['objects']):];duplicates=[];coincident=[]
    for i,a in enumerate(new):
        for b in new[i+1:]:
            if a['center_local_m']['value']==b['center_local_m']['value']:
                coincident.append(dict(a=a['track_id'],b=b['track_id']))
                if (a['category_id']['value'],a['description'],a['size_aabb_local_m']['value'])==(b['category_id']['value'],b['description'],b['size_aabb_local_m']['value']):
                    duplicates.append(dict(a=a['track_id'],b=b['track_id'],reason='equal class/description/center/size; review physical identity'))
    audit=dict(observed_preserved=True,new_categories_valid=True,orientation_predicted=False,
        functional_memberships=groups,compiled_relations=relations,unresolved_relations=[r for r in relations if not r['satisfied']],
        exact_record_candidates=duplicates,coincident_centers=coincident,
        geometry_advisory=flat_world_geometry.review(observed,new,hfov,image_size),
        objects_removed_by_geometry=[],gravity_verified=False,floor_verified=False,physical_validity_verified=False,semantics_verified=False)
    return state,audit
