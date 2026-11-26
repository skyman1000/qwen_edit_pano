"""One typed-category camera-AABB world, functional membership and explicit hosts.

The final review replaces a configuration by stable identity, never appends a
restated inventory. Evidence O remains immutable; imagined contents are hypotheses.
"""
from copy import deepcopy

from ..common import ELIGIBLE, field, validate_graph
from .assembly_taxonomy import vocabulary
from .functional_pano_contracts_v11 import obj, arr, S, N, V2
from .functional_pano_contracts_v6_2_1 import wire
from .functional_pano_contracts_v6_2 import functional, frozen_observation, schema_for as old_schema
from . import flat_world_geometry

KIND='functional_typed_camera_AABB_snapshot_v6_3'
PROTOCOL=KIND
EXCLUDED={36:'furniture',39:'objects',40:'misc'}
ALLOWED=sorted(ELIGIBLE-set(EXCLUDED))
V3=dict(type='array',items=N,minItems=3,maxItems=3)
SIZE=dict(type='array',items=dict(type='number',exclusiveMinimum=0),minItems=3,maxItems=3)
PLACEMENT=dict(oneOf=[
    obj(dict(mode=dict(const='center'),center_m=V3)),
    obj(dict(mode=dict(const='offset'),parent_ref=S,offset_m=V3)),
    obj(dict(mode=dict(const='on_top'),parent_ref=S,offset_xz_m=V2)),
])
GROUP=obj(dict(key=S,activity=S,reason=S,function_ref=dict(type=['integer','null'],minimum=0),
               members=arr(obj(dict(ref=S,role=S)))))
ENTITY=obj(dict(key=S,category_id=dict(type='integer',enum=ALLOWED),role=S,size_m=SIZE,placement=PLACEMENT))
C_SCHEMA=obj(dict(world_reason=S,groups=arr(GROUP),objects=arr(ENTITY)))
R_SCHEMA=obj(dict(world_reason=S,groups=arr(GROUP),objects=arr(ENTITY),
    aliases=arr(obj(dict(duplicate_id=S,canonical_id=S,reason=S)))))


def schema_for(stage,observed):
    if stage=='joint_world_configuration':return deepcopy(C_SCHEMA)
    if stage=='compiled_world_review':return deepcopy(R_SCHEMA)
    return old_schema(stage,observed)


def classes():return {k:v for k,v in vocabulary()['categories'].items() if int(k) in ALLOWED}


def configuration(value,observed,f,previous=None):
    previous=previous or dict(groups=[],objects=[])
    review='aliases' in value
    wire(value,R_SCHEMA if review else C_SCHEMA)
    obs={o['track_id'] for o in observed['objects']}
    old_o={o['id'] for o in previous['objects']};old_g={g['id'] for g in previous['groups']}
    def assign(rows,old,physical):
        keys=[r['key'] for r in rows]
        if len(set(keys))!=len(keys):raise ValueError('Each instance/group occurs once; repeated keys: '+str(keys))
        if physical and set(keys)&obs:raise ValueError('O is frozen; reference its IDs in members/parent_ref, not objects')
        start=max([int(k.rsplit('_',1)[1]) for k in old]+[-1])+1;mapping={}
        for key in keys:
            if key in old:mapping[key]=key
            else:
                mapping[key]=('hidden' if physical else 'grp')+f'_{start:03d}';start+=1
        # A local key must not impersonate another record's assigned ID.
        if any(k in mapping.values() and mapping[k]!=k for k in mapping):
            raise ValueError('Use fresh local keys, or the exact stable ID when retaining an existing instance/group')
        return mapping
    om=assign(value['objects'],old_o,True);gm=assign(value['groups'],old_g,False)
    known=obs|set(om.values())
    aliases={};reasons={}
    for a in value.get('aliases',[]):
        src=om.get(a['duplicate_id'],a['duplicate_id']);dst=om.get(a['canonical_id'],a['canonical_id'])
        if src not in old_o|set(om.values()) or src in obs or src==dst or src in aliases:
            raise ValueError('Alias requires one unique inferred duplicate and a different physical instance')
        aliases[src]=dst;reasons[src]=a['reason']
    def canonical(ref):
        ref=om.get(ref,ref);seen=set()
        while ref in aliases:
            if ref in seen:raise ValueError('Cyclic identity aliases')
            seen.add(ref);ref=aliases[ref]
        if ref not in known:raise ValueError('Unknown physical instance '+repr(ref)+'; available='+str(sorted(known)))
        return ref
    for ref in aliases:canonical(ref)
    if review:
        missing=old_o-set(om.values())-set(aliases)
        if missing:raise ValueError('Full revised snapshot omitted existing IDs '+str(sorted(missing))+
            '; retain each one by its stable key, or explicitly alias the SAME physical instance')
    groups=[]
    for raw in value['groups']:
        group=deepcopy(raw);group['id']=gm[group['key']]
        idx=group['function_ref']
        if idx is not None and not 0<=idx<len(f['activity_groups']):raise ValueError('Unknown F.activity_groups index')
        group['members']=[dict(ref=canonical(m['ref']),role=m['role']) for m in raw['members']]
        groups.append(group)
    memberships={oid:[] for oid in known}
    for g in groups:
        for m in g['members']:memberships[m['ref']].append(g)
    objects=[]
    for raw in value['objects']:
        oid=om[raw['key']]
        if oid in aliases:continue
        item=deepcopy(raw);item['id']=oid;item['category_id']=int(item['category_id']);p=item['placement']
        if 'parent_ref' in p:p['parent_ref']=canonical(p['parent_ref'])
        if p.get('parent_ref')==oid:raise ValueError('A physical instance cannot be its own placement parent')
        gs=memberships[oid];item['group_ref']=gs[0]['id'] if gs else None
        item['description']=classes()[str(item['category_id'])]
        item['reason']=gs[0]['reason'] if gs else 'Compatible hypothesized ordinary furnishing; not original evidence'
        objects.append(item)
    bank={o['id']:o for o in objects};done=set()
    def visit(oid,stack):
        if oid in obs or oid in done:return
        if oid in stack:raise ValueError('Cyclic physical placement dependencies')
        if oid not in bank:raise ValueError('Placement references an omitted inferred parent: '+oid)
        parent=bank[oid]['placement'].get('parent_ref')
        if parent:visit(parent,stack|{oid})
        done.add(oid)
    for oid in bank:visit(oid,set())
    return dict(world_reason=value['world_reason'],groups=groups,objects=objects,
        aliases=[dict(duplicate_id=k,canonical_id=canonical(k),reason=reasons[k]) for k in aliases])


def proposal(value,observed,f):
    wire(value,C_SCHEMA);return configuration(value,observed,f)
def review(value,initial,observed,f):
    wire(value,R_SCHEMA);return configuration(value,observed,f,initial)


def snapshot(config):
    """The next LM sees exactly its wire fields, with stable keys, not compiler internals."""
    return dict(world_reason=config['world_reason'],
        groups=[dict(key=g['id'],activity=g['activity'],reason=g['reason'],function_ref=g['function_ref'],
                     members=deepcopy(g['members'])) for g in config['groups']],
        objects=[dict(key=o['id'],category_id=o['category_id'],role=o['role'],size_m=list(o['size_m']),
                      placement=deepcopy(o['placement'])) for o in config['objects']])


def compile_world(observed,config,hfov,image_size):
    state=deepcopy(observed);state['scope']='full'
    obs={o['track_id']:o for o in observed['objects']};specs={o['id']:o for o in config['objects']}
    resolved={};relations=[]
    def place(oid):
        if oid in obs:return obs[oid]
        if oid in resolved:return resolved[oid]
        o=specs[oid];p=o['placement'];size=o['size_m']
        if p['mode']=='center':center=list(p['center_m'])
        else:
            host=place(p['parent_ref']);hc=host['center_local_m']['value'];hs=host['size_aabb_local_m']['value']
            if p['mode']=='offset':
                center=[hc[k]+p['offset_m'][k] for k in range(3)]
                relations.append(dict(type='offset',a=oid,b=p['parent_ref'],offset_m=p['offset_m'],satisfied=True))
            else:
                dx,dz=p['offset_xz_m'];center=[hc[0]+dx,hc[1]+(hs[1]+size[1])/2,hc[2]+dz]
                contact=all(abs(center[k]-hc[k])<(size[k]+hs[k])/2 for k in (0,2))
                relations.append(dict(type='on_top',a=oid,b=p['parent_ref'],
                    vertical_gap_m=center[1]-size[1]/2-hc[1]-hs[1]/2,xz_contact_proxy=contact,
                    satisfied=contact,interpretation='camera-Y AABB top approximation'))
        label=classes()[str(o['category_id'])]
        result=dict(track_id=oid,raw_category=label,description=label,object_type=label,
            dataset_category_label=label,category_id=field(o['category_id'],'pinned_non_generic_training_category'),
            center_local_m=field(center,'functional_camera_AABB_layout'),
            size_aabb_local_m=field(list(size),'direct_camera_axis_full_size'),
            bbox2d_visible_xyxy_norm=field(None,reason='inferred_instance_without_registered_2D_box'),
            in_primary_room=field(None,reason='unknown_room_boundary'),local_evidence='unobserved',
            functional_group_id=o['group_ref'],functional_role=o['role'])
        resolved[oid]=result;return result
    for oid in specs:place(oid)
    state['objects'].extend(resolved[o['id']] for o in config['objects'])
    frozen_observation(observed,state);validate_graph(state)
    new=state['objects'][len(observed['objects']):];duplicates=[];coincident=[]
    for i,a in enumerate(new):
        for b in new[i+1:]:
            if a['center_local_m']['value']==b['center_local_m']['value']:
                coincident.append(dict(a=a['track_id'],b=b['track_id']))
                if (a['category_id']['value'],a['size_aabb_local_m']['value'])==(b['category_id']['value'],b['size_aabb_local_m']['value']):
                    duplicates.append(dict(a=a['track_id'],b=b['track_id'],reason='equal class/center/size; review physical identity'))
    return state,dict(observed_preserved=True,new_categories_valid=True,orientation_predicted=False,
        functional_memberships=deepcopy(config['groups']),compiled_relations=relations,
        unresolved_relations=[r for r in relations if not r['satisfied']],exact_record_candidates=duplicates,
        coincident_centers=coincident,geometry_advisory=flat_world_geometry.review(observed,new,hfov,image_size),
        objects_removed_by_geometry=[],excluded_new_categories=EXCLUDED,
        generic_observed_ids_preserved=[o['track_id'] for o in observed['objects'] if o['category_id']['value'] in EXCLUDED],
        gravity_verified=False,floor_verified=False,physical_validity_verified=False,semantics_verified=False)
