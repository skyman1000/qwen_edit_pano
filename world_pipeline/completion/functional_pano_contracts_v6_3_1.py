"""Delta-only wire API; unchanged v6.3 categories, identities and geometry.

Models choose an allowed class LABEL. The pinned table determines the integer ID.
Observed records are reference context, never predictions to reclassify or edit.
"""
from copy import deepcopy

from . import functional_pano_contracts_v6_3 as original
from .functional_pano_contracts_v6_3 import (
    ALLOWED, EXCLUDED, functional, frozen_observation, compile_world, classes, wire,
)

KIND=original.KIND
PROTOCOL='v6_3_1_delta_scope_class_labels_and_cycle_feedback'
LABEL_TO_ID={name:int(cid) for cid,name in classes().items()}


def _schema(source):
    result=deepcopy(source)
    entity=result['properties'].pop('objects')
    entity['items']['properties'].pop('category_id')
    entity['items']['properties']['category']=dict(type='string',enum=list(LABEL_TO_ID))
    entity['items']['required']=['category' if x=='category_id' else x for x in entity['items']['required']]
    result['properties']['new_objects']=entity
    result['required']=['new_objects' if x=='objects' else x for x in result['required']]
    return result


C_SCHEMA=_schema(original.C_SCHEMA)
R_SCHEMA=_schema(original.R_SCHEMA)


def schema_for(stage,observed):
    if stage=='joint_world_configuration':return deepcopy(C_SCHEMA)
    if stage=='compiled_world_review':return deepcopy(R_SCHEMA)
    return original.schema_for(stage,observed)


def _legacy(value):
    result=deepcopy(value);result['objects']=result.pop('new_objects')
    for obj in result['objects']:obj['category_id']=LABEL_TO_ID[obj.pop('category')]
    return result


def _cycle_error(value,previous):
    old={o['id'] for o in (previous or {}).get('objects',[])}
    start=max([int(x.rsplit('_',1)[1]) for x in old]+[-1])+1;mapping={}
    for row in value['objects']:
        if row['key'] in old:mapping[row['key']]=row['key']
        else:mapping[row['key']]=f'hidden_{start:03d}';start+=1
    keys={v:k for k,v in mapping.items()}
    parents={mapping[o['key']]:mapping.get(o['placement'].get('parent_ref'),o['placement'].get('parent_ref'))
             for o in value['objects']}
    for root in parents:
        path=[];node=root
        while node in parents:
            if node in path:
                cycle=path[path.index(node):]+[node]
                return 'Cyclic physical placement dependencies: '+' -> '.join(keys[x] for x in cycle)+\
                    '. Choose one real furniture root with mode=center and an explicit camera XYZ; '\
                    'keep dependent offsets to that anchor. Do not anchor two objects to each other.'
            path.append(node);node=parents[node]
    return 'Cyclic physical placement dependencies; each chain needs a center root or a frozen observed anchor'


def _configure(value,observed,f,previous=None):
    wire(value,R_SCHEMA if previous is not None else C_SCHEMA)
    observed_ids={o['track_id'] for o in observed['objects']}
    echoes=sorted({o['key'] for o in value['new_objects']} & observed_ids)
    if echoes:raise ValueError('new_objects contains read-only observed IDs '+str(echoes)+
        '. Return only inferred instances; reference these IDs in group members/parent_ref. '
        'Do not restate O or replace its class/geometry.')
    converted=_legacy(value)
    try:
        if previous is None:return original.proposal(converted,observed,f)
        return original.review(converted,previous,observed,f)
    except ValueError as exc:
        if str(exc)=='Cyclic physical placement dependencies':raise ValueError(_cycle_error(converted,previous)) from exc
        raise


def proposal(value,observed,f):return _configure(value,observed,f)
def review(value,initial,observed,f):return _configure(value,observed,f,initial)


def snapshot(config):
    result=original.snapshot(config);result['new_objects']=result.pop('objects')
    for obj in result['new_objects']:obj['category']=classes()[str(obj.pop('category_id'))]
    return result


def generation_context(b):
    """Compact read-only LM context, not a replacement for frozen measured O."""
    result=deepcopy(b);result['scope']='READ_ONLY_OBSERVED_REFERENCE_CONTEXT'
    cats=original.vocabulary()['categories']
    result['observed']=[dict(id=o['id'],observed_name=o['name'],
        observed_category=cats.get(str(o['category_id']),'unmapped'),
        center_m=[round(x,3) for x in o['center_m']],
        size_aabb_m=[round(x,3) for x in o['size_aabb_m']],
        bbox_xyxy_norm=o['bbox_xyxy_norm']) for o in b['observed']]
    return result
