"""Explicit wire schemas for F, C and review; v7 geometry/identity semantics unchanged.

F uses a structured unseen_organization. The documented flat v7 F is also
accepted losslessly for existing checkpoints, never by inventing missing text.
"""
from copy import deepcopy
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from . import functional_pano_contracts_v7 as core
from .functional_pano_contracts_v7 import (
    ELIGIBLE, PARENTS, CONTEXT, digest, compile_world, model_configuration, preview_packet,
)

KIND = 'functional_shared_instance_protocol_v7_1'


def obj(properties, required=None):
    return dict(type='object',properties=properties,required=list(properties if required is None else required),additionalProperties=False)


def arr(items): return dict(type='array',items=items)


STRING = dict(type='string',minLength=1,pattern=r'\S')
NUMBER = dict(type='number')
REFS = dict(type='array',items=STRING,uniqueItems=True)
VEC3 = dict(type='array',items=NUMBER,minItems=3,maxItems=3)
VEC2 = dict(type='array',items=NUMBER,minItems=2,maxItems=2)
ACTIVITY = obj(dict(id=STRING,activity=STRING,organization=STRING,observed_anchor_ids=REFS,
                    object_roles=arr(STRING),relation_intent=STRING))
COMMON_F = dict(scene_use=STRING,visual_basis=arr(obj(dict(observed_ids=REFS,cue=STRING))),
                assumptions=arr(STRING),visible_omissions=STRING)
FUNCTIONAL_SCHEMA = obj(dict(COMMON_F,unseen_organization=obj(
    dict(activity_groups=arr(ACTIVITY),description=STRING),required=['activity_groups'])))
LEGACY_FUNCTIONAL_SCHEMA = obj(dict(COMMON_F,unseen_organization=STRING,activity_groups=arr(ACTIVITY)))
GROUP = obj(dict(key=STRING,activity=STRING,reason=STRING,function_ref=dict(type=['string','null']),
    anchor_ref=STRING,offset_m=VEC3,yaw_deg=NUMBER,members=arr(obj(dict(ref=STRING,role=STRING)))),
    required=['key','activity','reason','anchor_ref','offset_m','yaw_deg','members'])
INSTANCE = obj(dict(key=STRING,category_id=dict(type='integer',enum=sorted(ELIGIBLE)),description=STRING,
    reason=STRING,group_key=STRING,role=STRING,
    size_m=dict(type='array',items=dict(type='number',exclusiveMinimum=0),minItems=3,maxItems=3),
    offset_m=VEC3,yaw_deg=NUMBER))


def relation_schema(kind,extra=None,required_extra=()):
    props=dict(type=dict(const=kind),a=STRING,b=STRING,reason=STRING)
    props.update(extra or {})
    return obj(props,required=['type','a','b','reason',*required_extra])


RELATION = dict(oneOf=[relation_schema('on_top',dict(offset_xz=VEC2)),
    relation_schema('offset',dict(offset_m=VEC3),['offset_m']),
    relation_schema('near',dict(distance_m=VEC2),['distance_m']),relation_schema('facing')])
CONFIG_SCHEMA = obj(dict(world_reason=STRING,groups=arr(GROUP),objects=arr(INSTANCE),relations=arr(RELATION)))
REVIEW_SCHEMA = obj(dict(CONFIG_SCHEMA['properties'],review_notes=STRING,
    aliases=arr(obj(dict(duplicate_id=STRING,canonical_id=STRING,reason=STRING)))),
    required=[*CONFIG_SCHEMA['required'],'review_notes'])
SCHEMAS = dict(functional_organization=FUNCTIONAL_SCHEMA,joint_world_configuration=CONFIG_SCHEMA,
               compiled_world_review=REVIEW_SCHEMA)
for _schema in [*SCHEMAS.values(),LEGACY_FUNCTIONAL_SCHEMA]:
    Draft202012Validator.check_schema(_schema)


def validate_wire(value,schema):
    errors=list(Draft202012Validator(schema).iter_errors(value))
    if errors:
        error=best_match(errors)
        path='$'+''.join('['+str(p)+']' if isinstance(p,int) else '.'+p for p in error.absolute_path)
        raise ValueError('Response schema '+path+': '+error.message)
    return value


def functional_answer(value,observed):
    legacy=isinstance(value,dict) and isinstance(value.get('unseen_organization'),str)
    validate_wire(value,LEGACY_FUNCTIONAL_SCHEMA if legacy else FUNCTIONAL_SCHEMA)
    result=deepcopy(value)
    if legacy:
        result['unseen_organization']=dict(description=result['unseen_organization'],activity_groups=result.pop('activity_groups'))
    known={o['track_id'] for o in observed['objects']}
    def observed_refs(values,path):
        unknown=set(values)-known
        if unknown:
            raise ValueError(path+' references unavailable observed IDs '+str(sorted(unknown))+
                             '; exact available IDs are '+str(sorted(known))+
                             '. Image cues missing from O must use [], not invented IDs.')
    for i,cue in enumerate(result['visual_basis']): observed_refs(cue['observed_ids'],f'$.visual_basis[{i}].observed_ids')
    seen=set()
    for i,group in enumerate(result['unseen_organization']['activity_groups']):
        if group['id'] in seen: raise ValueError('Repeated F activity ID: '+group['id'])
        seen.add(group['id'])
        observed_refs(group['observed_anchor_ids'],f'$.unseen_organization.activity_groups[{i}].observed_anchor_ids')
    return result


def configuration_answer(value,observed,functional=None,previous=None):
    validate_wire(value,REVIEW_SCHEMA if previous is not None else CONFIG_SCHEMA)
    groups=functional_answer(functional,observed)['unseen_organization']['activity_groups'] if functional else []
    return core.configuration_answer(value,observed,dict(activity_groups=groups),previous=previous)
