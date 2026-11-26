"""v6.2 execution semantics, with precise tagged-union and group-reference errors.

No coordinate, category, identity, support or object-count rules are changed.
Never repair a reference or location by guessing its intended value.
"""
from copy import deepcopy

from jsonschema import Draft202012Validator

from . import functional_pano_contracts_v6_2 as original
from .functional_pano_contracts_v6_2 import (
    KIND, ELIGIBLE, C_SCHEMA, R_SCHEMA, schema_for, functional, compile_world,
    frozen_observation, view_center,
)

PROTOCOL='v6_2_1_tagged_placement_and_typed_group_feedback'


def wire(value,schema):
    def describe(error,prefix=()):
        path=prefix+tuple(error.absolute_path)
        if error.validator=='oneOf' and isinstance(error.instance,dict):
            mode=error.instance.get('mode')
            branches=[s for s in error.schema['oneOf']
                      if s.get('properties',{}).get('mode',{}).get('const')==mode]
            if len(branches)==1:
                for child in Draft202012Validator(branches[0]).iter_errors(error.instance):
                    yield from describe(child,path)
                return
        location='$'+''.join('['+str(p)+']' if isinstance(p,int) else '.'+p for p in path)
        yield location+': '+error.message
    errors=[message for error in Draft202012Validator(schema).iter_errors(value) for message in describe(error)]
    if errors:raise ValueError('\n'.join(errors))
    return original.wire(value,schema)  # Includes the original finite-number check.


def group_schema(raw,schema,previous=None):
    """Express existing group-reference semantics as a concrete enum for feedback.

    Physical obs_/hidden_ IDs belong to members.ref or placement.parent_ref;
    group_ref belongs to a separate namespace. All valid v6.2 refs remain valid.
    """
    previous=previous or dict(groups=[])
    addition='additional_groups' in raw
    groups=raw['additional_groups' if addition else 'groups']
    start=max([int(g['id'].rsplit('_',1)[1]) for g in previous['groups']]+[-1])+1
    choices=[None]+[g['id'] for g in previous['groups']]+[g['key'] for g in groups]
    choices+=[f'grp_{start+i:03d}' for i in range(len(groups))]
    result=deepcopy(schema)
    field='additional_objects' if addition else 'objects'
    result['properties'][field]['items']['properties']['group_ref']=dict(enum=choices)
    if addition:result['properties']['updates']['items']['properties']['group_ref']=dict(enum=choices)
    return result


def proposal(value,observed,functional):
    wire(value,C_SCHEMA)
    wire(value,group_schema(value,C_SCHEMA))
    return original.proposal(value,observed,functional)


def review(value,initial,observed,functional):
    wire(value,R_SCHEMA)
    wire(value,group_schema(value,R_SCHEMA,initial))
    return original.review(value,initial,observed,functional)
