"""Explicit protocol repair for v10; same single-world geometry and taxonomy.

Never guess an anchor, merge repeated nouns, or interpret null as deletion.
The only added operation is an explicit primary-group update on a new entity.
"""
from collections import defaultdict
from copy import deepcopy

from . import functional_pano_contracts_v10 as base
from .functional_pano_contracts_v10 import (
    ELIGIBLE, PARENTS, CONTEXT, digest, functional_answer, compile_world, preview_packet,
)

KIND = 'functional_group_layout_v10_1_protocol_recovery'
SCHEMAS = deepcopy(base.SCHEMAS)
SCHEMAS['compiled_world_review']['properties']['object_updates']['items']['properties']['group_ref'] = deepcopy(base.NULL_REF)


def schema_for(stage, inputs):
    schema = deepcopy(SCHEMAS[stage])
    anchors = ['camera']+[o['id'] for o in inputs['B']['observed']]
    if stage == 'joint_world_configuration':
        schema['properties']['groups']['items']['properties']['anchor_ref'] = dict(enum=anchors)
    elif stage == 'compiled_world_review':
        schema['properties']['additional_groups']['items']['properties']['anchor_ref'] = dict(enum=anchors)
        config = inputs['WORLD']['configuration']
        schema['properties']['object_updates']['items']['properties']['id'] = dict(enum=[o['id'] for o in config['objects']])
        schema['properties']['group_updates']['items']['properties']['id'] = dict(enum=[g['id'] for g in config['groups']])
    return schema


def _check_names_and_anchors(groups, objects, observed):
    names = defaultdict(list)
    for kind, rows in [('groups', groups), ('objects', objects)]:
        for i, row in enumerate(rows): names[row['key']].append(f'{kind}[{i}]')
    repeated = {key:where for key,where in names.items() if len(where)>1}
    if repeated:
        raise ValueError('Repeated response-local instance/group keys '+str(repeated)+
            '. Assign UNIQUE keys to distinct instances and update their exact references. '+
            'Do not merge same-category instances. Original observed instances belong in members by obs_ID, not objects.')
    allowed = ['camera']+[o['track_id'] for o in observed['objects']]
    for i, group in enumerate(groups):
        if group['anchor_ref'] not in allowed:
            raise ValueError(f'groups[{i}].anchor_ref={group["anchor_ref"]!r} is unavailable. '+
                'Allowed group anchors are EXACTLY '+str(allowed)+
                '. A newly generated object cannot anchor its own group. With empty O use camera; '+
                'do not invent observed objects or replace missing coordinates with zeros.')


def proposal_answer(value, observed, functional):
    base.wire(value, SCHEMAS['joint_world_configuration'])
    _check_names_and_anchors(value['groups'], value['objects'], observed)
    return base.proposal_answer(value, observed, functional)


def apply_review(value, initial, observed, functional):
    # Null is neither "keep" nor a proven duplicate; force an explicit operation.
    if isinstance(value, dict) and isinstance(value.get('object_updates'), list):
        for i, update in enumerate(value['object_updates']):
            if isinstance(update, dict) and 'placement' in update and update['placement'] is None:
                raise ValueError(f'object_updates[{i}].placement=null has no defined operation. '+
                    'To KEEP position, omit placement. To merge the SAME physical instance, use '+
                    'aliases:[{duplicate_id:exact_new_ID,canonical_id:exact_known_ID,reason:identity_evidence}]. '+
                    'No automatic deletion or canonical-ID guess is permitted.')
    base.wire(value, SCHEMAS['compiled_world_review'])
    _check_names_and_anchors(value['additional_groups'], value['additional_objects'], observed)
    updated_initial = deepcopy(initial); patch = deepcopy(value)
    additions, _, _, _, group_names, _ = base._register(
        value['additional_groups'], value['additional_objects'], observed, initial)
    groups = {g['id'] for g in initial['groups']+additions}
    objects = {o['id']:o for o in updated_initial['objects']}
    for update in patch['object_updates']:
        if 'group_ref' not in update: continue
        oid = update['id']
        if oid not in objects: raise ValueError('Group reassignment can target only an existing NEW instance: '+oid)
        group_ref = update.pop('group_ref')
        group_ref = group_names.get(group_ref, group_ref)
        if group_ref is not None and group_ref not in groups: raise ValueError('Unknown updated group_ref: '+str(group_ref))
        if group_ref != objects[oid]['group_ref'] and 'placement' not in update:
            raise ValueError('Changing group_ref needs an explicit placement in the target frame; '+
                             'do not silently reinterpret old coordinates')
        objects[oid]['group_ref'] = group_ref
        # A repeated assignment to the same group is a legal no-op. The base
        # operator requires a remaining field: retain its current yaw unchanged.
        if set(update) == {'id', 'reason'}: update['yaw_deg'] = objects[oid]['yaw_deg']
    return base.apply_review(patch, updated_initial, observed, functional)
