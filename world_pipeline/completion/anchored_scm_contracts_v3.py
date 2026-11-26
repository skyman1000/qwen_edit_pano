"""A total-scene proposal conditioned on immutable, partial observations.

Functional roles describe a configuration; they are not a closed eligibility
list for new objects. Each new instance instead has an explicit functional
group and an explanation of its contribution to that group's organization.
"""
from copy import deepcopy

from ..common import ELIGIBLE
from . import anchored_scm_contracts_v1 as base
from .anchored_scm_contracts_v1 import (
    CAPACITY, CONTEXT, PARENTS, array, descendants, digest, evidence_answer,
    finite_vector, frozen_observation, identifier, interval, keys,
    layout_group_answer, number, refs, relation_answer, text, validate_r,
)

KIND = 'observation_anchored_deterministic_scm_scene_completion_v3'


def functional_answer(value, evidence, observed):
    keys(value, ('scene_use', 'unseen_organization', 'observed_limitations', 'groups', 'assumptions'))
    known = {o['track_id'] for o in observed['objects']}
    groups = array(value['groups'], 'functional groups', CAPACITY['groups'])
    legacy = []
    for group in groups:
        keys(group, ('id', 'activity', 'organization', 'observed_anchor_ids',
                     'evidence_refs', 'assumptions', 'roles'))
        text(group['organization'], 'group organization')
        refs(group['observed_anchor_ids'], known, 'observed_anchor_ids')
        legacy.append({k: deepcopy(group[k]) for k in
                       ('id', 'activity', 'evidence_refs', 'assumptions', 'roles')})
    clean = base.functional_answer(dict(scene_use=value['scene_use'], groups=legacy,
                                        assumptions=value['assumptions']), evidence)
    for clean_group, group in zip(clean['groups'], groups):
        clean_group.update(organization=group['organization'].strip(),
                           observed_anchor_ids=list(group['observed_anchor_ids']))
    clean.update(unseen_organization=text(value['unseen_organization'], 'unseen_organization'),
                 observed_limitations=text(value['observed_limitations'], 'observed_limitations'))
    return clean


def scene_inventory_answer(value, functional, observed):
    """One joint proposal; no prerequisite role deficits and no count target."""
    keys(value, ('world_reason', 'groups', 'objects'))
    known = {o['track_id'] for o in observed['objects']}
    fgroups = {g['id'] for g in functional['groups']}
    groups = []; seen = set()
    for group in array(value['groups'], 'proposal groups', CAPACITY['groups']):
        keys(group, ('group_id', 'observed_anchor_ids', 'completion_reason'))
        gid = group['group_id']
        if gid not in fgroups or gid in seen:
            raise ValueError('Proposal groups must cover each exact F group once')
        seen.add(gid)
        refs(group['observed_anchor_ids'], known, 'observed_anchor_ids')
        groups.append(dict(group_id=gid, observed_anchor_ids=list(group['observed_anchor_ids']),
                           completion_reason=text(group['completion_reason'], 'completion_reason')))
    if seen != fgroups:
        raise ValueError('Missing functional group completion explanation')
    objects = []; local = set(); counts = {}
    for obj in array(value['objects'], 'hidden objects', CAPACITY['objects']):
        keys(obj, ('key', 'name', 'group_id', 'functional_reason', 'distinct_reason', 'offers_top'))
        oid = identifier(obj['key']); gid = obj['group_id']
        if oid in local or oid in known or gid not in fgroups:
            raise ValueError('Duplicate/new-observed identity or unknown functional group')
        local.add(oid); counts[gid] = counts.get(gid, 0)+1
        if counts[gid] > CAPACITY['objects_per_group']:
            raise ValueError('Group response capacity exceeded; no silent truncation')
        if type(obj['offers_top']) is not bool:
            raise ValueError('offers_top must be a boolean')
        objects.append(dict(key=oid, group_id=gid, offers_top=obj['offers_top'],
            **{k: text(obj[k], k) for k in ('name', 'functional_reason', 'distinct_reason')}))
    return dict(world_reason=text(value['world_reason'], 'world_reason'), groups=groups, objects=objects)


def role_binding_answer(value, known_ids):
    """The program owns the fixed role ID; this readout cannot propose objects."""
    keys(value, ('instance_ids', 'unmet_reason'))
    refs(value['instance_ids'], known_ids, 'role instance_ids')
    if value['instance_ids']:
        if value['unmet_reason'] is not None:
            raise ValueError('A fulfilled role has unmet_reason=null')
    else:
        text(value['unmet_reason'], 'unmet_reason')
    return deepcopy(value)


def validate_v(value, functional, observed):
    """Same category/identity/size invariants, without role-set-cover filtering."""
    keys(value, ('groups', 'objects'))
    known = {o['track_id'] for o in observed['objects']}; object_ids = set()
    fgroups = {g['id']: g for g in functional['groups']}
    for obj in array(value['objects'], 'all objects', CAPACITY['objects']):
        keys(obj, ('id', 'name', 'group_id', 'category_id', 'category_source', 'size_m',
                   'offers_top', 'distinct_reason', 'functional_reason'))
        oid = identifier(obj['id'])
        if oid in known or oid in object_ids or obj['group_id'] not in fgroups:
            raise ValueError('Invalid/duplicate instance ID or functional group')
        object_ids.add(oid)
        if type(obj['category_id']) is not int or obj['category_id'] not in ELIGIBLE:
            raise ValueError('Every new instance needs a supported dataset category')
        if not finite_vector(obj['size_m'], 3) or min(obj['size_m']) <= 0 or type(obj['offers_top']) is not bool:
            raise ValueError('Invalid intrinsic dimensions or offers_top')
        for field in ('name', 'category_source', 'distinct_reason', 'functional_reason'):
            text(obj[field], field)
    seen = set()
    for group in array(value['groups'], 'V groups', CAPACITY['groups']):
        keys(group, ('id', 'fulfillments')); gid = group['id']
        if gid not in fgroups or gid in seen:
            raise ValueError('V groups must match F exactly')
        seen.add(gid); bound = set(); roles = {r['id'] for r in fgroups[gid]['roles']}
        for binding in array(group['fulfillments'], 'role bindings', CAPACITY['roles_per_group']):
            keys(binding, ('role_id', 'instance_ids', 'unmet_reason'))
            if binding['role_id'] not in roles or binding['role_id'] in bound:
                raise ValueError('Unknown/duplicate fixed role binding')
            bound.add(binding['role_id'])
            role_binding_answer({k: binding[k] for k in ('instance_ids', 'unmet_reason')}, known | object_ids)
        if bound != roles:
            raise ValueError('Missing fixed role bindings')
    if seen != set(fgroups):
        raise ValueError('Missing functional groups')
    return deepcopy(value)
