"""Role-scoped V mechanism contracts; geometry and full V schema stay v1.

The driver owns role rows. First assess each fixed role against existing
instances; jointly propose only justified additions for the current group.
Never reinterpret another group's role ID, fabricate references, or weaken
the final v1 registry invariants to accept a malformed model reply.
"""
from copy import deepcopy

from .anchored_scm_contracts_v1 import (  # Shared immutable contracts.
    CAPACITY, CONTEXT, PARENTS, array, descendants, digest, evidence_answer,
    finite_vector, frozen_observation, functional_answer, identifier, interval,
    keys, layout_group_answer, number, refs, relation_answer, text, validate_r,
    validate_v,
)

KIND = 'observation_anchored_deterministic_scm_role_scoped_v2'


def role_assessment_answer(value, known_ids):
    """No role_id is generated: the caller supplies the fixed target role."""
    keys(value, ('existing_ids', 'existing_reason', 'additional_need', 'unmet_reason'))
    refs(value['existing_ids'], set(known_ids), 'existing_ids')
    if value['existing_ids']:
        text(value['existing_reason'], 'existing_reason')
        if value['unmet_reason'] is not None:
            raise ValueError('A role fulfilled by an existing instance has unmet_reason=null')
    elif value['existing_reason'] is not None:
        raise ValueError('No existing instance selected: existing_reason must be null')
    if value['additional_need'] is not None:
        text(value['additional_need'], 'additional_need')
    if not value['existing_ids'] and value['additional_need'] is None:
        text(value['unmet_reason'], 'unmet_reason')
    elif value['unmet_reason'] is not None:
        raise ValueError('An existing fulfillment or an additional_need has unmet_reason=null')
    return deepcopy(value)


def group_inventory_answer(value, group, assessments, known_ids):
    """Joint additions with local role references, never fulfillment rows.

    The local schema exposes no other group's role IDs. Objects cannot exist
    without an explicit current-group role that requested extra content.
    """
    keys(value, ('group_id', 'objects'))
    if value['group_id'] != group['id']:
        raise ValueError('Wrong group_id; expected '+group['id'])
    needed = {rid for rid, assessment in assessments.items() if assessment['additional_need'] is not None}
    result = []; local = set()
    for index, row in enumerate(array(value['objects'], 'objects', CAPACITY['objects_per_group'])):
        keys(row, ('key', 'name', 'distinct_reason', 'offers_top', 'role_ids'))
        oid = identifier(row['key'])
        if oid in local or oid in known_ids:
            raise ValueError('Duplicate/local-existing identity collision: '+oid)
        local.add(oid)
        if type(row['offers_top']) is not bool:
            raise ValueError('offers_top must be a boolean, not a default false template')
        try:
            refs(row['role_ids'], needed, 'role_ids', nonempty=True)
        except ValueError:
            raise ValueError('Object '+oid+' references '+str(row['role_ids'])+
                             '; allowed CURRENT_GROUP roles needing additions: '+str(sorted(needed)))
        result.append(dict(key=oid, name=text(row['name'], 'concrete name'),
            distinct_reason=text(row['distinct_reason'], 'distinct_reason'),
            offers_top=row['offers_top'], role_ids=list(row['role_ids'])))
    return dict(group_id=group['id'], objects=result)


def bind_group(group, assessments, proposal, renamed):
    """Build each fulfillment exactly once; model cannot add role rows."""
    rows = []
    for role in group['roles']:
        rid = role['id']; assessment = assessments[rid]
        added = [renamed[o['key']] for o in proposal['objects'] if rid in o['role_ids']]
        instances = list(dict.fromkeys(assessment['existing_ids']+added))
        unmet = None if instances else (assessment['unmet_reason'] or
            'The proposed additional need was not instantiated: '+assessment['additional_need'])
        rows.append(dict(role_id=rid, instance_ids=instances, unmet_reason=unmet))
    return dict(id=group['id'], fulfillments=rows)
