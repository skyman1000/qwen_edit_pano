"""Contracts for an observation-anchored, deterministic constructed SCM.

F is abducted once, then fixed as the root value. V(F,B), R(F,V,B),
X(V,R,B) are replaceable mechanisms. B is fixed evidence/context, not a
claim that an image causes a room's use. No learned causal identification.
"""
from copy import deepcopy
import hashlib
import json
import math
import re

from ..common import ELIGIBLE, finite_vector, validate_graph

KIND = 'observation_anchored_deterministic_scm_v1'
PARENTS = {'F': [], 'V': ['F'], 'R': ['F', 'V'], 'X': ['V', 'R']}
CONTEXT = {'F': [], 'V': ['B'], 'R': ['B'], 'X': ['B']}
CAPACITY = dict(cues=24, groups=12, roles_per_group=24, objects=128,
                objects_per_group=32, relations=256)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' requires nonempty text')
    return value.strip()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,50}', value):
        raise ValueError('Use a short alphanumeric ID starting with a letter')
    return value


def keys(value, required):
    if not isinstance(value, dict) or set(value) != set(required):
        raise ValueError('Expected exactly fields: ' + ', '.join(required))


def array(value, name, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f'{name} must be an array; capacity {maximum} is not a target')
    return value


def refs(value, allowed, name, nonempty=False):
    if (not isinstance(value, list) or any(not isinstance(v, str) or v not in allowed for v in value)
            or len(value) != len(set(value)) or (nonempty and not value)):
        raise ValueError(name + ' requires unique exact available IDs')
    return value


def number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + ' must be finite')
    return float(value)


def interval(value, name, nonnegative=False):
    if not finite_vector(value, 2) or value[0] > value[1] or (nonnegative and value[0] < 0):
        raise ValueError(name + ' requires a finite ordered [min,max]')
    return list(value)


def evidence_answer(value, observed):
    keys(value, ('cues', 'limitations'))
    known = {o['track_id'] for o in observed['objects']}
    result = []; seen = set()
    for row in array(value['cues'], 'cues', CAPACITY['cues']):
        keys(row, ('id', 'claim', 'observed_ids', 'bbox_xyxy_norm'))
        eid = identifier(row['id'])
        if eid in seen:
            raise ValueError('Duplicate cue ID')
        seen.add(eid)
        refs(row['observed_ids'], known, 'cue observed_ids')
        box = row['bbox_xyxy_norm']
        if not finite_vector(box, 4) or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError('Every visual cue needs an actual normalized image rectangle')
        result.append(dict(id=eid, claim=text(row['claim'], 'claim'),
                           observed_ids=row['observed_ids'], bbox_xyxy_norm=box))
    return dict(cues=result, limitations=text(value['limitations'], 'limitations'),
                epistemic_status='fallible_visual_claims_not_verified_measurements')


def functional_answer(value, evidence):
    keys(value, ('scene_use', 'groups', 'assumptions'))
    evidence_ids = {r['id'] for r in evidence['cues']}
    groups = []; seen = set()
    for row in array(value['groups'], 'groups', CAPACITY['groups']):
        keys(row, ('id', 'activity', 'evidence_refs', 'assumptions', 'roles'))
        gid = identifier(row['id'])
        if gid in seen:
            raise ValueError('Duplicate functional group ID')
        seen.add(gid)
        refs(row['evidence_refs'], evidence_ids, 'functional evidence_refs')
        assumptions = [text(v, 'group assumption') for v in array(row['assumptions'], 'assumptions', 12)]
        if not row['evidence_refs'] and not assumptions:
            raise ValueError('An unanchored functional group must disclose its assumption')
        roles = []; role_ids = set()
        for role in array(row['roles'], 'roles', CAPACITY['roles_per_group']):
            keys(role, ('id', 'purpose', 'necessity'))
            rid = identifier(role['id'])
            if rid in role_ids or role['necessity'] not in ('essential', 'ordinary', 'optional'):
                raise ValueError('Role IDs must be unique; necessity essential|ordinary|optional')
            role_ids.add(rid)
            roles.append(dict(id=rid, purpose=text(role['purpose'], 'purpose'), necessity=role['necessity']))
        if not roles:
            raise ValueError('Each functional group needs a role, not another free-text room description')
        groups.append(dict(id=gid, activity=text(row['activity'], 'activity'), evidence_refs=row['evidence_refs'],
                           assumptions=assumptions, roles=roles))
    return dict(scene_use=text(value['scene_use'], 'scene_use'), groups=groups,
                assumptions=[text(v, 'assumption') for v in array(value['assumptions'], 'assumptions', 24)])


def inventory_answer(value, group, observed, committed):
    """Local keys become program-owned global IDs after this validation."""
    keys(value, ('objects', 'fulfillments'))
    known = {o['track_id'] for o in observed['objects']} | {o['id'] for o in committed}
    roles = {r['id'] for r in group['roles']}; local = set(); objects = []
    for row in array(value['objects'], 'objects', CAPACITY['objects_per_group']):
        keys(row, ('key', 'name', 'distinct_reason', 'offers_top'))
        oid = identifier(row['key'])
        if oid in known or oid in local:
            raise ValueError('Local instance key duplicates an existing identity')
        local.add(oid)
        if type(row['offers_top']) is not bool:
            raise ValueError('offers_top is a proposed box-top affordance boolean')
        objects.append(dict(key=oid, name=text(row['name'], 'concrete name'),
                            distinct_reason=text(row['distinct_reason'], 'distinct_reason'), offers_top=row['offers_top']))
    bindings = []; seen = set(); used = set()
    for row in array(value['fulfillments'], 'fulfillments', CAPACITY['roles_per_group']):
        keys(row, ('role_id', 'instance_ids', 'unmet_reason'))
        rid = row['role_id']
        if rid not in roles or rid in seen:
            raise ValueError('Bind each exact role once')
        seen.add(rid)
        refs(row['instance_ids'], known | local, 'role instance_ids')
        if row['instance_ids']:
            if row['unmet_reason'] is not None:
                raise ValueError('A fulfilled role has unmet_reason=null')
        else:
            text(row['unmet_reason'], 'unmet_reason')
        used.update(set(row['instance_ids']) & local)
        bindings.append(deepcopy(row))
    if seen != roles or used != local:
        raise ValueError('Cover all roles, and bind every proposed instance to a functional role')
    return dict(objects=objects, fulfillments=bindings)


def validate_v(value, functional, observed):
    keys(value, ('groups', 'objects'))
    known = {o['track_id'] for o in observed['objects']}; object_ids = set()
    objects = array(value['objects'], 'all objects', CAPACITY['objects'])
    fgroups = {g['id']: g for g in functional['groups']}
    for obj in objects:
        keys(obj, ('id', 'name', 'group_id', 'category_id', 'category_source', 'size_m', 'offers_top', 'distinct_reason'))
        oid = identifier(obj['id'])
        if oid in known or oid in object_ids or obj['group_id'] not in fgroups:
            raise ValueError('Invalid/duplicate instance ID or functional group')
        object_ids.add(oid)
        if type(obj['category_id']) is not int or obj['category_id'] not in ELIGIBLE:
            raise ValueError('Every new instance needs a supported dataset category')
        if not finite_vector(obj['size_m'], 3) or min(obj['size_m']) <= 0 or type(obj['offers_top']) is not bool:
            raise ValueError('Invalid intrinsic dimensions or offers_top')
        for k in ('name', 'category_source', 'distinct_reason'):
            text(obj[k], k)
    seen = set(); used = set()
    for group in array(value['groups'], 'V groups', CAPACITY['groups']):
        keys(group, ('id', 'fulfillments'))
        gid = group['id']
        if gid not in fgroups or gid in seen:
            raise ValueError('V groups must match F exactly')
        seen.add(gid)
        roles = {r['id'] for r in fgroups[gid]['roles']}; bound = set()
        for binding in group['fulfillments']:
            keys(binding, ('role_id', 'instance_ids', 'unmet_reason'))
            rid = binding['role_id']
            if rid not in roles or rid in bound:
                raise ValueError('Unknown/duplicate role binding')
            bound.add(rid); refs(binding['instance_ids'], known | object_ids, 'global instance_ids')
            if binding['instance_ids']:
                if binding['unmet_reason'] is not None:
                    raise ValueError('Fulfilled roles must have null unmet_reason')
            else:
                text(binding['unmet_reason'], 'unmet_reason')
            used.update(set(binding['instance_ids']) & object_ids)
        if bound != roles:
            raise ValueError('Missing functional role bindings')
    if seen != set(fgroups) or used != object_ids:
        raise ValueError('Missing groups or unbound instances')
    return deepcopy(value)


def relation_answer(value, inventory, observed, allowed_a=None):
    """Sparse intended relations, not statements of measured real contacts."""
    array(value, 'relations', CAPACITY['relations'])
    new = {o['id']: o for o in inventory['objects']}
    obs = {o['track_id']: o for o in observed['objects']}
    bank = set(new) | set(obs); result = []; seen = set(); parents = {}; facing = set()
    for raw in value:
        if not isinstance(raw, dict):
            raise ValueError('Each relation is an object')
        kind, a, b = raw.get('type'), raw.get('a'), raw.get('b')
        if a not in new or b not in bank or a == b or (allowed_a is not None and a not in allowed_a):
            raise ValueError('Relation a must be a local NEW ID, b a different existing exact ID')
        common = ('type', 'a', 'b', 'reason')
        clean = {k: raw.get(k) for k in common}; clean['reason'] = text(clean['reason'], 'functional relation reason')
        if kind == 'on_top':
            keys(raw, common + ('surface_assumption',))
            if b in new and not new[b]['offers_top']:
                raise ValueError('on_top host did not offer a top in V; repair V explicitly')
            if a in parents:
                raise ValueError('An object may have only one on_top host')
            parents[a] = b
            clean['surface_assumption'] = text(raw['surface_assumption'], 'surface_assumption')
        elif kind == 'beside':
            keys(raw, common + ('axis', 'side', 'gap_m', 'cross_offset_m'))
            if raw['axis'] not in ('x', 'z') or raw['side'] not in ('positive', 'negative'):
                raise ValueError('beside axis x|z and side positive|negative')
            clean.update(axis=raw['axis'], side=raw['side'], gap_m=interval(raw['gap_m'], 'gap_m', True),
                         cross_offset_m=interval(raw['cross_offset_m'], 'cross_offset_m'))
        elif kind == 'level':
            keys(raw, common + ('a_point', 'b_point', 'offset_m', 'basis'))
            if raw['a_point'] not in ('bottom', 'center', 'top') or raw['b_point'] not in ('bottom', 'center', 'top'):
                raise ValueError('level needs bottom|center|top points')
            clean.update(a_point=raw['a_point'], b_point=raw['b_point'],
                         offset_m=number(raw['offset_m'], 'offset_m'), basis=text(raw['basis'], 'level basis'))
        elif kind == 'offset':
            keys(raw, common + ('delta_m', 'tolerance_m'))
            if not finite_vector(raw['delta_m'], 3):
                raise ValueError('offset delta_m needs three finite camera-axis differences')
            tolerance = number(raw['tolerance_m'], 'tolerance_m')
            if not 0 <= tolerance <= .5:
                raise ValueError('offset tolerance must lie in [0,.5] metres')
            clean.update(delta_m=list(raw['delta_m']), tolerance_m=tolerance)
        elif kind == 'facing':
            keys(raw, common + ('front_assumption',))
            if a in facing:
                raise ValueError('Only one facing target per new object')
            facing.add(a); clean['front_assumption'] = text(raw['front_assumption'], 'front_assumption')
        else:
            raise ValueError('Supported relations: on_top, beside, level, offset, facing')
        marker = digest(clean)
        if marker in seen:
            raise ValueError('Duplicate relation')
        seen.add(marker); result.append(clean)
    for start in parents:
        visited = set(); node = start
        while node in parents:
            if node in visited:
                raise ValueError('Cyclic support hierarchy')
            visited.add(node); node = parents[node]
    return result


def layout_group_answer(value, group_id, inventory, observed):
    keys(value, ('group_id', 'seed', 'offsets', 'relations'))
    if value['group_id'] != group_id:
        raise ValueError('Wrong functional group ID')
    members = {o['id'] for o in inventory['objects'] if o['group_id'] == group_id}
    seed = value['seed']
    keys(seed, ('view_side', 'along_m', 'clearance_m', 'center_y_m', 'yaw_deg', 'vertical_assumption'))
    if seed['view_side'] not in ('left', 'right', 'rear'):
        raise ValueError('Group view_side left|right|rear')
    for k in ('along_m', 'clearance_m', 'center_y_m', 'yaw_deg'):
        number(seed[k], k)
    if seed['clearance_m'] <= 0:
        raise ValueError('clearance_m must be positive')
    text(seed['vertical_assumption'], 'vertical_assumption')
    seen = set()
    for row in value['offsets']:
        keys(row, ('id', 'offset_m', 'yaw_deg'))
        if row['id'] not in members or row['id'] in seen or not finite_vector(row['offset_m'], 3):
            raise ValueError('Provide each local new instance offset once')
        seen.add(row['id']); number(row['yaw_deg'], 'local yaw_deg')
    if seen != members:
        raise ValueError('Missing offsets; never silently drop an instance')
    clean = deepcopy(value)
    clean['relations'] = relation_answer(value['relations'], inventory, observed, members)
    return clean


def validate_r(value, inventory, observed):
    keys(value, ('groups',))
    needed = {o['group_id'] for o in inventory['objects']}; seen = set(); groups = []
    for group in value['groups']:
        gid = group.get('group_id')
        if gid not in needed or gid in seen:
            raise ValueError('R groups must match the groups containing NEW objects')
        seen.add(gid); groups.append(layout_group_answer(group, gid, inventory, observed))
    if seen != needed:
        raise ValueError('Missing R group')
    relation_answer([r for g in groups for r in g['relations']], inventory, observed)
    return dict(groups=groups)


def frozen_observation(observed, state):
    validate_graph(observed); validate_graph(state)
    fixed = ('schema_version', 'frame', 'id', 'vocabulary_sha256', 'camera_geometry')
    if (any(state.get(k) != observed.get(k) for k in fixed)
            or state['objects'][:len(observed['objects'])] != observed['objects']):
        raise ValueError('Immutable observed objects or camera frame changed')


def descendants(node):
    if node not in PARENTS:
        raise ValueError('Unknown SCM node')
    found = {node}
    for name, parents in PARENTS.items():
        if set(parents) & found:
            found.add(name)
    return found
