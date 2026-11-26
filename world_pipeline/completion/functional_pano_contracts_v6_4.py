"""Functional proposals and atomic edits for a single camera-axis AABB world."""
from copy import deepcopy

from . import functional_pano_contracts_v6_3_1 as legacy
from .functional_pano_contracts_v6_3 import GROUP, SIZE, V3, PLACEMENT
from .functional_pano_contracts_v11 import N, S, V2, arr, obj

KIND = 'functional_visibility_relational_aabb_v6_4'
LABEL_TO_ID = legacy.LABEL_TO_ID
EXCLUDED = legacy.EXCLUDED
functional = legacy.functional
wire = legacy.wire


def tagged(field, value, fields):
    return obj({field: {'const': value}, **fields})


POLAR = tagged('mode', 'polar', dict(azimuth_deg=dict(type='number', minimum=-180, maximum=180),
                                   horizontal_range_m=dict(type='number', exclusiveMinimum=0), center_y_m=N))
VISIBILITY = dict(anyOf=[
    tagged('mode', 'outside_fov', {}),
    tagged('mode', 'occluded_candidate', {'occluder_ref': S}),
    tagged('mode', 'visible_omission', dict(
        bbox_xyxy_norm=dict(type='array', items=dict(type='number', minimum=0, maximum=1), minItems=4, maxItems=4),
        cue=S)),
    tagged('mode', 'in_view_unverified', {'reason': S}),
])
OBJECT = obj(dict(key=S, category=dict(type='string', enum=list(LABEL_TO_ID)), role=S, size_m=SIZE,
                  placement=dict(anyOf=[*PLACEMENT['oneOf'], POLAR]), visibility=VISIBILITY))
NONNEGATIVE = dict(type='number', minimum=0)
RELATION_KEY = dict(kind=dict(enum=['near', 'left_of', 'right_of', 'behind', 'in_front_of', 'above']), a=S, b=S)
RELATION = obj({**RELATION_KEY, 'gap_m': dict(type='array', items=NONNEGATIVE, minItems=2, maxItems=2)})
SKIP = obj(dict(role=S, reason=S))
PROPOSAL_SCHEMA = obj(dict(world_reason=S, groups=arr(GROUP), new_objects=arr(OBJECT),
                           relations=arr(RELATION), unrepresented_roles=arr(SKIP)))
UPDATE_FIELDS = {name: OBJECT['properties'][name] for name in ('role', 'size_m', 'placement', 'visibility')}
REVIEW_SCHEMA = obj(dict(reason=S, edits=arr(dict(anyOf=[
    tagged('op', 'update', dict(id=S, changes=obj(UPDATE_FIELDS, required=[]), reason=S)),
    tagged('op', 'add', dict(object=OBJECT, reason=S)),
    tagged('op', 'merge', dict(id=S, canonical_id=S, reason=S)),
    tagged('op', 'discard', dict(id=S, reason=S)),
    tagged('op', 'upsert_group', dict(group=GROUP)),
    tagged('op', 'remove_group', dict(id=S, reason=S)),
    tagged('op', 'upsert_relation', dict(relation=RELATION)),
    tagged('op', 'remove_relation', dict(relation=obj(RELATION_KEY), reason=S)),
]))))


def schema_for(stage, observed):
    if stage == 'functional_organization':
        return legacy.schema_for(stage, observed)
    return {'joint_world_configuration': PROPOSAL_SCHEMA, 'compiled_world_review': REVIEW_SCHEMA}[stage]


def key_map(keys, prefix, existing=()):
    mapping = {}
    index = max((int(key.rsplit('_', 1)[1]) for key in existing), default=-1) + 1
    for key in keys:
        if not key.strip() or key.startswith(('obs_', 'hidden_', 'grp_')) or key in mapping:
            raise ValueError(f'Expected a unique fresh local key, got {key!r}')
        mapping[key] = f'{prefix}_{index:03d}'
        index += 1
    return mapping


def relation_key(row):
    return row['kind'], row['a'], row['b']


def map_object(row, mapping):
    row['key'] = mapping.get(row['key'], row['key'])
    placement = row['placement']
    if 'parent_ref' in placement:
        parent = placement['parent_ref']
        placement['parent_ref'] = mapping.get(parent, parent)
    visibility = row['visibility']
    if 'occluder_ref' in visibility:
        ref = visibility['occluder_ref']
        visibility['occluder_ref'] = mapping.get(ref, ref)


def map_group(group, mapping):
    for member in group['members']:
        ref = member['ref']
        member['ref'] = mapping.get(ref, ref)


def map_relation(row, mapping):
    for endpoint in ('a', 'b'):
        row[endpoint] = mapping.get(row[endpoint], row[endpoint])


def check_references(plan, observed, f):
    observed_ids = {obj['track_id'] for obj in observed['objects']}
    bank = {row['key']: row for row in plan['new_objects']}
    if len(bank) != len(plan['new_objects']) or observed_ids & bank.keys():
        raise ValueError('Inferred instance IDs must be unique and disjoint from O')
    known = observed_ids | set(bank)
    parents = {}
    for key, row in bank.items():
        parent = row['placement'].get('parent_ref')
        if parent is not None and parent not in known:
            raise ValueError(f'{key}: unknown placement parent {parent!r}; reference a physical object')
        parents[key] = parent
        visibility = row['visibility']
        if visibility['mode'] == 'occluded_candidate' and visibility['occluder_ref'] not in observed_ids:
            raise ValueError(f'{key}: occlusion witness must reference a frozen obs_ instance')
        if visibility['mode'] == 'visible_omission':
            x0, y0, x1, y1 = visibility['bbox_xyxy_norm']
            if not (x0 < x1 and y0 < y1):
                raise ValueError(f'{key}: visible omission needs a positive original RGB box')
    done = set()
    for key in bank:
        path = []
        while key in parents and key not in done:
            if key in path:
                raise ValueError('Cyclic placement: ' + ' -> '.join(path[path.index(key):] + [key]))
            path.append(key)
            key = parents[key]
        done.update(path)

    for group in plan['groups']:
        ref = group['function_ref']
        if ref is not None and ref >= len(f['activity_groups']):
            raise ValueError(f'{group["key"]}: unknown F.activity_groups index {ref}')
        members = [(m['ref'], m['role']) for m in group['members']]
        if len(set(members)) != len(members) or any(ref not in known for ref, _ in members):
            raise ValueError(f'{group["key"]}: group has a duplicate member/role or unknown physical reference')

    seen = set()
    for row in plan['relations']:
        key = relation_key(row)
        if key in seen or row['a'] == row['b'] or not {row['a'], row['b']} <= known:
            raise ValueError(f'Invalid or duplicate relation {key}')
        if {row['a'], row['b']} <= observed_ids:
            raise ValueError(f'Relation {key} must involve at least one inferred instance')
        if row['gap_m'][0] > row['gap_m'][1]:
            raise ValueError(f'Relation {key} has an inverted gap interval')
        seen.add(key)


def proposal(value, observed, f):
    wire(value, PROPOSAL_SCHEMA)
    plan = deepcopy(value)
    objects, groups = plan['new_objects'], plan['groups']
    object_ids = key_map((row['key'] for row in objects), 'hidden')
    group_ids = key_map((row['key'] for row in groups), 'grp')
    # Before assignment a reference must use the announced local keys or O.
    check_references(plan, observed, f)
    for row in objects:
        map_object(row, object_ids)
    for group in groups:
        group['key'] = group_ids[group['key']]
        map_group(group, object_ids)
    for row in plan['relations']:
        map_relation(row, object_ids)
    check_references(plan, observed, f)
    return plan


def apply_review(value, plan, observed, f):
    """Resolve all changes on a copy, then validate the resulting reference graph."""
    wire(value, REVIEW_SCHEMA)
    out = deepcopy(plan)
    if not value['edits']:
        return out
    edits = deepcopy(value['edits'])
    objects = {row['key']: row for row in out['new_objects']}
    initial_ids = set(objects)
    groups = {row['key']: row for row in out['groups']}
    relations = {relation_key(row): row for row in out['relations']}
    observed_categories = {row['track_id']: row['category_id']['value'] for row in observed['objects']}
    added = key_map((edit['object']['key'] for edit in edits if edit['op'] == 'add'), 'hidden', objects)
    new_groups = key_map((edit['group']['key'] for edit in edits
                          if edit['op'] == 'upsert_group' and edit['group']['key'] not in groups), 'grp', groups)
    object_touches, group_touches, relation_touches = set(), set(), set()
    discarded, merges = set(), {}

    for edit in edits:
        op = edit['op']
        if op in ('update', 'discard', 'merge'):
            key = edit['id']
            if key not in initial_ids or key in object_touches:
                raise ValueError(f'{op} requires an existing inferred ID edited once: {key}')
            object_touches.add(key)
            if op == 'update':
                if not edit['changes']:
                    raise ValueError(f'{key}: empty update; an empty edits list retains the world')
                objects[key].update(edit['changes'])
            elif op == 'discard':
                discarded.add(key)
            else:
                merges[key] = added.get(edit['canonical_id'], edit['canonical_id'])
        elif op == 'add':
            row = edit['object']
            objects[added[row['key']]] = row
        elif op == 'upsert_group' or op == 'remove_group':
            if op == 'upsert_group':
                row = edit['group']
                key = new_groups.get(row['key'], row['key'])
                row['key'] = key
            else:
                key = edit['id']
                if key not in groups:
                    raise ValueError(f'Unknown group for removal: {key}')
            if key in group_touches:
                raise ValueError(f'Group may be edited only once: {key}')
            group_touches.add(key)
            if op == 'upsert_group':
                groups[key] = row
            else:
                del groups[key]
        else:
            row = edit['relation']
            map_relation(row, added)
            key = relation_key(row)
            if key in relation_touches:
                raise ValueError(f'Relation may be edited only once: {key}')
            relation_touches.add(key)
            if op == 'upsert_relation':
                relations[key] = row
            elif key not in relations:
                raise ValueError(f'Unknown relation for removal: {key}')
            else:
                del relations[key]

    # Merge only to a surviving, category-compatible physical instance. A direct
    # target keeps the identity edit inspectable and prevents hidden alias cycles.
    for key, target in merges.items():
        if target in discarded or target in merges or target not in (objects.keys() | observed_categories.keys()):
            raise ValueError(f'{key}: merge target must survive and may not itself be merged: {target}')
        category = LABEL_TO_ID[objects[key]['category']]
        target_category = LABEL_TO_ID[objects[target]['category']] if target in objects else observed_categories[target]
        if category != target_category:
            raise ValueError(f'{key}: merge target must have the same pinned category')

    mapping = {**added, **merges}
    survivors = [row for key, row in objects.items() if key not in discarded and key not in merges]
    for row in survivors:
        map_object(row, mapping)
    for group in groups.values():
        # Membership is attached to an instance, so an explicit removal detaches it.
        group['members'] = [m for m in group['members'] if m['ref'] not in discarded]
        map_group(group, mapping)
        unique = {(m['ref'], m['role']): m for m in group['members']}
        group['members'] = list(unique.values())
    for row in relations.values():
        map_relation(row, merges)
    out.update(new_objects=survivors, groups=list(groups.values()), relations=list(relations.values()))
    check_references(out, observed, f)
    return out
