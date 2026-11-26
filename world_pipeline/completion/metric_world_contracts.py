"""Metric observation transport and total-minus-visible inventory accounting."""
from collections import Counter
import math
import re

from . import flat_world_state as flat


def key(name):
    return ' '.join(re.findall(r'[a-z0-9]+', name.casefold()))


def metric_context(observed):
    rows = []
    for o in observed['objects']:
        rows.append(dict(id=o['track_id'], name=o.get('description') or o.get('raw_category'),
                         category=o.get('raw_category'), category_id=o['category_id']['value'],
                         center_local_m=o['center_local_m']['value'],
                         size_aabb_local_m=o['size_aabb_local_m']['value'],
                         visible_bbox_xyxy_norm=o['bbox2d_visible_xyxy_norm']['value']))
    return dict(frame='camera_origin_x_right_y_up_z_forward_metres',
                y_semantics='Camera-relative centre Y, not height above a floor. Negative is below the camera; positive is above.',
                observed_objects=rows)


def observed_types(observed):
    groups = {}
    for o in observed['objects']:
        name = o.get('description') or o.get('raw_category')
        k = key(name)
        if k not in groups:
            groups[k] = dict(name=name, observed_ids=[], observed_count=0, aliases=set())
        g = groups[k]
        g['observed_ids'].append(o['track_id']); g['observed_count'] += 1
        for alias in (name, o.get('raw_category')):
            if isinstance(alias, str) and alias.strip(): g['aliases'].add(key(alias))
    # A coarse alias shared by different specific types cannot identify either.
    uses = Counter(a for g in groups.values() for a in g['aliases'])
    return [dict(g, aliases=sorted(a for a in g['aliases']
                if a == k or (uses[a] == 1 and a not in groups))) for k, g in groups.items()]


GENERIC_NAMES = {'object', 'objects', 'misc', 'furniture', 'appliance', 'appliances',
                 'lighting', 'seating', 'gym equipment'}


def inventory_answer(value, groups):
    rows = value.get('object_totals') if isinstance(value, dict) else None
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError('Return object_totals: [{name, total_count}]; count includes already observed instances')
    aliases = {alias: g for g in groups for alias in g['aliases']}
    used = set(); inventory = []; accounting = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('name'), str) or not row['name'].strip():
            raise ValueError('Each type needs a concrete name')
        name = row['name'].strip(); k = key(name); group = aliases.get(k)
        if k in GENERIC_NAMES:
            raise ValueError('Name one concrete object type, not a catch-all category: ' + name)
        flat.category_contract(name)
        identity = key(group['name']) if group else k
        if identity in used: raise ValueError('One total per type; combine synonymous rows: ' + name)
        used.add(identity)
        count = row.get('total_count'); visible = group['observed_count'] if group else 0
        if type(count) is not int or count < visible or count < 0:
            raise ValueError(name + ': total_count must be an integer >= observed_count ' + str(visible))
        additional = count - visible
        if len(inventory) + additional > 128: raise ValueError('Object response capacity exceeded; 128 is not a target')
        accounting.append(dict(name=name, total_count=count, observed_count=visible,
                               observed_ids=group['observed_ids'] if group else [], additional_count=additional))
        for _ in range(additional):
            inventory.append(dict(id='new_' + str(len(inventory)).zfill(3), name=name))
    return dict(inventory=inventory, accounting=accounting,
                omitted_observed_types_preserved=True, count_semantics='full_count_minus_fixed_visible_count')


def xyz_answer(value, hfov):
    if not isinstance(value, dict): raise ValueError('Return center_local_m and yaw_deg')
    c = value.get('center_local_m'); yaw = value.get('yaw_deg')
    if not isinstance(c, list) or len(c) != 3 or any(not flat.geometry.number(x) for x in c):
        raise ValueError('center_local_m requires three finite camera-relative metres [X,Y,Z]')
    if not flat.geometry.number(yaw): raise ValueError('yaw_deg must be finite')
    # Only a representation change, with no directional quota or guessed height.
    return flat.geometry.pose_answer(dict(azimuth_deg=math.degrees(math.atan2(c[0], c[2])),
        distance_m=math.hypot(c[0], c[2]), center_y_m=c[1], yaw_deg=yaw), hfov)


def quality_metrics(observed, state):
    new = state['objects'][len(observed['objects']):]
    centres = [o['center_local_m']['value'] for o in new]
    angles = [math.degrees(math.atan2(c[0], c[2])) for c in centres]
    duplicates = []
    for i, c in enumerate(centres):
        for j in range(i):
            if all(abs(c[k] - centres[j][k]) < 1e-6 for k in range(3)):
                duplicates.append([new[j]['track_id'], new[i]['track_id']])
    obs_y = [o['center_local_m']['value'][1] for o in observed['objects'] if o['center_local_m']['value'] is not None]
    return dict(observed=len(observed['objects']), new=len(new), rear_centres=sum(c[2] < 0 for c in centres),
                distinct_bearings=len({round(a, 3) for a in angles}),
                positive_new_y=sum(c[1] > 0 for c in centres),
                observed_y_range=[min(obs_y), max(obs_y)] if obs_y else None,
                new_y_range=[min(c[1] for c in centres), max(c[1] for c in centres)] if centres else None,
                duplicate_centres=duplicates,
                note='Descriptive diagnostics only: no quotas, no deletion, no semantic/physical certification.')
