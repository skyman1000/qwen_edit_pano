"""Per-instance validation and observation-relative Y coordinates.

References are numeric coordinates from immutable observed boxes, never support
edges, inferred floors, walls, or references to newly generated objects.
"""
from copy import deepcopy
import math

from . import surrounding_world_state as previous

flat = previous.flat
POINTS = dict(bottom=-.5, center=0., top=.5)
HORIZONTAL = ('size_m', 'view_side', 'along_m', 'clearance_m', 'yaw_deg')
VERTICAL = ('vertical_ref_id', 'reference_y_point', 'target_y_point', 'vertical_offset_m')
FIELDS = HORIZONTAL + VERTICAL


def reference_bank(observed):
    bank = {}
    for obj in observed['objects']:
        c = obj['center_local_m']['value']; s = obj['size_aabb_local_m']['value']
        if c is None or s is None or any(not flat.geometry.number(x) for x in c + s) or min(s) <= 0:
            raise ValueError('Observed reference requires valid metric geometry')
        bank[obj['track_id']] = dict(name=obj.get('description') or obj.get('raw_category'), height_m=s[1],
            points={point: c[1] + fraction * s[1] for point, fraction in POINTS.items()})
    if not bank:
        bank['@camera'] = dict(name='camera coordinate origin; no observed box available', height_m=0.,
                               points={point: 0. for point in POINTS})
    return bank


def context_answer(value):
    keys = ('scene_use', 'unseen_organization')
    if not isinstance(value, dict) or any(not isinstance(value.get(k), str) or not value[k].strip() for k in keys):
        raise ValueError('Return scene_use and unseen_organization as concise text')
    return {k: value[k].strip() for k in keys}


def name_answer(value):
    if not isinstance(value, dict) or 'name' not in value: raise ValueError('Return name for this same proposal, or null if not identifiable')
    name = value['name']
    if name is None: return None
    if not isinstance(name, str) or not name.strip(): raise ValueError('name must be concrete text or null')
    return name.strip()


def category_answer(value):
    if isinstance(value, dict) and 'category_id' in value and value['category_id'] is None: return None
    return flat.category_answer(value)


def name_review(name):
    if not isinstance(name, str) or not name.strip(): return dict(status='needs_name', reason='missing_concrete_name')
    if previous.previous.contract.key(name) in previous.previous.contract.GENERIC_NAMES:
        return dict(status='needs_name', reason='generic_label_requires_specific_object_name')
    try: result = flat.category_contract(name)
    except ValueError as exc: return dict(status='excluded', reason='known_outside_object_table', detail=str(exc))
    cid = result['dataset_category_id']
    return dict(status='mapped' if cid is not None else 'needs_category', category_id=cid,
                category_source='project_dictionary' if cid is not None else None)


def one_field(name, value, bank):
    if name == 'size_m': return flat.geometry.size_answer(dict(size_m=value))['size_m']
    if name == 'view_side':
        if value not in ('left', 'right', 'rear'): raise ValueError('view_side requires left, right or rear')
    elif name == 'vertical_ref_id':
        if not isinstance(value, str) or value not in bank: raise ValueError('vertical_ref_id must be an available observed coordinate reference')
    elif name in ('reference_y_point', 'target_y_point'):
        if not isinstance(value, str) or value not in POINTS: raise ValueError(name + ' requires bottom, center or top of a Y-aligned box')
    else:
        if not flat.geometry.number(value): raise ValueError(name + ' must be finite')
        if name == 'clearance_m' and value <= 0: raise ValueError('clearance_m must be positive')
    return deepcopy(value)


def collect_fields(row, bank, fields=FIELDS):
    accepted = {}; errors = {}
    for name in fields:
        try:
            if not isinstance(row, dict) or name not in row: raise ValueError('Missing ' + name)
            accepted[name] = one_field(name, row[name], bank)
        except (ValueError, KeyError, TypeError) as exc: errors[name] = str(exc)
    return accepted, errors


def extract_target(value, oid, fields):
    """Transport only the requested fields of the exact requested object."""
    candidates = []
    if isinstance(value, dict):
        explicit = value.get('id', value.get('object_id'))
        if explicit is not None and explicit != oid: raise ValueError('Reply identifies another object')
        if 'id' in value and 'object_id' in value and value['id'] != value['object_id']:
            raise ValueError('Conflicting explicit target IDs')
        if any(k in value for k in fields): candidates.append(value)
        if oid in value: candidates.append(value[oid])
        rows = value.get('objects')
        if isinstance(rows, dict) and oid in rows: candidates.append(rows[oid])
        if isinstance(rows, list):
            candidates += [r for r in rows if isinstance(r, dict) and r.get('id', r.get('object_id')) == oid]
    if not candidates: raise ValueError('No values for requested target ' + oid)
    result = {}
    for row in candidates:
        if not isinstance(row, dict): raise ValueError('Target values must be an object')
        for k in ('id', 'object_id'):
            if k in row and row[k] != oid: raise ValueError('Conflicting target identity')
        for k in fields:
            if k not in row: continue
            if k in result and result[k] != row[k]: raise ValueError('Conflicting target field ' + k)
            result[k] = deepcopy(row[k])
    return result


def proposal(value, bank):
    rows = value.get('new_objects') if isinstance(value, dict) else None
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError('Return new_objects, an array with at most 128 records; capacity is not a target count')
    records = []
    for index, row in enumerate(rows):
        oid = 'new_' + str(index).zfill(3)
        name = row.get('name') if isinstance(row, dict) else row if isinstance(row, str) else None
        if isinstance(name, str): name = name.strip()
        accepted, errors = collect_fields(row, bank)
        records.append(dict(id=oid, name=name, raw=deepcopy(row), eligibility=name_review(name),
                            accepted=accepted, field_errors=errors))
    return dict(records=records, count_semantics='each_record_is_one_additional_instance',
                instance_ids_assigned_before_validation=True)


def realize(values, bank, hfov):
    accepted, errors = collect_fields(values, bank)
    if errors: raise ValueError(str(errors))
    ref = accepted['vertical_ref_id']; rp = accepted['reference_y_point']; tp = accepted['target_y_point']
    reference_y = bank[ref]['points'][rp]; h = accepted['size_m'][1]
    centre_y = reference_y + accepted['vertical_offset_m'] - POINTS[tp] * h
    if not math.isfinite(centre_y): raise ValueError('Derived camera Y overflows')
    camera_values = {k: accepted[k] for k in HORIZONTAL}; camera_values['center_y_m'] = centre_y
    realized, pose, audit = previous.geometry.realize(camera_values, hfov)
    audit['vertical_calculation'] = dict(reference_id=ref, reference_name=bank[ref]['name'], reference_point=rp,
        reference_y_m=reference_y, target_point=tp, target_height_m=h, offset_m=accepted['vertical_offset_m'],
        calculated_center_y_m=centre_y, coordinate_reference_only=True, inferred_support_relation=False,
        observed_frame='camera_Y_not_estimated_gravity_or_floor')
    return realized, pose, audit


EXPLANATION = (
    'Each new object has name,size_m:[full width,height,depth],view_side,along_m,clearance_m,yaw_deg, '
    'vertical_ref_id,reference_y_point,target_y_point,vertical_offset_m. '
    'view_side is a coordinate chart of the ORIGINAL camera: left,right,rear; it is not a host or a world candidate. '
    'For rear, along_m is camera X and positive clearance_m is the gap from camera Z=0 to the nearest box face. '
    'For left/right, along_m is signed camera Z and positive clearance_m is lateral clearance beyond the original view edge. '
    'The program accounts for full size and yaw in X/Z. There is no direction or object-count quota. '
    'For Y, choose vertical_ref_id from OBSERVED_Y_REFERENCES, not another new object. '
    'reference_y_point and target_y_point each mean bottom,center,top ALONG CAMERA Y of the reference/target box. '
    'vertical_offset_m is a signed metric difference between those two point levels. '
    'The program computes target centre Y = reference point Y + offset - target point fraction*target full height. '
    'Use semantically comparable observed levels and actual dimensions. bottom/bottom with zero offset expresses a shared low-Y level; '
    'center/center expresses comparable centre levels. Choose other points and nonzero offsets when the scenario warrants them, including high objects. '
    'A reference supplies a NUMBER, not a spatial host or attachment: it does not mean the object sits on or near that observed object. '
    'No support graph, floor plane, camera height estimate, walls or room boundary are requested. '
    'Use real offsets rather than height above a floor; do not output an absolute center_y_m instead of the reference fields.')
