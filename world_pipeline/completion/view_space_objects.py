"""Continuous object coordinates outside an input view; no room or supports.

Left/right/rear are camera-coordinate charts, not alternative worlds or quotas.
The same world can use any of these charts for any number of its objects.
"""
from copy import deepcopy
import math

from . import flat_world_state as flat
from . import metric_world_contracts as metric

FIELDS = ('size_m', 'view_side', 'along_m', 'clearance_m', 'center_y_m', 'yaw_deg')


def attributes(value):
    if not isinstance(value, dict): raise ValueError('Return one object attribute record')
    result = flat.geometry.size_answer(value)
    side = value.get('view_side')
    if side not in ('left', 'right', 'rear'):
        raise ValueError('view_side is left, right or rear relative to the original input camera')
    result['view_side'] = side
    for name in FIELDS[2:]:
        if not flat.geometry.number(value.get(name)): raise ValueError(name + ' must be a finite number')
        result[name] = value[name]
    if result['clearance_m'] <= 0: raise ValueError('clearance_m must be positive')
    return result


def unwrap(value, oid, validator):
    """Read only the exact requested identity, accepting common JSON envelopes.

    Never take the first record, and never apply unrelated objects from a reply.
    Multiple conflicting versions of the target remain errors.
    """
    candidates = []
    if isinstance(value, dict):
        explicit = value.get('id', value.get('object_id'))
        if explicit is not None and explicit != oid: raise ValueError('Correction returned another object ID')
        if 'id' in value and 'object_id' in value and value['id'] != value['object_id']:
            raise ValueError('Conflicting explicit IDs')
        if any(k in value for k in ('size_m', 'center_local_m', 'view_side')): candidates.append(value)
        if oid in value: candidates.append(value[oid])
        rows = value.get('objects')
        if isinstance(rows, dict) and oid in rows: candidates.append(rows[oid])
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row.get('id', row.get('object_id')) == oid: candidates.append(row)
    if not candidates: raise ValueError('Return the requested object values directly or under its exact ID ' + oid)
    cleaned = []
    for candidate in candidates:
        if not isinstance(candidate, dict): raise ValueError('Requested ID must contain an object record')
        for key in ('id', 'object_id'):
            if key in candidate and candidate[key] != oid: raise ValueError('Conflicting target ID')
        cleaned.append(validator(candidate))
    if any(row != cleaned[0] for row in cleaned[1:]): raise ValueError('Conflicting versions of requested object ' + oid)
    return cleaned[0]


def proposal(value):
    rows = value.get('new_objects') if isinstance(value, dict) else None
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError('Return new_objects, an array of new concrete instances with placement attributes')
    inventory = []; accepted = {}; errors = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('name'), str) or not row['name'].strip():
            raise ValueError('Each new instance requires its concrete name')
        name = row['name'].strip()
        if metric.key(name) in metric.GENERIC_NAMES: raise ValueError('Use a concrete noun, not a catch-all label: ' + name)
        flat.category_contract(name)
        oid = 'new_' + str(len(inventory)).zfill(3)
        inventory.append(dict(id=oid, name=name))
        try: accepted[oid] = attributes(row)
        except (ValueError, KeyError, TypeError) as exc: errors[oid] = str(exc)
    return dict(inventory=inventory, accepted=accepted, errors=errors,
                raw_records=deepcopy(rows), inventory_semantics='each_row_is_one_additional_instance')


def realize(value, hfov):
    """Convert one camera chart into XYZ, retaining full size, yaw and centre Y.

    AABB widths are computed from the yaw before clearance is applied. For a
    side chart its nearest X lies beyond the view at its farthest Z; a rear
    chart puts its farthest Z behind zero. These are visibility calculations,
    not walls, a floor estimate, collision resolution, or a room-size prior.
    """
    v = attributes(value)
    if not flat.geometry.number(hfov) or not 0 < hfov < 180: raise ValueError('Invalid camera HFOV')
    w, h, d = v['size_m']; a = math.radians(v['yaw_deg'])
    sx = abs(math.cos(a)) * w + abs(math.sin(a)) * d
    sz = abs(math.sin(a)) * w + abs(math.cos(a)) * d
    gap = max(v['clearance_m'], 1e-4)
    if v['view_side'] == 'rear':
        x, z = v['along_m'], -(sz / 2 + gap)
    else:
        z = v['along_m']
        x = math.tan(math.radians(hfov) / 2) * max(z + sz / 2, 0.) + sx / 2 + gap
        if v['view_side'] == 'left': x = -x
    c = [x, v['center_y_m'], z]; size = [sx, h, sz]
    if not all(math.isfinite(q) for q in c + size): raise ValueError('Derived coordinates overflow')
    pose = metric.xyz_answer(dict(center_local_m=c, yaw_deg=v['yaw_deg']), hfov)
    return dict(center=c, size_aabb=size, intrinsic_size=v['size_m'], yaw_deg=v['yaw_deg']), pose, dict(
        coordinate_chart=v['view_side'], along_m=v['along_m'], requested_clearance_m=v['clearance_m'],
        used_clearance_m=gap, center_y_changed=False, intrinsic_size_changed=False,
        scope='original_camera_visibility_only_no_room_or_support_model')


EXPLANATION = (
    'Every new object has name, size_m:[full width,height,depth] in metres, view_side, along_m, clearance_m, center_y_m, yaw_deg. '
    'view_side chooses a coordinate chart of the ORIGINAL input camera, never an object host: left, right or rear. '
    'For rear, along_m is signed camera X; clearance_m is the positive distance from the camera Z=0 plane to the nearest face of the rear box. '
    'For left/right, along_m is signed camera Z; clearance_m is a positive lateral gap beyond the original view edge for the WHOLE box. '
    'The program accounts for object size and yaw to compute final X/Z; you do not solve trigonometry. '
    'Vary along_m and clearance_m to express actual intended placements. There is no required number of sides or objects per side. '
    'center_y_m is the object centre in the SAME camera coordinates as observed objects: negative below the camera, positive above. '
    'It is not height above a floor. No floor, walls, room size, support tree or object dependencies are required. '
    'yaw_deg is rotation about camera Y. Full sizes are intrinsic physical dimensions, not visible extents or half-sizes.')
