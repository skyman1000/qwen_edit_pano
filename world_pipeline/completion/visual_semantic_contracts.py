"""Visual-conditioned single-world object contracts; empty observations are legal."""
from copy import deepcopy
import math
import re

from . import referenced_world_contracts as old

flat = old.flat
FIELDS = ('size_m', 'azimuth_deg', 'distance_m', 'center_y_m', 'yaw_deg')
COARSE = {36, 39, 40}


def label_review(name):
    """Exact dictionary evidence, with a head-phrase backoff for modifiers.

    Never search interior modifier tokens (e.g. a rack's contents). Preserve
    known-outside decisions. A coarse original mapping can gain specificity.
    """
    result = old.name_review(name)
    if result['status'] in ('excluded', 'needs_name'):
        return result
    if result.get('category_id') is not None and result['category_id'] not in COARSE:
        return result
    words = re.findall(r'[a-z0-9]+', name.casefold())
    # Relational modifiers follow the primary noun phrase, e.g. X for Y.
    cut = next((i for i, w in enumerate(words) if w in ('with', 'for', 'to', 'in', 'on', 'of')), len(words))
    core = words[:cut]
    for i in range(len(core)):
        phrase = ' '.join(core[i:])
        decision = old.name_review(phrase)
        if decision['status'] == 'mapped' and decision['category_id'] not in COARSE:
            return dict(decision, category_source='project_dictionary_object_head',
                        head_phrase=phrase, original_name_decision=deepcopy(result))
    return result


def field(name, value, hfov):
    if name == 'size_m': return flat.geometry.size_answer(dict(size_m=value))['size_m']
    if not flat.geometry.number(value): raise ValueError(name + ' must be finite')
    if name == 'distance_m' and value <= 0: raise ValueError('distance_m must be positive XZ centre distance')
    if name == 'azimuth_deg' and (not -180 <= value <= 180 or abs(value) <= hfov / 2 + 1e-5):
        raise ValueError('azimuth_deg must be outside the original horizontal view sector')
    return value


def collect(row, hfov, fields=FIELDS):
    accepted = {}; errors = {}
    for key in fields:
        try:
            if not isinstance(row, dict) or key not in row: raise ValueError('Missing ' + key)
            accepted[key] = field(key, row[key], hfov)
        except (ValueError, TypeError, KeyError) as exc:
            errors[key] = str(exc)
    return accepted, errors


def proposal(value, hfov):
    rows = value.get('new_objects') if isinstance(value, dict) else None
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError('Return new_objects array, at most 128 records as response capacity, not a target')
    result = []
    for i, row in enumerate(rows):
        name = row.get('name') if isinstance(row, dict) else row if isinstance(row, str) else None
        if isinstance(name, str): name = name.strip()
        accepted, errors = collect(row, hfov)
        result.append(dict(id=f'new_{i:03d}', name=name, raw=deepcopy(row), accepted=accepted,
                           field_errors=errors, eligibility=label_review(name)))
    return result


def realize(values, hfov):
    accepted, errors = collect(values, hfov)
    if errors: raise ValueError(str(errors))
    pose = flat.geometry.pose_answer(accepted, hfov)
    actual, audit = flat.geometry.realize(accepted['size_m'], pose, hfov)
    if not all(math.isfinite(x) for x in actual['center'] + actual['size_aabb']):
        raise ValueError('Numeric coordinate conversion overflow')
    # Explicit centre distance is adjusted ONLY for whole-box camera visibility.
    pose['distance_m'] = audit['used_distance_m']
    return actual, pose, audit


def review_answer(value):
    if not isinstance(value, dict) or not isinstance(value.get('updates'), list) or len(value['updates']) > 128:
        raise ValueError('Return updates array, at most 128 numeric patches')
    return deepcopy(value)


def apply_review(value, records, hfov):
    """Partial numeric changes to fixed identities; bad rows never erase input.

    Conflicting updates to one identity are all rejected for that identity.
    Unknown IDs/names cannot inject instances or rename existing objects.
    """
    rows = value.get('updates') if isinstance(value, dict) else None
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError('Return updates, a possibly empty array of numeric patches to existing IDs')
    by_id = {r['id']: r for r in records}; candidates = {}; conflicts = set(); errors = []
    for row in rows:
        oid = row.get('id') if isinstance(row, dict) else None
        if not isinstance(oid, str) or oid not in by_id:
            errors.append(dict(id=oid, error='unknown or missing fixed ID')); continue
        if 'name' in row and row['name'] != by_id[oid]['name']:
            conflicts.add(oid); errors.append(dict(id=oid, error='identity/name change forbidden')); continue
        patch = {}; bad = {}
        for key in FIELDS:
            if key not in row: continue
            try: patch[key] = field(key, row[key], hfov)
            except (ValueError, KeyError, TypeError) as exc: bad[key] = str(exc)
        if bad: errors.append(dict(id=oid, field_errors=bad))
        if oid in candidates and candidates[oid] != patch:
            conflicts.add(oid); errors.append(dict(id=oid, error='conflicting duplicate numeric patches'))
        else: candidates[oid] = patch
    changes = []
    for oid, patch in candidates.items():
        if oid in conflicts or not patch: continue
        record = by_id[oid]; before = deepcopy(record['accepted'])
        merged = dict(before, **patch); _, invalid = collect(merged, hfov)
        if invalid:
            errors.append(dict(id=oid, error='merged numeric record invalid', field_errors=invalid)); continue
        if merged != before:
            record['accepted'] = merged
            changes.append(dict(id=oid, before=before, after=deepcopy(merged)))
    return dict(changes=changes, errors=errors, inventory_changed=False)


def duplicate_bodies(records, hfov):
    """Only exact same-name, same-size, same-pose boxes; ordinary overlaps advisory."""
    actual = [(r, realize(r['accepted'], hfov)[0]) for r in records]
    result = []
    for i, (a, av) in enumerate(actual):
        for b, bv in actual[i + 1:]:
            if ' '.join(re.findall(r'[a-z0-9]+', a['name'].lower())) != ' '.join(re.findall(r'[a-z0-9]+', b['name'].lower())):
                continue
            va = av['center'] + av['size_aabb'] + av['intrinsic_size']
            vb = bv['center'] + bv['size_aabb'] + bv['intrinsic_size']
            angle = (av['yaw_deg'] - bv['yaw_deg']) % 360
            same_yaw = min(angle, 360 - angle) < 1e-7
            if same_yaw and all(abs(x - y) < 1e-7 for x, y in zip(va, vb)):
                result.append([a['id'], b['id']])
    return result


EXPLANATION = (
    'Each new object has name,size_m:[FULL intrinsic width,height,depth in metres],'
    'azimuth_deg,distance_m,center_y_m,yaw_deg. Original camera X=right,Y=image-up,Z=forward. '
    'azimuth_deg is CENTRE bearing: 0 front,+90 right,-90 left,+/-180 back; '
    'choose outside +/-half original HFOV. distance_m is the positive horizontal XZ distance '
    'from CAMERA to OBJECT CENTRE, not a boundary clearance, surface gap or object size. '
    'X=distance*sin(azimuth), Z=distance*cos(azimuth). The program may increase distance only '
    'enough for the WHOLE yawed box to stay outside the photographed view. '
    'center_y_m is the actual centre Y in the SAME camera coordinates as O; Y=0 means camera level, '
    'not a floor, unknown value or convenient default. Predict it deliberately, including when O is empty. '
    'Use observed numeric levels as fallible scale/context where relevant; bottom/centre/top point labels '
    'are camera-Y box coordinates, not supports or a measured floor. Unequal-height objects do not generally '
    'have equal centre Y merely because their low-Y levels align. '
    'Without measured objects, metric distances and Y are plausible assumptions, never measurements. '
    'No fixed camera height, minimum object distance, object count, directional quota, walls or dependency graph. '
    'yaw_deg rotates full intrinsic dimensions about camera Y; do not shrink an object to fit the view.')
