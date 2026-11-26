"""Keep the working camera charts; isolate context evidence from new instances."""
from copy import deepcopy
import math
import re

from . import referenced_world_contracts as original
from .visual_semantic_contracts import label_review as name_review

FIELDS = original.FIELDS
POINTS = original.POINTS
reference_bank = original.reference_bank
context_answer = original.context_answer
name_answer = original.name_answer
category_answer = original.category_answer
collect_fields = original.collect_fields
extract_target = original.extract_target
PLACEMENT = ('view_side', 'along_m', 'clearance_m', 'yaw_deg')


def canonical_angle(degrees):
    if not original.flat.geometry.number(degrees): raise ValueError('Angle must be finite')
    return (degrees + 180.) % 360. - 180.


def proposal(value, bank):
    result = original.proposal(value, bank)
    for record in result['records']: record['eligibility'] = name_review(record['name'])
    return result


def realize(value, bank, hfov):
    requested = value['yaw_deg']; normalized = canonical_angle(requested)
    actual, pose, audit = original.realize(dict(value, yaw_deg=normalized), bank, hfov)
    if not all(math.isfinite(v) for v in actual['center'] + actual['size_aabb']):
        raise ValueError('Coordinate conversion overflow')
    audit['angle_representation'] = dict(requested_yaw_deg=requested, canonical_yaw_deg=normalized,
                                         rotation_changed=False)
    return actual, pose, audit


def duplicate_pairs(records, bank, hfov):
    """Only same-name objects with identical full geometry; no type deduplication."""
    bodies = [(r, realize(r['accepted'], bank, hfov)[0]) for r in records]
    result = []
    for i, (a, av) in enumerate(bodies):
        for b, bv in bodies[i + 1:]:
            key = lambda name: ' '.join(re.findall(r'[a-z0-9]+', name.casefold()))
            if key(a['name']) != key(b['name']): continue
            va = av['center'] + av['size_aabb'] + av['intrinsic_size']
            vb = bv['center'] + bv['size_aabb'] + bv['intrinsic_size']
            if abs(canonical_angle(av['yaw_deg'] - bv['yaw_deg'])) < 1e-7 and all(abs(x-y) < 1e-7 for x,y in zip(va,vb)):
                result.append([a['id'], b['id']])
    return result


def duplicate_updates(value, targets, records, bank, hfov):
    """Exact-target placement patches only, with atomic per-instance validation."""
    if not isinstance(value, dict) or not isinstance(value.get('objects'), (list, dict)):
        raise ValueError('Return objects containing placement fields for the requested IDs')
    by_id = {r['id']: r for r in records}; changes = []; errors = []
    for oid in targets:
        record = by_id[oid]
        try:
            patch = extract_target(value, oid, PLACEMENT)
            # No size/name/Y/label field can be changed by this correction.
            merged = dict(record['accepted'], **patch)
            accepted, bad = collect_fields(merged, bank)
            if bad: raise ValueError(str(bad))
            realize(accepted, bank, hfov)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(dict(id=oid, error=str(exc))); continue
        before = deepcopy(record['accepted'])
        if before != accepted:
            record['accepted'] = accepted
            changes.append(dict(id=oid, before=before, after=deepcopy(accepted)))
    return dict(changes=changes, errors=errors, inventory_changed=False)


EXPLANATION = original.EXPLANATION + (
    ' This task predicts additional instances around the camera, not a reconstruction of objects in the local photograph. '
    'Empty O is legal. The functional context supplies semantic evidence, never measured hidden geometry. '
    'clearance_m is a gap to the camera visibility boundary, NOT the centre distance to camera or a wall gap. '
    'Choose along_m and clearance_m jointly to obtain a plausible centre distance for the full object. '
    'When @camera is the only Y reference, an offset of zero puts the chosen target point at camera level, '
    'not at a floor or an unknown height. Zero remains legal when semantically warranted. '
    'All metric hidden coordinates remain assumptions, including when observed numeric references are present.')
