"""Object-body taxonomy and explicit camera-Y levels, without supports/floors."""
from copy import deepcopy
import math
import re

from . import context_world_contracts as previous
from . import referenced_world_contracts as lexical

FIELDS = previous.FIELDS
POINTS = previous.POINTS
PLACEMENT = previous.PLACEMENT
reference_bank = previous.reference_bank
context_answer = previous.context_answer
name_answer = previous.name_answer
collect_fields = previous.collect_fields
extract_target = previous.extract_target
realize = previous.realize
duplicate_pairs = previous.duplicate_pairs
duplicate_updates = previous.duplicate_updates
canonical_angle = previous.canonical_angle
EXPLANATION = previous.EXPLANATION


def words(value): return re.findall(r'[a-z0-9]+', value.casefold())


def core_words(name):
    tokens = words(name)
    # Keep intrinsic compounds such as chest of drawers. Remove locative or
    # purpose tails before asking any model to classify the physical noun.
    stop = {'on', 'in', 'at', 'near', 'beside', 'under', 'above', 'with', 'for', 'to'}
    cut = next((i for i,w in enumerate(tokens) if i and w in stop), len(tokens))
    return tokens[:cut]


def inflections(phrase):
    """Exact lookup candidates only; never assign a class by stemming alone."""
    tokens = phrase.split(); last = tokens[-1]; result = [phrase]
    stems = []
    if last.endswith('ies') and len(last) > 3: stems.append(last[:-3] + 'y')
    if last.endswith('s') and not last.endswith(('ss', 'us', 'is')) and len(last) > 3:
        stems.append(last[:-1])
    if last.endswith(('ches','shes','xes','zes','sses')): stems.append(last[:-2])
    for stem in stems:
        candidate = ' '.join(tokens[:-1] + [stem])
        if candidate not in result: result.append(candidate)
    return result


def name_review(name):
    full = lexical.name_review(name)
    if not isinstance(name,str) or not name.strip(): return full
    core = core_words(name)
    initial = lexical.name_review(' '.join(core))
    if initial['status'] in ('excluded', 'needs_name'): return initial
    canonical = {' '.join(words(v)) for v in lexical.flat.base.vocabulary()['categories'].values()}
    if ' '.join(words(name)) in canonical:
        return dict(initial, classification_name=' '.join(words(name)), noun_core=' '.join(words(name)))
    # The rightmost physical noun is checked before modifier-bearing compounds.
    # Concrete dictionary members may legitimately map to objects/misc.
    for length in range(1, len(core) + 1):
        for phrase in inflections(' '.join(core[-length:])):
            decision = lexical.name_review(phrase)
            if decision['status'] == 'mapped':
                return dict(decision, category_source='project_dictionary_physical_noun',
                    classification_name=phrase, noun_core=' '.join(core),
                    original_name_decision=deepcopy(full), mapping_semantics_verified=False)
    noun = core[-1] if core else name
    return dict(status='needs_category', category_id=None, category_source=None,
        classification_name=noun, noun_core=' '.join(core), original_name_decision=deepcopy(full))


def category_answer(value):
    if not isinstance(value, dict) or 'category_id' not in value:
        raise ValueError('Return category_id and entity_kind')
    kind = value.get('entity_kind', 'uncertain')
    if isinstance(kind,str): kind = kind.strip().lower().replace('-', '_').replace(' ', '_')
    if kind not in ('physical_object', 'spatial_region', 'uncertain'):
        raise ValueError('entity_kind requires physical_object, spatial_region or uncertain')
    if kind == 'spatial_region':
        if value['category_id'] is not None: raise ValueError('A spatial region must have category_id=null')
        cid = None
    else: cid = lexical.category_answer(value)
    return dict(category_id=cid, entity_kind=kind, scope_reported='entity_kind' in value)


def proposal(value, bank):
    result = previous.proposal(value, bank)
    for record in result['records']: record['eligibility'] = name_review(record['name'])
    return result


def vertical_answer(value):
    if not isinstance(value, dict) or not isinstance(value.get('objects'), (list, dict)):
        raise ValueError('Return objects with id,target_y_point,level_y_m,basis')
    return deepcopy(value)


def apply_vertical(value, records, bank, hfov):
    """Exact identities, atomic per-instance Y changes, immutable size and XZ.

    The model's level is a hypothesis for one point of one target box. Convert
    it into the old reference-plus-offset interface without inventing a floor
    or a reference edge to a new object. Bad/missing rows retain previous Y.
    """
    vertical_answer(value)
    payload = value['objects']
    rows = [dict(v, id=k) if isinstance(v, dict) and ('id' not in v or v['id']==k) else None
            for k,v in payload.items()] if isinstance(payload, dict) else payload
    known = {r['id']:r for r in records}; clean = {}; conflicts = set(); errors = []
    for row in rows:
        oid = row.get('id') if isinstance(row, dict) else None
        if not isinstance(oid,str) or oid not in known:
            errors.append(dict(id=oid,error='unknown or conflicting identity')); continue
        if ('name' in row and row['name'] != known[oid]['name']) or ('object_id' in row and row['object_id'] != oid):
            conflicts.add(oid); errors.append(dict(id=oid,error='identity change forbidden')); continue
        point = row.get('target_y_point'); level = row.get('level_y_m')
        if not isinstance(point,str) or point not in POINTS or not lexical.flat.geometry.number(level):
            errors.append(dict(id=oid,error='valid target_y_point and finite level_y_m required')); continue
        item = dict(target_y_point=point,level_y_m=level,
                    basis=row.get('basis') if isinstance(row.get('basis'),str) else '')
        if oid in clean and any(clean[oid][k] != item[k] for k in ('target_y_point','level_y_m')):
            conflicts.add(oid); errors.append(dict(id=oid,error='conflicting vertical predictions'))
        else: clean[oid] = item
    changes = []; decisions = []
    for oid,record in known.items():
        if oid not in clean or oid in conflicts:
            errors.append(dict(id=oid,error='no unambiguous valid vertical prediction; original Y retained')); continue
        prediction = clean[oid]; before = deepcopy(record['accepted'])
        ref = before['vertical_ref_id']; reference = bank[ref]['points']['center']
        merged = dict(before, reference_y_point='center', target_y_point=prediction['target_y_point'],
                      vertical_offset_m=prediction['level_y_m'] - reference)
        try:
            accepted, bad = collect_fields(merged, bank)
            if bad: raise ValueError(str(bad))
            actual,_,_ = realize(accepted, bank, hfov)
            old,_,_ = realize(before, bank, hfov)
            expected = prediction['level_y_m'] - POINTS[prediction['target_y_point']]*before['size_m'][1]
            if not math.isfinite(expected) or abs(actual['center'][1] - expected) > 1e-7:
                raise ValueError('Explicit target level conversion did not preserve Y')
            if actual['center'][::2] != old['center'][::2] or actual['intrinsic_size'] != old['intrinsic_size']:
                raise ValueError('Vertical update attempted to alter size or XZ')
        except (ValueError,KeyError,TypeError) as exc:
            errors.append(dict(id=oid,error=str(exc))); continue
        record['accepted'] = accepted
        decision = dict(id=oid, **prediction, before_center_y_m=old['center'][1],after_center_y_m=actual['center'][1],
                        metric_kind='conditional_hypothesis_not_measurement')
        decisions.append(decision)
        if abs(actual['center'][1] - old['center'][1]) > 1e-7:
            changes.append(dict(decision,before=before,after=deepcopy(accepted)))
    return dict(status='completed' if len(decisions)==len(records) else 'partial_original_Y_retained',
        decisions=decisions,changes=changes,errors=errors,inventory_changed=False,
        observed_objects_changed=False,semantics_verified=False)


VERTICAL_INSTRUCTION = (
    'Predict deliberate vertical coordinates for the SAME fixed hidden object set, conditional on F and O. '
    'Return {"objects":[{"id":"exact ID","target_y_point":"bottom|center|top",'
    '"level_y_m":finite_camera_Y_metres,"basis":"short placement basis"}]}. '
    'level_y_m is the CAMERA Y coordinate of the chosen point of the TARGET box, not its centre by default. '
    'The program computes centre_Y=level_y_m-point_fraction*FULL_height, where bottom=-0.5,center=0,top=0.5. '
    'Use joint scene composition to choose comparable levels where warranted: unequal-height standing objects '
    'need not have the same centre. Belongings on elevated furniture should have compatible vertical levels '
    'rather than inheriting the furniture centre. Mounted objects may use other levels. '
    'Do not force all bottoms to one value; locations, steps, camera tilt and placement may differ. '
    'Y is camera image-up, not measured gravity or height above a reconstructed floor. '
    'With empty O, explicitly choose plausible metric assumptions using F and object sizes; '
    'zero is allowed when meaningful but does not mean unknown. There is no fixed camera height. '
    'No image reconstruction, room shell, floor plane, support dependency graph, new objects, '
    'renaming, category change, size change, horizontal move or alternative world. '
    'Every listed instance remains in this one world. Numerical evidence from O stays read-only.')
