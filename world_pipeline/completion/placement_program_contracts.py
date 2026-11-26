"""Compound-aware labels and optional, executable camera-Y expressions.

The expression graph is a coordinate calculation, not an identified causal or
support graph. Bad components retain original valid poses and all instances.
"""
from copy import deepcopy
import math
import re

from . import semantic_level_contracts as old

FIELDS = old.FIELDS
POINTS = old.POINTS
PLACEMENT = old.PLACEMENT
EXPLANATION = old.EXPLANATION
reference_bank = old.reference_bank
context_answer = old.context_answer
name_answer = old.name_answer
category_answer = old.category_answer
collect_fields = old.collect_fields
extract_target = old.extract_target
realize = old.realize
duplicate_pairs = old.duplicate_pairs
duplicate_updates = old.duplicate_updates


def core_words(name):
    # Hyphen-bound adjective parts are not locative tails (built-in, walk-in,
    # floor-to-ceiling). Underscores remain ordinary model label separators.
    text = name.casefold().replace('_', ' ')
    relation = r'next\s+to|in\s+front\s+of|on|in|at|near|beside|under|above|with|for|to|behind|beneath|below|inside|outside|between'
    for match in re.finditer(r'(?<![\w-])(?:' + relation + r')(?![\w-])', text):
        if old.words(text[:match.start()]):
            text = text[:match.start()]
            break
    return old.words(text)


def name_review(name):
    """Longest exact noun-phrase evidence first; no interior-token lookup.

    Official compound annotations can differ from everyday part semantics.
    Preserve and audit that evidence instead of silently preferring a head.
    Unknown compounds go to the model intact, with location tails removed.
    """
    full = old.lexical.name_review(name)
    if not isinstance(name, str) or not name.strip():
        return full
    core = core_words(name)
    initial = old.lexical.name_review(' '.join(core))
    if initial['status'] in ('excluded', 'needs_name'):
        return initial
    candidates = []
    for start in range(len(core)):
        for phrase in old.inflections(' '.join(core[start:])):
            decision = old.lexical.name_review(phrase)
            if decision['status'] == 'mapped':
                candidates.append(dict(phrase=phrase, category_id=decision['category_id']))
    if candidates:
        chosen = candidates[0]
        return dict(status='mapped', category_id=chosen['category_id'],
                    category_source='project_dictionary_longest_noun_phrase',
                    classification_name=chosen['phrase'], noun_core=' '.join(core),
                    exact_phrase_candidates=candidates, original_name_decision=full,
                    mapping_semantics_verified=False)
    return dict(status='needs_category', category_id=None, category_source=None,
                classification_name=' '.join(core), noun_core=' '.join(core),
                original_name_decision=full)


def proposal(value, bank):
    result = old.proposal(value, bank)
    for record in result['records']:
        record['eligibility'] = name_review(record['name'])
    return result


def program_answer(value):
    if not isinstance(value, dict) or not isinstance(value.get('objects'), (list, dict)):
        raise ValueError('Return objects with exact id and mode keep, offset or on_top')
    if len(value['objects']) > 128:
        raise ValueError('At most 128 expression rows; capacity is not an object quota')
    return deepcopy(value)


def program_layout(records, bank, hfov):
    rows = []
    for record in records:
        actual = realize(record['accepted'], bank, hfov)[0]
        rows.append(dict(id=record['id'], name=record['name'],
                         object_noun=record['eligibility'].get('classification_name', record['name']),
                         full_size_m=actual['intrinsic_size'], horizontal_center_XZ_m=actual['center'][::2],
                         initial_center_y_m=actual['center'][1],
                         initial_y_points={p: actual['center'][1] + f*actual['intrinsic_size'][1] for p, f in POINTS.items()}))
    return rows


def _rows(value):
    payload = value['objects']
    if isinstance(payload, list):
        return payload
    return [dict(v, id=k) if isinstance(v, dict) and v.get('id', k) == k
            else dict(id=k, identity_conflict=True) for k, v in payload.items()]


def _clean(row, record, references):
    if row.get('identity_conflict') or row.get('object_id', record['id']) != record['id']:
        raise ValueError('Conflicting identity')
    if 'name' in row and row['name'] != record['name']:
        raise ValueError('Renaming forbidden')
    forbidden = set(FIELDS) - {'target_y_point', 'reference_y_point'}
    forbidden |= {'category_id', 'center_y_m', 'level_y_m', 'center_local_m'}
    if forbidden.intersection(row):
        raise ValueError('Program cannot rewrite inventory, size, XZ or absolute centre coordinates')
    mode = row.get('mode')
    if mode not in ('keep', 'offset', 'on_top'):
        raise ValueError('mode requires keep, offset or on_top')
    if mode == 'keep':
        if any(k in row for k in ('reference_id', 'reference_y_point', 'target_y_point', 'offset_m', 'gap_m')):
            raise ValueError('keep has no coordinate expression')
        return dict(mode=mode)
    ref = row.get('reference_id')
    if not isinstance(ref, str) or ref not in references or ref == record['id']:
        raise ValueError('reference_id requires a different listed instance, observed ID or @camera')
    if mode == 'on_top':
        if ref == '@camera':
            raise ValueError('Camera is not an object top')
        if any(k in row for k in ('target_y_point', 'reference_y_point', 'offset_m')):
            raise ValueError('on_top defines bottom-to-top; use only gap_m')
        gap = row.get('gap_m')
        if not old.lexical.flat.geometry.number(gap) or gap < 0:
            raise ValueError('gap_m must be finite and nonnegative')
        return dict(mode=mode, reference_id=ref, target_y_point='bottom',
                    reference_y_point='top', offset_m=gap)
    tp, rp, offset = row.get('target_y_point'), row.get('reference_y_point'), row.get('offset_m')
    if not isinstance(tp, str) or tp not in POINTS or not isinstance(rp, str) or rp not in POINTS:
        raise ValueError('Both points require bottom, center or top')
    if not old.lexical.flat.geometry.number(offset):
        raise ValueError('offset_m must be finite')
    if 'gap_m' in row:
        raise ValueError('gap_m belongs only to on_top')
    return dict(mode=mode, reference_id=ref, target_y_point=tp, reference_y_point=rp, offset_m=offset)


def apply_program(value, records, bank, hfov, observed):
    """Evaluate components transactionally, in dependency order, not row order.

    Equations constrain box-point coordinates, not real gravity. on_top is an
    explicitly chosen box hypothesis; AABB footprint containment is necessary
    for this proxy, not a certificate of a real supporting surface.
    """
    program_answer(value)
    known = {r['id']: r for r in records}
    actual = {oid: realize(r['accepted'], bank, hfov)[0] for oid, r in known.items()}
    originals = {oid: deepcopy(r['accepted']) for oid, r in known.items()}
    references = set(bank) | set(known) | {'@camera'}
    parent = {oid: oid for oid in known}

    def find(oid):
        while parent[oid] != oid:
            oid = parent[oid]
        return oid

    errors, parsed, raw_by_id, bad = [], {}, {}, set()
    for row in _rows(value):
        oid = row.get('id') if isinstance(row, dict) else None
        if not isinstance(oid, str) or oid not in known:
            errors.append(dict(id=oid, error='Unknown or missing fixed ID'))
            continue
        ref = row.get('reference_id')
        if isinstance(ref, str) and ref in known:
            parent[find(oid)] = find(ref)
        try:
            clean = _clean(row, known[oid], references)
            if oid in parsed and parsed[oid] != clean:
                raise ValueError('Conflicting duplicate expressions')
            parsed[oid] = clean
            raw_by_id[oid] = deepcopy(row)
        except (ValueError, KeyError, TypeError) as exc:
            bad.add(oid)
            errors.append(dict(id=oid, error=str(exc)))
    for oid in known.keys() - parsed.keys():
        bad.add(oid)
        errors.append(dict(id=oid, error='Missing valid expression; original pose retained'))
    components = {}
    for oid in known:
        components.setdefault(find(oid), []).append(oid)
    observed_boxes = {o['track_id']: o for o in observed['objects']}
    decisions, changes, rejected = [], [], []
    for members in components.values():
        before = {oid: deepcopy(known[oid]['accepted']) for oid in members}
        centers, visiting = {}, set()

        def ref_point(ref, point):
            if ref in known:
                return solve(ref) + POINTS[point] * actual[ref]['intrinsic_size'][1]
            if ref == '@camera':
                return 0.0
            return bank[ref]['points'][point]

        def check_top(oid, ref):
            target = actual[oid]
            if ref in actual:
                center, size = actual[ref]['center'], actual[ref]['size_aabb']
            elif ref in observed_boxes:
                obj = observed_boxes[ref]
                center, size = obj['center_local_m']['value'], obj['size_aabb_local_m']['value']
            else:
                raise ValueError('on_top requires an object with a fixed footprint')
            if any(abs(target['center'][k] - center[k]) + target['size_aabb'][k]/2 > size[k]/2 + 1e-7 for k in (0, 2)):
                raise ValueError('on_top contradicts fixed XZ AABB footprints; no automatic horizontal relocation')

        def solve(oid):
            if oid in centers:
                return centers[oid]
            if oid in visiting:
                raise ValueError('Cyclic coordinate expressions')
            if oid in bad:
                raise ValueError('Component contains a missing, invalid or conflicting expression')
            visiting.add(oid)
            row = parsed[oid]
            if row['mode'] == 'keep':
                center = actual[oid]['center'][1]
            else:
                if row['mode'] == 'on_top':
                    check_top(oid, row['reference_id'])
                center = ref_point(row['reference_id'], row['reference_y_point']) + row['offset_m'] - POINTS[row['target_y_point']]*actual[oid]['intrinsic_size'][1]
            if not math.isfinite(center):
                raise ValueError('Expression result overflows')
            visiting.remove(oid)
            centers[oid] = center
            return center

        try:
            candidates, residuals = {}, {}
            for oid in members:
                center = solve(oid)
                original = before[oid]
                if parsed[oid]['mode'] == 'keep':
                    candidates[oid] = deepcopy(original)
                    continue
                # Compile back into the old, frozen observed-reference interface.
                ref = original['vertical_ref_id']
                merged = dict(original, reference_y_point='center', target_y_point='center',
                              vertical_offset_m=center - bank[ref]['points']['center'])
                accepted, invalid = collect_fields(merged, bank)
                if invalid:
                    raise ValueError(str(invalid))
                converted = realize(accepted, bank, hfov)[0]
                if abs(converted['center'][1] - center) > 1e-7:
                    raise ValueError('Coordinate compilation residual exceeds tolerance')
                if converted['center'][::2] != actual[oid]['center'][::2] or converted['intrinsic_size'] != actual[oid]['intrinsic_size']:
                    raise ValueError('Program changed immutable XZ or size')
                candidates[oid] = accepted
            for oid in members:
                row = parsed[oid]
                residuals[oid] = 0.0 if row['mode'] == 'keep' else centers[oid] + POINTS[row['target_y_point']]*actual[oid]['intrinsic_size'][1] - ref_point(row['reference_id'], row['reference_y_point']) - row['offset_m']
                if not math.isfinite(residuals[oid]) or abs(residuals[oid]) > 1e-7:
                    raise ValueError('Equation residual is nonfinite or exceeds tolerance')
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            rejected.append(dict(ids=members, error=str(exc), action='original_Y_retained_for_entire_component'))
            errors.append(dict(ids=members, error=str(exc)))
            continue
        for oid in members:
            known[oid]['accepted'] = candidates[oid]
            row = parsed[oid]
            decision = dict(id=oid, expression=row, requested=raw_by_id[oid],
                            before_center_y_m=actual[oid]['center'][1], after_center_y_m=centers[oid],
                            component_ids=members, equation_residual_m=residuals[oid],
                            metric_kind='conditional_hypothesis_not_measurement')
            decisions.append(decision)
            if abs(centers[oid] - actual[oid]['center'][1]) > 1e-7:
                changes.append(dict(decision, before=before[oid], after=deepcopy(candidates[oid])))
    # This optional pass cannot introduce new exact same-body duplicates and
    # thereby turn an otherwise exportable inventory into a diagnostic. Roll
    # back affected components together, including their dependent expressions.
    original_pairs = {tuple(p) for p in duplicate_pairs([dict(r, accepted=originals[r['id']]) for r in records], bank, hfov)}
    while True:
        fresh = [p for p in duplicate_pairs(records, bank, hfov) if tuple(p) not in original_pairs]
        if not fresh:
            break
        touched = {oid for pair in fresh for oid in pair}
        rollback = {oid for group in components.values() if touched.intersection(group) for oid in group}
        for oid in rollback:
            known[oid]['accepted'] = deepcopy(originals[oid])
        decisions = [d for d in decisions if d['id'] not in rollback]
        changes = [d for d in changes if d['id'] not in rollback]
        rejected.append(dict(ids=sorted(rollback), error='Program introduced exact duplicate bodies',
                             action='original_Y_retained_for_entire_component'))
        errors.append(dict(ids=sorted(rollback), error='Program introduced exact duplicate bodies'))
    return dict(status='completed' if len(decisions) == len(records) and not errors else 'partial_original_Y_retained',
                decisions=decisions, changes=changes, errors=errors, rejected_components=rejected,
                inventory_changed=False, observed_objects_changed=False,
                accepted_expression_consistency_verified=True, semantics_verified=False,
                physical_validity_verified=False, inferred_support_graph=False)


PROGRAM_INSTRUCTION = (
    'Choose ONE camera-Y coordinate program for this SAME fixed hidden object set, conditional on F and O. '
    'Return {"objects":[...]} with exactly one row per exact ID. Keep every instance. '
    'A row has one of three forms: '
    '{"id":"exact ID","mode":"keep"}; '
    '{"id":"exact ID","mode":"offset","target_y_point":"bottom|center|top",'
    '"reference_id":"exact observed ID, new ID, or @camera","reference_y_point":"bottom|center|top","offset_m":finite_number}; '
    '{"id":"exact ID","mode":"on_top","reference_id":"exact object ID","gap_m":nonnegative_number}. '
    'offset is the signed metric difference TARGET_POINT_Y - REFERENCE_POINT_Y. '
    'The program computes center_i=point_j_Y+offset_m-point_fraction*FULL_height_i; '
    'bottom=-0.5,center=0,top=0.5. New references use their FINAL program coordinates; '
    'no cycles or self references. @camera is the numerical origin, all its points equal zero. '
    'Choose a small number of deliberate independent anchors, then express comparable levels through '
    'appropriate points when warranted, rather than separately guessing all centre values. '
    'Initial Y points are supplied so keep is an informed choice, not an instruction to preserve every value. '
    'Objects of different heights can share a low-Y level without sharing a centre. '
    'An offset is only a coordinate comparison at possibly different locations, not a support relation. '
    'Use on_top ONLY if actually assuming placement above that object: it means target bottom equals '
    'reference top plus gap, AND target XZ AABB footprint fits inside reference footprint. '
    'If fixed XZ does not fit, do not claim on_top; keep or choose a defensible independent placement. '
    'Do not invent a countertop or any absent reference. No mandatory host or relation per object. '
    'Mounted objects and unrelated furniture may use separate levels or keep. '
    'Empty O is legal; use F, sizes and deliberate camera-relative assumptions without claiming measurement. '
    'These are camera-Y box points, not measured gravity, a shared floor or fixed camera height. '
    'Framing, visual balance and aesthetic harmony do not determine metric coordinates. '
    'No basis essay or separately predicted centre_y/level_y; express placement in executable fields. '
    'No new world, new objects, renaming, recategorization, size or horizontal changes. '
    'Invalid components retain their original coordinates, never delete objects. O remains read-only.')
