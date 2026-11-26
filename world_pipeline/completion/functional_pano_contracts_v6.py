"""One functional hypothesis, one object configuration, approximate layout.

Identity, dataset classes and finite geometry are contracts. Functional
necessity, object counts, box overlap and exact support are not admission gates.
"""
from copy import deepcopy
import math

from ..common import ELIGIBLE, field, finite_vector, validate_graph
from .assembly_taxonomy import vocabulary
from .anchored_scm_contracts_v1 import digest, frozen_observation, identifier, keys, number, refs, text
from . import view_space_objects as chart
from . import flat_world_geometry

KIND = 'functional_surrounding_world_scoped_references_v6'
PARENTS = {'F': [], 'C': ['F'], 'X': ['C']}
CONTEXT = {'F': [], 'C': ['RGB', 'O'], 'X': ['O', 'camera']}
CAPACITY = 128  # Response capacity, never a target or a minimum.


def functional_answer(value, observed):
    keys(value, ('scene_use', 'visual_basis', 'unseen_organization', 'activity_groups', 'assumptions', 'visible_omissions'))
    known = {o['track_id'] for o in observed['objects']}
    for cue in value['visual_basis']:
        keys(cue, ('observed_ids', 'cue')); refs(cue['observed_ids'], known, 'visual observed IDs')
        text(cue['cue'], 'visual cue')
    for group in value['activity_groups']:
        keys(group, ('activity', 'organization', 'observed_anchor_ids'))
        refs(group['observed_anchor_ids'], known, 'observed anchors')
        text(group['activity'], 'activity'); text(group['organization'], 'organization')
    for key in ('scene_use', 'unseen_organization', 'visible_omissions'):
        text(value[key], key)
    if not isinstance(value['assumptions'], list): raise ValueError('assumptions must be an array')
    for item in value['assumptions']: text(item, 'assumption')
    return deepcopy(value)


def placement_attributes(row):
    # A zero gap is a valid boundary placement. The numerical compiler already
    # uses a tiny positive epsilon to keep the box strictly outside the view.
    gap = number(row.get('clearance_m'), 'clearance_m')
    if gap < 0: raise ValueError('clearance_m must be nonnegative')
    result = chart.attributes(dict(row, clearance_m=max(gap, 1e-4)))
    result['clearance_m'] = gap
    return result


def object_rows(rows, existing=(), observed=None):
    if not isinstance(rows, list) or len(rows)+len(existing) > CAPACITY:
        raise ValueError('Object response capacity exceeded; never silently truncate')
    # Local keys live in this RESPONSE, not in the world-ID namespace. A
    # previous response can use the same local spelling without changing an
    # existing world reference. Only actual known-ID ambiguity is rejected.
    known = {o['id'] for o in existing} | {o['track_id'] for o in (observed or {'objects': []})['objects']}
    seen = set(); result = []
    required = {'key', 'category_id', 'description', 'functional_group', 'reason', *chart.FIELDS}
    for row in rows:
        if not isinstance(row, dict) or not required <= set(row) or set(row)-required-{'support_ref', 'facing_ref', 'support_offset_xz'}:
            raise ValueError('Each object needs category, description, group/reason and six chart attributes; support/facing refs optional')
        key = identifier(row['key'])
        if key in seen or key in known:
            raise ValueError('Local key is repeated or collides with an exact known instance ID: '+key)
        seen.add(key); cid = row['category_id']
        if type(cid) is not int or cid not in ELIGIBLE or str(cid) not in vocabulary()['categories']:
            raise ValueError('Choose a physical-object ID from the supplied dataset table')
        item = dict(id=f'hidden_{len(existing)+len(result):03d}', key=key, category_id=cid,
                    **placement_attributes(row))
        for name in ('description', 'functional_group', 'reason'):
            item[name] = text(row[name], name)
        for name in ('support_ref', 'facing_ref'):
            ref = row.get(name)
            if ref is not None: identifier(ref)
            item[name] = ref
        offset = row.get('support_offset_xz', [0., 0.])
        if not finite_vector(offset, 2): raise ValueError('support_offset_xz is a finite [dx,dz] vector')
        item['support_offset_xz'] = list(offset)
        result.append(item)
    local = {o['key']: o['id'] for o in result}
    for item in result:
        for relation in ('support_ref', 'facing_ref'):
            ref = item[relation]
            if ref in local: item[relation] = local[ref]
            elif ref is not None and ref not in known: raise ValueError('Unknown layout reference: '+ref)
    return result


def proposal_answer(value, observed):
    keys(value, ('world_reason', 'objects'))
    result = dict(world_reason=text(value['world_reason'], 'world_reason'), objects=object_rows(value['objects'], observed=observed))
    configuration(result['objects'], dict(additional_objects=[], aliases=[], coverage_notes='initial configuration'), observed)
    return result


def review_answer(value, initial, observed):
    keys(value, ('coverage_notes', 'additional_objects', 'aliases'))
    additional = object_rows(value['additional_objects'], initial, observed)
    known = {o['id'] for o in initial+additional} | {o['track_id'] for o in observed['objects']}
    new = {o['id'] for o in initial+additional}; aliases = []; seen = set()
    if not isinstance(value['aliases'], list): raise ValueError('aliases must be an array')
    for row in value['aliases']:
        keys(row, ('duplicate_id', 'canonical_id', 'reason'))
        a, b = row['duplicate_id'], row['canonical_id']
        if a not in new or b not in known or a == b or a in seen:
            raise ValueError('Only an exact new physical identity can alias another known instance')
        seen.add(a); aliases.append(dict(row, reason=text(row['reason'], 'alias reason')))
    result = dict(coverage_notes=text(value['coverage_notes'], 'coverage_notes'), additional_objects=additional, aliases=aliases)
    configuration(initial, result, observed)
    return result


def configuration(initial, review, observed):
    objects = initial+review['additional_objects']; aliases = {r['duplicate_id']: r['canonical_id'] for r in review['aliases']}
    known = {o['id'] for o in objects} | {o['track_id'] for o in observed['objects']}
    def canonical(ref):
        # Already canonicalized by the parser for the response that supplied
        # this relation. Never reinterpret it using a later response's keys.
        seen = set()
        if ref is not None and ref not in known: raise ValueError('Unknown layout reference: '+str(ref))
        while ref in aliases:
            if ref in seen: raise ValueError('Cyclic identity aliases')
            seen.add(ref); ref = aliases[ref]
        return ref
    for oid in aliases: canonical(oid)
    selected = []
    for item in objects:
        if item['id'] in aliases: continue
        obj = deepcopy(item)
        for relation in ('support_ref', 'facing_ref'):
            obj[relation] = canonical(obj[relation])
            if obj[relation] == obj['id']: raise ValueError('An instance cannot support or face itself')
        selected.append(obj)
    support = {obj['id']: obj['support_ref'] for obj in selected}
    for oid in support:
        seen = set(); node = oid
        while node in support:
            if node in seen: raise ValueError('Cyclic requested supports')
            seen.add(node); node = support[node]
    return dict(objects=selected, aliases=review['aliases'], coverage_notes=review['coverage_notes'])


def yaw_size(size, yaw):
    a = math.radians(yaw); w, h, d = size
    return [abs(math.cos(a))*w+abs(math.sin(a))*d, h, abs(math.sin(a))*w+abs(math.cos(a))*d]


def compile_world(observed, config, hfov, image_size):
    state = deepcopy(observed); state['scope'] = 'full'; bank = {o['track_id']: o for o in state['objects']}
    objects = {o['id']: o for o in config['objects']}; resolved = {}; visiting = set(); relations = []
    def place(oid):
        if oid in resolved: return resolved[oid]
        if oid in visiting: raise ValueError('Cyclic requested supports')
        visiting.add(oid); obj = objects[oid]
        pose = chart.realize(dict(obj, clearance_m=max(obj['clearance_m'], 1e-4)), hfov)[0]
        center = list(pose['center']); support = obj['support_ref']
        if support:
            host = place(support) if support in objects else bank[support]
            hc, hs = host['center_local_m']['value'], host['size_aabb_local_m']['value']
            dx, dz = obj['support_offset_xz']
            center = [hc[0]+dx, hc[1]+(hs[1]+obj['size_m'][1])/2, hc[2]+dz]
            relations.append(dict(type='on_top', a=oid, b=support, interpretation='camera-Y box-top approximation'))
        cid = obj['category_id']; category = vocabulary()['categories'][str(cid)]
        actual = dict(track_id=oid, raw_category=category, description=obj['description'], object_type=category,
            dataset_category_label=category, category_id=field(cid, 'joint_dataset_category_selection'),
            center_local_m=field(center, 'approximate_functional_layout'),
            size_aabb_local_m=field(pose['size_aabb'], 'intrinsic_size_and_yaw'),
            intrinsic_size_m=field(obj['size_m'], 'joint_approximate_size'),
            orientation_yaw_camera_deg=field(obj['yaw_deg'], 'joint_approximate_yaw'),
            bbox2d_visible_xyxy_norm=field(None, reason='unobserved_instance_hypothesis'),
            in_primary_room=field(None, reason='unknown_room_boundary'), local_evidence='unobserved',
            functional_group_id=obj['functional_group'], functional_reason=obj['reason'], visual_color='#e88c13')
        visiting.remove(oid); resolved[oid] = actual; return actual
    for oid in objects: place(oid)
    for oid, spec in objects.items():
        target = spec['facing_ref']
        if target:
            source = resolved[oid]; dest = resolved.get(target, bank.get(target))
            a, b = source['center_local_m']['value'], dest['center_local_m']['value']
            if math.hypot(b[0]-a[0], b[2]-a[2]) > 1e-8:
                yaw = math.degrees(math.atan2(b[0]-a[0], b[2]-a[2]))
                source['orientation_yaw_camera_deg']['value'] = yaw
                source['size_aabb_local_m']['value'] = yaw_size(spec['size_m'], yaw)
            relations.append(dict(type='facing', a=oid, b=target, interpretation='approximate useful-front assumption'))
    state['objects'].extend(resolved[obj['id']] for obj in config['objects'])
    frozen_observation(observed, state); validate_graph(state)
    review = flat_world_geometry.review(observed, state['objects'][len(observed['objects']):], hfov, image_size)
    audit = dict(observed_preserved=True, new_categories_valid=True, finite_geometry=True,
        unmapped_observed_ids=[o['track_id'] for o in observed['objects'] if not o['category_id']['valid']],
        retained_new_ids=[o['id'] for o in config['objects']], compiled_relations=relations,
        geometry_advisory=review, objects_removed_by_geometry=[], geometry_is_advisory=True,
        clearance_compilation={o['id']:dict(requested_m=o['clearance_m'], effective_m=max(o['clearance_m'],1e-4))
                               for o in config['objects']},
        gravity_verified=False, floor_verified=False, semantics_verified=False, physical_validity_verified=False)
    return state, audit
