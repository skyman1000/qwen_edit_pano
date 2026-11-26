"""v6-derived single-world contracts: shared instances and executable group layout.

Only identity, finite geometry, taxonomy and executable references are admission
contracts. Counts, evidence strength and approximate box overlap are not gates.
Offsets use camera axes or a FIXED group frame, never a later facing rotation.
"""
from copy import deepcopy
import math

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from ..common import ELIGIBLE, field, finite_vector, validate_graph
from .anchored_scm_contracts_v1 import digest, frozen_observation, identifier
from .assembly_taxonomy import vocabulary
from .functional_pano_contracts_v6 import yaw_size
from . import flat_world_geometry

KIND = 'functional_shared_instance_group_layout_v10_from_v6'
PARENTS = {'F': [], 'C': ['F'], 'X': ['C']}
CONTEXT = {'F': [], 'C': ['RGB', 'O'], 'X': ['O', 'camera']}
CAPACITY = 128  # Response capacity; never a furnishing target.


def obj(properties, required=None):
    return dict(type='object', properties=properties,
                required=list(properties if required is None else required), additionalProperties=False)


def arr(item): return dict(type='array', items=item)


STRING = dict(type='string', minLength=1, pattern=r'\S')
NUMBER = dict(type='number')
NULL_REF = dict(type=['string', 'null'])
VEC3 = dict(type='array', items=NUMBER, minItems=3, maxItems=3)
VEC2 = dict(type='array', items=NUMBER, minItems=2, maxItems=2)
SIZE = dict(type='array', items=dict(type='number', exclusiveMinimum=0), minItems=3, maxItems=3)
REFS = dict(type='array', items=STRING, uniqueItems=True)
FUNCTIONAL_SCHEMA = obj(dict(scene_use=STRING,
    visual_basis=arr(obj(dict(observed_ids=REFS, cue=STRING))), unseen_organization=STRING,
    activity_groups=arr(obj(dict(activity=STRING, organization=STRING, observed_anchor_ids=REFS))),
    assumptions=arr(STRING), visible_omissions=dict(type='string')))
GROUP = obj(dict(key=STRING, activity=STRING, reason=STRING,
    function_ref=dict(type=['integer', 'null'], minimum=0), anchor_ref=STRING,
    offset_m=VEC3, yaw_deg=NUMBER, members=arr(obj(dict(ref=STRING, role=STRING)))))
FRAME = dict(enum=['camera', 'group'])
PLACEMENT = dict(oneOf=[
    obj(dict(mode=dict(const='free'), center_m=VEC3)),
    obj(dict(mode=dict(const='group'), offset_m=VEC3)),
    obj(dict(mode=dict(const='relative'), parent_ref=STRING, frame=FRAME, offset_m=VEC3)),
    obj(dict(mode=dict(const='on_top'), parent_ref=STRING, frame=FRAME, offset_xz_m=VEC2)),
])
ENTITY = obj(dict(key=STRING, category_id=dict(type='integer', enum=sorted(ELIGIBLE)),
    description=STRING, reason=STRING, group_ref=NULL_REF, role=STRING,
    size_m=SIZE, yaw_deg=NUMBER, placement=PLACEMENT, facing_ref=NULL_REF))
CONFIG_SCHEMA = obj(dict(world_reason=STRING, groups=arr(GROUP), objects=arr(ENTITY)))
OBJECT_UPDATE = obj(dict(id=STRING, reason=STRING, placement=PLACEMENT, yaw_deg=NUMBER,
    size_m=SIZE, facing_ref=NULL_REF), required=['id', 'reason'])
GROUP_UPDATE = obj(dict(id=STRING, reason=STRING, offset_m=VEC3, yaw_deg=NUMBER), required=['id', 'reason'])
REVIEW_SCHEMA = obj(dict(review_notes=STRING, additional_groups=arr(GROUP), additional_objects=arr(ENTITY),
    group_updates=arr(GROUP_UPDATE), object_updates=arr(OBJECT_UPDATE),
    aliases=arr(obj(dict(duplicate_id=STRING, canonical_id=STRING, reason=STRING)))))
SCHEMAS = dict(functional_organization=FUNCTIONAL_SCHEMA,
               joint_world_configuration=CONFIG_SCHEMA, compiled_world_review=REVIEW_SCHEMA)
for _schema in SCHEMAS.values(): Draft202012Validator.check_schema(_schema)


def wire(value, schema):
    errors = list(Draft202012Validator(schema).iter_errors(value))
    if errors:
        error = best_match(errors)
        path = '$'+''.join('['+str(p)+']' if isinstance(p, int) else '.'+p for p in error.absolute_path)
        raise ValueError(path+': '+error.message)
    def finite(v):
        if isinstance(v, float) and not math.isfinite(v): raise ValueError('Nonfinite JSON number')
        if isinstance(v, dict):
            for x in v.values(): finite(x)
        elif isinstance(v, list):
            for x in v: finite(x)
    finite(value)
    return value


def functional_answer(value, observed):
    wire(value, FUNCTIONAL_SCHEMA)
    known = {o['track_id'] for o in observed['objects']}
    for row in value['visual_basis']+value['activity_groups']:
        ids = row.get('observed_ids', row.get('observed_anchor_ids'))
        if set(ids)-known: raise ValueError('Visual evidence can reference only original O IDs: '+str(sorted(known)))
    return deepcopy(value)


def _register(raw_groups, raw_objects, observed, previous=None):
    """Translate response-local names ONCE; previous world IDs stay canonical."""
    previous = previous or dict(groups=[], objects=[])
    old_groups = {g['id'] for g in previous['groups']}
    old_objects = {o['id'] for o in previous['objects']}
    observed_ids = {o['track_id'] for o in observed['objects']}
    occupied = old_groups | old_objects | observed_ids | {'camera'}
    local_names = set()
    def ids(rows, prefix, existing):
        start = max([int(x[len(prefix):]) for x in existing if x.startswith(prefix)]+[-1])+1
        result = []
        for i, row in enumerate(rows):
            key = identifier(row['key'])
            if key in occupied or key in local_names: raise ValueError('Ambiguous or repeated local key: '+key)
            local_names.add(key)
            result.append(dict(deepcopy(row), id=f'{prefix}{start+i:03d}'))
        return result
    groups = ids(raw_groups, 'grp_', old_groups)
    objects = ids(raw_objects, 'hidden_', old_objects)
    if len(objects)+len(old_objects) > CAPACITY: raise ValueError('Response capacity exceeded; no silent truncation')
    gm = {g['key']:g['id'] for g in groups}; om = {o['key']:o['id'] for o in objects}
    known_g = old_groups | set(gm.values()); known_o = old_objects | observed_ids | set(om.values())
    def reference(ref, mapping, known):
        if ref is None: return None
        ref = mapping.get(ref, ref)
        if ref not in known: raise ValueError('Unknown instance/group reference: '+str(ref))
        return ref
    def placement(p):
        p = deepcopy(p)
        if 'parent_ref' in p: p['parent_ref'] = reference(p['parent_ref'], om, known_o)
        return p
    for group in groups:
        if group['anchor_ref'] != 'camera' and group['anchor_ref'] not in observed_ids:
            raise ValueError('Group anchors are camera or exact immutable O IDs')
        for member in group['members']: member['ref'] = reference(member['ref'], om, known_o)
    for entity in objects:
        entity['group_ref'] = reference(entity['group_ref'], gm, known_g)
        entity['facing_ref'] = reference(entity['facing_ref'], om, known_o)
        entity['placement'] = placement(entity['placement'])
    return groups, objects, reference, placement, gm, om


def validate_configuration(config, observed, functional):
    """Validate canonical identity and placement dependencies, not scene taste."""
    obs = {o['track_id']:o for o in observed['objects']}
    groups = {g['id']:g for g in config['groups']}; objects = {o['id']:o for o in config['objects']}
    if len(groups) != len(config['groups']) or len(objects) != len(config['objects']): raise ValueError('Repeated canonical ID')
    if (set(groups) & (set(objects) | set(obs))) or set(objects) & set(obs): raise ValueError('World ID namespaces overlap')
    known = set(obs) | set(objects)
    for g in groups.values():
        f = g['function_ref']
        if f is not None and (type(f) is not int or not 0 <= f < len(functional['activity_groups'])):
            raise ValueError('function_ref is a zero-based F.activity_groups index or null')
        if g['anchor_ref'] not in {'camera', *obs}: raise ValueError('Unknown observed group anchor')
        for m in g['members']:
            if m['ref'] not in known: raise ValueError('Unknown member instance '+m['ref'])
    for o in objects.values():
        gid = o['group_ref']; p = o['placement']
        if gid is not None and gid not in groups: raise ValueError('Unknown primary group '+gid)
        if (p['mode'] == 'group' or p.get('frame') == 'group') and gid is None:
            raise ValueError('Group-frame placement needs group_ref')
        if p['mode'] == 'free' and gid is not None:
            raise ValueError('Grouped root uses mode=group, offset_m; free is for ungrouped singletons')
        if 'parent_ref' in p and (p['parent_ref'] not in known or p['parent_ref'] == o['id']):
            raise ValueError('Placement parent must be another exact known instance')
        if o['facing_ref'] is not None and (o['facing_ref'] not in known or o['facing_ref'] == o['id']):
            raise ValueError('Facing target must be another exact known instance')
        if type(o['category_id']) is not int or o['category_id'] not in ELIGIBLE or str(o['category_id']) not in vocabulary()['categories']:
            raise ValueError('New category must belong to the pinned training object table')
    completed = set()
    def visit(oid, stack):
        if oid in obs or oid in completed: return
        if oid in stack: raise ValueError('Cyclic primary placement dependencies')
        parent = objects[oid]['placement'].get('parent_ref')
        if parent: visit(parent, stack | {oid})
        completed.add(oid)
    for oid in objects: visit(oid, set())
    return config


def proposal_answer(value, observed, functional):
    wire(value, CONFIG_SCHEMA)
    groups, objects, *_ = _register(value['groups'], value['objects'], observed)
    result = dict(world_reason=value['world_reason'], groups=groups, objects=objects,
                  aliases=[], review_notes='Initial joint configuration')
    return validate_configuration(result, observed, functional)


def apply_review(value, initial, observed, functional):
    """One patch: no observed writes, no inventory deletion except identity alias."""
    wire(value, REVIEW_SCHEMA)
    groups, objects, ref, placement, gm, om = _register(value['additional_groups'], value['additional_objects'], observed, initial)
    result = deepcopy(initial); result['groups'].extend(groups); result['objects'].extend(objects)
    gb = {g['id']:g for g in result['groups']}; ob = {o['id']:o for o in result['objects']}
    observed_ids = {o['track_id'] for o in observed['objects']}; known_o = set(ob) | observed_ids
    for rows, bank, allowed in [(value['group_updates'], gb, {'offset_m','yaw_deg'}),
                                (value['object_updates'], ob, {'placement','yaw_deg','size_m','facing_ref'})]:
        updated = set()
        for update in rows:
            oid = update['id']  # Patches target stable IDs, never guess a local spelling.
            if oid not in bank or oid in updated: raise ValueError('Update target is not a unique mutable ID: '+oid)
            changes = set(update) & allowed
            if not changes: raise ValueError('An update must contain an actual layout change')
            updated.add(oid)
            for k in changes:
                v = deepcopy(update[k])
                if k == 'placement': v = placement(v)
                if k == 'facing_ref': v = ref(v, om, known_o)
                bank[oid][k] = v
    aliases = {}
    for row in value['aliases']:
        a, b = ref(row['duplicate_id'], om, known_o), ref(row['canonical_id'], om, known_o)
        if a not in ob or a == b or a in aliases: raise ValueError('Alias source must be a distinct new instance')
        aliases[a] = b
    def canonical(oid):
        seen = set()
        while oid in aliases:
            if oid in seen: raise ValueError('Cyclic identity aliases')
            seen.add(oid); oid = aliases[oid]
        return oid
    for oid in aliases: canonical(oid)
    result['objects'] = [o for o in result['objects'] if o['id'] not in aliases]
    for o in result['objects']:
        o['facing_ref'] = canonical(o['facing_ref'])
        if 'parent_ref' in o['placement']: o['placement']['parent_ref'] = canonical(o['placement']['parent_ref'])
    # Register primary roles explicitly BEFORE removing aliases, preserving their
    # functional contributions when canonical identity redirects them to O.
    for original in initial['objects']+objects:
        if original['group_ref']:
            gb[original['group_ref']]['members'].append(dict(ref=canonical(original['id']), role=original['role']))
    for g in result['groups']:
        members = {}
        for m in g['members']: members[(canonical(m['ref']),m['role'])] = dict(ref=canonical(m['ref']),role=m['role'])
        g['members'] = list(members.values())
    result['aliases'] = [dict(row, duplicate_id=ref(row['duplicate_id'], om, known_o),
        canonical_id=canonical(ref(row['canonical_id'], om, known_o))) for row in value['aliases']]
    result['review_notes'] = value['review_notes']
    return validate_configuration(result, observed, functional)


def rotate(v, yaw):
    a = math.radians(yaw); x, y, z = v
    return [math.cos(a)*x+math.sin(a)*z, y, -math.sin(a)*x+math.cos(a)*z]


def compile_world(observed, config, hfov, image_size):
    """Execute primary placement once; facing never feeds back into its frame."""
    state = deepcopy(observed); state['scope'] = 'full'
    bank = {o['track_id']:o for o in observed['objects']}; specs = {o['id']:o for o in config['objects']}
    group_bank = {g['id']:g for g in config['groups']}; frames = {}; centers = {}; visiting = set()
    for g in config['groups']:
        base = [0.,0.,0.] if g['anchor_ref'] == 'camera' else bank[g['anchor_ref']]['center_local_m']['value']
        if not finite_vector(base, 3): raise ValueError('Selected observed anchor has no finite 3D center')
        frames[g['id']] = [base[k]+g['offset_m'][k] for k in range(3)]
    def position(oid):
        if oid in bank: return bank[oid]['center_local_m']['value']
        if oid in centers: return centers[oid]
        if oid in visiting: raise ValueError('Cyclic primary placement dependencies')
        visiting.add(oid); o = specs[oid]; p = o['placement']; gid = o['group_ref']
        if p['mode'] == 'free': center = list(p['center_m'])
        elif p['mode'] == 'group':
            v = rotate(p['offset_m'], group_bank[gid]['yaw_deg']); center = [frames[gid][k]+v[k] for k in range(3)]
        else:
            host = p['parent_ref']; base = position(host)
            if not finite_vector(base, 3): raise ValueError('Selected parent has no finite 3D center: '+host)
            offset = p.get('offset_m') if p['mode'] == 'relative' else [p['offset_xz_m'][0], 0., p['offset_xz_m'][1]]
            if p['frame'] == 'group': offset = rotate(offset, group_bank[gid]['yaw_deg'])
            center = [base[k]+offset[k] for k in range(3)]
            if p['mode'] == 'on_top':
                hs = specs[host]['size_m'] if host in specs else bank[host]['size_aabb_local_m']['value']
                if not finite_vector(hs, 3): raise ValueError('Selected support has no finite 3D size: '+host)
                center[1] = base[1]+(hs[1]+o['size_m'][1])/2
        if not finite_vector(center, 3): raise ValueError('Compiled center is not finite: '+oid)
        visiting.remove(oid); centers[oid] = center; return center
    for oid in specs: position(oid)
    yaw = {}
    for oid, o in specs.items():
        yaw[oid] = o['yaw_deg']+(group_bank[o['group_ref']]['yaw_deg'] if o['group_ref'] else 0.)
        if o['facing_ref']:
            target = position(o['facing_ref']); source = centers[oid]
            if not finite_vector(target, 3): raise ValueError('Facing target has no finite 3D center')
            dx, dz = target[0]-source[0], target[2]-source[2]
            if math.hypot(dx, dz) > 1e-8: yaw[oid] = math.degrees(math.atan2(dx, dz))
        yaw[oid] = (yaw[oid]+180.) % 360.-180.
    for o in config['objects']:
        oid = o['id']; category = vocabulary()['categories'][str(o['category_id'])]
        state['objects'].append(dict(track_id=oid, raw_category=category, description=o['description'],
            object_type=category, dataset_category_label=category,
            category_id=field(o['category_id'], 'pinned_dataset_category_selection'),
            center_local_m=field(centers[oid], 'executable_group_layout'),
            size_aabb_local_m=field(yaw_size(o['size_m'], yaw[oid]), 'final_yaw_AABB'),
            intrinsic_size_m=field(o['size_m'], 'joint_approximate_size'),
            orientation_yaw_camera_deg=field(yaw[oid], 'final_functional_orientation'),
            bbox2d_visible_xyxy_norm=field(None, reason='unobserved_instance_hypothesis'),
            in_primary_room=field(None, reason='unknown_room_boundary'), local_evidence='unobserved',
            functional_group_id=o['group_ref'], functional_role=o['role'], functional_reason=o['reason'], visual_color='#e88c13'))
    frozen_observation(observed, state); validate_graph(state)
    actual = {o['track_id']:o for o in state['objects']}; relations = []; support_pairs = set()
    for oid, o in specs.items():
        p = o['placement']; kind = p['mode']; c = centers[oid]
        if kind in ('relative','group'):
            base = frames[o['group_ref']] if kind == 'group' else actual[p['parent_ref']]['center_local_m']['value']
            offset = p['offset_m']
            if kind == 'group' or p.get('frame') == 'group': offset = rotate(offset,group_bank[o['group_ref']]['yaw_deg'])
            error = math.dist(actual[oid]['center_local_m']['value'],[base[k]+offset[k] for k in range(3)])
            relations.append(dict(type=kind,a=oid,b=p.get('parent_ref',o['group_ref']),position_error_m=error,satisfied=error<1e-6))
        elif kind == 'on_top':
            host = actual[p['parent_ref']]; hc, hs = host['center_local_m']['value'], host['size_aabb_local_m']['value']
            size = actual[oid]['size_aabb_local_m']['value']
            ext = [min(c[k]+size[k]/2,hc[k]+hs[k]/2)-max(c[k]-size[k]/2,hc[k]-hs[k]/2) for k in (0,2)]
            gap = c[1]-size[1]/2-(hc[1]+hs[1]/2)
            offset = [p['offset_xz_m'][0],0.,p['offset_xz_m'][1]]
            if p['frame'] == 'group': offset = rotate(offset,group_bank[o['group_ref']]['yaw_deg'])
            horizontal_error = math.hypot(c[0]-hc[0]-offset[0],c[2]-hc[2]-offset[2])
            row = dict(type='on_top',a=oid,b=p['parent_ref'],vertical_gap_m=gap,
                horizontal_offset_error_m=horizontal_error,xz_contact_proxy=bool(min(ext)>0.),
                satisfied=abs(gap)<1e-6 and horizontal_error<1e-6 and min(ext)>0.,
                interpretation='camera-Y AABB top approximation, not verified physical contact')
            relations.append(row); support_pairs.add(frozenset((oid,p['parent_ref'])))
        if o['facing_ref']:
            target = position(o['facing_ref']); dx, dz = target[0]-c[0], target[2]-c[2]
            defined = math.hypot(dx,dz)>1e-8
            error = abs((yaw[oid]-math.degrees(math.atan2(dx,dz))+180.)%360.-180.) if defined else None
            relations.append(dict(type='facing',a=oid,b=o['facing_ref'],angular_error_deg=error,
                satisfied=defined and error<1e-6,interpretation='assumed useful front'))
    geometry = flat_world_geometry.review(observed,state['objects'][len(observed['objects']):],hfov,image_size)
    geometry['dependencies_predicted'] = bool(relations)
    for pair in geometry['overlap_candidates']:
        pair['declared_top_support_pair'] = frozenset((pair['a'],pair['b'])) in support_pairs
    coincident = []
    items = list(actual.values()); new_ids = set(specs)
    for i, a in enumerate(items):
        for b in items[i+1:]:
            if a['track_id'] not in new_ids and b['track_id'] not in new_ids: continue
            ca, cb = a['center_local_m']['value'], b['center_local_m']['value']
            if finite_vector(ca,3) and finite_vector(cb,3) and math.dist(ca,cb)<1e-6:
                coincident.append(dict(a=a['track_id'],b=b['track_id'],same_class=a['category_id']['value']==b['category_id']['value']))
    memberships = deepcopy(config['groups'])
    for o in config['objects']:
        if o['group_ref']:
            g = next(g for g in memberships if g['id']==o['group_ref'])
            m = dict(ref=o['id'],role=o['role'])
            if m not in g['members']: g['members'].append(m)
    audit = dict(observed_preserved=True,new_categories_valid=True,finite_geometry=True,
        unmapped_observed_ids=[o['track_id'] for o in observed['objects'] if not o['category_id']['valid']],
        retained_new_ids=list(specs),compiled_relations=relations,
        unresolved_relations=[r for r in relations if not r['satisfied']],coincident_centers=coincident,
        group_frames=frames,functional_memberships=memberships,geometry_advisory=geometry,
        objects_removed_by_geometry=[],geometry_is_advisory=True,
        gravity_verified=False,floor_verified=False,semantics_verified=False,physical_validity_verified=False)
    return state, audit


def preview_packet(state, config, audit):
    return dict(configuration={k:[{a:b for a,b in x.items() if a!='key'} for x in config[k]] for k in ('groups','objects')},
        actual_objects=[dict(id=o['track_id'],description=o.get('description'),category_id=o['category_id']['value'],
            center_m=o['center_local_m']['value'],size_aabb_m=o['size_aabb_local_m']['value'],
            yaw_deg=o.get('orientation_yaw_camera_deg',{}).get('value'),observed=o['local_evidence']=='visible') for o in state['objects']],
        compiled_relations=audit['compiled_relations'],unresolved_relations=audit['unresolved_relations'],
        coincident_centers=audit['coincident_centers'],geometry_advisory=audit['geometry_advisory'],
        functional_memberships=audit['functional_memberships'])
