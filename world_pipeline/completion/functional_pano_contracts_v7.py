"""Shared-instance compositions and deterministic approximate geometry.

Contracts concern identity, references, finite geometry and frozen observations.
No count, necessity, direction, room-shell or overlap quota admits/removes objects.
"""
from copy import deepcopy
import math

from ..common import ELIGIBLE, field, finite_vector, validate_graph
from .assembly_taxonomy import vocabulary
from .anchored_scm_contracts_v1 import digest, frozen_observation, number, text, refs
from .functional_pano_contracts_v6 import yaw_size
from . import flat_world_geometry

KIND = 'functional_shared_instance_world_v7'
PARENTS = {'F': [], 'C': ['F'], 'X': ['C']}
CONTEXT = {'F': [], 'C': ['RGB', 'O', 'camera'], 'X': ['O', 'camera']}


def fields(row, required, optional=()):
    if not isinstance(row, dict) or not set(required) <= set(row) or set(row)-set(required)-set(optional):
        raise ValueError('Expected fields '+str(list(required))+'; optional '+str(list(optional)))


def vector(value, n, label):
    if not finite_vector(value, n):
        raise ValueError(label+' must be a finite '+str(n)+'-vector')
    return [float(v) for v in value]


def records(value, label):
    if not isinstance(value, list): raise ValueError(label+' must be an array')
    return value


def reference_key(value):
    # Response-local labels are opaque strings, never filesystem paths or world IDs.
    if not isinstance(value,str) or not value.strip(): raise ValueError('A reference key must be a nonempty string')
    return value


def functional_answer(value, observed):
    fields(value, ('scene_use', 'visual_basis', 'unseen_organization', 'activity_groups', 'assumptions', 'visible_omissions'))
    known = {o['track_id'] for o in observed['objects']}
    for cue in records(value['visual_basis'], 'visual_basis'):
        fields(cue, ('observed_ids', 'cue'))
        refs(cue['observed_ids'], known, 'Original observed evidence')
        text(cue['cue'], 'Visible cue')
    ids = set()
    for group in records(value['activity_groups'], 'activity_groups'):
        fields(group, ('id', 'activity', 'organization', 'observed_anchor_ids', 'object_roles', 'relation_intent'))
        gid = reference_key(group['id'])
        if gid in ids: raise ValueError('Repeated activity ID: '+gid)
        ids.add(gid)
        refs(group['observed_anchor_ids'], known, 'Original observed anchors')
        for k in ('activity', 'organization', 'relation_intent'): text(group[k], k)
        for role in records(group['object_roles'], 'object_roles'): text(role, 'object role')
    for k in ('scene_use', 'unseen_organization', 'visible_omissions'): text(value[k], k)
    for a in records(value['assumptions'], 'assumptions'): text(a, 'assumption')
    return deepcopy(value)


def configuration_answer(value, observed, functional=None, previous=None):
    """Normalize each response ONCE. Review reuses final IDs or defines new keys.

    Group membership is a separate registry; the primary role is derived from
    each new object, so models do not have to duplicate every membership record.
    """
    required = ('world_reason', 'groups', 'objects', 'relations') + (('review_notes',) if previous is not None else ())
    fields(value, required, ('aliases',) if previous is not None else ())
    known_obs = {o['track_id'] for o in observed['objects']}
    old = {o['id']: o for o in (previous or {}).get('objects', [])}
    functional_ids = {g['id'] for g in (functional or {}).get('activity_groups', [])}
    raw_objects = records(value['objects'], 'objects')
    local = {}; used = known_obs | set(old); counter = 0; objects = []
    for row in raw_objects:
        fields(row, ('key', 'category_id', 'description', 'reason', 'group_key', 'role', 'size_m', 'offset_m', 'yaw_deg'))
        key = reference_key(row['key'])
        if key in local or key in known_obs or key == 'camera':
            raise ValueError('Repeated local key or attempted observed identity definition: '+key)
        if key in old:
            oid = key
        else:
            while f'hidden_{counter:03d}' in used: counter += 1
            oid = f'hidden_{counter:03d}'; counter += 1; used.add(oid)
        local[key] = oid
        cid = row['category_id']
        if type(cid) is not int or cid not in ELIGIBLE or str(cid) not in vocabulary()['categories']:
            raise ValueError('category_id must be a physical-object class from DATASET_OBJECT_CLASSES')
        size = vector(row['size_m'], 3, 'FULL intrinsic size_m')
        if min(size) <= 0: raise ValueError('Intrinsic dimensions must be positive')
        objects.append(dict(id=oid, category_id=cid, description=text(row['description'], 'description'),
            reason=text(row['reason'], 'reason'), group_key=reference_key(row['group_key']), role=text(row['role'], 'role'),
            size_m=size, offset_m=vector(row['offset_m'], 3, 'object offset_m'), yaw_deg=number(row['yaw_deg'], 'relative yaw_deg')))
    current = {o['id'] for o in objects}; known = current | known_obs | set(old)
    def resolve(ref):
        if ref in local: return local[ref]
        if ref in known: return ref
        raise ValueError('Unknown instance reference: '+str(ref))
    aliases = []; alias_map = {}
    for row in records(value.get('aliases', []), 'aliases'):
        fields(row, ('duplicate_id', 'canonical_id', 'reason'))
        a, b = resolve(row['duplicate_id']), resolve(row['canonical_id'])
        if a in known_obs or a == b or a in alias_map:
            raise ValueError('Only one NEW physical instance can alias a different known instance')
        alias_map[a] = b
        aliases.append(dict(duplicate_id=a, canonical_id=b, reason=text(row['reason'], 'same-instance evidence')))
    def follow_alias(ref):
        seen = set()
        while ref in alias_map:
            if ref in seen: raise ValueError('Cyclic identity aliases')
            seen.add(ref); ref = alias_map[ref]
        if ref not in current | known_obs: raise ValueError('Alias points to a missing retained instance: '+ref)
        return ref
    def canonical(ref):
        return follow_alias(resolve(ref))
    for oid in alias_map: follow_alias(oid)
    missing = set(old)-current-set(alias_map)
    if missing:
        raise ValueError('Review must retain each prior NEW ID or explicitly alias it: '+str(sorted(missing)))
    objects = [o for o in objects if o['id'] not in alias_map]
    # Stable final order and monotonically allocated IDs, independent of review row order.
    order = {oid:i for i,oid in enumerate(list(old)+[o['id'] for o in objects if o['id'] not in old])}
    objects.sort(key=lambda o: order[o['id']])
    groups = []; group_ids = set()
    for row in records(value['groups'], 'groups'):
        fields(row, ('key', 'activity', 'reason', 'anchor_ref', 'offset_m', 'yaw_deg', 'members'), ('function_ref',))
        gid = reference_key(row['key'])
        if gid in group_ids: raise ValueError('Repeated group key: '+gid)
        group_ids.add(gid)
        anchor = row['anchor_ref']
        if anchor != 'camera' and anchor not in known_obs:
            raise ValueError('Group anchor_ref is camera or an exact frozen observed ID')
        function_ref = row.get('function_ref')
        if function_ref is not None and function_ref not in functional_ids:
            raise ValueError('Unknown F activity reference: '+str(function_ref))
        members = []
        for member in records(row['members'], 'members'):
            fields(member, ('ref', 'role'))
            item = dict(ref=canonical(member['ref']), role=text(member['role'], 'member role'))
            if item not in members: members.append(item)
        groups.append(dict(key=gid, activity=text(row['activity'], 'activity'), reason=text(row['reason'], 'group reason'),
            function_ref=function_ref, anchor_ref=anchor, offset_m=vector(row['offset_m'], 3, 'group offset_m'),
            yaw_deg=number(row['yaw_deg'], 'group yaw_deg'), members=members))
    by_group = {g['key']:g for g in groups}
    for obj in objects:
        if obj['group_key'] not in by_group: raise ValueError('Unknown primary group: '+obj['group_key'])
        member = dict(ref=obj['id'], role=obj['role'])
        if member not in by_group[obj['group_key']]['members']:
            by_group[obj['group_key']]['members'].append(member)
    relations = []
    for row in records(value['relations'], 'relations'):
        fields(row, ('type', 'a', 'b', 'reason'), ('offset_xz', 'offset_m', 'distance_m'))
        typ = row['type']
        if typ not in ('on_top', 'offset', 'near', 'facing'): raise ValueError('Unknown relation type: '+str(typ))
        fields(row, ('type','a','b','reason'),
               {'on_top':('offset_xz',),'offset':('offset_m',),'near':('distance_m',),'facing':()}[typ])
        # A reference is interpreted in this response's namespace exactly once.
        original_a, original_b = resolve(row['a']), resolve(row['b'])
        a, b = follow_alias(original_a), follow_alias(original_b)
        if a == b:
            if original_a != original_b: continue  # Alias collapsed a cross-instance claim.
            raise ValueError('A spatial relation needs two different physical instances')
        rel = dict(type=typ, a=a, b=b, reason=text(row['reason'], 'relation reason'))
        if typ == 'on_top' and 'offset_xz' in row:
            rel['offset_xz'] = vector(row['offset_xz'], 2, 'camera-XZ support offset')
        if typ == 'offset': rel['offset_m'] = vector(row.get('offset_m'), 3, 'camera-XYZ offset')
        if typ == 'near':
            bounds = vector(row.get('distance_m'), 2, 'horizontal CENTRE distance range')
            if bounds[0] < 0 or bounds[1] <= 0 or bounds[0] > bounds[1]:
                raise ValueError('near requires 0 <= minimum <= maximum, maximum > 0')
            rel['distance_m'] = bounds
        geometry = {k:v for k,v in rel.items() if k!='reason'}
        if not any({k:v for k,v in r.items() if k!='reason'}==geometry for r in relations):
            relations.append(rel)
    result = dict(world_reason=text(value['world_reason'], 'world_reason'), groups=groups, objects=objects,
        relations=relations, aliases=aliases, review_notes=text(value.get('review_notes', 'initial joint configuration'), 'review_notes'))
    placement_dependencies(result)  # Cache only executable reference/dependency structures.
    return result


def model_configuration(config):
    """Export the canonical registry for a full, editable review response."""
    return dict(world_reason=config['world_reason'], groups=deepcopy(config['groups']),
        objects=[dict(key=o['id'], **{k:deepcopy(v) for k,v in o.items() if k != 'id'}) for o in config['objects']],
        relations=deepcopy(config['relations']))


def placement_dependencies(config):
    movable = {o['id'] for o in config['objects']}; parents = {}
    for r in config['relations']:
        if r['a'] in movable and r['type'] in ('on_top', 'offset'):
            if r['a'] in parents and parents[r['a']] != r:
                raise ValueError('Each movable has at most one primary on_top/offset placement; near/facing remain independent')
            parents[r['a']] = r
    for oid in parents:
        seen = set(); node = oid
        while node in parents:
            if node in seen: raise ValueError('Cyclic primary placements')
            seen.add(node); node = parents[node]['b']
    return parents


def rotate_xz(v, yaw):
    a = math.radians(yaw); x, y, z = v
    return [math.cos(a)*x+math.sin(a)*z, y, -math.sin(a)*x+math.cos(a)*z]


def compile_world(observed, config, hfov, image_size):
    """Resolve primary placements; project soft near ranges; face final targets.

    Only new objects move. Support/offset descendants travel with their root.
    Unresolved competing relations remain measured, never silently dropped.
    """
    state = deepcopy(observed); state['scope'] = 'full'
    fixed = {o['track_id']:o for o in observed['objects']}
    spec = {o['id']:o for o in config['objects']}; groups = {g['key']:g for g in config['groups']}
    base = {}; yaws = {}; sizes = {}
    for oid, obj in spec.items():
        g = groups[obj['group_key']]
        anchor = [0.,0.,0.] if g['anchor_ref'] == 'camera' else fixed[g['anchor_ref']]['center_local_m']['value']
        offset = rotate_xz(obj['offset_m'], g['yaw_deg'])
        base[oid] = [anchor[i]+g['offset_m'][i]+offset[i] for i in range(3)]
        yaws[oid] = g['yaw_deg']+obj['yaw_deg']; sizes[oid] = yaw_size(obj['size_m'], yaws[oid])
    initial = deepcopy(base); parents = placement_dependencies(config); clamped = set()
    def root(oid):
        while oid in parents: oid = parents[oid]['b']
        return oid if oid in spec else None
    def resolve_positions():
        positions = {oid:list(o['center_local_m']['value']) for oid,o in fixed.items()}
        def place(oid):
            if oid in positions: return positions[oid]
            p = list(base[oid]); rel = parents.get(oid)
            if rel:
                host = rel['b']; hp = place(host)
                if rel['type'] == 'offset': p = [hp[i]+rel['offset_m'][i] for i in range(3)]
                else:
                    hs = sizes[host] if host in spec else fixed[host]['size_aabb_local_m']['value']
                    host_initial = initial[host] if host in spec else fixed[host]['center_local_m']['value']
                    delta = rel.get('offset_xz', [initial[oid][0]-host_initial[0], initial[oid][2]-host_initial[2]])
                    # Preserve planned surface offsets, clipping only where a child fits this box-top proxy.
                    offsets = list(delta)
                    for k,axis in enumerate((0,2)):
                        limit = (hs[axis]-sizes[oid][axis])/2
                        if limit >= 0:
                            offsets[k] = min(max(offsets[k], -limit), limit)
                            if abs(offsets[k]-delta[k]) > 1e-8: clamped.add(oid)
                    p = [hp[0]+offsets[0], hp[1]+(hs[1]+sizes[oid][1])/2, hp[2]+offsets[1]]
            positions[oid] = p; return p
        for oid in spec: place(oid)
        return positions
    positions = resolve_positions()
    # Bounded deterministic projection, not candidate-world sampling or a physics simulation.
    for _ in range(8):
        largest = 0.
        for rel in config['relations']:
            if rel['type'] != 'near': continue
            subject, target_id = rel['a'], rel['b']
            ra, rb = root(subject), root(target_id)
            # near is symmetric: a frozen subject must not prevent moving its new neighbour.
            if ra is None and rb is not None:
                subject,target_id = target_id,subject
                ra,rb = rb,ra
            if ra is None or ra == rb: continue  # A fixed/strong relative arrangement is not broken for a soft range.
            a, b = positions[subject], positions[target_id]
            dx, dz = a[0]-b[0], a[2]-b[2]; distance = math.hypot(dx,dz)
            lo,hi = rel['distance_m']; target = min(max(distance,lo),hi)
            if abs(target-distance) < 1e-8: continue
            if distance < 1e-8:
                angle = math.radians(groups[spec[ra]['group_key']]['yaw_deg'])
                ux,uz = math.cos(angle),-math.sin(angle)
            else: ux,uz = dx/distance,dz/distance
            shift = [b[0]+ux*target-a[0], b[2]+uz*target-a[2]]
            # Across compositions, translate the new part of a group together.
            # Within a group, adjust the selected root to realize an internal near relation.
            roots = [oid for oid in spec if root(oid)==oid and spec[oid]['group_key']==spec[ra]['group_key']]
            moving = [ra] if rb in roots else roots
            for oid in moving:
                base[oid][0] += shift[0]; base[oid][2] += shift[1]
            largest = max(largest,math.hypot(*shift)); positions = resolve_positions()
        if largest < 1e-6: break
    # Facing affects AABB footprints, so repeat contact projection with the resulting sizes.
    for _ in range(8):
        before = deepcopy(positions)
        for rel in config['relations']:
            if rel['type'] != 'facing' or rel['a'] not in spec: continue
            a,b = positions[rel['a']],positions[rel['b']]; dx,dz = b[0]-a[0],b[2]-a[2]
            if math.hypot(dx,dz) > 1e-8:
                yaws[rel['a']] = math.degrees(math.atan2(dx,dz))
                sizes[rel['a']] = yaw_size(spec[rel['a']]['size_m'],yaws[rel['a']])
        positions = resolve_positions()
        if max((math.dist(before[k],positions[k]) for k in spec),default=0.) < 1e-7: break
    for oid,obj in spec.items():
        label = vocabulary()['categories'][str(obj['category_id'])]
        memberships = [dict(group=g['key'],role=m['role']) for g in config['groups'] for m in g['members'] if m['ref']==oid]
        state['objects'].append(dict(track_id=oid, raw_category=label, description=obj['description'], object_type=label,
            dataset_category_label=label, category_id=field(obj['category_id'],'joint_dataset_category_selection'),
            center_local_m=field(positions[oid],'functional_composition_and_relations'),
            size_aabb_local_m=field(sizes[oid],'intrinsic_size_and_final_yaw'),
            intrinsic_size_m=field(obj['size_m'],'joint_approximate_size'),
            orientation_yaw_camera_deg=field(yaws[oid],'group_yaw_and_facing'),
            bbox2d_visible_xyxy_norm=field(None,reason='unobserved_instance_hypothesis'),
            in_primary_room=field(None,reason='unknown_room_boundary'), local_evidence='unobserved',
            functional_group_id=obj['group_key'], functional_roles=memberships, functional_reason=obj['reason'], visual_color='#e88c13'))
    frozen_observation(observed,state); validate_graph(state)
    bank = {o['track_id']:o for o in state['objects']}; measurements = []
    for rel in config['relations']:
        a,b = bank[rel['a']],bank[rel['b']]
        ac,bc = a['center_local_m']['value'],b['center_local_m']['value']
        az,bz = a['size_aabb_local_m']['value'],b['size_aabb_local_m']['value']
        measurement = dict(rel, movable=rel['a'] in spec,
            adjustable=rel['a'] in spec or (rel['type']=='near' and rel['b'] in spec), satisfied=False, residual=None)
        if rel['type']=='on_top':
            contact = ac[1]-az[1]/2-bc[1]-bz[1]/2
            overhang = [max(0.,abs(ac[k]-bc[k])+(az[k]-bz[k])/2) for k in (0,2)]
            measurement.update(residual=dict(contact_y_m=contact,overhang_xz_m=overhang),
                satisfied=abs(contact)<1e-5 and max(overhang)<1e-5,interpretation='camera-Y AABB-top proxy, not certified gravity or surface')
        elif rel['type']=='offset':
            error = math.dist(ac,[bc[k]+rel['offset_m'][k] for k in range(3)])
            measurement.update(residual=dict(position_error_m=error),satisfied=error<1e-5)
        elif rel['type']=='near':
            d = math.hypot(ac[0]-bc[0],ac[2]-bc[2]); lo,hi = rel['distance_m']
            violation = max(lo-d,d-hi,0.)
            measurement.update(residual=dict(horizontal_center_distance_m=d,range_violation_m=violation),satisfied=violation<1e-5)
        else:
            yaw_field = a.get('orientation_yaw_camera_deg',{})
            yaw = yaw_field.get('value'); dx,dz = bc[0]-ac[0],bc[2]-ac[2]
            if yaw is not None and math.hypot(dx,dz)>1e-8:
                error = abs((yaw-math.degrees(math.atan2(dx,dz))+180)%360-180)
                measurement.update(residual=dict(yaw_error_deg=error),satisfied=error<1.)
            else: measurement['interpretation']='undefined target direction or unmeasured observed yaw'
        measurements.append(measurement)
    geometry = flat_world_geometry.review(observed,state['objects'][len(observed['objects']):],hfov,image_size)
    audit = dict(observed_preserved=True,new_categories_valid=True,finite_geometry=True,
        unmapped_observed_ids=[o['track_id'] for o in observed['objects'] if not o['category_id']['valid']],
        retained_new_ids=list(spec),compiled_relations=measurements,relation_intents=deepcopy(config['relations']),
        unresolved_movable_relations=[r for r in measurements if r['adjustable'] and not r['satisfied']],
        support_footprint_clamped_ids=sorted(clamped),geometry_advisory=geometry,
        objects_removed_by_geometry=[],geometry_is_advisory=True,gravity_verified=False,floor_verified=False,
        semantics_verified=False,physical_validity_verified=False)
    state.update(functional_compositions=deepcopy(config['groups']),intended_relations=deepcopy(config['relations']),
                 relation_measurements=deepcopy(measurements))
    return state,audit


def preview_packet(state, audit):
    return dict(new_instances=[dict(id=o['track_id'],description=o['description'],category_id=o['category_id']['value'],
        center_m=o['center_local_m']['value'],size_aabb_m=o['size_aabb_local_m']['value'],
        yaw_deg=o['orientation_yaw_camera_deg']['value'],horizontal_camera_range_m=math.hypot(
            o['center_local_m']['value'][0],o['center_local_m']['value'][2]))
        for o in state['objects'] if o['track_id'] in audit['retained_new_ids']],
        relation_measurements=audit['compiled_relations'],geometry_advisory=audit['geometry_advisory'],
        support_footprint_clamped_ids=audit['support_footprint_clamped_ids'],
        interpretation='Proposed layout for inspection, never new original visual evidence')
