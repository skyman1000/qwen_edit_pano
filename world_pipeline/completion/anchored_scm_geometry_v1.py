"""Group-relative initialization, sparse linear XYZ constraints, final audit.

Uses the existing camera-box visibility/overlap implementation. The closest
translation solver follows joint_translation_contracts and the HiGHS
feasibility preflight in functional_relation_contracts, without modifying them.
No room shell, floor inference, mesh physics, or observation adjustment.
"""
from copy import deepcopy
import itertools
import math

import numpy as np
from scipy.linalg import qr
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from ..common import ROOT, field, read, validate_graph
from . import anchored_scm_contracts_v1 as c
from . import flat_world_geometry as old_geometry

TOL = 1e-6
FACING_TOL_DEG = 5.
POLICY = dict(feasibility_tolerance_m=TOL, facing_tolerance_deg=FACING_TOL_DEG,
              trust_multiplier=2., max_iterations=400, contact_gap_m=0.,
              gravity_verified=False, floor_inferred=False,
              overlap_policy='rollback_components_introducing_positive_AABB_overlap',
              overlapping_boxes_are_not_proof_of_collision=True)


def bank(state):
    return {o['track_id']: o for o in state['objects']}


def yaw_size(size, yaw):
    a = math.radians(yaw); w, h, d = size
    return [abs(math.cos(a))*w + abs(math.sin(a))*d, h,
            abs(math.sin(a))*w + abs(math.cos(a))*d]


def initial_state(observed, inventory, relations, hfov):
    """Place a complete group envelope outside a single camera halfspace.

    Offsets and local yaw are shared group coordinates. This is one initial
    world for the constraint solver, not candidates or a room size estimate.
    """
    if not 0 < hfov < 180:
        raise ValueError('HFOV must lie strictly between 0 and 180 degrees')
    vocab = read(ROOT/'qwen_edit_pano/data/gt_world_supplement_v1/vocabulary.json')['categories']
    state = deepcopy(observed); state['scope'] = 'full'; attrs = {}
    objects = {o['id']: o for o in inventory['objects']}
    for group in relations['groups']:
        seed = group['seed']; theta = math.radians(seed['yaw_deg'])
        relative = {}; sizes = {}; yaws = {}
        for row in group['offsets']:
            oid = row['id']; x, y, z = row['offset_m']
            relative[oid] = np.array([math.cos(theta)*x + math.sin(theta)*z, y,
                                      -math.sin(theta)*x + math.cos(theta)*z])
            yaws[oid] = (seed['yaw_deg'] + row['yaw_deg'] + 180) % 360 - 180
            sizes[oid] = np.array(yaw_size(objects[oid]['size_m'], yaws[oid]))
        if not relative:
            raise ValueError('An R group must contain a new instance')
        lo = np.min([relative[k]-sizes[k]/2 for k in relative], axis=0)
        hi = np.max([relative[k]+sizes[k]/2 for k in relative], axis=0)
        sx, _, sz = hi-lo; side = seed['view_side']; gap = max(seed['clearance_m'], 1e-4)
        if side == 'rear':
            x, z = seed['along_m'], -(sz/2+gap)
        else:
            z = seed['along_m']
            x = math.tan(math.radians(hfov)/2)*max(z+sz/2, 0.)+sx/2+gap
            if side == 'left':
                x = -x
        shift = np.array([x, seed['center_y_m'], z])-(hi+lo)/2
        for oid in relative:
            attrs[oid] = dict(center=(relative[oid]+shift).tolist(), size=sizes[oid].tolist(), yaw=yaws[oid])
    for obj in inventory['objects']:
        oid = obj['id']; a = attrs[oid]; cid = obj['category_id']
        state['objects'].append(dict(track_id=oid, raw_category=obj['name'], description=obj['name'],
            object_type=vocab[str(cid)], dataset_category_label=vocab[str(cid)],
            category_id=field(cid, 'validated_dataset_object_table', obj['category_source']),
            center_local_m=field(a['center'], 'constructed_scm_X'),
            size_aabb_local_m=field(a['size'], 'intrinsic_size_and_yaw'),
            intrinsic_size_m=field(obj['size_m'], 'constructed_scm_V'),
            orientation_yaw_camera_deg=field(a['yaw'], 'constructed_scm_X'),
            bbox2d_visible_xyxy_norm=field(None, reason='outside_original_input_view'),
            in_primary_room=field(None, reason='not_inferred'), local_evidence='unobserved',
            functional_group_id=obj['group_id'], visual_color='#e88c13'))
    c.frozen_observation(observed, state)
    return state


def overlap_pairs(state, observed, hfov, image_size):
    review = old_geometry.review(observed, state['objects'][len(observed['objects']):], hfov, image_size)
    return {tuple(sorted((p['a'], p['b']))) for p in review['overlap_candidates']}


def solve(observed, inventory, relations, hfov, image_size):
    """Component-atomic closest translations; each original constraint rechecked.

    Facing first derives a fixed new yaw from the group's proposed relative
    layout. A linear viewing cone then constrains final centres to agree with
    that yaw. Thus facing is executable and its final residual is measurable;
    observed fronts are never inferred from an AABB.
    """
    original = initial_state(observed, inventory, relations, hfov)
    result = deepcopy(original); ob = bank(original); out = bank(result)
    rules = [r for g in relations['groups'] for r in g['relations']]
    ids = [o['id'] for o in inventory['objects']]; new = set(ids)
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for rule in rules:
        if rule['b'] in new:
            parent[find(rule['a'])] = find(rule['b'])
    components = {}
    for oid in ids:
        components.setdefault(find(oid), []).append(oid)
    audits = []; component_for = {}
    scale = float(np.median([max(o['size_m']) for o in inventory['objects']])) if ids else 1.
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid solver scale')
    for members in components.values():
        component_for.update({i: len(audits) for i in members})
        local_rules = [r for r in rules if r['a'] in members]
        audit = dict(ids=members, status='unchanged', rules=local_rules, max_displacement_m=0.)
        audits.append(audit)
        if not local_rules:
            continue
        trial = deepcopy(result); tb = bank(trial)
        try:
            for r in local_rules:
                if r['type'] == 'facing':
                    delta = np.asarray(ob[r['b']]['center_local_m']['value'])-ob[r['a']]['center_local_m']['value']
                    if np.linalg.norm(delta[[0, 2]]) > 1e-6:
                        yaw = math.degrees(math.atan2(delta[0], delta[2]))
                        tb[r['a']]['orientation_yaw_camera_deg']['value'] = yaw
                        tb[r['a']]['size_aabb_local_m']['value'] = yaw_size(tb[r['a']]['intrinsic_size_m']['value'], yaw)
            ix = {oid: j for j, oid in enumerate(members)}; dim = 3*len(members)
            matrices = []; lower = []; upper = []

            def row(terms, low=-np.inf, high=np.inf):
                coefficients = np.zeros(dim); constant = 0.
                for oid, axis, factor in terms:
                    constant += factor*ob[oid]['center_local_m']['value'][axis]
                    if oid in ix:
                        coefficients[3*ix[oid]+axis] += factor*scale
                matrices.append(coefficients); lower.append(low-constant); upper.append(high-constant)

            tx = math.tan(math.radians(hfov)/2); faces = {}
            for oid in members:
                x, _, z = ob[oid]['center_local_m']['value']
                sx0, _, sz0 = ob[oid]['size_aabb_local_m']['value']
                _, face = max(((-x-tx*z-(sx0+tx*sz0)/2, 'left'),
                               (x-tx*z-(sx0+tx*sz0)/2, 'right'), (-z-sz0/2, 'rear')))
                faces[oid] = face
                sx, _, sz = tb[oid]['size_aabb_local_m']['value']
                if face == 'rear':
                    row([(oid, 2, -1.)], sz/2+1e-4)
                else:
                    row([(oid, 0, -1. if face == 'left' else 1.), (oid, 2, -tx)], (sx+tx*sz)/2+1e-4)
            for r in local_rules:
                a, b = r['a'], r['b']; sa, sb = (tb[i]['size_aabb_local_m']['value'] for i in (a, b))
                kind = r['type']
                if kind == 'on_top':
                    height = (sa[1]+sb[1])/2
                    row([(a, 1, 1.), (b, 1, -1.)], height, height)
                    for axis in (0, 2):
                        capacity = (sb[axis]-sa[axis])/2
                        if capacity < -TOL:
                            raise ValueError('Fixed child footprint exceeds its proposed support box')
                        capacity = max(0., capacity)
                        row([(a, axis, 1.), (b, axis, -1.)], -capacity, capacity)
                elif kind == 'beside':
                    axis = 0 if r['axis'] == 'x' else 2; cross = 2-axis
                    sign = 1. if r['side'] == 'positive' else -1.
                    half = (sa[axis]+sb[axis])/2
                    row([(a, axis, sign), (b, axis, -sign)], half+r['gap_m'][0], half+r['gap_m'][1])
                    row([(a, cross, 1.), (b, cross, -1.)], *r['cross_offset_m'])
                elif kind == 'level':
                    points = dict(bottom=-.5, center=0., top=.5)
                    target = points[r['b_point']]*sb[1]-points[r['a_point']]*sa[1]+r['offset_m']
                    row([(a, 1, 1.), (b, 1, -1.)], target, target)
                elif kind == 'offset':
                    for axis, value in enumerate(r['delta_m']):
                        row([(a, axis, 1.), (b, axis, -1.)], value-r['tolerance_m'], value+r['tolerance_m'])
                elif kind == 'facing':
                    angle = math.radians(tb[a]['orientation_yaw_camera_deg']['value'])
                    fx, fz = math.sin(angle), math.cos(angle); rx, rz = math.cos(angle), -math.sin(angle)
                    t = math.tan(math.radians(FACING_TOL_DEG))
                    row([(b, 0, fx), (a, 0, -fx), (b, 2, fz), (a, 2, -fz)], 1e-4)
                    for sign in (-1., 1.):
                        kx, kz = t*fx+sign*rx, t*fz+sign*rz
                        row([(b, 0, kx), (a, 0, -kx), (b, 2, kz), (a, 2, -kz)], 0.)
            matrix = np.array(matrices); lo, hi = np.array(lower), np.array(upper)
            if not np.isfinite(matrix).all() or np.isnan(lo).any() or np.isnan(hi).any():
                raise ValueError('Nonfinite compiled constraints')
            radius = np.array([POLICY['trust_multiplier']*max(max(ob[i]['size_aabb_local_m']['value']), scale)/scale
                               for i in members for _ in range(3)])
            equal = np.isfinite(lo) & np.isfinite(hi) & (lo == hi)
            ub = []; limits = []
            for j in range(len(lo)):
                if not equal[j]:
                    if np.isfinite(hi[j]):
                        ub.append(matrix[j]); limits.append(hi[j])
                    if np.isfinite(lo[j]):
                        ub.append(-matrix[j]); limits.append(-lo[j])
            feasible = linprog(np.zeros(dim), A_ub=np.array(ub) if ub else None, b_ub=np.array(limits) if ub else None,
                A_eq=matrix[equal] if equal.any() else None, b_eq=lo[equal] if equal.any() else None,
                bounds=list(zip(-radius, radius)), method='highs')
            if not feasible.success:
                raise ValueError('HiGHS: ' + feasible.message)
            constraints = []
            if equal.any():
                eq = matrix[equal]; target = lo[equal]; rank = np.linalg.matrix_rank(eq)
                if rank:
                    _, _, piv = qr(eq.T, pivoting=True, mode='economic'); take = piv[:rank]
                    constraints.append(LinearConstraint(eq[take], target[take], target[take]))
            if (~equal).any():
                constraints.append(LinearConstraint(matrix[~equal], lo[~equal], hi[~equal]))
            answer = minimize(lambda u: .5*float(u@u), feasible.x, jac=lambda u: u, method='SLSQP',
                bounds=Bounds(-radius, radius), constraints=constraints,
                options=dict(maxiter=POLICY['max_iterations'], ftol=1e-10))
            residual = max(float(np.max(np.maximum(lo-matrix@answer.x, 0.))),
                           float(np.max(np.maximum(matrix@answer.x-hi, 0.))))
            if not answer.success or not np.isfinite(answer.x).all() or residual > TOL:
                raise ValueError('Closest-translation solution failed verification: ' + str(answer.message))
            for oid, j in ix.items():
                center = np.asarray(ob[oid]['center_local_m']['value'])+scale*answer.x[3*j:3*j+3]
                tb[oid]['center_local_m']['value'] = center.tolist()
            c.frozen_observation(observed, trial)
            if not old_geometry.review(observed, trial['objects'][len(observed['objects']):], hfov, image_size)['object_geometry_passed']:
                raise ValueError('Final camera visibility failed')
            for oid in members:
                out[oid].update(deepcopy(tb[oid]))
            audit.update(status='accepted', max_constraint_violation_m=residual, visibility_faces=faces,
                         max_displacement_m=max(float(np.linalg.norm(np.asarray(out[i]['center_local_m']['value'])-
                                                                    ob[i]['center_local_m']['value'])) for i in members))
        except (ValueError, KeyError, TypeError, OverflowError, FloatingPointError) as exc:
            audit.update(status='infeasible_original_retained', error=str(exc))
    original_pairs = overlap_pairs(original, observed, hfov, image_size)
    while True:
        fresh = overlap_pairs(result, observed, hfov, image_size)-original_pairs
        if not fresh:
            break
        affected = {component_for[i] for pair in fresh for i in pair if i in new
                    and audits[component_for[i]]['status'] == 'accepted'}
        if not affected:
            raise ValueError('Introduced overlap without an accepted component')
        for ci in affected:
            for oid in audits[ci]['ids']:
                out[oid].update(deepcopy(ob[oid]))
            audits[ci].update(status='new_overlap_original_retained', introduced_overlap_pairs=[list(p) for p in sorted(fresh)])
    c.frozen_observation(observed, result)
    return result, dict(components=audits, policy=POLICY, initial_state_sha256=c.digest(original),
                        rejected_components=sum(a['status'].endswith('retained') for a in audits))


def audit_world(observed, inventory, relations, state, hfov, image_size):
    """Always audit the full final inventory, including unresolved diagnostics."""
    c.frozen_observation(observed, state); objects = bank(state)
    ids = {o['id'] for o in inventory['objects']}
    if set(objects)-set(bank(observed)) != ids:
        raise ValueError('Final inventory does not match SCM V')
    new_objects = state['objects'][len(observed['objects']):]
    if [o['track_id'] for o in new_objects] != [o['id'] for o in inventory['objects']]:
        raise ValueError('Final instance order changed')
    for actual, spec in zip(new_objects, inventory['objects']):
        yaw = actual.get('orientation_yaw_camera_deg', {}).get('value')
        intrinsic = actual.get('intrinsic_size_m', {}).get('value')
        if (not old_geometry.number(yaw) or not c.finite_vector(intrinsic, 3)
                or not np.allclose(intrinsic, spec['size_m'], atol=1e-8, rtol=0.)
                or actual['category_id']['value'] != spec['category_id']
                or actual['raw_category'] != spec['name'] or actual['local_evidence'] != 'unobserved'):
            raise ValueError('Final instance attributes disagree with SCM V')
        if not np.allclose(actual['size_aabb_local_m']['value'], yaw_size(spec['size_m'], yaw), atol=1e-8, rtol=0.):
            raise ValueError('Final AABB is inconsistent with intrinsic size and yaw')
    checks = []
    for r in [r for g in relations['groups'] for r in g['relations']]:
        a, b = objects[r['a']], objects[r['b']]
        ca, cb = np.array(a['center_local_m']['value']), np.array(b['center_local_m']['value'])
        sa, sb = np.array(a['size_aabb_local_m']['value']), np.array(b['size_aabb_local_m']['value'])
        delta = ca-cb; residual = 0.; kind = r['type']; detail = {}
        if kind == 'on_top':
            gap = delta[1]-(sa[1]+sb[1])/2
            overhang = max(0., *(abs(delta[k])+(sa[k]-sb[k])/2 for k in (0, 2)))
            residual = max(abs(gap), overhang); detail = dict(contact_gap_m=float(gap), footprint_overhang_m=float(overhang),
                actual_support_surface_verified=False, gravity_verified=False)
        elif kind == 'beside':
            axis = 0 if r['axis'] == 'x' else 2; cross = 2-axis
            gap = (1 if r['side'] == 'positive' else -1)*delta[axis]-(sa[axis]+sb[axis])/2
            residual = max(0., r['gap_m'][0]-gap, gap-r['gap_m'][1],
                           r['cross_offset_m'][0]-delta[cross], delta[cross]-r['cross_offset_m'][1])
        elif kind == 'level':
            p = dict(bottom=-.5, center=0., top=.5)
            residual = abs(delta[1]+p[r['a_point']]*sa[1]-p[r['b_point']]*sb[1]-r['offset_m'])
        elif kind == 'offset':
            residual = max(0., float(np.max(np.abs(delta-r['delta_m'])))-r['tolerance_m'])
        elif kind == 'facing':
            yaw = math.radians(a['orientation_yaw_camera_deg']['value'])
            toward = -delta[[0, 2]]; norm = np.linalg.norm(toward)
            angle = math.degrees(math.acos(float(np.clip(np.dot(toward, [math.sin(yaw), math.cos(yaw)])/norm, -1., 1.)))) if norm > 1e-8 else 180.
            residual = max(0., angle-FACING_TOL_DEG); detail = dict(angle_deg=angle, front_semantics_verified=False)
        checks.append(dict(relation=deepcopy(r), passed=bool(residual <= TOL), violation=float(residual),
                           unit='degrees' if kind == 'facing' else 'metres', **detail))
    geometry = old_geometry.review(observed, state['objects'][len(observed['objects']):], hfov, image_size)
    co_located = []; exact = []
    for a, b in itertools.combinations(state['objects'], 2):
        if a['track_id'] not in ids and b['track_id'] not in ids:
            continue
        if np.max(np.abs(np.array(a['center_local_m']['value'])-b['center_local_m']['value'])) <= TOL:
            pair = [a['track_id'], b['track_id']]; co_located.append(pair)
            if np.max(np.abs(np.array(a['size_aabb_local_m']['value'])-b['size_aabb_local_m']['value'])) <= TOL:
                exact.append(pair)
    unsupported = sorted(ids-{r['a'] for g in relations['groups'] for r in g['relations'] if r['type'] == 'on_top'})
    return dict(observed_preserved=True, geometry=geometry, relation_checks=checks,
        all_declared_relations_satisfied=all(r['passed'] for r in checks),
        exact_same_box_pairs=exact, coincident_center_pairs=co_located,
        instances_without_declared_object_support=unsupported,
        support_coverage_interpretation='No mandatory support tree; no declared support is not proof of floating',
        semantics_verified=False, physical_validity_verified=False,
        numeric_contract_passed=geometry['object_geometry_passed'] and all(r['passed'] for r in checks) and not exact)
