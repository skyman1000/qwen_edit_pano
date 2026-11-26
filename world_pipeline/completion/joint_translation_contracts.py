"""Sparse optional placement hypotheses -> component-atomic translations.

Convex quadratic displacement objective and linear constraints. No floor,
room shell, size/yaw changes, generic collision repulsion or world sampling.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.linalg import qr

from ..common import validate_graph
from . import flat_world_geometry as geometry

POINTS = dict(bottom=-.5, center=0., top=.5)
POLICY = dict(trust_multiplier=2., feasibility_tolerance_m=1e-6,
              visibility_margin_m=1e-4, max_iterations=400, solver_ftol=1e-10,
              new_undeclared_overlap='rollback_moved_components',
              sizes_and_yaw_frozen=True, automatic_all_pair_repulsion=False)


def objects(state):
    return {o['track_id']: o for o in state['objects']}


def overlaps(state, observed):
    review = geometry.review(observed, state['objects'][len(observed['objects']):], 90., [1024, 1024])
    # Only the overlap list is used here; its calculation is camera-independent.
    return {tuple(sorted((p['a'], p['b']))) for p in review['overlap_candidates']}


def plan_answer(value, state, observed):
    if not isinstance(value, dict) or set(value) != {'relations'} or not isinstance(value.get('relations'), list) or len(value['relations']) > 256:
        raise ValueError('Return relations: a possibly empty array, at most 256 rows')
    bank = objects(state); new_ids = set(bank) - set(objects(observed)); parsed = []; errors = []
    for index, raw in enumerate(value['relations']):
        touched = sorted({raw.get(k) for k in ('a', 'b') if isinstance(raw, dict) and isinstance(raw.get(k), str)} & new_ids) if isinstance(raw, dict) else []
        item = dict(index=index, raw=deepcopy(raw), touched_ids=touched, accepted=None)
        try:
            if not isinstance(raw, dict):
                raise ValueError('Each relation is an object')
            kind, a, b = raw.get('type'), raw.get('a'), raw.get('b')
            if not isinstance(a, str) or a not in new_ids or not isinstance(b, str) or b not in bank or a == b:
                raise ValueError('a must be an exact NEW ID; b a different existing ID')
            allowed = {'type', 'a', 'b', 'reason'}
            clean = dict(type=kind, a=a, b=b)
            if kind == 'axis_gap':
                allowed |= {'axis', 'side', 'gap_m'}
                if raw.get('axis') not in ('x', 'z') or raw.get('side') not in ('positive', 'negative'):
                    raise ValueError('axis_gap needs x|z and positive|negative for a relative to b')
                if not geometry.number(raw.get('gap_m')) or raw['gap_m'] < 0:
                    raise ValueError('gap_m must be finite and nonnegative')
                clean.update(axis=raw['axis'], side=raw['side'], gap_m=raw['gap_m'])
            elif kind == 'level':
                allowed |= {'a_point', 'b_point', 'offset_m'}
                if any(not isinstance(raw.get(k), str) or raw[k] not in POINTS for k in ('a_point', 'b_point')):
                    raise ValueError('level needs bottom|center|top for both points')
                if not geometry.number(raw.get('offset_m')):
                    raise ValueError('offset_m must be finite')
                clean.update(a_point=raw['a_point'], b_point=raw['b_point'], offset_m=raw['offset_m'])
            elif kind == 'on_top':
                allowed |= {'gap_m'}
                if not geometry.number(raw.get('gap_m')) or raw['gap_m'] < 0:
                    raise ValueError('on_top gap_m must be finite and nonnegative')
                clean['gap_m'] = raw['gap_m']
            elif kind == 'overlap_ok':
                if raw.get('reason') not in ('under_furniture', 'containment', 'box_proxy'):
                    raise ValueError('overlap_ok reason needs under_furniture|containment|box_proxy')
                clean['reason'] = raw['reason']
            else:
                raise ValueError('type needs axis_gap, level, on_top or overlap_ok')
            if set(raw) - allowed:
                raise ValueError('Unknown fields; positions, inventory, dimensions and yaw cannot be rewritten')
            item['accepted'] = clean
        except (ValueError, TypeError, KeyError) as exc:
            item['error'] = str(exc); errors.append(dict(index=index, ids=touched, error=str(exc)))
        parsed.append(item)
    return dict(records=parsed, errors=errors)


def preserve_invariants(before, after, observed, hfov, image_size):
    validate_graph(after)
    n = len(observed['objects'])
    if before['objects'][:n] != observed['objects'] or after['objects'][:n] != observed['objects']:
        raise ValueError('Observed prefix changed')
    if len(before['objects']) != len(after['objects']):
        raise ValueError('Inventory count changed')
    for old, new in zip(before['objects'][n:], after['objects'][n:]):
        copied = deepcopy(new)
        copied['center_local_m']['value'] = deepcopy(old['center_local_m']['value'])
        if copied != old:
            raise ValueError('A non-position object attribute changed')
    review = geometry.review(observed, after['objects'][n:], hfov, image_size)
    if not review['object_geometry_passed']:
        raise ValueError('Final position violates original-view visibility')
    return review


def solve(state, observed, plan, hfov, image_size):
    """Closest translations satisfying optional rules, or explicit rollback.

    All rules are chosen hypotheses. AABB footprint/on-top operations do not
    certify real supporting surfaces, gravity, mesh collision or scene truth.
    """
    preserve_invariants(state, state, observed, hfov, image_size)
    result = deepcopy(state); bank = objects(state); out = objects(result)
    new_ids = [o['track_id'] for o in state['objects'][len(observed['objects']):]]
    new_set = set(new_ids); parent = {oid: oid for oid in new_ids}

    def find(oid):
        while parent[oid] != oid:
            oid = parent[oid]
        return oid

    bad = set()
    for item in plan['records']:
        ids = item['touched_ids']
        if len(ids) == 2:
            parent[find(ids[0])] = find(ids[1])
        if item['accepted'] is None:
            bad.update(ids)
    grouped = {}
    for oid in new_ids:
        grouped.setdefault(find(oid), []).append(oid)
    max_sizes = [max(bank[i]['size_aabb_local_m']['value']) for i in new_ids]
    scale = float(np.median(max_sizes)) if max_sizes else 1.
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid optimization scale')
    audits = []; components = list(grouped.values()); component_for = {}
    for ci, members in enumerate(components):
        component_for.update({oid: ci for oid in members})
        rules = [p['accepted'] for p in plan['records'] if p['accepted'] and p['accepted']['a'] in members]
        audit = dict(ids=members, rules=rules, status='unchanged', max_displacement_m=0.,
                     relation_semantics_verified=False)
        audits.append(audit)
        if bad.intersection(members):
            audit.update(status='invalid_relation_original_retained', error='Invalid row in connected component')
            continue
        moving_rules = [r for r in rules if r['type'] != 'overlap_ok']
        if not moving_rules:
            continue
        index = {oid: j for j, oid in enumerate(members)}; dimensions = len(members)*3
        radii = {oid: POLICY['trust_multiplier'] * max(max(bank[oid]['size_aabb_local_m']['value']), scale) for oid in members}
        lower = np.array([-radii[oid]/scale for oid in members for _ in range(3)])
        upper = -lower
        matrices, limits_low, limits_high, descriptions = [], [], [], []

        def row(terms, low=-np.inf, high=np.inf, description=''):
            coeff = np.zeros(dimensions); constant = 0.
            for oid, axis, factor in terms:
                constant += factor * bank[oid]['center_local_m']['value'][axis]
                if oid in index:
                    coeff[3*index[oid]+axis] += factor*scale
            matrices.append(coeff); limits_low.append(low-constant); limits_high.append(high-constant)
            descriptions.append(description)

        try:
            tx = math.tan(math.radians(hfov)/2)
            faces = {}
            for oid in members:
                x, _, z = bank[oid]['center_local_m']['value']; sx, _, sz = bank[oid]['size_aabb_local_m']['value']
                # Choose one already satisfied horizontal visibility halfspace.
                choices = [((-x-tx*z-(sx+tx*sz)/2)/math.hypot(1.,tx), 'left'),
                           ((x-tx*z-(sx+tx*sz)/2)/math.hypot(1.,tx), 'right'), (-z-sz/2, 'rear')]
                margin, face = max(choices)
                if margin <= 0:
                    raise ValueError('No original horizontal visibility certificate')
                faces[oid] = face; eps = min(POLICY['visibility_margin_m'], margin/2)
                if face == 'rear':
                    row([(oid,2,-1.)], low=sz/2+eps, description=oid+':outside_rear')
                else:
                    row([(oid,0,-1. if face=='left' else 1.),(oid,2,-tx)],
                        low=(sx+tx*sz)/2+eps, description=oid+':outside_'+face)
            for rule in moving_rules:
                a,b = rule['a'],rule['b']; sa,sb = bank[a]['size_aabb_local_m']['value'],bank[b]['size_aabb_local_m']['value']
                if rule['type']=='axis_gap':
                    axis = 0 if rule['axis']=='x' else 2; sign=1. if rule['side']=='positive' else -1.
                    row([(a,axis,sign),(b,axis,-sign)], low=(sa[axis]+sb[axis])/2+rule['gap_m'], description=rule)
                elif rule['type']=='level':
                    target = POINTS[rule['b_point']]*sb[1]-POINTS[rule['a_point']]*sa[1]+rule['offset_m']
                    row([(a,1,1.),(b,1,-1.)], low=target, high=target, description=rule)
                else:
                    target = (sa[1]+sb[1])/2 + rule['gap_m']
                    row([(a,1,1.),(b,1,-1.)], low=target, high=target, description=rule)
                    for axis in (0,2):
                        capacity=(sb[axis]-sa[axis])/2
                        if capacity < 0:
                            raise ValueError('on_top target exceeds reference AABB footprint')
                        row([(a,axis,1.),(b,axis,-1.)], low=-capacity, high=capacity, description=rule)
            matrix=np.asarray(matrices); lo=np.asarray(limits_low); hi=np.asarray(limits_high)
            if not np.isfinite(matrix).all() or np.isnan(lo).any() or np.isnan(hi).any():
                raise ValueError('Constraint compilation is nonfinite')
            equality=np.isfinite(lo)&np.isfinite(hi)&(lo==hi); constraints=[]
            # SLSQP rejects redundant equalities even when they are consistent.
            # Select an independent basis; retain ALL original rows for verification.
            if np.any(equality):
                eq=matrix[equality]; target=lo[equality]
                fit=np.linalg.lstsq(eq,target,rcond=None)[0]
                if np.max(np.abs(eq@fit-target)) > POLICY['feasibility_tolerance_m']:
                    raise ValueError('Contradictory equality relations')
                rank=np.linalg.matrix_rank(eq)
                if rank:
                    _,_,pivots=qr(eq.T,pivoting=True,mode='economic')
                    chosen=pivots[:rank]
                    constraints.append(LinearConstraint(eq[chosen],target[chosen],target[chosen]))
            if np.any(~equality):
                constraints.append(LinearConstraint(matrix[~equality],lo[~equality],hi[~equality]))
            answer=minimize(lambda u: .5*float(np.dot(u,u)), np.zeros(dimensions), jac=lambda u:u,
                method='SLSQP',bounds=Bounds(lower,upper),constraints=constraints,
                options=dict(maxiter=POLICY['max_iterations'],ftol=POLICY['solver_ftol']))
            values=matrix@answer.x; violation=max(float(np.max(np.maximum(lo-values,0.))),float(np.max(np.maximum(values-hi,0.))))
            audit.update(solver_message=str(answer.message), iterations=int(answer.nit),
                         max_constraint_violation_m=violation, visibility_faces=faces,
                         trust_radii_m=radii, objective=float(answer.fun))
            if not answer.success or not np.isfinite(answer.x).all() or violation > POLICY['feasibility_tolerance_m']:
                raise ValueError('Linear placement hypotheses infeasible or solver did not verify convergence')
            if np.any(answer.x < lower-1e-8) or np.any(answer.x > upper+1e-8):
                raise ValueError('Solver exceeded translation trust region')
            updates={oid:(np.asarray(bank[oid]['center_local_m']['value'])+answer.x[3*j:3*j+3]*scale).tolist() for oid,j in index.items()}
            for oid in members:
                if np.linalg.norm(np.asarray(updates[oid])-bank[oid]['center_local_m']['value']) <= 1e-8:
                    updates[oid]=deepcopy(bank[oid]['center_local_m']['value'])
            trial=deepcopy(result);tb=objects(trial)
            for oid,center in updates.items(): tb[oid]['center_local_m']['value']=center
            preserve_invariants(state,trial,observed,hfov,image_size)
            for oid,center in updates.items(): out[oid]['center_local_m']['value']=center
            audit.update(status='accepted', max_displacement_m=max(float(np.linalg.norm(np.asarray(updates[i])-bank[i]['center_local_m']['value'])) for i in members))
        except (ValueError,KeyError,TypeError,OverflowError,FloatingPointError) as exc:
            audit.update(status='infeasible_original_retained',error=str(exc))
    old_pairs=overlaps(state,observed)
    while True:
        exempt={tuple(sorted((r['a'],r['b']))) for a in audits if a['status'] in ('accepted','unchanged') for r in a['rules'] if r['type']=='overlap_ok'}
        fresh=overlaps(result,observed)-old_pairs-exempt
        if not fresh: break
        affected={component_for[oid] for pair in fresh for oid in pair if oid in new_set and audits[component_for[oid]]['status']=='accepted' and audits[component_for[oid]]['max_displacement_m']>1e-8}
        if not affected:
            raise ValueError('New overlap remained without a movable component to roll back')
        for ci in affected:
            for oid in audits[ci]['ids']: out[oid]['center_local_m']['value']=deepcopy(bank[oid]['center_local_m']['value'])
            audits[ci].update(status='new_overlap_original_retained', introduced_overlap_pairs=[list(p) for p in sorted(fresh)])
    review=preserve_invariants(state,result,observed,hfov,image_size)
    changes=[dict(id=oid,before=bank[oid]['center_local_m']['value'],after=out[oid]['center_local_m']['value']) for oid in new_ids if np.linalg.norm(np.asarray(bank[oid]['center_local_m']['value'])-out[oid]['center_local_m']['value'])>1e-8]
    return result,dict(components=audits,changes=changes,plan_errors=plan['errors'],
        relation_count=sum(p['accepted'] is not None for p in plan['records']),
        rejected_components=sum(a['status'].endswith('retained') for a in audits),
        before_overlap_pairs=[list(p) for p in sorted(old_pairs)],after_overlap_pairs=[list(p) for p in sorted(overlaps(result,observed))],
        policy=POLICY,object_geometry_passed=review['object_geometry_passed'],
        semantics_verified=False,physical_validity_verified=False)


INSTRUCTION = (
    'Refine placement of this ONE fixed hidden-world hypothesis using its functional use F. '
    'Return {"relations":[...]}; [] is legal. Select only a few meaningful corrections. '
    'All objects, sizes, yaw, labels and measured observations remain fixed. No new inventory or alternative world. '
    'The program jointly translates NEW centres in camera X=right,Y=image-up,Z=forward metres. '
    'It minimizes displacement while satisfying your selected relations and keeping whole new boxes outside the original camera view. '
    'Use exact IDs from FIXED_STATE; a is always a NEW object, b another NEW or OBSERVED object. '
    'Four relation forms: '
    '{"type":"axis_gap","a":"ID","b":"ID","axis":"x|z","side":"positive|negative","gap_m":nonnegative}; '
    '{"type":"level","a":"ID","b":"ID","a_point":"bottom|center|top","b_point":"bottom|center|top","offset_m":signed_metres}; '
    '{"type":"on_top","a":"ID","b":"ID","gap_m":nonnegative}; '
    '{"type":"overlap_ok","a":"ID","b":"ID","reason":"under_furniture|containment|box_proxy"}. '
    'axis_gap separates whole AABB extents: a lies on the signed side of b along camera x or z, '
    'with at least gap_m between their nearest faces. It is NOT centre distance. '
    'level means a selected Y-box point minus b selected Y-box point equals offset_m. '
    'on_top means a bottom Y=b top Y+gap, with a XZ AABB footprint contained in b footprint. '
    'Its footprint must fit the fixed dimensions; no shrink or invented tabletop. '
    'overlap_ok merely exempts this pair from a conservative NEW-overlap rollback; '
    'it does not move anything or certify real geometry. Use only for defensible under-furniture/containment/proxy overlap. '
    'Existing overlaps are diagnostics, not automatically mistakes. A chair can enter the volume under a table. '
    'Independent furniture or separate appliances should not all occupy the same tiny volume. '
    'You can separate meaningful independent pairs while allowing compatible interactions. '
    'Do not enforce all-pair nonoverlap, a support tree, common floor, room shell, camera height or directional quotas. '
    'Camera Y is not verified gravity; these are explicit box-level hypotheses, not real support certification. '
    'Keep plausible positions unchanged. Do not copy the same centre level to unrelated unequal-height objects as a default. '
    'No direct centres, dimensions, categories or basis essays; express only the intended optional relations. '
    'If uncertain, omit that relation. A conflicting connected component retains all original positions.')
