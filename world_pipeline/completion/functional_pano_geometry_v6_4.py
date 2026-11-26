"""Realize and inspect one layout using only registered camera and AABB evidence."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import math

import numpy as np

from ..common import validate_graph
from .assembly_taxonomy import vocabulary
from . import functional_pano_contracts_v6_3 as legacy
from .functional_pano_contracts_v6_4 import LABEL_TO_ID
from .scene_completion import view_check

# Local search corrects small translations. Its radius is not a room boundary.
MAX_ROOT_SHIFT_M = 0.45
STEPS_M = (0.225, 0.1125, 0.05625, 0.028125)
RELATION_TOL_M = 0.03
NEAR_PLANE_M = 1e-6
SEPARATION_M = 1e-4
EXCLUSIVE_FOOTPRINTS = {'chair', 'table', 'sofa', 'bed', 'stool', 'seating'}
SIGNED_AXIS = {'left_of': (0, -1), 'right_of': (0, 1), 'behind': (2, -1),
               'in_front_of': (2, 1), 'above': (1, 1)}


def compiler_config(plan):
    groups = [dict(group, id=group['key']) for group in plan['groups']]
    first_group = {}
    for group in groups:
        for member in group['members']:
            first_group.setdefault(member['ref'], group['id'])
    objects = []
    for row in plan['new_objects']:
        placement = deepcopy(row['placement'])
        if placement['mode'] == 'polar':
            angle = math.radians(placement['azimuth_deg'])
            distance = placement['horizontal_range_m']
            placement = dict(mode='center', center_m=[distance * math.sin(angle), placement['center_y_m'],
                                                       distance * math.cos(angle)])
        objects.append(dict(id=row['key'], category_id=LABEL_TO_ID[row['category']], role=row['role'],
                            size_m=row['size_m'], placement=placement, group_ref=first_group.get(row['key'])))
    return dict(world_reason=plan['world_reason'], groups=groups, objects=objects, aliases=[])


def box_arrays(state):
    centers, halves, positions = [], [], {}
    for obj in state['objects']:
        center, size = obj['center_local_m']['value'], obj['size_aabb_local_m']['value']
        if center is not None and size is not None:
            positions[obj['track_id']] = len(centers)
            centers.append(center)
            halves.append([value / 2 for value in size])
    return np.asarray(centers, dtype=float).reshape(-1, 3), np.asarray(halves, dtype=float).reshape(-1, 3), positions


def signed_box_frustum_margin(center, half, tangent):
    low, hi = center - half, center + half
    tx, ty = tangent
    # At the greatest forward depth all four side inequalities are weakest.
    return max(low[0] - tx * hi[2], -hi[0] - tx * hi[2], low[1] - ty * hi[2],
               -hi[1] - ty * hi[2], NEAR_PLANE_M - hi[2])


def gap_value(kind, center_a, half_a, center_b, half_b):
    center_delta = center_a - center_b
    extent = half_a + half_b
    if kind == 'near':
        return float(np.linalg.norm(np.maximum(np.abs(center_delta) - extent, 0)))
    axis, sign = SIGNED_AXIS[kind]
    return float(sign * center_delta[axis] - extent[axis])


def gap_residual(value, interval):
    return max(0., interval[0] - value, value - interval[1])


def intersection_fraction(a, b):
    """Intersection over the area of a, with both projections clipped to RGB."""
    if a is None or b is None:
        return None
    a, b = np.clip(a, 0., 1.), np.clip(b, 0., 1.)
    area = float(np.prod(np.maximum(a[2:] - a[:2], 0.)))
    if not area:
        return None
    intersection = (np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).clip(min=0.)
    return float(np.prod(intersection)) / area


def diagnose(state, observed, plan, hfov, image_size):
    checks, blockers, warnings = [], [], []
    obs = {row['track_id']: row for row in observed['objects']}
    source = {row['key']: row for row in plan['new_objects']}
    centers, halves, idx = box_arrays(state)
    names = vocabulary()['categories']
    categories = {row['track_id']: names.get(str(row['category_id']['value'])) for row in state['objects']}
    for key, row in source.items():
        center, half = centers[idx[key]], halves[idx[key]]
        lookup = view_check(center, half * 2, hfov, image_size)
        claim = row['visibility']
        mode = claim['mode']
        intersects = lookup['intersects_input_box_proxy']
        record = dict(id=key, claim=claim, intersects_frustum=intersects, azimuth_deg=lookup['azimuth_deg'],
                      center_z_m=float(center[2]), camera_inside=lookup['camera_inside_box_proxy'])
        projected = lookup['projected_bbox_xyxy_norm']
        if record['camera_inside']:
            blockers.append(dict(kind='camera_origin_inside_aabb', ids=[key]))
        if not intersects:
            record['evidence'] = 'outside_fov'
            if mode in ('visible_omission', 'occluded_candidate'):
                blockers.append(dict(kind='in_view_claim_but_outside_fov', ids=[key]))
        else:
            record['evidence'] = 'in_frustum_unverified'
            if mode == 'outside_fov':
                blockers.append(dict(kind='outside_fov_claim_intersects_frustum', ids=[key]))
            elif mode == 'visible_omission':
                target = claim['bbox_xyxy_norm']
                overlap = intersection_fraction(target, projected)
                record['claimed_rgb_region_overlap'] = overlap
                if overlap is not None and overlap < 0.1:
                    blockers.append(dict(kind='omission_proxy_disagrees_with_rgb_region', ids=[key],
                                         claimed_region_overlap=overlap))
                elif overlap is None:
                    warnings.append(dict(kind='omission_projection_unverified', ids=[key]))
                else:
                    record['evidence'] = 'rgb_omission_claim_with_projection_overlap'
            elif mode == 'occluded_candidate':
                anchor = claim['occluder_ref']
                occ = obs[anchor]
                overlap = intersection_fraction(projected, occ['bbox2d_visible_xyxy_norm']['value'])
                clear_depth = anchor in idx and centers[idx[anchor], 2] + halves[idx[anchor], 2] <= center[2] - half[2]
                record.update(occluder_ref=anchor, occluder_projected_fraction=overlap,
                              occluder_proxy_ahead=bool(clear_depth))
                if clear_depth and overlap is not None and overlap >= 0.5:
                    record['evidence'] = 'possible_occlusion_from_estimated_box'
                else:
                    warnings.append(dict(kind='occlusion_not_supported_by_box_proxy', ids=[key, anchor]))
        checks.append(record)

    relationships = []
    for row in plan['relations']:
        a, b = row['a'], row['b']
        if a not in idx or b not in idx:
            relationships.append(dict(**row, measured_gap_m=None, residual_m=None, status='unknown_geometry'))
            continue
        gap = gap_value(row['kind'], centers[idx[a]], halves[idx[a]], centers[idx[b]], halves[idx[b]])
        residual = gap_residual(gap, row['gap_m'])
        relationships.append(dict(**row, measured_gap_m=gap, residual_m=residual,
                                  status='satisfied' if residual <= RELATION_TOL_M else 'violated'))
        if residual > RELATION_TOL_M:
            blockers.append(dict(kind='relation_gap_violated', relation=row['kind'], ids=[a, b],
                                 measured_gap_m=gap, target_gap_m=row['gap_m'], residual_m=residual))

    for a, b in combinations(idx, 2):
        if a not in source and b not in source:
            continue
        i, j = idx[a], idx[b]
        delta = np.abs(centers[i] - centers[j])
        same_center = np.max(delta) <= 1e-5
        same_class = (categories[a] == categories[b])
        exclusive = {categories[a], categories[b]} <= EXCLUSIVE_FOOTPRINTS
        if same_center and (same_class or exclusive):
            blockers.append(dict(kind='coincident_distinct_instances', ids=[a, b]))
        elif same_center:
            warnings.append(dict(kind='cross_class_coincident_centers', ids=[a, b]))
        elif same_class and np.all(delta <= np.minimum(halves[i], halves[j]) * 0.15):
            warnings.append(dict(kind='nearby_same_class_identity_candidate', ids=[a, b]))
    if checks and all(row['intersects_frustum'] for row in checks):
        warnings.append(dict(kind='no_outside_view_geometry_proposed', ids=[row['id'] for row in checks]))
    return dict(visibility=checks, visibility_counts=dict(Counter(row['evidence'] for row in checks)),
                rear_center_count=sum(row['center_z_m'] < 0 for row in checks),
                declared_relations=relationships, blocking_issues=blockers, warnings=warnings,
                observed_depth_is_estimated=True, has_registered_depth=False, has_verified_free_space=False)


def refine_roots(state, plan, config, report, hfov, image_size):
    """Search translations of dependent subtrees over the diagnosed local residuals."""
    input_centers, halves, idx = box_arrays(state)
    centers = input_centers.copy()
    parents = {row['id']: row['placement'].get('parent_ref') for row in config['objects']}
    components = {}
    member_root = {}
    for key in parents:
        root = key
        while root in parents and parents[root] is not None:
            root = parents[root]
        if root in parents:
            components.setdefault(root, []).append(idx[key])
            member_root[key] = root

    adjustable_issues = {'outside_fov_claim_intersects_frustum', 'relation_gap_violated'}
    active = {member_root[key] for issue in report['blocking_issues'] if issue['kind'] in adjustable_issues
              for key in issue['ids'] if key in member_root}
    frozen = {member_root[key] for issue in report['blocking_issues'] if issue['kind'] not in adjustable_issues
              for key in issue['ids'] if key in member_root}
    roots = sorted(active - frozen)
    if not roots:
        return {}

    outside = [idx[row['key']] for row in plan['new_objects'] if row['visibility']['mode'] == 'outside_fov']
    relations = [(row['kind'], idx[row['a']], idx[row['b']], row['gap_m']) for row in plan['relations']
                 if row['a'] in idx and row['b'] in idx]
    tx = math.tan(math.radians(hfov) / 2)
    tangent = (tx, tx * image_size[1] / image_size[0])
    shifts = {root: np.zeros(3) for root in roots}

    def score():
        visibility_error = sum(max(0., SEPARATION_M - signed_box_frustum_margin(centers[i], halves[i], tangent))
                               for i in outside)
        relation_error = sum(max(0., gap_residual(gap_value(kind, centers[i], halves[i], centers[j], halves[j]), gap)
                                 - RELATION_TOL_M / 2) for kind, i, j, gap in relations)
        return visibility_error + relation_error + 0.05 * sum(np.linalg.norm(shift) for shift in shifts.values())

    directions = tuple(np.eye(3)) + tuple(-np.eye(3))
    for step in STEPS_M:
        for _ in range(2):
            for root in roots:
                members = components[root]
                start = best = shifts[root]
                best_score = score()
                for direction in directions:
                    candidate = start + step * direction
                    if np.linalg.norm(candidate) > MAX_ROOT_SHIFT_M + 1e-9:
                        continue
                    shifts[root] = candidate
                    centers[members] = input_centers[members] + candidate
                    loss = score()
                    if loss + 1e-9 < best_score:
                        best, best_score = candidate, loss
                shifts[root] = best
                centers[members] = input_centers[members] + best
    return {key: shift.tolist() for key, shift in shifts.items() if np.any(shift)}


def realize(observed, plan, hfov, image_size):
    config = compiler_config(plan)
    state, audit = legacy.compile_world(observed, config, hfov, image_size)
    report = diagnose(state, observed, plan, hfov, image_size)
    shifts = refine_roots(state, plan, config, report, hfov, image_size)
    if shifts:
        for row in config['objects']:
            if row['id'] in shifts:
                row['placement']['center_m'] = [a + b for a, b in zip(row['placement']['center_m'], shifts[row['id']])]
        alternative, alternative_audit = legacy.compile_world(observed, config, hfov, image_size)
        alternative_report = diagnose(alternative, observed, plan, hfov, image_size)

        def issue_keys(result):
            return {(x['kind'], tuple(x['ids']), x.get('relation')) for x in result['blocking_issues']}

        if issue_keys(alternative_report) <= issue_keys(report):
            state, audit, report = alternative, alternative_audit, alternative_report
        else:
            shifts = {}
    for relation in audit['unresolved_relations']:
        if relation['type'] == 'on_top':
            report['blocking_issues'].append(dict(kind='on_top_footprints_do_not_intersect',
                                                    ids=[relation['a'], relation['b']]))
    visibility = {row['id']: row for row in report['visibility']}
    for row in state['objects'][len(observed['objects']):]:
        row.update(completion_origin='inferred', visibility_diagnostic=visibility[row['track_id']]['evidence'])
    validate_graph(state)
    audit.update(report, root_translations_m=shifts, root_translation_limit_m=MAX_ROOT_SHIFT_M,
                 schema_valid=True, layout_audit='needs_revision' if report['blocking_issues'] else 'no_blocking_proxy_issue')
    return state, audit
