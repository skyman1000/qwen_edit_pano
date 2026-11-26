"""Deterministic camera-centered regional placement and explicit geometry evidence."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from . import functional_pano_geometry_v6_4 as prior_geo
from .functional_pano_program_v6_5 import LABEL_TO_ID, SECTORS, sector_bounds
from .scene_completion import view_check
from .assembly_taxonomy import vocabulary

# Broad full-edge priors in metres, not measurements or fitted dataset statistics.
SIZES = {
    'chair': (.58, .88, .58), 'door': (.88, 2.06, .14), 'table': (1.05, .74, .75),
    'picture': (.64, .48, .08), 'cabinet': (1.0, 1.14, .44), 'cushion': (.43, .17, .43),
    'window': (1.22, 1.10, .13), 'sofa': (1.85, .86, .87), 'bed': (1.47, .69, 1.98),
    'curtain': (1.10, 1.97, .13), 'chest_of_drawers': (.88, .91, .44), 'plant': (.37, .69, .37),
    'sink': (.60, .89, .49), 'stairs': (1.05, 1.46, 1.65), 'toilet': (.44, .76, .66),
    'stool': (.43, .58, .43), 'towel': (.35, .56, .07), 'mirror': (.56, .77, .08),
    'tv_monitor': (.92, .56, .15), 'shower': (.94, 1.91, .93), 'column': (.37, 2.65, .37),
    'bathtub': (1.52, .58, .71), 'counter': (1.31, .91, .59), 'fireplace': (1.13, 1.05, .37),
    'lighting': (.36, 1.49, .36), 'beam': (1.26, .30, .29), 'railing': (1.18, 1.0, .13),
    'shelving': (.89, 1.51, .37), 'blinds': (1.10, 1.15, .13), 'gym_equipment': (.81, 1.32, 1.09),
    'seating': (.98, .85, .69), 'board_panel': (1.10, .74, .12), 'appliances': (.60, .86, .65),
    'clothes': (.37, .26, .27),
}
FLOOR_REFERENCES = {'chair', 'sofa', 'bed', 'cabinet', 'table', 'counter', 'stool', 'seating', 'chest_of_drawers'}
WALL_TYPES = {'picture', 'mirror', 'window', 'curtain', 'blinds', 'board_panel', 'towel'}
SUPPORT_SURFACES = {'table', 'counter', 'cabinet', 'chest_of_drawers', 'shelving', 'bed', 'sofa', 'seating'}
SMALL_ITEMS = {'plant', 'lighting', 'cushion', 'clothes', 'towel', 'tv_monitor', 'appliances'}
RANGE_ORDER = {'inner': .36, 'middle': .63, 'outer': .81}
SCENE_RANGE_M = {'compact': 3.45, 'standard': 4.85, 'spacious': 6.40}
ANGLE_FRACTIONS = (.5, .32, .68, .18, .82, .08, .92)
RADIAL_FRACTIONS = (.28, .37, .48, .61, .73, .85, .96)


@dataclass
class Box:
    category: str
    center: np.ndarray
    size: np.ndarray
    key: str = ''

    @property
    def half(self):
        return self.size / 2


def bearing(degrees):
    angle = math.radians(degrees)
    return np.array([math.sin(angle), 0., math.cos(angle)])


def angle_of(center):
    return math.degrees(math.atan2(center[0], center[2])) % 360


def calibrated_context(observed, scale):
    names = vocabulary()['categories']
    boxes = [Box(names.get(str(row['category_id']['value']), 'unknown'),
                 np.array(row['center_local_m']['value'], dtype=float),
                 np.array(row['size_aabb_local_m']['value'], dtype=float), row['track_id'])
             for row in observed['objects']]
    candidates = [(box.key, float(box.center[1] - box.half[1])) for box in boxes
                  if box.category in FLOOR_REFERENCES and np.linalg.norm(box.center[[0, 2]]) <= 5.5
                  and .55 * SIZES[box.category][1] <= box.size[1] <= 1.7 * SIZES[box.category][1]]
    candidates = [(key, value) for key, value in candidates if -2.15 <= value <= -.55]
    median = float(np.median([value for _, value in candidates])) if candidates else -1.42
    consistent = [(key, value) for key, value in candidates if abs(value - median) <= .28]
    supported = len(consistent) >= 2
    floor = float(np.median([value for _, value in consistent])) if supported else -1.42
    radial_observed = [np.linalg.norm(box.center[[0, 2]]) for box in boxes if box.category in FLOOR_REFERENCES]
    room_range = SCENE_RANGE_M[scale]
    if len(radial_observed) >= 2:
        # Influence only the hypothesis scale, never imply an unobserved wall.
        room_range += float(np.clip((np.median(radial_observed) - 2.8) * .28, -.38, .8))
    return boxes, dict(camera_y_floor_proxy_m=floor, source='local_bottom_consensus' if supported else 'camera_height_prior',
                       anchor_ids=[key for key, _ in consistent] if supported else [], candidates=candidates,
                       placement_search_radius_m=room_range, room_boundary_verified=False, gravity_verified=False)


def shape(category, relation=None, motif=None):
    size = SIZES[category]
    if relation == 'on_top':
        size = {'plant': (.26, .40, .26), 'lighting': (.26, .48, .26),
                'appliances': (.44, .34, .37), 'tv_monitor': (.72, .50, .13)}.get(category, size)
    elif category == 'table' and relation == 'beside':
        size = (.57, .54, .53)
    elif category == 'table' and motif == 'dining':
        size = (1.24, .75, .88)
    elif category == 'lighting' and relation == 'above':
        size = (.37, .27, .37)
    return np.array(size, dtype=float)


def center_height(category, size, floor):
    if category in WALL_TYPES:
        return floor + max(1.51, size[1] / 2 + .19)
    if category == 'beam':
        return floor + 2.38
    if category == 'tv_monitor':
        return floor + 1.17
    return floor + size[1] / 2


def box_conflict(box, placed):
    """Return the first substantial box penetration, a conservative coarse proxy."""
    low, hi = box.center - box.half, box.center + box.half
    for peer in placed:
        ext = np.minimum(hi, peer.center + peer.half) - np.maximum(low, peer.center - peer.half)
        if np.min(ext) <= .012:
            continue
        fraction = np.prod(ext) / min(np.prod(box.size), np.prod(peer.size))
        if fraction > .13 or (peer.category == box.category and np.max(np.abs(peer.center-box.center)) < .10):
            return peer.key
    return None


def horizontal_ok(box, tangent, radius, bounds, active):
    radial = np.linalg.norm(box.center[[0, 2]])
    if radial > radius or np.all(np.abs(box.center) <= box.half):
        return False
    if prior_geo.signed_box_frustum_margin(box.center, box.half, tangent) <= .012:
        return False
    angle = angle_of(box.center)
    return any(bounds[key][0] <= angle <= bounds[key][1] for key in active)


def support_extent(box, vector):
    return float(np.dot(box.half, np.abs(vector)))


def companion_positions(part, anchor, theta, floor, order):
    category, rel = part['category'], part['relation']
    size = shape(category, rel)
    if rel == 'on_top':
        if anchor.category not in SUPPORT_SURFACES or category not in SMALL_ITEMS or np.any(size[[0, 2]] > anchor.size[[0, 2]]):
            return
        usable = (anchor.size - size) / 2
        for dx, dz in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
            center = anchor.center + np.array([dx * usable[0], (anchor.size[1] + size[1]) / 2, dz * usable[2]])
            yield Box(category, center, size)
        return
    if rel == 'above':
        if category not in WALL_TYPES | {'lighting', 'tv_monitor', 'beam'}:
            return
        center = anchor.center.copy()
        center[1] = max(center_height(category, size, floor), anchor.center[1] + anchor.half[1] + size[1]/2 + .09)
        if center[1] + size[1] / 2 <= floor + 2.95:
            yield Box(category, center, size)
        return
    if rel == 'around':
        offsets = (90, -90, 0, 180, 45, -45, 135, -135)
    elif rel == 'beside':
        offsets = (90, -90, 65, -65, 115, -115)
    else:
        offsets = (180, 155, -155, 130, -130)
    if order % 2 and rel in ('around', 'beside'):
        offsets = tuple(-value for value in offsets)
    for offset in offsets:
        unit = bearing(theta + offset)
        provisional = Box(category, anchor.center, size)
        gap = .70 if rel == 'across' else .28 if rel == 'around' else .15
        distance = support_extent(anchor, unit) + support_extent(provisional, unit) + gap
        center = anchor.center + distance * unit
        center[1] = center_height(category, size, floor)
        yield Box(category, center, size)


def proposals_for_group(group, angular, fixed, tangent, calibration, bounds, active):
    floor, radius = calibration['camera_y_floor_proxy_m'], calibration['placement_search_radius_m']
    desired = RANGE_ORDER[group['range']]
    fractions = sorted(RADIAL_FRACTIONS, key=lambda fraction: abs(fraction - desired))
    core = sorted(enumerate(group['companions']), key=lambda pair: not pair[1]['core'])
    best = None
    for u in ANGLE_FRACTIONS:
        theta = angular[0] + u * (angular[1] - angular[0])
        for fraction in fractions:
            category = group['anchor']
            size = shape(category, motif=group['motif'])
            center = bearing(theta) * (radius * fraction)
            center[1] = center_height(category, size, floor)
            anchor = Box(category, center, size, group['key'])
            if not horizontal_ok(anchor, tangent, radius, bounds, active) or box_conflict(anchor, fixed):
                continue
            placed = [anchor]
            chosen = []
            for index, part in core:
                candidate = next((candidate for candidate in companion_positions(part, anchor, theta, floor, index)
                                  if horizontal_ok(candidate, tangent, radius, bounds, active)
                                  and not box_conflict(candidate, [*fixed, *placed])), None)
                if candidate is not None:
                    candidate.key = f'{group["key"]}_{index}'
                    placed.append(candidate)
                    chosen.append(index)
            core_count = sum(group['companions'][i]['core'] for i in chosen)
            score = (core_count, len(chosen), -(abs(fraction - desired) + .28*abs(u-.5)))
            if best is None or score > best[0]:
                best = (score, placed, chosen)
    return None if best is None else best[1:]


def local_omissions(plan, observed, fixed, calibration, hfov, image_size):
    result, refused = [], []
    tx = math.tan(math.radians(hfov) / 2)
    ty = tx * image_size[1] / image_size[0]
    references = [o['bbox2d_visible_xyxy_norm']['value'] for o in observed['objects']]
    for row in plan['visible']:
        x0, y0, x1, y1 = row['bbox_xyxy_norm']
        name = row['category']
        size = shape(name)
        z = size[1] / (2 * ty * (y1 - y0))
        center = np.array([(x0 + x1 - 1) * tx * z, (1 - y0 - y1) * ty * z, z])
        candidate = Box(name, center, size, f'rgb_omission_{row["index"]}')
        check = view_check(center, size, hfov, image_size)
        overlap = prior_geo.intersection_fraction(row['bbox_xyxy_norm'], check['projected_bbox_xyxy_norm'])
        already_observed = any((prior_geo.intersection_fraction(row['bbox_xyxy_norm'], box) or 0) >= .65
                               and (prior_geo.intersection_fraction(box, row['bbox_xyxy_norm']) or 0) >= .50
                               for box in references if box is not None)
        plausible_ground = name not in FLOOR_REFERENCES or abs(center[1] - size[1]/2 - calibration['camera_y_floor_proxy_m']) <= .48
        if (already_observed or not .65 <= z <= 8.5 or overlap is None or overlap < .42 or not plausible_ground
                or check['camera_inside_box_proxy'] or box_conflict(candidate, fixed)):
            refused.append(dict(visible=row['index'], category=name, reason='rgb_box_inconsistent_or_already_registered'))
            continue
        result.append((candidate, row))
        fixed.append(candidate)
        references.append(row['bbox_xyxy_norm'])
    return result, refused


def layout(observed, f, plan, hfov, image_size):
    fixed, calibration = calibrated_context(observed, f['scale'])
    bounds = sector_bounds(hfov)
    active = {name for name in SECTORS if f['directions'][name]['intent'] != 'open'}
    tangent_x = math.tan(math.radians(hfov) / 2)
    tangent = (tangent_x, tangent_x * image_size[1] / image_size[0])
    local, refused = local_omissions(plan, observed, fixed, calibration, hfov, image_size)
    placements = []
    incomplete_core = []
    handled = {sector: [] for sector in SECTORS}
    for i in range(max((len(rows) for rows in plan['sectors'].values()), default=0)):
        # Fit the primary group in every intended region before secondary groups.
        for sector in SECTORS:
            groups = plan['sectors'][sector]
            if i >= len(groups):
                continue
            group = groups[i]
            answer = proposals_for_group(group, bounds[sector], fixed, tangent, calibration, bounds, active)
            if answer is None:
                refused.append(dict(group=group['key'], category=group['anchor'], reason='no_feasible_group_anchor'))
                handled[sector].append(dict(group=group['key'], status='unplaced'))
                continue
            boxes, indices = answer
            lost = [dict(category=part['category'], relation=part['relation'], origin=part['origin'], core=part['core'])
                    for index, part in enumerate(group['companions']) if index not in indices]
            if any(part['core'] for part in lost):
                incomplete_core.append(group['key'])
            handled[sector].append(dict(group=group['key'], status='placed_with_missing_parts' if lost else 'placed',
                                        missing_parts=lost, placed_count=len(boxes)))
            fixed.extend(boxes)
            placements.append((sector, group, boxes, indices))
    coverage = {sector: dict(intent=f['directions'][sector]['intent'], angular_interval_deg=bounds[sector],
                             planned_groups=len(plan['sectors'][sector]), groups=handled[sector],
                             placed=sum(entry.get('placed_count', 0) for entry in handled[sector])) for sector in SECTORS}
    counts = Counter(box.category for _, _, boxes, _ in placements for box in boxes)
    diagnostics = dict(calibration=calibration, coverage=coverage, rejected=[*plan['rejected'], *refused],
                       incomplete_core_groups=incomplete_core,
                       uncertain_unplaced_regions=[s for s in SECTORS if coverage[s]['intent'] == 'uncertain'
                                                   and coverage[s]['placed'] == 0],
                       offscreen_category_counts=dict(counts), observable_omissions=len(local),
                       unsatisfied_furnished_regions=[s for s in SECTORS if coverage[s]['intent'] == 'furnished'
                                                      and coverage[s]['placed'] == 0])
    return placements, local, diagnostics
