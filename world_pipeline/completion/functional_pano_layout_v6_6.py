"""Place group footprints and enrich only executable support sites."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from . import functional_pano_layout_v6_5 as old
from . import functional_pano_program_v6_6 as p

ANGULAR_PREFERENCE = {'lower_azimuth': .27, 'middle': .5, 'higher_azimuth': .73}
ANGULAR_CANDIDATES = (.10, .22, .34, .43, .50, .57, .66, .78, .90)
DEFAULT_BEARING = {'right': .39, 'rear': .57, 'left': .45}
TOPS = {'table', 'cabinet', 'shelving', 'chest_of_drawers', 'counter', 'bed', 'sofa', 'seating', 'chair'}
SEATS = {'chair', 'sofa', 'seating'}


@dataclass
class Site:
    group_key: str
    host: old.Box
    options: tuple


@dataclass
class Placement:
    sector: str
    group: dict
    boxes: list
    indices: list


def region(box, bounds):
    angle = old.angle_of(box.center)
    return next((name for name, (lo, hi) in bounds.items() if lo <= angle <= hi), None)


def feasible(box, fixed, bounds, intents, tangent, radius):
    if not old.horizontal_ok(box, tangent, radius, bounds, bounds):
        return False
    zone = region(box, bounds)
    if zone is None or intents[zone] == 'clear':
        return False
    if intents[zone] == 'passage':
        # A passage can still have a door or wall object at the inferred edge.
        nearest = np.maximum(np.abs(box.center[[0, 2]]) - box.half[[0, 2]], 0.)
        if box.category not in p.BOUNDARY or np.linalg.norm(nearest) < .68 * radius:
            return False
    return old.box_conflict(box, fixed) is None


def shape_at_edge(size, theta):
    result = size.copy()
    # Long horizontal edge follows the closest camera axis tangent. This is
    # an axis-aligned proxy for an inferred backing, not an exported yaw.
    if abs(old.bearing(theta)[0]) > abs(old.bearing(theta)[2]):
        result[[0, 2]] = result[[2, 0]]
    return result


def candidates_for_part(part, anchor, theta, floor, index):
    label = part['category']
    if part['relation'] == 'on_top':
        yield from top_positions(anchor, label)
        return
    if part['relation'] == 'above' and label == 'lighting':
        size = old.shape(label, 'above')
        center = anchor.center.copy()
        center[1] = floor + 2.48 - size[1] / 2
        if center[1] - size[1]/2 > anchor.center[1] + anchor.half[1] + .20:
            yield old.Box(label, center, size)
        return
    for box in old.companion_positions(part, anchor, theta, floor, index):
        if part['relation'] == 'above' and label in p.BOUNDARY:
            unit = old.bearing(theta)
            box.size = shape_at_edge(box.size, theta)
            box.center += unit * max(0., old.support_extent(anchor, unit) - old.support_extent(box, unit))
        yield box


def place_group(sector, group, fixed, bounds, intents, tangent, calibration):
    nominal = old.RANGE_ORDER[group['range']]
    category = group['anchor']
    if category in p.BOUNDARY or intents[sector] == 'passage':
        nominal = max(nominal, .87)
    pref = ANGULAR_PREFERENCE.get(group['bearing'], DEFAULT_BEARING[sector])
    floor = calibration['camera_y_floor_proxy_m']
    radius = calibration['placement_search_radius_m']
    begin, end = bounds[sector]
    components = sorted(enumerate(group['companions']), key=lambda row: not row[1]['core'])
    best = None
    for u in ANGULAR_CANDIDATES:
        theta = begin + u * (end - begin)
        unit = old.bearing(theta)
        shape = old.shape(category, motif=group['motif'])
        if category in p.BOUNDARY:
            shape = shape_at_edge(shape, theta)
        for fraction in old.RADIAL_FRACTIONS:
            if category in p.BOUNDARY and fraction < .73:
                continue
            center = unit * (radius * fraction)
            center[1] = old.center_height(category, shape, floor)
            anchor = old.Box(category, center, shape, group['key'])
            if not feasible(anchor, fixed, bounds, intents, tangent, radius):
                continue
            boxes, indices = [anchor], []
            for index, part in components:
                for box in candidates_for_part(part, anchor, theta, floor, index):
                    if feasible(box, fixed + boxes, bounds, intents, tangent, radius):
                        box.key = f'{group["key"]}_{index}'
                        boxes.append(box)
                        indices.append(index)
                        break
            # Prefer complete role groups, then actual useful companions, then the requested pose.
            score = (sum(group['companions'][i]['core'] for i in indices), len(indices),
                     -(abs(nominal - fraction) + .65 * abs(pref - u)))
            if best is None or score > best[0]:
                best = score, Placement(sector, deepcopy(group), boxes, indices)
    return None if best is None else best[1]


def support_options(host, placement):
    motif = placement.group['motif']
    if host.category not in TOPS or host.category in SEATS:
        return ()
    if host.category == 'bed':
        return ('cushion',) if motif == 'sleeping' and not any(b.category == 'cushion' for b in placement.boxes) else ()
    choices = {'washing': ('towel',), 'reading': ('lighting', 'plant'), 'work': ('lighting',),
               'sleeping': ('lighting',), 'conversation': ('lighting', 'plant'), 'dining': ('plant',),
               'display': ('plant', 'lighting'), 'storage': ('plant',), 'entry': ('plant', 'lighting'),
               'preparation': ('appliances',), 'media': ('plant',)}.get(motif, ())
    present = {box.category for box in placement.boxes}
    return tuple(name for name in choices if name not in present and fits_top(host, name))


def top_size(category):
    if category == 'towel':
        return np.array([.28, .09, .24])
    return old.shape(category, 'on_top')


def fits_top(host, category):
    size = top_size(category)
    return bool(np.all(size[[0, 2]] <= host.size[[0, 2]] - .025))


def top_positions(host, category):
    if host.category not in old.SUPPORT_SURFACES - SEATS or category not in old.SMALL_ITEMS or not fits_top(host, category):
        return
    size = top_size(category)
    usable = (host.size - size) / 2
    for u, v in ((0, 0), (-.84, 0), (.84, 0), (0, -.84), (0, .84), (-.84, -.84), (.84, .84)):
        yield old.Box(category, host.center + np.array([usable[0] * u, (host.size[1] + size[1]) / 2,
                                                       usable[2] * v]), size)


class Layout:
    def __init__(self, observed, f, plan, hfov, image_size):
        self.fixed, self.calibration = old.calibrated_context(observed, f['scale'])
        self.bounds = p.sector_bounds(hfov)
        self.intents = {key: f['directions'][key]['intent'] for key in p.SECTORS}
        tx = math.tan(math.radians(hfov) / 2)
        self.tangent = (tx, tx * image_size[1] / image_size[0])
        self.radius = self.calibration['placement_search_radius_m']
        self.placed = []
        self.sites = []
        self.proposed = Counter()
        self.incomplete_core = []
        self.local, refused = old.local_omissions(plan, observed, self.fixed, self.calibration, hfov, image_size)
        self.rejected = refused
        self.normalized = []
        self.add_groups(plan)

    def add_groups(self, plan, *, secondary=False):
        self.rejected.extend(plan['rejected'])
        self.normalized.extend(plan['normalized'])
        for i in range(max((len(rows) for rows in plan['sectors'].values()), default=0)):
            for sector in p.SECTORS:
                if i >= len(plan['sectors'][sector]):
                    continue
                group = plan['sectors'][sector][i]
                self.proposed[sector] += 1
                if secondary and any(row.sector == sector and row.group['motif'] == group['motif']
                                     and row.group['anchor'] == group['anchor'] for row in self.placed):
                    self.rejected.append(dict(group=group['key'], reason='repeated_secondary_use'))
                    continue
                placement = place_group(sector, group, self.fixed, self.bounds, self.intents,
                                        self.tangent, self.calibration)
                if placement is None:
                    self.rejected.append(dict(group=group['key'], category=group['anchor'], reason='no_feasible_anchor'))
                    continue
                for index, part in enumerate(group['companions']):
                    if index not in placement.indices:
                        self.rejected.append(dict(group=group['key'], category=part['category'],
                                                  core=part['core'], reason='no_feasible_companion'))
                        if part['core'] and group['key'] not in self.incomplete_core:
                            self.incomplete_core.append(group['key'])
                self.fixed.extend(placement.boxes)
                self.placed.append(placement)

    def site_options(self):
        self.sites = []
        for row in self.placed:
            for host in row.boxes:
                options = tuple(category for category in support_options(host, row)
                                if any(feasible(box, self.fixed, self.bounds, self.intents, self.tangent, self.radius)
                                       for box in top_positions(host, category)))
                if options:
                    self.sites.append(Site(row.group['key'], host, options))
        return [dict(site=i, host=site.host.category, group=site.group_key, region=region(site.host, self.bounds),
                     allowed_categories=list(site.options), center_m=site.host.center.tolist(),
                     surface_xz_m=site.host.size[[0, 2]].tolist()) for i, site in enumerate(self.sites)]

    def attach(self, choices):
        selected = set()
        groups = {row.group['key']: row for row in self.placed}
        for choice in choices:
            index, category = choice['site'], choice['category']
            if not 0 <= index < len(self.sites) or category not in self.sites[index].options:
                self.rejected.append(dict(site=index, category=category, reason='unsupported_site_or_category'))
                continue
            site = self.sites[index]
            item = (site.group_key, category)
            if item in selected:
                self.rejected.append(dict(site=index, category=category, reason='same_supported_role_in_group'))
                continue
            placement = groups[site.group_key]
            number = len(placement.group['companions'])
            for box in top_positions(site.host, category):
                if feasible(box, self.fixed, self.bounds, self.intents, self.tangent, self.radius):
                    box.key = f'{site.group_key}_{number}'
                    placement.group['companions'].append(dict(category=category, relation='on_top', origin='surface_enrichment',
                        core=False, support_key=site.host.key, reason=choice['reason']))
                    placement.boxes.append(box)
                    placement.indices.append(number)
                    self.fixed.append(box)
                    selected.add(item)
                    break
            else:
                self.rejected.append(dict(site=index, category=category, reason='no_safe_support_footprint'))

    def diagnostics(self):
        coverage = {}
        for sector in p.SECTORS:
            groups = [row for row in self.placed if row.sector == sector]
            coverage[sector] = dict(intent=self.intents[sector], angular_interval_deg=self.bounds[sector],
                proposed_groups=self.proposed[sector], placed_groups=[x.group['key'] for x in groups],
                placed=sum(len(row.boxes) for row in groups))
        descriptions = Counter(part['origin'] for row in self.placed for i in row.indices
                               for part in [row.group['companions'][i]])
        return dict(calibration=deepcopy(self.calibration), coverage=coverage, rejected=deepcopy(self.rejected),
            normalization=deepcopy(self.normalized), companion_origins=dict(descriptions),
            unsatisfied_furnished_regions=[key for key, val in coverage.items() if val['intent'] == 'furnished' and not val['placed']],
            uncertain_unplaced_regions=[key for key, val in coverage.items() if val['intent'] == 'uncertain' and not val['placed']],
            incomplete_core_groups=self.incomplete_core.copy(), observed_floor_verified=False,
            omitted_objects_are_estimates=True)

    def as_legacy_placements(self):
        return [(row.sector, row.group, row.boxes, row.indices) for row in self.placed]
