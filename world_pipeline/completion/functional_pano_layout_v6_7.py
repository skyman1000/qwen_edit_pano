"""Compile missing activity options, then solve the selected additions together."""
from collections import Counter
from dataclasses import dataclass
import math
import re

import numpy as np

from . import functional_pano_layout_v6_6 as prior
from . import functional_pano_program_v6_7 as program

p = program.prior
old = prior.old
EDGE = p.BOUNDARY | {'towel'}
ACCESS = {'cabinet', 'chest_of_drawers', 'shelving', 'sink', 'counter', 'toilet', 'gym_equipment'}
BEAM_WIDTH = 8


@dataclass
class Option:
    sector: str
    role: str
    poses: list

    def packet(self, identifier, observed):
        categories = [box.category for box in self.poses[0][0].boxes]
        return dict(id=identifier, categories=categories,
                    front_observed_counts={label: observed[label] for label in dict.fromkeys(categories) if observed[label]},
                    approximate_anchor_range_m=[round(float(np.linalg.norm(pose.boxes[0].center[[0, 2]])), 2)
                                                for pose, _ in self.poses])


def access_box(box, direction, floor):
    """Reserve a standing area on the inward side of a proposed usable object."""
    if box.category not in ACCESS:
        return None
    axis = int(np.argmax(np.abs(direction[[0, 2]]))) * 2
    lateral = 2 - axis
    size = np.array([.75, 1.65, .75])
    size[lateral] = min(.9, max(.60, box.size[lateral]))
    center = box.center.copy()
    center[axis] -= math.copysign(box.half[axis] + size[axis] / 2, direction[axis])
    center[1] = floor + size[1] / 2
    return old.Box('__access__', center, size, f'{box.key}_access')


def footprint_near(box, peer):
    overlap = np.minimum(box.center + box.half, peer.center + peer.half) - np.maximum(
        box.center - box.half, peer.center - peer.half)
    return bool(np.all(overlap > .025))


def available(boxes, space, occupied, reservations):
    if any(old.box_conflict(box, occupied) is not None or
           any(footprint_near(box, lane) for lane in reservations) for box in boxes):
        return False
    return space is None or not any(footprint_near(space, box) for box in occupied)


def fits(layout, box, sector, category, fixed):
    if not prior.feasible(box, fixed, layout.bounds, layout.intents, layout.tangent, layout.radius):
        return False
    # Keep a secondary bundle in its proposed activity area. Existing observed geometry is fixed.
    return prior.region(box, layout.bounds) == sector and (
        category not in EDGE or np.linalg.norm(box.center[[0, 2]]) >= .76 * layout.radius)


def build_poses(layout, sector, group, required_optional):
    floor = layout.calibration['camera_y_floor_proxy_m']
    a0, a1 = layout.bounds[sector]
    category = group['anchor']
    nominal = old.RANGE_ORDER[group['range']]
    ideal = prior.DEFAULT_BEARING[sector]
    shortlist = {}
    for u in prior.ANGULAR_CANDIDATES:
        theta = a0 + u * (a1 - a0)
        direction = old.bearing(theta)
        shape = old.shape(category, motif=group['motif'])
        if category in EDGE:
            shape = prior.shape_at_edge(shape, theta)
        for fraction in old.RADIAL_FRACTIONS:
            center = direction * (layout.radius * fraction)
            center[1] = old.center_height(category, shape, floor)
            anchor = old.Box(category, center, shape, group['key'])
            if not fits(layout, anchor, sector, category, layout.fixed):
                continue
            boxes = [anchor]
            indices = []
            for index, part in enumerate(group['companions']):
                for box in prior.candidates_for_part(part, anchor, theta, floor, index):
                    if fits(layout, box, sector, box.category, layout.fixed + boxes):
                        box.key = f'{group["key"]}_{index}'
                        boxes.append(box)
                        indices.append(index)
                        break
            if any(index not in indices for index, part in enumerate(group['companions'])
                   if part['core'] or (required_optional and part['origin'] == 'model')):
                continue
            space = access_box(anchor, direction, floor)
            if not available(boxes, space, layout.fixed, []) or (
                    space is not None and any(footprint_near(space, box) for box in boxes[1:])):
                continue
            cost = abs(fraction - nominal) + .42 * abs(u - ideal)
            # Keep distinct azimuths and distances so choices can coexist in a useful region.
            cell = (min(2, int(3*u)), fraction >= .70)
            if cell not in shortlist or cost < shortlist[cell][0]:
                shortlist[cell] = cost, prior.Placement(sector, group, boxes, indices), space
    return [(pose, space) for _, pose, space in sorted(shortlist.values(), key=lambda item: item[0])]


def applicable_roles(f, intent, sector_rows, region_name):
    zone = f['directions'][region_name]
    declared = {item['role']: item for item in f['direction_activities'][region_name]}
    if intent == 'clear':
        return {}
    if intent == 'passage':
        # Mere visibility of an architectural feature is not grounds to reproduce it elsewhere.
        return {name: item for name, item in declared.items() if name in {'entry', 'display'}}
    if f['cue_quality'] == 'architectural_only':
        declared = {name: item for name, item in declared.items()
                    if item['cue_index'] >= 0 or name == 'entry'}
    local = ' '.join((zone['use'], *(row.group['motif'] for row in sector_rows))).replace('_', ' ').lower()
    scene_use = f['scene_use'].replace('_', ' ').lower()
    hints = set()
    for name, signals in program.ROOM_SIGNALS.items():
        if any(re.search(r'\b' + re.escape(signal) + r'\b', local) for signal in signals):
            hints.update(program.ROOM_HINTS[name])
    if not re.search(r'\b(wall|passage|threshold|outdoor|hallway|window)\b', zone['use'].lower()):
        for name, signals in program.ROOM_SIGNALS.items():
            if any(re.search(r'\b' + re.escape(signal) + r'\b', scene_use) for signal in signals):
                hints.update(program.ROOM_HINTS[name])
    if intent == 'uncertain' or f['cue_quality'] == 'architectural_only':
        # Weak-evidence regions still get explicit model-backed proposals, with no generic inventory.
        hints.clear()
    return {name: declared.get(name, dict(role=name, cue_index=-1, reason='Compatible conditional room function'))
            for name in program.ROLES if name in hints or name in declared}


def existing_role(role, rows):
    variants = program.ROLES[role]
    anchors = {label for label, _, _, _ in variants}
    motifs = {motif for _, motif, _, _ in variants} - {'single'}
    if role == 'serving':
        return [row.group['key'] for row in rows if 'serving' in row.group['activity'].lower()]
    if role in {'working', 'dining', 'reading', 'conversation', 'display'}:
        return [row.group['key'] for row in rows if row.group['motif'] in motifs]
    return [row.group['key'] for row in rows if (
        row.group['motif'] in motifs or row.boxes[0].category in anchors
        or (role in {'seating', 'task_light'} and any(box.category in anchors for box in row.boxes)))]


def collect(layout, f):
    options, open_roles, closed = {}, [], []
    observed = layout.observed_counts
    for sector in p.SECTORS:
        sector_rows = [row for row in layout.placed if row.sector == sector]
        intent = f['directions'][sector]['intent']
        for role, activity in applicable_roles(f, intent, sector_rows, sector).items():
            matching = existing_role(role, sector_rows)
            if matching:
                closed.append(dict(region=sector, role=role, reason='already_realized_locally', groups=matching))
                continue
            candidates = []
            for category, motif, parts, radial in program.ROLES[role]:
                identifier = len(options)
                raw = dict(motif=motif, anchor=category, range=radial, reason=activity['reason'],
                           companions=[dict(category=part, relation=relation) for part, relation in parts])
                value = p.content(dict(directions={sector: [raw]}), f, prefix=f'opportunity_{identifier:02}')
                groups = value['sectors'][sector]
                if not groups:
                    continue
                poses = build_poses(layout, sector, groups[0], required_optional=bool(parts))
                if not poses:
                    continue
                candidate = options[identifier] = Option(sector, role, poses)
                candidates.append(candidate.packet(identifier, observed))
            if candidates:
                open_roles.append(dict(region=sector, activity=activity, options=candidates))
            else:
                closed.append(dict(region=sector, role=role, reason='no_executable_pose'))
    return options, open_roles, closed


@dataclass
class Branch:
    occupied: list
    reservations: list
    chosen: list
    score: tuple


def select(layout, options, requests):
    distinct = set()
    validated = []
    outcomes = []
    for index, row in enumerate(requests):
        choices = list(dict.fromkeys(row['choices']))
        refs = [options.get(identifier) for identifier in choices]
        context = {(item.sector, item.role) for item in refs if item is not None}
        if None in refs or len(context) != 1:
            outcomes.append(dict(request=index, status='invalid_option_ids_or_mixed_role', choices=choices))
            continue
        key, = context
        if key in distinct:
            outcomes.append(dict(request=index, status='role_already_requested', choices=choices))
            continue
        distinct.add(key)
        validated.append((index, choices, row['reason']))
    branches = [Branch(layout.fixed, [], [], (0, 0, 0))]
    for number, choices, reason in validated:
        expanded = list(branches)  # Leaving a proposed use unresolved is always possible.
        for branch in branches:
            for rank, identifier in enumerate(choices):
                for pose_rank, (placement, lane) in enumerate(options[identifier].poses):
                    repeated_anchor = any(other.sector == placement.sector and
                        other.boxes[0].category == placement.boxes[0].category
                        for _, _, _, other, _ in branch.chosen)
                    if not repeated_anchor and available(placement.boxes, lane, branch.occupied, branch.reservations):
                        count, preference, geometry = branch.score
                        expanded.append(Branch(branch.occupied + placement.boxes,
                            branch.reservations + ([lane] if lane is not None else []),
                            branch.chosen + [(number, identifier, reason, placement, lane)],
                            (count+1, preference-rank, geometry-pose_rank)))
        branches = sorted(expanded, key=lambda branch: branch.score, reverse=True)[:BEAM_WIDTH]
    winner = branches[0]
    chosen = {item[0]: item for item in winner.chosen}
    for index, choices, _ in validated:
        if index not in chosen:
            outcomes.append(dict(request=index, status='competing_uses_or_no_joint_pose', choices=choices))
            continue
        _, identifier, reason, placement, lane = chosen[index]
        option = options[identifier]
        placement.group['reason'] = reason
        placement.group['activity'] = option.role
        layout.placed.append(placement)
        layout.proposed[placement.sector] += 1
        outcomes.append(dict(request=index, status='placed', option=identifier, role=option.role, region=option.sector,
                             group=placement.group['key'], categories=[box.category for box in placement.boxes],
                             access_proxy=None if lane is None else dict(center_m=lane.center.tolist(), size_m=lane.size.tolist())))
    layout.fixed = winner.occupied
    return sorted(outcomes, key=lambda row: row['request']), winner.reservations


class Layout(prior.Layout):
    def __init__(self, observed, f, plan, hfov, image_size):
        super().__init__(observed, f, plan, hfov, image_size)
        self.f = f
        labels = old.vocabulary()['categories']
        self.observed_counts = Counter(labels.get(str(row['category_id']['value']), 'unknown')
                                       for row in observed['objects'])

    def site_options(self):
        self.sites = []
        result = []
        floor = self.calibration['camera_y_floor_proxy_m']
        for row in self.placed:
            use = ' '.join((self.f['scene_use'], row.group['activity'])).lower()
            bath = bool(re.search(r'\b(bathroom|washroom|grooming|vanity)\b', use))
            sleeping = bool(re.search(r'\b(bedroom|sleeping)\b', use))
            for host in row.boxes:
                height = float(host.center[1] + host.half[1] - floor)
                choices = list(prior.support_options(host, row))
                if self.f['cue_quality'] == 'architectural_only' and 'plant' in choices:
                    choices.remove('plant')
                if height <= 1.35 and host.category in {'counter', 'table', 'cabinet', 'chest_of_drawers'} and bath:
                    choices.append('towel')
                if height <= 1.35 and host.category in {'chest_of_drawers', 'bed'} and sleeping:
                    choices.append('clothes')
                options = tuple(label for label in dict.fromkeys(choices)
                    if not any(box.category == label for box in row.boxes)
                    and any(prior.feasible(box, self.fixed, self.bounds, self.intents, self.tangent, self.radius)
                            for box in prior.top_positions(host, label)))
                if not options:
                    continue
                result.append(dict(site=len(self.sites), host=host.category, group=row.group['key'],
                    region=prior.region(host, self.bounds), allowed_categories=list(options),
                    center_m=host.center.tolist(), surface_xz_m=host.size[[0, 2]].tolist(),
                    host_height_m_above_floor_proxy=round(height, 2)))
                self.sites.append(prior.Site(row.group['key'], host, options))
        return result
