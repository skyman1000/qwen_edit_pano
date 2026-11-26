"""Complete useful room roles with flexible proportions and clear circulation."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from . import functional_pano_closure_v6_8 as prior
from . import functional_pano_program_v6_8 as semantic

g = prior.layout7
old = g.old
p6 = prior.p6
MOTIFS = prior.p7.ROLES
FURNITURE_AT_EDGE = {'cabinet', 'counter', 'chest_of_drawers', 'shelving', 'lighting', 'towel', 'picture',
                     'mirror', 'board_panel', 'plant'}
ARCH_ONLY = ('corridor', 'passage', 'threshold', 'stairwell', 'hallway')
# The parent evidence is for the room use; the children are complementary, plausible roles.
# Membership in this table does not imply that a particular child must be generated.
ROOMS = {
    'bedroom': (('bedroom', 'sleeping'), {'sleeping'}, ('bed', 'headboard', 'pillow', 'nightstand'),
                ('storage', 'task_light', 'seating')),
    'kitchen': (('kitchen', 'preparation', 'cooking'), {'cooking'}, ('counter', 'stove', 'oven', 'cabinet', 'kitchen'),
                ('preparation', 'storage', 'serving')),
    'bath': (('bathroom', 'bathing', 'washroom'), {'washing', 'drying'}, ('towel', 'shower', 'bathtub', 'sink', 'vanity'),
             ('drying', 'storage', 'grooming')),
    'living': (('living', 'lounge', 'conversation', 'sitting', 'seating'), {'seating'},
               ('chair', 'sofa', 'couch', 'bench', 'seating', 'settee'), ('conversation', 'storage', 'task_light', 'display')),
    'dining': (('dining', 'banquet'), {'dining'}, ('dining', 'table', 'chair', 'sideboard'),
               ('serving', 'seating', 'task_light')),
    'study': (('reading', 'study', 'office', 'working', 'workplace'), {'books', 'work_surface'},
              ('book', 'books', 'bookshelf', 'desk', 'bookcase', 'computer', 'chair'), ('reading', 'storage', 'task_light')),
    'gym': (('gym', 'exercise'), {'exercise'}, ('exercise machine', 'gym equipment', 'weights', 'treadmill', 'rower'),
            ('storage', 'exercise')),
    'exhibit': (('display', 'gallery', 'chapel', 'exhibit'), {'display'}, ('artwork', 'picture', 'frame', 'altar', 'pew', 'sculpture'),
                ('display', 'seating')),
    'entry': (('entryway', 'foyer', 'entry'), {'storage', 'seating'}, ('wardrobe', 'dresser', 'console', 'bench', 'coat rack'),
              ('storage', 'seating', 'entry')),
    'sauna': (('sauna',), set(), ('bench', 'slats', 'heater', 'wood panel'), ('seating', 'drying')),
}
WALL_ROLES = {'task_light', 'display', 'entry', 'drying', 'storage', 'serving', 'preparation'}
# Role semantics that must be satisfied before a new group would be redundant.
EXISTING = {
    'storage': {'cabinet','shelving','chest_of_drawers'}, 'task_light': {'lighting'},
    'seating': {'chair','seating','sofa','stool'}, 'grooming': {'sink'}, 'exercise': {'gym_equipment'},
    'display': {'picture','board_panel'}, 'drying': {'towel'}, 'preparation': {'counter'},
}
FRONT_UNIQUENESS = {'exercise', 'grooming'}
SIZES = (1., .88, .76)


@dataclass
class Fit:
    placement: g.prior.Placement
    access: object
    multiplier: float
    score: float


def heading(layout, sector):
    return sum(layout.bounds[sector])/2


def corridor_crossing(box, axis, width, end):
    tangent = np.array([axis[2], 0., -axis[0]])
    forward, across = np.dot(box.center, axis), np.dot(box.center, tangent)
    along_extent = old.support_extent(box, axis)
    across_extent = old.support_extent(box, tangent)
    return (forward + along_extent > .52 and forward - along_extent < end
            and abs(across) - across_extent < width/2)


def inside(layout, box, sector, fixed):
    if not old.horizontal_ok(box, layout.tangent, layout.radius, layout.bounds, layout.bounds):
        return False
    current = g.prior.region(box, layout.bounds)
    if current != sector or layout.intents[current] == 'clear' or old.box_conflict(box, fixed) is not None:
        return False
    for walkway, intent in layout.intents.items():
        if intent != 'passage':
            continue
        axis = old.bearing(heading(layout, walkway))
        # A footprint can cross the approach strip from a neighboring sector.
        if corridor_crossing(box, axis, .86, .86*layout.radius):
            return False
    if layout.intents[sector] == 'passage':
        radius = np.linalg.norm(box.center[[0,2]])
        return box.category in FURNITURE_AT_EDGE and radius >= .70*layout.radius
    return True


def spatial_options(layout, sector, group):
    nominal = old.RANGE_ORDER[group['range']]
    intent = layout.intents[sector]
    floor = layout.calibration['camera_y_floor_proxy_m']
    category = group['anchor']
    a0, a1 = layout.bounds[sector]
    if intent == 'passage':
        nominal = .85
    shortlist = {}
    for u in g.prior.ANGULAR_CANDIDATES:
        theta = a0 + u * (a1-a0)
        axis = old.bearing(theta)
        shape = old.shape(category, motif=group['motif'])
        if category in g.EDGE or intent == 'passage':
            shape = g.prior.shape_at_edge(shape, theta)
        for fraction in old.RADIAL_FRACTIONS:
            if intent == 'passage' and fraction < .72:
                continue
            for scale in SIZES:
                size = shape * np.array([scale, max(.92,scale), scale])
                center = axis * (layout.radius*fraction)
                center[1] = old.center_height(category, size, floor)
                anchor = old.Box(category, center, size, group['key'])
                if not inside(layout, anchor, sector, layout.fixed):
                    continue
                boxes, indices = [anchor], []
                for index, part in enumerate(group['companions']):
                    for box in g.prior.candidates_for_part(part, anchor, theta, floor, index):
                        if inside(layout, box, sector, layout.fixed + boxes):
                            box.key = f'{group["key"]}_{index}'
                            boxes.append(box)
                            indices.append(index)
                            break
                if any(index not in indices for index, part in enumerate(group['companions'])
                       if part['core'] or part['origin'] == 'model'):
                    continue
                lane = g.access_box(anchor, axis, floor)
                if lane is not None and (any(g.footprint_near(lane, peer) for peer in layout.fixed + boxes[1:])):
                    continue
                # A typical size is preferred. Keep alternatives in distinct radial/azimuth bins.
                preference = g.prior.DEFAULT_BEARING[sector]
                score = abs(nominal-fraction) + .50*abs(preference-u) + .42*(1-scale)
                cell = (min(2, int(3*u)), fraction >= .70)
                if cell not in shortlist or score < shortlist[cell].score:
                    shortlist[cell] = Fit(g.prior.Placement(sector, group, boxes, indices), lane, scale, score)
                break
    return sorted(shortlist.values(), key=lambda entry: entry.score)


def role_proposals(engine, f, visual):
    scene_use = f['scene_use']
    if f['cue_quality'] == 'architectural_only' or semantic.has(scene_use, ARCH_ONLY):
        return [], []
    observed_names = list(engine.observed_counts)
    selected, profiles = {}, []
    for family, (room_names, cue_kinds, words, roles) in ROOMS.items():
        local_cues = [row for row in visual['cues'] if row['kind'] in cue_kinds or semantic.has(row['description'], words)]
        inferred_use = semantic.has(scene_use, room_names)
        generic_use = semantic.normalized(scene_use) in {'unknown', 'furnished', 'indoor', 'room', 'multi use'}
        distinctive = {'cooking','sleeping','washing','exercise','dining','books'}
        from_visual_type = generic_use and any(row['kind'] in (cue_kinds & distinctive)
                                               and semantic.has(row['description'], words) for row in local_cues)
        if not inferred_use and not from_visual_type:
            continue
        phrases = [phrase for phrase in f['visual_basis'] if semantic.has(phrase, words)]
        obs_used = [phrase for phrase in observed_names if semantic.has(phrase, words)]
        if not (local_cues or phrases or obs_used):
            continue
        entry = dict(family=family, use_source='functional_reasoning' if inferred_use else 'localized_visual_cue',
                     visual_ids=[row['id'] for row in local_cues],
                     visual_phrases=phrases, observed_categories=obs_used)
        profiles.append(entry)
        for role in roles:
            selected.setdefault(role, entry)
    return list(selected.items()), profiles


def current_count(engine):
    return Counter(box.category for row in engine.placed for box in row.boxes)


def served(engine, role, count):
    labels = EXISTING.get(role, set())
    if role == 'conversation' and any(row.group['motif']=='conversation' for row in engine.placed):
        return True
    if role == 'reading' and any(row.group['motif'] in {'reading','work'} for row in engine.placed):
        return True
    if role == 'serving' and (any(count[label] for label in ('cabinet','counter','chest_of_drawers')) or
                               any(row.group['activity']=='serving' for row in engine.placed)):
        return True
    return any(count[label] for label in labels) or (
        role in FRONT_UNIQUENESS and any(engine.observed_counts[label] for label in labels))


def candidate_regions(engine, f, role):
    occupancies = Counter(g.prior.region(box,engine.bounds) for row in engine.placed for box in row.boxes)
    ranks = []
    for zone, intent in engine.intents.items():
        if intent == 'clear' or (intent == 'passage' and role not in WALL_ROLES):
            continue
        declared = next((item for item in f['direction_activities'][zone] if item['role']==role), None)
        stated = semantic.has(f['directions'][zone]['use'], semantic.ZONE_USES[role])
        score = (bool(stated or declared), intent!='passage', -occupancies[zone], intent=='furnished')
        ranks.append((score, zone))
    return [zone for _, zone in sorted(ranks, key=lambda row: row[0], reverse=True)]


def choices(engine, f, visual):
    candidates, profiles = role_proposals(engine, f, visual)
    options, requests, blocked, footprints = {}, [], [], {}
    counts = current_count(engine)
    for role, reason in candidates:
        if served(engine, role, counts):
            blocked.append(dict(role=role, reason='already_served_in_hypothesis'))
            continue
        for sector in candidate_regions(engine, f, role):
            proposal = []
            for category, motif, parts, radial in MOTIFS[role]:
                if engine.intents[sector]=='passage' and category not in FURNITURE_AT_EDGE:
                    continue
                # Allow the usual group parser, then enforce passage at footprint level.
                branch = dict(f, directions=dict(f['directions'],
                              **{sector:dict(f['directions'][sector], intent='furnished')}))
                raw = dict(anchor=category, motif=motif, companions=[
                    dict(category=c, relation=r) for c,r in parts], range=radial,
                    reason=f'{role} complements the visible {reason["family"]} context.')
                key = len(options)
                group = p6.content(dict(directions={sector:[raw]}), branch, prefix=f'visual_role_{key:02d}')['sectors'][sector]
                if not group:
                    continue
                poses = spatial_options(engine, sector, group[0])
                if not poses:
                    continue
                options[key] = g.Option(sector, role, [(entry.placement, entry.access) for entry in poses])
                footprints[key] = {tuple(entry.placement.boxes[0].center.tolist()):entry.multiplier for entry in poses}
                proposal.append(key)
            if proposal:
                requests.append(dict(role=role, region=sector, choices=proposal, reason=raw['reason'],
                                     parent_evidence=reason))
                break
        else:
            blocked.append(dict(role=role, reason='no_compatible_spatial_candidate'))
    resolution, reservations = g.select(engine, options, requests)
    installed = {row.group['key']:row for row in engine.placed}
    for row in resolution:
        if row['status']=='placed':
            anchor = installed[row['group']].boxes[0]
            row['nominal_scale'] = footprints[row['option']][tuple(anchor.center.tolist())]
            row['parent_evidence'] = requests[row['request']]['parent_evidence']
            row['region_intent'] = engine.intents[row['region']]
    return dict(profiles=profiles, blocked=blocked, requests=requests, resolution=resolution,
                passage_corridor_width_proxy_m=.86, size_prior_search=list(SIZES),
                access_reservations=len(reservations))
