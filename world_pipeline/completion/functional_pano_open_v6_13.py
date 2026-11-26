"""Ground open-ended activity proposals in local evidence and place them across the panorama."""
from collections import Counter
from dataclasses import replace
import math

from . import functional_pano_global_v6_12 as prior
from . import functional_pano_program_v6_6 as program
from .functional_pano_contracts_v11 import S, arr, obj, wire

layout, old, g = prior.layout, prior.old, prior.g
REGIONS = program.SECTORS
SURFACE_ONLY = {'cushion', 'clothes', 'tv_monitor'}
ARCHITECTURAL = {'door', 'window', 'stairs', 'railing', 'beam', 'column'}
STRUCTURAL = ARCHITECTURAL | {'curtain', 'blinds'}
CATEGORY = dict(enum=list(program.CATEGORIES))
PREFERENCE = obj(dict(region=dict(enum=list(REGIONS)), range=dict(enum=list(program.old.RANGES)),
                      bearing=dict(enum=list(program.PREFERENCES))))
PART = obj(dict(category=CATEGORY, relation=dict(enum=list(program.old.RELATIONS))))
PROPOSAL = obj(dict(activity=S, anchor=CATEGORY, companions=arr(PART), placements=arr(PREFERENCE),
                    cue_ids=arr(S), observed_ids=arr(S), reason=S))
SCHEMA = obj(dict(proposals=arr(PROPOSAL)))

PROMPT = """Infer worthwhile additional configurations in one 360-degree hypothesis from this original local RGB,
CURRENT_VISUAL_CUES, and FROZEN_OBSERVED. Activity is free text. Think of functions this particular scene supports
that might be missing from the unseen continuation. Use any exact label in ALLOWED_CATEGORIES if appropriate.
The whole off-view sweep is available. Look at left, rear and right together. Seek independent useful activities
instead of repeating generic storage, or filling a corridor because it is unseen. Consider sparse scenes too.
For each proposal specify one anchor, any companions essential to this activity, and possible placements ordered
from most to least plausible. Each placement is an alternative for the same group, never another copy. The region
and range are hypotheses, not observations. A proposal may have one placement if that activity belongs to a specific
side. Use range for distance from the camera and bearing for the fraction from the lower to the higher angle of the
sector. Return no coordinates or sizes. Prefer a simple group when the context supports only a simple function.
Anchor and companions are distinct unseen physical instances. Use on_top for items needing a support, such as
a TV, cushion or folded clothes, and above only for a plausible wall or ceiling mount. The program fits the group.
Cite original cue IDs or original observed object IDs and explain what they support and why these distinct objects
are useful. Do not cite generated groups as evidence. Their summaries are for avoiding duplication only.
Do not copy visible objects or carry through-door, outdoor, or other-level objects into the camera area.
The geometry and room extent behind the camera are unknown. Leave specific clear routes free. There is no target
count. If the image and O support no addition, return an empty list. Return JSON matching the requested schema."""


def evidence_bank(engine):
    cues = {row['id']: row for row in engine.current_visual['cues']}
    remote = set(engine.topo['remote_object_ids'])
    observed = {box.key: box.category for box in engine.fixed[:engine.prior_fixed] if box.key not in remote}
    return cues, observed


def packet(engine, camera_context):
    cues, observed = evidence_bank(engine)
    return dict(FROZEN_OBSERVED=camera_context, CURRENT_OBSERVED_IDS=list(observed),
                CURRENT_VISUAL_CUES=list(cues.values()), FUNCTIONAL_HYPOTHESIS=engine.room,
                TOPOLOGY=engine.topo, ANGULAR_REGIONS_DEG=engine.bounds, ALLOWED_CATEGORIES=list(program.CATEGORIES),
                EXISTING_INFERRED_GROUPS=[dict(activity=row.group['activity'], region=row.sector,
                                               categories=[box.category for box in row.boxes])
                                          for row in engine.placed])


def admits_structure(category, visual, observed):
    aliases = {'door': ('door', 'doorway', 'entrance', 'archway'), 'stairs': ('stairs', 'staircase'),
               'column': ('column', 'pillar'), 'railing': ('railing', 'balustrade')}
    return category in observed or any(prior.words.has(cue['description'], aliases.get(category, (category,)))
                                       for cue in visual)


def validate(raw, engine):
    wire(raw, obj(dict(proposals=arr(dict(type='object')))))
    cues, observed = evidence_bank(engine)
    accepted, rejected, seen = [], [], set()
    for index, row in enumerate(raw['proposals']):
        try:
            wire(row, PROPOSAL)
            cue_ids = list(dict.fromkeys(row['cue_ids']))
            object_ids = list(dict.fromkeys(row['observed_ids']))
            if set(cue_ids) - cues.keys() or set(object_ids) - observed.keys():
                raise ValueError('evidence_reference_missing_or_outside_camera_area')
            if not cue_ids and not object_ids:
                raise ValueError('missing_original_evidence')
            visual = [cues[key] for key in cue_ids]
            labels = [observed[key] for key in object_ids]
            use_support = any(cue['kind'] not in layout.topology.SHELL for cue in visual) or any(
                name in program.CATEGORIES and name not in STRUCTURAL for name in labels)
            category = row['anchor']
            if not use_support and category not in STRUCTURAL:
                raise ValueError('original_references_describe_only_architecture')
            if category in SURFACE_ONLY:
                raise ValueError('anchor_needs_an_explicit_support')
            parts = row['companions']
            if any(part['category'] in SURFACE_ONLY and part['relation'] != 'on_top' for part in parts):
                raise ValueError('companion_needs_an_explicit_support')
            categories = {category, *(part['category'] for part in parts)}
            if any(layout.nonlocal_category(engine, label) for label in categories):
                raise ValueError('category_supported_only_by_remote_context')
            if any(not admits_structure(label, visual, labels) for label in categories & ARCHITECTURAL):
                raise ValueError('architectural_category_missing_specific_evidence')
            placements = list({(item['region'], item['range'], item['bearing']): item
                               for item in row['placements']}.values())
            if not placements:
                raise ValueError('missing_candidate_location')
            activity = ' '.join(row['activity'].split())
            signature = (prior.words.normalized(activity), category,
                         tuple(sorted((part['category'], part['relation']) for part in parts)))
            if signature in seen:
                raise ValueError('duplicate_hypothesis_use_alternate_placements')
        except ValueError as exc:
            rejected.append(dict(index=index, reason=str(exc)))
            continue
        seen.add(signature)
        accepted.append(dict(row, activity=activity, cue_ids=cue_ids, observed_ids=object_ids,
                             placements=placements, key=f'global_open_{index:02d}'))
    return dict(accepted=accepted, rejected=rejected)


def route_evidence(engine):
    cues, _ = evidence_bank(engine)
    anchors = {box.key: box for box in engine.fixed[:engine.prior_fixed] if box.category in {'door', 'stairs'}}
    result = []
    for opening in engine.topo['front_apertures']:
        cue = cues[opening['id']]
        text = cue['description']
        if cue['kind'] not in {'opening', 'stairs', 'walkway'}:
            continue
        if prior.words.has(text, ('window frame', 'glass partition', 'skylight', 'glazing')):
            continue
        if cue['kind'] != 'stairs' and not prior.words.has(
                text, ('door', 'doors', 'doorway', 'entrance', 'exit', 'archway', 'stairs', 'staircase', 'walkway', 'passage')):
            continue
        lo, hi = opening['front_bearings_deg']
        distances = [math.hypot(*anchors[key].center[[0, 2]]) for key in cue['overlaps_observed_2d'] if key in anchors]
        result.append(dict(id=cue['id'], bearings_deg=[lo, hi], bearing_deg=(lo+hi)/2,
                           reach_m=float(min(engine.radius, min(distances)+.50)) if distances else None))
    return result


def azimuth_gap(a, b):
    return abs((a-b+180) % 360-180)


class Layout(layout.Layout):
    """Only protect routes near a visible opening with a compatible bearing."""

    def __init__(self, observed, f, plan, hfov, dims, visual, topo):
        super().__init__(observed, f, plan, hfov, dims, visual, topo)
        self.openings = route_evidence(self)
        self.regional_policy = {}
        for region, (lo, hi) in self.bounds.items():
            support = [row['id'] for row in self.openings
                       if azimuth_gap((lo+hi)/2, row['bearing_deg']) <=
                       (hi-lo + row['bearings_deg'][1]-row['bearings_deg'][0])/2 + 9.]
            intent = self.intents[region]
            # Protect only the opening approach. Unknown off-view space retains alternative poses.
            if intent == 'passage':
                self.intents[region] = 'uncertain'
            mode = 'blocked' if intent == 'clear' else self.intents[region]
            self.regional_policy[region] = dict(mode=mode, prior_intent=intent, reason=f['directions'][region]['reason'],
                                                route_support_ids=support)
        self.transit = [(old.bearing(row['bearing_deg']), .86, row['reach_m'])
                        for row in self.openings if row['reach_m'] is not None]

    def eligible(self, box, fixed):
        return layout.Layout.eligible(self, box, fixed) and not any(prior.intersects(box, peer) for peer in fixed)


def fallback_requests(engine, profiles):
    return [(name, evidence, prior.candidates_for_role(engine, name, evidence))
            for name, evidence in prior.uncovered_roles(engine, profiles).items()]


def open_requests(engine, proposals):
    requests = []
    private = not prior.words.has(engine.room['scene_use'], layout.PUBLIC)
    already_inferred = {box.category for row in engine.placed for box in row.boxes}
    for proposal in proposals:
        options = []
        for order, preferred in enumerate(proposal['placements']):
            region = preferred['region']
            policy = engine.regional_policy[region]
            if policy['mode'] == 'blocked':
                continue
            category = proposal['anchor']
            # Existing observed fixtures and early groups satisfy a singleton in ordinary private rooms.
            if private and category in layout.FIXTURES and (
                    engine.served_fixtures[category] or category in already_inferred):
                continue
            group = dict(key=proposal['key'], anchor=category, motif='single', companions=[
                dict(part, origin='grounded_activity_companion', core=True) for part in proposal['companions']],
                range=preferred['range'], bearing=preferred['bearing'], activity=proposal['activity'],
                reason=proposal['reason'])
            offset = min(.18, .055 * order) + (.06 if policy['mode']=='uncertain' else 0.)
            poses = layout.placement_options(engine, region, group, offset)
            for pose in poses:
                anchor = pose.placement.boxes[0]
                if any(peer.category == anchor.category and abs(peer.center[1]-anchor.center[1]) < .85
                       and prior.footprint_gap(anchor, peer) < .68 for peer in engine.fixed):
                    continue
                # An unscaled opening provides only a short angular preference, not a wall or a hard route.
                angle = old.angle_of(anchor.center)
                near_opening = any(row['id'] in policy['route_support_ids'] and row['reach_m'] is None
                                   and azimuth_gap(angle, row['bearing_deg']) < 19 for row in engine.openings)
                options.append(replace(pose, cost=pose.cost + (.16 if near_opening else 0.)))
        requests.append((proposal['key'], proposal, sorted(options, key=lambda pose: pose.cost)))
    return requests


def compatible(name, pose, picks):
    for other, chosen in picks:
        if name in prior.ROLES and other in prior.ROLES:
            if not prior.compatible(name, pose, [(other, chosen)]):
                return False
            continue
        if not prior.opposite_clearance(pose, chosen.placement.boxes) or not prior.opposite_clearance(
                chosen, pose.placement.boxes):
            return False
        anchor, peer = pose.placement.boxes[0], chosen.placement.boxes[0]
        if anchor.category == peer.category and (anchor.category in layout.FIXTURES or
                                                prior.footprint_gap(anchor, peer) < .95):
            return False
    return True


def open_value(engine, pose, evidence, occupancy, inventory):
    region = pose.placement.sector
    boxes = pose.placement.boxes
    used = occupancy[region]
    area = math.radians(engine.bounds[region][1]-engine.bounds[region][0])*engine.radius**2/2
    share = sum(box.size[0]*box.size[2] for box in boxes)/area
    repeat = min(.42, .115*inventory[boxes[0].category])
    grounded = .10 if evidence['cue_ids'] and evidence['observed_ids'] else .04
    return .41 + grounded + .31/(1+used) - (pose.cost + repeat + .06*used + .48*share)


def choose(engine, geometry, requests):
    frontier = [(0., [], prior.hidden_count(engine), Counter(box.category for box in engine.fixed))]
    for name, evidence, options in requests:
        pool = list(frontier)
        for score, picks, counts, labels in frontier:
            for pose in options:
                gain = (prior.marginal_value(geometry, name, evidence, pose, counts, labels) if name in prior.ROLES
                        else open_value(engine, pose, evidence, counts, labels))
                if gain <= 0 or not compatible(name, pose, picks):
                    continue
                boxes = pose.placement.boxes
                pool.append((score+gain, picks+[(name, pose)],
                             counts+Counter(g.prior.region(box, engine.bounds) for box in boxes),
                             labels+Counter(box.category for box in boxes)))
        frontier = sorted(pool, key=lambda row: row[0], reverse=True)[:prior.BEAM_WIDTH]
    return dict(frontier[0][1])


def complete(engine, proposals):
    profiles = prior.evidence_profiles(engine)
    # Keep the legacy semantic priors in the same competition as the image-conditioned requests.
    geometry = prior.Geometry(engine, engine.regional_policy)
    geometry.transit = engine.transit
    geometry.intents = engine.intents
    geometry.policy = engine.regional_policy
    requests = open_requests(engine, proposals['accepted']) + fallback_requests(geometry, profiles)
    before = dict(prior.hidden_count(engine))
    picks = choose(engine, geometry, requests)
    resolution = []
    for index, (name, evidence, options) in enumerate(requests):
        role = name if name in prior.ROLES else evidence['activity']
        source = 'fixed_prior' if name in prior.ROLES else 'local_rgb_activity_proposal'
        pose = picks.get(name)
        outcome = dict(role=role, source=source, evidence=evidence, feasible_by_region=dict(
            Counter(item.placement.sector for item in options)),
            status='no_joint_improvement' if options else 'no_compatible_pose')
        if pose is not None:
            row = pose.placement
            engine.placed.append(row)
            engine.fixed.extend(row.boxes)
            engine.proposed[row.sector] += 1
            if pose.access is not None:
                engine.reservations.append(pose.access)
            outcome.update(status='placed', region=row.sector, group=row.group['key'], option=index,
                           categories=[box.category for box in row.boxes], scale=pose.scale)
        resolution.append(outcome)
    return dict(profiles=profiles, region_policy=engine.regional_policy, opening_evidence=engine.openings,
                before=before, after=dict(prior.hidden_count(engine)), resolution=resolution)
