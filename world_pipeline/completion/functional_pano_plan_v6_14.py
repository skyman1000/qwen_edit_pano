"""Plan open image-conditioned functions first, then realize their object relationships."""
from collections import Counter
from copy import deepcopy
import math

import numpy as np

from . import functional_pano_open_v6_13 as prior
from .functional_pano_contracts_v11 import S, arr, obj, wire

layout, old, g = prior.layout, prior.old, prior.g
REGIONS = prior.REGIONS
PART = obj(dict(category=prior.CATEGORY, relation=dict(enum=list(prior.program.old.RELATIONS)),
                host=dict(type='integer', minimum=0), essential=dict(type='boolean')))
GROUP = obj(dict(activity=S, anchor=prior.CATEGORY, companions=arr(PART), placements=arr(prior.PREFERENCE),
                 evidence_ids=arr(S), reason=S))
GROUP_ENVELOPE = obj(dict(GROUP['properties'], companions=arr(dict(type='object'))))
ZONE = obj(dict(intent=dict(enum=['compatible_use', 'circulation', 'uncertain']), reason=S, groups=arr(GROUP)))
SCHEMA = obj(dict(regions=obj({region: ZONE for region in REGIONS})))

PROMPT = """Build the first object plan for ONE plausible 360-degree state from the original partial RGB and
read-only observations. The empty off-camera sectors are still unexplored. Reason about the visible scene's use,
what other activities would naturally coexist with it, and the actual objects that would serve those activities.
Look beyond the photograph's immediate foreground. Consider the right, rear and left as different opportunities.

For EACH region state what could use that space, or a specific reason for keeping its space open. Unseen alone
does not imply empty or circulation. compatible_use must have at least one concrete group. Use circulation or
uncertain with no groups where that is justified. Consider layers of a plausible layout, including independent
activities and useful objects around their furniture, wherever the observed setting supports them. Activity names
are yours to define. Use the official object labels exactly. No target count. Prefer plausible alternative
activities to repeating the same furnishing everywhere. The room-use interpretation is provisional.

A group has one new anchor and optional companions. Host 0 is the anchor. The first companion is host 1,
the second is host 2, and so on. A companion only references an earlier member. For a reading chair with a side
table and a lamp, the table is beside host 0 and the lamp is on_top of host 1. Mark a part essential only if
the group stops making sense without it. Positions in placements are ranked alternatives for ONE group.
Start with the current region, then optionally list another believable region or a different band.

For grounds use the single evidence_ids list with exact keys from LOCAL_EVIDENCE. Explain why those visible
details suggest the group would belong. Mark unseen functions as inferences. Do not claim unseen locations
or repeat items visible in the source. Keep usable approaches to real openings and stairs clear. A different
level, outdoors, or a room beyond an opening is separate from the camera area. Return the requested JSON."""


def packet(engine, camera_context):
    cues, observed = prior.evidence_bank(engine)
    objects = {row['id']: row for row in camera_context['observed']}
    bank = {key: dict(kind='image_cue', description=cue['description'], scope=cue['scope'],
                      bbox_xyxy_norm=cue['image_xyxy'])
            for key, cue in cues.items()}
    bank.update({key: dict(objects[key], kind='observed_object') for key in observed})
    return dict(LOCAL_EVIDENCE=bank, ROOM_USE_HYPOTHESIS=engine.room['scene_use'],
                ROOM_SCALE_HYPOTHESIS=engine.room['scale'], ANGULAR_REGIONS_DEG=engine.bounds,
                VIEW_CONVENTION='0 front, 90 right, 180 rear, 270 left',
                VISIBLE_OPENINGS=engine.openings, ALLOWED_CATEGORIES=list(prior.program.CATEGORIES))


def validate(raw, engine):
    wire(raw, obj(dict(regions=obj({region: obj(dict(intent=ZONE['properties']['intent'], reason=S,
                                                       groups=arr(dict(type='object')))) for region in REGIONS}))))
    cues, observed = prior.evidence_bank(engine)
    accepted, rejected, seen = [], [], set()
    for region, zone in raw['regions'].items():
        for index, row in enumerate(zone['groups']):
            try:
                wire(row, GROUP_ENVELOPE)
                refs = list(dict.fromkeys(row['evidence_ids']))
                cue_ids = [key for key in refs if key in cues]
                observed_ids = [key for key in refs if key in observed]
                unmatched = [key for key in refs if key not in cues and key not in observed]
                if not cue_ids and not observed_ids:
                    raise ValueError('no_valid_local_evidence_id')
                visual = [cues[key] for key in cue_ids]
                labels = [observed[key] for key in observed_ids]
                use_support = any(cue['kind'] not in layout.topology.SHELL for cue in visual) or any(
                    label in prior.program.CATEGORIES and label not in prior.STRUCTURAL for label in labels)
                if row['anchor'] not in prior.STRUCTURAL and not use_support:
                    raise ValueError('group_requires_a_visible_use_cue_or_observed_content')
                if row['anchor'] in prior.SURFACE_ONLY:
                    raise ValueError('anchor_needs_an_explicit_support')
                parts, ignored_parts = [], []
                host_index = {0: 0}
                for part_index, part in enumerate(row['companions'], 1):
                    try:
                        wire(part, PART)
                        if part['host'] not in host_index:
                            raise ValueError('host_must_reference_a_retained_earlier_member')
                        if part['category'] in prior.SURFACE_ONLY and part['relation'] != 'on_top':
                            raise ValueError('companion_needs_an_explicit_support')
                    except ValueError as error:
                        if part.get('essential') is not False:
                            raise
                        ignored_parts.append(dict(index=part_index, reason=str(error)))
                        continue
                    parts.append(dict(part, host=host_index[part['host']]))
                    host_index[part_index] = len(parts)
                categories = {row['anchor'], *(part['category'] for part in parts)}
                if any(layout.nonlocal_category(engine, label) for label in categories):
                    raise ValueError('category_supported_only_by_remote_context')
                if any(not prior.admits_structure(label, visual, labels) for label in categories & prior.ARCHITECTURAL):
                    raise ValueError('architectural_category_missing_specific_evidence')
                placements = list({(p['region'], p['range'], p['bearing']): p for p in row['placements']}.values())
                if not placements:
                    raise ValueError('missing_candidate_location')
                activity = ' '.join(row['activity'].split())
                signature = (prior.prior.words.normalized(activity), row['anchor'],
                             tuple((part['category'], part['relation'], part['host']) for part in parts))
                if signature in seen:
                    raise ValueError('duplicate_group_use_alternate_placements')
            except ValueError as error:
                rejected.append(dict(region=region, index=index, reason=str(error)))
                continue
            seen.add(signature)
            accepted.append(dict(row, activity=activity, cue_ids=cue_ids, observed_ids=observed_ids, companions=parts,
                                 placements=placements, ignored_ids=unmatched, ignored_parts=ignored_parts, origin_region=region,
                                 key=f'global_open_{region}_{index:02d}'))
    assessments = {region: {k: zone[k] for k in ('intent', 'reason')} for region, zone in raw['regions'].items()}
    return dict(accepted=accepted, rejected=rejected, assessments=assessments)


def adapt_old_proposals(raw):
    """Re-evaluate previously generated proposals offline with the unified evidence and host contract."""
    regions = {key: dict(intent='uncertain', reason='Saved v6.13 proposals lack per-region assessments.', groups=[])
               for key in REGIONS}
    for row in raw.get('proposals', []):
        if not row['placements']:
            continue
        region = row['placements'][0]['region']
        anchor, parts = row['anchor'], []
        for child in row['companions']:
            host = 0
            if child['relation'] == 'on_top':
                categories = [anchor, *(part['category'] for part in parts)]
                host = next((i for i, name in reversed(list(enumerate(categories)))
                             if name in old.SUPPORT_SURFACES - g.prior.SEATS
                             or (child['category']=='cushion' and name in g.prior.SEATS)), 0)
            parts.append(dict(child, host=host, essential=False))
        regions[region]['groups'].append(dict(activity=row['activity'], anchor=anchor, companions=parts,
            placements=row['placements'], evidence_ids=row['cue_ids']+row['observed_ids'], reason=row['reason']))
    return dict(regions=regions)


class Layout(prior.Layout):
    def __init__(self, observed, f, plan, hfov, dimensions, visual, topo):
        super().__init__(observed, f, plan, hfov, dimensions, visual, topo)
        # Earlier functional interpretations about unseen angles are priors.
        # A real door approach still uses the view-derived transit geometry.
        for region, rule in self.regional_policy.items():
            if rule['mode'] == 'blocked':
                rule['mode'] = self.intents[region] = 'uncertain'


def assemble(engine, group, anchor, heading, floor):
    """Instantiate member relations along the model's ordered host graph."""
    members, indices = {0: anchor}, []
    for index, part in enumerate(group['companions']):
        host = members.get(part['host'])
        if host is None:
            choices = ()
        elif part['relation']=='on_top' and part['category']=='cushion' and host.category in g.prior.SEATS:
            size = g.prior.top_size('cushion')
            center = host.center + np.array([0., (host.size[1]+size[1])/2, 0.])
            choices = (old.Box('cushion', center, size),) if g.prior.fits_top(host,'cushion') else ()
        else:
            choices = g.prior.candidates_for_part(part, host, heading, floor, index)
        for child in choices:
            if engine.eligible(child, engine.fixed + list(members.values())):
                child.key = f'{group["key"]}_{index}'
                members[index+1] = child
                indices.append(index)
                break
        else:
            if part['core']:
                return None
    return list(members.values()), indices


def geometric_candidates(engine, region, group, prefer):
    lower, upper = engine.bounds[region]
    category = group['anchor']
    floor = engine.calibration['camera_y_floor_proxy_m']
    perimeter = category in g.EDGE
    desired = engine.reaches[region] * (.97 if perimeter else {'inner': .50, 'middle': .73, 'outer': .93}[group['range']])
    bearing = g.prior.ANGULAR_PREFERENCE[group['bearing']]
    fractions = (.37, .48, .57, .66, .74, .82, .91, .97)
    options = {}
    for u in g.prior.ANGULAR_CANDIDATES:
        heading = lower + u*(upper-lower)
        axis = old.bearing(heading)
        shape = old.shape(category)
        if perimeter:
            shape = g.prior.shape_at_edge(shape, heading)
        for fraction in fractions:
            if perimeter and fraction < .60:
                continue
            distance = fraction*engine.radius
            for scale in (1., .87, .75):
                size = shape*np.array([scale,max(.91,scale),scale])
                center = axis*distance
                center[1] = old.center_height(category,size,floor)
                anchor = old.Box(category, center, size, group['key'])
                if not engine.eligible(anchor, engine.fixed):
                    continue
                result = assemble(engine, group, anchor, heading, floor)
                if result is None:
                    continue
                boxes, indices = result
                access = g.access_box(anchor, axis, floor)
                if not g.available(boxes, access, engine.fixed, engine.reservations) or (
                        access is not None and any(g.footprint_near(access, box) for box in boxes[1:])):
                    continue
                near_opening = any(row['reach_m'] is None and prior.azimuth_gap(heading, row['bearing_deg']) < 19
                                   for row in engine.openings)
                missing = len(group['companions'])-len(indices)
                cost = (abs(distance-desired)/engine.radius + .30*abs(u-bearing) + .45*(1-scale)
                        + .08*missing + prefer + (.16 if near_opening else 0.))
                cell = (min(2, int(3*u)), np.digitize(fraction, (.60, .82)))
                if cell not in options or cost < options[cell].cost:
                    options[cell] = layout.Candidate(g.prior.Placement(region, group, boxes, indices),
                                                     access, float(cost), scale)
    return list(options.values())


def requests(engine, plan):
    rows = []
    private = not prior.prior.words.has(engine.room['scene_use'], layout.PUBLIC)
    for hypothesis in plan['accepted']:
        key, category = hypothesis['key'], hypothesis['anchor']
        parts = [dict(part, core=part['essential'], origin='grounded_activity_companion') for part in hypothesis['companions']]
        for index, part in enumerate(parts):
            if part['relation'] == 'on_top':
                part['support_key'] = key if part['host'] == 0 else f'{key}_{part["host"]-1}'
        options = []
        for rank, pref in enumerate(hypothesis['placements']):
            region = pref['region']
            if plan['assessments'][region]['intent'] == 'circulation' and category not in g.EDGE:
                continue
            if private and category in layout.FIXTURES and engine.served_fixtures[category]:
                continue
            group = dict(key=key, anchor=category, motif='single', companions=parts,
                         range=pref['range'], bearing=pref['bearing'], activity=hypothesis['activity'],
                         reason=hypothesis['reason'])
            offset = min(.17,.05*rank) + (.07 if plan['assessments'][region]['intent']=='uncertain' else 0.)
            options.extend(geometric_candidates(engine, region, group, offset))
        rows.append((key, hypothesis, options))
    return rows


def realize(engine, plan):
    candidates = requests(engine, plan)
    picks = prior.choose(engine, engine, candidates)
    outcomes = []
    for index, (key, proposal, options) in enumerate(candidates):
        pose = picks.get(key)
        resolution = dict(role=proposal['activity'], source='local_rgb_activity_proposal', evidence=proposal,
                          feasible_by_region=dict(Counter(p.placement.sector for p in options)),
                          status='no_joint_improvement' if options else 'no_compatible_pose')
        if pose is not None:
            row = pose.placement
            engine.placed.append(row)
            engine.fixed.extend(row.boxes)
            engine.proposed[row.sector] += 1
            if pose.access is not None:
                engine.reservations.append(pose.access)
            resolution.update(status='placed', region=row.sector, group=key, option=index, scale=pose.scale,
                              categories=[box.category for box in row.boxes])
        outcomes.append(resolution)
    return dict(resolution=outcomes, assessments=plan['assessments'], region_policy=deepcopy(engine.regional_policy),
                opening_evidence=engine.openings)


def annotate_nonroot_relations(engine, audit):
    ids = {box.key: f'hidden_{i:03}' for i, box in enumerate(box for row in engine.placed for box in row.boxes)}
    by_child = {relation['a']: relation for relation in audit['authored_layout_relations']}
    for row in engine.placed:
        for child, index in zip(row.boxes[1:], row.indices):
            part = row.group['companions'][index]
            if part.get('host') and part['relation'] != 'on_top':
                by_child[ids[child.key]]['b'] = ids[f'{row.group["key"]}_{part["host"]-1}']
