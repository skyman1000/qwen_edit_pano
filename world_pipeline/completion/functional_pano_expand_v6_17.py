"""Explore additional image-conditioned groups and object details around the full circle."""
from collections import Counter
from itertools import product
import math

import numpy as np

from . import functional_pano_fusion_v6_15 as fusion
from .functional_pano_contracts_v11 import S, arr, obj, wire

open13, plan14 = fusion.layout13, fusion.plan14
prior, layout, old, g = fusion.prior, plan14.layout, plan14.old, plan14.g
DETAIL = obj(dict(host=S, category=open13.CATEGORY, evidence_ids=arr(S), reason=S))
SCHEMA = obj(dict(groups=arr(plan14.GROUP), details=arr(DETAIL)))
ENVELOPE = obj(dict(groups=arr(dict(type='object')), details=arr(dict(type='object'))))
BEAM_WIDTH = 24

PROMPT = """Expand ONE plausible 360-degree object state in the requested region, from the original local RGB
and the read-only source evidence. You are free to name the activities and propose the actual objects that
make this particular scene plausible and rich. Explore several independent possibilities when the evidence
and usable space support them. Think of distinct furniture arrangements and details that would naturally
belong here. An empty region by itself does not imply a passage or a wall. Leave a genuinely constrained
approach or stairs unobstructed. Evidence can support an inferred use without directly showing unseen objects.

EXISTING_GROUPS describes a candidate layout for checking duplication and available hosts. An inferred group
only provides a placement host or occupancy, never first-hand visual evidence. Return either a new group
or a small item on an eligible host named in AVAILABLE_TOPS. A coherent table-and-chairs group can include
several actual chairs with different places to sit. Extra furniture that merely restates the existing scene
adds little. Seek extra uses, useful accessories, and distinct instances that fit. When evidence is sparse
you may return empty arrays. There is no mandatory object count or preset activity list.

Use exact category labels. Each new group must have a placement in the requested region. Its other placements
are alternatives within that same region. Companion host 0 is the anchor, host 1 is the first companion, etc.
A companion refers only to an earlier member. Mark only indispensable companions essential, and use on_top
for tabletop objects. For groups and details cite actual IDs in LOCAL_EVIDENCE, and explain the complement
to the known scene. A detail must use a listed category for its host. Return JSON following the schema."""


def top_positions(host, category):
    if category == 'cushion' and host.category in g.prior.SEATS:
        size = g.prior.top_size(category)
        center = host.center + np.array([0., (host.size[1]+size[1])/2, 0.])
        if g.prior.fits_top(host, category):
            yield old.Box(category, center, size)
        return
    yield from g.prior.top_positions(host, category)


def existing_hosts(engine):
    hosts = {}
    for row in engine.placed:
        for host in row.boxes:
            options = [category for category in sorted(old.SMALL_ITEMS)
                       if next(top_positions(host, category), None) is not None]
            if options:
                hosts[host.key] = (row, host, options)
    return hosts


def packet(engine, camera_context, region):
    base = plan14.packet(engine, camera_context)
    base.update(REGION=region,
        EXISTING_GROUPS=[dict(activity=row.group['activity'], sector=row.sector,
            objects=[dict(category=b.category, center_xz_m=b.center[[0,2]].round(2).tolist(),
                          size_xz_m=b.size[[0,2]].round(2).tolist()) for b in row.boxes])
            for row in engine.placed],
        AVAILABLE_TOPS=[dict(id=key, category=host.category, group=row.group['activity'], categories=options)
                        for key,(row,host,options) in existing_hosts(engine).items()
                        if g.prior.region(host,engine.bounds)==region])
    return base


def validate(raw, engine, region):
    wire(raw, ENVELOPE)
    regions = {side:dict(intent='uncertain', reason='Candidate positions are inferred.', groups=[])
               for side in plan14.REGIONS}
    rejected = []
    for row in raw['groups']:
        if not isinstance(row.get('placements'), list):
            rejected.append(dict(region=region, reason='Missing proposed placements'))
            continue
        local = [p for p in row['placements'] if isinstance(p,dict) and p.get('region')==region]
        if not local:
            rejected.append(dict(region=region, reason='No proposed placement in the requested region'))
            continue
        regions[region]['groups'].append(dict(row, placements=local))
    parsed = plan14.validate(dict(regions=regions), engine)
    for item in parsed['accepted']:
        item['key'] = item['key'].replace('global_open_', 'global_expand_', 1)
        item['source'] = 'regional_rgb_proposal'
    cues, observed = open13.evidence_bank(engine)
    hosts = existing_hosts(engine)
    details = []
    for row in raw['details']:
        try:
            wire(row, DETAIL)
            if row['host'] not in hosts:
                raise ValueError('No eligible placed host')
            _, host, options = hosts[row['host']]
            if row['category'] not in options or g.prior.region(host,engine.bounds)!=region:
                raise ValueError('Invalid local host or unsupported item')
            refs = list(dict.fromkeys(row['evidence_ids']))
            if not any(key in cues or key in observed for key in refs):
                raise ValueError('Missing local image or observation evidence')
            if layout.nonlocal_category(engine,row['category']):
                raise ValueError('Only remote context supports this category')
        except ValueError as error:
            rejected.append(dict(region=region, detail=row.get('host'), reason=str(error)))
            continue
        details.append(dict(row, cue_ids=[key for key in refs if key in cues],
                            observed_ids=[key for key in refs if key in observed]))
    return dict(groups=parsed['accepted'], details=details, rejected=parsed['rejected']+rejected)


def alternate_placements(proposal):
    """Explore the named directions thoroughly while retaining the model's first choice."""
    original = proposal['placements']
    variants = {(p['region'], p['range'], p['bearing']):p for p in original}
    for region in dict.fromkeys(p['region'] for p in original):
        outer = proposal['anchor'] in g.EDGE
        for radial,bearing in product(('outer',) if outer else ('middle','inner','outer'), open13.program.PREFERENCES):
            variants.setdefault((region,radial,bearing),dict(region=region,range=radial,bearing=bearing))
    return list(variants.values())


def duplicate(pose, occupied):
    boxes = pose.placement.boxes
    anchor = boxes[0]
    nearby_anchor = any(fusion.same_role(anchor.category, peer.category)
                        and abs(anchor.center[1]-peer.center[1])<.85
                        and prior.footprint_gap(anchor,peer)<.72 for peer in occupied)
    if not nearby_anchor:
        return False
    return all(any(fusion.same_role(part.category, peer.category)
                   and abs(part.center[1]-peer.center[1])<.75
                   and prior.footprint_gap(part,peer)<.8 for peer in occupied) for part in boxes[1:])


def candidates(engine, proposals, assessments):
    # Preserve positive route evidence and the independently checked off-view limits.
    rows = [dict(p, placements=alternate_placements(p)) for p in proposals]
    plan = fusion.regional_plan(engine, dict(accepted=rows, assessments=assessments))
    return plan14.requests(engine, plan)


def choose(engine, requests):
    occupied = [box for box in engine.fixed if box.key not in engine.topo['remote_object_ids']]
    stairs = fusion.remaining_stair_support(engine,occupied)
    labels = Counter(box.category for box in occupied)
    frontier = [(0., [], labels)]
    for key, proposal, options in requests:
        # Keep the best pose in each part of a region. Variants with the same geometry do not fill the beam.
        unique = {}
        for pose in sorted(options,key=lambda x:(-len(x.placement.boxes),x.cost)):
            anchor = pose.placement.boxes[0]
            slot = (pose.placement.sector, *np.round(anchor.center[[0,2]]/.30).astype(int))
            if slot not in unique and not duplicate(pose,occupied):
                if not (anchor.category in layout.FIXTURES and
                        any(peer.category==anchor.category for peer in occupied) and
                        not prior.words.has(engine.room['scene_use'],layout.PUBLIC)):
                    unique[slot] = pose
        pool = list(frontier)
        for score,picks,inventory in frontier:
            other_boxes = [box for _,choice in picks for box in choice.placement.boxes]
            used_stairs = sum(box.category=='stairs' for box in other_boxes)
            for pose in unique.values():
                if (fusion.stair_count(pose)+used_stairs>stairs or duplicate(pose,other_boxes)
                        or not open13.compatible(key,pose,picks)):
                    continue
                boxes = pose.placement.boxes
                anchor = boxes[0]
                new_labels = {box.category for box in boxes if not inventory[box.category]}
                footprint = sum(box.size[0]*box.size[2] for box in boxes)
                gain = (.50 + .20*math.log1p(len(boxes)) + .08*min(len(new_labels),3)
                        - pose.cost - .07*min(inventory[anchor.category],5) - .10*footprint)
                if gain > 0:
                    pool.append((score+gain,picks+[(key,pose)],
                                 inventory+Counter(box.category for box in boxes)))
        frontier = sorted(pool,key=lambda row:row[0],reverse=True)[:BEAM_WIDTH]
    return dict(frontier[0][1])


def attach(engine, details):
    host_bank = existing_hosts(engine)
    added, rejected = [], []
    for item in details:
        row, host, _ = host_bank[item['host']]
        # Duplicate requests for the same category on one particular surface are one accessory.
        if any(row.group['companions'][index]['relation']=='on_top' and
               row.group['companions'][index].get('support_key',row.boxes[0].key)==host.key and
               box.category==item['category'] for index,box in zip(row.indices,row.boxes[1:])):
            rejected.append(dict(host=host.key, category=item['category'], reason='surface_already_served'))
            continue
        box = next((box for box in top_positions(host,item['category']) if engine.eligible(box,engine.fixed)
                    and g.available([box],None,engine.fixed,engine.reservations)), None)
        if box is None:
            rejected.append(dict(host=host.key, category=item['category'], reason='no_feasible_surface_pose'))
            continue
        index = len(row.group['companions'])
        box.key = f'{row.group["key"]}_{index}'
        row.group['companions'].append(dict(category=item['category'], relation='on_top',
            origin='open_rgb_surface_detail', support_key=host.key, core=False))
        row.indices.append(index)
        row.boxes.append(box)
        engine.fixed.append(box)
        added.append(dict(item,child_key=box.key,group=row.group['key']))
    return added,rejected


def recover_details(engine, original):
    by_key = {row['key']:row for row in original['accepted']}
    hosts = existing_hosts(engine)
    details = []
    for group in engine.placed:
        proposal = by_key.get(group.group['key'])
        if proposal is None:
            continue
        resolved = {0: group.boxes[0]}
        resolved.update({index+1:box for index,box in zip(group.indices,group.boxes[1:])})
        for index,part in enumerate(proposal['companions'],1):
            host = resolved.get(part['host'])
            if (index in resolved or part['relation']!='on_top' or host is None or
                    host.key not in hosts or part['category'] not in hosts[host.key][2]):
                continue
            details.append(dict(host=host.key,category=part['category'],cue_ids=proposal['cue_ids'],
                                observed_ids=proposal['observed_ids'], reason=proposal['reason'],
                                source='reconsidered_initial_detail'))
    return details


def complete(engine, original, completed, expansions):
    already_placed = {row.get('group') for row in completed['resolution'] if row['status']=='placed'}
    recover = [dict(proposal, source='reconsidered_initial_proposal') for proposal in original['accepted']
               if proposal['key'] not in already_placed]
    proposed = recover + [group for answer in expansions.values() for group in answer['groups']]
    assessments = completed['assessments']
    rows = candidates(engine,proposed,assessments)
    picks = choose(engine,rows)
    results = []
    for key,proposal,options in rows:
        pose = picks.get(key)
        entry = dict(group=key,activity=proposal['activity'],source=proposal['source'],
                     evidence=dict(cue_ids=proposal['cue_ids'],observed_ids=proposal['observed_ids']),
                     feasible_poses=len(options), status='not_selected')
        if pose is not None:
            group = pose.placement
            engine.placed.append(group)
            engine.fixed.extend(group.boxes)
            engine.proposed[group.sector]+=1
            if pose.access is not None:
                engine.reservations.append(pose.access)
            entry.update(status='placed', region=group.sector, categories=[box.category for box in group.boxes])
        results.append(entry)
    details = [item for answer in expansions.values() for item in answer['details']]
    added,rejected = attach(engine,details+recover_details(engine,original))
    return dict(groups=results, details=added, rejected_details=rejected)


def provenance(state, engine, result):
    ids = {box.key:f'hidden_{i:03}' for i,box in enumerate(box for group in engine.placed for box in group.boxes)}
    groups = {row['group']:row for row in result['groups'] if row['status']=='placed'}
    details = {ids[row['child_key']]:row for row in result['details']}
    objects = {row['track_id']:row for row in state['objects']}
    for row in state['functional_compositions']:
        proposal = groups.get(row['key'])
        if proposal:
            for member in row['members']:
                objects[member['ref']]['completion_evidence'].update(
                    expansion_source=proposal['source'], original_cue_ids=proposal['evidence']['cue_ids'],
                    original_observed_ids=proposal['evidence']['observed_ids'])
    for key,detail in details.items():
        objects[key]['completion_evidence'].update(
            expansion_source=detail.get('source','regional_rgb_surface_detail'), original_cue_ids=detail['cue_ids'],
            original_observed_ids=detail['observed_ids'], expansion_reason=detail['reason'])
