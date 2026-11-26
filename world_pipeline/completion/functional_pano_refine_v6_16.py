"""Improve clearance between already selected object groups in the camera frame."""
from dataclasses import replace
from itertools import combinations
import math

import numpy as np

from . import functional_pano_open_v6_13 as pano

g, old = pano.g, pano.old
CLEARANCE = .40
MAX_SHIFT = .48
STEPS = (.24, .12, .06)
MOUNTED = pano.STRUCTURAL | pano.program.BOUNDARY | {'towel'}


def standing_footprint(box, floor):
    """Keep footprints intersecting the low standing band of the current level."""
    return (box.center[1]-box.half[1] < floor+.30 and box.center[1]+box.half[1] > floor+.45
            and box.size[0]*box.size[2] > .07)


def lane_owners(engine):
    members = {box.key: group.group['key'] for group in engine.placed for box in group.boxes}
    by_key = {f'{key}_access': group for key, group in members.items()}
    if len(by_key) == 0:
        return [None] * len(engine.reservations)
    floor = engine.calibration['camera_y_floor_proxy_m']
    generated = []
    for box in engine.fixed:
        if box.key in members:
            lane = g.access_box(box, old.bearing(old.angle_of(box.center)), floor)
            if lane is not None:
                generated.append((lane, members[box.key]))
    result = []
    for lane in engine.reservations:
        owner = by_key.get(lane.key)
        if owner is None:
            matches = {key for assumed, key in generated if np.allclose(assumed.center,lane.center,atol=1e-8)
                       and np.allclose(assumed.size,lane.size,atol=1e-8)}
            if len(matches) == 1:
                owner = next(iter(matches))
        result.append(owner)
    return result


def clearance_links(engine):
    floor = engine.calibration['camera_y_floor_proxy_m']
    owners = {box.key: i for i, group in enumerate(engine.placed) for box in group.boxes}
    remote = set(engine.topo['remote_object_ids'])
    boxes = [box for box in engine.fixed if box.key not in remote and standing_footprint(box, floor)]
    links = []
    for a, b in combinations(boxes,2):
        owner_a, owner_b = owners.get(a.key), owners.get(b.key)
        if owner_a == owner_b or (a.size[1]+b.size[1])/2-abs(a.center[1]-b.center[1]) < .15:
            continue
        distance = pano.prior.footprint_gap(a,b)
        if distance <= CLEARANCE + 2*MAX_SHIFT:
            links.append((a, b, owner_a, owner_b))
    return links


def clearance_stats(links):
    gaps = [pano.prior.footprint_gap(a,b) for a,b,_,_ in links]
    return dict(close_pair_count=sum(d<CLEARANCE for d in gaps),
                squared_clearance_shortfall_m2=float(sum(max(0., CLEARANCE-d)**2 for d in gaps)))


def translate(box, delta):
    return replace(box, center=box.center+delta)


def directions(group):
    axis = old.bearing(old.angle_of(group.boxes[0].center))
    sideways = np.array([axis[2], 0., -axis[0]])
    return (axis, -axis, sideways, -sideways,
            *((a*axis+b*sideways)/math.sqrt(2) for a,b in ((1,1), (1,-1), (-1,1), (-1,-1))))


def feasible(engine, moved, origin_regions, outsiders, own_lanes, other_lanes):
    for box in moved:
        if g.prior.region(box, engine.bounds) != origin_regions[box.key] or not engine.eligible(box, outsiders):
            return False
        if any(g.footprint_near(box, lane) for lane in other_lanes):
            return False
    return not any(g.footprint_near(lane, peer) for lane in own_lanes for peer in outsiders)


def protected_groups(engine, lane_bindings):
    owners = {box.key: group.group['key'] for group in engine.placed for box in group.boxes}
    names = set()
    for group in engine.placed:
        key = group.group['key']
        if group.boxes[0].category in MOUNTED or any(row.category in pano.ARCHITECTURAL for row in group.boxes):
            names.add(key)
        for i in group.indices:
            part = group.group['companions'][i]
            host = part.get('support_key', part.get('parent_key', group.boxes[0].key))
            if host not in owners or owners[host] != key:
                names.add(key)
                if host in owners:
                    names.add(owners[host])
    # A legacy reservation without an owner stays in its original position. Keep its possible host fixed.
    for lane, owner in zip(engine.reservations, lane_bindings):
        if owner is not None:
            continue
        for group in engine.placed:
            if any(pano.prior.footprint_gap(lane,box) < .05 for box in group.boxes):
                names.add(group.group['key'])
    return names


def refine(engine):
    """Find small XZ translations. Each accepted move clears constraints and reduces shortfall."""
    links = clearance_links(engine)
    before = clearance_stats(links)
    bindings = lane_owners(engine)
    protected = protected_groups(engine, bindings)
    baseline = [group.boxes[0].center.copy() for group in engine.placed]
    offsets = [np.zeros(3) for _ in engine.placed]
    regions = {box.key:g.prior.region(box,engine.bounds) for group in engine.placed for box in group.boxes}
    for step in STEPS:
        for i, group in enumerate(engine.placed):
            key = group.group['key']
            if key in protected:
                continue
            local = [(a,b) if owner_a==i else (b,a) for a,b,owner_a,owner_b in links if i in (owner_a,owner_b)]
            if not local or not any(pano.prior.footprint_gap(a,b)<CLEARANCE for a,b in local):
                continue
            own_keys = {box.key for box in group.boxes}
            outsiders = [box for box in engine.fixed if box.key not in own_keys]
            lane_ids = [index for index, owner in enumerate(bindings) if owner==key]
            other_lanes = [lane for lane, owner in zip(engine.reservations,bindings) if owner!=key]

            def loss(delta):
                shortfall = sum(max(0., CLEARANCE-pano.prior.footprint_gap(translate(a,delta),b))**2 for a,b in local)
                offset = offsets[i]+delta
                return shortfall, shortfall+.09*float(offset@offset)

            shortage, current = loss(np.zeros(3))
            best = None
            for direction in directions(group):
                delta = direction*step
                if np.linalg.norm(offsets[i]+delta) > MAX_SHIFT+1e-9:
                    continue
                trial_shortage, trial = loss(delta)
                if trial_shortage >= shortage-1e-7 or trial >= current-1e-6:
                    continue
                moved = [translate(box,delta) for box in group.boxes]
                lanes = [translate(engine.reservations[j],delta) for j in lane_ids]
                if feasible(engine,moved,regions,outsiders,lanes,other_lanes):
                    best, current = delta, trial
            if best is None:
                continue
            offsets[i] += best
            for box in group.boxes:
                box.center += best
            for j in lane_ids:
                engine.reservations[j].center += best
    moved = [dict(group=group.group['key'], from_xz_m=baseline[i][[0,2]].tolist(),
                  to_xz_m=group.boxes[0].center[[0,2]].tolist())
             for i,group in enumerate(engine.placed) if np.linalg.norm(offsets[i])>1e-7]
    return dict(method='group_translation_clearance', status='refined' if moved else 'baseline_retained',
                clearance_proxy_m=CLEARANCE, maximum_shift_m=MAX_SHIFT, before=before,
                after=clearance_stats(links), moved_groups=moved)
