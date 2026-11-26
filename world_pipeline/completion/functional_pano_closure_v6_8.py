"""Find unmet functional prerequisites and fit their realizations against the compiled world."""
from . import functional_pano_layout_v6_7 as layout7
from . import functional_pano_program_v6_8 as p
from .functional_pano_world_v6_7 import primary

p7 = p.prior
p6 = p7.prior

# Duplicate use is checked across the world where a typical room activity needs one fixture.
SINGULAR = {'sleeping': {'bed'}, 'bathing': {'bathtub', 'shower'}, 'sanitation': {'toilet'},
            'grooming': {'sink'}, 'exercise': {'gym_equipment'}}
ARCHITECTURE = ('corridor', 'passage', 'threshold', 'hallway', 'sauna', 'stairwell')
BATH = ('bathroom', 'washroom', 'bathing')
CORE_DETAILS = {
    'work': {'lighting'}, 'reading': {'lighting'}, 'sleeping': {'lighting', 'cushion'},
    'preparation': {'appliances'}, 'washing': {'towel'},
}


def primary_plan(raw, f):
    plan = primary(raw, f)
    labels = {'bed'} if p.has(f['scene_use'], ('bedroom', 'sleeping')) else set()
    if p.has(f['scene_use'], BATH) and not p.has(f['scene_use'], ('spa', 'communal', 'public')):
        labels |= {'bathtub', 'shower', 'toilet'}
    # An ordinary bath/bed duplication with the same physical category and no distinct instance evidence
    # gets one realization. Multi-use public scenes retain the model's grouping.
    selected = {}
    for region, groups in plan['sectors'].items():
        retained = []
        for group in groups:
            anchor = group['anchor']
            if anchor in labels and anchor in selected:
                plan['rejected'].append(dict(group=group['key'], kept=selected[anchor], category=anchor,
                                             reason='repeated_ordinary_room_fixture_hypothesis'))
                continue
            retained.append(group)
            if anchor in labels:
                selected[anchor] = group['key']
        plan['sectors'][region] = retained
    return plan


def legacy_layout_f(f):
    # Integer references are derived from the verified phrases for the prior geometry API.
    notes = {key: [dict(role=item['role'], cue_index=f['visual_basis'].index(item['cue']) if item['cue'] else -1,
                        reason=item['reason'])
                   for item in proposals] for key, proposals in f['direction_activities'].items()}
    return dict(f, direction_activities=notes)


def evidence_for(role, f, observed_names):
    return [text for text in dict.fromkeys([*f['visual_basis'], *observed_names]) if p.has(text, p.ROLE_SIGNALS[role])]


def surface_requests(engine, sites, f):
    groups = {row.group['key']: row for row in engine.placed}
    bath_scene = p.has(f['scene_use'], BATH)
    selected = []
    for site in sites:
        group = groups[site['group']].group
        if f['cue_quality'] == 'architectural_only':
            continue
        allowed = set(CORE_DETAILS.get(group['motif'], ()))
        if bath_scene and site['host'] in {'cabinet','counter','chest_of_drawers','table'}:
            allowed.add('towel')
        if 'appliances' in allowed and engine.observed_counts['appliances']:
            allowed.remove('appliances')
        for label in site['allowed_categories']:
            if label in allowed:
                selected.append(dict(site=site['site'], category=label,
                                     reason=f'{label} serves the realized {group["motif"]} function on this support.'))
    # Choose one solution per function in each group, leaving unrelated aesthetic objects out.
    return list({(sites[item['site']]['group'], item['category']): item for item in reversed(selected)}.values())


def decide(engine, f, roles, reserved_towel):
    all_categories = {box.category for row in engine.placed for box in row.boxes}
    observed = list(engine.observed_counts)
    bath_scene = p.has(f['scene_use'], BATH)
    architecture = p.has(f['scene_use'], ARCHITECTURE) or f['cue_quality'] == 'architectural_only'
    requests, rejected = [], []
    for item in roles:
        region, role = item['region'], item['activity']['role']
        zone = f['directions'][region]
        rows = [row for row in engine.placed if row.sector == region]
        explicit = next((claim for claim in f['direction_activities'][region] if claim['role'] == role), None)
        front = evidence_for(role, f, observed)
        regional_use = p.has(zone['use'], p.ZONE_USES[role])
        motif = {row.group['motif'] for row in rows}
        coupled = ((role == 'serving' and 'dining' in motif) or
                   (role == 'drying' and bath_scene and ('washing' in motif or regional_use or
                      p.has(zone['use'], ('grooming', 'washing', 'bathing')))))
        already = SINGULAR.get(role, set()) & (all_categories | set(observed))
        lacks = (zone['intent'] == 'furnished' and bool(front) and
                 (regional_use or explicit is not None or coupled))
        if (not lacks or already or (role in ('grooming', 'bathing', 'sanitation', 'drying') and not bath_scene)
                or (role == 'drying' and reserved_towel)
                or (architecture and role not in {'seating', 'entry'})):
            rejected.append(dict(region=region, role=role, reason='seen_fixture_already_serves_role' if already
                                 else 'insufficient_evidence_for_distinct_use'))
            continue
        # An unoccupied declared area, then a partner role of a realized group, before optional refinements.
        priority = (int(not rows), int(coupled), int(regional_use),
                    int(bool(explicit and explicit['cue'] and explicit['cue'] in front)))
        reason = f'{role} in {region} follows the regional function and compatible front cues: {", ".join(front[:3])}.'
        requests.append((priority, dict(choices=[opt['id'] for opt in item['options']], reason=reason,
                                        region=region, role=role, front_evidence=front)))
    requests.sort(key=lambda row: row[0], reverse=True)
    # Keep the strongest regional hypothesis for one ordinary fixture across the inferred world.
    chosen, used = [], set()
    for _, row in requests:
        role = row['role']
        if role in SINGULAR or role == 'drying':
            if role in used:
                rejected.append(dict(region=row['region'], role=role, reason='stronger_competing_regional_use'))
                continue
            used.add(role)
        chosen.append(row)
    return chosen, rejected


def complete(engine, f):
    options, open_roles, closed = layout7.collect(engine, legacy_layout_f(f))
    sites = engine.site_options()
    choices = surface_requests(engine, sites, f)
    # Realize concrete support needs first. Recheck group geometry against these occupants.
    engine.attach(choices)
    has_towel = any(box.category == 'towel' for row in engine.placed for box in row.boxes)
    requests, unused = decide(engine, f, open_roles, has_towel)
    additions, _ = layout7.select(engine, options, requests)
    return dict(open=open_roles, unavailable=closed, selected=requests, declined=unused,
                resolution=additions, sites=sites, surface_requests=choices)
