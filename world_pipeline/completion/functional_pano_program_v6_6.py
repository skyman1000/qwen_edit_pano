"""Scene affordances, explicit vocabulary normalization, and conditioned detailing."""
from copy import deepcopy

from . import functional_pano_program_v6_5 as old
from .category_bridge import category as official_category, key as label_key, official_labels
from .functional_pano_contracts_v6_4 import LABEL_TO_ID, wire
from .functional_pano_contracts_v11 import S, arr, obj

KIND = 'functional_hierarchical_panorama_v6_6'
SECTORS = old.SECTORS
sector_bounds = old.sector_bounds
CATEGORIES = tuple(LABEL_TO_ID)
ALIASES = {'writing desk': 'desk', 'framed picture': 'picture'}
MOTIFS = dict(old.MOTIFS)
MOTIFS.update(entry=(('cabinet', 'shelving', 'stool', 'chair', 'table', 'chest_of_drawers', 'door'), ()),
              display=(('cabinet', 'shelving', 'table', 'picture', 'plant', 'fireplace', 'board_panel'), ()),
              reading=(('chair', 'sofa', 'seating'), (('table', 'beside'), ('lighting', 'beside'))),
              exercise=(('gym_equipment',), ()), access=(('door', 'window', 'railing', 'stairs'), ()))
MOTIF_ALIASES = {'seating': 'conversation', 'passage': 'access', 'structural_support': 'single',
                 'passage_or_display': 'single'}
BOUNDARY = {'door', 'window', 'picture', 'mirror', 'blinds', 'curtain', 'board_panel'}
PREFERENCES = ('lower_azimuth', 'middle', 'higher_azimuth')

F_ZONE = obj(dict(use=S, intent=dict(enum=['furnished', 'passage', 'clear', 'uncertain']), reason=S))
F_SCHEMA = obj(dict(scene_use=S, visual_basis=arr(S), assumptions=arr(S), scale=old.F_SCHEMA['properties']['scale'],
                    directions=obj({name: F_ZONE for name in SECTORS})))
GROUP = obj(dict(motif=S, anchor=S, range=dict(enum=list(old.RANGES)), companions=arr({}), reason=S,
                 bearing=dict(enum=list(PREFERENCES))), required=['motif', 'anchor', 'range', 'companions', 'reason'])
DIRECTIONS = obj({name: arr(GROUP) for name in SECTORS})
C_SCHEMA = obj(dict(directions=DIRECTIONS, visible_omissions=arr(old.VISIBLE)), required=['directions'])
DETAIL = obj(dict(site=dict(type='integer', minimum=0), category=S, reason=S))
E_SCHEMA = obj(dict(secondary=DIRECTIONS, supported_objects=arr(DETAIL)))

F_PROMPT = '''Infer one surrounding indoor scene from the original partial RGB and estimated O. Infer the activities and
approximate scale, and give a decision for each unknown angular region. Different regions can have different uses.
Passage reserves meaningful walking space and may have a door or wall decoration at its edge. Clear means there
is a specific reason to leave the region empty. Furnished means there is a compatible primary activity. Uncertain
is appropriate where the input gives weak information. An unseen direction is not known empty just because the
image cannot see it. Use original cues in visual_basis and separate hypotheses in assumptions. Do not invent rooms
unrelated to the photographed space. Answer with the requested JSON.'''

C_PROMPT = '''Build the primary layout for ONE 360-degree hypothesis using F and the original image. Per region propose
new physical groups that function together. Identify a specific worthwhile purpose for each group. Retain visible
instances in O and only propose distinct unseen furniture, not a reinterpretation of visible contents as unseen.
Choose the main anchor category and supporting furniture for the function. Use the given motif and category names.
An anchor can have several useful companion roles, e.g. a working seat plus a surface, not repeated props by default.
The precise meters, IDs, collisions and support are program jobs. No size or pose output. range is camera distance.
Within each region bearing lower_azimuth or higher_azimuth biases placement toward one edge of its angular interval.
If the intended use is passage, consider only justified boundary elements, keeping the route clear. For clear use [].
Separate ordinary hypotheses from original evidence. visible_omissions, if used, requires a specific original RGB cue
and its tight normalized box for an eligible physical instance missed in O. Return only JSON.'''

E_PROMPT = '''Inspect the compiled primary groups and the original RGB. They describe a hypothesis, not new visual evidence.
Complete missing compatible functions with small secondary groups where useful; consider an unused intended region,
retained passage edges, secondary storage, seating, lighting and display where the space makes them appropriate.
Use SITE_OPTIONS to select supported_objects with the supplied integer site and a category explicitly allowed there.
Each cited item must contribute a function the current group lacks. Consider task lighting on actual usable surfaces,
a cushion on a suitable bed, or display on a fitting stand. Keep circulation clear. Check REJECTED_CONCEPTS before
proposing related objects. Do not reproduce an observed item or a primary group. In a spare corridor or a historically specific space, prefer few defensible additions
and avoid unrelated decor. There is no object count target. Existing placement is fixed. Return JSON with both fields.'''


def canonical(name):
    normalized = label_key(name)
    mapping, _ = official_labels()
    raw = ALIASES.get(normalized, name) if normalized not in mapping else name
    try:
        return official_category(raw)[0]
    except ValueError:
        return normalized.replace(' ', '_')


def functional(value):
    result = deepcopy(value)
    # Older decoder wording "open" did not distinguish walkways from truly clear space.
    for row in result.get('directions', {}).values() if isinstance(result, dict) and isinstance(result.get('directions'), dict) else ():
        if isinstance(row, dict) and row.get('intent') == 'open':
            row['intent'] = 'passage'
    wire(result, F_SCHEMA)
    return result


def menu():
    return {name: dict(anchors=list(anchors), core_parts=list(parts)) for name, (anchors, parts) in MOTIFS.items()
            if name != 'single'}


def content(value, f, prefix='primary'):
    wire(value, old.C_ENVELOPE)
    result = dict(sectors={name: [] for name in SECTORS}, visible=[], rejected=[], normalized=[])
    for sector in SECTORS:
        intent = f['directions'][sector]['intent']
        rows = value['directions'].get(sector, [])
        if not isinstance(rows, list):
            result['rejected'].append(dict(sector=sector, reason='malformed_region'))
            continue
        for i, raw in enumerate(rows):
            key = f'{prefix}_{sector}_{i:02}'
            try:
                wire(raw, GROUP)
            except ValueError as exc:
                result['rejected'].append(dict(group=key, reason='bad_group', detail=str(exc)))
                continue
            anchor = canonical(raw['anchor'])
            if anchor not in LABEL_TO_ID or intent == 'clear' or (intent == 'passage' and anchor not in BOUNDARY):
                result['rejected'].append(dict(group=key, category=raw['anchor'], reason='unsupported_category' if
                    anchor not in LABEL_TO_ID else 'clear_space_or_passage_core'))
                continue
            parts = []
            for part in raw['companions']:
                try:
                    wire(part, old.PART)
                except ValueError as exc:
                    result['rejected'].append(dict(group=key, reason='bad_part', detail=str(exc)))
                    continue
                label = canonical(part['category'])
                if label not in LABEL_TO_ID or (intent == 'passage' and label not in BOUNDARY):
                    result['rejected'].append(dict(group=key, category=part['category'], reason='unsupported_part_or_passage_core'))
                    continue
                if label != part['category']:
                    result['normalized'].append(dict(group=key, input=part['category'], label=label, role='companion'))
                parts.append(dict(category=label, relation=part['relation'], origin='model', core=False))
            motif = MOTIF_ALIASES.get(raw['motif'], raw['motif'])
            if anchor == 'gym_equipment': motif = 'exercise'
            elif anchor in {'door', 'window', 'railing', 'stairs'}: motif = 'access'
            if motif not in MOTIFS or anchor not in MOTIFS[motif][0]:
                motif = 'single'
            if anchor != raw['anchor'] or motif != raw['motif']:
                result['normalized'].append(dict(group=key, input=raw['anchor'], label=anchor, input_motif=raw['motif'], motif=motif))
            for label, relation in MOTIFS[motif][1]:
                equivalents = {'chair', 'stool', 'seating'} if label == 'chair' else {label}
                match = next((part for part in parts if part['category'] in equivalents and
                              part['relation'] == relation and not part['core']), None)
                if match is None:
                    parts.append(dict(category=label, relation=relation, origin='functional_core', core=True))
                else:
                    match['core'] = True
            if anchor == 'tv_monitor':
                # A TV can be wall-mounted in reality. Here a floor console makes support executable.
                if not any(p['category'] == 'cabinet' for p in parts):
                    result['normalized'].append(dict(group=key, input='tv_monitor', label='tv_monitor',
                                                     added_support='cabinet'))
                parts = [dict(category='tv_monitor', relation='on_top', origin='model', core=True),
                         *(p for p in parts if p['category'] != 'cabinet')]
                anchor = 'cabinet'
            result['sectors'][sector].append(dict(key=key, motif=motif, anchor=anchor, range=raw['range'],
                bearing=raw.get('bearing'), companions=parts, activity=f['directions'][sector]['use'], reason=raw['reason']))
    rows = value.get('visible_omissions', [])
    for i, item in enumerate(rows if isinstance(rows, list) else []):
        try:
            wire(item, old.VISIBLE)
        except ValueError:
            result['rejected'].append(dict(visible=i, reason='invalid_rgb_omission'))
            continue
        category = canonical(item['category'])
        x0, y0, x1, y1 = item['bbox_xyxy_norm']
        if category not in LABEL_TO_ID or not (x0 < x1 and y0 < y1):
            result['rejected'].append(dict(visible=i, category=item['category'], reason='unrepresented_or_invalid_rgb_omission'))
            continue
        result['visible'].append(dict(item, category=category, index=i))
    return result


def enrichment(raw, f):
    wire(raw, dict(type='object', properties=dict(secondary=dict(type='object'), supported_objects=dict(type='array')),
                   required=['secondary', 'supported_objects']))
    plan = content(dict(directions=raw['secondary']), f, prefix='secondary')
    choices = []
    for index, item in enumerate(raw['supported_objects']):
        try:
            wire(item, DETAIL)
        except ValueError as exc:
            plan['rejected'].append(dict(detail_index=index, reason='bad_detail', detail=str(exc)))
        else:
            choices.append(dict(item, category=canonical(item['category'])))
    return plan, choices
