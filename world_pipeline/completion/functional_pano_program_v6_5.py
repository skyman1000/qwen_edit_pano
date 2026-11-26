"""Global functional hypotheses and a small, explicit furniture composition grammar."""
from copy import deepcopy

from ..common import finite_vector
from .functional_pano_contracts_v6_4 import LABEL_TO_ID, wire
from .functional_pano_contracts_v11 import S, arr, obj

KIND = 'functional_surround_layout_v6_5'
SECTORS = ('right', 'rear', 'left')
RANGES = ('inner', 'middle', 'outer')
RELATIONS = ('beside', 'around', 'across', 'on_top', 'above')
# An activity selects a motif; defaults only supply missing roles of that motif.
# None of these groups is mandatory in a given scene or angular sector.
MOTIFS = {
    'conversation': (('sofa', 'chair', 'seating'), (('table', 'beside'),)),
    'dining': (('table', 'counter'), (('chair', 'around'), ('chair', 'around'))),
    'reading': (('chair', 'sofa', 'seating'), (('lighting', 'beside'),)),
    'work': (('table', 'counter'), (('chair', 'around'),)),
    'sleeping': (('bed',), (('table', 'beside'),)),
    'media': (('tv_monitor',), (('seating', 'across'),)),
    'storage': (('cabinet', 'shelving', 'chest_of_drawers'), ()),
    'display': (('cabinet', 'shelving', 'table', 'picture', 'plant'), ()),
    'entry': (('cabinet', 'shelving', 'stool', 'chair', 'table'), ()),
    'preparation': (('counter', 'cabinet', 'table'), ()),
    'washing': (('sink', 'counter'), (('mirror', 'above'),)),
    'single': (tuple(LABEL_TO_ID), ()),
}

F_ZONE = obj(dict(use=S, intent=dict(enum=['furnished', 'open', 'uncertain']), reason=S))
F_SCHEMA = obj(dict(scene_use=S, visual_basis=arr(S), assumptions=arr(S),
                    scale=dict(enum=['compact', 'standard', 'spacious']),
                    directions=obj({name: F_ZONE for name in SECTORS})))
PART = obj(dict(category=S, relation=dict(enum=list(RELATIONS))))
GROUP = obj(dict(motif=dict(enum=list(MOTIFS)), anchor=S, range=dict(enum=list(RANGES)),
                 companions=arr(PART), reason=S))
VISIBLE = obj(dict(category=S, bbox_xyxy_norm=dict(type='array', items=dict(type='number', minimum=0, maximum=1),
                                                minItems=4, maxItems=4), cue=S))
C_SCHEMA = obj(dict(directions=obj({name: arr(GROUP) for name in SECTORS}),
                    visible_omissions=arr(VISIBLE)), required=['directions'])
C_ENVELOPE = dict(type='object', properties=dict(directions=dict(type='object')), required=['directions'])
GROUP_ENVELOPE = obj(dict(motif=GROUP['properties']['motif'], anchor=S, range=GROUP['properties']['range'],
                          companions=arr({}), reason=S))

F_PROMPT = '''Infer one compatible indoor surrounding functional organization from ORIGINAL RGB and estimated
read-only O. The camera sees only a perspective crop. Reason about the three continuous unknown angular regions
in ANGULAR_REGIONS_DEG. For right, rear and left state an activity/use and decide furnished, open, or uncertain.
Open is suitable for passage or actual empty space when compatible; there is no direction or furnishing quota.
Look beyond the room fragment, including useful complementary activities in the same connected space, with no
unrelated rooms invented. Separate visible cues from assumptions, especially when the local image is ambiguous.
Choose compact, standard, or spacious for the plausible scale around the camera. Do not give coordinates or
claim to know the unseen region. Return one JSON object matching OUTPUT_JSON_SCHEMA.
'''

C_PROMPT = '''Use the inferred global activity plan F and original RGB to furnish ONE compatible 360-degree scene.
For each right, rear and left direction, organize the intended act into a functional group, and add genuinely useful
secondary groups only where the hypothesized space warrants them. Use an empty list for plausible open space.
For a furnished direction think of its primary furniture, associated usable seating/surfaces, lighting, storage or
display as appropriate, rather than a token object. Combinations share the same space and may be sparse in a
passage. Keep theme and uses coherent across neighboring directions. No min/max furniture or direction quota.
Each group chooses one motif from MOTIFS, one permitted anchor category, a radial range (inner/middle/outer),
and any additional distinct companions. The program supplies missing core roles listed in MOTIFS. List companions
only when their use is compatible. Repeat an entry only for physically distinct instances, e.g. separate dining chairs.
beside places a companion alongside the anchor; around distributes seats around a table; across places an object
toward the camera side of the anchor; on_top puts a small object on a genuine support surface; above specifies
image-Y separation plus an approximate shared backing position. Use exact ALLOWED_CATEGORIES labels. Leave
unsupported belongings out. Never write IDs, reuse observed objects as new, or propose numeric XYZ or size.
The optional visible_omissions list is only for an unregistered eligible object clearly visible in the original RGB.
Give its tight normalized [xmin,ymin,xmax,ymax] and an actual RGB cue. A detector omission is not off-view evidence.
Return one JSON object matching OUTPUT_JSON_SCHEMA.
'''


def sector_bounds(hfov):
    """Signed bearing, with rear represented as one unwrapped interval around 180°."""
    side = (360 - hfov) / 3
    return {name: [hfov / 2 + i * side, hfov / 2 + (i + 1) * side] for i, name in enumerate(SECTORS)}


def functional(value):
    wire(value, F_SCHEMA)
    return deepcopy(value)


def present_motifs():
    return {name: dict(allowed_anchors=list(anchors), core_companions=[list(row) for row in defaults])
            for name, (anchors, defaults) in MOTIFS.items()}


def content(value, f):
    """Validate structure; keep admissible groups when optional concepts are outside the vocabulary."""
    wire(value, C_ENVELOPE)
    result = dict(sectors={name: [] for name in SECTORS}, visible=[], rejected=[])
    for sector in SECTORS:
        intent = f['directions'][sector]['intent']
        rows = value['directions'].get(sector)
        if not isinstance(rows, list):
            result['rejected'].append(dict(sector=sector, reason='missing_or_malformed_region_plan'))
            continue
        for index, group in enumerate(rows):
            key = f'{sector}_{index:02d}'
            try:
                wire(group, GROUP_ENVELOPE)
            except ValueError as exc:
                result['rejected'].append(dict(group=key, reason='invalid_group_fields', detail=str(exc)))
                continue
            anchor, motif = group['anchor'], group['motif']
            permitted, defaults = MOTIFS[motif]
            if anchor not in LABEL_TO_ID or anchor not in permitted or intent == 'open':
                result['rejected'].append(dict(group=key, category=anchor, motif=motif,
                    reason='open_sector' if intent == 'open' else 'unsupported_anchor_for_motif'))
                continue
            companions = []
            for part_index, part in enumerate(group['companions']):
                try:
                    wire(part, PART)
                except ValueError as exc:
                    result['rejected'].append(dict(group=key, part=part_index,
                                                   reason='invalid_companion_fields', detail=str(exc)))
                    continue
                if part['category'] not in LABEL_TO_ID:
                    result['rejected'].append(dict(group=key, part=part_index, category=part['category'],
                                                   reason='unrepresented_category'))
                else:
                    companions.append(dict(part, origin='model', core=False))
            for default_category, relation in defaults:
                role_matches = {'chair', 'stool', 'seating'} if default_category == 'chair' else {default_category}
                match = next((part for part in companions if not part['core'] and part['category'] in role_matches
                              and part['relation'] == relation), None)
                if match is None:
                    companions.append(dict(category=default_category, relation=relation, origin='motif_core', core=True))
                else:
                    match['core'] = True
            result['sectors'][sector].append(dict(key=key, motif=motif, anchor=anchor, range=group['range'],
                                                   companions=companions, reason=group['reason'],
                                                   activity=f['directions'][sector]['use']))
    visible = value.get('visible_omissions', [])
    if not isinstance(visible, list):
        result['rejected'].append(dict(reason='malformed_optional_rgb_claims'))
        visible = []
    for i, row in enumerate(visible):
        try:
            wire(row, VISIBLE)
        except ValueError as exc:
            result['rejected'].append(dict(visible=i, reason='invalid_rgb_claim_fields', detail=str(exc)))
            continue
        box = row['bbox_xyxy_norm']
        if row['category'] not in LABEL_TO_ID or not finite_vector(box, 4) or not (box[0] < box[2] and box[1] < box[3]):
            result['rejected'].append(dict(visible=i, category=row['category'], reason='unsupported_category_or_invalid_rgb_box'))
        else:
            result['visible'].append(dict(row, index=i))
    return result
