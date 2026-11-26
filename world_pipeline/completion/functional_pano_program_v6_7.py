"""Functional opportunity hypotheses and a compact, typed completion protocol."""
from copy import deepcopy

from . import functional_pano_program_v6_6 as prior
from .functional_pano_contracts_v11 import S, arr, obj

KIND = 'functional_opportunity_panorama_v6_7'

# Entries are alternate realizations of the same function, never furniture quotas.
# (category, layout motif, optional members, radial preference)
ROLES = {
    'grooming': (('sink', 'washing', (), 'outer'),),
    'drying': (('towel', 'single', (), 'outer'),),
    'sanitation': (('toilet', 'single', (), 'outer'),),
    'bathing': (('shower', 'single', (), 'outer'), ('bathtub', 'single', (), 'outer')),
    'storage': (('cabinet', 'storage', (), 'outer'), ('shelving', 'storage', (), 'outer'),
                ('chest_of_drawers', 'storage', (), 'outer')),
    'preparation': (('counter', 'preparation', (), 'outer'),
                    ('counter', 'preparation', (('appliances', 'on_top'),), 'outer')),
    'serving': (('cabinet', 'storage', (), 'outer'), ('table', 'single', (), 'outer')),
    'working': (('table', 'work', (('lighting', 'on_top'),), 'middle'), ('table', 'work', (), 'middle')),
    'reading': (('chair', 'reading', (), 'middle'),),
    'seating': (('chair', 'single', (), 'middle'), ('seating', 'single', (), 'middle'),
                ('stool', 'single', (), 'outer')),
    'conversation': (('sofa', 'conversation', (), 'middle'), ('seating', 'conversation', (), 'middle')),
    'dining': (('table', 'dining', (), 'middle'),),
    'sleeping': (('bed', 'sleeping', (), 'middle'),),
    'exercise': (('gym_equipment', 'exercise', (), 'middle'),),
    'task_light': (('lighting', 'single', (), 'outer'),),
    'display': (('picture', 'display', (), 'outer'), ('cabinet', 'display', (), 'outer'),
                ('shelving', 'display', (), 'outer')),
    'entry': (('door', 'access', (), 'outer'), ('mirror', 'single', (), 'outer')),
}
ROOM_HINTS = {
    'bathroom': ('grooming', 'drying', 'sanitation', 'bathing', 'storage'),
    'bedroom': ('sleeping', 'storage', 'reading', 'task_light'),
    'kitchen': ('preparation', 'storage', 'serving'),
    'dining': ('serving', 'storage', 'dining'),
    'living': ('conversation', 'reading', 'seating', 'storage', 'task_light'),
    'entry': ('entry', 'storage', 'seating'),
    'office': ('working', 'storage', 'task_light'),
    'gym': ('exercise', 'storage'),
    'display': ('display', 'seating'),
    'storage': ('storage',),
}
# Whole words and explicit multiword names avoid substring room matches.
ROOM_SIGNALS = {
    'bathroom': ('bathroom', 'washroom', 'grooming', 'vanity'),
    'bedroom': ('bedroom', 'sleeping'), 'kitchen': ('kitchen', 'preparation'),
    'dining': ('dining', 'serving'), 'living': ('living room', 'living space', 'conversation', 'lounge'),
    'entry': ('entryway', 'foyer', 'entrance'), 'office': ('office', 'workplace'),
    'gym': ('gym', 'exercise'), 'display': ('display', 'exhibit', 'gallery'),
    'storage': ('storage', 'utility'),
}
ACTIVITY = obj(dict(role=dict(enum=list(ROLES)), cue_index=dict(type='integer', minimum=-1), reason=S))
F_SCHEMA = deepcopy(prior.F_SCHEMA)
F_SCHEMA['properties']['direction_activities'] = obj({region: arr(ACTIVITY) for region in prior.SECTORS})
F_SCHEMA['properties']['cue_quality'] = dict(enum=['informative', 'limited', 'architectural_only'])

C_SCHEMA = deepcopy(prior.C_SCHEMA)
for region in prior.SECTORS:
    group = C_SCHEMA['properties']['directions']['properties'][region]['items']
    group['properties']['companions']['items'] = prior.old.PART

CHOICE = obj(dict(choices=arr(dict(type='integer', minimum=0)), reason=S))
R_SCHEMA = obj(dict(placements=arr(CHOICE), supported_objects=arr(prior.DETAIL)))

F_PROMPT = prior.F_PROMPT + '''
The crop is ALWAYS front (0 degrees), even if it looks like it faces an entrance. Do not attribute a visible item
to rear or claim that an unseen sector is directly observed. Explain how original visual cues constrain the
same connected space. An empty object list can indicate weak detector coverage. Still inspect the RGB for
fixtures, floor, architectural cues, and objects. Separate furnished environments with missing detections from a
bare passage. Give cue_quality and direction_activities keyed by region. Activities are optional distinct needs in
addition to the main use (e.g. grooming, drying and storage); [] is appropriate where unsupported.
For each use a permitted role and a cue_index into visual_basis (zero-based) or -1 for a contextual assumption.
Use clear only for a reason specific to that sector. Do not put ordinary furniture in a circulation lane.'''

C_PROMPT = prior.C_PROMPT + '''
For every group use exact permitted category labels, e.g. sink for a genuine washbasin and counter for a
countertop. Do not use a brand, material + furniture name, or an unsupported physical item. Each companion
has only category and relation; groups are never nested. Consider intended activities together with the ORIGINAL
front image, in particular what already exists there versus what distinct use is plausible in the unobserved space.
A missing category need not invalidate another activity in the region. For a furnished direction with independent
functions, provide distinct groups if appropriate. Clear and passage can stay sparse.'''

R_PROMPT = '''Select worthwhile additions to ONE compatible 360-degree indoor hypothesis. Inspect the ORIGINAL RGB,
the B observation list, F (including cues), and the current compiled group list. The compiled layout is inferred.
OPEN_ROLES links a specific activity and region to executable placement IDs and their actual bundle costs in space.
First consider omitted activities from F, empty furnished areas, and specialized useful roles in a populated area.
For example a bath may warrant a drying point or a separate wash station; a dining room may warrant serving
storage; a gym may warrant an unused equipment bay. This is conditional on distinctive uses supported by the
original evidence or compatible context. The visible inventory can already meet a need. Do not clone it elsewhere,
treat unsupported concepts as evidence, or populate a bare threshold. Soft accessory roles are optional.
For each chosen role, return one placements row with choices (ranked IDs from the SAME OPEN_ROLES row, or a
single ID) and a reason explaining what the current layout lacks. Do not repeat a role in the same area. Do not
choose furniture merely because it fits. Supported_objects can select a site/category from SITE_OPTIONS where
it serves a compatible use. Either array can be empty. Return JSON with both arrays.'''


def functional(value):
    if not isinstance(value, dict):
        raise ValueError('Expected a functional-program object')
    if set(value) - F_SCHEMA['properties'].keys():
        raise ValueError('Unexpected functional-program field')
    result = prior.functional({key: value[key] for key in prior.F_SCHEMA['properties'] if key in value})
    activities = value.get('direction_activities', {region: [] for region in prior.SECTORS})
    quality = value.get('cue_quality', 'limited')
    prior.wire(dict(result, direction_activities=activities, cue_quality=quality), F_SCHEMA)
    for proposals in activities.values():
        for item in proposals:
            if item['cue_index'] >= len(result['visual_basis']) or not item['reason'].strip():
                raise ValueError('Activity requires a valid cue index (-1 for a hypothesis) and a concrete reason')
    return dict(result, direction_activities=activities, cue_quality=quality)


def accepted_review(raw):
    prior.wire(raw, R_SCHEMA)
    if any(not item['choices'] or not item['reason'].strip() for item in raw['placements']):
        raise ValueError('Each requested placement needs at least one choice and its reason')
    return raw
