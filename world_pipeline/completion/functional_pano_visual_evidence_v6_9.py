"""Interpret original pixels as localized semantic and structural cues."""
from copy import deepcopy

from .functional_pano_contracts_v11 import S, arr, obj
from . import functional_pano_program_v6_8 as prior

KINDS = {
    'floor', 'wall', 'opening', 'stairs', 'walkway', 'room_edge', 'seating', 'work_surface',
    'dining', 'sleeping', 'washing', 'drying', 'cooking', 'storage', 'books', 'display',
    'exercise', 'lighting', 'other',
}
IMAGE_BOX = dict(type='array', items=dict(type='integer', minimum=0, maximum=1000), minItems=4, maxItems=4)
CUE = obj(dict(kind=dict(enum=sorted(KINDS)), description=S, bbox_2d=IMAGE_BOX))
SCHEMA = obj(dict(cues=arr(CUE)))
PROMPT = '''Inspect the original FRONT perspective image only. List localized visible evidence relevant to a
later 360-degree scene hypothesis. Include visible structural edges, openings, floor and circulation cues,
and what the visible furniture, fixtures, surfaces or texture imply about use. Localization is on this
original crop: bbox_2d is integer [xmin,ymin,xmax,ymax] on Qwen's [0,1000] scale. Use concrete descriptions of actual pixels,
including furniture without a detector box and material or architecture clues. Do not extrapolate any
unseen object, wall, direction, camera depth or meters in this step. A bright patch can be glare and
a doorway is not proof of a separately furnished room. Arrays may be empty when no reliable cues are visible.
Return one JSON object with cues.'''

F_PROMPT = prior.F_PROMPT + '''
V contains localized cues read from the original RGB, some outside all detector boxes. Use those cues and
the raw photo alongside B. Image-left/right are still inside the FRONT crop. A possible aisle describes a
walk route, and may coexist with edge uses outside the crop. Specify concrete regional uses when supported.
A hypothesis is allowed without a reconstructed object box. Distinguish a narrow corridor from a large
furnished room with a walkway. Do not quote an inferred placement as visible evidence.'''
C_PROMPT = prior.C_PROMPT + '''
Consider the V cues in the original RGB for complementary activities, lighting, storage, usable surfaces,
small supported details, or architectural context. Use exact output categories. Plan a complete scene around the
camera, with meaningful side/rear uses where visually plausible. Leave walking routes open. Approximate dimensions
are handled by the layout program. Do not invent a separate room or copies of visible objects.'''


def cover_fraction(box, peer):
    x0, y0, x1, y1 = box
    if not isinstance(peer, (tuple, list)) or len(peer) != 4:
        return 0.
    return max(0., min(x1, peer[2])-max(x0, peer[0])) * max(0., min(y1, peer[3])-max(y0, peer[1])) / (
        (x1-x0)*(y1-y0))


def extract(raw, observed):
    prior.prior.prior.wire(raw, dict(type='object', properties={'cues': dict(type='array')}, required=['cues']))
    cues, rejected, seen = [], [], set()
    for number, item in enumerate(raw['cues']):
        try:
            prior.prior.prior.wire(item, CUE)
        except (TypeError, ValueError) as exc:
            rejected.append(dict(index=number, reason=str(exc)))
            continue
        box = [value / 1000 for value in item['bbox_2d']]
        if box[0]>=box[2] or box[1]>=box[3]:
            rejected.append(dict(index=number, reason='invalid_image_box'))
            continue
        key = item['kind'], prior.normalized(item['description']), tuple(box)
        if key in seen:
            continue
        seen.add(key)
        overlaps = [row['track_id'] for row in observed['objects']
                    if cover_fraction(box, row['bbox2d_visible_xyxy_norm']['value']) >= .65]
        cues.append(dict(deepcopy(item), image_xyxy=box, id=f'v{len(cues):02}',
            overlaps_observed_2d=overlaps, source='model_localized_original_rgb'))
    return dict(cues=cues, rejected=rejected)


def fuse(raw_f, visual):
    grounded = raw_f
    if isinstance(raw_f, dict) and isinstance(raw_f.get('visual_basis'), list):
        grounded = dict(raw_f, visual_basis=list(dict.fromkeys(
            raw_f['visual_basis'] + [row['description'] for row in visual['cues']])))
    f, notes = prior.functional(grounded)
    # Cross-references can point to the already supplied visual descriptions. Keep F's older text,
    # and pass the union downstream without claiming that any localized cue is verified GT.
    for proposals in f['direction_activities'].values():
        for claim in proposals:
            if claim['cue'] is None:
                continue
            claim['visual_ids'] = [item['id'] for item in visual['cues']
                                   if prior.normalized(item['description']) == prior.normalized(claim['cue'])]
    return f, notes
