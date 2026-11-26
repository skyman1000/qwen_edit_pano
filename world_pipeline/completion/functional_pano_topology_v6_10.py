"""Record where in the visible topology a visual cue describes an object or region."""
from copy import deepcopy
import math

from . import functional_pano_visual_evidence_v6_9 as prior
from . import functional_pano_program_v6_8 as words
from .functional_pano_contracts_v11 import S, obj, arr

SCOPES = ('camera_level', 'through_opening', 'other_level', 'outdoors', 'unknown')
SCHEMA = obj(dict(cues=arr(obj(dict(prior.CUE['properties'], scope=dict(enum=list(SCOPES)), scope_reason=S),
    required=prior.CUE['required']))))
PROMPT = prior.PROMPT + '''
For every cue, also give scope and scope_reason. Use camera_level for evidence in the camera's own interior area,
through_opening for contents beyond an identifiable intervening doorway or partition, other_level for contents
visibly on an upper or lower floor, outdoors for exterior contents, and unknown if the boundary is ambiguous.
A stair, doorway or interior window frame itself may be part of the camera area. Give separate entries for a
boundary and any contents beyond it. For a large structure, say whether it belongs to the current circulation
space. A visible item upstairs does not make the camera area a gym. Do not infer distances or unseen topology.
'''
F_PROMPT = prior.F_PROMPT + '''
T scopes the visual context. Infer the use of the camera-level space separately from visible contents across a
doorway, outdoors, through a barrier or on another level. Only camera-level or unclassified local clues can
support neighboring furnishings. For an ordinary bedroom with a visible bed, consider new functions served by
storage, seating, or a usable surface. Infer plausible continuity behind the camera while retaining uncertainty.'''
C_PROMPT = prior.C_PROMPT + '''
T gives spatial scopes and already served local fixtures. Treat them as context while interpreting the original
image. Do not transfer an object from another story into the camera-level area. A bed or fireplace already
visible in an ordinary single room usually satisfies that use. Propose independent complementary groups, not
a second rendering of a visible fixture. Keep primary furniture, expected occupants and secondary detail distinct.'''

REMOTE_TERMS = {
    'other_level': ('upper level', 'lower level', 'mezzanine', 'upper floor', 'lower floor', 'upstairs',
                    'downstairs', 'upper story', 'lower story', 'upper storey', 'lower storey'),
    'through_opening': ('through glass barrier', 'behind glass barrier', 'through door', 'through doorway',
                         'adjacent room', 'next room', 'beyond doorway', 'beyond the doorway', 'on the other side'),
    'outdoors': ('outside exterior', 'outdoor seating', 'outdoor furniture', 'outdoors', 'exterior space'),
}
SHELL = {'wall','opening','floor','stairs','walkway','room_edge'}


def scope_from_text(cue):
    if cue['kind'] in SHELL:
        # Describing the view through an opening need not move the opening itself out of the room.
        return 'unknown'
    for label, labels in REMOTE_TERMS.items():
        if words.has(cue['description'],labels):
            return label
    return 'unknown'


def extract(raw, observed):
    if not isinstance(raw, dict) or not isinstance(raw.get('cues'), list):
        return prior.extract(raw, observed)
    extras = {}
    base = []
    for item in raw['cues']:
        if not isinstance(item, dict):
            base.append(item)
            continue
        row = {key: val for key,val in item.items() if key not in {'scope','scope_reason'}}
        base.append(row)
        box = row.get('bbox_2d')
        if (isinstance(box,list) and all(isinstance(v,(float,int)) for v in box)
                and isinstance(row.get('kind'),str) and isinstance(row.get('description'),str)):
            extras.setdefault((row['kind'],words.normalized(row['description']),tuple(box)), item)
    result = prior.extract(dict(cues=base), observed)
    for cue in result['cues']:
        source = extras.get((cue['kind'],words.normalized(cue['description']),tuple(cue['bbox_2d'])), {})
        named = source.get('scope')
        reason = source.get('scope_reason')
        inferred = scope_from_text(cue)
        if inferred != 'unknown':
            cue.update(scope=inferred, scope_source='explicit_boundary_phrase')
        elif named in SCOPES and isinstance(reason,str) and reason.strip():
            cue.update(scope=named, scope_source='visual_model_hypothesis', scope_reason=reason)
        else:
            cue.update(scope='unknown', scope_source='unresolved')
    return result


def has_remote(cue):
    return cue['scope'] in ('through_opening','other_level','outdoors')


def build(visual, hfov):
    distant = [x for x in visual['cues'] if has_remote(x)]
    local = [x for x in visual['cues'] if not has_remote(x)]
    apertures = []
    for row in local:
        if row['kind'] not in {'opening','stairs','walkway','room_edge'}:
            continue
        x0, _, x1, _ = row['image_xyxy']
        def bearing(x):
            return math.degrees(math.atan((2*x-1)*math.tan(math.radians(hfov)/2)))
        apertures.append(dict(id=row['id'], kind=row['kind'], front_bearings_deg=[bearing(x0),bearing(x1)]))
    return dict(scoped_cues={x['id']:x['scope'] for x in visual['cues']}, current_context_ids=[x['id'] for x in local],
                remote_context_ids=[x['id'] for x in distant],
                remote_object_ids=sorted({key for x in distant if x['kind'] not in SHELL
                                           for key in x['overlaps_observed_2d']}),
                front_apertures=apertures, hidden_topology_observed=False)


def functional(raw, visual, topo):
    local = dict(visual, cues=[cue for cue in visual['cues'] if cue['id'] in topo['current_context_ids']])
    f, notes = prior.fuse(raw, local)
    f = deepcopy(f)
    distant = [cue for cue in visual['cues'] if cue['id'] in topo['remote_context_ids']]
    if distant:
        exact = {words.normalized(row['description']) for row in distant}
        nonlocal_kinds = {row['kind'] for row in distant} - {row['kind'] for row in local['cues']}
        f['visual_basis'] = [text for text in f['visual_basis'] if words.normalized(text) not in exact
                             and not any(words.has(text, words.ROLE_SIGNALS[role]) for role,kind in
                                [('exercise','exercise'),('sleeping','sleeping'),('grooming','washing')]
                                if kind in nonlocal_kinds)]
        for region, claims in f['direction_activities'].items():
            accepted = []
            for claim in claims:
                if claim['cue'] and claim['cue'] not in f['visual_basis']:
                    notes.append(dict(region=region,role=claim['role'],reason='only_remote_visual_reference'))
                else:
                    accepted.append(claim)
            f['direction_activities'][region] = accepted
    return f, notes
