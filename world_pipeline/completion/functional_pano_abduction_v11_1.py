"""Keep original image cues distinct from registered 3D instance references.

An empty detector inventory does not imply an empty image. In that case the
model supplies visual cues, not references to nonexistent registered instances.
The canonical F format downstream stays compatible with the v11 compiler.
"""
from copy import deepcopy

from . import functional_pano_contracts_v11 as c

PROTOCOL = 'original_visual_evidence_v11_1'


def schema_for(observed):
    schema = deepcopy(c.F_SCHEMA)
    visual = schema['properties']['visual_basis']['items']
    activity = schema['properties']['activity_groups']['items']
    ids = [o['track_id'] for o in observed['objects']]
    for record, field in ((visual, 'observed_ids'), (activity, 'observed_anchor_ids')):
        if ids:
            record['properties'][field]['items'] = dict(type='string', enum=ids)
        else:
            del record['properties'][field]
            record['required'].remove(field)
    return schema


def decode(value, observed):
    c.wire(value, schema_for(observed))
    result = deepcopy(value)
    if not observed['objects']:
        for row in result['visual_basis']:
            row['observed_ids'] = []
        for row in result['activity_groups']:
            row['observed_anchor_ids'] = []
    return c.functional_answer(result, observed)


PROMPT = '''From this ORIGINAL LOCAL indoor RGB and fixed estimated observation, abduce ONE
compatible functional organization of the surrounding 360-degree space. The task is one reasonably
furnished complete object world, not only the minimum repairs of visible activities. Explain how
the photographed sector fits into plausible unseen organization and ordinary contents. Do not
invent a resident biography or a specific adjacent function from a doorway alone. Record original
cues separately from unseen assumptions. Use exactly the SIX root fields in OUTPUT_JSON_SCHEMA.
The input observed_instance_ids is the complete registry of available 3D instance references.
Input field names are containers, never object identities. If this registry is empty, the schema
asks for visual cue descriptions and activity descriptions ONLY: do not add object-reference fields.
The original image is still evidence even when the 3D observer registered no objects. If the registry
is nonempty, reference only its exact IDs; use [] for an image cue missing from that registry.
Do not invent registered instances or use imagined hidden objects as visual evidence. Record visible
omissions without relocating them behind the camera. Choose one interpretation, not probabilities
or alternative worlds. No exact floor, room boundary or gravity direction is assumed known.
'''
