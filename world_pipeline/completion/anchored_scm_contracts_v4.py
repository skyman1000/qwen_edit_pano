"""Program-owned layout subjects and semantic entity typing before taxonomy."""
from copy import deepcopy

from .anchored_scm_contracts_v3 import (
    CAPACITY, CONTEXT, PARENTS, array, descendants, digest, evidence_answer,
    finite_vector, frozen_observation, functional_answer, identifier, interval,
    keys, layout_group_answer, number, refs, relation_answer, role_binding_answer,
    scene_inventory_answer, text, validate_r, validate_v,
)

KIND = 'observation_anchored_deterministic_scm_fixed_layout_subjects_v4'


def entity_kind_answer(value):
    keys(value, ('entity_kind', 'reason'))
    if value['entity_kind'] not in ('physical_object', 'spatial_region', 'uncertain'):
        raise ValueError('Entity kind must distinguish physical objects from spatial regions')
    return dict(entity_kind=value['entity_kind'], reason=text(value['reason'], 'entity kind reason'))


def seed_answer(value):
    keys(value, ('view_side', 'along_m', 'clearance_m', 'center_y_m', 'yaw_deg', 'vertical_assumption'))
    if value['view_side'] not in ('left', 'right', 'rear'):
        raise ValueError('Unknown camera-relative group placement side')
    for key in ('along_m', 'clearance_m', 'center_y_m', 'yaw_deg'):
        number(value[key], key)
    if value['clearance_m'] <= 0:
        raise ValueError('clearance_m must be positive')
    text(value['vertical_assumption'], 'vertical_assumption')
    return deepcopy(value)


def fixed_placement_answer(value, subject_id, inventory, observed, committed_relations):
    """Never ask the model to enumerate movable IDs or generate relation a."""
    if subject_id not in {obj['id'] for obj in inventory['objects']}:
        raise ValueError('The fixed placement subject must be a registered NEW instance')
    keys(value, ('offset_m', 'yaw_deg', 'relations'))
    if not finite_vector(value['offset_m'], 3):
        raise ValueError('Fixed-subject placement needs three finite group-local offsets')
    number(value['yaw_deg'], 'local yaw_deg')
    relations = []
    for row in array(value['relations'], 'subject relations', CAPACITY['relations']):
        if not isinstance(row, dict) or 'a' in row:
            raise ValueError('The caller owns relation a; return only the fixed subject\'s outgoing relations')
        relations.append(dict(deepcopy(row), a=subject_id))
    relation_answer(committed_relations+relations, inventory, observed)
    return dict(id=subject_id, offset_m=list(value['offset_m']), yaw_deg=value['yaw_deg'], relations=relations)
