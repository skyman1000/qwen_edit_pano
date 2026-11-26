"""One content-extension pass: preserve the existing world, append valid instances."""
from copy import deepcopy
import re

from ..common import validate_graph
from . import placement_program_contracts as placement
from . import flat_world_geometry as geometry


def inventory(value, occupied_ids):
    if not isinstance(value,dict) or set(value)!={'additions'} or not isinstance(value['additions'],list) or len(value['additions'])>128:
        raise ValueError('Return additions: one optional array, at most 128 records (capacity, not a quota)')
    result=[];used=set(occupied_ids);index=0
    for raw in value['additions']:
        while 'extra_'+str(index).zfill(3) in used:index+=1
        oid='extra_'+str(index).zfill(3);used.add(oid);index+=1
        record=dict(id=oid,raw=deepcopy(raw),name=None,contribution=None,distinct_instance=None,outcome='pending',metadata_warnings=[])
        try:
            if isinstance(raw,str):raw=dict(name=raw)
            if not isinstance(raw,dict) or set(raw)-{'name','contribution','distinct_instance'}:
                raise ValueError('Each addition needs a concrete name; no geometry or alternative lists')
            for key in ('name','contribution','distinct_instance'):
                v=raw.get(key)
                if not isinstance(v,str) or not v.strip() or len(v)>400:
                    if key=='name':raise ValueError('name needs short nonempty text')
                    record['metadata_warnings'].append(key+' not supplied as short text')
                else:record[key]=v.strip()
        except (ValueError,KeyError,TypeError) as exc:record.update(outcome='deferred',error=str(exc))
        result.append(record)
    return result


def layout_rows(value, ids, bank):
    rows=value.get('objects') if isinstance(value,dict) else None
    if isinstance(rows,dict):
        converted=[]
        for oid,row in rows.items():
            if not isinstance(row,dict) or ('id' in row and row['id']!=oid):
                converted.append(None)
            else:converted.append(dict(row,id=oid))
        rows=converted
    if not isinstance(rows,list):raise ValueError('Return objects array with exact requested IDs')
    selected={oid:[] for oid in ids};errors=[]
    for row in rows:
        if not isinstance(row,dict) or not isinstance(row.get('id'),str) or row['id'] not in selected:
            errors.append('Unexpected layout row or ID');continue
        selected[row['id']].append(row)
    result={}
    for oid,items in selected.items():
        if len(items)!=1:
            result[oid]=dict(accepted={},field_errors={k:'Missing or ambiguous exact-ID row' for k in placement.FIELDS})
        else:
            accepted,bad=placement.collect_fields(items[0],bank)
            result[oid]=dict(accepted=accepted,field_errors=bad)
    return result,errors


def body_key(obj):
    name=obj.get('description') or obj.get('raw_category') or ''
    decision=placement.name_review(name)
    noun=decision.get('classification_name') or name
    return ' '.join(re.findall(r'[a-z0-9]+',noun.casefold()))


def exact_duplicate(obj, previous):
    """Only same specific noun and same complete box, not same class/type alone."""
    key=body_key(obj)
    for other in previous:
        if not key or key!=body_key(other):continue
        a=obj['center_local_m']['value'];b=other['center_local_m']['value']
        sa=obj['size_aabb_local_m']['value'];sb=other['size_aabb_local_m']['value']
        if a is None or b is None or sa is None or sb is None:continue
        if max(abs(x-y) for x,y in zip(a+sa,b+sb))<1e-7:return other['track_id']
    return None


def preserve(before, after, observed, hfov, image_size):
    validate_graph(after)
    n=len(before['objects']);o=len(observed['objects'])
    if before['objects'][:o]!=observed['objects'] or after['objects'][:n]!=before['objects']:
        raise ValueError('Existing observed or hypothesized object changed')
    if len(after['objects'])<n:raise ValueError('Existing world inventory shrank')
    for obj in after['objects'][n:]:
        if obj['local_evidence']!='unobserved' or not obj['category_id']['valid'] or not obj['center_local_m']['valid'] or not obj['size_aabb_local_m']['valid']:
            raise ValueError('Appended object must have valid category/geometry and unobserved evidence')
        for key in ('intrinsic_size_m','orientation_yaw_camera_deg'):
            if not obj.get(key,{}).get('valid'):raise ValueError('Missing full dimensions or yaw')
    review=geometry.review(observed,after['objects'][o:],hfov,image_size)
    if not review['object_geometry_passed']:raise ValueError('A hidden box intersects the original input view')
    return review


CONTENT_PROMPT = '''Extend the CONTENTS of ONE already chosen surrounding object-world hypothesis.
The immutable world contains measured visible objects O and previously hypothesized hidden objects H. They are not equally observed.
Use F (intended uses and chosen unseen organization), local semantic evidence and O/H to select compatible ADDITIONAL physical instances.
Think about jointly usable functional contents, ordinary conveniences, personal belongings and optional decor of this particular scenario.
An item need not be essential to qualify. A world is not just the smallest set that satisfies a functional checklist.
Consider missing main furnishings as well as ordinary objects; do not produce only props attached to measured furniture.
Do not turn the input into a fixed room-template shopping list or enumerate everything that could possibly exist.
All additions coexist in this ONE plausible lived-in world. Choose concrete instances, not alternatives or possible worlds.
Return only {"additions":[{"name":"concrete singular physical noun","contribution":"short functional or ordinary-use contribution","distinct_instance":"why this is a separate unseen instance from O/H and visible cues"}]}.
First choose content without numeric positions/sizes. No minimum, target count, directional quota, confidence or probabilities. [] is legal if this chosen world needs no further contents.
Do not stop merely because each activity has one representative object, but do not add duplicates just to inflate a count.
Existing categories are not a blacklist: multiple chairs or another independent instance can be reasonable. Do not copy the SAME visible instance and move it behind the camera.
Existing hidden objects remain hypotheses, not measured evidence; these additions should be compatible with that chosen world, not proof of its truth.
Stay within the same hypothesized surrounding setting; do not invent more rooms, resident histories, walls, floors, dependency trees, or task-specific object quotas.
Dataset labels include broad classes for concrete belongings, so use specific names rather than rejecting ordinary items merely because they are not a furniture-class name.
The program maps each physical noun to an allowed dataset ID. No geometry, label IDs, group-as-one-object or architectural shell in this stage.'''

LAYOUT_PROMPT = '''Place ONLY the exact requested additional instances jointly into the SAME frozen object-world.
Return {"objects":[{"id":"exact extra_ID",size_m,view_side,along_m,clearance_m,yaw_deg,vertical_ref_id,reference_y_point,target_y_point,vertical_offset_m}]}.
All existing O/H objects, positions, labels, dimensions and yaw are immutable. Each requested ID is one physical instance, all coexist.
Use the specific noun and intended contribution to select plausible FULL dimensions and approximate metric placement.
Reasonable arrangement matters; centimetre precision is not assumed or evaluated. Keep objects compatible with the chosen functional surroundings.
Read the entire fixed geometry when selecting positions; do not reuse the same small numerical location for unrelated objects.
Place ordinary objects and furnishings where their selected purposes make sense; no required support graph or automated on_top expressions.
Keep the existing object's coordinates fixed when placing an addition near it. Hidden existing coordinates are hypothetical, not measurements.
Use the ORIGINAL input-view coordinate charts to put the complete new box outside that view; left/right/rear are formula charts, not quotas or alternative worlds.
No changes to inventory, no new IDs, no direct category changes, no walls/floor/room boundaries, no alternative layouts.
'''
