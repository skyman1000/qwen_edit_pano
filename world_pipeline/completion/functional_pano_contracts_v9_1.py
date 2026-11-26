"""Name-first unseen inventory, fixed-inventory layout, and one concrete extension.

Reuses the existing dictionary and v8 box compiler. No room model or count quota.
"""
from copy import deepcopy
import math

from ..common import ELIGIBLE
from . import functional_pano_contracts_v8 as boxes
from .functional_pano_protocol_v7_1 import obj,arr,STRING,NUMBER,VEC2,validate_wire
from .placement_program_contracts import name_review
from .assembly_taxonomy import vocabulary
from .anchored_scm_contracts_v1 import digest
from . import view_space_objects as charts

KIND='functional_taxonomy_projection_camera_charts_v9_1'
PARENTS={'F':[],'C':['F'],'X':['C']}
CONTEXT={'F':['RGB','O'],'C':['F','O'],'X':['O','camera']}
POINTS={'bottom':-.5,'center':0.,'top':.5}
FUNCTIONAL=obj(dict(scene_use=STRING,visual_basis=arr(obj(dict(cue=STRING,observed_ids=arr(STRING)))),unseen_organization=STRING))


def semantic_schema():
    # A model label is a hint, not the taxonomy authority. Known names are mapped
    # by the dictionary first; unsupported known names get a per-item receipt.
    return obj(dict(key=STRING,name=STRING,category_label=STRING,
                    function=STRING,placement_note=STRING))


def geometry_schema(hfov):
    alignment=obj(dict(reference_id=STRING,reference_point=dict(enum=list(POINTS)),target_point=dict(enum=list(POINTS)),offset_m=NUMBER))
    free=obj(dict(kind=dict(const='free'),view_side=dict(enum=['left','right','rear']),along_m=NUMBER,
        clearance_m=dict(type='number',exclusiveMinimum=0),y=dict(oneOf=[NUMBER,alignment])))
    supported=obj(dict(kind=dict(const='on_top'),support_ref=STRING,offset_xz=VEC2),required=['kind','support_ref'])
    return obj(dict(size_m=boxes.SIZE,yaw_deg=NUMBER,placement=dict(oneOf=[free,supported]),facing_ref=dict(type=['string','null'])),
               required=['size_m','yaw_deg','placement'])


def output_schema(stage,inputs):
    if stage=='functional_organization':return FUNCTIONAL
    if stage in ('hidden_inventory','inventory_identity_review'):return obj(dict(new_objects=arr(semantic_schema())))
    geom=geometry_schema(inputs['B']['hfov'])
    if stage=='world_layout':return obj(dict(objects=arr(obj(dict(key=STRING,geometry=geom)))))
    if stage=='content_extension':
        properties=deepcopy(semantic_schema()['properties']);properties['geometry']=geom
        return obj(dict(additions=arr(obj(properties)),updates=arr(obj(dict(key=STRING,geometry=geom))),assessment=STRING))
    raise ValueError('Unknown stage '+stage)


def functional_answer(value,observed):
    validate_wire(value,FUNCTIONAL);known={o['track_id'] for o in observed['objects']}
    for evidence in value['visual_basis']:
        if set(evidence['observed_ids'])-known:raise ValueError('Visual evidence must reference actual O IDs; image-only cues use []')
    return deepcopy(value)


def semantic_rows(rows,observed,previous=(),excluded=None):
    fixed={o['track_id'] for o in observed['objects']};used=fixed|{o['id'] for o in previous}
    reserved={o['original_key'] for o in previous}|used;seen=set();result=[];index=0
    labels={v:int(k) for k,v in vocabulary()['categories'].items()}
    for row in rows:
        validate_wire(row,semantic_schema());key=row['key']
        if key in reserved or key in seen:raise ValueError('New inventory key must identify a distinct NEW instance: '+key)
        seen.add(key)
        while f'hidden_{index:03d}' in used:index+=1
        oid=f'hidden_{index:03d}';used.add(oid);index+=1
        decision=name_review(row['name'])
        if decision['status']=='excluded':
            if excluded is not None:excluded.append(dict(proposal_id=oid,original_key=key,name=row['name'],declared_label=row['category_label'],
                outcome='outside_current_object_vocabulary',decision=decision,geometry_removal=False))
            continue
        if decision['status']=='needs_name':raise ValueError('Inventory requires a specific name: '+row['name'])
        declared=labels.get(row['category_label'])
        cid=decision['category_id'] if decision['status']=='mapped' else declared
        if cid not in ELIGIBLE:raise ValueError('Unknown noun needs an exact training label: '+row['name']+'; supplied '+row['category_label'])
        mapping=dict(name=row['name'],declared_label=row['category_label'],declared_id=declared,category_id=cid,
            source=decision.get('category_source') if decision['status']=='mapped' else 'model_training_label_unverified',
            dictionary_decision=decision,corrected_by_dictionary=cid!=declared)
        result.append(dict(id=oid,original_key=key,name=row['name'],category_id=cid,function=row['function'],
            placement_note=row['placement_note'],mapping_audit=mapping))
    return result


def ambiguous_inventory_groups(objects):
    grouped={}
    for o in objects:
        signature=tuple(' '.join(o[k].casefold().split()) for k in ('name','function','placement_note'))
        if 'geometry' in o:signature=signature+(digest(o['geometry']),)
        grouped.setdefault(signature,[]).append(o['id'])
    return [dict(name=k[0],function=k[1],placement_note=k[2],ids=ids) for k,ids in grouped.items() if len(ids)>1]


def inventory_answer(value,observed,require_distinction=False):
    validate_wire(value,output_schema('hidden_inventory',{}))
    excluded=[];objects=semantic_rows(value['new_objects'],observed,excluded=excluded)
    ambiguous=ambiguous_inventory_groups(objects)
    if require_distinction and ambiguous:raise ValueError('Repeated semantic slots lack distinct instance/placement intent: '+str(ambiguous))
    return dict(objects=objects,excluded_objects=excluded,ambiguous_instance_groups=ambiguous)


def identity_answer(value,observed,previous):
    result=inventory_answer(value,observed,require_distinction=True)
    ambiguous={ref for group in previous['ambiguous_instance_groups'] for ref in group['ids']}
    retained={o['original_key']:o for o in result['objects']}
    for old in previous['objects']:
        if old['id'] in ambiguous:continue
        if old['id'] not in retained:raise ValueError('Identity review must retain unambiguous instance key '+old['id'])
        current=retained[old['id']]
        if current['category_id']!=old['category_id'] or any(' '.join(current[k].casefold().split())!=' '.join(old[k].casefold().split()) for k in ('name','function')):
            raise ValueError('Identity review cannot replace an unambiguous instance: '+old['id'])
    return result


def _attach(semantic,geometry):
    return dict(semantic,geometry=deepcopy(geometry))


def _resolve(config,observed,local):
    known={o['id'] for o in config['objects']}|{o['track_id'] for o in observed['objects']}
    def resolve(raw):
        answer=local.get(raw,raw)
        if answer not in known:raise ValueError('Unknown layout instance '+raw+'; use the supplied exact IDs/keys')
        return answer
    for o in config['objects']:
        g=o['geometry'];p=g['placement']
        if p['kind']=='on_top':p['support_ref']=resolve(p['support_ref'])
        elif isinstance(p['y'],dict):p['y']['reference_id']=resolve(p['y']['reference_id'])
        if g.get('facing_ref') is not None:
            g['facing_ref']=resolve(g['facing_ref'])
            if g['facing_ref']==o['id']:raise ValueError('An instance cannot face itself')
    # Also evaluate height dependencies here: malformed structure can be repaired
    # at the inference stage, rather than fail later during final export.
    height_values(config,observed)
    return config


def layout_answer(value,observed,inventory,hfov):
    validate_wire(value,output_schema('world_layout',dict(B=dict(hfov=hfov))))
    bank={o['id']:o for o in inventory['objects']};geometries={}
    for row in value['objects']:
        key=row['key']
        if key not in bank or key in geometries:raise ValueError('Layout must define each fixed inventory ID once: '+key)
        geometries[key]=row['geometry']
    if set(bank)!=set(geometries):raise ValueError('Layout omitted fixed inventory IDs '+str(sorted(set(bank)-set(geometries))))
    config=dict(objects=[_attach(o,geometries[o['id']]) for o in inventory['objects']],extension_assessment='not extended yet',
        excluded_objects=deepcopy(inventory.get('excluded_objects',[])))
    return _resolve(config,observed,{})


def extension_answer(value,observed,previous,hfov):
    validate_wire(value,output_schema('content_extension',dict(B=dict(hfov=hfov))))
    config=deepcopy(previous);bank={o['id']:o for o in config['objects']};updated=set()
    for row in value['updates']:
        key=row['key']
        if key not in bank or key in updated:raise ValueError('Update requires one existing NEW ID, never an observed ID: '+key)
        updated.add(key);bank[key]['geometry']=deepcopy(row['geometry'])
    semantics=[{k:v for k,v in row.items() if k!='geometry'} for row in value['additions']]
    excluded=[];additions=semantic_rows(semantics,observed,previous['objects'],excluded)
    raw={row['key']:row for row in value['additions']}
    for semantic in additions:config['objects'].append(_attach(semantic,raw[semantic['original_key']]['geometry']))
    config.setdefault('excluded_objects',[]).extend(excluded)
    if ambiguous_inventory_groups(config['objects']):raise ValueError('Extension repeats instances without distinguishing placement intent')
    config['extension_assessment']=value['assessment']
    # Existing geometry already uses canonical IDs. Only fresh/updated records
    # can contain response-local addition keys; never resolve a stored ID twice.
    subset=dict(objects=[o for o in config['objects'] if o['id'] in updated or o['id'] not in bank])
    local={o['original_key']:o['id'] for o in additions}
    known={o['id'] for o in config['objects']}|{o['track_id'] for o in observed['objects']}
    def resolve(raw):
        ref=local.get(raw,raw)
        if ref not in known:raise ValueError('Unknown extension instance '+raw)
        return ref
    for o in subset['objects']:
        g=o['geometry'];p=g['placement']
        if p['kind']=='on_top':p['support_ref']=resolve(p['support_ref'])
        elif isinstance(p['y'],dict):p['y']['reference_id']=resolve(p['y']['reference_id'])
        if g.get('facing_ref') is not None:
            g['facing_ref']=resolve(g['facing_ref'])
            if g['facing_ref']==o['id']:raise ValueError('An instance cannot face itself')
    height_values(config,observed)
    return config


def height_values(config,observed):
    spec={o['id']:o for o in config['objects']};fixed={o['track_id']:o for o in observed['objects']}
    heights={k:o['center_local_m']['value'][1] for k,o in fixed.items()};visiting=[]
    def size(ref):return spec[ref]['geometry']['size_m'][1] if ref in spec else fixed[ref]['size_aabb_local_m']['value'][1]
    def solve(ref):
        if ref in heights:return heights[ref]
        if ref not in spec:raise ValueError('Unknown vertical reference '+ref)
        if ref in visiting:raise ValueError('Cyclic support/height references: '+' -> '.join(visiting+[ref]))
        visiting.append(ref);g=spec[ref]['geometry'];p=g['placement']
        if p['kind']=='on_top':
            host=p['support_ref'];y=solve(host)+(size(host)+size(ref))/2
        elif isinstance(p['y'],dict):
            a=p['y'];host=a['reference_id']
            y=solve(host)+POINTS[a['reference_point']]*size(host)-POINTS[a['target_point']]*size(ref)+a['offset_m']
        else:y=p['y']
        if not math.isfinite(y):raise ValueError('Nonfinite height')
        heights[ref]=y;visiting.pop();return y
    for ref in spec:solve(ref)
    return heights


def compile_world(observed,config,hfov,image_size):
    heights=height_values(config,observed);compiled=[];chart_audits={}
    for o in config['objects']:
        g=o['geometry'];p=deepcopy(g['placement'])
        if p['kind']=='free':
            actual,_,receipt=charts.realize(dict(size_m=g['size_m'],view_side=p['view_side'],along_m=p['along_m'],
                clearance_m=p['clearance_m'],center_y_m=heights[o['id']],yaw_deg=g['yaw_deg']),hfov)
            x,y,z=actual['center'];chart_audits[o['id']]=receipt
            p=dict(kind='free',azimuth_deg=math.degrees(math.atan2(x,z)),distance_m=math.hypot(x,z),center_y_m=y)
        compiled.append(dict(id=o['id'],category_id=o['category_id'],description=o['name'],reason=o['placement_note'],
            roles=[dict(group=o['function'],role=o['name'])],size_m=g['size_m'],yaw_deg=g['yaw_deg'],placement=p,facing_ref=g.get('facing_ref')))
    state,audit=boxes.compile_world(observed,dict(objects=compiled,observed_roles=[]),hfov,image_size)
    mapping={o['id']:o['mapping_audit'] for o in config['objects']}
    for o in state['objects'][len(observed['objects']):]:o['category_mapping_audit']=deepcopy(mapping[o['track_id']])
    audit.update(category_mapping_audits=mapping,category_corrections=[k for k,v in mapping.items() if v['corrected_by_dictionary']],
        height_expressions={o['id']:o['geometry']['placement'].get('y') for o in config['objects']},
        content_completion_present=bool(config['objects']),layout_quality_verified=False,
        excluded_objects=deepcopy(config.get('excluded_objects',[])),coordinate_chart_audits=chart_audits)
    return state,audit


def inventory_packet(inventory):
    return [dict(key=o['id'],name=o['name'],function=o['function'],placement_note=o['placement_note'],
                 category_label=vocabulary()['categories'][str(o['category_id'])]) for o in inventory['objects']]


def preview_packet(state,audit):
    packet=boxes.preview_packet(state,audit);positions={}
    for o in packet['new_instances']:
        signature=tuple(round(v,6) for v in o['center_m']);positions.setdefault(signature,[]).append(o['id'])
    packet['coincident_new_center_groups']=[ids for ids in positions.values() if len(ids)>1]
    packet['new_center_y_values']={o['id']:o['center_m'][1] for o in packet['new_instances']}
    packet['new_box_y_points']={o['id']:{name:o['center_m'][1]+fraction*o['size_aabb_m'][1] for name,fraction in POINTS.items()} for o in packet['new_instances']}
    levels={}
    for o in packet['new_instances']:levels.setdefault(round(o['center_m'][1],6),[]).append(o['id'])
    packet['shared_new_center_y_groups']=[ids for ids in levels.values() if len(ids)>1]
    packet['all_new_centers_at_camera_level']=bool(packet['new_instances']) and all(abs(o['center_m'][1])<1e-6 for o in packet['new_instances'])
    packet['exclusion_receipts']=audit['excluded_objects']
    return packet
