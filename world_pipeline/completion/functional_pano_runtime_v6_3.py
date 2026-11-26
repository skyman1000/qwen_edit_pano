"""Use the verified v6.1 Qwen backend; explicit no-orientation scene contracts."""
import json

from ..common import read, write
from . import functional_pano_contracts_v6_3 as c
from .functional_pano_runtime_v6_1 import LocalJSON, DeferredLocalJSON, DECODING
from .functional_pano_world_v6 import atomic_write
from .world_generation import image_bytes

# Fresh F/C/review protocol; old completion responses are not reused.
PROFILE='v6_3_typed_membership_full_snapshot'


class Questions:
    def __init__(self,client,out,seed,observed):
        self.client,self.out,self.seed,self.observed=client,out,seed,observed
        (out/'calls').mkdir(parents=True,exist_ok=True)

    def __call__(self,stage,instruction,inputs,validator,budget,image):
        schema=c.schema_for(stage,self.observed)
        prompt=instruction+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(schema,ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(inputs,ensure_ascii=False,allow_nan=False)
        from .functional_pano_world_v6 import c as legacy
        signature=legacy.digest(dict(prompt=prompt,seed=self.seed,budget=budget,decoding=DECODING,
            image=image_bytes(image).hex(),profile=PROFILE))
        cache=self.out/'calls'/(stage+'.accepted.json')
        def validate(raw):c.wire(raw,schema);return validator(raw)
        if cache.exists():
            saved=read(cache)
            if saved['input_sha256']!=signature or saved['value_sha256']!=legacy.digest(saved['value']):
                raise ValueError('Checkpoint input/value changed: '+stage)
            return validate(saved['value'])
        directory=self.out/'calls'/stage;directory.mkdir(exist_ok=True);n=1
        while (directory/f'attempt_{n:03d}').exists():n+=1
        directory=directory/f'attempt_{n:03d}';directory.mkdir();current=prompt
        for attempt in range(2):
            raw=None;path=directory/(stage+('_corrected' if attempt else '')+'.txt')
            print(json.dumps(dict(stage=stage,attempt=attempt+1,profile=PROFILE)),flush=True)
            try:
                raw=self.client.ask(image,current,path,seed=self.seed,max_tokens=budget)
                gen=path.with_suffix('.generation.json')
                if gen.exists() and read(gen).get('finish_reason')=='length':raise ValueError('Unfinished response reached token limit')
                result=validate(raw)
                atomic_write(cache,dict(input_sha256=signature,value=raw,value_sha256=legacy.digest(raw),
                    error_feedback_protocol=c.PROTOCOL))
                return result
            except (ValueError,KeyError,TypeError) as exc:
                error=type(exc).__name__+': '+str(exc)
                write(path.with_suffix('.validation.json'),dict(error=error))
                if attempt or raw is None or 'token limit' in str(exc).lower():raise
                current=prompt+'\nCorrect this SAME configuration, returning complete root fields. '
                current+='Keep stable instance IDs; choose only the provided allowed categories. '
                current+='Groups express membership, physical IDs are members/parents, never group coordinate frames. '
                current+='Use center_m for an absolute camera position, offset_m for a physical-parent relative position, '
                current+='or on_top for a genuine approximate support. No yaw, description or group_ref field exists. '
                current+='Do not remove objects to pass, repeat an inventory as new instances, or insert zero defaults.\n'
                current+=json.dumps(dict(error=error,invalid_response=raw),ensure_ascii=False,allow_nan=False)


F_PROMPT='''Abduce ONE compatible functional organization of the surrounding indoor 360-degree space
from this ORIGINAL partial RGB and frozen predicted O in B. The local image is a sector, not a complete
inventory. Explain the likely use and ordinary unseen continuation without inventing a precise resident,
adjacent unrelated room or unsupported biography. Preserve visual evidence separately from assumptions.
Return scene_use,visual_basis,unseen_organization,activity_groups,assumptions,visible_omissions as specified.
Only original observed IDs may be evidence references. Original cues missed by O use [] references.
Empty O is valid: reason from the original image. Imagined objects never become original visual evidence.
Describe a furnished surrounding world rather than only minimum repairs to photographed activities.
Do not give a furniture quota, directions quota, probabilities, multiple worlds or room shell. No orientation.
'''

FORMAT='''
Return world_reason,groups,objects. Each group has key,activity,reason,function_ref,members:[{ref,role}].
function_ref is an F.activity_groups zero-based index or null for compatible ordinary contents.
members is the ONLY membership source. Use exact obs_/hidden_ physical IDs or new object keys there.
Do not output an object-level group_ref. A group is an activity composition, never physical geometry.
Each NEW physical object has key,category_id,role,size_m,placement. There is NO description or yaw field.
Program derives the displayed name from the chosen training category, never from free-form prose.
Choose ONLY from DATASET_OBJECT_CLASSES. furniture/objects/misc are excluded. Unsupported belongings such
as cups or books cannot be substituted into a wrong class or smuggled in as a table/plant/cushion.
Supported richness can include distinct compatible furnishings and useful details from allowed classes.
One box is ONE physical instance, not 'a seating group' or an entire region. Similar classes can have
multiple genuine instances with different roles/locations. Reference an existing instance instead of
recreating it. Keep object roles short; put the composition's purpose in its group's reason.
size_m is FULL camera-axis AABB [X width,Y height,Z depth], metres, never intrinsic rotated dimensions.
Camera origin is the original camera; X right, Y image up, Z forward. Positive Z can be visible, occluded
or unseen beyond the local sector: not all inferred objects must be behind the camera. O is immutable.
Choose ONE placement:
 {mode:center,center_m:[x,y,z]}: direct centre in the original camera frame; use this for independent
 furniture roots and wall objects without a suitable physical anchor. This is not a group coordinate.
 {mode:offset,parent_ref:physical_ID_or_key,offset_m:[dx,dy,dz]}: centre = parent's FINAL centre + offset,
 in CAMERA axes. Use for members beside/above an actual physical anchor; no rotation is applied.
 {mode:on_top,parent_ref:physical_ID_or_key,offset_xz_m:[dx,dz]}: program computes centre Y from the
 parent's camera-Y AABB top, and X/Z from its final centre + offsets. Use only a genuine approximate
 surface support, not mirror-above-fireplace, inside a shelf, or an invented floor/wall support.
Parent refs must point to physical instances, never group keys. Choose distinct offsets for independent
items on the same host. A root needs no support tree. Estimated O/unknown gravity make support approximate.
Use O and image scale to choose plausible surrounding distances and sizes, without assuming room edges.
Plan each composition jointly in the camera frame, leaving usable space; don't reuse a default centre
or pile independent furniture at the camera. Exact precision is unnecessary. No enforced room boundary,
direction quota, global minimum radius, furniture template or automatic overlap-based object rejection.
'''

C_PROMPT='''Construct ONE richly furnished, reasonably complete surrounding 360-degree object world
compatible with F, original RGB and O. Infer useful compositions and ordinary supported details jointly,
not just essential items absent from the photograph. Existing furniture already serving an activity
does not imply the unseen area is empty. O may be empty; use the original visual context and one
coherent hypothesis. Keep assumptions plausible and related to this space, not arbitrary adjacent rooms.
Make existing/new physical membership explicit. For multiple same-class objects choose distinct roles
and positions. Do not copy photographed instances into the unseen area. New unregistered visual cues
may be estimated at their actual plausible camera location, never displaced behind the camera to pass.
''' + FORMAT

R_PROMPT='''Review and revise THIS SAME world using ORIGINAL RGB, F/O, compiled XYZ/size and the XZ
hypothesis diagram. The diagram is predicted state, never original evidence. Inspect completeness of
the unseen continuation, distinct identities, category legitimacy, usable grouping, camera proximity,
and intended support. Richness means distinct compatible instances and combinations, not repeating the
same inventory or adding unsupported-class belongings. Approximate AABB overlaps are diagnostic proxies.
Return ONE COMPLETE revised configuration with world_reason,groups,objects,aliases, not additions or patches.
The output REPLACES the inferred configuration; it is never appended. Retain each existing inferred
instance by using its EXACT hidden_ ID as key, even when changing its size/location. For new distinct
instances choose fresh local keys. Existing groups can retain their grp_ key. O never appears in objects;
reuse O through members/physical parents. Update group membership to refer to final instance IDs/keys.
Every prior inferred ID must remain, unless explicitly identified as the SAME physical instance via
aliases:[{duplicate_id,canonical_id,reason}]. A same category or overlapping box alone is not identity.
An aliased duplicate may be omitted; references will follow its canonical instance. Empty aliases is []
when no identity merge is justified. Do not omit inconvenient objects, duplicate rows, or rename an
existing instance as a fresh one. One finite revision only; no alternate worlds or quantity requirement.
''' + FORMAT
