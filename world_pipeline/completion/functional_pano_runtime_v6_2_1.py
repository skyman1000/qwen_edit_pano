"""Use the verified v6.1 Qwen backend; explicit no-orientation scene contracts."""
import json

from ..common import read, write
from . import functional_pano_contracts_v6_2_1 as c
from .functional_pano_runtime_v6_1 import LocalJSON, DeferredLocalJSON, DECODING
from .functional_pano_world_v6 import atomic_write
from .world_generation import image_bytes

# First-request prompts, schemas and semantics are unchanged. Validated v6.2
# checkpoints remain reusable; only feedback for rejected responses changes.
from .functional_pano_runtime_v6_2 import PROFILE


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
                current=prompt+'''\nCORRECT THE SAME RESPONSE. Return one complete JSON object with the
same root fields, never JSON paths/edits. The error and invalid response follow. Correct every
instance of that error while preserving compatible contents. Do not drop objects to pass, invent
observed references, default all coordinates to zero, or turn the world into an empty substitute.
An unsupported specific class must use its appropriate existing dataset broad class, never null.
Groups are not physical parents. A support parent is another physical instance. Empty O is valid.
group_ref must be a FUNCTIONAL GROUP key/ID or null, never an obs_/hidden_ physical ID.
Use the enum choices reported for each failing group_ref. Keep a correct physical support ID
in placement.parent_ref; changing group membership must not change that support parent.
Placement errors refer to the branch selected by your mode: mode=view requires view_side
left/right/rear; front is unsupported. mode=on_top needs a real support parent and offset_xz_m.
Do not arbitrarily move an originally photographed cue behind the camera or invent a support
relationship just to satisfy the schema. Correct the intended hypothesis and placement together.
No yaw or facing fields exist. Use the provided final instance IDs when reusing/updating the world.
'''+json.dumps(dict(error=error,invalid_response=raw),ensure_ascii=False,allow_nan=False)


F_PROMPT='''From this ORIGINAL LOCAL indoor RGB and fixed estimated O, abduce ONE compatible functional
organization of the surrounding 360-degree space. The observation is a partial sector, not a complete
inventory. Use original visual cues and ordinary indoor knowledge to explain how this sector fits into
plausible unseen furnishings and everyday use. Record original evidence separately from assumptions.
Do not infer a specific adjacent workshop/bedroom from a doorway alone, or invent a resident biography.
Return scene_use,visual_basis,unseen_organization,activity_groups,assumptions,visible_omissions.
visual_basis has observed_ids and cue; activity_groups has activity,organization,observed_anchor_ids.
IDs must come from B.observed. Cues missed by the observer use []. O may be empty: use the original
image with [] references, and still infer one reasonable surrounding organization. An unseen object
does not require its own visual evidence, but remains a hypothesis. Do not use imagined objects as
original evidence. No probabilities, multiple worlds, room shell or required quantity. No orientation.
'''

FORMAT='''
Groups are FUNCTIONAL MEMBERSHIP, not coordinate frames. Each group has key,activity,reason,function_ref,
members:[{ref,role}]. function_ref is the zero-based F.activity_groups index or null for compatible
ordinary contents. members may reference observed/shared existing instances, or new object local keys.
Each NEW inferred instance occurs once in objects. It has key,category_id,description,group_ref,role,
reason,size_m,placement. Program assigns stable IDs. Local keys are unique labels within this response;
do not invent observed IDs or copy an exact existing ID as a new key. group_ref is a group key/ID or null.
Choose category_id from DATASET_OBJECT_CLASSES, never null. Use an appropriate existing broad class
if no specific class exists, retaining a concrete description. Rooms and activities are not objects.
size_m is the FULL camera-axis AABB [X width,Y height,Z depth] in metres, NOT intrinsic oriented size.
There is no yaw, rotation, facing or look-at field. Do not rotate dimensions later.
Choose ONE placement:
 mode=view: view_side is left/right/rear; along_m,clearance_m,center_y_m are finite metre values.
 These are the SAME v6 ORIGINAL camera charts, not walls or the object's own frame. For rear,
 along_m is camera X and clearance_m>=0 is the surface gap behind camera Z=0. For left/right,
 along_m is camera Z and clearance_m>=0 is the lateral gap beyond the photographed frustum.
 The program accounts for the full AABB when calculating XYZ. clearance is NOT centre distance.
 Choose each furniture root's intended location, not repeated zero gaps/along values by default.
 centre Y is image-up relative to the camera: negative below camera, positive above, not height
 above a known floor. Plausible approximate sizes/positions suffice; no exact floor/walls are known.
 mode=on_top: parent_ref is an exact physical instance ID/local key; offset_xz_m:[dx,dz] is in camera
 axes. Program uses the parent's final centre and top to calculate this item's centre exactly once.
 Use this for meaningful approximate surface support, not for every item or inside-shelf containment.
 Different belongings on one host need different chosen surface positions. Groups are never parents.
 Root furniture can remain independent. Relationships are optional; they must describe the chosen use.
'''

C_PROMPT='''Infer ONE reasonably complete and richly furnished surrounding 360-degree object world from
F, the attached ORIGINAL RGB and frozen partial O in B. Ordinary unseen furniture and everyday items
may exist even when photographed activities already work. Choose contents jointly as useful compatible
compositions, not an independent noun list or a minimum deficit repair. Do not follow a fixed furniture
template or quantity/direction quota. Consider furniture-scale organization and useful everyday items
together, guided by F. A valid unseen combination may be hypothetical; do not require observed anchors.
Use existing O members by reference when they already play a role. If a second same-class object is
proposed, explain its distinct role/location in this one world. Do not relist a photographed instance
as a new one behind the camera. O may be empty: its absence does not mean there is no visual evidence.
An original visual cue not localized in O can be estimated as an inferred instance in its photographed
sector only where the supported chart/support placement can express it; do not move it to the rear.
Concentrate new independent compositions on the unseen continuation. Do not add arbitrary adjacent rooms.
Return world_reason,groups,objects. Related members refer to the SAME physical instance instead of
creating another geometry record. Clear group membership should express which F activity is served.
''' + FORMAT

R_PROMPT='''Review THIS SAME compiled surrounding world using original RGB, F/B, actual XYZ/size and XZ
hypothesis plot. ORIGINAL RGB is evidence; XZ is a visualization of predictions, never new evidence.
Check whether a reasonably complete unseen continuation is represented, not just whether visible
activities work. Additional content is welcome if it introduces genuine distinct instances or useful
compositions. No amount is required. Reusing an existing member means referencing its ID, not outputting
its record again as new. All existing inferred instances persist unless an explicit identity alias is
declared. A same category/name alone is NOT the same physical object. Check exact-record candidates
against physical identity. Check actual coordinates, camera proximity, grouping and support intentions;
AABB overlap is only a proxy, not a reason to delete objects. Make finite local corrections to inferred
objects. O and camera are frozen, including approximate observed positions and sizes.
Return review_notes,additional_groups,additional_objects,updates,aliases.
additional_groups/objects follow the supplied schema and FORMAT below. Use existing grp_/hidden_/obs_
IDs for existing things; new additions use fresh local keys from THIS response. No need to repeat an
existing object in additional_objects to put it in a group's members. updates has id,reason plus the
fields actually changed: category_id,description,group_ref,role,size_m,placement. Updates are ONLY for
inferred instances. To keep an instance, do nothing. aliases contains duplicate_id,canonical_id,reason
only for the SAME physical identity; no geometry is removed for proximity or overlap. Do not replace
the whole world with a shorter list. Express stated surface support with the actual parent instance,
not prose alone. Do not force an unknown floor, gravity, support tree or exact room boundary.
''' + FORMAT
