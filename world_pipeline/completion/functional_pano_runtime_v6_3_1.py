"""Use the verified v6.1 Qwen backend; explicit no-orientation scene contracts."""
import json

from ..common import read, write
from . import functional_pano_contracts_v6_3_1 as c
from .functional_pano_runtime_v6_1 import LocalJSON, DeferredLocalJSON, DECODING
from .functional_pano_world_v6 import atomic_write
from .world_generation import image_bytes
from .functional_pano_runtime_v6_3 import PROFILE as OBSERVATION_PROFILE

# Fresh F/C/review protocol; old completion responses are not reused.
PROFILE='v6_3_1_explicit_delta_class_labels'


class Questions:
    def __init__(self,client,out,seed,observed):
        self.client,self.out,self.seed,self.observed=client,out,seed,observed
        (out/'calls').mkdir(parents=True,exist_ok=True)

    def __call__(self,stage,instruction,inputs,validator,budget,image):
        schema=c.schema_for(stage,self.observed)
        prompt=instruction+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(schema,ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(inputs,ensure_ascii=False,allow_nan=False)
        from .functional_pano_world_v6 import c as legacy
        profile=OBSERVATION_PROFILE if stage=='functional_organization' else PROFILE
        signature=legacy.digest(dict(prompt=prompt,seed=self.seed,budget=budget,decoding=DECODING,
            image=image_bytes(image).hex(),profile=profile))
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
            print(json.dumps(dict(stage=stage,attempt=attempt+1,profile=profile)),flush=True)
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
                current+='Return new_objects, not a complete observed-object inventory. O stays read-only. '
                current+='Choose category LABELS from ALLOWED_NEW_CATEGORIES; do not return numeric category_id. '
                current+='For unsupported candidates choose a different plausible allowed object or omit an unsupported '
                current+='candidate before initial acceptance; never relabel a vase/book as another physical category. '
                current+='Groups express membership, physical IDs are members/parents, never group coordinate frames. '
                current+='Use center_m for an absolute camera position, offset_m for a physical-parent relative position, '
                current+='or on_top for a genuine approximate support. No yaw, description or group_ref field exists. '
                current+='Retain existing hidden IDs in review; do not echo obs_ rows or insert zero defaults. '
                current+='Each placement chain needs an absolute center root or a frozen observed anchor; no mutual offsets.\n'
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
OUTPUT SCOPE IS DELTA ONLY: new_objects contains inferred physical instances, NEVER obs_ records.
B.observed is READ-ONLY reference context, not a list to complete or rewrite. Even observed generic
categories remain frozen in O; exclusion of generic classes applies only to newly inferred instances.
The program supplies O and builds G_full=O UNION inferred(new_objects). You predict only the latter.
Each new_objects row: key,category,role,size_m,placement. category is an EXACT allowed class LABEL
from ALLOWED_NEW_CATEGORIES, not a number or a synonym. Program looks up its pinned integer ID.
One row is one physical instance. No description, yaw, rotation or object-level group_ref exists.
Group fields: key,activity,reason,function_ref,members:[{ref,role}]. function_ref is an F.activity_groups
index or null. members may reference obs_ IDs, existing hidden_ IDs or new local keys. Groups are
functional membership, never coordinate frames. Reuse a physical instance by reference, not another row.
size_m is FULL camera-axis AABB [width,height,depth] in metres. Original camera axes are X right,
Y image up, Z forward. No known floor or room boundary. Choose plausible approximate geometry.
Placements:
 {mode:center,center_m:[x,y,z]} gives an absolute camera-frame centre for an independent root.
 {mode:offset,parent_ref:physical_ref,offset_m:[dx,dy,dz]} adds a CAMERA-axis offset to the final
 centre of a concrete parent; use it for beside/above relations, without rotation.
 {mode:on_top,parent_ref:physical_ref,offset_xz_m:[dx,dz]} uses the parent's AABB top as approximate
 support. Do not use it for merely 'above', inside shelving, or invented floor/wall support.
Every chain must terminate at a mode=center root or an observed ID. Never use reciprocal offsets.
For initial new objects reference local keys, not guessed future hidden_ numbers. Use stable hidden_
IDs only when supplied in WORLD. Groups are never placement parents. Root furniture can be independent.
'''

C_PROMPT='''Predict ONE furnished, coherent continuation around the ORIGINAL partial RGB and fixed O.
F explains plausible use; choose useful compatible functional compositions and distinct furnishings
for unseen space on the sides and behind as appropriate. Photographed activities already working does
not imply surrounding space is empty. No object count or direction quota. Empty O is valid; use RGB.
Return world_reason,groups,new_objects. Existing O can satisfy roles through group members, but its
objects must NOT appear in new_objects. Do not merely restate the image or invent unrelated rooms.
Choose richness from allowed categories; unsupported-class belongings cannot be smuggled into another
class. Ordinary unseen compositions may be hypotheses without direct proof of every individual item.
''' + FORMAT

R_PROMPT='''Revise THIS SAME inferred continuation using ORIGINAL RGB, F, read-only B.observed,
WORLD.configuration and WORLD.inferred_actual_objects. The XZ diagram is a prediction, never evidence.
Return world_reason,groups,new_objects,aliases. This is the COMPLETE revised INFERRED list only,
not the complete G_full inventory. NEVER copy obs_ records into new_objects. The program retains O.
Retain each existing inferred instance with its exact hidden_ ID as key. New distinct instances get
fresh local keys. Existing groups may retain grp_ keys. This snapshot replaces, never appends to, C0.
Review genuinely missing compatible furnishings, identity duplicates, usable grouping and actual XYZ.
A same class or AABB overlap alone is not physical identity. aliases:[{duplicate_id,canonical_id,reason}]
is only for the SAME physical instance; an aliased duplicate may be omitted, otherwise retain prior IDs.
Keep aliases=[] when no merge is justified. No orientation, room shell, quotas or extra world samples.
''' + FORMAT
