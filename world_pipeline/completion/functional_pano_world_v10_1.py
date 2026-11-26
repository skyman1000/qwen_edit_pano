"""v10.1: explicit repair tasks and provenance-checked recovery of v10 stages.

Only generate loads Qwen. Observation extraction is reused, never rerun here.
Frozen v6 modules and outputs are never modified. No panorama adapter is used.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import traceback
from unittest.mock import patch

from PIL import Image

from ..common import ROOT, read, rows, sha, validate_new_output, write
from . import functional_pano_contracts_v10_1 as c
from . import functional_pano_world_v6 as v6
from . import world_generation as provider
from .assembly_taxonomy import VOCABULARY, vocabulary
from .category_bridge import MAPPING
from .organized_local_world import observed_source
from .functional_pano_visual_v10 import review_image

META = 'functional_pano_v10_1_run.json'
SCRIPT = ROOT/'qwen_edit_pano/scripts/complete_functional_pano_world_v10_1.sh'
GREEDY = dict(v6.GREEDY)
atomic_write = v6.atomic_write
safe_scene = v6.safe_scene
make_context = v6.make_context
saved_summary = v6.saved_summary
run_lock = v6.run_lock


def sources():
    paths = [p for p in (ROOT/'qwen_edit_pano/world_pipeline').rglob('*.py') if not p.name.startswith('test_')]
    return {str(p):sha(p) for p in sorted(paths+[SCRIPT,VOCABULARY,MAPPING])}


class GreedyLocalJSON(provider.MatchedLocalJSON):
    generation_profile = c.KIND+'_greedy'
    def ask(self, image, prompt, path, **kwargs):
        with patch.object(provider, 'MATCHED_OPTIONS', GREEDY):
            return super().ask(image, prompt, path, **kwargs)


class DeferredLocalJSON:
    def __init__(self, model): self.model, self.client = model, None
    def ask(self, *args, **kwargs):
        if self.client is None: self.client = GreedyLocalJSON(self.model)
        return self.client.ask(*args, **kwargs)


def prepare(root, source, selected=None, model=None, seed=3407, functional_override=None):
    root = validate_new_output(root); source = Path(source).resolve()
    if (source/'plan.json').exists() and (source/'buildings').is_dir():
        original = read(source/'plan.json'); records = rows(source/'inputs.jsonl')
        schedule = [dict(id=s['id'], building=s['building'], hfov=s['hfov_degrees'],
                         image_sha256=s['local_sha256'], split=s.get('split', 'unspecified'),
                         source_suite=str(source/'buildings'/s['building']/'observations')) for s in records]
        source_files = [source/'plan.json', source/'inputs.jsonl']
    else:
        original = read(source/'suite.json')
        schedule = [dict(s, source_suite=str(source)) for s in original['scenes']]
        source_files = [source/'suite.json']
    if selected:
        missing = set(selected)-{s['id'] for s in schedule}
        if missing:
            raise ValueError('Unscheduled scene IDs: '+str(sorted(missing)))
        schedule = [s for s in schedule if s['id'] in selected]
    if not schedule or len({s['id'] for s in schedule}) != len(schedule):
        raise ValueError('Schedule empty or contains duplicate scene IDs')
    overrides = None
    if functional_override is not None:
        functional_override = Path(functional_override).resolve()
        overrides = read(functional_override)
        if not isinstance(overrides, dict) or set(overrides)-{s['id'] for s in schedule}:
            raise ValueError('Functional override is a JSON mapping from selected scene IDs to F objects')
        source_files.append(functional_override)
    model = str(model or original['local_model']); bindings = []; ready = []; blocked = []
    for s in schedule:
        safe_scene(s['id'])
        source_suite = Path(s['source_suite']); source_files.append(source_suite/'suite.json')
        try:
            obs, observed = observed_source(source_suite, s)
            config = read(obs/'experiment.json')
            if config['id'] != s['id'] or not 0 < config['hfov'] < 180:
                raise ValueError('Observation ID/HFOV mismatch')
            if sha(obs/'input.png') != s['image_sha256']:
                raise ValueError('Schedule image differs from the bound observation')
            with Image.open(obs/'input.png') as im:
                if list(im.size) != config['image_size']:
                    raise ValueError('Observation image dimensions mismatch')
            required = ['input.png', 'experiment.json', 'qwen/observer2d/G_2d.json',
                        'qwen/observer2d/summary.json', 'qwen/observer2d/grounding.json',
                        'qwen/observer3d/G_obs.json', 'qwen/observer3d/summary.json', 'qwen/observer3d/config.json']
            files = {rel: sha(obs/rel) for rel in required}
            bindings.append(dict(scene=s['id'], source=str(obs), files=files,
                                 observed=len(observed['objects'])))
            ready.append(s['id'])
        except (ValueError, KeyError, FileNotFoundError) as exc:
            blocked.append(dict(scene=s['id'], error=type(exc).__name__+': '+str(exc)))
        if overrides is not None and s['id'] in overrides and s['id'] in ready:
            c.functional_answer(overrides[s['id']], observed)
    root.mkdir(parents=True)
    write(root/'suite.json', dict(kind=c.KIND, local_model=model, seed=seed, scenes=schedule,
                                 worlds_per_scene=1, ready=ready, blocked=blocked))
    for binding in bindings:
        dest = root/'scenes'/binding['scene']/'observation'; dest.mkdir(parents=True)
        for rel in binding['files']:
            target = dest/rel; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(binding['source'])/rel, target)
    write(root/META, dict(kind=c.KIND, source_sha256=sources(), suite_sha256=sha(root/'suite.json'),
        input_sha256={str(p): sha(p) for p in set(source_files)}, observation_bindings=bindings,
        decoding=GREEDY, training_performed=False, probabilities_estimated=False, world_sampling_used=False,
        image_use='same_local_RGB_for_functional_abduction_joint_configuration_and_one_compiled_world_review', adapter_connected=False,
        construction_semantics='conditional_hidden_world_simulator_not_identified_real_world_causal_model',
        functional_override_file=str(functional_override) if functional_override else None))
    write(root/'model_structure.json', dict(parents=c.PARENTS, fixed_context=c.CONTEXT,
        structural_equations={'F': 'one visually abducted functional organization',
                              'C': 'shared instances and executable group placement, followed by one compiled review',
                              'X': 'deterministic primary placement, final facing/AABB, unified residual checks'},
        abduction='(RGB,estimated_O) -> one F; inference, not physical causation',
        U='fixed semantic policies, greedy decoding, seed and deterministic coordinate compilation; not inferred true-world noise',
        causal_structure_identified=False, probability_model_fitted=False))
    check(root)
    return dict(status='prepared_no_model_calls', root=str(root), scheduled=len(schedule),
                ready=len(ready), blocked=len(blocked))


def check(root):
    root = Path(root).resolve(); meta = read(root/META)
    if meta.get('kind') != c.KIND:
        raise ValueError('Bound implementation changed; prepare a NEW run directory')
    # A new, unrelated version file must not invalidate a frozen run. Verify
    # every bound file's CONTENT, not equality to a growing directory listing.
    for path, expected in meta['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Bound implementation changed: '+path)
    if sha(root/'suite.json') != meta['suite_sha256']:
        raise ValueError('Schedule changed')
    for path, expected in meta['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Bound input changed: '+path)
    for b in meta['observation_bindings']:
        for base in (Path(b['source']), root/'scenes'/b['scene']/'observation'):
            for rel, expected in b['files'].items():
                if sha(base/rel) != expected:
                    raise ValueError('Frozen observation changed: '+str(base/rel))
    for path, expected in meta.get('recovery', {}).get('bindings', {}).items():
        if sha(path) != expected: raise ValueError('Recovered source/provenance changed: '+path)
    return read(root/'suite.json')



class Questions:
    """A schema repair is a separate text-edit task, not another visual proposal."""
    def __init__(self,client,out,seed):
        self.client,self.out,self.seed=client,out,seed
        (out/'calls').mkdir(parents=True,exist_ok=True)

    def __call__(self,stage,instruction,inputs,validator,budget=2048,image=None,rejected_draft=None):
        schema=c.schema_for(stage,inputs)
        def normal_prompt():
            return instruction+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(schema,ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(inputs,ensure_ascii=False,allow_nan=False)
        def repair_prompt(feedback):
            # Keep identity/geometry context, remove bulky advisory repetitions.
            context={k:v for k,v in inputs.items() if k!='WORLD'}
            if 'WORLD' in inputs:
                context['WORLD']={k:inputs['WORLD'][k] for k in ('configuration','actual_objects')}
            context['REPAIR_CONTEXT']=feedback
            return '''TASK: Correct the INVALID JSON draft for this SAME stage. This is a protocol-edit
request, not a request to repeat the photograph description or start another world. Return ONLY the
corrected stage JSON, not a repair explanation or a REPAIR_CONTEXT envelope. Fix the stated error;
copying the invalid draft unchanged is not a correction. Preserve compatible physical choices.
Group anchors must be one of the exact schema enum values; with empty O the only anchor is camera.
Do not invent observed IDs or make a group depend on its own newly created member.
Distinct objects need unique local keys (for example candle_1,candle_2); rename references consistently.
Existing observed instances use obs_ID membership, not a second new object record.
For a review, keep placement by OMITTING the field, never placement:null. A proven duplicate uses
aliases with exact duplicate_id and canonical_id, not null placement or arbitrary deletion.
group_ref updates are allowed on new instances. If actually changing groups, provide explicit
placement in the destination frame. Do not guess missing coordinates, silently drop invalid rows,
merge same-category instances or default a world to empty. The validated error is authoritative.
STAGE: '''+stage+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(schema,ensure_ascii=False)+'\nINPUTS_JSON:\n'+json.dumps(context,ensure_ascii=False,allow_nan=False)
        signature=c.digest(dict(prompt=normal_prompt(),seed=self.seed,budget=budget,
            image_sha256=provider.image_bytes(image).hex() if image is not None else None,
            rejected_draft=rejected_draft))
        cache=self.out/'calls'/(stage+'.accepted.json')
        if cache.exists():
            saved=read(cache)
            if saved['input_sha256']!=signature or saved['value_sha256']!=c.digest(saved['value']):
                raise ValueError('Checkpoint input or value changed: '+stage)
            return validator(saved['value'])
        attempts=self.out/'calls'/stage;attempts.mkdir(exist_ok=True);counter=1
        while (attempts/f'attempt_{counter:03d}').exists():counter+=1
        attempt_dir=attempts/f'attempt_{counter:03d}';attempt_dir.mkdir()
        feedback=deepcopy(rejected_draft)
        for attempt in range(2):
            editing=feedback is not None
            path=attempt_dir/(stage+('_repair' if editing else '')+'.txt')
            # A second edit gets its own provider cache path as well.
            if path.with_suffix('.request.json').exists() or path.with_suffix('.validation.json').exists():
                path=attempt_dir/(stage+'_repair_2.txt')
            prompt=repair_prompt(feedback) if editing else normal_prompt()
            print(json.dumps(dict(stage=stage,attempt=attempt+1,protocol_repair=editing)),flush=True)
            raw=None
            try:
                raw=self.client.ask(None if editing else image,prompt,path,seed=self.seed,max_tokens=budget)
                generation=path.with_suffix('.generation.json')
                if generation.exists() and read(generation).get('finish_reason')=='length':raise ValueError('Unfinished response reached token limit')
                value=validator(raw)
                atomic_write(cache,dict(input_sha256=signature,value=raw,value_sha256=c.digest(raw)))
                return value
            except (ValueError,KeyError,TypeError) as exc:
                error=type(exc).__name__+': '+str(exc)
                atomic_write(path.with_suffix('.validation.json'),dict(error=error))
                if 'token limit' in str(exc).lower() or attempt:raise
                feedback=dict(error=error,previous_response=raw,
                    previous_raw_text=path.read_text() if raw is None and path.exists() else None)
        raise AssertionError('Unreachable')


FUNCTIONAL_PROMPT = v6.FUNCTIONAL_PROMPT + '''
The six root fields are exactly those in OUTPUT_JSON_SCHEMA; activity_groups is a ROOT array.
All observed references are exact IDs in B.observed. A photo cue omitted by O can use [] plus a
concrete visual description. Never invent an observed ID. Original RGB/O are evidence; hidden
furniture is an assumption, not a new reason to invent another function. Keep the selected
organization broad enough for the evidence; no resident biography or asserted adjacent room.
'''

CONFIG_FORMAT = '''
Match OUTPUT_JSON_SCHEMA. groups and objects jointly describe ONE world.
Each group has key,activity,reason,function_ref,anchor_ref,offset_m,yaw_deg,members.
function_ref is a zero-based index into F.activity_groups or null for other compatible contents.
anchor_ref is "camera" or an exact OBSERVED instance ID. The group centre equals that anchor's
centre plus offset_m in CAMERA axes. For camera, offset_m is the actual group centre [X,Y,Z]
in metres, NOT a clearance from a viewing boundary. yaw_deg is the fixed group layout frame.
members:[{ref,role}] references observed/shared instances; each newly defined object's primary
group/role is registered automatically. Do not generate another object to fill an observed role.
Each NEW object has key,category_id,description,reason,group_ref,role,size_m,yaw_deg,placement,
facing_ref. group_ref is a group key/ID or null for an ungrouped standalone item. Define a physical
instance once; different roles/groups can reference it. Same-category distinct instances are legal.
category_id is selected FIRST from DATASET_OBJECT_CLASSES. Keep concrete subtype in description.
Rooms/zones are not physical objects. size_m is FULL intrinsic [width,height,depth] in metres.
yaw_deg is relative to its fixed group yaw, or camera yaw when group_ref=null.
Placement has exactly ONE of these forms:
 {"mode":"group","offset_m":[x,y,z]}: group centre plus this offset rotated by group yaw.
 {"mode":"relative","parent_ref":"instance","frame":"camera","offset_m":[dx,dy,dz]}:
 parent centre plus an explicit offset. frame may be "group" to rotate it by the FIXED group yaw.
 {"mode":"on_top","parent_ref":"instance","frame":"camera","offset_xz_m":[dx,dz]}:
 parent centre XZ plus offset, child bottom at parent's approximate box top. frame may be "group".
 {"mode":"free","center_m":[x,y,z]}: actual camera centre for an UNGROUPED standalone item only.
Use mode=group for a grouped furniture root, then relative/on_top for its related companions.
The parent is a physical instance, not a floor/wall/zone. facing_ref is null or an exact instance
reference, giving a useful front toward it; it changes yaw, NEVER the placement offset frame.
Choose numeric offsets expressing the intended arrangement: left/right companions need distinct
positions; several surface belongings normally occupy different positions on the host. A stacked
arrangement may share XZ but needs its intended vertical placement. Do not default all objects to
the same centre or height. Camera X right, image-up Y, Z forward; 0 yaw faces +Z, +90 faces +X.
Negative Y means below the camera, not below a known floor. Unknown floor, walls, gravity and
support surfaces stay unknown. Do not infer internal shelf planes from the outside AABB alone.
Local keys belong to THIS response; earlier objects/groups use the supplied stable IDs.
'''

CONFIGURATION_PROMPT = '''
From the original LOCAL RGB, fixed O in B and the ONE functional organization F, propose a reasonably
complete furnished continuation around the camera in 360 degrees. Include coherent furniture groups
and plausible everyday belongings, rather than only minimal deficits of visible activities. A usable
observed activity does not mean the unseen space is empty. Choose one overall configuration, no
object quota, direction quota, probability, alternatives or automatic room furniture template.
Jointly decide which physical instances exist, their roles, rough sizes and coarse arrangement.
Use observed IDs in group members when the specific observed instance serves that role. Do not
transplant visible furniture behind the camera, or put a visible detector omission elsewhere.
Distinct hidden instances of a similar class are allowed when they belong to the chosen continuation.
Choose meaningful group centres using the observed metric extents and room-use hypothesis; place
groups around the unseen space where appropriate, not all next to the camera or one observed host.
Preserve functional pairs through executable relative/on_top/facing placement. Use approximate
positions; do not invent a precise room shell or force every object onto a support tree.
Return world_reason,groups,objects. New contents remain hypotheses and cannot become visual evidence.
''' + CONFIG_FORMAT

CONFIGURATION_PROMPT += '''
PROTOCOL CLARIFICATIONS: objects is ONLY the additional hidden inventory, never a reconstruction of
B.observed. Put each already observed candlestick/book/door/etc into members using its exact obs_ID.
If you hypothesize more than one NEW item of the same class, use unique instance keys with suffixes.
allowed_group_anchors lists the complete set of group anchors. New object keys are NEVER group anchors.
When O is empty, camera is the only group anchor; visible cues can still inform F, but unestimated
visible objects must not become invented observed IDs, zero-centre observations or relocated copies.
'''

REVIEW_PROMPT = '''
Review this SAME world after its actual XYZ/yaw/AABB have been compiled. The image LEFT is the original
photograph; RIGHT is a labelled XZ hypothesis plot, NOT additional visual evidence. WORLD.actual_objects
gives actual coordinates and display codes matching the plot; WORLD.configuration has stable IDs.
Check whole surrounding organization, explicit identities, group spacing and ordinary missing contents.
Use numeric relation residuals, coincident centres, camera-inside and overlap candidates to identify
specific problems. AABB overlap is advisory: support/containment and coarse empty volumes are not
automatically real collisions. Visibility overlap alone does not prove a hidden instance impossible.
If several objects collapse onto one point or a claimed relation is not implemented, provide the needed
numeric update; merely saying the world is reasonable does not change it. Correct group anchors or
relative offsets while keeping compatible existing choices. Do not delete objects to make boxes neat,
or shrink to a minimal inventory because observed roles are already satisfied. Do not add for a quota.
Return review_notes,additional_groups,additional_objects,group_updates,object_updates,aliases.
Use [] for any operation not needed. Group updates use stable id,reason and offset_m and/or yaw_deg.
Object updates use stable id,reason and placement/yaw_deg/size_m/facing_ref as needed; only NEW objects
are editable. Additions follow the same schema as the initial proposal; references to existing things
use their stable IDs. aliases merge only the SAME physical instance (new -> known); class/role similarity
alone is not identity. Keep all observed objects and the camera untouched. One review, no alternative
worlds. Geometry remains approximate; uncertain gravity/surfaces cannot be certified by your answer.
''' + CONFIG_FORMAT.replace('groups and objects jointly describe ONE world.',
    'Only additional_groups and additional_objects use the following group/object record formats.')

REVIEW_PROMPT += '''
OPERATION CLARIFICATIONS: object_updates may include group_ref. If it changes, give explicit placement
in the target frame. Keep a field unchanged by omitting it. placement:null is not an operation. If two
IDs denote the SAME physical object, return aliases:[{duplicate_id,canonical_id,reason}] using exact
known IDs, and do not send a null placement to request removal. Same category/proximity is not proof.
'''


def execute(scene, client, seed=3407, functional_override=None, recovered=None):
    observed, context = make_context(scene)
    out = scene/'completion'; out.mkdir(exist_ok=True)
    dest = out/'world_01'; dest.mkdir(exist_ok=True)
    ask = Questions(client, out, seed)
    with Image.open(scene/'observation/input.png') as im: image = im.convert('RGB').copy()
    recovered = recovered or {}
    functional = (c.functional_answer(recovered['F'],observed) if 'F' in recovered else
        c.functional_answer(functional_override, observed) if functional_override is not None else
        ask('functional_organization', FUNCTIONAL_PROMPT, dict(B=context),
            lambda x:c.functional_answer(x, observed), 3072, image))
    classes = {k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE}
    inputs = dict(F=functional, B=context, DATASET_OBJECT_CLASSES=classes,
                  allowed_group_anchors=['camera']+[o['track_id'] for o in observed['objects']])
    def proposal(raw):
        config = c.proposal_answer(raw, observed, functional)
        c.compile_world(observed, config, context['hfov'], context['image_size'])
        return config
    initial = proposal(recovered['proposal']) if 'proposal' in recovered else ask(
        'joint_world_configuration',CONFIGURATION_PROMPT,inputs,proposal,12288,image)
    initial_state, initial_audit = c.compile_world(observed, initial, context['hfov'], context['image_size'])
    folder = out/'initial_world'; folder.mkdir(exist_ok=True)
    atomic_write(folder/'G_full.json', initial_state); atomic_write(folder/'audit.json', initial_audit)
    composite = review_image(initial_state, image, context['hfov'], folder)
    packet = c.preview_packet(initial_state, initial, initial_audit)
    from .assembly_presentation_visual import label_rows
    for row, label in zip(packet['actual_objects'], label_rows(initial_state)): row['display_code'] = label['code']
    def review(raw):
        config = c.apply_review(raw, initial, observed, functional)
        c.compile_world(observed, config, context['hfov'], context['image_size'])
        return deepcopy(raw)
    reviewed = review(recovered['review']) if 'review' in recovered else ask('compiled_world_review',
        REVIEW_PROMPT,dict(inputs,WORLD=packet),review,8192,composite,
        rejected_draft=recovered.get('rejected_review'))
    config = c.apply_review(reviewed, initial, observed, functional)
    state, audit = c.compile_world(observed, config, context['hfov'], context['image_size'])
    state.update(completion_model_variant=c.KIND, functional_structure=functional,
        functional_compositions=audit['functional_memberships'], observed_object_count=len(observed['objects']),
        new_object_count=len(config['objects']), completion_reason=config['world_reason'],
        coverage_notes=reviewed['review_notes'], intended_relations=audit['compiled_relations'],
        world_state_ready=True, world_state_ready_scope='schema_categories_and_finite_approximate_layout',
        semantics_verified=False, physical_validity_verified=False, causal_structure_identified=False)
    trace = dict(kind=c.KIND, parents=c.PARENTS, values=dict(F=functional,C=config),
        initial_configuration=initial, compiled_world_review=reviewed,
        initial_diagnostics=dict(unresolved_relations=initial_audit['unresolved_relations'],
            coincident_centers=initial_audit['coincident_centers'],geometry_advisory=initial_audit['geometry_advisory']),
        B_sha256=c.digest(context), U=dict(seed=seed,decoding=GREEDY,root_F=functional),
        records=[dict(node='F',parents=[],output_sha256=c.digest(functional),
                      origin='revalidated_v10_F' if 'F' in recovered else 'model_internal_F_override' if functional_override is not None else 'visual_abduction'),
                 dict(node='C',parents=['F'],output_sha256=c.digest(config),origin='joint_generation_then_one_compiled_review'),
                 dict(node='X',parents=['C'],output_sha256=c.digest(state),origin='executable_group_layout_and_final_checks')],
        abduction_is_not_RGB_causing_function=True, real_world_counterfactual_claimed=False,
        recovered_source=recovered.get('source'),recovered_stages=[k for k in ('F','proposal','review') if k in recovered],
        causal_structure_identified=False, probabilities_estimated=False, one_world_only=True)
    for name, value in [('G_full.json',state),('final_audit.json',audit),('scm_trace.json',trace)]: atomic_write(dest/name,value)
    summary = dict(status='complete_needs_review',world_exported=True,observed=len(observed['objects']),
        initial_new=len(initial['objects']),content_added=len(reviewed['additional_objects']),new=len(config['objects']),
        duplicate_aliases=len(reviewed['aliases']),group_updates=len(reviewed['group_updates']),
        object_updates=len(reviewed['object_updates']),observed_preserved=True,
        unmapped_observed=len(audit['unmapped_observed_ids']),geometry_removed=0,
        original_view_overlap_ids=audit['geometry_advisory']['blocking_visibility_ids'],
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),
        coincident_center_pairs=len(audit['coincident_centers']),compiled_relations=len(audit['compiled_relations']),
        unresolved_relations=len(audit['unresolved_relations']),one_world_only=True,
        compiled_world_review_executed=True,probabilities_estimated=False,
        semantics_verified=False,physical_validity_verified=False,
        recovered_stages=[k for k in ('F','proposal','review') if k in recovered],
        output_files={name:sha(dest/name) for name in ('G_full.json','final_audit.json','scm_trace.json')})
    atomic_write(out/'summary.json',summary)
    (out/'last_failure.json').unlink(missing_ok=True)
    return summary


def generate(root, backend=None):
    root = Path(root).resolve(); suite = check(root); records = []; client = backend
    meta = read(root/META); override_file = meta.get('functional_override_file')
    overrides = read(override_file) if override_file else {}
    blocked = {x['scene']:x for x in suite['blocked']}
    with run_lock(root):
        for item in suite['scenes']:
            scene = root/'scenes'/item['id']
            if item['id'] in blocked:
                result = dict(status='blocked_observation',world_exported=False,error=blocked[item['id']]['error'])
            else:
                result = saved_summary(scene)
                if result is None:
                    try:
                        if client is None: client = DeferredLocalJSON(suite['local_model'])
                        recovery_file=meta.get('recovery',{}).get('scene_files',{}).get(item['id'])
                        result = execute(scene,client,suite['seed'],overrides.get(item['id']),read(recovery_file) if recovery_file else None)
                    except Exception as exc:
                        out = scene/'completion'; out.mkdir(exist_ok=True)
                        (out/'error.txt').write_text(traceback.format_exc())
                        result = dict(status='failed',world_exported=False,error=type(exc).__name__+': '+str(exc))
                        atomic_write(out/'last_failure.json',result)
            records.append(dict(scene=item['id'],**result)); print(json.dumps(records[-1],ensure_ascii=False),flush=True)
        check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def status(root):
    root = Path(root).resolve(); suite = check(root); records = []
    blocked = {x['scene']:x for x in suite['blocked']}
    for item in suite['scenes']:
        scene = root/'scenes'/item['id']
        if item['id'] in blocked: value = dict(status='blocked_observation',world_exported=False,error=blocked[item['id']]['error'])
        else:
            value = saved_summary(scene)
            if value is None and (scene/'completion/last_failure.json').exists(): value = read(scene/'completion/last_failure.json')
            if value is None: value = dict(status='pending',world_exported=False)
        records.append(dict(scene=item['id'],**value))
    return dict(status='checked_no_inference',scheduled=len(records),exported=sum(r['world_exported'] for r in records),records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','repair','check','status','generate'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--observations-from',type=Path)
    parser.add_argument('--repair-from',type=Path)
    parser.add_argument('--scene',action='append'); parser.add_argument('--scene-plan',type=Path)
    parser.add_argument('--subset',choices=('dev','heldout','all'),default='dev')
    parser.add_argument('--model',type=Path); parser.add_argument('--seed',type=int,default=3407)
    parser.add_argument('--functional-override',type=Path)
    args = parser.parse_args()
    try:
        selection_args = args.scene or args.scene_plan or args.functional_override or args.observations_from or args.model or args.repair_from
        if args.action not in ('prepare','repair') and selection_args: parser.error('Input selection applies only to prepare/repair')
        if args.action == 'repair':
            if not args.repair_from:parser.error('repair needs --repair-from V10_ROOT')
            if args.scene_plan or args.functional_override or args.model or args.observations_from:
                parser.error('repair preserves v10 inputs/model/F; use --scene only for optional selection')
            from .functional_pano_recovery_v10_1 import prepare_repair
            result=prepare_repair(args.root,args.repair_from,args.scene)
        elif args.action == 'prepare':
            if not args.observations_from: parser.error('prepare needs --observations-from')
            if args.scene and args.scene_plan: parser.error('Choose --scene OR --scene-plan')
            selected = args.scene
            if args.scene_plan:
                plan = read(args.scene_plan)
                selected = plan['dev']+plan['heldout'] if args.subset=='all' else plan[args.subset]
            result = prepare(args.root,args.observations_from,selected,args.model,args.seed,args.functional_override)
            if args.scene_plan:
                meta = read(args.root/META); meta['input_sha256'][str(args.scene_plan.resolve())] = sha(args.scene_plan)
                atomic_write(args.root/META,meta); check(args.root)
        elif args.action == 'generate': result = generate(args.root)
        elif args.action == 'status': result = status(args.root)
        else:
            suite = check(args.root); result = dict(status='verified_no_model_calls',ready=len(suite['ready']),blocked=len(suite['blocked']))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return int(result['status']=='partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc: parser.exit(2,str(exc)+'\n')


if __name__ == '__main__': sys.exit(main())

