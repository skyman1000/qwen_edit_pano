"""v9.1: taxonomy projection and camera charts for one conditional hidden world.

Local Qwen is loaded ONLY by generate. prepare/check/status/report are CPU-only.
Existing modules/results remain untouched. No panorama Adapter is invoked.
"""
import argparse
import hashlib
from contextlib import contextmanager
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import shutil
import sys
import traceback
from unittest.mock import patch

from PIL import Image

from ..common import ROOT, read, rows, sha, validate_graph, validate_new_output, write
from . import functional_pano_contracts_v9_1 as c
from . import world_generation as provider
from .assembly_taxonomy import VOCABULARY, vocabulary
from .category_bridge import MAPPING
from .organized_local_world import observed_source

META = 'functional_pano_v9_1_run.json'
SCRIPT = ROOT/'qwen_edit_pano/scripts/complete_functional_pano_world_v9_1.sh'
GREEDY = dict(do_sample=False, num_beams=1, num_return_sequences=1,
              temperature=None, top_p=None, top_k=None, repetition_penalty=1.)


def atomic_write(path, value):
    path = Path(path); tmp = path.with_name(path.name+'.tmp')
    write(tmp, value); tmp.replace(path)


def sources():
    # Bind local transitive helpers as well as the new entrypoints. Models are
    # selected by an existing immutable HF snapshot path, not downloaded here.
    paths = [p for p in (ROOT/'qwen_edit_pano/world_pipeline').rglob('*.py')
             if not p.name.startswith('test_')]
    paths += [SCRIPT, VOCABULARY, MAPPING]
    return {str(p): sha(p) for p in sorted(paths)}


class GreedyLocalJSON(provider.MatchedLocalJSON):
    generation_profile = c.KIND+'_greedy'

    def ask(self, image, prompt, path, **kwargs):
        with patch.object(provider, 'MATCHED_OPTIONS', GREEDY):
            return super().ask(image, prompt, path, **kwargs)


class DeferredLocalJSON:
    """Initialize the local model only for a missing inference stage."""
    def __init__(self, model):
        self.model = model; self.client = None

    def ask(self, *args, **kwargs):
        if self.client is None:
            self.client = GreedyLocalJSON(self.model)
        return self.client.ask(*args, **kwargs)


def safe_scene(sid):
    if not isinstance(sid, str) or not sid or Path(sid).name != sid or sid in ('.', '..'):
        raise ValueError('Unsafe scene ID')
    return sid


def prepare(root, source, selected=None, model=None, seed=3407, functional_overrides=None):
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
    model = str(model or original['local_model']); bindings = []; ready = []; blocked = []; observed_bank = {}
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
            ready.append(s['id']); observed_bank[s['id']] = observed
        except (ValueError, KeyError, FileNotFoundError) as exc:
            blocked.append(dict(scene=s['id'], error=type(exc).__name__+': '+str(exc)))
    overrides = read(functional_overrides) if functional_overrides else {}
    if not isinstance(overrides, dict) or set(overrides)-set(ready):
        raise ValueError('Functional overrides must map ready scheduled scene IDs to F values')
    for sid, value in overrides.items(): c.functional_answer(value, observed_bank[sid])
    if functional_overrides: source_files.append(Path(functional_overrides).resolve())
    root.mkdir(parents=True)
    atomic_write(root/'functional_overrides.json', overrides)
    source_files.append(root/'functional_overrides.json')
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
        image_use='original_RGB_for_function_abduction_then_text_conditioned_unseen_completion', adapter_connected=False,
        construction_semantics='conditional_hidden_world_simulator_not_identified_real_world_causal_model'))
    write(root/'model_structure.json', dict(parents=c.PARENTS, fixed_context=c.CONTEXT,
        structural_equations={'F': 'one visual functional hypothesis fixed as U_F',
                              'C': 'new-only semantic inventory(F,O,U_C); one concrete content extension after initial layout',
                              'X': 'fixed-inventory layout plus camera-Y point expressions and optional named support; frozen O'},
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


def make_context(scene):
    obsdir = scene/'observation'; observed = validate_graph(read(obsdir/'qwen/observer3d/G_obs.json'))
    config = read(obsdir/'experiment.json')
    observed_packet = [dict(id=o['track_id'], name=o.get('description') or o.get('raw_category'),
        raw_category=o.get('raw_category'), category_id=o['category_id']['value'],
        center_m=o['center_local_m']['value'], size_aabb_m=o['size_aabb_local_m']['value'],
        bbox_xyxy_norm=o['bbox2d_visible_xyxy_norm']['value'],
        box_y_points={p:o['center_local_m']['value'][1]+f*o['size_aabb_local_m']['value'][1] for p,f in c.POINTS.items()},
        epistemic_status='image_observed_identity_with_estimated_3D_not_GT') for o in observed['objects']]
    context = dict(observed=observed_packet, rgb_sha256=sha(obsdir/'input.png'),
                   hfov=config['hfov'], image_size=config['image_size'],
                   frame=observed['frame'], gravity_verified=False, floor_verified=False,
                   room_boundary_known=False, scope='local_subset_not_complete_inventory',
                   support_geometry='only_AABB_proxies_available')
    return observed, context


class Questions:
    """Typed requests; a repair receives the actual failed draft and exact error."""
    def __init__(self,client,out,seed):
        self.client,self.out,self.seed=client,out,seed
        (out/'calls').mkdir(parents=True,exist_ok=True)

    def __call__(self,stage,instruction,inputs,validator,budget=2048,image=None):
        schema=c.output_schema(stage,inputs)
        def prompt_for(payload):
            return instruction+'\nOUTPUT_JSON_SCHEMA:\n'+json.dumps(schema,ensure_ascii=False)+('\nINPUTS_JSON:\n')+json.dumps(payload,ensure_ascii=False,allow_nan=False)
        prompt=prompt_for(inputs)
        signature=c.digest(dict(prompt=prompt,seed=self.seed,budget=budget,
            image_sha256=provider.image_bytes(image).hex() if image is not None else None))
        cache=self.out/'calls'/(stage+'.accepted.json')
        if cache.exists():
            saved=read(cache)
            if saved['input_sha256']!=signature or saved['value_sha256']!=c.digest(saved['value']):
                raise ValueError('Checkpoint input or value changed: '+stage)
            return validator(saved['value'])
        # The provider caches syntactically valid JSON, not stage-valid responses.
        # A new invocation must not replay a previously rejected provider cache.
        # Keep every failed draft intact; only accepted.json authorizes reuse.
        attempts=self.out/'calls'/stage
        attempts.mkdir(exist_ok=True)
        counter=1
        while (attempts/f'attempt_{counter:03d}').exists(): counter+=1
        attempt_dir=attempts/f'attempt_{counter:03d}';attempt_dir.mkdir()
        feedback=None
        for attempt in range(2):
            path=attempt_dir/(stage+('_repair' if attempt else '')+'.txt')
            payload=inputs if feedback is None else dict(inputs,REPAIR_CONTEXT=feedback)
            current=prompt_for(payload)
            print(json.dumps(dict(stage=stage,attempt=attempt+1)),flush=True)
            raw=None
            try:
                raw=self.client.ask(image,current,path,seed=self.seed,max_tokens=budget)
                generation=path.with_suffix('.generation.json')
                if generation.exists() and read(generation).get('finish_reason')=='length':
                    raise ValueError('Unfinished response reached token limit')
                value=validator(raw)
                atomic_write(cache,dict(input_sha256=signature,value=raw,value_sha256=c.digest(raw)))
                return value
            except (ValueError,KeyError,TypeError) as exc:
                error=type(exc).__name__+': '+str(exc)
                atomic_write(path.with_suffix('.validation.json'),dict(error=error))
                if 'token limit' in str(exc).lower() or attempt: raise
                feedback=dict(error=error,previous_response=raw,
                    previous_raw_text=path.read_text() if raw is None and path.exists() else None,
                    instruction='Correct this same draft to OUTPUT_JSON_SCHEMA and the exact known references; preserve compatible semantic choices, not an alternative world. Do not fill missing substantive content with invented defaults.')
        raise AssertionError('Unreachable')


FUNCTIONAL_PROMPT = '''Infer one plausible surrounding indoor use from the original LOCAL RGB and
estimated O. Return scene_use, visual_basis:[{cue,observed_ids}], unseen_organization:string.
visual_basis contains ORIGINAL image cues only; use exact O IDs, or [] for cues not captured by O.
unseen_organization describes a chosen, plausible continuation OUTSIDE this narrow view: how the
space is used, its object compositions and approximate organization around the camera. It is a
hypothesis, not an observation. Do not merely explain each photographed object. Ordinary furniture,
storage and belongings can continue outside the image even if the visible activity already works.
Choose one compatible organization, not every possible room or an invented resident biography.
Do not infer a new adjacent workshop/room from a doorway alone. No counts, probabilities or dimensions.
'''

INVENTORY_PROMPT = '''Complete the unseen surrounding object inventory of ONE indoor world using F
and fixed LOCAL O. Return ONLY new_objects:[{key,name,category_label,function,placement_note}].
This is scene completion, not visible-object detection or minimum functional-deficit repair.
Reason jointly about a furnished continuation and its ordinary contents. An already usable visible
activity does not mean that the unseen space is empty. Each physical object that you choose for this
world must have its own entry; prose saying 'a wardrobe and TV exist' does not create those instances.
O is already preserved: never list O, reconstruct its roles, or copy photographed instances behind
the camera. Another distinct instance of the same type is allowed. Choose one functional realization,
not all furniture templates. Related objects should be proposed together; share one physical item
across functions instead of duplicating it. No prescribed list/count/direction quota.
name is a concrete intrinsic noun phrase (e.g. 'wooden side table'), not a sentence containing its
contents or location. category_label is an exact training label; the program maps known nouns using
the existing project dictionary. function explains its activity/composition; placement_note explains
its approximate relative organization and meaningful support, if any. No numeric geometry here.
Do not place a prop on photographed furniture simply to decorate that visible furniture. Infer unseen
compositions instead. Generated objects are hypotheses, never additional original visual evidence.
Do not expand generic shelf contents into indefinitely repeated interchangeable book slots. Multiple
real instances are allowed, but explain their distinct arrangement/role in placement_note. The current
object table excludes some nouns such as rugs/mats; the program records these per item without turning
them into unrelated allowed categories. Model labels are hints; never disguise a rug as a table.
'''

IDENTITY_PROMPT = '''Resolve ambiguous repeated instance slots in THIS SAME draft inventory.
Return the full revised new_objects list with the same semantic fields. AMBIGUOUS_GROUPS lists rows
whose name, function and placement_note are identical despite different keys. Different keys alone
do not establish different physical instances. Select a coherent finite arrangement consistent with F
and O; retain distinct instances when each has a meaningful distinct position/role or arrangement slot.
Do not mechanically merge by category/name, and do not invent different spelling to mask repeated slots.
Do not enumerate a generic bookshelf as an arbitrary long run of identical books. There is no target
count or maximum book quota. Preserve the other compatible choices. No numeric geometry is needed yet.
Keep the exact key, name and function of every non-ambiguous DRAFT_INVENTORY row; do not drop unrelated
furniture to make repeated slots disappear. Ambiguous rows may be clarified or replaced as one chosen
physical arrangement, with distinguishing placement notes. Additions use fresh local keys.
'''

GEOMETRY_INSTRUCTION = '''Geometry uses FULL size_m:[width,height,depth], yaw_deg and placement.
Camera X=right,Y=image-up,Z=forward. Y=0 is camera level, not floor or an unknown placeholder.
Free placement: {kind:'free',view_side:'left'|'right'|'rear',along_m,clearance_m,y}.
This is a coordinate chart of the ORIGINAL CAMERA, not an object host or a wall.
For rear: along_m is signed camera X; clearance_m is the positive distance from camera Z=0 to the
nearest face of the rear box. For left/right: along_m is signed camera Z; clearance_m is the positive
lateral gap beyond the original view edge for the whole box. Program accounts for size/yaw to compute
X/Z, so you need not solve angles/trigonometry. Choose room-scale placements reflecting functional
compositions. There is no requirement to populate every side. Do not place every object at along=0
and the same clearance, or pile unrelated objects at one center. This is not a room boundary.
y is either a deliberate absolute camera-Y CENTER number, or a box-point expression:
{reference_id,reference_point:'bottom'|'center'|'top',target_point:'bottom'|'center'|'top',offset_m}.
Use B.observed.box_y_points for numerical anchors. For a floor-standing item, a compatible observed floor-standing furniture BOTTOM can provide a rough
level reference; equal bottoms do not mean equal centers. Select an appropriate reference, not lights
or window bottoms. This is an approximate numeric anchor, not a recovered floor. With no suitable
reference, choose a plausible camera-relative center (furniture is normally below the camera).
Do not give every object center y=-0.5 or y=0. State assumptions through the chosen numbers.
Supported placement: {kind:'on_top',support_ref,offset_xz:[dx,dz]}. Only the small supported object
references the host, e.g. a book references a table. Program computes height and camera-XZ offsets.
Do not use an entire chair/sofa AABB top as its seat. Approximate free placement with a point expression
is available when a top proxy is unsuitable. Spread surface items meaningfully; don't pile unrelated
objects at identical centers. Decorative objects can use appropriate inferred free heights without
requiring a wall/floor object. Optional facing_ref points to a listed object with a meaningful front.
All refs use exact supplied O/new IDs, or addition keys defined in this same response. No room shell,
unknown wall parent, near intervals, strict collision solver, sampling or count quota.
'''

LAYOUT_PROMPT = '''Place exactly the fixed NEW_INVENTORY instances in ONE joint approximate layout.
Return objects:[{key:exact supplied new ID,geometry}]. Do not change inventory, category or names.
Use F, O dimensions and each item's placement_note. Make compositions coherent and plausible around
the original camera. O is read-only. This stage does not decide whether an inventory item may exist.
''' + GEOMETRY_INSTRUCTION

EXTENSION_PROMPT = '''Complete and repair THIS SAME chosen surrounding world once. Return
additions:[{key,name,category_label,function,placement_note,geometry}], updates:[{key,geometry}],
assessment:string. This is a concrete content completion and numerical correction, not a yes/no
approval. Existing O is fixed. Existing new instances already exist; do not repeat them as additions.
Updates may change only a known NEW instance's geometry. Additions represent distinct unseen physical
instances missing from the chosen composition. Every chosen addition must appear in additions, not
only in assessment prose. If the selected inventory is empty, reason about the surrounding continuation;
'the initial proposal was empty' is not an explanation that the rest of the room has no content.
Consider ordinary furniture/belongings and functional companions consistently with F, rather than
decorating the photographed surfaces. There is no minimum number of additions. If no addition is
warranted, [] is valid. Inspect actual PREVIEW XYZ, original-view intersections, contact residuals,
coincident centers and category mappings. A claimed support/sofa must actually exist as an ID, not
only as a descriptive phrase. Keep O and existing identities; express actual geometry changes in
updates instead of claiming a conflict has been fixed. Coarse box overlap can be legitimate; do not
blindly separate every intersecting box. All additions use the same category and layout protocol.
PREVIEW.coincident_new_center_groups identifies exact shared centers of different new instances.
PREVIEW.all_new_centers_at_camera_level flags a whole layout set to Y=0. These are measured warning
targets, not evidence of real supports. For unrelated objects sharing a center, or furniture wrongly
at camera level, return specific geometry updates using the coordinate charts and box_y_points.
PREVIEW.new_box_y_points and shared_new_center_y_groups expose equal centers with different object
heights: check intended bottom/top alignments rather than copying one reference CENTER to all items.
Retain valid intentional configurations, explaining them explicitly rather than approving all targets.
''' + GEOMETRY_INSTRUCTION


def execute(scene,client,seed=3407,functional_override=None,recovered_functional=None):
    from .functional_pano_visual_v9_1 import review_canvas
    if recovered_functional is not None and functional_override is not None:raise ValueError('Do not mix recovery and a functional intervention')
    observed,context=make_context(scene);out=scene/'completion';out.mkdir(exist_ok=True)
    dest=out/'world_01';dest.mkdir(exist_ok=True);ask=Questions(client,out,seed)
    with Image.open(scene/'observation/input.png') as im:image=im.convert('RGB').copy()
    if recovered_functional is not None:functional=c.functional_answer(recovered_functional['functional'],observed)
    else:functional=c.functional_answer(functional_override,observed) if functional_override is not None else ask(
            'functional_organization',FUNCTIONAL_PROMPT,dict(B=context),lambda v:c.functional_answer(v,observed),3072,image)
    classes={k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE}
    inputs=dict(F=functional,B=context,DATASET_OBJECT_CLASSES=classes)
    inventory=c.inventory_answer(recovered_functional['inventory'],observed) if recovered_functional is not None else ask(
        'hidden_inventory',INVENTORY_PROMPT,inputs,lambda v:c.inventory_answer(v,observed),6144)
    pre_identity_inventory=deepcopy(inventory)
    if inventory['ambiguous_instance_groups']:
        inventory=ask('inventory_identity_review',IDENTITY_PROMPT,
            dict(inputs,DRAFT_INVENTORY=c.inventory_packet(inventory),AMBIGUOUS_GROUPS=inventory['ambiguous_instance_groups']),
            lambda v:c.identity_answer(v,observed,pre_identity_inventory),6144)
        inventory['excluded_objects']=pre_identity_inventory['excluded_objects']+inventory['excluded_objects']
    layout_inputs=dict(inputs,NEW_INVENTORY=c.inventory_packet(inventory))
    if inventory['objects']:
        initial=ask('world_layout',LAYOUT_PROMPT,layout_inputs,lambda v:c.layout_answer(v,observed,inventory,context['hfov']),12288)
    else:
        initial=c.layout_answer(dict(objects=[]),observed,inventory,context['hfov'])
    preview,preview_audit=c.compile_world(observed,initial,context['hfov'],context['image_size'])
    atomic_write(out/'preview_world.json',preview);atomic_write(out/'preview_audit.json',preview_audit)
    review_canvas(image,preview,len(observed['objects']),context['hfov']).save(out/'review_input.png')
    config=ask('content_extension',EXTENSION_PROMPT,dict(inputs,SELECTED_WORLD=initial,PREVIEW=c.preview_packet(preview,preview_audit)),
        lambda v:c.extension_answer(v,observed,initial,context['hfov']),12288)
    state,audit=c.compile_world(observed,config,context['hfov'],context['image_size'])
    state.update(completion_model_variant=c.KIND,functional_structure=functional,observed_object_count=len(observed['objects']),
        new_object_count=len(config['objects']),completion_reason=functional['unseen_organization'],
        coverage_notes=config['extension_assessment'],world_state_ready=True,
        world_state_ready_scope='frozen_O_valid_categories_approximate_geometry_not_quality_certification',
        semantics_verified=False,physical_validity_verified=False,causal_structure_identified=False)
    trace=dict(kind=c.KIND,parents=c.PARENTS,values=dict(F=functional,C=config),semantic_inventory=inventory,
        pre_identity_inventory=pre_identity_inventory,initial_configuration=initial,preview_audit=preview_audit,B_sha256=c.digest(context),
        functional_origin='verified_v9_checkpoint' if recovered_functional is not None else 'model_node_intervention' if functional_override is not None else 'fresh_visual_abduction',
        recovered_stage_source=recovered_functional.get('source') if recovered_functional else None,
        U=dict(seed=seed,decoding=GREEDY),causal_structure_identified=False,one_world_only=True,
        image_conditioning='F_only; subsequent mechanisms condition on original visual F and frozen O',
        intervention_scope='conditional_model_mechanism_not_real_world_counterfactual')
    for name,value in [('G_full.json',state),('final_audit.json',audit),('scm_trace.json',trace)]:atomic_write(dest/name,value)
    initial_ids={o['id'] for o in initial['objects']};final_ids={o['id'] for o in config['objects']}
    changed=[o['id'] for o in config['objects'] if o['id'] in initial_ids and o['geometry']!=next(p['geometry'] for p in initial['objects'] if p['id']==o['id'])]
    summary=dict(status='complete_needs_review' if final_ids else 'exported_without_hidden_completion',world_exported=True,observed=len(observed['objects']),
        initial_new=len(initial_ids),content_added=len(final_ids-initial_ids),new=len(final_ids),
        geometry_updated_ids=changed,duplicate_aliases=0,observed_preserved=True,geometry_removed=0,
        unmapped_observed=len(audit['unmapped_observed_ids']),original_view_overlap_ids=audit['geometry_advisory']['blocking_visibility_ids'],
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),
        surrounding_visibility_pass=not audit['geometry_advisory']['blocking_visibility_ids'],
        content_completion_present=bool(final_ids),category_corrections=len(audit['category_corrections']),
        excluded_outside_vocabulary=len(audit['excluded_objects']),inventory_identity_review_executed=bool(pre_identity_inventory['ambiguous_instance_groups']),
        relation_intents=len(audit['relation_intents']),unresolved_movable_relations=len(audit['unresolved_movable_relations']),
        one_world_only=True,content_extension_executed=True,probabilities_estimated=False,semantics_verified=False,physical_validity_verified=False,
        output_files={p.name:sha(p) for p in dest.iterdir() if p.is_file()})
    atomic_write(out/'summary.json',summary);return summary

def saved_summary(scene):
    path = scene/'completion/summary.json'
    if not path.exists(): return None
    value = read(path)
    for name,expected in value['output_files'].items():
        if sha(scene/'completion/world_01'/name) != expected: raise ValueError('Saved world changed: '+name)
    return value


@contextmanager
def run_lock(root):
    import fcntl
    with (root/'.generate.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(handle,fcntl.LOCK_UN)


def generate(root, backend=None):
    root = Path(root).resolve(); suite = check(root); client = backend; records = []
    overrides = read(root/'functional_overrides.json')
    blocked = {s['scene']:s for s in suite['blocked']}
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
                        recovery_file=read(root/META).get('recovery',{}).get('scene_files',{}).get(item['id'])
                        result = execute(scene,client,suite['seed'],overrides.get(item['id']),read(recovery_file) if recovery_file else None)
                    except Exception as exc:
                        out = scene/'completion'; out.mkdir(exist_ok=True)
                        (out/'error.txt').write_text(traceback.format_exc())
                        result = dict(status='failed',world_exported=False,error=type(exc).__name__+': '+str(exc))
                        atomic_write(out/'last_failure.json',result)
            records.append(dict(scene=item['id'],**result))
            print(json.dumps(records[-1],ensure_ascii=False),flush=True)
        check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',records=records)


def status(root):
    root = Path(root).resolve(); suite = check(root); records = []
    blocked = {s['scene']:s for s in suite['blocked']}
    for item in suite['scenes']:
        scene = root/'scenes'/item['id']; value = None
        if item['id'] in blocked: value = dict(status='blocked_observation',world_exported=False,error=blocked[item['id']]['error'])
        else:
            value = saved_summary(scene)
            if value is None and (scene/'completion/last_failure.json').exists(): value = read(scene/'completion/last_failure.json')
        records.append(dict(scene=item['id'],**(value or dict(status='pending',world_exported=False))))
    return dict(status='checked_no_inference',scheduled=len(records),exported=sum(r['world_exported'] for r in records),records=records)


def prepare_repair(root,source,selected=None):
    """Reuse bound F/inventory drafts, never copy old flawed numeric layouts."""
    from . import functional_pano_world_v9 as old
    root=validate_new_output(root);source=Path(source).resolve();suite=old.check(source)
    schedule=[s for s in suite['scenes'] if selected is None or s['id'] in selected]
    if not schedule or selected and set(selected)-{s['id'] for s in suite['scenes']}:raise ValueError('Invalid recovery selection')
    bindings={str(source/old.META):sha(source/old.META)};recovered={};exported=0
    for item in schedule:
        sid=item['id'];scene=source/'scenes'/sid;observed,_=old.make_context(scene)
        fpath=scene/'completion/calls/functional_organization.accepted.json';saved=read(fpath)
        if c.digest(saved['value'])!=saved['value_sha256']:raise ValueError('Changed functional checkpoint '+sid)
        functional=c.functional_answer(saved['value'],observed);bindings[str(fpath)]=sha(fpath)
        ipath=scene/'completion/calls/hidden_inventory.accepted.json'
        if ipath.exists():
            saved=read(ipath)
            if c.digest(saved['value'])!=saved['value_sha256']:raise ValueError('Changed inventory checkpoint '+sid)
            raw=saved['value'];c.inventory_answer(raw,observed)
        else:
            candidates=sorted((scene/'completion/calls/hidden_inventory').glob('attempt_*/*.json'))
            candidates=[p for p in candidates if not p.name.endswith(('.request.json','.generation.json','.validation.json'))]
            if not candidates:raise ValueError('Missing inventory draft '+sid)
            # Use the first actual draft; do not choose worlds by outcome.
            ipath=candidates[0]
            generation=ipath.with_suffix('.generation.json')
            if generation.exists() and read(generation).get('finish_reason')=='length':raise ValueError('Cannot recover a truncated inventory '+sid)
            raw=read(ipath);c.inventory_answer(raw,observed)
        bindings[str(ipath)]=sha(ipath)
        summary=old.saved_summary(scene)
        if summary is not None:exported+=1
        recovered[sid]=dict(functional=functional,inventory=raw,source=dict(root=str(source),functional_file=str(fpath),inventory_file=str(ipath)))
    result=prepare(root,source,[s['id'] for s in schedule],suite['local_model'],suite['seed'])
    folder=root/'recovered_stages';folder.mkdir();scene_files={}
    for sid,value in recovered.items():
        path=folder/(sid+'.json');atomic_write(path,value);scene_files[sid]=str(path);bindings[str(path)]=sha(path)
    meta=read(root/META);meta['recovery']=dict(scene_files=scene_files,bindings=bindings,source_root=str(source),
        source_exported_worlds_preserved=exported,exported_worlds_reused=0,
        semantics='verified_F_and_inventory_drafts; taxonomy_projection_and_conditional_identity_review; fresh_chart_layout')
    atomic_write(root/META,meta);check(root)
    return dict(result,recovered_functional=len(recovered),recovered_inventory=len(recovered),source_exported_worlds_preserved=exported,
        pending_stages=['inventory_identity_review_if_ambiguous','world_layout','content_extension'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','repair','check','status','generate'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--observations-from',type=Path)
    parser.add_argument('--repair-from',type=Path)
    parser.add_argument('--scene',action='append')
    parser.add_argument('--scene-plan',type=Path)
    parser.add_argument('--subset',choices=('dev','heldout','all'),default='dev')
    parser.add_argument('--model'); parser.add_argument('--seed',type=int,default=3407)
    parser.add_argument('--functional-override',type=Path)
    args = parser.parse_args()
    try:
        if args.action in ('prepare','repair'):
            if args.action=='prepare' and not args.observations_from: parser.error('prepare needs --observations-from')
            if args.action=='repair' and not args.repair_from: parser.error('repair needs --repair-from V9_ROOT')
            if args.scene and args.scene_plan: parser.error('Choose --scene OR --scene-plan')
            selected = args.scene
            if args.scene_plan:
                plan = read(args.scene_plan)
                selected = plan['dev']+plan['heldout'] if args.subset=='all' else plan[args.subset]
            if args.action=='repair':
                if args.functional_override:parser.error('Recovery is not a functional intervention')
                result=prepare_repair(args.root,args.repair_from,selected)
            else:result = prepare(args.root,args.observations_from,selected,args.model,args.seed,args.functional_override)
        elif args.action=='generate': result = generate(args.root)
        elif args.action=='status': result = status(args.root)
        else:
            suite = check(args.root)
            result = dict(status='verified_no_model_calls',ready=len(suite['ready']),blocked=len(suite['blocked']))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return int(result['status']=='partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc: parser.exit(2,str(exc)+'\n')


if __name__=='__main__': sys.exit(main())


