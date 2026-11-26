"""Instance-local placement v8: one local RGB + frozen observations -> one SCM world.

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
from . import functional_pano_contracts_v8 as c
from . import world_generation as provider
from .assembly_taxonomy import VOCABULARY, vocabulary
from .category_bridge import MAPPING
from .organized_local_world import observed_source

META = 'functional_pano_v8_run.json'
SCRIPT = ROOT/'qwen_edit_pano/scripts/complete_functional_pano_world_v8.sh'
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
        image_use='original_RGB_then_shared_configuration_then_compiled_world_review', adapter_connected=False,
        construction_semantics='conditional_hidden_world_simulator_not_identified_real_world_causal_model'))
    write(root/'model_structure.json', dict(parents=c.PARENTS, fixed_context=c.CONTEXT,
        structural_equations={'F': 'one visual functional hypothesis fixed as U_F',
                              'C': 'typed observed references and new instances with shared roles plus one compiled-world review(F,B,U_C)',
                              'X': 'unseen bearing/range, named support host and facing; observed state frozen(C,B)'},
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


FUNCTIONAL_PROMPT = '''Abduce ONE plausible functional organization of the space surrounding this LOCAL
RGB and frozen observed subset O. Complete a reasonably furnished 360-degree object world, not just
repair the minimum missing essentials of visible activities. The photograph is a partial sector.
Use concrete original visual cues and observed instances; distinguish them from assumptions about unseen
organization. Never use imagined objects as original visual evidence. An activity already being usable
does not make the rest of the space empty. Do not infer a resident biography or a specific adjacent room
from a doorway alone. Choose one compatible interpretation, not alternative worlds or probabilities.
The output is one JSON OBJECT matching OUTPUT_JSON_SCHEMA. Its FIVE root keys are scene_use,
visual_basis, unseen_organization, assumptions, visible_omissions. unseen_organization is an OBJECT
containing activity_groups (array) and optionally description (string). activity_groups belongs INSIDE
unseen_organization, not beside it. Each group's organization should describe a compatible continuation
of the observed sector, including plausible unseen contents and how they function together, rather than
only repeat the visible inventory. object_roles are ordinary role hints, including optional contents,
not requirements that must be unmet to permit additions. relation_intent describes functional use.
All observed_ids and observed_anchor_ids must be exact IDs present in B.observed. For an original
image cue missed by O, use [] and describe the cue in words. If B.observed is empty, EVERY observed-ID
array must be []. Never invent names such as door_left as observed IDs. Visible omissions are not
hidden objects to relocate behind the camera. Unsupported hidden details remain assumptions.
'''

CONFIG_FORMAT = """Return one JSON object: world_reason (string) and instances (array).
The PROGRAM already preserves EVERY O instance. Do not reconstruct visible objects as new hidden ones.
An observed entry is ONLY {origin:"observed",ref:exact O ID,roles:[{group,role}]}; it carries no geometry.
Observed entries are optional, useful to share an existing object across activities. They never add objects.
A NEW entry has origin:"new",key,category_id,description,reason,roles:[{group,role}],size_m,yaw_deg,placement,
and optional facing_ref. key is unique locally; the program assigns final hidden_ IDs. Never use an exact
O ID as a new key. Roles describe functional compositions, not an eligibility whitelist or an object quota.
The SAME physical instance can have several roles/groups; do not create an instance per activity.
Choose category_id FIRST from DATASET_OBJECT_CLASSES. Keep the concrete subtype in description: a book
is not shelving just because it lies on a shelf. A room/zone is not an object. size_m is FULL intrinsic
width,height,depth in metres. yaw_deg rotates its assumed front (+Z at 0 degrees) about camera Y.
Each new instance chooses ONE placement:
1) {kind:"free",azimuth_deg,distance_m,center_y_m}. Camera 0=photographed forward, +90=right, -90=left,
+/-180=rear. Choose an UNSEEN left/right/rear bearing allowed by the schema, comfortably away from the
photographed view edge. distance_m is positive horizontal CENTRE range from the camera, not a clearance
or an offset. Use ordinary room-scale positions and estimated O scale, not all the same range/bearing.
The program may increase range just enough for the WHOLE box to leave the input view; this is not a wall.
center_y_m uses camera image-up Y, negative below camera. No verified floor or gravity is supplied.
2) {kind:"on_top",support_ref,offset_xz:[dx,dz]}. support_ref names the supporting instance, such as a TABLE
for a BOOK; never the other way around. Only the small supported object uses this placement. The program
computes height and uses the offset from that host in CAMERA XZ metres. Spread multiple surface belongings
with meaningful offsets. A table supporting several objects is defined once with its own free placement;
each supported object references that same table. Unknown shelves/seats/walls are not certified surfaces;
use approximate free placement when a top-surface assumption is unsuitable. Support cycles are impossible.
Prefer unseen NEW hosts for invented belongings, not photographed surfaces whose contents are visible.
facing_ref names a known O ID or another local new key; only use it for an object with a meaningful front.
All references must be an available O ID or a defined new key. Image-visible objects missed by O are
visible_omissions, not hidden instances to transplant elsewhere. No near bounds, offset equations,
room shell, mandatory support graph, count/direction quotas or alternative worlds are requested.
"""

CONFIGURATION_PROMPT = """Construct ONE coherent, reasonably complete 360-degree surrounding world
from the LOCAL RGB, frozen O and functional hypothesis F. Select unseen furniture, functional compositions
and ordinary belongings, not just visible-activity deficits. A usable photographed activity does not mean
the rest of the room is empty. Jointly reason how the narrow photographed sector continues around the
camera. Use common indoor knowledge for one compatible hypothesis; do not invent a household biography,
unrelated adjacent spaces or duplicate visible objects. Include existing objects by reference when useful;
actually new entries describe unseen continuations. Choose alternative functional implementations rather
than accumulating every possible furniture template. Rough positions/sizes suffice. The task is NOT
reconstruction/re-description of only what is in the photograph. Missing visible detections are not new
hidden objects. The original image and O remain the only observational evidence.
""" + CONFIG_FORMAT

REVIEW_PROMPT = """Review this SAME hypothesized surrounding world after its actual XYZ compilation.
The left image is original RGB with observed IDs; the right is the hypothesized XZ box plan, not evidence.
PREVIEW gives actual positions, overlaps, support/facing residuals and NEW instances intersecting the
photographed view. Our objective is plausible unseen surrounding content. A copied photographed object
at another location is not successful completion. Check independent identity, adequate ordinary unseen
contents, spatially coherent functional compositions, gross near-camera crowding, support and scale.
The selected F is a hypothesis, not proof that visible objects are the entire room inventory. If the
initial proposal contains no new instances, evaluate the surrounding continuation rather than rubber-stamp
an observed-only reconstruction. No fixed number must be added. Same class/role is not duplicate identity.
Do not treat box overlap alone as collision. Keep all prior NEW IDs as keys unless an explicit same-instance
alias identifies a duplicate. You may revise only NEW instances and observed role bindings, add plausible
contents, or alias a NEW duplicate to a known instance. Never define geometry for O or move O.
Return the FULL revised world_reason and instances, plus review_notes:string and optional
aliases:[{duplicate_id,canonical_id,reason:same physical identity evidence}]. Use canonical hidden_ IDs
for prior entries; additions use fresh local keys. Repair positions/hosts when appropriate, not by deleting
objects to hide layout problems. This is one review of one world, not candidate-world search.
""" + CONFIG_FORMAT


def execute(scene, client, seed=3407, functional_override=None, recovered_functional=None):
    from .functional_pano_visual_v8 import review_canvas
    observed, context = make_context(scene)
    out = scene/'completion'; out.mkdir(exist_ok=True)
    dest = out/'world_01'; dest.mkdir(exist_ok=True)
    ask = Questions(client,out,seed)
    with Image.open(scene/'observation/input.png') as im: image = im.convert('RGB').copy()
    if recovered_functional is not None:
        if functional_override is not None: raise ValueError('Do not mix recovery with a node intervention')
        functional = c.functional_answer(recovered_functional['value'],observed)
    elif functional_override is None:
        functional = ask('functional_organization',FUNCTIONAL_PROMPT,dict(B=context),
            lambda v:c.functional_answer(v,observed),4096,image)
    else:
        functional = c.functional_answer(functional_override,observed)
    classes = {k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE}
    inputs = dict(F=functional,B=context,DATASET_OBJECT_CLASSES=classes)
    initial = ask('joint_world_configuration',CONFIGURATION_PROMPT,inputs,
        lambda v:c.configuration_answer(v,observed,functional,hfov=context['hfov']),12288,image)
    preview, preview_audit = c.compile_world(observed,initial,context['hfov'],context['image_size'])
    atomic_write(out/'preview_world.json',preview)
    atomic_write(out/'preview_audit.json',preview_audit)
    canvas = review_canvas(image,preview,len(observed['objects']),context['hfov'])
    canvas.save(out/'review_input.png')
    config = ask('compiled_world_review',REVIEW_PROMPT,
        dict(inputs,SELECTED_WORLD=c.model_configuration(initial),PREVIEW=c.preview_packet(preview,preview_audit)),
        lambda v:c.configuration_answer(v,observed,functional,previous=initial,hfov=context['hfov']),16384,canvas)
    state,audit = c.compile_world(observed,config,context['hfov'],context['image_size'])
    initial_ids = {o['id'] for o in initial['objects']}; final_ids = {o['id'] for o in config['objects']}
    state.update(completion_model_variant=c.KIND,functional_structure=functional,
        observed_object_count=len(observed['objects']),new_object_count=len(config['objects']),
        completion_reason=config['world_reason'],coverage_notes=config['review_notes'],
        world_state_ready=True,world_state_ready_scope='frozen_observation_valid_categories_and_measured_approximate_layout',
        semantics_verified=False,physical_validity_verified=False,causal_structure_identified=False)
    trace = dict(kind=c.KIND,parents=c.PARENTS,values=dict(F=functional,C=config),
        initial_configuration=initial,preview_audit=preview_audit,review=c.model_configuration(config),
        B_sha256=c.digest(context),U=dict(seed=seed,decoding=GREEDY,root_F=functional),
        functional_origin=('verified_prior_functional_response' if recovered_functional is not None else 'model_node_intervention' if functional_override is not None else 'visual_abduction'),
        recovered_functional_source=recovered_functional.get('source') if recovered_functional else None,
        intervention_scope='conditional_hidden_organization_with_frozen_O_not_real_world_counterfactual',
        records=[dict(node='F',parents=[],output_sha256=c.digest(functional)),
                 dict(node='C',parents=['F'],output_sha256=c.digest(config),origin='joint_configuration_and_one_compiled_world_review'),
                 dict(node='X',parents=['C'],output_sha256=c.digest(state),origin='deterministic_approximate_relations')],
        initial_origin='fresh_v8_typed_instance_configuration',causal_structure_identified=False,one_world_only=True)
    for name,value in [('G_full.json',state),('final_audit.json',audit),('scm_trace.json',trace)]:
        atomic_write(dest/name,value)
    summary = dict(status='complete_needs_review',world_exported=True,observed=len(observed['objects']),
        initial_new=len(initial_ids),content_added=len(final_ids-initial_ids),new=len(final_ids),
        duplicate_aliases=len(config['aliases']),observed_preserved=True,geometry_removed=0,
        unmapped_observed=len(audit['unmapped_observed_ids']),
        original_view_overlap_ids=audit['geometry_advisory']['blocking_visibility_ids'],
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),
        surrounding_visibility_pass=not audit['geometry_advisory']['blocking_visibility_ids'],
        relation_intents=len(audit['relation_intents']),unresolved_movable_relations=len(audit['unresolved_movable_relations']),
        one_world_only=True,compiled_world_review_executed=True,probabilities_estimated=False,
        semantics_verified=False,physical_validity_verified=False,
        output_files={p.name:sha(p) for p in dest.iterdir() if p.is_file()})
    atomic_write(out/'summary.json',summary)
    return summary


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
    """Preserve prior exports; reuse verified F/O, re-run C under the simpler v8 contract."""
    from . import functional_pano_world_v7_1 as old
    root=validate_new_output(root);source=Path(source).resolve();suite=old.check(source)
    schedule=[s for s in suite['scenes'] if selected is None or s['id'] in selected]
    if selected and set(selected)-{s['id'] for s in suite['scenes']}:raise ValueError('Unscheduled recovery scenes')
    if not schedule:raise ValueError('Empty recovery schedule')
    source_meta=read(source/old.META);bindings={str(source/old.META):sha(source/old.META)}
    recovered={};exported=0
    for item in schedule:
        sid=item['id'];scene=source/'scenes'/sid;observed,_=old.make_context(scene)
        saved=old.saved_summary(scene)
        if saved is not None:
            exported+=1
            path=scene/'completion/world_01/scm_trace.json';value=read(path)['values']['F']
            for name,expected in saved['output_files'].items():bindings[str(scene/'completion/world_01'/name)]=expected
            bindings[str(scene/'completion/summary.json')]=sha(scene/'completion/summary.json')
        else:
            location=source_meta.get('recovery',{}).get('scene_files',{}).get(sid)
            if location is None:raise ValueError('No provenance-bound prior F for '+sid+'; use a fresh run from observations')
            path=Path(location);value=read(path)['value'];bindings[str(path)]=sha(path)
        recovered[sid]=dict(value=c.functional_answer(value,observed),source=dict(root=str(source),scene=sid,
            functional_file=str(path),source_world_exported=saved is not None,content_reused=False))
    result=prepare(root,source,[s['id'] for s in schedule],suite['local_model'],suite['seed'])
    folder=root/'recovered_functional';folder.mkdir();scene_files={}
    for sid,value in recovered.items():
        path=folder/(sid+'.json');atomic_write(path,value);scene_files[sid]=str(path);bindings[str(path)]=sha(path)
    meta=read(root/META);meta['recovery']=dict(scene_files=scene_files,bindings=bindings,source_root=str(source),
        semantics='same_verified_F_and_O_with_fresh_instance_local_content_and_layout',
        source_exported_worlds_preserved=exported,exported_worlds_reused=0)
    atomic_write(root/META,meta);check(root)
    return dict(result,recovered_functional=len(recovered),source_exported_worlds_preserved=exported,
        pending_stages=['joint_world_configuration','compiled_world_review'])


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
            if args.action=='repair' and not args.repair_from: parser.error('repair needs --repair-from V7_1_ROOT')
            if args.scene and args.scene_plan: parser.error('Choose --scene OR --scene-plan')
            selected = args.scene
            if args.scene_plan:
                plan = read(args.scene_plan)
                selected = plan['dev']+plan['heldout'] if args.subset=='all' else plan[args.subset]
            if args.action=='repair':
                if args.functional_override: parser.error('Recovery is not a node intervention')
                result=prepare_repair(args.root,args.repair_from,selected)
            else:
                result = prepare(args.root,args.observations_from,selected,args.model,args.seed,args.functional_override)
        elif args.action=='generate': result = generate(args.root)
        elif args.action=='status': result = status(args.root)
        else:
            suite = check(args.root)
            result = dict(status='verified_no_model_calls',ready=len(suite['ready']),blocked=len(suite['blocked']))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return int(result['status']=='partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc: parser.exit(2,str(exc)+'\n')


if __name__=='__main__': sys.exit(main())


