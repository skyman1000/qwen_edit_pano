"""Scoped-reference v6: one local RGB + frozen observations -> one SCM world.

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
from . import functional_pano_contracts_v6 as c
from . import world_generation as provider
from .assembly_taxonomy import VOCABULARY, vocabulary
from .category_bridge import MAPPING
from .organized_local_world import observed_source

META = 'functional_pano_v6_run.json'
SCRIPT = ROOT/'qwen_edit_pano/scripts/complete_anchored_scm_world_v6.sh'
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
    """No Qwen/torch initialization when replay or do(R) needs no LM calls."""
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


def prepare(root, source, selected=None, model=None, seed=3407):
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
        image_use='same_local_RGB_for_functional_abduction_joint_configuration_and_one_coverage_review', adapter_connected=False,
        construction_semantics='conditional_hidden_world_simulator_not_identified_real_world_causal_model'))
    write(root/'model_structure.json', dict(parents=c.PARENTS, fixed_context=c.CONTEXT,
        structural_equations={'F': 'one visual functional hypothesis fixed as U_F',
                              'C': 'joint object/category/coarse-layout proposal plus one coverage pass(F,B,U_C)',
                              'X': 'camera-chart compilation plus optional support/facing(C,B)'},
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
    """Content-addressed validated checkpoints; never accept a truncated reply.

    The seed is fixed per request. A same-stage schema repair is not a sampled
    alternative world.
    """
    def __init__(self, client, out, seed):
        self.client = client; self.out = out; self.seed = seed
        (out/'calls').mkdir(parents=True, exist_ok=True)

    def __call__(self, stage, instruction, inputs, validator, budget=2048, image=None):
        prompt = instruction+'\nINPUTS_JSON:\n'+json.dumps(inputs, ensure_ascii=False, allow_nan=False)
        signature = c.digest(dict(prompt=prompt, seed=self.seed, budget=budget,
            image_sha256=provider.image_bytes(image).hex() if image is not None else None))
        cache = self.out/'calls'/(stage+'.accepted.json')
        if cache.exists():
            saved = read(cache)
            if saved['input_sha256'] != signature or saved['value_sha256'] != c.digest(saved['value']):
                raise ValueError('Checkpoint input or value changed: '+stage)
            return validator(saved['value'])
        for attempt in range(2):
            path = self.out/'calls'/(stage+('_repair' if attempt else '')+'.txt')
            current = prompt if not attempt else prompt+'\nRepair the SAME stage schema. ERROR: '+error[:1200]
            print(json.dumps(dict(stage=stage, attempt=attempt+1)), flush=True)
            try:
                raw = self.client.ask(image, current, path, seed=self.seed, max_tokens=budget)
                # A test/mock provider can expose the same finish record as the real local provider.
                generation = path.with_suffix('.generation.json')
                if generation.exists() and read(generation).get('finish_reason') == 'length':
                    raise ValueError('Unfinished response reached token limit')
                value = validator(raw)
                # Validators return normalized contracts; cache the raw object so validation is idempotent.
                atomic_write(cache, dict(input_sha256=signature, value=raw, value_sha256=c.digest(raw)))
                return value
            except (ValueError, KeyError, TypeError) as exc:
                error = type(exc).__name__+': '+str(exc)
                atomic_write(path.with_suffix('.validation.json'), dict(error=error))
                if 'token limit' in str(exc).lower() or attempt:
                    raise
        raise AssertionError('Unreachable')


FUNCTIONAL_PROMPT = '''Infer ONE plausible functional organization of the complete space surrounding this
LOCAL indoor photograph and its fixed observed 3D subset. The task is to construct a reasonably furnished
360-degree object world around the camera. Use visible furniture and arrangements to infer activities,
ordinary co-occurring contents and how the photographed part fits into its unseen surroundings. A local
activity already being usable does not mean the surrounding space is empty or complete. Reason about
the full organization, including ordinary furnishings and belongings, rather than only missing essentials.
Choose one compatible interpretation. Unsupported details remain assumptions; do not invent a resident
biography or use a doorway alone to assert a particular adjacent room.
Return exactly scene_use (string), visual_basis (array of {observed_ids: array of exact observed IDs,
cue: concrete visible statement}), unseen_organization (string), activity_groups (array of {activity:
string, organization: string, observed_anchor_ids: array of exact observed IDs}), assumptions (array of
strings), visible_omissions (string). Describe unseen functional compositions, not just the visible list.
The groups are explanatory, not an eligibility whitelist. Visible objects missed by the fixed detector
belong in visible_omissions, not as invented hidden instances behind the camera. No metric room shell,
known floor, probability, alternative worlds, object count or direction quota is required.
'''

OBJECT_FORMAT = '''Each object record has key (a unique local alphanumeric label in THIS response;
spellings such as new_001 are legal, but do not copy an exact existing ID),
category_id (integer chosen FIRST from DATASET_OBJECT_CLASSES), description (specific concrete subtype
and appearance), functional_group (short activity/composition label), reason (its contribution to the
chosen surrounding organization), size_m (FULL intrinsic width,height,depth in metres), view_side
(left,right,rear), along_m, clearance_m, center_y_m, yaw_deg (finite numbers).
The category specifies a physical instance. For clothing storage choose a concrete cabinet/wardrobe
instance and its table class, not the ambiguous name of a whole storage room. A bathroom/zone is not an
object category; express any justified functional organization in F rather than making a room-sized misc
box. Use ordinary scene knowledge to supply plausible rough dimensions and placements; exact sizes,
positions, support trees and room boundaries are not required.
view_side is a chart of the original camera, not a room wall: rear along_m is camera X and nonnegative
clearance_m is the gap behind camera Z=0; for left/right along_m is camera Z and clearance_m is the
nonnegative lateral gap beyond the photographed frustum. Zero means touching the boundary; the program
uses only a tiny numerical epsilon. The program accounts for width, depth and yaw
when computing X/Z. center_y_m is the centre in camera image-up Y (negative below camera), not height
above an assumed floor. Compare the estimated observed levels when useful. yaw_deg rotates about Y.
Optional support_ref and facing_ref are null or an exact known instance ID/local key from THIS response.
The program assigns final hidden_ IDs and translates local references once. support_ref
requests approximate placement on a physical host's box top; optional support_offset_xz=[dx,dz] spreads
belongings relative to its centre. Use supports for actual small-object-on-furniture relationships, not
all objects by default. Newly imagined surface belongings normally belong on inferred unseen furniture,
rather than on photographed surfaces whose contents are visible. facing_ref requests a useful front toward a target. Relations are
optional; propose most furniture freely at reasonable locations. All records coexist in ONE world.
'''

CONFIGURATION_PROMPT = '''Construct a reasonably complete surrounding 360-degree object state from F,
the attached original LOCAL RGB and fixed O. Jointly choose the ordinary physical furnishings, functional
compositions, belongings and coarse placements that form one coherent surrounding interior. Do not
limit the prediction to the minimum additions needed to make photographed activities work. Interpret
unseen parts as a real furnished continuation; not seeing an object is normal in this completion task.
Observed instances remain fixed and are already in the world: do not relist them as new. Distinct unseen
instances of the same category are allowed. Do not transplant photographed objects to unseen positions.
Reason from the partial scene and its function; avoid unrelated spaces and automatic furniture templates.
Return exactly world_reason (string explaining the chosen overall configuration), objects (array of NEW
physical object records). Choose the number from the coherent scene composition, without a quota.
''' + OBJECT_FORMAT

COVERAGE_PROMPT = '''Review this ONE partially constructed full world for overlooked surrounding contents.
The objective is a reasonably complete 360-degree object state, not a minimum functional repair. Consider
whether the photograph's narrow sector has accidentally been treated as the whole inventory; whether the
unseen organization is expressed by actual physical instances; and whether its functional compositions
contain plausible furniture and everyday belongings. Consider the surrounding space as a whole, with no
fixed number per direction or requirement to add something. This is one coverage pass for the SAME world.
Return exactly coverage_notes (string), additional_objects (array of additional physical records), aliases
(array of {duplicate_id: exact NEW ID,canonical_id: exact known ID,reason: same-physical-instance evidence}).
Keep all already selected instances unless an alias identifies an actual duplicate of the same physical
object. Same class, role or proximity alone is not duplicate identity. Use the provided hidden_ IDs for prior
instances; additions use fresh local keys. Do not shrink the inventory just because an observed role is
already fulfilled. No observed revisions. Do not add identifiable visible omissions as hidden objects.
New objects are assumptions, never new visual evidence. Empty additional_objects or aliases is legal.
''' + OBJECT_FORMAT


def execute(scene, client, seed=3407, recovered=None):
    observed, context = make_context(scene); out = scene/'completion'; out.mkdir(exist_ok=True)
    dest = out/'world_01'; dest.mkdir(exist_ok=True); ask = Questions(client, out, seed)
    with Image.open(scene/'observation/input.png') as im: image = im.convert('RGB').copy()
    if recovered:
        if recovered['B_sha256'] != c.digest(context): raise ValueError('Recovered evidence/context differs')
        functional = c.functional_answer(recovered['F'], observed)
    else:
        functional = ask('functional_organization', FUNCTIONAL_PROMPT, dict(B=context),
                         lambda value: c.functional_answer(value, observed), 3072, image)
    classes = {k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE}
    inputs = dict(F=functional, B=context, DATASET_OBJECT_CLASSES=classes)
    if recovered:
        initial = c.proposal_answer(recovered['proposal'], observed)
    else:
        initial = ask('joint_world_configuration', CONFIGURATION_PROMPT, inputs,
                      lambda value: c.proposal_answer(value, observed), 8192, image)
    # Exactly one coverage pass, independent of initial count and role coverage.
    coverage = ask('surrounding_content_review', COVERAGE_PROMPT,
        dict(inputs, SELECTED_NEW_INSTANCES=[{k:v for k,v in obj.items() if k != 'key'} for obj in initial['objects']],
             world_reason=initial['world_reason']),
        lambda value: c.review_answer(value, initial['objects'], observed), 6144, image)
    config = c.configuration(initial['objects'], coverage, observed)
    state, audit = c.compile_world(observed, config, context['hfov'], context['image_size'])
    state.update(completion_model_variant=c.KIND, functional_structure=functional,
        observed_object_count=len(observed['objects']), new_object_count=len(config['objects']),
        completion_reason=initial['world_reason'], coverage_notes=coverage['coverage_notes'],
        intended_relations=audit['compiled_relations'], world_state_ready=True,
        world_state_ready_scope='object_schema_categories_and_finite_approximate_layout',
        semantics_verified=False, physical_validity_verified=False, causal_structure_identified=False)
    trace = dict(kind=c.KIND, parents=c.PARENTS, values=dict(F=functional, C=config),
        initial_configuration=initial, coverage_review=coverage,
        B_sha256=c.digest(context), U=dict(seed=seed, decoding=GREEDY, root_F=functional),
        records=[dict(node='F', parents=[], output_sha256=c.digest(functional), origin='visual_abduction'),
                 dict(node='C', parents=['F'], output_sha256=c.digest(config), origin='joint_generation_and_one_coverage_pass'),
                 dict(node='X', parents=['C'], output_sha256=c.digest(state), origin='approximate_program_coordinates')],
        recovered_source=recovered.get('source') if recovered else None,
        initial_origin='revalidated_complete_v5_response' if recovered else 'new_model_proposal',
        causal_structure_identified=False, probabilities_estimated=False, one_world_only=True)
    for name, value in [('G_full.json', state), ('final_audit.json', audit), ('scm_trace.json', trace)]:
        atomic_write(dest/name, value)
    summary = dict(status='complete_needs_review', world_exported=True, observed=len(observed['objects']),
        initial_new=len(initial['objects']), content_added=len(coverage['additional_objects']),
        unmapped_observed=len(audit['unmapped_observed_ids']),
        duplicate_aliases=len(coverage['aliases']), new=len(config['objects']), observed_preserved=True,
        geometry_removed=0, original_view_overlap_ids=audit['geometry_advisory']['blocking_visibility_ids'],
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),
        one_world_only=True, coverage_review_executed=True, probabilities_estimated=False,
        semantics_verified=False, physical_validity_verified=False,
        output_files={p.name:sha(p) for p in dest.iterdir() if p.is_file()})
    atomic_write(out/'summary.json', summary); return summary


def saved_summary(scene):
    path = scene/'completion/summary.json'
    if not path.exists(): return None
    value = read(path)
    for name, expected in value['output_files'].items():
        if sha(scene/'completion/world_01'/name) != expected: raise ValueError('Saved world changed: '+name)
    return value


@contextmanager
def run_lock(root):
    import fcntl
    with (root/'.generate.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(handle, fcntl.LOCK_UN)


def generate(root, backend=None):
    root = Path(root).resolve(); suite = check(root); client = backend; records = []
    blocked = {s['scene']:s for s in suite['blocked']}
    with run_lock(root):
        for item in suite['scenes']:
            scene = root/'scenes'/item['id']
            if item['id'] in blocked:
                result = dict(status='blocked_observation', world_exported=False, error=blocked[item['id']]['error'])
            else:
                result = saved_summary(scene)
                if result is None:
                    try:
                        if client is None: client = DeferredLocalJSON(suite['local_model'])
                        path = read(root/META).get('recovery', {}).get('scene_files', {}).get(item['id'])
                        result = execute(scene, client, suite['seed'], read(path) if path else None)
                    except Exception as exc:
                        out = scene/'completion'; out.mkdir(exist_ok=True)
                        (out/'error.txt').write_text(traceback.format_exc())
                        result = dict(status='failed', world_exported=False, error=type(exc).__name__+': '+str(exc))
                        atomic_write(out/'last_failure.json', result)
            records.append(dict(scene=item['id'], **result)); print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed', records=records)


def prepare_repair(root, source, selected=None):
    """Revalidate the complete first v5 response; do not sample another world.

    Source prompts, original image/model settings, EOS and accepted F are
    verified before creating a new run. All proposed instances are retained;
    the pending same-world content/identity review still runs on the GPU.
    """
    from . import functional_pano_world_v5 as previous
    source = Path(source).resolve(); suite = previous.check(source)
    requested = list(selected or suite['ready'])
    if not requested or not set(requested) <= set(suite['ready']):
        raise ValueError('Repair needs ready observations from the v5 run')
    bindings = {str(source/previous.META):sha(source/previous.META)}; recovered = {}
    for sid in requested:
        scene = source/'scenes'/safe_scene(sid); observed, context = make_context(scene)
        folder = scene/'completion/calls'
        with Image.open(scene/'observation/input.png') as im: data = provider.image_bytes(im.convert('RGB'))
        f_path = folder/'functional_organization.accepted.json'; accepted_f = read(f_path)
        functional = c.functional_answer(accepted_f['value'], observed)
        classes = {k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE}
        expected = [('functional_organization', previous.FUNCTIONAL_PROMPT, dict(B=context),3072),
                    ('joint_world_configuration',previous.CONFIGURATION_PROMPT,
                     dict(F=functional,B=context,DATASET_OBJECT_CLASSES=classes),8192)]
        raw_values = {}
        for stage, instruction, inputs, budget in expected:
            request_path = folder/(stage+'.request.json'); response_path = folder/(stage+'.json')
            generation_path = folder/(stage+'.generation.json')
            request, raw, generation = read(request_path), read(response_path), read(generation_path)
            prompt = instruction+'\nINPUTS_JSON:\n'+json.dumps(inputs,ensure_ascii=False,allow_nan=False)
            if (request['prompt'] != prompt or request['seed'] != suite['seed'] or
                    request['max_tokens'] != budget or request['model'] != suite['local_model'] or
                    request['generation'] != GREEDY or request['text_only'] or
                    request['canonical_image_sha256'] != hashlib.sha256(data).hexdigest()):
                raise ValueError('Prior request differs from the bound v5 mechanism: '+stage)
            if generation.get('finish_reason') != 'eos' or not generation.get('ended_with_eos'):
                raise ValueError('Prior response is not complete EOS: '+stage)
            if stage == 'functional_organization':
                signature = c.digest(dict(prompt=prompt,seed=suite['seed'],budget=budget,image_sha256=data.hex()))
                if (accepted_f['input_sha256'] != signature or accepted_f['value_sha256'] != c.digest(raw)
                        or c.digest(accepted_f['value']) != c.digest(raw)):
                    raise ValueError('Accepted F differs from its actual response')
            raw_values[stage] = raw
            for path in (request_path,response_path,generation_path): bindings[str(path)] = sha(path)
        initial = c.proposal_answer(raw_values['joint_world_configuration'], observed)
        recovered[sid] = dict(F=accepted_f['value'], proposal=raw_values['joint_world_configuration'],
            B_sha256=c.digest(context), source=str(scene),
            source_attempt='first_complete_original_response_not_format_retry',
            id_translation={o['key']:o['id'] for o in initial['objects']},
            normalization='response_local_keys_to_world_IDs_and_nonnegative_camera_clearance')
        bindings[str(f_path)] = sha(f_path)
    result = prepare(root, source, requested, model=suite['local_model'],seed=suite['seed'])
    root = Path(root).resolve(); folder = root/'recovered_inputs'; folder.mkdir(); scene_files = {}
    for sid, value in recovered.items():
        path = folder/(sid+'.json'); atomic_write(path,value); scene_files[sid] = str(path); bindings[str(path)] = sha(path)
    meta = read(root/META); meta['recovery'] = dict(source=str(source),scene_files=scene_files,bindings=bindings)
    atomic_write(root/META,meta); check(root)
    return dict(result,revalidated_proposals=len(recovered),pending_stage='surrounding_content_review')


def report(root, render=True):
    from .assembly_presentation_visual import render_world
    from .functional_pano_visual_v5 import write_explanation
    root = Path(root).resolve(); suite = check(root); records = []; cards = []
    blocked = {s['scene']:s for s in suite['blocked']}
    for item in suite['scenes']:
        sid = item['id']; scene = root/'scenes'/sid
        if sid in blocked:
            record = dict(status='blocked_observation', world_exported=False, error=blocked[sid]['error'])
        else:
            failure = scene/'completion/last_failure.json'
            record = saved_summary(scene) or (read(failure) if failure.exists() else dict(status='not_run', world_exported=False))
        records.append(dict(scene=sid, **record)); gallery = root/'gallery'/sid; world = scene/'completion/world_01'
        if (world/'G_full.json').exists() and render:
            signature = dict(state_sha256=sha(world/'G_full.json'), rgb_sha256=sha(scene/'observation/input.png'))
            marker = gallery/'render_binding.json'
            if not marker.exists():
                if gallery.exists():
                    index = 1
                    while gallery.with_name(gallery.name+'_partial_'+str(index)).exists(): index += 1
                    gallery.rename(gallery.with_name(gallery.name+'_partial_'+str(index)))
                with Image.open(scene/'observation/input.png') as im:
                    render_world(read(world/'G_full.json'), im, item['hfov'], gallery)
                write_explanation(world, gallery); atomic_write(marker, signature)
            elif read(marker) != signature: raise ValueError('Saved gallery differs from current state')
        link = '<p><a href="gallery/'+escape(sid)+'/index.html">世界状态</a> · <a href="gallery/'+escape(sid)+'/scm_explanation.html">功能组织与补全依据</a></p>' if (gallery/'index.html').exists() else ''
        cards.append('<article><h2>'+escape(sid)+'</h2><pre>'+escape(json.dumps(record, ensure_ascii=False, indent=2))+'</pre>'+link+'</article>')
    result = dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',
                  scheduled=len(records), exported=sum(r['world_exported'] for r in records), records=records)
    atomic_write(root/'results.json', result)
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6</title><style>body{font:16px system-ui;margin:24px}pre{white-space:pre-wrap}article{border-top:1px solid #ccc}</style>'
        '<h1>CauPano：局部观测 → 合理完整的周围对象世界</h1><p>功能组织、联合配置、一次内容覆盖检查、程序粗布局。蓝色为观测，橙色为新增。ERP 是对象状态投影。</p>'+''.join(cards))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'check', 'generate', 'report', 'status', 'repair'))
    parser.add_argument('--root', type=Path, required=True); parser.add_argument('--observations-from', type=Path)
    parser.add_argument('--scene', action='append'); parser.add_argument('--model', type=Path)
    parser.add_argument('--repair-from', type=Path)
    parser.add_argument('--seed', type=int, default=3407); args = parser.parse_args()
    if args.scene and args.action not in ('prepare','repair'): parser.error('--scene selects a new schedule during prepare/repair')
    try:
        if args.action == 'prepare':
            if not args.observations_from: parser.error('prepare needs --observations-from')
            result = prepare(args.root, args.observations_from, args.scene, args.model, args.seed)
        elif args.action == 'repair':
            if not args.repair_from: parser.error('repair needs --repair-from V5_ROOT')
            result = prepare_repair(args.root, args.repair_from, args.scene)
        elif args.action == 'generate': result = generate(args.root)
        elif args.action == 'check':
            suite = check(args.root); result = dict(status='verified_no_model_calls', ready=len(suite['ready']), blocked=len(suite['blocked']))
        else: result = report(args.root, render=args.action == 'report')
        print(json.dumps({k:v for k,v in result.items() if k != 'records'}, ensure_ascii=False), flush=True)
        return int(result['status'] == 'partial_or_failed' and args.action in ('generate', 'report'))
    except (ValueError, KeyError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, str(exc)+'\n')


if __name__ == '__main__': sys.exit(main())


