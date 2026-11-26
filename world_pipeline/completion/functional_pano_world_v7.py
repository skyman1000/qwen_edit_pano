"""Shared-instance functional v7: one local RGB + frozen observations -> one SCM world.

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
from . import functional_pano_contracts_v7 as c
from . import world_generation as provider
from .assembly_taxonomy import VOCABULARY, vocabulary
from .category_bridge import MAPPING
from .organized_local_world import observed_source

META = 'functional_pano_v7_run.json'
SCRIPT = ROOT/'qwen_edit_pano/scripts/complete_functional_pano_world_v7.sh'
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
                              'C': 'shared-instance compositions and relation intents plus one compiled-world review(F,B,U_C)',
                              'X': 'group anchors, offsets, support, near projection and facing(C,B)'},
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


FUNCTIONAL_PROMPT = '''Abduce ONE plausible functional organization of the space surrounding this LOCAL
RGB and frozen observed subset O. Complete a reasonably furnished 360-degree object world, not just
repair the minimum missing essentials of visible activities. The photograph is a partial sector.
Use concrete original visual cues and observed instances; distinguish them from assumptions about unseen
organization. Never use imagined objects as original visual evidence. An activity already being usable
does not make the rest of the space empty. Do not infer a resident biography or a specific adjacent room
from a doorway alone. Choose one compatible interpretation, not alternative worlds or probabilities.
Return scene_use, visual_basis:[{observed_ids:[exact O IDs],cue:concrete visible statement}],
unseen_organization, activity_groups:[{id:short ID,activity,organization,observed_anchor_ids:[O IDs],
object_roles:[ordinary roles, including optional contents],relation_intent:how objects are used together}],
assumptions:[strings], visible_omissions:string. No fixed activity/object/direction count. Roles are
organization hints, NOT an eligibility whitelist or a gate that allows only essential additions.
Empty observed_ids are legal for a visible image cue missing from O. Actual visible omissions are not
hidden objects to transplant behind the camera. Do not describe a hypothesized object as already seen.
'''

CONFIG_FORMAT = '''Return world_reason:string, groups:array, objects:array, relations:array.
Each group: {key,activity,reason,function_ref,anchor_ref,offset_m:[x,y,z],yaw_deg,members:[{ref,role}]}.
function_ref is an F activity id or null (ordinary compatible organization may go beyond F's groups).
anchor_ref is "camera" or an exact OBSERVED ID, not an invented floor/wall. offset_m is a camera-axis
translation from that anchor's centre. yaw_deg rotates the group's local offsets about camera Y.
members references existing observed objects and shared instances from other groups, with their roles.
Each NEW object: {key,category_id,description,reason,group_key,role,size_m:[width,height,depth],
offset_m:[x,y,z],yaw_deg}. The program automatically registers this object as a member of group_key;
you need not repeat its primary membership. Other groups may reference the SAME key/ID without creating
another physical instance. A new object is defined once. Choose category_id FIRST from the dataset table,
then retain the concrete subtype in description. A room/zone is never a physical misc object.
size_m is FULL intrinsic size in metres. offset_m is relative to the group's centre IN THE GROUP FRAME;
object yaw_deg is relative to group yaw. Centre = anchor centre + group offset + rotated object offset.
Camera X=right, Y=image-up, Z=forward, metres. Camera is the origin, not a room centre or furniture anchor.
Negative Y is below the camera, not a height above a known floor. Use O's approximate levels/scale when
useful, but floor/gravity/walls are not certified. Place plausible furnishings at meaningful room-scale
positions around the camera; do not just put every object on a view boundary or at the same default Y.
Keep related objects together using meaningful offsets. Original RGB/O constrain the chosen continuation.
Relations explicitly reference instances: {type,a,b,reason,...}. Types and extra fields:
on_top: optional offset_xz:[dx,dz] in CAMERA axes. The program sets Y from the host's AABB top and clips
the child's footprint to that box when it fits. If omitted, the planned XZ offset is preserved.
offset: required offset_m:[dx,dy,dz] in CAMERA axes, sets centre(a)=centre(b)+offset.
near: required distance_m:[min,max], a broad horizontal CENTRE-distance range in metres, not surface gap.
facing: no extra fields, approximate useful front toward b. Use facing only where a meaningful front exists.
Use at most one primary on_top/offset placement per new a; near/facing may accompany it. Primary placement
dependencies must not cycle. near is a soft range, not a reason to resize/remove an object. Observed
subjects may be described by relations, but never moved. No support tree is required for all objects.
Use on_top when explicitly claiming an object belongs on a surface; otherwise text alone does not execute
support. Unknown architecture is not an excuse to invent floor/wall objects. All entities coexist in ONE
world. All references are exact O IDs or local keys in this response. No quantity or directional quotas.
'''

CONFIGURATION_PROMPT = '''Construct ONE reasonably complete surrounding object world using F, original
RGB, O and ordinary indoor knowledge. Jointly decide functional compositions, physical instances, everyday
contents and their rough arrangement. Think about how the photographed sector fits into the surrounding
space, not just the few additions essential for visible activities. Existing photographed instances are
already present: REFERENCE their O IDs in groups, rather than relisting them as NEW. A single desk/chair
may serve several activities. Distinct unseen instances of the same class remain allowed when they form
a coherent separate arrangement. Do not copy photographed descriptions and relocate those instances.
Choose an ordinary compatible realization of a function instead of accumulating all alternative realizations.
Reasonable decor/storage/ordinary belongings are allowed, not only indispensable equipment. Propose
hidden contents, not missed visible instances. The unseen world is a hypothesis, not recovered truth.
''' + CONFIG_FORMAT

REVIEW_PROMPT = '''Review and if needed revise this SAME world for coherent surrounding contents,
instance identity, functional use and coarse spatial arrangement. The image shows original RGB on the
left and a PROPOSED XZ box plan on the right; only the original photograph/O are visual evidence. The
numeric PREVIEW is the result of the actual program, not just intended positions. Use its actual XYZ,
dimensions, ranges and relation measurements. Check implausible near-camera crowding, independently
defined copies of photographed objects, scattered functional members, impossible surface contact and
important ordinary content missing from the chosen surrounding organization. Box overlaps alone do not
prove shape collision or duplicate identity. Camera Y is not a verified gravity direction.
Return the FULL revised world_reason, groups, objects, relations, plus review_notes:string and
aliases:[{duplicate_id,canonical_id,reason:same-physical-instance evidence}]. Keep every selected NEW ID
as an object's key unless explicitly identifying it as the SAME physical instance as another known ID.
Use final hidden_ IDs for prior instances; extra new objects use fresh local keys. You can revise NEW
descriptions, categories, sizes, offsets, group bindings and relations; NEVER redefine an observed object.
Do not shrink the inventory just because an observed role is satisfied; same class/role is not identity.
Correct reasonable relation intents by changing new placements rather than hiding geometric errors by
deleting the intent. Remove/replace an intent only when its semantics is wrong and explain in review_notes.
This is one whole-world review, not a search over candidate worlds. An unchanged complete configuration,
no additions, or no identity aliases is legal. Do not add unrelated functions or invented visual evidence.
''' + CONFIG_FORMAT


def execute(scene, client, seed=3407, functional_override=None):
    from .functional_pano_visual_v7 import review_canvas
    observed, context = make_context(scene)
    out = scene/'completion'; out.mkdir(exist_ok=True)
    dest = out/'world_01'; dest.mkdir(exist_ok=True)
    ask = Questions(client,out,seed)
    with Image.open(scene/'observation/input.png') as im: image = im.convert('RGB').copy()
    if functional_override is None:
        functional = ask('functional_organization',FUNCTIONAL_PROMPT,dict(B=context),
            lambda v:c.functional_answer(v,observed),4096,image)
    else:
        functional = c.functional_answer(functional_override,observed)
    classes = {k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE}
    inputs = dict(F=functional,B=context,DATASET_OBJECT_CLASSES=classes)
    initial = ask('joint_world_configuration',CONFIGURATION_PROMPT,inputs,
        lambda v:c.configuration_answer(v,observed,functional),12288,image)
    preview, preview_audit = c.compile_world(observed,initial,context['hfov'],context['image_size'])
    atomic_write(out/'preview_world.json',preview)
    atomic_write(out/'preview_audit.json',preview_audit)
    canvas = review_canvas(image,preview,len(observed['objects']),context['hfov'])
    canvas.save(out/'review_input.png')
    config = ask('compiled_world_review',REVIEW_PROMPT,
        dict(inputs,SELECTED_WORLD=c.model_configuration(initial),PREVIEW=c.preview_packet(preview,preview_audit)),
        lambda v:c.configuration_answer(v,observed,functional,previous=initial),16384,canvas)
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
        functional_origin='model_node_intervention' if functional_override is not None else 'visual_abduction',
        intervention_scope='conditional_hidden_organization_with_frozen_O_not_real_world_counterfactual',
        records=[dict(node='F',parents=[],output_sha256=c.digest(functional)),
                 dict(node='C',parents=['F'],output_sha256=c.digest(config),origin='joint_configuration_and_one_compiled_world_review'),
                 dict(node='X',parents=['C'],output_sha256=c.digest(state),origin='deterministic_approximate_relations')],
        initial_origin='fresh_v7_joint_configuration',causal_structure_identified=False,one_world_only=True)
    for name,value in [('G_full.json',state),('final_audit.json',audit),('scm_trace.json',trace)]:
        atomic_write(dest/name,value)
    summary = dict(status='complete_needs_review',world_exported=True,observed=len(observed['objects']),
        initial_new=len(initial_ids),content_added=len(final_ids-initial_ids),new=len(final_ids),
        duplicate_aliases=len(config['aliases']),observed_preserved=True,geometry_removed=0,
        unmapped_observed=len(audit['unmapped_observed_ids']),
        original_view_overlap_ids=audit['geometry_advisory']['blocking_visibility_ids'],
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),
        relation_intents=len(config['relations']),unresolved_movable_relations=len(audit['unresolved_movable_relations']),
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
                        result = execute(scene,client,suite['seed'],overrides.get(item['id']))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','check','status','generate'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--observations-from',type=Path)
    parser.add_argument('--scene',action='append')
    parser.add_argument('--scene-plan',type=Path)
    parser.add_argument('--subset',choices=('dev','heldout','all'),default='dev')
    parser.add_argument('--model'); parser.add_argument('--seed',type=int,default=3407)
    parser.add_argument('--functional-override',type=Path)
    args = parser.parse_args()
    try:
        if args.action=='prepare':
            if not args.observations_from: parser.error('prepare needs --observations-from')
            if args.scene and args.scene_plan: parser.error('Choose --scene OR --scene-plan')
            selected = args.scene
            if args.scene_plan:
                plan = read(args.scene_plan)
                selected = plan['dev']+plan['heldout'] if args.subset=='all' else plan[args.subset]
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


