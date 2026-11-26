"""Scene-completion v3: one local RGB + frozen observations -> one SCM world.

Local Qwen is loaded ONLY by generate. prepare/check/status/report are CPU-only.
Existing modules/results remain untouched. No panorama Adapter is invoked.
"""
import argparse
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
from . import anchored_scm_contracts_v3 as c
from . import anchored_scm_geometry_v1 as geometry
from . import world_generation as provider
from .assembly_taxonomy import VOCABULARY, vocabulary
from .category_bridge import MAPPING
from .organized_local_world import observed_source
from .placement_program_contracts import name_review

META = 'anchored_scm_v3_run.json'
SCRIPT = ROOT/'qwen_edit_pano/scripts/complete_anchored_scm_world_v3.sh'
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
        image_use='same_local_RGB_for_visual_evidence_and_functional_abduction', adapter_connected=False,
        construction_semantics='conditional_hidden_world_simulator_not_identified_real_world_causal_model'))
    write(root/'model_structure.json', dict(parents=c.PARENTS, fixed_context=c.CONTEXT,
        structural_equations={'F': 'fixed abducted functional hypothesis U_F or do(F)',
                              'V': 'one_joint_scene_configuration(F,B,U_V), then identity and role readout',
                              'R': 'Qwen_relations_and_group_prior(F,V,B,U_R)',
                              'X': 'program_group_layout_and_sparse_constraint_solver(V,R,B,U_X)'},
        abduction='(RGB,estimated_O,visual_evidence) -> one F; inference, not physical causation',
        U='fixed semantic policies, greedy decoding, seed and deterministic solver choices; not inferred true-world noise',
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
    intervention = meta.get('intervention')
    if intervention:
        for path, expected in intervention['bindings'].items():
            if sha(path) != expected:
                raise ValueError('Factual trace or intervention changed: '+path)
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

    The seed is per request, independent of call order and intervention call
    counts. A same-stage schema repair is not a sampled alternative world.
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


def mapping_answer(value):
    c.keys(value, ('category_id', 'entity_kind', 'reason'))
    cid = value['category_id']
    if value['entity_kind'] not in ('physical_object', 'spatial_region', 'uncertain'):
        raise ValueError('Invalid entity_kind')
    if cid is not None and (type(cid) is not int or str(cid) not in vocabulary()['categories']
                            or value['entity_kind'] != 'physical_object'):
        raise ValueError('Use an allowed category integer for a physical object, or null')
    c.text(value['reason'], 'mapping reason')
    return deepcopy(value)


def map_category(name, ask, stage):
    decision = name_review(name)
    if decision['status'] == 'mapped':
        return decision['category_id'], decision['category_source'], decision
    if decision['status'] in ('excluded', 'needs_name'):
        raise ValueError('Ineligible or nonspecific instance name: '+name)
    answer = ask(stage,
        'Classify this WHOLE concrete noun phrase using the fixed dataset class table. Preserve compound meaning. '
        'Return exactly {category_id:integer or null,entity_kind:physical_object|spatial_region|uncertain,reason:text}. '
        'Do not force an unrelated object or default misc. This is a label decision, not an inventory revision.',
        dict(name=name, category_table=vocabulary()['categories']), mapping_answer, 512)
    if answer['category_id'] is None:
        raise ValueError('No defensible dataset mapping for fixed instance: '+name)
    return answer['category_id'], 'model_classification_unverified', answer


def observed_category_projection(observed):
    """Read-only lexical projection; no changes to frozen observed records.

    Conflicting/missing lexical evidence stays unresolved. This is a sidecar,
    not an Adapter input and not a claim that its semantic decision is true.
    """
    projected = []
    for obj in observed['objects']:
        cid = obj['category_id']['value']; candidates = []; audits = []
        if cid is None:
            for name in dict.fromkeys([obj.get('raw_category'), obj.get('description')]):
                if not isinstance(name, str) or not name.strip():
                    continue
                decision = name_review(name); audits.append(dict(name=name, decision=decision))
                if decision['status'] == 'mapped':
                    candidates.append(decision['category_id'])
            if len(set(candidates)) == 1:
                cid = candidates[0]
        projected.append(dict(id=obj['track_id'], original_category_id=obj['category_id']['value'],
            projected_category_id=cid, category_label=vocabulary()['categories'].get(str(cid)),
            source='frozen_original' if obj['category_id']['valid'] else 'lexical_sidecar_unverified',
            lexical_evidence=audits))
    return dict(objects=projected, observed_objects_modified=False, geometry_modified=False,
                unresolved_ids=[o['id'] for o in projected if o['projected_category_id'] is None],
                adapter_input=False, semantics_verified=False)


def alias_answer(value, new, observed):
    c.keys(value, ('aliases',))
    known = {o['id'] for o in new} | {o['track_id'] for o in observed['objects']}
    new_ids = {o['id'] for o in new}; aliases = {}; reasons = {}
    for row in c.array(value['aliases'], 'aliases', c.CAPACITY['objects']):
        c.keys(row, ('duplicate_id', 'canonical_id', 'reason'))
        a, b = row['duplicate_id'], row['canonical_id']
        if a not in new_ids or b not in known or a == b or a in aliases:
            raise ValueError('Alias source must be a unique NEW ID; target an existing different identity')
        aliases[a] = b; reasons[a] = c.text(row['reason'], 'alias reason')
    for start in aliases:
        seen = set(); node = start
        while node in aliases:
            if node in seen:
                raise ValueError('Cyclic identity aliases')
            seen.add(node); node = aliases[node]
    return dict(aliases=aliases, reasons=reasons)


SCENE_INVENTORY_INSTRUCTION = """Complete ONE coherent surrounding object world conditioned on F and the
fixed LOCAL observation subset B. First consider the total configuration, including the photographed
instances, then output only its genuinely UNSEEN extra instances. All proposed records coexist in this
one world. Existing functional roles being satisfied is NOT a scene-completion stopping rule.
Choose a plausible composition and number of instances jointly from the functional organization and
ordinary scene knowledge. Do not require a functional deficit before proposing an instance; complementary
or ordinary contents can belong to an already usable functional group. Do not expand into unsupported
specialist activities, adjacent rooms, or a standard furniture checklist. No count/direction/occupancy quota.

Return an object with exactly world_reason (string), groups (array), objects (array).
Each groups entry has exactly group_id (an exact F group ID), observed_anchor_ids (array of exact observed
IDs), completion_reason (string explaining that group's completed organization, including why no additions
were selected if applicable). Cover every F group once. world_reason explains the ONE overall chosen
configuration and its unseen assumptions; observations are a partial inventory, not an exhaustive room.
Each objects entry has exactly key (unique short alphanumeric local key), name (concrete physical noun),
group_id (exact F group ID), functional_reason (its contribution to the group's full organization),
distinct_reason (why it is a separate unseen physical instance rather than an alias of a photographed one),
offers_top (boolean: a usable camera-Y box-top proxy is plausible).

Never list a photographed instance in objects; refer to its existing obs_ID as an anchor instead. A visible
object missed by the frozen observation detector is a visible omission, NOT a hidden instance to relocate
behind the camera; respect F.observed_limitations. Same type or function does not imply the same physical
identity: distinct instances are allowed when the chosen organization justifies them. New objects and
ordinary scene priors are hypotheses, never original visual evidence. Use specific names that correspond
to the dataset physical classes or a defensible mapping to them. Do not output role IDs, role fulfillments,
coordinates, dimensions, walls, floors, ceilings or abstract zones. Program-owned identities, taxonomy and
layout follow this proposal. An empty objects array is allowed after considering the surrounding scene;
never produce additions merely to make this array nonempty.
"""


def mechanism_v(functional, observed, context, ask):
    # Always execute a total-configuration proposal. Role readouts happen AFTER
    # selection and cannot prevent it, even when every role is already usable.
    proposal = ask('V_scene_inventory', SCENE_INVENTORY_INSTRUCTION,
        dict(F=functional, B=context, category_table=vocabulary()['categories']),
        lambda value: c.scene_inventory_answer(value, functional, observed), 6144)
    group_numbers = {group['id']: i for i, group in enumerate(functional['groups'])}
    counts = {}; objects = []
    for item in proposal['objects']:
        gid = item['group_id']; index = counts.get(gid, 0); counts[gid] = index+1
        objects.append(dict(id=f'new_g{group_numbers[gid]:02d}_{index:03d}', name=item['name'],
            group_id=gid, offers_top=item['offers_top'], distinct_reason=item['distinct_reason'],
            functional_reason=item['functional_reason']))
    proposed_count = len(objects); aliases = dict(aliases={}, reasons={})
    if objects:
        aliases = ask('V_identity_review',
            'Review the ONE instance registry for aliases of the SAME physical instance or an accidentally '
            're-proposed photographed instance. Return exactly {aliases:[{duplicate_id:"NEW ID",'
            'canonical_id:"existing ID",reason:string}]}. Equal category/name/function does NOT establish '
            'identity. Keep distinct instances when uncertain. Do not merge belongings or parts with '
            'furniture merely because they are functionally related. No new objects, layout or changed F. '
            'An empty aliases array is legal; merge only an unambiguous duplicated proposal.',
            dict(F=functional, B=context, objects=objects),
            lambda value: alias_answer(value, objects, observed), 2048)
        objects = [obj for obj in objects if obj['id'] not in aliases['aliases']]
    mappings = {}
    for obj in objects:
        oid = obj['id']; cid, source, audit = map_category(obj['name'], ask, 'V_category_'+oid)
        mappings[oid] = audit
        size = ask('V_size_'+oid,
            'Estimate realistic FULL intrinsic physical dimensions in metres for this fixed instance. '
            'Return exactly {size_m:[width,height,depth]}. Do not shrink to fit a layout; no coordinates, '
            'other objects or revised inventory. Width is local X and depth local Z before yaw.',
            dict(object=obj, F=functional, B=context), _size_answer, 512)
        obj.update(category_id=cid, category_source=source, size_m=size['size_m'])
    known = {obj['track_id'] for obj in observed['objects']} | {obj['id'] for obj in objects}
    groups = []
    for gi, group in enumerate(functional['groups']):
        bindings = []
        for ri, role in enumerate(group['roles']):
            binding = ask(f'V_bind_g{gi:02d}_r{ri:02d}',
                'Read out ONLY FIXED_ROLE against the already selected, immutable ONE-world inventory. '
                'Return exactly instance_ids (array of exact IDs from ALLOWED_INSTANCE_IDS), unmet_reason '
                '(null if at least one instance is selected; otherwise explain the unmet role). '
                'Reuse observed IDs when applicable. Do not propose objects, additional needs, role IDs, '
                'another role, or revisions of the inventory. A role can already be fulfilled by observations '
                'while the group also contains complementary hidden instances. This readout does not decide '
                'whether hidden objects are allowed to exist. Do not falsely bind an irrelevant instance.',
                dict(F_scope=dict(scene_use=functional['scene_use'],
                                  unseen_organization=functional['unseen_organization'], group=group),
                     FIXED_ROLE=role, B=context, objects=objects, ALLOWED_INSTANCE_IDS=sorted(known)),
                lambda value: c.role_binding_answer(value, known), 1024)
            bindings.append(dict(role_id=role['id'], **binding))
        groups.append(dict(id=group['id'], fulfillments=bindings))
    value = c.validate_v(dict(groups=groups, objects=objects), functional, observed)
    return value, dict(category_decisions=mappings, identity_aliases=aliases,
        fulfillment_rows_owned_by='program_not_model',
        scene_completion=dict(source='joint_scene_configuration', proposal_executed=True,
            world_reason=proposal['world_reason'], groups=proposal['groups'],
            proposed_new_instances=proposed_count, retained_new_instances=len(objects),
            original_proposal=proposal, role_coverage_used_as_generation_gate=False))


def _size_answer(value):
    c.keys(value, ('size_m',))
    if not c.finite_vector(value['size_m'], 3) or min(value['size_m']) <= 0:
        raise ValueError('Full size_m must be three positive finite metres')
    return deepcopy(value)


R_INSTRUCTION = '''Create intended relations and ONE shared local layout prior for CURRENT_GROUP.
Return exactly {group_id:"exact group",seed:{view_side:"left|right|rear",along_m:0,clearance_m:1,
center_y_m:-0.5,yaw_deg:0,vertical_assumption:"explicit camera-Y hypothesis"},
offsets:[{id:"each local NEW ID",offset_m:[0,0,0],yaw_deg:0}],relations:[]}.
seed places the whole group envelope outside the ORIGINAL horizontal view: rear along_m=X, clearance behind Z=0;
left/right along_m=Z, clearance beyond the camera-side frustum. It is NOT a room boundary or quota.
offset_m is in the group's yaw-rotated local axes; local yaw adds to group yaw. center_y_m is the GROUP ENVELOPE
centre in camera Y, not height above a floor. Consider the observed numeric levels, unequal object heights and
support assumptions; no common Y=0 default. Camera axes X=right,Y=image-up,Z=forward, gravity unverified.
All instance IDs, dimensions, classes and observations are fixed. Relations always have NEW a from CURRENT_GROUP,
and another existing b (new or observed). Use few functional relations, but express intended support explicitly.
Supported exact forms, each with a short functional reason:
{type:"on_top",a:"child",b:"host",reason:text,surface_assumption:text}:
  child bottom=host top, zero gap, child XZ AABB contained in host XZ; host new instance must offer_top in V.
  Box top and camera-Y alignment are hypotheses, not verified gravity or a mesh surface. No shelf-interior claim.
{type:"beside",a:ID,b:ID,axis:"x|z",side:"positive|negative",gap_m:[min,max],
 cross_offset_m:[min,max],reason:text}: whole-box face gap on camera axis, plus bounded centre difference
 on the other horizontal camera axis. Limits must describe meaningful proximity, not an arbitrary enormous range.
{type:"level",a:ID,b:ID,a_point:"bottom|center|top",b_point:"bottom|center|top",offset_m:0,
 basis:"explicit why these camera-Y levels are comparable",reason:text}.
{type:"offset",a:ID,b:ID,delta_m:[dx,dy,dz],tolerance_m:0.05,reason:text}:
 camera-axis centre difference a-b, not a group-local difference; tolerance in [0,.5] m.
{type:"facing",a:ID,b:ID,front_assumption:"local +Z describes this object's useful front",reason:text}:
 program derives new a yaw toward b from the layout prior and constrains final direction to within five degrees.
Do not assert an observed object's front from its AABB. No arbitrary overlap exceptions, support cycles, new
inventory, wall/floor/ceiling coordinates or replacement dimensions. Plain proximity does not imply support.
Relations determine final XYZ, rather than being descriptive text. Infeasible connected components remain
diagnostic, not silently accepted. Avoid exact same-volume placement of independent belongings.
'''


def mechanism_r(functional, inventory, observed, context, ask):
    groups = []
    for gi, group in enumerate(functional['groups']):
        if not any(o['group_id'] == group['id'] for o in inventory['objects']):
            continue
        def validate_group(value):
            clean = c.layout_group_answer(value, group['id'], inventory, observed)
            # Detect cross-group support cycles/conflicts before accepting the
            # current checkpoint; repair only this still-uncommitted R chunk.
            c.relation_answer([r for g in groups+[clean] for r in g['relations']], inventory, observed)
            return clean

        value = ask('R_group_'+str(gi), R_INSTRUCTION,
            dict(F=functional, V=inventory, B=context, CURRENT_GROUP=group,
                 committed_relations=groups),
            validate_group, 6144)
        groups.append(value)
    return c.validate_r(dict(groups=groups), inventory, observed)


def execute(scene, client, seed=3407, replay=None, intervention=None):
    """Run or surgically replace a mechanism; non-descendants copied exactly."""
    out = scene/'completion'; out.mkdir(parents=True, exist_ok=True)
    dest = out/'world_01'; dest.mkdir(exist_ok=True)
    ask = Questions(client, out, seed); observed, context = make_context(scene)
    values = {}; records = []; aux = {}; intervention = intervention or {}
    node = intervention.get('node'); active = c.descendants(node) if node else set(c.PARENTS)
    if replay:
        if replay['B_sha256'] != c.digest(context) or replay['U']['seed'] != seed:
            raise ValueError('Intervention must preserve the same B and fixed U')
        values['E'] = deepcopy(replay['values']['E'])
    else:
        with Image.open(scene/'observation/input.png') as im:
            image = im.convert('RGB').copy()
        values['E'] = ask('visual_evidence',
            'Inspect only the attached LOCAL RGB and describe its actual visible cues for subsequent scene '
            'abduction. Return exactly two fields: cues (array) and limitations (string). Each cue has exactly '
            'id (unique short alphanumeric identifier), claim (a concrete image-specific statement of visible '
            'objects or their arrangement), observed_ids (array of corresponding exact fixed observed IDs; '
            'empty when unmatched), bbox_xyxy_norm (four numeric normalized rectangle coordinates). '
            'Describe what is visible, rather than a generic statement that evidence exists. Distinguish useful '
            'cues rather than labelling the whole inventory with one empty statement. In limitations, record '
            'identifiable visible instances omitted by the frozen detector and the extent of unseen space; '
            'do not automatically declare the supplied inventory exhaustive. Do not modify that inventory. '
            'No invented hidden objects, inferred activities, resident history, adjacent rooms, numerical 3D '
            'or floor/gravity certainty. The claims are fallible interpretations, not verified measurements.',
            dict(observed=context['observed']), lambda v: c.evidence_answer(v, observed), 3072, image)
    for name in c.PARENTS:
        inputs = {p: values[p] for p in c.PARENTS[name]}
        if name != 'F':
            inputs['B'] = context
        origin = 'mechanism'
        if replay and name not in active:
            values[name] = deepcopy(replay['values'][name]); origin = 'factual_non_descendant_reused'
            if name == 'V':
                aux['V'] = deepcopy(replay.get('mechanism_audits', {}).get('V', {}))
        elif name == node:
            if name == 'F':
                values[name] = c.functional_answer(intervention['value'], values['E'], observed)
            elif name == 'V':
                values[name] = c.validate_v(intervention['value'], values['F'], observed)
                aux['V'] = dict(source='explicit_do_V_value_no_implicit_label_or_identity_revision')
            elif name == 'R':
                values[name] = c.validate_r(intervention['value'], values['V'], observed)
            else:
                raise ValueError('Only do(F), do(V), do(R) are supported')
            origin = 'do_replaced_mechanism'
        elif name == 'F':
            # Abduction is deliberately outside the physical DAG: this fixes U_F.
            with Image.open(scene/'observation/input.png') as im:
                image = im.convert('RGB').copy()
            values[name] = ask('abduct_F',
                'Abduce ONE plausible functional organization of the COMPLETE surrounding indoor space from '
                'this attached LOCAL RGB, ORIGINAL E cues and frozen estimated observations B. Explain how '
                'the photographed part fits into a plausible surrounding organization, rather than only '
                'summarizing uses of already photographed objects or checking whether those uses already work. '
                'Functional adequacy of visible instances does not determine the contents of unseen space. '
                'Use scene knowledge for unobserved organization while disclosing the actual assumptions. '
                'Return exactly scene_use (string), unseen_organization (string), observed_limitations (string), '
                'groups (array), assumptions (array of strings). Each group has exactly id (short identifier), '
                'activity (string), organization (string describing functional composition/arrangement of that '
                'group in the chosen complete world), observed_anchor_ids (array of exact observed IDs), '
                'evidence_refs (array of exact original E cue IDs), assumptions (array of concrete unverified '
                'choices), roles (array). Each role has exactly id (unique within its group), purpose (string), '
                'necessity (essential, ordinary or optional). Role necessity describes the chosen hypothesis, '
                'not a proven requirement of the real room. Roles explain activities, not a closed furniture '
                'eligibility list. An already usable group can still have reasonable unseen composition. '
                'observed_limitations must distinguish visible omissions from genuinely unseen surroundings; '
                'visible omissions cannot be relocated as hidden objects. Ground evidence_refs only in actual '
                'original cues; scene priors and new objects are never visual evidence. Do not copy generic '
                'schema descriptions as claims or assumptions. Weak evidence warrants less specific organization, '
                'not invented resident biographies, specialized equipment or adjacent rooms. Empty groups are '
                'legal if no group is warranted; do not fill quotas. No fixed furniture template, concrete '
                'instance inventory, metric layout, probabilities, alternatives or assumed known floor/wall geometry.',
                dict(E=values['E'], B=context), lambda v: c.functional_answer(v, values['E'], observed), 4096, image)
            origin = 'abducted_root_fixed_as_U_F'
        elif name == 'V':
            values[name], aux['V'] = mechanism_v(values['F'], observed, context, ask)
        elif name == 'R':
            values[name] = mechanism_r(values['F'], values['V'], observed, context, ask)
        else:
            state, solver = geometry.solve(observed, values['V'], values['R'], context['hfov'], context['image_size'])
            audit = geometry.audit_world(observed, values['V'], values['R'], state, context['hfov'], context['image_size'])
            values[name] = dict(state=state, solver=solver, audit=audit)
        record = dict(node=name, parents=c.PARENTS[name], fixed_context=c.CONTEXT[name],
                      input_sha256=c.digest(inputs), output_sha256=c.digest(values[name]), origin=origin)
        if name == 'F':
            record['abduction_input_sha256'] = c.digest(dict(E=values['E'], B=context))
        records.append(record)
        atomic_write(out/'mechanisms_checkpoint.json', dict(values=values, records=records))
    # All entry paths, including interventions and future edits, share this audit.
    c.validate_v(values['V'], values['F'], observed); c.validate_r(values['R'], values['V'], observed)
    state = deepcopy(values['X']['state']); audit = geometry.audit_world(observed, values['V'], values['R'], state,
                                                                      context['hfov'], context['image_size'])
    fgroups = {g['id']: {r['id']:r for r in g['roles']} for g in values['F']['groups']}
    essential_unmet = [dict(group=g['id'], role_id=b['role_id'], reason=b['unmet_reason'])
        for g in values['V']['groups'] for b in g['fulfillments']
        if not b['instance_ids'] and fgroups[g['id']][b['role_id']]['necessity'] == 'essential']
    # Evaluation is a leaf consuming F/V/X, not an undeclared F input to X.
    # An unmet assumed essential role is surfaced, never filled by a quota.
    completion_evaluation = deepcopy(aux.get('V', {}).get('scene_completion',
        dict(source='explicit_do_V_value', proposal_executed=False,
             role_coverage_used_as_generation_gate=False)))
    audit.update(unmet_essential_roles=essential_unmet, functional_contract_passed=not essential_unmet,
                 completion_evaluation=completion_evaluation)
    ready = audit['numeric_contract_passed'] and not essential_unmet and not values['X']['solver']['rejected_components']
    state.update(completion_model_variant=c.KIND, world_state_ready=bool(ready),
        world_state_ready_scope='dataset_categories_for_new_instances_and_declared_box_relations_not_physical_or_semantic_truth',
        observed_object_count=len(observed['objects']), new_object_count=len(values['V']['objects']),
        semantics_verified=False, physical_validity_verified=False, causal_structure_identified=False,
        scm_trace='scm_trace.json', functional_structure=values['F'], role_bindings=values['V']['groups'],
        completion_outcome='hidden_instances_proposed' if values['V']['objects'] else 'no_hidden_instances_selected',
        completion_evaluation=completion_evaluation,
        intended_relations=[r for g in values['R']['groups'] for r in g['relations']])
    c.frozen_observation(observed, state)
    trace = dict(kind=c.KIND, parents=c.PARENTS, B_sha256=c.digest(context),
        U=dict(seed=seed, decoding=GREEDY, solver=geometry.POLICY,
               root_F=deepcopy(replay['U']['root_F']) if replay else values['F']),
        intervention=intervention or None, values=values, records=records,
        mechanism_audits=aux,
        final_evaluation=dict(parents=['F', 'V', 'X'], audit_sha256=c.digest(audit),
                              world_state_ready=bool(ready), functional_contract_passed=not essential_unmet),
        causal_structure_identified=False, real_world_counterfactual_claimed=False)
    unresolved_categories = [o['track_id'] for o in observed['objects'] if not o['category_id']['valid']]
    projection = observed_category_projection(observed)
    atomic_write(dest/'observed_category_projection.json', projection)
    # Keep frozen objects byte-for-byte at the JSON object level. This sidecar
    # makes an existing observation mapping gap visible instead of inventing a class.
    atomic_write(dest/'observed_category_status.json', dict(unmapped_observed_ids=unresolved_categories,
        immutable_observation_unchanged=True, all_new_categories_mapped=True,
        unresolved_projection_ids=projection['unresolved_ids'],
        adapter_ready=False, adapter_not_connected=True))
    atomic_write(dest/'scm_trace.json', trace); atomic_write(dest/'final_audit.json', audit)
    atomic_write(dest/'solver.json', values['X']['solver'])
    atomic_write(dest/('G_full.json' if ready else 'G_diagnostic.json'), state)
    # A diagnostic is still the sole constructed world; it is never resampled or
    # silently reduced to a passing empty inventory.
    summary = dict(status='complete_needs_review' if ready else 'diagnostic_only', world_exported=bool(ready),
        world_saved=True, observed=len(observed['objects']), new=len(values['V']['objects']),
        observed_preserved=True, unmapped_observed=len(unresolved_categories),
        rejected_components=values['X']['solver']['rejected_components'],
        unmet_essential_roles=essential_unmet,
        unmet_roles=[dict(group=g['id'], **b) for g in values['V']['groups'] for b in g['fulfillments'] if not b['instance_ids']],
        relation_count=len(audit['relation_checks']), unsatisfied_relations=sum(not r['passed'] for r in audit['relation_checks']),
        completion_outcome=state['completion_outcome'],
        scene_proposal_executed=completion_evaluation['proposal_executed'],
        completion_reason=completion_evaluation.get('world_reason'),
        exact_same_box_pairs=audit['exact_same_box_pairs'], one_world_only=True,
        probabilities_estimated=False, semantics_verified=False, physical_validity_verified=False,
        intervention=node, output_files={p.name: sha(p) for p in dest.iterdir() if p.is_file()})
    atomic_write(out/'summary.json', summary)
    return summary


def saved_summary(scene):
    out = scene/'completion'; path = out/'summary.json'
    if not path.exists():
        return None
    summary = read(path)
    for rel, expected in summary.get('output_files', {}).items():
        if sha(out/'world_01'/rel) != expected:
            raise ValueError('Saved completion changed: '+str(out/'world_01'/rel))
    return summary


@contextmanager
def run_lock(root):
    import fcntl
    with (Path(root)/'.generate.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another generate process owns this run directory')
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def generate(root, backend=None):
    with run_lock(root):
        return _generate(root, backend)


def _generate(root, backend=None):
    root = Path(root).resolve(); suite = check(root); client = backend; records = []
    meta = read(root/META); intervention = meta.get('intervention'); blocked = {s['scene']: s for s in suite['blocked']}
    for s in suite['scenes']:
        sid = s['id']; scene = root/'scenes'/sid
        if sid in blocked:
            result = dict(status='blocked_observation', world_exported=False, error=blocked[sid]['error'])
        else:
            result = saved_summary(scene)
            if result is None:
                try:
                    if client is None:
                        client = DeferredLocalJSON(suite['local_model'])
                    replay = read(intervention['trace']) if intervention else None
                    operation = read(intervention['do_file']) if intervention else None
                    result = execute(scene, client, suite['seed'], replay, operation)
                except Exception as exc:
                    out = scene/'completion'; out.mkdir(parents=True, exist_ok=True)
                    result = dict(status='failed', world_exported=False, world_saved=False,
                                  error=type(exc).__name__+': '+str(exc))
                    (out/'error.txt').write_text(traceback.format_exc())
                    # Failures remain visible but are not success caches. A resume
                    # retries the same pending stage using accepted checkpoints.
                    atomic_write(out/'last_failure.json', result)
        records.append(dict(scene=sid, **result))
        print(json.dumps(records[-1], ensure_ascii=False), flush=True)
    check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed', records=records)


def prepare_intervention(root, factual_root, sid, do_file):
    factual_root = Path(factual_root).resolve(); suite = check(factual_root); safe_scene(sid)
    operation = read(do_file); c.keys(operation, ('node', 'value'))
    if operation['node'] not in ('F', 'V', 'R'):
        raise ValueError('Only do(F), do(V), do(R) are supported')
    source_scene = factual_root/'scenes'/sid
    summary = saved_summary(source_scene)
    if not summary or not summary.get('world_saved'):
        raise ValueError('Intervention requires an existing saved factual world')
    trace = source_scene/'completion/world_01/scm_trace.json'
    result = prepare(root, factual_root, [sid], seed=suite['seed'])
    root = Path(root).resolve(); shutil.copyfile(do_file, root/'do.json')
    meta = read(root/META)
    meta['intervention'] = dict(trace=str(trace), do_file=str(root/'do.json'),
        bindings={str(trace): sha(trace), str(root/'do.json'): sha(root/'do.json')})
    atomic_write(root/META, meta); check(root)
    return dict(result, operation='do('+operation['node']+')', factual_root=str(factual_root))


def report(root, render=True):
    from .assembly_presentation_visual import render_world
    from .anchored_scm_visual_v3 import write_explanation
    root = Path(root).resolve(); suite = check(root); records = []; cards = []
    blocked = {s['scene']: s for s in suite['blocked']}
    for s in suite['scenes']:
        sid = s['id']; scene = root/'scenes'/sid
        if sid in blocked:
            record = dict(status='blocked_observation', world_exported=False, error=blocked[sid]['error'])
        else:
            record = saved_summary(scene) or (read(scene/'completion/last_failure.json')
                if (scene/'completion/last_failure.json').exists() else dict(status='not_run', world_exported=False))
        record = dict(scene=sid, **record); records.append(record)
        dest = scene/'completion/world_01'; full = dest/'G_full.json'; diagnostic = dest/'G_diagnostic.json'
        state_path = full if full.exists() else diagnostic
        gallery = root/'gallery'/sid; link = ''
        if state_path.exists() and render:
            state = read(state_path); signature = dict(state_sha256=sha(state_path),
                rgb_sha256=sha(scene/'observation/input.png'), hfov=s['hfov'])
            marker = gallery/'scm_render_binding.json'
            if not marker.exists():
                if gallery.exists():
                    index = 1
                    while gallery.with_name(gallery.name+'_partial_'+str(index)).exists():
                        index += 1
                    gallery.rename(gallery.with_name(gallery.name+'_partial_'+str(index)))
                gallery.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(scene/'observation/input.png') as im:
                    render_world(state, im, s['hfov'], gallery)
                write_explanation(state, dest, gallery)
                page = gallery/'index.html'
                page.write_text(page.read_text()+'<h2>SCM 与最终一致性</h2><p><a href="scm_explanation.html">功能证据、角色绑定与逐关系检查</a></p><p><a href="../../scenes/'+sid+
                    '/completion/world_01/scm_trace.json">机制、证据和功能角色</a> · <a href="../../scenes/'+sid+
                    '/completion/world_01/final_audit.json">逐关系数值检查</a></p>')
                atomic_write(marker, signature)
            elif read(marker) != signature:
                raise ValueError('Saved gallery binding differs from final state')
        if (gallery/'index.html').exists():
            link = '<a href="gallery/'+sid+'/index.html"><img loading="lazy" src="gallery/'+sid+'/overview.png"></a>'
        display = {k: v for k, v in record.items() if k != 'output_files'}
        cards.append('<article><h2>'+escape(sid)+'</h2><pre>'+escape(json.dumps(display, ensure_ascii=False, indent=2))+'</pre>'+link+'</article>')
    result = dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',
                  scheduled=len(records), exported=sum(r['world_exported'] for r in records), records=records)
    atomic_write(root/'results.json', result)
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano anchored SCM v3</title>'
        '<style>body{font:16px system-ui;margin:24px}article{border-top:1px solid #ccc;margin-top:24px}img{max-width:100%}pre{white-space:pre-wrap}</style>'
        '<h1>CauPano：观测锚定的单世界 SCM</h1><p>仅展示当前版本。蓝色为冻结观测，橙色为推断新增。'
        'ERP 是对象状态投影，不是生成的全景照片。通过数值契约不代表真实功能、重力或支撑几何已认证。</p>'
        '<p>计划 '+str(len(records))+'，数值契约通过 '+str(result['exported'])+'。失败和诊断样本均保留。</p>'+''.join(cards))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'check', 'generate', 'report', 'status', 'intervene'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--observations-from', type=Path); p.add_argument('--scene', action='append')
    p.add_argument('--model', type=Path); p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--factual-root', type=Path); p.add_argument('--do-file', type=Path)
    a = p.parse_args()
    if a.scene and a.action not in ('prepare', 'intervene'):
        p.error('--scene selects the schedule during prepare/intervene, not a frozen run')
    try:
        if a.action == 'prepare':
            if not a.observations_from:
                p.error('prepare needs --observations-from (existing observation suite or cross-building root)')
            result = prepare(a.root, a.observations_from, a.scene, a.model, a.seed)
        elif a.action == 'intervene':
            if not a.factual_root or not a.do_file or not a.scene or len(a.scene) != 1:
                p.error('intervene needs --factual-root, one --scene and --do-file')
            result = prepare_intervention(a.root, a.factual_root, a.scene[0], a.do_file)
        elif a.action == 'check':
            suite = check(a.root); result = dict(status='verified_no_model_calls', ready=len(suite['ready']), blocked=len(suite['blocked']))
        elif a.action == 'generate':
            result = generate(a.root)
        else:
            result = report(a.root, render=a.action == 'report')
        print(json.dumps({k: v for k, v in result.items() if k != 'records'}, ensure_ascii=False), flush=True)
        return int(result['status'] == 'partial_or_failed' and a.action in ('generate', 'report'))
    except (ValueError, KeyError, FileNotFoundError, FileExistsError) as exc:
        p.exit(2, str(exc)+'\n')


if __name__ == '__main__':
    sys.exit(main())
