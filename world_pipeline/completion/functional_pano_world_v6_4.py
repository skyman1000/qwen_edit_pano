"""One functional 360-degree object world from original RGB and frozen local observation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from html import escape
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import traceback

from PIL import Image

from ..common import ROOT, read, sha, validate_graph, validate_new_output, write
from . import functional_pano_contracts_v6_4 as contract
from . import functional_pano_geometry_v6_4 as geometry
from . import functional_pano_runtime_v6_4 as runtime
from .assembly_presentation_visual import shared_bounds
from .assembly_taxonomy import VOCABULARY, vocabulary
from .category_bridge import MAPPING
from .functional_pano_contracts_v6_3_1 import generation_context, frozen_observation
from .functional_pano_io_v11 import digest, observed_source, source_closure
from .functional_pano_reporting_v6_3_1 import report_saved
from .functional_pano_world_v6 import atomic_write, make_context, run_lock
from .geometry import graph
from .qwen_upstream import DEFAULT_MODEL

META = 'functional_pano_v6_4_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_4.sh'
EXPORTS = ('G_full.json', 'objects_aabb.json', 'final_audit.json', 'scm_trace.json')
OBSERVATION = Path('qwen/observer3d/G_obs.json')
COPY_FILES = ('input.png', 'experiment.json', 'qwen/observer2d/G_2d.json', 'qwen/observer2d/summary.json',
              'qwen/observer2d/grounding.json', OBSERVATION.as_posix(), 'qwen/observer3d/summary.json',
              'qwen/observer3d/config.json')
PARENTS = {'F': ['I', 'O', 'camera'], 'C0': ['I', 'O', 'camera', 'F'], 'X0': ['C0', 'O', 'camera'],
           'D0': ['X0', 'C0', 'O', 'camera'], 'R': ['I', 'O', 'camera', 'F', 'C0', 'X0', 'D0'],
           'C1': ['C0', 'R'], 'X1': ['C1', 'O', 'camera'], 'D1': ['X1', 'C1', 'O', 'camera'],
           'G_full': ['O', 'X1', 'D1']}


def scene_key(key):
    if not isinstance(key, str) or not key or key in ('.', '..') or key != Path(key).name:
        raise ValueError(f'Invalid scene ID: {key!r}')
    return key


def validate_observation(value):
    observed = validate_graph(value)
    if observed['scope'] != 'observed' or observed.get('stage') != 'prediction' or observed.get('scene_gt_used') is not False:
        raise ValueError('Require a predicted scope=observed state with scene_gt_used=false')
    if observed['vocabulary_sha256'] != vocabulary()['category_mapping_sha256']:
        raise ValueError('Observation does not use the pinned Matterport category mapping')
    scene_key(observed['id'])
    for row in observed['objects']:
        if (row['local_evidence'] != 'visible' or not row['center_local_m']['valid'] or
                not row['size_aabb_local_m']['valid']):
            raise ValueError('Each O instance needs visible local evidence and finite estimated camera geometry')
    return observed


def select_observations(source, selected):
    source = Path(source).resolve()
    batch = source / 'batch.json'
    folders = [source / scene_key(name) for name in read(batch)['groups']] if batch.is_file() else [source]
    inputs = [batch] if batch.is_file() else []
    bindings, models, seeds = [], set(), set()
    for folder in folders:
        path = folder / 'suite.json'
        inputs.append(path)
        suite = read(path)
        for entry in suite['scenes']:
            sid = scene_key(entry['id'])
            if selected and sid not in selected:
                continue
            observed_folder, observed = observed_source(folder, entry)
            validate_observation(observed)
            if observed['id'] != sid:
                raise ValueError(f'Observed state ID differs from schedule: {sid}')
            hfov = entry['hfov']
            if not 0 < hfov < 180:
                raise ValueError(f'Invalid horizontal perspective FOV for {sid}')
            with Image.open(observed_folder / 'input.png') as image:
                if list(image.size) != read(observed_folder / 'experiment.json')['image_size']:
                    raise ValueError(f'Saved image dimensions differ for {sid}')
            files = {name: sha(observed_folder / name) for name in COPY_FILES}
            if files['input.png'] != entry['image_sha256']:
                raise ValueError(f'Image changed while preparing {sid}')
            item = {k: entry[k] for k in ('id', 'hfov', 'image_sha256')}
            item.update(building=entry.get('building'), source_group=folder.name)
            bindings.append((item, observed_folder, files))
            models.add(suite['local_model'])
            seeds.add(suite['seed'])
    ids = {item['id'] for item, _, _ in bindings}
    if not ids or len(ids) != len(bindings) or (selected and selected - ids):
        raise ValueError(f'Empty, duplicate, or unknown scene selection: {sorted(selected - ids)}')
    return bindings, inputs, models, seeds


def prepare(root, source=None, *, selected=(), model=None, seed=None, decoder='auto',
            image_path=None, observed_path=None, hfov=None, functional_override=None):
    root = validate_new_output(root)
    if (source is None) == (image_path is None):
        raise ValueError('Choose either --observations-from or --image')
    if source is not None and (observed_path is not None or hfov is not None):
        raise ValueError('--observed and --hfov are for single-image preparation')
    if decoder == 'auto':
        decoder = 'xgrammar' if importlib.util.find_spec('xgrammar') else 'json'
    if decoder not in ('json', 'xgrammar'):
        raise ValueError('Unknown decoder')
    if decoder == 'xgrammar' and importlib.util.find_spec('xgrammar') is None:
        raise ValueError('XGrammar is absent in this Python. Use --decoder json or an environment with XGrammar.')
    if source is not None:
        bindings, inputs, models, seeds = select_observations(source, set(selected))
    else:
        if selected or hfov is None or not 0 < hfov < 180:
            raise ValueError('Single-image preparation requires --hfov in (0,180) and uses no --scene selector')
        image_path = Path(image_path).resolve()
        observed_path = Path(observed_path).resolve() if observed_path is not None else None
        inputs = [image_path] + ([observed_path] if observed_path is not None else [])
        models, seeds = {str(DEFAULT_MODEL)}, {3407}
    if (model is None and len(models) != 1) or (seed is None and len(seeds) != 1):
        raise ValueError('Source suites disagree; specify --model and/or --seed')
    model = str(Path(model).resolve()) if model else str(next(iter(models)))
    seed = next(iter(seeds)) if seed is None else seed
    if not 0 <= seed < 2 ** 32:
        raise ValueError('Seed must be in [0, 2**32)')
    overrides = {}
    if functional_override is not None:
        functional_override = Path(functional_override).resolve()
        overrides = read(functional_override)
        if not isinstance(overrides, dict):
            raise ValueError('F override must map scene ID to F value')
        inputs.append(functional_override)
    input_hashes = {str(path): sha(path) for path in inputs}

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=root.name + '.prepare_', dir=root.parent) as temp:
        staging = Path(temp) / 'run'
        staging.mkdir()
        if source is None:
            if observed_path is not None:
                observed = validate_observation(read(observed_path))
            else:
                sid = scene_key(image_path.stem)
                observed = graph(sid, 'inference', 'observed', [], vocabulary()['category_mapping_sha256'])
                observed.update(scene_gt_used=False, observer='empty_supplied_local_inventory',
                                camera_geometry=dict(levelled=False, gravity_verified=False, floor_verified=False))
            sid = observed['id']
            dest = staging / 'scenes' / sid / 'observation'
            (dest / OBSERVATION).parent.mkdir(parents=True)
            with Image.open(image_path) as rgb:
                rgb.convert('RGB').save(dest / 'input.png')
                image_size = list(rgb.size)
            write(dest / OBSERVATION, observed)
            write(dest / 'experiment.json', dict(id=sid, hfov=hfov, image_size=image_size))
            image_hash = sha(dest / 'input.png')
            item = dict(id=sid, hfov=hfov, image_sha256=image_hash, building=None, source_group='single')
            bindings = [(item, None, {name: sha(dest / name) for name in
                                     ('input.png', 'experiment.json', OBSERVATION.as_posix())})]
        if set(overrides) - {item['id'] for item, _, _ in bindings}:
            raise ValueError('F override contains an unscheduled scene')
        observation_bindings = []
        for item, folder, files in bindings:
            dest = staging / 'scenes' / item['id'] / 'observation'
            if folder is not None:
                for name in files:
                    path = dest / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(folder / name, path)
            if item['id'] in overrides:
                contract.functional(overrides[item['id']], read(dest / OBSERVATION))
            observation_bindings.append(dict(scene=item['id'], source=str(folder) if folder else None, files=files))
        scene_items = [item for item, _, _ in bindings]
        write(staging / 'suite.json', dict(kind=contract.KIND, scenes=scene_items, ready=[x['id'] for x in scene_items],
                                          blocked=[], seed=seed, decoder=decoder, local_model=model, worlds_per_scene=1))
        entries = [Path(__file__), SCRIPT, VOCABULARY, MAPPING]
        write(staging / META, dict(kind=contract.KIND, source_sha256=source_closure(entries),
                                  input_sha256=input_hashes, suite_sha256=sha(staging / 'suite.json'),
                                  observation_bindings=observation_bindings,
                                  functional_override=str(functional_override) if functional_override else None))
        write(staging / 'model_structure.json', dict(parents=PARENTS, fixed=['I', 'O', 'camera'],
                                                    causal_structure_identified=False, training_performed=False))
        check(staging)
        if root.exists():
            raise FileExistsError(f'Output was created while preparing: {root}')
        staging.rename(root)
    return dict(status='prepared_no_model_calls', root=str(root), scheduled=len(scene_items), decoder=decoder)


def check(root):
    root = Path(root).resolve()
    meta = read(root / META)
    if meta['kind'] != contract.KIND or sha(root / 'suite.json') != meta['suite_sha256']:
        raise ValueError('Wrong prepared run, or the scene schedule changed')
    for name, expected in {**meta['source_sha256'], **meta['input_sha256']}.items():
        if sha(name) != expected:
            raise ValueError(f'Bound source or input changed: {name}')
    for item in meta['observation_bindings']:
        local = root / 'scenes' / item['scene'] / 'observation'
        folders = [local] + ([Path(item['source'])] if item['source'] else [])
        for name, expected in item['files'].items():
            for folder in folders:
                if sha(folder / name) != expected:
                    raise ValueError(f'Frozen observation changed: {folder / name}')
    return read(root / 'suite.json')


def preview(rgb, observed, state, hfov, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Wedge

    edges = shared_bounds([state])
    limit = max(3., *(abs(v) for axis in ('x', 'z') for v in edges[axis]))
    fig, (photo, ax) = plt.subplots(1, 2, figsize=(13, 6))
    try:
        photo.imshow(rgb)
        photo.set_title('Original RGB')
        photo.axis('off')
        ax.add_patch(Wedge((0, 0), limit * 1.5, 90 - hfov / 2, 90 + hfov / 2, color='#dbe8f5', alpha=0.65))
        ids = {obj['track_id'] for obj in observed['objects']}
        names = vocabulary()['categories']
        for obj in state['objects']:
            x, _, z = obj['center_local_m']['value']
            width, _, depth = obj['size_aabb_local_m']['value']
            key = obj['track_id']
            color = '#246c9d' if key in ids else '#b96813'
            label = names.get(str(obj['category_id']['value']), 'unmapped')
            ax.add_patch(Rectangle((x - width / 2, z - depth / 2), width, depth,
                                   facecolor=color, edgecolor=color, alpha=.24))
            ax.annotate(f'{key} {label}', (x, z), fontsize=7, color=color)
        ax.plot(0, 0, 'k^')
        ax.annotate('camera', (0, 0), fontsize=8, xytext=(4, 4), textcoords='offset points')
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel='X (m), left −90° / right +90°',
               ylabel='Z (m), rear ±180° / front 0°', title='Observed boxes in blue, proposed in orange')
        ax.set_aspect('equal')
        ax.grid(alpha=.18)
        fig.tight_layout()
        fig.savefig(path, dpi=115, metadata={'Software': 'CauPano'})
    finally:
        plt.close(fig)
    with Image.open(path) as image:
        return image.convert('RGB')


def actual_objects(state, observed_count):
    return [dict(id=row['track_id'], category=row['raw_category'], center_m=row['center_local_m']['value'],
                 size_aabb_m=row['size_aabb_local_m']['value'], source='inferred')
            for row in state['objects'][observed_count:]]


def execute(scene, backend, seed, decoder, override=None):
    observed, context = make_context(scene)
    src = scene / 'observation' / 'input.png'
    with Image.open(src) as im:
        rgb = im.convert('RGB')
    out = scene / 'completion'
    staged = out / 'initial_world'
    staged.mkdir(parents=True, exist_ok=True)
    calls = runtime.Questions(backend, out / 'calls', observed, seed, decoder)
    b = generation_context(context)
    b.update(camera_map='blue wedge is original horizontal FOV; outside is unobserved; no room boundary',
             depth_available=False, estimated_o_is_incomplete=True)
    if override is None:
        f, _ = calls.ask('functional_organization', runtime.F_PROMPT, dict(B=b), rgb, 3072,
                         lambda value: contract.functional(value, observed))
    else:
        f = contract.functional(override, observed)
    packet = dict(B=b, F=f, ALLOWED_NEW_CATEGORIES=list(contract.LABEL_TO_ID))
    camera = (b['hfov'], b['image_size'])
    proposal_image = preview(rgb, observed, observed, b['hfov'], staged / 'proposal_input.png')

    def validate_proposal(value):
        plan = contract.proposal(value, observed, f)
        tentative, diagnostics = geometry.realize(observed, plan, *camera)
        return plan, tentative, diagnostics

    (initial, first, initial_audit), _ = calls.ask('joint_world_configuration', runtime.C_PROMPT, packet,
                                                  proposal_image, 8192, validate_proposal)
    atomic_write(staged / 'G_full.json', first)
    atomic_write(staged / 'final_audit.json', initial_audit)
    atomic_write(staged / 'plan.json', initial)
    review_image = preview(rgb, observed, first, b['hfov'], staged / 'review_input.png')
    review_packet = dict(packet, CURRENT=dict(configuration=initial, configuration_sha256=digest(initial),
        inferred_actual_objects=actual_objects(first, len(observed['objects'])), diagnostics={
            key: initial_audit[key] for key in ('blocking_issues', 'warnings', 'declared_relations', 'visibility',
                                                'rear_center_count', 'root_translations_m')},
        overlap_candidates=initial_audit['geometry_advisory']['overlap_candidates']))

    def validate_review(value):
        plan = contract.apply_review(value, initial, observed, f)
        state, audit = geometry.realize(observed, plan, *camera)
        if audit['blocking_issues']:
            raise ValueError('Compiled state has blocking issues: ' + json.dumps(audit['blocking_issues'], ensure_ascii=False))
        return plan, state, audit

    (final, state, audit), reviewed = calls.ask('compiled_world_review', runtime.R_PROMPT, review_packet,
                                               review_image, 8192, validate_review)
    changed = final != initial
    outcome = 'edited' if changed else 'unchanged'
    audit.update(review_outcome=outcome, unrepresented_roles=final['unrepresented_roles'])
    projection = dict(hfov_degrees=b['hfov'], image_size=b['image_size'], model='centered_pinhole')
    state.update(completion_model_variant=contract.KIND, functional_structure=f,
                 functional_compositions=audit['functional_memberships'], observed_object_count=len(observed['objects']),
                 new_object_count=len(final['new_objects']), completion_reason=final['world_reason'],
                 size_semantics='full camera-axis AABB edge lengths', orientation_predicted=False,
                 projection_camera=projection,
                 world_state_ready=True, world_state_ready_scope='schema_and_blocking_proxy_audit',
                 semantics_verified=False, physical_validity_verified=False, causal_structure_identified=False)
    frozen_observation(observed, state)
    categories = vocabulary()['categories']
    observed_count = len(observed['objects'])
    objects = []
    for i, row in enumerate(state['objects']):
        cid = row['category_id']['value']
        objects.append(dict(id=row['track_id'], name=categories.get(str(cid), 'unmapped'), category_id=cid,
                            category_valid=row['category_id']['valid'],
                            allowed_for_new=cid in contract.LABEL_TO_ID.values(),
                            center_local_m=row['center_local_m']['value'], size_aabb_local_m=row['size_aabb_local_m']['value'],
                            origin='observed' if i < observed_count else 'inferred'))
    flat = dict(frame=state['frame'], size_semantics=state['size_semantics'], orientation_predicted=False,
                projection_camera=projection, excluded_new_categories=contract.EXCLUDED, objects=objects)
    trace = dict(kind=contract.KIND, parents=PARENTS, values=dict(F=f, C=final), initial_configuration=initial,
                 compiled_world_review=reviewed, review_outcome=outcome, initial_configuration_sha256=digest(initial),
                 original_evidence=dict(rgb_sha256=b['rgb_sha256'], observed_sha256=digest(observed)),
                 proposal_panel_sha256=sha(staged / 'proposal_input.png'), review_panel_sha256=sha(staged / 'review_input.png'),
                 functional_origin='explicit_internal_override' if override is not None else 'visual_abduction',
                 seed=seed, decoder=decoder, causal_structure_identified=False, real_world_counterfactual_claimed=False,
                 one_world_only=True)
    dest = out / 'world_01'
    dest.mkdir(exist_ok=True)
    for name, value in zip(EXPORTS, (state, flat, audit, trace)):
        atomic_write(dest / name, value)
    summary = dict(status='complete_needs_review', world_exported=True, observed=observed_count,
                   new=len(final['new_objects']), initial_new=len(initial['new_objects']), review_outcome=outcome,
                   schema_valid=True, layout_audit=audit['layout_audit'], visibility_counts=audit['visibility_counts'],
                   rear_center_count=audit['rear_center_count'], warning_count=len(audit['warnings']),
                   semantics_verified=False, physical_validity_verified=False,
                   output_files={name: sha(dest / name) for name in EXPORTS})
    atomic_write(out / 'summary.json', summary)
    (out / 'last_failure.json').unlink(missing_ok=True)
    return summary


def saved_summary(scene):
    out = scene / 'completion'
    path = out / 'summary.json'
    if not path.exists():
        return None
    summary = read(path)
    if not summary['world_exported'] or set(summary['output_files']) != set(EXPORTS):
        raise ValueError(f'Incomplete export commit: {path}')
    for name, value in summary['output_files'].items():
        if sha(out / 'world_01' / name) != value:
            raise ValueError(f'Committed state changed: {scene.name}/{name}')
    state = read(out / 'world_01/G_full.json')
    if state['completion_model_variant'] != contract.KIND:
        raise ValueError(f'Unexpected saved world version: {scene.name}')
    frozen_observation(read(scene / 'observation' / OBSERVATION), state)
    return summary


def run(root, backend=None):
    root = Path(root).resolve()
    with run_lock(root):
        suite = check(root)
        meta = read(root / META)
        overrides = read(meta['functional_override']) if meta['functional_override'] else {}
        backend = backend if backend is not None else runtime.LocalJSON(suite['local_model'], suite['decoder'])
        records = []
        for item in suite['scenes']:
            scene = root / 'scenes' / item['id']
            out = scene / 'completion'
            summary = saved_summary(scene)
            if summary is None:
                try:
                    summary = execute(scene, backend, suite['seed'], suite['decoder'], overrides.get(item['id']))
                except Exception as exc:
                    out.mkdir(exist_ok=True)
                    (out / 'error.txt').write_text(traceback.format_exc())
                    initial_saved = (out / 'initial_world/final_audit.json').exists()
                    summary = dict(status='failed', world_exported=False, initial_world_staged=initial_saved,
                                   review_outcome='review_failed' if initial_saved else 'not_run',
                                   error=f'{type(exc).__name__}: {exc}')
                    atomic_write(out / 'last_failure.json', summary)
            records.append(dict(scene=scene.name, **summary))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
        exported = sum(row['world_exported'] for row in records)
        status = 'complete_needs_review' if exported == len(records) else 'partial_or_failed'
        aggregate = Counter()
        for row in records:
            aggregate.update(row.get('visibility_counts', {}))
        result = dict(status=status, scheduled=len(records), exported=exported, visibility_counts=dict(aggregate),
                      records=records)
        atomic_write(root / 'results.json', result)
        suffix = '_report' if exported == len(records) else datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report_path = root.with_name(root.name + suffix)
        report_saved(root, report_path, expected_records=records, source_checker=check)
        result['report'] = str(report_path)
        atomic_write(root / 'results.json', result)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.4</title>'
            f'<h1>CauPano v6.4</h1><p>{exported}/{len(records)} states exported</p>'
            f'<a href="../{escape(report_path.name, quote=True)}/index.html">State gallery</a>')
        return result


def status(root):
    root = Path(root).resolve()
    suite = check(root)
    states = Counter()
    for entry in suite['scenes']:
        scene = root / 'scenes' / entry['id']
        if saved_summary(scene):
            states['exported'] += 1
        elif (scene / 'completion/last_failure.json').exists():
            states['failed'] += 1
        else:
            states['pending'] += 1
    return dict(status='checked_no_inference', decoder=suite['decoder'], scheduled=len(suite['scenes']), **states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'check', 'status', 'resume'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--observations-from', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--observed', type=Path)
    parser.add_argument('--hfov', type=float)
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--decoder', choices=('auto', 'json', 'xgrammar'), default='auto')
    parser.add_argument('--functional-override', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            result = prepare(args.root, args.observations_from, selected=args.scene, model=args.model,
                             seed=args.seed, decoder=args.decoder, image_path=args.image, observed_path=args.observed,
                             hfov=args.hfov, functional_override=args.functional_override)
        elif args.action == 'resume':
            result = run(args.root)
        else:
            result = status(args.root)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'{type(exc).__name__}: {exc}\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(result['status'] == 'partial_or_failed')


if __name__ == '__main__':
    raise SystemExit(main())
