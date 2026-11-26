"""Predict one panorama state with activity-grounded opportunities and joint placement."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from PIL import Image

from ..common import ROOT, read, sha, validate_new_output, write
from . import functional_pano_world_v6_7 as previous
from . import functional_pano_program_v6_8 as p
from . import functional_pano_closure_v6_8 as closure
from .functional_pano_io_v11 import digest, source_closure
from .functional_pano_runtime_v6_4 import LocalJSON

base = previous.base
META = 'functional_pano_v6_8_run.json'
REPLAY = 'replay_inputs.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_8.sh'
PARENTS = {'F': ['I', 'O', 'camera'], 'C0': ['F', 'I', 'O', 'camera'], 'X0': ['C0', 'F', 'O', 'camera'],
           'needs': ['F', 'O', 'X0'], 'X1': ['X0', 'needs', 'O', 'camera'], 'G_full': ['X1', 'O']}


def replay_inputs(source, scheduled):
    source = Path(source).resolve()
    result = {}
    for item in scheduled:
        scene = source / 'scenes' / item['id']
        receipt = previous.saved(scene)
        calls = scene / 'completion/calls'
        if receipt is not None:
            path = scene / 'completion/world_01/scm_trace.json'
            responses = read(path)['accepted_model_responses']
            result[scene.name] = dict(F=responses['F'], C0=responses['C0'], source=str(path),
                                      source_sha256=sha(path), policy='saved_F_and_C0')
            continue
        # A usable F may have been rejected exclusively for bad optional evidence links.
        for path in sorted((calls / 'functional_world_program').glob('*/response.json'), reverse=True):
            raw = read(path)
            try:
                p.functional(raw)
            except (TypeError, KeyError, ValueError):
                continue
            result[scene.name] = dict(F=raw, C0=None, source=str(path), source_sha256=sha(path),
                                      policy='recovered_F_only_without_saved_C0')
            break
        else:
            raise ValueError(f'No recoverable functional program in the replay source for {scene.name}')
    return result


def prepare(root, source=None, *, replay=False, extras=(), **options):
    root = validate_new_output(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    if replay:
        if source is None or extras:
            raise ValueError('Replay requires one v6.7 observation and response source')
        previous.check(source)
    with TemporaryDirectory(prefix=root.name + '.prepare_', dir=root.parent) as temp:
        stage = Path(temp) / 'run'
        receipt = previous.bind_sources(stage, source, extras, options)
        replay_sha = None
        if replay:
            write(stage / REPLAY, replay_inputs(source, read(stage / 'suite.json')['scenes']))
            replay_sha = sha(stage / REPLAY)
        write(stage / META, dict(kind=p.KIND, input_sha256=sha(stage / base.META), replay_sha256=replay_sha,
                                 source_sha256=source_closure([Path(__file__), SCRIPT])))
        write(stage / 'model_structure.json', dict(parents=PARENTS, fixed=['I', 'O', 'camera'],
            causal_structure_identified=False, one_hypothetical_world=True, training_performed=False))
        check(stage)
        if root.exists():
            raise FileExistsError(f'Output created while preparing: {root}')
        stage.rename(root)
    return dict(receipt, root=str(root), kind=p.KIND, mode='replay' if replay else 'fresh_model')


def check(root):
    root = Path(root).resolve()
    manifest = read(root / META)
    if manifest['kind'] != p.KIND or sha(root / base.META) != manifest['input_sha256']:
        raise ValueError('Changed observation binding or wrong run version')
    for path, expected in manifest['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Bound v6.8 code changed: {path}')
    replay_path = root / REPLAY
    if (sha(replay_path) if replay_path.exists() else None) != manifest['replay_sha256']:
        raise ValueError('Changed replay input')
    if replay_path.exists():
        for item in read(replay_path).values():
            if sha(item['source']) != item['source_sha256']:
                raise ValueError(f'Original replay source changed: {item["source"]}')
    return base.check(root)


def make_world(observed, f, layout, hfov, dims, additions=()):
    state, flat, audit = previous.make_world(observed, f, layout, hfov, dims, additions)
    state['completion_model_variant'] = p.KIND
    return state, flat, audit


def execute(scene, backend, seed, replay=None):
    observed, camera = base.make_context(scene)
    owner = scene / 'completion'
    owner.mkdir(exist_ok=True)
    hfov, dims = camera['hfov'], camera['image_size']
    if replay is None:
        with Image.open(scene / 'observation/input.png') as image:
            rgb = image.convert('RGB')
        calls = owner / 'calls'
        packet = dict(B=base.generation_context(camera), ANGULAR_REGIONS_DEG=p.prior.prior.sector_bounds(hfov),
            ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left', ACTIVITY_ROLES=list(p.prior.ROLES),
            NUM_ESTIMATED_OBSERVED=len(observed['objects']))
        (f, notes), raw_f = previous.ask(backend, 'functional_world_program', p.F_PROMPT,
                                        packet, p.F_SCHEMA, p.functional, rgb, calls, seed)
        packet.update(F=f, MOTIFS=p.prior.prior.menu(), ALLOWED_CATEGORIES=list(p.prior.prior.CATEGORIES))
        plan, raw_c = previous.ask(backend, 'primary_activity_groups', p.C_PROMPT, packet, p.prior.C_SCHEMA,
                                   lambda value: closure.primary_plan(value, f), rgb, calls, seed)
        mode = 'fresh_model'
    else:
        raw_f, raw_c = replay['F'], replay['C0']
        f, notes = p.functional(raw_f)
        plan = closure.primary_plan(raw_c if raw_c is not None else dict(directions={}), f)
        mode = replay['policy']

    engine = closure.layout7.Layout(observed, closure.legacy_layout_f(f), plan, hfov, dims)
    initial, _, initial_audit = make_world(observed, f, engine, hfov, dims)
    needs = closure.complete(engine, f)
    additions = needs['resolution']
    state, flat, audit = make_world(observed, f, engine, hfov, dims, additions)
    primary_count = initial['new_object_count']
    review = dict(status='functional_evidence_closure', primary_objects=primary_count,
        final_objects=state['new_object_count'], added_objects=state['new_object_count']-primary_count,
        eligible_support_sites=len(needs['sites']), eligible_activity_roles=len(needs['open']),
        selected_activity_groups=sum(row['status']=='placed' for row in additions), requested_activity_groups=len(additions))
    audit.update(enrichment=review, initial_coverage=initial_audit['coverage'], cue_diagnostics=notes,
                 activity_opportunities=needs, cue_quality=f['cue_quality'], inference_input=mode)
    trace = dict(kind=p.KIND, parents=PARENTS, values=dict(F=f, C0=plan,
                 C=dict(primary=plan, selected_activity_groups=additions, final_groups=state['functional_compositions'])),
                 initial_configuration=plan, compiled_world_review=review,
                 original_evidence=dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)),
                 accepted_model_responses=dict(F=raw_f, C0=raw_c), inference_input=mode,
                 closure=needs, one_world_only=True, causal_structure_identified=False,
                 real_world_counterfactual_claimed=False)
    out = owner / 'world_01'
    out.mkdir(exist_ok=True)
    for name, value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(out / name, value)
    gap = (not state['world_state_ready'] or raw_c is None or
           any(row['status'] != 'placed' for row in additions))
    summary = dict(status='complete_with_layout_gaps' if gap else 'complete_needs_review', world_exported=True,
        observed=len(observed['objects']), cue_quality=f['cue_quality'], new=state['new_object_count'],
        distinct_new_categories=len({row['category_id'] for row in flat['objects'] if row['origin']=='inferred'}),
        offscreen_count=audit['offscreen_count'], rear_center_count=audit['rear_center_count'],
        actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
        surface_enrichment_objects=audit['surface_enrichment_objects'], enrichment=review, inference_input=mode,
        cue_diagnostics_count=len(notes), unsatisfied_furnished_regions=audit['unsatisfied_furnished_regions'],
        incomplete_core_groups=audit['incomplete_core_groups'], output_files={name: sha(out / name) for name in base.EXPORTS})
    base.atomic_write(owner / 'summary.json', summary)
    (owner / 'last_failure.json').unlink(missing_ok=True)
    return summary


def saved(scene):
    owner = scene / 'completion'
    summary_path = owner / 'summary.json'
    if not summary_path.exists():
        return None
    receipt = read(summary_path)
    if set(receipt['output_files']) != set(base.EXPORTS) or any(
            sha(owner / 'world_01' / name) != expected for name, expected in receipt['output_files'].items()):
        raise ValueError(f'Committed output changed: {scene.name}')
    state = read(owner / 'world_01/G_full.json')
    if state['completion_model_variant'] != p.KIND:
        raise ValueError(f'Wrong committed state version: {scene.name}')
    base.frozen_observation(read(scene / 'observation' / base.OBSERVATION), state)
    return receipt


def run(root, backend=None):
    root = Path(root).resolve()
    with base.run_lock(root):
        suite = check(root)
        replay = read(root / REPLAY) if (root / REPLAY).is_file() else None
        if replay is None and backend is None:
            backend = LocalJSON(suite['local_model'], 'json')
        records = []
        directions = Counter()
        for item in suite['scenes']:
            scene = root / 'scenes' / item['id']
            row = saved(scene)
            if row is None:
                try:
                    row = execute(scene, backend, suite['seed'], replay[scene.name] if replay is not None else None)
                except Exception as exc:
                    out = scene / 'completion'
                    out.mkdir(exist_ok=True)
                    (out / 'error.txt').write_text(traceback.format_exc())
                    row = dict(status='failed', world_exported=False, error=f'{type(exc).__name__}: {exc}')
                    base.atomic_write(out / 'last_failure.json', row)
            records.append(dict(scene=scene.name, building=item.get('building'),
                                source_group=item.get('source_group'), **row))
            directions.update(row.get('actual_offscreen_centers_by_region', {}))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
        exported = sum(row['world_exported'] for row in records)
        gaps = sum(row['status'] == 'complete_with_layout_gaps' for row in records)
        status = 'partial_or_failed' if exported != len(records) else ('complete_with_layout_gaps' if gaps else 'complete_needs_review')
        result = dict(status=status, mode='replay' if replay is not None else 'fresh_model', scheduled=len(records), exported=exported, layout_gap_scenes=gaps,
                      actual_offscreen_centers_by_region=dict(directions),
                      surface_enrichment_objects=sum(row.get('surface_enrichment_objects', 0) for row in records),
                      by_observation_count=previous.batch_statistics(records), records=records)
        base.atomic_write(root / 'results.json', result)
        suffix = '_report' if exported == len(records) else datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report = root.with_name(root.name + suffix)
        base.report_saved(root, report, expected_records=records, source_checker=check)
        result['report'] = str(report)
        base.atomic_write(root / 'results.json', result)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.8</title>'
            f'<h1>CauPano v6.8</h1><p>{exported}/{len(records)} exported, {gaps} with layout gaps</p>'
            f'<a href="../{escape(report.name, quote=True)}/index.html">State gallery</a>')
        return result


def status(root):
    root = Path(root).resolve()
    suite = check(root)
    counts = Counter()
    for row in suite['scenes']:
        scene = root / 'scenes' / row['id']
        if saved(scene):
            counts['exported'] += 1
        elif (scene / 'completion/last_failure.json').exists():
            counts['failed'] += 1
        else:
            counts['pending'] += 1
    return dict(status='checked_no_inference', scheduled=len(suite['scenes']), **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'check', 'status', 'resume', 'replay'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--observations-from', type=Path)
    parser.add_argument('--extra-observations-from', action='append', type=Path, default=[])
    parser.add_argument('--replay-inputs', action='store_true')
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--image', type=Path)
    parser.add_argument('--observed', type=Path)
    parser.add_argument('--hfov', type=float)
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            receipt = prepare(args.root, args.observations_from, extras=args.extra_observations_from, replay=args.replay_inputs,
                              selected=args.scene, image_path=args.image,
                              observed_path=args.observed, hfov=args.hfov, model=args.model, seed=args.seed)
        elif args.action in ('resume', 'replay'):
            if args.action == 'replay' and not (args.root / REPLAY).is_file():
                raise ValueError('Prepare a replay with --replay-inputs before running CPU replay')
            receipt = run(args.root)
        else:
            receipt = status(args.root)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f'{type(exc).__name__}: {exc}\n')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return int(receipt['status'] == 'partial_or_failed')


if __name__ == '__main__':
    raise SystemExit(main())
