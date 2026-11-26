"""Predict one panorama state with joint placement of room functions across all unseen directions."""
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
from . import functional_pano_world_v6_7 as runner
from . import functional_pano_world_v6_11 as previous
from . import functional_pano_program_v6_8 as p
from . import functional_pano_closure_v6_8 as closure
from . import functional_pano_topology_v6_10 as evidence
from . import functional_pano_layout_v6_10 as layout
from . import functional_pano_affordances_v6_11 as affordances
from . import functional_pano_global_v6_12 as whole_room
from .functional_pano_io_v11 import digest, source_closure
from .functional_pano_runtime_v6_4 import InvalidAnswer, LocalJSON

base = previous.base
META = 'functional_pano_v6_12_run.json'
REPLAY = previous.REPLAY
KIND = 'functional_global_activity_panorama_v6_12'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_12.sh'
PARENTS = {'V': ['I'], 'T': ['V', 'O', 'camera'], 'F': ['I', 'O', 'V', 'T', 'camera'],
           'C0': ['F', 'I', 'O', 'V', 'T', 'camera'], 'low_floor': ['F', 'V', 'T'],
           'F_layout': ['F', 'low_floor'], 'X0': ['C0', 'F_layout', 'O', 'T', 'camera'],
           'needs': ['F_layout', 'V', 'T', 'O', 'X0'],
           'X1': ['X0', 'needs', 'low_floor', 'O', 'T', 'camera'],
           'station_needs': ['X1', 'F_layout', 'V', 'T', 'O'], 'X2': ['X1', 'station_needs', 'O', 'camera'],
           'regional_policy': ['F_layout', 'V', 'T', 'O'],
           'global_roles': ['regional_policy', 'F_layout', 'O', 'V', 'X2'],
           'X3': ['X2', 'global_roles', 'regional_policy', 'camera'], 'G_full': ['X3', 'O']}


def replay_inputs(source, scheduled):
    result = {}
    for item in scheduled:
        scene = Path(source).resolve() / 'scenes' / item['id']
        if not previous.saved(scene):
            raise ValueError(f'No committed v6.11 world for replay: {scene.name}')
        path = scene / 'completion/world_01/scm_trace.json'
        responses = read(path)['accepted_model_responses']
        if not responses['C0']:
            raise ValueError(f'Replay requires a saved primary layout for {scene.name}')
        result[scene.name] = dict(V=responses['V'], F=responses['F'], C0=responses['C0'], source=str(path), source_sha256=sha(path),
                                  policy='saved_v6_11_V_F_and_C0')
    return result


def prepare(root, source=None, *, replay=False, extras=(), **options):
    root = validate_new_output(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    if replay:
        if source is None or extras:
            raise ValueError('Replay requires one v6.11 observation and response source')
        previous.check(source)
    with TemporaryDirectory(prefix=root.name + '.prepare_', dir=root.parent) as temp:
        stage = Path(temp) / 'run'
        receipt = runner.bind_sources(stage, source, extras, options)
        replay_sha = None
        if replay:
            write(stage / REPLAY, replay_inputs(source, read(stage / 'suite.json')['scenes']))
            replay_sha = sha(stage / REPLAY)
        write(stage / META, dict(kind=KIND, input_sha256=sha(stage / base.META), replay_sha256=replay_sha,
                                 source_sha256=source_closure([Path(__file__), SCRIPT])))
        write(stage / 'model_structure.json', dict(parents=PARENTS, fixed=['I', 'O', 'camera'],
            causal_structure_identified=False, one_hypothetical_world=True, training_performed=False))
        check(stage)
        if root.exists():
            raise FileExistsError(f'Output created while preparing: {root}')
        stage.rename(root)
    return dict(receipt, root=str(root), kind=KIND, mode='replay' if replay else 'fresh_model')


def check(root):
    root = Path(root).resolve()
    manifest = read(root / META)
    if manifest['kind'] != KIND or sha(root / base.META) != manifest['input_sha256']:
        raise ValueError('Changed observation binding or wrong run version')
    for path, expected in manifest['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Bound v6.12 code changed: {path}')
    replay_path = root / REPLAY
    if (sha(replay_path) if replay_path.exists() else None) != manifest['replay_sha256']:
        raise ValueError('Changed replay input')
    if replay_path.exists():
        for item in read(replay_path).values():
            if sha(item['source']) != item['source_sha256']:
                raise ValueError(f'Original replay source changed: {item["source"]}')
    return base.check(root)


def make_world(observed, f, engine, hfov, dims, additions=(), station=()):
    state, flat, audit = previous.make_world(observed, f, engine, hfov, dims, additions, station)
    state['completion_model_variant'] = KIND
    by_id = {row['track_id']: row for row in state['objects']}
    global_ids = set()
    for group in state['functional_compositions']:
        if group['key'].startswith('global_'):
            for i,member in enumerate(group['members']):
                global_ids.add(member['ref'])
                evidence = by_id[member['ref']]['completion_evidence']
                evidence.update(global_role=group['activity'], regional_hypothesis=True)
                if i==0:
                    evidence['source'] = 'panoramic_activity_anchor'
    audit['global_support_contacts'] = sum(row['kind']=='on_top' and row['a'] in global_ids
                                           for row in audit['authored_layout_relations'])
    audit['surface_enrichment_objects'] += audit['global_support_contacts']
    return state, flat, audit


def execute(scene, backend, seed, replay=None):
    observed, camera = base.make_context(scene)
    owner = scene / 'completion'
    owner.mkdir(exist_ok=True)
    hfov, dims = camera['hfov'], camera['image_size']
    visual, raw_v = dict(cues=[], rejected=[]), None
    if replay is None:
        with Image.open(scene / 'observation/input.png') as image:
            rgb = image.convert('RGB')
        ask = runner.ask
        calls = owner / 'calls'
        try:
            visual, raw_v = ask(backend, 'local_scoped_visual_evidence', evidence.PROMPT,
                                dict(HFOV=hfov, IMAGE_SIZE=dims), evidence.SCHEMA,
                                lambda raw: evidence.extract(raw, observed), rgb, calls, seed)
            visual['status'] = 'read_from_local_rgb'
        except InvalidAnswer as err:
            visual.update(status='unavailable_f_and_c0_still_use_rgb', error=str(err))
        topo = evidence.build(visual, hfov)
        packet = dict(B=base.generation_context(camera), V=visual, T=topo,
            ANGULAR_REGIONS_DEG=p.prior.prior.sector_bounds(hfov), ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left',
            ACTIVITY_ROLES=list(p.prior.ROLES), NUM_ESTIMATED_OBSERVED=len(observed['objects']))
        (f, notes), raw_f = ask(backend, 'functional_world_program', whole_room.F_PROMPT, packet, p.F_SCHEMA,
                                lambda raw: evidence.functional(raw,visual,topo), rgb, calls, seed)
        packet.update(F=f, MOTIFS=p.prior.prior.menu(), ALLOWED_CATEGORIES=list(p.prior.prior.CATEGORIES))
        plan, raw_c = ask(backend, 'primary_activity_groups', whole_room.C_PROMPT, packet, p.prior.C_SCHEMA,
                          lambda raw: closure.primary_plan(raw, f), rgb, calls, seed)
        mode = 'fresh_model'
    else:
        raw_v,raw_f,raw_c = replay['V'],replay['F'],replay['C0']
        if raw_v is not None:
            visual = evidence.extract(raw_v,observed)
        visual['status'] = 'saved_legacy_visual_cues'
        topo = evidence.build(visual,hfov)
        f, notes = evidence.functional(raw_f,visual,topo)
        plan = closure.primary_plan(raw_c,f)
        mode = replay['policy']

    inferred_function = f
    f, low_floor = affordances.lower_floor_opportunities(inferred_function, visual)
    engine = layout.Layout(observed,f,plan,hfov,dims,visual,topo)
    compiled = layout.primary_layout(engine,plan)
    initial, _, initial_audit = make_world(observed,f,engine,hfov,dims)
    enriched = layout.secondary_layout(engine)
    additions = enriched['resolution'] + affordances.furnish_low_floor(engine,low_floor)
    station = affordances.complete(engine)
    panoramic = whole_room.complete(engine)
    global_groups = [row for row in panoramic['resolution'] if row['status']=='placed']
    state, flat, audit = make_world(observed,f,engine,hfov,dims,additions+global_groups,station)
    global_count = sum(len(row['categories']) for row in global_groups)
    station_count = sum(row['status']=='placed' for row in station)
    primary_count = initial['new_object_count']
    review = dict(status='panoramic_activity_assignment', primary_objects=primary_count,
        final_objects=state['new_object_count'], added_objects=state['new_object_count']-primary_count,
        adaptive_added_objects=state['new_object_count']-primary_count,
        station_objects=station_count, global_objects=global_count, eligible_support_sites=len(engine.sites), eligible_activity_roles=len(additions),
        selected_activity_groups=sum(row['status']=='placed' for row in additions), requested_activity_groups=len(additions))
    audit.update(enrichment=review, initial_coverage=initial_audit['coverage'], cue_diagnostics=notes,
        visual_evidence=visual, spatial_topology=topo, primary_layout=compiled, adaptive_completion=enriched,
        low_floor=dict(opportunities=low_floor,resolution=additions[len(enriched['resolution']):]),
        station_needs=station, global_activity=panoramic,
        cue_quality=f['cue_quality'], inference_input=mode)
    trace = dict(kind=KIND, parents=PARENTS, values=dict(V=visual,T=topo,F=inferred_function,F_layout=f,C0=plan,
                 station_needs=station,low_floor=low_floor,regional_policy=panoramic['region_policy'],
                 global_roles=panoramic['resolution'],
                 C=dict(primary=plan, selected_activity_groups=additions+global_groups, final_groups=state['functional_compositions'])),
                 initial_configuration=plan, compiled_world_review=review,
                 original_evidence=dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)),
                 accepted_model_responses=dict(V=raw_v,F=raw_f,C0=raw_c), inference_input=mode,
                 primary_layout=compiled, adaptive_completion=enriched, low_floor=audit['low_floor'],
                 station_needs=station, global_activity=panoramic, one_world_only=True,
                 causal_structure_identified=False, real_world_counterfactual_claimed=False)
    out = owner / 'world_01'
    out.mkdir(exist_ok=True)
    for name, value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(out / name, value)
    gap = (not state['world_state_ready'] or any(row['status']!='placed' for row in compiled['resolution']))
    summary = dict(status='complete_with_layout_gaps' if gap else 'complete_needs_review',world_exported=True,
        observed=len(observed['objects']),cue_quality=f['cue_quality'],new=state['new_object_count'],
        distinct_new_categories=len({row['category_id'] for row in flat['objects'] if row['origin']=='inferred'}),
        offscreen_count=audit['offscreen_count'],rear_center_count=audit['rear_center_count'],
        actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
        surface_enrichment_objects=audit['surface_enrichment_objects'],enrichment=review,inference_input=mode,
        cue_diagnostics_count=len(notes),image_cue_count=len(visual['cues']),
        image_cues_without_covering_object_box=sum(not item['overlaps_observed_2d'] for item in visual['cues']),
        station_objects=station_count, global_objects=global_count, remote_cue_count=len(topo['remote_context_ids']),primary_groups_removed=len(compiled['removed']),
        unsatisfied_furnished_regions=audit['unsatisfied_furnished_regions'],
        incomplete_core_groups=audit['incomplete_core_groups'],output_files={name:sha(out / name) for name in base.EXPORTS})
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
    if state['completion_model_variant'] != KIND:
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
                      global_objects=sum(row.get('global_objects',0) for row in records),
                      by_observation_count=runner.batch_statistics(records), records=records)
        base.atomic_write(root / 'results.json', result)
        suffix = '_report' if exported == len(records) else datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report = root.with_name(root.name + suffix)
        base.report_saved(root, report, expected_records=records, source_checker=check)
        result['report'] = str(report)
        base.atomic_write(root / 'results.json', result)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.12</title>'
            f'<h1>CauPano v6.12</h1><p>{exported}/{len(records)} exported, {gaps} with layout gaps</p>'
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
