"""Run the image-conditioned, open-activity panorama completion pipeline."""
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
from . import functional_pano_open_v6_13 as panorama
from . import functional_pano_world_v6_12 as prior
from .functional_pano_io_v11 import digest, source_closure
from .functional_pano_runtime_v6_4 import InvalidAnswer, LocalJSON

base, layout, evidence = prior.base, prior.layout, prior.evidence
KIND = 'functional_open_activity_panorama_v6_13'
META = 'functional_pano_v6_13_run.json'
SEMANTIC = 'accepted_v6_12_inputs.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_13.sh'
PARENTS = dict(prior.PARENTS, open_activity=['I', 'O', 'V', 'F_layout', 'T', 'X2'],
               regional_policy=['F_layout', 'V', 'T', 'O', 'camera'],
               X0=['C0', 'F_layout', 'O', 'T', 'camera', 'regional_policy'],
               global_roles=['regional_policy', 'F_layout', 'O', 'V', 'X2', 'open_activity'])


def prepared_semantics(stage, source):
    rows = {}
    for item in read(stage / 'suite.json')['scenes']:
        sid = item['id']
        scene = source / 'scenes' / sid
        if prior.saved(scene) is None:
            raise ValueError(f'No committed v6.12 state for {sid}')
        path = scene / 'completion/world_01/scm_trace.json'
        original, camera = base.make_context(stage / 'scenes' / sid)
        trace = read(path)
        if trace['original_evidence'] != dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(original)):
            raise ValueError(f'v6.12 semantic answers refer to different observations for {sid}')
        rows[sid] = dict(path=str(path), sha256=sha(path), answers=trace['accepted_model_responses'])
    return rows


def prepare(root, source=None, *, reuse=False, **options):
    root = validate_new_output(root)
    if reuse:
        if source is None:
            raise ValueError('--reuse-v6-12 requires --observations-from a committed v6.12 run')
        source = Path(source).resolve()
        prior.check(source)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=root.name + '.prepare_', dir=root.parent) as temp:
        stage = Path(temp) / 'run'
        receipt = prior.runner.bind_sources(stage, source, (), options)
        if reuse:
            write(stage / SEMANTIC, prepared_semantics(stage, source))
        write(stage / META, dict(kind=KIND, input_sha256=sha(stage / base.META),
                                 semantic_sha256=sha(stage / SEMANTIC) if reuse else None,
                                 source_sha256=source_closure([Path(__file__), SCRIPT])))
        write(stage / 'model_structure.json', dict(parents=PARENTS, fixed=['I', 'O', 'camera'],
            one_hypothetical_world=True, causal_structure_identified=False, training_performed=False))
        check(stage)
        if root.exists():
            raise FileExistsError(f'Output created while preparing: {root}')
        stage.rename(root)
    return dict(receipt, root=str(root), kind=KIND, reuse_v6_12=reuse)


def check(root):
    manifest = read(root / META)
    if manifest['kind'] != KIND or sha(root / base.META) != manifest['input_sha256']:
        raise ValueError('Wrong run version or changed observation binding')
    for path, expected in manifest['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Bound pipeline source changed: {path}')
    semantic = root / SEMANTIC
    if (sha(semantic) if semantic.exists() else None) != manifest['semantic_sha256']:
        raise ValueError('Changed semantic replay manifest')
    if semantic.exists():
        for row in read(semantic).values():
            if sha(row['path']) != row['sha256']:
                raise ValueError(f'Original accepted responses changed: {row["path"]}')
    return base.check(root)


def semantic_inputs(observed, camera, rgb, backend, calls, seed, saved):
    hfov, dimensions = camera['hfov'], camera['image_size']
    visual = dict(cues=[], rejected=[])
    ask = prior.runner.ask
    if saved is not None:
        raw_v = saved['V']
        if raw_v is not None:
            visual = evidence.extract(raw_v, observed)
        visual['status'] = 'saved_v6_12_visual_cues' if raw_v is not None else 'unavailable_f_and_c0_still_use_rgb'
        topo = evidence.build(visual, hfov)
        f, notes = evidence.functional(saved['F'], visual, topo)
        return visual, topo, f, notes, prior.closure.primary_plan(saved['C0'], f), saved

    raw_v = None
    try:
        visual, raw_v = ask(backend, 'local_scoped_visual_evidence', evidence.PROMPT,
                            dict(HFOV=hfov, IMAGE_SIZE=dimensions), evidence.SCHEMA,
                            lambda raw: evidence.extract(raw, observed), rgb, calls, seed)
        visual['status'] = 'read_from_local_rgb'
    except InvalidAnswer as error:
        visual.update(status='unavailable_f_and_c0_still_use_rgb', error=str(error))
    topo = evidence.build(visual, hfov)
    packet = dict(B=base.generation_context(camera), V=visual, T=topo,
                  ANGULAR_REGIONS_DEG=panorama.program.sector_bounds(hfov),
                  ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left',
                  ACTIVITY_ROLES=list(prior.p.prior.ROLES), NUM_ESTIMATED_OBSERVED=len(observed['objects']))
    (f, notes), raw_f = ask(backend, 'functional_world_program', prior.whole_room.F_PROMPT, packet, prior.p.F_SCHEMA,
                           lambda raw: evidence.functional(raw, visual, topo), rgb, calls, seed)
    packet.update(F=f, MOTIFS=panorama.program.menu(), ALLOWED_CATEGORIES=list(panorama.program.CATEGORIES))
    plan, raw_c = ask(backend, 'primary_activity_groups', prior.whole_room.C_PROMPT, packet, prior.p.prior.C_SCHEMA,
                      lambda raw: prior.closure.primary_plan(raw, f), rgb, calls, seed)
    return visual, topo, f, notes, plan, dict(V=raw_v, F=raw_f, C0=raw_c)


def open_stage(engine, camera, rgb, backend, calls, seed, layout_only):
    if layout_only:
        return dict(accepted=[], rejected=[], status='layout_only_replay'), None
    try:
        result, response = prior.runner.ask(backend, 'open_360_activity_proposals', panorama.PROMPT,
            panorama.packet(engine, base.generation_context(camera)), panorama.SCHEMA,
            lambda raw: panorama.validate(raw, engine), rgb, calls, seed)
        return dict(result, status='model_answer_available'), response
    except InvalidAnswer as error:
        return dict(accepted=[], rejected=[], status='model_answer_failed', error=str(error)), None


def mark_provenance(state, audit, completed):
    state['completion_model_variant'] = KIND
    dynamic = {row['group']: row['evidence'] for row in completed['resolution']
               if row['status'] == 'placed' and row['source'] == 'local_rgb_activity_proposal'}
    by_id = {obj['track_id']: obj for obj in state['objects']}
    count = 0
    for group in state['functional_compositions']:
        original = dynamic.get(group['key'])
        if original is None:
            continue
        refs = dict(original_cue_ids=original['cue_ids'], original_observed_ids=original['observed_ids'])
        group.update(activity_hypothesis=original['activity'], **refs)
        for member in group['members']:
            by_id[member['ref']]['completion_evidence'].update(activity_proposal_source='local_rgb_and_observation',
                                                              **refs)
            count += 1
    audit['open_activity_objects'] = count
    return count


def execute(scene, backend, seed, answers=None, layout_only=False):
    observed, camera = base.make_context(scene)
    owner = scene / 'completion'
    owner.mkdir(exist_ok=True)
    calls = owner / 'calls'
    with Image.open(scene / 'observation/input.png') as image:
        rgb = image.convert('RGB')
    hfov, dimensions = camera['hfov'], camera['image_size']
    visual, topo, inferred, notes, plan, raw = semantic_inputs(observed, camera, rgb, backend, calls, seed, answers)
    f, floor_opportunities = prior.affordances.lower_floor_opportunities(inferred, visual)
    engine = panorama.Layout(observed, f, plan, hfov, dimensions, visual, topo)
    primary = layout.primary_layout(engine, plan)
    primary_count = sum(len(group.boxes) for group in engine.placed)
    secondary = layout.secondary_layout(engine)
    floor_resolution = prior.affordances.furnish_low_floor(engine, floor_opportunities)
    station = prior.affordances.complete(engine)
    proposals, raw_open = open_stage(engine, camera, rgb, backend, calls, seed, layout_only)
    completed = panorama.complete(engine, proposals)
    selected = [row for row in completed['resolution'] if row['status'] == 'placed']
    groups = secondary['resolution'] + floor_resolution + selected
    state, flat, audit = prior.make_world(observed, f, engine, hfov, dimensions, groups, station)
    dynamic_count = mark_provenance(state, audit, completed)
    base.frozen_observation(observed, state)
    station_count = sum(row['status'] == 'placed' for row in station)
    global_count = sum(len(row['categories']) for row in selected)
    inferred_count = state['new_object_count']
    mode = 'layout_only_replay' if layout_only else 'fresh_open_activity' if answers else 'fresh_model'
    enrichment = dict(status='open_360_activity_assignment', primary_objects=primary_count,
                      final_objects=inferred_count, added_objects=inferred_count-primary_count,
                      adaptive_added_objects=inferred_count-primary_count, station_objects=station_count,
                      global_objects=global_count, open_activity_objects=dynamic_count,
                      selected_activity_groups=sum(row['status'] == 'placed' for row in groups))
    floor = dict(opportunities=floor_opportunities, resolution=floor_resolution)
    audit.update(enrichment=enrichment, cue_diagnostics=notes, visual_evidence=visual, spatial_topology=topo,
                 primary_layout=primary, adaptive_completion=secondary, low_floor=floor, station_needs=station,
                 global_activity=completed, open_activity=proposals, cue_quality=f['cue_quality'], inference_input=mode)
    trace = dict(kind=KIND, parents=PARENTS, values=dict(V=visual, T=topo, F=inferred, F_layout=f, C0=plan,
                 low_floor=floor_opportunities, station_needs=station, regional_policy=completed['region_policy'],
                 global_roles=completed['resolution'], open_activity=proposals,
                 C=dict(primary=plan, selected_activity_groups=groups, final_groups=state['functional_compositions'])),
                 original_evidence=dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)),
                 accepted_model_responses=dict(raw, open_activity=raw_open), inference_input=mode,
                 compiled_world_review=enrichment, global_activity=completed, one_world_only=True,
                 causal_structure_identified=False)
    out = owner / 'world_01'
    out.mkdir(exist_ok=True)
    for name, value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(out / name, value)
    gap = not state['world_state_ready'] or any(row['status'] != 'placed' for row in primary['resolution'])
    result = dict(status='complete_with_layout_gaps' if gap else 'complete_needs_review', world_exported=True,
                  observed=len(observed['objects']), new=inferred_count, cue_quality=f['cue_quality'],
                  distinct_new_categories=len({row['category_id'] for row in flat['objects'] if row['origin']=='inferred'}),
                  offscreen_count=audit['offscreen_count'], rear_center_count=audit['rear_center_count'],
                  actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
                  surface_enrichment_objects=audit['surface_enrichment_objects'], enrichment=enrichment,
                  inference_input=mode, image_cue_count=len(visual['cues']), cue_diagnostics_count=len(notes),
                  image_cues_without_covering_object_box=sum(not row['overlaps_observed_2d'] for row in visual['cues']),
                  station_objects=station_count, global_objects=global_count, open_activity_objects=dynamic_count,
                  open_activity_status=proposals['status'], open_activity_accepted=len(proposals['accepted']),
                  open_activity_rejected=len(proposals['rejected']), remote_cue_count=len(topo['remote_context_ids']),
                  primary_groups_removed=len(primary['removed']),
                  unsatisfied_furnished_regions=audit['unsatisfied_furnished_regions'],
                  incomplete_core_groups=audit['incomplete_core_groups'],
                  output_files={name: sha(out / name) for name in base.EXPORTS})
    base.atomic_write(owner / 'summary.json', result)
    for name in ('last_failure.json', 'error.txt'):
        (owner / name).unlink(missing_ok=True)
    return result


def saved(scene):
    owner = scene / 'completion'
    path = owner / 'summary.json'
    if not path.is_file():
        return None
    receipt = read(path)
    out = owner / 'world_01'
    if not receipt['world_exported'] or set(receipt['output_files']) != set(base.EXPORTS) or any(
            sha(out / name) != expected for name, expected in receipt['output_files'].items()):
        raise ValueError(f'Incomplete or changed export: {scene.name}')
    state = read(out / 'G_full.json')
    if state['completion_model_variant'] != KIND:
        raise ValueError(f'Wrong committed state version: {scene.name}')
    base.frozen_observation(read(scene / 'observation' / base.OBSERVATION), state)
    return receipt


def run(root, backend=None, *, layout_only=False):
    root = Path(root).resolve()
    with base.run_lock(root):
        suite = check(root)
        bound = read(root / SEMANTIC) if (root / SEMANTIC).exists() else None
        if layout_only and bound is None:
            raise ValueError('First prepare a run with --reuse-v6-12 for CPU replay')
        mode = 'layout_only_replay' if layout_only else 'fresh_open_activity' if bound else 'fresh_model'
        marker = root / 'inference_mode.json'
        if marker.exists() and read(marker)['mode'] != mode:
            raise ValueError('Use a separate prepared directory for CPU replay and fresh inference')
        base.atomic_write(marker, dict(mode=mode))
        records = []
        for item in suite['scenes']:
            scene = root / 'scenes' / item['id']
            row = saved(scene)
            if row is None:
                if backend is None and not layout_only:
                    backend = LocalJSON(suite['local_model'], 'json')
                try:
                    row = execute(scene, backend, suite['seed'],
                                  bound[scene.name]['answers'] if bound else None, layout_only)
                except Exception as error:
                    owner = scene / 'completion'
                    owner.mkdir(exist_ok=True)
                    (owner / 'error.txt').write_text(traceback.format_exc())
                    row = dict(status='failed', world_exported=False, error=f'{type(error).__name__}: {error}')
                    base.atomic_write(owner / 'last_failure.json', row)
            records.append(dict(scene=scene.name, building=item.get('building'), source_group=item.get('source_group'), **row))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
        exported = sum(row['world_exported'] for row in records)
        gaps = sum(row['status'] == 'complete_with_layout_gaps' for row in records)
        directions = Counter()
        for row in records:
            directions.update(row.get('actual_offscreen_centers_by_region', {}))
        status = 'partial_or_failed' if exported != len(records) else (
            'complete_with_layout_gaps' if gaps else 'complete_needs_review')
        suffix = '_report' if exported == len(records) else datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report = root.with_name(root.name + suffix)
        result = dict(status=status, mode=mode, scheduled=len(records), exported=exported, layout_gap_scenes=gaps,
                      actual_offscreen_centers_by_region=dict(directions), records=records,
                      open_activity_objects=sum(row.get('open_activity_objects', 0) for row in records),
                      open_activity_failed_scenes=sum(row.get('open_activity_status') == 'model_answer_failed'
                                                     for row in records),
                      by_observation_count=prior.runner.batch_statistics(records), report=str(report))
        base.atomic_write(root / 'results.json', result)
        base.report_saved(root, report, expected_records=records, source_checker=check)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.13</title>'
            f'<h1>CauPano v6.13</h1><p>{exported}/{len(records)} exported, {gaps} with layout gaps</p>'
            f'<a href="../{escape(report.name, quote=True)}/index.html">State gallery</a>')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'check', 'status', 'resume', 'replay'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--observations-from', type=Path)
    parser.add_argument('--reuse-v6-12', action='store_true')
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--image', type=Path)
    parser.add_argument('--observed', type=Path)
    parser.add_argument('--hfov', type=float)
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            result = prepare(args.root, args.observations_from, reuse=args.reuse_v6_12, selected=args.scene,
                             image_path=args.image, observed_path=args.observed, hfov=args.hfov,
                             model=args.model, seed=args.seed)
        elif args.action in ('resume', 'replay'):
            result = run(args.root, layout_only=args.action == 'replay')
        else:
            root = args.root.resolve()
            suite = check(root)
            exported = sum(saved(root / 'scenes' / item['id']) is not None for item in suite['scenes'])
            result = dict(status='checked_no_inference', scheduled=len(suite['scenes']), exported=exported)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'{type(error).__name__}: {error}\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(result['status'] == 'partial_or_failed')


if __name__ == '__main__':
    raise SystemExit(main())
