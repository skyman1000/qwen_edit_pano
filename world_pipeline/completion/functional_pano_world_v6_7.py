"""Predict one panorama state with activity-grounded opportunities and joint placement."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import traceback

from PIL import Image

from ..common import ROOT, read, sha, validate_new_output, write
from . import functional_pano_world_v6_6 as previous
from . import functional_pano_program_v6_7 as p
from . import functional_pano_layout_v6_7 as geometry
from .functional_pano_io_v11 import digest, source_closure
from .functional_pano_runtime_v6_4 import InvalidAnswer, LocalJSON

base = previous.base
ask = previous.previous.ask
META = 'functional_pano_v6_7_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_7.sh'
PARENTS = {
    'F': ['I', 'O', 'camera'], 'C0': ['I', 'O', 'F', 'camera'], 'X0': ['C0', 'F', 'O', 'camera'],
    'U': ['F', 'O', 'X0', 'camera'], 'R': ['I', 'O', 'F', 'X0', 'U'],
    'X1': ['F', 'O', 'X0', 'U', 'R', 'camera'], 'G_full': ['O', 'X1'],
}


def bind_sources(staging, source, extras, options):
    if not extras:
        return base.prepare(staging, source, decoder='json', **options)
    if source is None or options.get('image_path') is not None:
        raise ValueError('Extra observations require a primary observation suite')
    staging.mkdir()
    (staging / 'scenes').mkdir()
    all_ids, rgb_hashes = set(), set()
    schedule = manifest = None
    for index, folder in enumerate((source, *extras)):
        component = staging.parent / f'input_{index}'
        part_options = dict(options, selected=options.get('selected', ()) if index == 0 else ())
        base.prepare(component, folder, decoder='json', **part_options)
        suite, meta = read(component / 'suite.json'), read(component / base.META)
        if schedule is None:
            schedule = dict(suite, scenes=[], ready=[])
            manifest = dict(meta, observation_bindings=[], input_sha256={})
        if (suite['local_model'], suite['seed']) != (schedule['local_model'], schedule['seed']):
            raise ValueError('Observation suites differ in defaults; pass --model and/or --seed')
        for item in suite['scenes']:
            sid = item['id']
            if sid in all_ids or item['image_sha256'] in rgb_hashes:
                raise ValueError(f'Duplicate image or scene across suites: {sid}')
            rgb_hashes.add(item['image_sha256'])
            all_ids.add(sid)
            if not item.get('building') and '_' in sid:
                item['building'] = sid.split('_', 1)[0]
            (component / 'scenes' / sid).rename(staging / 'scenes' / sid)
        schedule['scenes'].extend(suite['scenes'])
        schedule['ready'].extend(suite['ready'])
        manifest['observation_bindings'].extend(meta['observation_bindings'])
        manifest['input_sha256'].update(meta['input_sha256'])
    write(staging / 'suite.json', schedule)
    write(staging / base.META, dict(manifest, suite_sha256=sha(staging / 'suite.json')))
    return dict(status='prepared_no_model_calls', scheduled=len(all_ids), decoder='json')


def prepare(root, source=None, *, extras=(), **options):
    root = validate_new_output(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=root.name + '.prepare_', dir=root.parent) as temp:
        stage = Path(temp) / 'run'
        receipt = bind_sources(stage, source, extras, options)
        write(stage / META, dict(kind=p.KIND, input_sha256=sha(stage / base.META),
                                 source_sha256=source_closure([Path(__file__), SCRIPT])))
        write(stage / 'model_structure.json', dict(parents=PARENTS, fixed=['I', 'O', 'camera'],
            causal_structure_identified=False, one_hypothetical_world=True, training_performed=False))
        check(stage)
        if root.exists():
            raise FileExistsError(f'Output created while preparing: {root}')
        stage.rename(root)
    return dict(receipt, root=str(root), kind=p.KIND)


def check(root):
    root = Path(root).resolve()
    manifest = read(root / META)
    if manifest['kind'] != p.KIND or sha(root / base.META) != manifest['input_sha256']:
        raise ValueError('Changed observation binding or wrong run version')
    for item, expected in manifest['source_sha256'].items():
        if sha(item) != expected:
            raise ValueError(f'Bound v6.7 code changed: {item}')
    return base.check(root)


def primary(value, f):
    plan = p.prior.content(value, f)
    for groups in plan['sectors'].values():
        for group in groups:
            parts = group['companions']
            for part in list(parts):
                if part['category'] == 'tv_monitor' and part['relation'] != 'on_top':
                    parts.remove(part)
                    plan['rejected'].append(dict(group=group['key'], category='tv_monitor',
                                                reason='tv_monitor_requires_supported_placement'))
    return plan


def make_world(observed, f, layout, hfov, dims, additions=()):
    state, flat, audit = previous.make_world(observed, f, layout, hfov, dims)
    state['completion_model_variant'] = p.KIND
    if additions:
        keys = {row['group']: row for row in additions if row['status'] == 'placed'}
        bank = {item['track_id']: item for item in state['objects']}
        for group in state['functional_compositions']:
            choice = keys.get(group['key'])
            if choice is None:
                continue
            group.update(activity_role=choice['role'], opportunity_id=choice['option'])
            for member in group['members']:
                evidence = bank[member['ref']]['completion_evidence']
                evidence.update(activity_role=choice['role'], opportunity_id=choice['option'])
                if evidence['source'] == 'model_anchor':
                    evidence['source'] = 'selected_activity_anchor'
                    if choice['role'] == 'drying':
                        evidence['mount_assumption'] = 'perimeter_towel_rail_hypothesis'
    return state, flat, audit


def execute(scene, backend, seed):
    observed, camera = base.make_context(scene)
    owner = scene / 'completion'
    owner.mkdir(exist_ok=True)
    with Image.open(scene / 'observation/input.png') as image:
        rgb = image.convert('RGB')
    hfov, dims = camera['hfov'], camera['image_size']
    calls = owner / 'calls'
    input_packet = dict(B=base.generation_context(camera), ANGULAR_REGIONS_DEG=p.prior.sector_bounds(hfov),
        ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left', ACTIVITY_ROLES=list(p.ROLES),
        NUM_ESTIMATED_OBSERVED=len(observed['objects']))
    f, raw_f = ask(backend, 'functional_world_program', p.F_PROMPT, input_packet, p.F_SCHEMA, p.functional, rgb, calls, seed)
    c_packet = dict(input_packet, F=f, MOTIFS=p.prior.menu(), ALLOWED_CATEGORIES=list(p.prior.CATEGORIES))
    c, raw_c = ask(backend, 'primary_activity_groups', p.C_PROMPT, c_packet, p.C_SCHEMA,
                   lambda value: primary(value, f), rgb, calls, seed)
    layout = geometry.Layout(observed, f, c, hfov, dims)
    initial, _, initial_audit = make_world(observed, f, layout, hfov, dims)
    plot = base.preview(rgb, observed, initial, hfov, owner / 'primary_layout.png')
    options, open_roles, closed_roles = geometry.collect(layout, f)
    sites = layout.site_options()
    review_packet = dict(input_packet, F=f, OPEN_ROLES=open_roles, SITE_OPTIONS=sites,
        PRIMARY_GROUPS=[dict(group=row.group['key'], region=row.sector, motif=row.group['motif'],
                             placed=[box.category for box in row.boxes]) for row in layout.placed],
        PRIMARY_COVERAGE=initial_audit['coverage'],
        SOURCE_REJECTIONS=[{key: row[key] for key in ('group', 'category', 'reason') if key in row}
                           for row in initial_audit['rejected']])
    raw_r = None
    additions = []
    review = dict(status='no_executable_options')
    if options or sites:
        try:
            response, raw_r = ask(backend, 'activity_opportunity_review', p.R_PROMPT, review_packet, p.R_SCHEMA,
                                  p.accepted_review, plot, calls, seed)
        except InvalidAnswer as exc:
            review.update(status='invalid_response_primary_kept', error=str(exc))
        else:
            additions, _ = geometry.select(layout, options, response['placements'])
            layout.attach([dict(item, category=p.prior.canonical(item['category'])) for item in response['supported_objects']])
            review['status'] = 'completed'
    state, flat, audit = make_world(observed, f, layout, hfov, dims, additions)
    primary_count = initial['new_object_count']
    review.update(primary_objects=primary_count, final_objects=state['new_object_count'],
        added_objects=state['new_object_count']-primary_count, eligible_support_sites=len(sites),
        eligible_activity_roles=len(open_roles), selected_activity_groups=sum(row['status']=='placed' for row in additions),
        requested_activity_groups=len(additions))
    audit.update(enrichment=review, initial_coverage=initial_audit['coverage'],
                 activity_opportunities=dict(open=open_roles, unavailable=closed_roles, resolution=additions),
                 cue_quality=f['cue_quality'], estimated_observation_count=len(observed['objects']))
    trace = dict(kind=p.KIND, parents=PARENTS, values=dict(F=f, C0=c,
                 C=dict(primary=c, selected_activity_groups=additions, final_groups=state['functional_compositions'])),
                 original_evidence=dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)),
                 accepted_model_responses=dict(F=raw_f, C0=raw_c, R=raw_r),
                 initial_configuration=c, compiled_world_review=review, support_sites=sites,
                 open_opportunities=open_roles, opportunity_resolution=additions,
                 one_world_only=True, causal_structure_identified=False, real_world_counterfactual_claimed=False)
    out = owner / 'world_01'
    out.mkdir(exist_ok=True)
    for name, value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(out / name, value)
    gap = (not state['world_state_ready'] or review['status'] == 'invalid_response_primary_kept'
           or any(row['status'] != 'placed' for row in additions))
    summary = dict(status='complete_with_layout_gaps' if gap else 'complete_needs_review', world_exported=True,
        observed=len(observed['objects']), cue_quality=f['cue_quality'], new=state['new_object_count'],
        distinct_new_categories=len({row['category_id'] for row in flat['objects'] if row['origin']=='inferred'}),
        offscreen_count=audit['offscreen_count'], rear_center_count=audit['rear_center_count'],
        actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
        surface_enrichment_objects=audit['surface_enrichment_objects'], enrichment=review,
        unsatisfied_furnished_regions=audit['unsatisfied_furnished_regions'],
        incomplete_core_groups=audit['incomplete_core_groups'], output_files={name: sha(out / name) for name in base.EXPORTS})
    base.atomic_write(owner / 'summary.json', summary)
    (owner / 'last_failure.json').unlink(missing_ok=True)
    return summary


def batch_statistics(records):
    result = {}
    for label, lower, upper in (('zero', 0, 1), ('sparse', 1, 5), ('five_or_more', 5, float('inf'))):
        rows = [row for row in records if row['world_exported'] and lower <= row['observed'] < upper]
        counts = Counter()
        for row in rows:
            counts.update(row['actual_offscreen_centers_by_region'])
        result[label] = dict(exported=len(rows), inferred=sum(row['new'] for row in rows),
            median_new=median([row['new'] for row in rows]) if rows else None, directions=dict(counts),
            median_distinct_new_categories=median([row['distinct_new_categories'] for row in rows]) if rows else None,
            selected_activity_groups=sum(row['enrichment']['selected_activity_groups'] for row in rows))
    return result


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
        if backend is None:
            backend = LocalJSON(suite['local_model'], 'json')
        records = []
        directions = Counter()
        for item in suite['scenes']:
            scene = root / 'scenes' / item['id']
            row = saved(scene)
            if row is None:
                try:
                    row = execute(scene, backend, suite['seed'])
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
        result = dict(status=status, scheduled=len(records), exported=exported, layout_gap_scenes=gaps,
                      actual_offscreen_centers_by_region=dict(directions),
                      surface_enrichment_objects=sum(row.get('surface_enrichment_objects', 0) for row in records),
                      by_observation_count=batch_statistics(records), records=records)
        base.atomic_write(root / 'results.json', result)
        suffix = '_report' if exported == len(records) else datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report = root.with_name(root.name + suffix)
        base.report_saved(root, report, expected_records=records, source_checker=check)
        result['report'] = str(report)
        base.atomic_write(root / 'results.json', result)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.7</title>'
            f'<h1>CauPano v6.7</h1><p>{exported}/{len(records)} exported, {gaps} with layout gaps</p>'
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
    parser.add_argument('action', choices=['prepare', 'check', 'status', 'resume'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--observations-from', type=Path)
    parser.add_argument('--extra-observations-from', action='append', type=Path, default=[])
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--image', type=Path)
    parser.add_argument('--observed', type=Path)
    parser.add_argument('--hfov', type=float)
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            receipt = prepare(args.root, args.observations_from, extras=args.extra_observations_from,
                              selected=args.scene, image_path=args.image,
                              observed_path=args.observed, hfov=args.hfov, model=args.model, seed=args.seed)
        elif args.action == 'resume':
            receipt = run(args.root)
        else:
            receipt = status(args.root)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f'{type(exc).__name__}: {exc}\n')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return int(receipt['status'] == 'partial_or_failed')


if __name__ == '__main__':
    raise SystemExit(main())
