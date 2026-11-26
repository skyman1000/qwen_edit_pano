"""One zero-training panorama object state with hierarchical support realization."""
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
from . import functional_pano_world_v6_5 as previous
from . import functional_pano_program_v6_6 as p
from . import functional_pano_layout_v6_6 as geometry
from .functional_pano_io_v11 import digest, source_closure
from .functional_pano_runtime_v6_4 import InvalidAnswer, LocalJSON

base = previous.base
META = 'functional_pano_v6_6_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_6.sh'
PARENTS = {'F': ['I', 'O', 'camera'], 'C0': ['F', 'I', 'O', 'camera'], 'X0': ['C0', 'F', 'O', 'camera'],
           'S': ['X0', 'C0', 'F'], 'E': ['I', 'O', 'F', 'X0', 'S'],
           'X1': ['X0', 'E', 'S', 'F', 'O', 'camera'], 'G_full': ['O', 'X1']}


def prepare(root, source=None, **options):
    root = validate_new_output(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=root.name + '.prepare_', dir=root.parent) as temp:
        stage = Path(temp) / 'run'
        receipt = previous.prepare(stage, source, **options)
        write(stage / META, dict(kind=p.KIND, input_sha256=sha(stage / previous.META),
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
    if manifest['kind'] != p.KIND or sha(root / previous.META) != manifest['input_sha256']:
        raise ValueError('Changed observation binding or wrong run version')
    for item, expected in manifest['source_sha256'].items():
        if sha(item) != expected:
            raise ValueError(f'Bound v6.6 code changed: {item}')
    return previous.check(root)


def make_world(observed, f, engine, hfov, dims):
    placements = engine.as_legacy_placements()
    state, flat, audit = previous.make_world(observed, f, placements, engine.local, engine.diagnostics(), hfov, dims)
    state['completion_model_variant'] = p.KIND
    box_to_id = {}
    support = {}
    mounts = {}
    i = 0
    for placement in engine.placed:
        group, boxes = placement.group, placement.boxes
        for box in boxes:
            box_to_id[box.key] = f'hidden_{i:03}'
            i += 1
        if boxes[0].category in p.BOUNDARY:
            mounts[box_to_id[boxes[0].key]] = 'perimeter_backing_hypothesis'
        for box, index in zip(boxes[1:], placement.indices):
            part = group['companions'][index]
            if part['relation'] == 'on_top':
                support[box_to_id[box.key]] = box_to_id[part.get('support_key', boxes[0].key)]
            if part['relation'] == 'above':
                mounts[box_to_id[box.key]] = ('ceiling_height_hypothesis' if box.category == 'lighting'
                    else 'backing_above_anchor_hypothesis')
    bank = {o['track_id']: o for o in state['objects']}
    for relation in audit['authored_layout_relations']:
        child = relation['a']
        if child not in support:
            continue
        host = support[child]
        a, b = bank[child], bank[host]
        ca, sa = a['center_local_m']['value'], a['size_aabb_local_m']['value']
        cb, sb = b['center_local_m']['value'], b['size_aabb_local_m']['value']
        gap = ca[1]-sa[1]/2-cb[1]-sb[1]/2
        inside = all(abs(ca[k]-cb[k]) + sa[k]/2 <= sb[k]/2 + 1e-7 for k in (0,2))
        if abs(gap) > 1e-7 or not inside:
            raise ValueError(f'Exported on-top geometry disagrees with the host: {child} → {host}')
        relation.update(b=host, vertical_gap_m=gap, footprint_contained=inside)
        a['completion_evidence']['host_id'] = host
    for oid, assumption in mounts.items():
        bank[oid]['completion_evidence']['mount_assumption'] = assumption
    audit['rear_center_count'] = sum(row['center_local_m']['value'][2] < -1e-6
        for row in state['objects'][len(observed['objects']):])
    audit['rear_center_tolerance_m'] = 1e-6
    audit['realized_top_contacts'] = len(support)
    audit['surface_enrichment_objects'] = audit['companion_origins'].get('surface_enrichment', 0)
    return state, flat, audit


def execute(scene, backend, seed):
    observed, camera = base.make_context(scene)
    owner = scene / 'completion'
    owner.mkdir(exist_ok=True)
    with Image.open(scene / 'observation/input.png') as image:
        rgb = image.convert('RGB')
    hfov, dims = camera['hfov'], camera['image_size']
    plot0 = base.preview(rgb, observed, observed, hfov, owner / 'planning_input.png')
    evidence = dict(B=base.generation_context(camera), ANGULAR_REGIONS_DEG=p.sector_bounds(hfov),
                    ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left')
    calls = owner / 'calls'
    f, raw_f = previous.ask(backend, 'functional_world_program', p.F_PROMPT, evidence, p.F_SCHEMA,
                            p.functional, rgb, calls, seed)
    packet = dict(evidence, F=f, MOTIFS=p.menu(), ALLOWED_CATEGORIES=list(p.CATEGORIES))
    c, raw_c = previous.ask(backend, 'primary_activity_groups', p.C_PROMPT, packet, p.C_SCHEMA,
                            lambda value: p.content(value, f), plot0, calls, seed)
    engine = geometry.Layout(observed, f, c, hfov, dims)
    initial, _, initial_audit = make_world(observed, f, engine, hfov, dims)
    plot1 = base.preview(rgb, observed, initial, hfov, owner / 'primary_layout.png')
    sites = engine.site_options()
    requested = dict(coverage=initial_audit['coverage'], missing=initial_audit['unsatisfied_furnished_regions'])
    enrichment_data = dict(packet, PRIMARY_LAYOUT=requested, SITE_OPTIONS=sites,
        REJECTED_CONCEPTS=[{key: row[key] for key in ('category', 'reason') if key in row}
                           for row in initial_audit['rejected'] if 'category' in row],
        PRIMARY_GROUPS=[dict(group=row.group['key'], region=row.sector, motif=row.group['motif'],
                             placed=[box.category for box in row.boxes]) for row in engine.placed])
    secondary = choices = raw_e = None
    review = dict(status='completed')
    try:
        (secondary, choices), raw_e = previous.ask(backend, 'supported_and_secondary_groups', p.E_PROMPT,
            enrichment_data, p.E_SCHEMA, lambda value: p.enrichment(value, f), plot1, calls, seed)
    except InvalidAnswer as exc:
        review.update(status='invalid_response_primary_kept', error=str(exc))
    else:
        engine.attach(choices)
        engine.add_groups(secondary, secondary=True)
    state, flat, audit = make_world(observed, f, engine, hfov, dims)
    review.update(primary_objects=initial['new_object_count'], final_objects=state['new_object_count'],
                  added_objects=state['new_object_count']-initial['new_object_count'], eligible_support_sites=len(sites))
    audit.update(enrichment=review, initial_coverage=initial_audit['coverage'])
    trace = dict(kind=p.KIND, parents=PARENTS, values=dict(F=f, C=dict(primary=c, secondary=secondary)),
                 initial_configuration=c, compiled_world_review=review, support_sites=sites,
                 original_evidence=dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)),
                 accepted_model_responses=dict(F=raw_f, C0=raw_c, E=raw_e), one_world_only=True,
                 causal_structure_identified=False, real_world_counterfactual_claimed=False)
    out = owner / 'world_01'
    out.mkdir(exist_ok=True)
    for name, value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(out / name, value)
    gap = not state['world_state_ready'] or review['status'] != 'completed'
    summary = dict(status='complete_with_layout_gaps' if gap else 'complete_needs_review', world_exported=True,
                   observed=len(observed['objects']), new=state['new_object_count'],
                   offscreen_count=audit['offscreen_count'], rear_center_count=audit['rear_center_count'],
                   actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
                   surface_enrichment_objects=audit['surface_enrichment_objects'], enrichment=review,
                   unsatisfied_furnished_regions=audit['unsatisfied_furnished_regions'],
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
            records.append(dict(scene=scene.name, **row))
            directions.update(row.get('actual_offscreen_centers_by_region', {}))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
        exported = sum(row['world_exported'] for row in records)
        gaps = sum(row['status'] == 'complete_with_layout_gaps' for row in records)
        status = 'partial_or_failed' if exported != len(records) else ('complete_with_layout_gaps' if gaps else 'complete_needs_review')
        result = dict(status=status, scheduled=len(records), exported=exported, layout_gap_scenes=gaps,
                      actual_offscreen_centers_by_region=dict(directions),
                      surface_enrichment_objects=sum(row.get('surface_enrichment_objects', 0) for row in records), records=records)
        base.atomic_write(root / 'results.json', result)
        suffix = '_report' if exported == len(records) else datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report = root.with_name(root.name + suffix)
        base.report_saved(root, report, expected_records=records, source_checker=check)
        result['report'] = str(report)
        base.atomic_write(root / 'results.json', result)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.6</title>'
            f'<h1>CauPano v6.6</h1><p>{exported}/{len(records)} exported, {gaps} with layout gaps</p>'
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
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--image', type=Path)
    parser.add_argument('--observed', type=Path)
    parser.add_argument('--hfov', type=float)
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            receipt = prepare(args.root, args.observations_from, selected=args.scene, image_path=args.image,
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
