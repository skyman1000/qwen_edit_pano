"""Abduce a surrounding activity program and realize one camera-centered object world."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from PIL import Image

from ..common import ROOT, read, sha, validate_new_output, write
from . import functional_pano_layout_v6_5 as layout
from . import functional_pano_program_v6_5 as program
from . import functional_pano_world_v6_4 as base
from . import functional_pano_contracts_v6_3 as compiler
from .functional_pano_runtime_v6_4 import InvalidAnswer, LocalJSON
from .functional_pano_io_v11 import digest, source_closure
from .world_generation import image_bytes

META = 'functional_pano_v6_5_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_5.sh'
PARENTS = {'F': ['I', 'O', 'camera'], 'C0': ['F', 'I', 'O', 'camera'], 'X0': ['F', 'C0', 'O', 'camera'],
           'D0': ['F', 'C0', 'X0', 'camera'], 'C1': ['F', 'C0', 'D0', 'I', 'O', 'camera'],
           'X1': ['F', 'C1', 'O', 'camera'], 'G_full': ['O', 'X1']}


def prepare(root, source=None, **options):
    root = validate_new_output(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=root.name + '.prepare_', dir=root.parent) as temp:
        stage = Path(temp) / 'run'
        # Reuse the camera/pinned-source preflight, then bind this executable separately.
        result = base.prepare(stage, source, decoder='json', **options)
        write(stage / META, dict(kind=program.KIND, source_sha256=source_closure([Path(__file__), SCRIPT]),
                                 observation_manifest_sha256=sha(stage / base.META)))
        write(stage / 'model_structure.json', dict(parents=PARENTS, fixed=['I', 'O', 'camera'],
            causal_structure_identified=False, assumptions='regional activity and functional furniture mechanisms',
            predictions_are_hypothetical=True, training_performed=False))
        check(stage)
        if root.exists():
            raise FileExistsError(f'Output was created during preparation: {root}')
        stage.rename(root)
    return dict(result, root=str(root), kind=program.KIND)


def check(root):
    root = Path(root).resolve()
    meta = read(root / META)
    if meta['kind'] != program.KIND or sha(root / base.META) != meta['observation_manifest_sha256']:
        raise ValueError('Wrong run version or changed observation manifest')
    for name, expected in meta['source_sha256'].items():
        if sha(name) != expected:
            raise ValueError(f'Bound v6.5 source changed: {name}')
    return base.check(root)


def ask(backend, stage, question, packet, schema, validate, image, calls, seed):
    prompt = question + '\nOUTPUT_JSON_SCHEMA:\n' + json.dumps(schema, ensure_ascii=False)
    prompt += '\nINPUTS_JSON:\n' + json.dumps(packet, ensure_ascii=False, allow_nan=False)
    signature = digest(dict(protocol=program.KIND, stage=stage, prompt=prompt, seed=seed,
                            image_sha256=hashlib.sha256(image_bytes(image)).hexdigest()))
    checkpoint = calls / (stage + '.accepted.json')
    if checkpoint.exists():
        saved = read(checkpoint)
        if saved['request'] != signature or digest(saved['value']) != saved['value_sha256']:
            raise ValueError(f'Changed accepted checkpoint: {checkpoint}')
        return validate(saved['value']), saved['value']
    directory = calls / stage
    index = 1
    while (directory / f'{index:03}').exists():
        index += 1
    detail = ''
    for attempt in (index, index + 1):
        folder = directory / f'{attempt:03}'
        folder.mkdir(parents=True)
        actual_seed = (seed + attempt - 1) % (2**32)
        print(json.dumps(dict(stage=stage, attempt=attempt, seed=actual_seed)), flush=True)
        try:
            value = backend.ask(image, detail + prompt, folder / 'response.txt', seed=actual_seed,
                                max_tokens=4096 if stage != 'functional_world_program' else 2304, schema=schema)
            parsed = validate(value)
        except (ValueError, KeyError, TypeError) as exc:
            base.atomic_write(folder / 'validation.json', dict(error=str(exc)))
            if attempt != index:
                raise InvalidAnswer(f'{stage}: {exc}') from exc
            detail = f'Correct the output format for this scene. Last issue: {exc}\n'
        else:
            base.atomic_write(checkpoint, dict(request=signature, value=value, value_sha256=digest(value), seed=actual_seed))
            return parsed, value


def make_world(observed, f, planned, local, audit, hfov, image_size):
    objects, groups, semantic_relations = [], [], []
    origins = {}

    def add_box(box, role, group_id, source):
        oid = f'hidden_{len(objects):03}'
        objects.append(dict(id=oid, category_id=program.LABEL_TO_ID[box.category], role=role, group_ref=group_id,
                            size_m=box.size.tolist(), placement=dict(mode='center', center_m=box.center.tolist())))
        origins[oid] = source
        return oid

    for sector, group, boxes, indices in planned:
        group_id = f'grp_{len(groups):03}'
        anchor = add_box(boxes[0], 'primary', group_id, dict(mode='off_view_group', sector=sector,
                         motif=group['motif'], source='model_anchor'))
        members = [dict(ref=anchor, role='primary')]
        for box, index in zip(boxes[1:], indices):
            part = group['companions'][index]
            oid = add_box(box, part['relation'], group_id, dict(mode='off_view_group', sector=sector,
                          motif=group['motif'], source=part['origin']))
            members.append(dict(ref=oid, role=part['relation']))
            semantic_relations.append(dict(kind=part['relation'], a=oid, b=anchor, source='programmed_group_geometry'))
        groups.append(dict(id=group_id, key=group['key'], activity=group['activity'], motif=group['motif'],
                           sector=sector, reason=group['reason'], members=members))
    for box, row in local:
        add_box(box, 'visual_omission_candidate', None, dict(mode='estimated_from_original_rgb_box',
                 bbox_xyxy_norm=row['bbox_xyxy_norm'], cue=row['cue'], depth_measured=False))

    state, computed = compiler.compile_world(observed, dict(objects=objects, groups=groups, aliases=[]), hfov, image_size)
    observed_count = len(observed['objects'])
    rows = state['objects'][observed_count:]
    visibility = {row['id']: row for row in computed['geometry_advisory']['objects']}
    sectors = Counter()
    for row in rows:
        oid = row['track_id']
        source = origins[oid]
        check_row = visibility[oid]
        if check_row['camera_inside_box_proxy'] or (source['mode'] == 'off_view_group' and check_row['intersects_input_box_proxy']):
            raise ValueError(f'Solver/export geometry differs for {oid}')
        row.update(completion_origin='inferred', completion_evidence=source)
        if source['mode'] == 'off_view_group':
            angle = layout.angle_of(row['center_local_m']['value'])
            region = next(name for name, (lo, hi) in program.sector_bounds(hfov).items() if lo <= angle <= hi)
            sectors[region] += 1
    gaps = bool(audit['unsatisfied_furnished_regions'] or audit['incomplete_core_groups'])
    audit.update(computed, authored_layout_relations=semantic_relations, geometry_by_instance=origins,
                 actual_offscreen_centers_by_region=dict(sectors),
                 offscreen_count=sum(sectors.values()), rear_center_count=sum(row['center_local_m']['value'][2] < 0 for row in rows),
                 layout_audit='unresolved_program_geometry' if gaps else 'composed_proxy_geometry',
                 dimensions_source='explicit_category_and_role_full_aabb_priors', no_measured_depth_or_room_shell=True,
                 review_outcome='programmed_layout_validation')
    camera = dict(hfov_degrees=hfov, image_size=image_size, model='centered_pinhole')
    state.update(completion_model_variant=program.KIND, functional_structure=f, functional_compositions=groups,
                 observed_object_count=observed_count, new_object_count=len(rows), orientation_predicted=False,
                 size_semantics='full camera-axis AABB edge lengths', projection_camera=camera,
                 world_state_ready=not gaps, world_state_ready_scope='schema_and_proxy_composition',
                 semantics_verified=False, physical_validity_verified=False, causal_structure_identified=False)
    names = base.vocabulary()['categories']
    flat = dict(frame=state['frame'], size_semantics=state['size_semantics'], orientation_predicted=False,
                projection_camera=camera, excluded_new_categories=compiler.EXCLUDED, objects=[])
    for i, row in enumerate(state['objects']):
        cid = row['category_id']['value']
        flat['objects'].append(dict(id=row['track_id'], name=names.get(str(cid), 'unmapped'), category_id=cid,
            category_valid=row['category_id']['valid'], allowed_for_new=cid in compiler.ALLOWED,
            center_local_m=row['center_local_m']['value'], size_aabb_local_m=row['size_aabb_local_m']['value'],
            origin='observed' if i < observed_count else 'inferred'))
    compiler.frozen_observation(observed, state)
    return state, flat, audit


def execute(scene, backend, seed):
    observed, context = base.make_context(scene)
    folder = scene / 'completion'
    folder.mkdir(exist_ok=True)
    calls = folder / 'calls'
    with Image.open(scene / 'observation/input.png') as image:
        rgb = image.convert('RGB')
    hfov, dims = context['hfov'], context['image_size']
    display = base.generation_context(context)
    # Observation IDs are data, not wire output tokens. Keep all in O, but present compact evidence.
    evidence = dict(B=display, ANGULAR_REGIONS_DEG=program.sector_bounds(hfov),
                    ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left')
    f, f_wire = ask(backend, 'functional_world_program', program.F_PROMPT, evidence, program.F_SCHEMA,
                    program.functional, rgb, calls, seed)
    panel = base.preview(rgb, observed, observed, hfov, folder / 'planning_input.png')
    packet = dict(evidence, F=f, MOTIFS=program.present_motifs(), ALLOWED_CATEGORIES=list(program.LABEL_TO_ID))
    initial, c_wire = ask(backend, 'functional_groups', program.C_PROMPT, packet, program.C_SCHEMA,
                           lambda value: program.content(value, f), panel, calls, seed)
    placed, visible, audit = layout.layout(observed, f, initial, hfov, dims)
    repair = dict(requested_regions=audit['unsatisfied_furnished_regions'], outcome='not_needed')
    final = initial
    if repair['requested_regions']:
        try:
            adjusted, raw = ask(backend, 'unplaced_regions', program.C_PROMPT + '\nFill only REQUESTED_REGIONS. '
                'Keep other direction arrays and visible_omissions empty. Choose a smaller or simpler compatible group.\n',
                dict(packet, REQUESTED_REGIONS=repair['requested_regions'], FIRST_LAYOUT_AUDIT=audit['coverage']), program.C_SCHEMA,
                lambda value: program.content(value, f), panel, calls, seed)
        except InvalidAnswer as exc:
            repair.update(outcome='invalid_targeted_response', error=str(exc))
        else:
            combined = deepcopy(initial)
            for region in repair['requested_regions']:
                if adjusted['sectors'][region]:
                    combined['sectors'][region] = adjusted['sectors'][region]
            combined['rejected'].extend(adjusted['rejected'])
            candidate, local, checked = layout.layout(observed, f, combined, hfov, dims)
            gained = set(repair['requested_regions']) - set(checked['unsatisfied_furnished_regions'])
            lost = (any(checked['coverage'][region]['placed'] < audit['coverage'][region]['placed']
                        for region in program.SECTORS if region not in repair['requested_regions'])
                    or bool(set(checked['incomplete_core_groups']) - set(audit['incomplete_core_groups'])))
            if gained and not lost:
                final, placed, visible, audit = combined, candidate, local, checked
                repair.update(outcome='improved_regional_coverage', accepted_regions=sorted(gained), response=raw)
            else:
                repair.update(outcome='kept_initial_layout', response=raw)
    state, flat, audit = make_world(observed, f, placed, visible, audit, hfov, dims)
    audit['targeted_repair'] = repair
    trace = dict(kind=program.KIND, parents=PARENTS, values=dict(F=f, C=final), initial_configuration=initial,
                 compiled_world_review=repair, input_sha256=dict(original_rgb=context['rgb_sha256'], observed=digest(observed)),
                 accepted_model_responses=dict(F=f_wire, C0=c_wire), causal_structure_identified=False,
                 real_world_counterfactual_claimed=False, one_world_only=True, output_kind='camera_axis_object_state')
    dest = folder / 'world_01'
    dest.mkdir(exist_ok=True)
    for name, value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(dest / name, value)
    summary = dict(status='complete_with_layout_gaps' if not state['world_state_ready'] else 'complete_needs_review',
        world_exported=True, new=state['new_object_count'], observed=state['observed_object_count'],
        offscreen_count=audit['offscreen_count'], rear_center_count=audit['rear_center_count'],
        actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
        unsatisfied_furnished_regions=audit['unsatisfied_furnished_regions'],
        incomplete_core_groups=audit['incomplete_core_groups'],
        uncertain_unplaced_regions=audit['uncertain_unplaced_regions'],
        output_files={name: sha(dest / name) for name in base.EXPORTS})
    base.atomic_write(folder / 'summary.json', summary)
    (folder / 'last_failure.json').unlink(missing_ok=True)
    return summary


def saved(scene):
    folder = scene / 'completion'
    if not (folder / 'summary.json').exists():
        return None
    summary = read(folder / 'summary.json')
    if set(summary['output_files']) != set(base.EXPORTS) or any(
            sha(folder / 'world_01' / name) != expected for name, expected in summary['output_files'].items()):
        raise ValueError(f'Invalid committed state hashes: {scene.name}')
    state = read(folder / 'world_01/G_full.json')
    if state['completion_model_variant'] != program.KIND:
        raise ValueError(f'Invalid committed state version: {scene.name}')
    compiler.frozen_observation(read(scene / 'observation' / base.OBSERVATION), state)
    return summary


def run(root, backend=None):
    root = Path(root).resolve()
    with base.run_lock(root):
        suite = check(root)
        if backend is None:
            backend = LocalJSON(suite['local_model'], 'json')
        records = []
        for item in suite['scenes']:
            scene = root / 'scenes' / item['id']
            summary = saved(scene)
            if summary is None:
                try:
                    summary = execute(scene, backend, suite['seed'])
                except Exception as exc:
                    folder = scene / 'completion'
                    folder.mkdir(exist_ok=True)
                    (folder / 'error.txt').write_text(traceback.format_exc())
                    summary = dict(status='failed', world_exported=False, error=f'{type(exc).__name__}: {exc}')
                    base.atomic_write(folder / 'last_failure.json', summary)
            records.append(dict(scene=scene.name, **summary))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
        exported = sum(record['world_exported'] for record in records)
        incomplete = sum(record['status'] == 'complete_with_layout_gaps' for record in records)
        status = 'partial_or_failed' if exported != len(records) else (
            'complete_with_layout_gaps' if incomplete else 'complete_needs_review')
        directions = Counter()
        for record in records:
            directions.update(record.get('actual_offscreen_centers_by_region', {}))
        result = dict(status=status, exported=exported, scheduled=len(records), layout_gap_scenes=incomplete,
                      actual_offscreen_centers_by_region=dict(directions), records=records)
        base.atomic_write(root / 'results.json', result)
        stamp = datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report = root.with_name(root.name + ('_report' if exported == len(records) else stamp))
        base.report_saved(root, report, expected_records=records, source_checker=check)
        result['report'] = str(report)
        base.atomic_write(root / 'results.json', result)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.5</title>'
            f'<h1>CauPano v6.5</h1><p>{exported}/{len(records)} states exported, {incomplete} with regional gaps</p>'
            f'<a href="../{escape(report.name, quote=True)}/index.html">State gallery</a>')
        return result


def status(root):
    root = Path(root).resolve()
    suite = check(root)
    counts = Counter()
    for item in suite['scenes']:
        scene = root / 'scenes' / item['id']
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
    parser.add_argument('--seed', type=int)
    parser.add_argument('--model')
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            result = prepare(args.root, args.observations_from, selected=args.scene, image_path=args.image,
                             observed_path=args.observed, hfov=args.hfov, model=args.model, seed=args.seed)
        elif args.action == 'resume':
            result = run(args.root)
        else:
            result = status(args.root)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f'{type(exc).__name__}: {exc}\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(result['status'] == 'partial_or_failed')


if __name__ == '__main__':
    raise SystemExit(main())
