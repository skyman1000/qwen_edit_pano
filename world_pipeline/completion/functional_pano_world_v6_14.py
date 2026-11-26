"""Run a pre-layout, open-ended panoramic object plan from RGB and frozen observations."""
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
from . import functional_pano_plan_v6_14 as planner
from . import functional_pano_world_v6_13 as previous
from .functional_pano_io_v11 import digest, source_closure
from .functional_pano_runtime_v6_4 import InvalidAnswer, LocalJSON

base, prior, evidence = previous.base, previous.prior, previous.evidence
KIND = 'functional_free_plan_panorama_v6_14'
META = 'functional_pano_v6_14_run.json'
ANSWERS = 'accepted_v6_13_inputs.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_14.sh'
PARENTS = dict(V=['I'], T=['V', 'O', 'camera'], F=['I', 'V', 'O', 'T', 'camera'],
               C=['I', 'V', 'O', 'T', 'F', 'camera'], C_fallback=['I', 'V', 'O', 'T', 'F'],
               X=['C', 'C_fallback', 'O', 'T', 'camera'], G_full=['X', 'O'])


def bind_answers(stage, source):
    results = {}
    for item in read(stage / 'suite.json')['scenes']:
        sid = item['id']
        scene = source / 'scenes' / sid
        if previous.saved(scene) is None:
            raise ValueError(f'No committed v6.13 state for {sid}')
        path = scene / 'completion/world_01/scm_trace.json'
        observed, camera = base.make_context(stage / 'scenes' / sid)
        trace = read(path)
        if trace['original_evidence'] != dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)):
            raise ValueError(f'v6.13 answer input mismatch for {sid}')
        results[sid] = dict(path=str(path), sha256=sha(path), raw=trace['accepted_model_responses'])
    return results


def prepare(root, source=None, *, reuse=False, **options):
    root = validate_new_output(root)
    if reuse:
        if source is None:
            raise ValueError('--reuse-v6-13 requires a committed v6.13 batch')
        source = Path(source).resolve()
        previous.check(source)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=root.name+'.prepare_', dir=root.parent) as temp:
        stage = Path(temp) / 'run'
        result = prior.runner.bind_sources(stage, source, (), options)
        if reuse:
            write(stage / ANSWERS, bind_answers(stage, source))
        write(stage / META, dict(kind=KIND, input_sha256=sha(stage / base.META),
                                 answers_sha256=sha(stage / ANSWERS) if reuse else None,
                                 source_sha256=source_closure([Path(__file__), SCRIPT])))
        write(stage / 'model_structure.json', dict(parents=PARENTS, fixed=['I', 'O', 'camera'],
            one_hypothetical_world=True, causal_structure_identified=False, training_performed=False))
        check(stage)
        if root.exists():
            raise FileExistsError(f'Output created while preparing: {root}')
        stage.rename(root)
    return dict(result, root=str(root), kind=KIND, reuse_v6_13=reuse)


def check(root):
    manifest = read(root / META)
    if manifest['kind'] != KIND or sha(root / base.META) != manifest['input_sha256']:
        raise ValueError('Wrong run version or changed observation binding')
    for path, expected in manifest['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Bound pipeline source changed: {path}')
    answers = root / ANSWERS
    if (sha(answers) if answers.exists() else None) != manifest['answers_sha256']:
        raise ValueError('Changed semantic replay manifest')
    if answers.exists():
        for row in read(answers).values():
            if sha(row['path']) != row['sha256']:
                raise ValueError(f'Original accepted response trace changed: {row["path"]}')
    return base.check(root)


def context_for_plan(observed, camera, rgb, backend, calls, seed, answers):
    if answers is not None:
        return previous.semantic_inputs(observed, camera, rgb, backend, calls, seed, answers)
    hfov = camera['hfov']
    ask = prior.runner.ask
    raw_v = None
    try:
        visual, raw_v = ask(backend, 'local_scoped_visual_evidence', evidence.PROMPT,
                            dict(HFOV=hfov, IMAGE_SIZE=camera['image_size']), evidence.SCHEMA,
                            lambda raw: evidence.extract(raw, observed), rgb, calls, seed)
        visual['status'] = 'read_from_local_rgb'
    except InvalidAnswer as error:
        visual = dict(cues=[], rejected=[], status='visual_cue_plan_unavailable', error=str(error))
    topo = evidence.build(visual, hfov)
    packet = dict(B=base.generation_context(camera), V=visual, T=topo,
                  ANGULAR_REGIONS_DEG=planner.prior.program.sector_bounds(hfov),
                  ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left',
                  ACTIVITY_ROLES=list(prior.p.prior.ROLES), NUM_ESTIMATED_OBSERVED=len(observed['objects']))
    (f, notes), raw_f = ask(backend, 'functional_world_program', prior.whole_room.F_PROMPT, packet, prior.p.F_SCHEMA,
                           lambda raw: evidence.functional(raw, visual, topo), rgb, calls, seed)
    raw = dict(V=raw_v, F=raw_f)
    return visual, topo, f, notes, None, raw


def fallback_plan(engine, camera, rgb, backend, calls, seed):
    program = planner.prior.program
    packet = dict(B=base.generation_context(camera), V=engine.visual, T=engine.topo, F=engine.room,
                  MOTIFS=program.menu(), ALLOWED_CATEGORIES=list(program.CATEGORIES),
                  ANGULAR_REGIONS_DEG=engine.bounds, ANGLE_CONVENTION='0 front, 90 right, 180 rear, 270 left')
    return prior.runner.ask(backend, 'fallback_primary_groups', prior.whole_room.C_PROMPT, packet, program.C_SCHEMA,
                            lambda raw: prior.closure.primary_plan(raw, engine.room), rgb, calls, seed)


def infer_plan(engine, camera, rgb, backend, calls, seed, answers, replay):
    if replay:
        raw = planner.adapt_old_proposals(answers.get('open_activity') or {})
        return dict(planner.validate(raw, engine), decision='replayed_v6_13_proposals'), raw
    context = planner.packet(engine, base.generation_context(camera))
    ask = prior.runner.ask
    validate = lambda raw: planner.validate(raw, engine)
    try:
        plan, raw = ask(backend, 'first_360_object_plan', planner.PROMPT, context, planner.SCHEMA,
                        validate, rgb, calls, seed)
    except InvalidAnswer as error:
        return dict(accepted=[], rejected=[], assessments={}, decision='plan_unavailable', error=str(error)), None
    plan['decision'] = 'first_plan'
    use_evidence = any(item['kind']=='observed_object' or engine.room['cue_quality']=='informative'
                       for item in context['LOCAL_EVIDENCE'].values())
    if not plan['accepted'] and use_evidence and any(
            row['intent'] != 'circulation' for row in plan['assessments'].values()):
        reconsider = planner.PROMPT + """
Review the earlier regional assessments independently against the source RGB. In each uncertain or usable
region ask what compatible activity could fit beyond the crop and what visible evidence supports it.
Keep a sparse region if the evidence is insufficient. Use exact evidence IDs from LOCAL_EVIDENCE."""
        context.update(PREVIOUS_ASSESSMENTS=plan['assessments'], REJECTED_PROPOSALS=plan['rejected'])
        try:
            alternative, value = ask(backend, 'reconsider_360_object_plan', reconsider, context, planner.SCHEMA,
                                     validate, rgb, calls, (seed+1) % (2**32))
        except InvalidAnswer as error:
            plan['reconsideration'] = dict(decision='unavailable', error=str(error))
        else:
            if alternative['accepted']:
                alternative.update(decision='reconsidered_plan', first_assessments=plan['assessments'],
                                   first_rejections=plan['rejected'])
                return alternative, value
            plan['reconsideration'] = dict(decision='no_additional_grounded_proposal',
                                           assessments=alternative['assessments'], rejected=alternative['rejected'])
    return plan, raw


def execute(scene, backend, seed, answers=None, replay=False):
    observed, camera = base.make_context(scene)
    owner = scene / 'completion'
    owner.mkdir(exist_ok=True)
    with Image.open(scene / 'observation/input.png') as image:
        rgb = image.convert('RGB')
    hfov, dimensions = camera['hfov'], camera['image_size']
    calls = owner/'calls'
    visual, topo, f, notes, old_plan, raw = context_for_plan(observed, camera, rgb, backend, calls, seed, answers)
    empty = dict(sectors={side: [] for side in planner.REGIONS}, visible=[], rejected=[], normalized=[])
    engine = planner.Layout(observed, f, empty, hfov, dimensions, visual, topo)
    plan, raw_plan = infer_plan(engine, camera, rgb, backend, calls, seed, answers, replay)
    candidate_assessment = plan['assessments']
    fallback = plan['decision']=='plan_unavailable' or (replay and not plan['accepted'])
    assembled = dict(resolution=[], assessments=candidate_assessment, opening_evidence=engine.openings)
    old_resolution = None
    if not fallback:
        engine.intents.update({region: 'furnished' if zone['intent']=='compatible_use' else 'uncertain'
                               for region, zone in candidate_assessment.items()})
        assembled = planner.realize(engine, plan)
        fallback = not engine.placed and bool(plan['accepted'] or plan['rejected'] or any(
            zone['intent']=='compatible_use' for zone in candidate_assessment.values()))
    if fallback:
        if old_plan is None:
            try:
                old_plan, raw['C0'] = fallback_plan(engine, camera, rgb, backend, calls, seed)
            except InvalidAnswer as error:
                plan['fallback_error'] = str(error)
                old_plan = empty
        engine = previous.panorama.Layout(observed, f, old_plan, hfov, dimensions, visual, topo)
        old_resolution = previous.layout.primary_layout(engine, old_plan)
    selected = [row for row in assembled['resolution'] if row['status']=='placed']
    state, flat, audit = prior.make_world(observed, f, engine, hfov, dimensions)
    dynamic_count = previous.mark_provenance(state, audit, assembled)
    state.update(completion_model_variant=KIND, regional_hypotheses=candidate_assessment)
    planner.annotate_nonroot_relations(engine, audit)
    base.frozen_observation(observed, state)
    mode = 'replay_saved_proposals' if replay else 'fresh_first_plan'
    enrichment = dict(status=plan['decision'], selected_activity_groups=len(engine.placed),
                      open_activity_objects=dynamic_count, primary_plan_fallback=fallback)
    audit.update(enrichment=enrichment, cue_diagnostics=notes, spatial_topology=topo, visual_evidence=visual,
                 open_activity=plan, global_activity=assembled, primary_fallback=old_resolution,
                 cue_quality=f['cue_quality'], inference_input=mode)
    trace = dict(kind=KIND, parents=PARENTS, values=dict(V=visual, T=topo, F=f, C=dict(plan=plan,
                 selected=selected, final_groups=state['functional_compositions'])),
                 compiled_world_review=enrichment,
                 original_evidence=dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)),
                 accepted_model_responses=dict(raw, free_plan=raw_plan),
                 one_world_only=True, causal_structure_identified=False)
    out = owner / 'world_01'
    out.mkdir(exist_ok=True)
    for name, value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(out / name, value)
    gap = not state['world_state_ready'] or bool(old_resolution and any(
        item['status']!='placed' for item in old_resolution['resolution']))
    summary = dict(status='complete_with_layout_gaps' if gap else 'complete_needs_review', world_exported=True,
        observed=len(observed['objects']), new=state['new_object_count'],
        distinct_new_categories=len({member['category_id'] for member in flat['objects'] if member['origin']=='inferred'}),
        actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
        offscreen_count=audit['offscreen_count'], rear_center_count=audit['rear_center_count'],
        inference_input=mode, open_activity_objects=dynamic_count, fallback=fallback,
        accepted_proposals=len(plan['accepted']), rejected_proposals=len(plan['rejected']),
        plan_decision=plan['decision'], enrichment=enrichment,
        output_files={name:sha(out / name) for name in base.EXPORTS})
    base.atomic_write(owner / 'summary.json', summary)
    for name in ('last_failure.json', 'error.txt'):
        (owner / name).unlink(missing_ok=True)
    return summary


def saved(scene):
    owner = scene / 'completion'
    summary = owner / 'summary.json'
    if not summary.is_file():
        return None
    row = read(summary)
    out = owner / 'world_01'
    if not row['world_exported'] or set(row['output_files']) != set(base.EXPORTS) or any(
            sha(out / name)!=expected for name, expected in row['output_files'].items()):
        raise ValueError(f'Changed committed world: {scene.name}')
    state = read(out / 'G_full.json')
    if state['completion_model_variant'] != KIND:
        raise ValueError(f'Wrong committed state version: {scene.name}')
    base.frozen_observation(read(scene/'observation'/base.OBSERVATION), state)
    return row


def run(root, backend=None, *, replay=False):
    root = Path(root).resolve()
    with base.run_lock(root):
        suite = check(root)
        answers = read(root / ANSWERS) if (root / ANSWERS).exists() else None
        if replay and answers is None:
            raise ValueError('Replay needs --reuse-v6-13 and a committed reference run')
        mode = 'replay_saved_proposals' if replay else 'fresh_first_plan'
        marker = root / 'inference_mode.json'
        if marker.exists() and read(marker)['mode'] != mode:
            raise ValueError('Use separate directories for CPU replay and fresh inference')
        base.atomic_write(marker, dict(mode=mode))
        records = []
        for item in suite['scenes']:
            scene = root / 'scenes' / item['id']
            row = saved(scene)
            if row is None:
                try:
                    if backend is None and not replay:
                        backend = LocalJSON(suite['local_model'], 'json')
                    row = execute(scene, backend, suite['seed'], answers[scene.name]['raw'] if answers else None, replay)
                except Exception as error:
                    owner = scene / 'completion'
                    owner.mkdir(exist_ok=True)
                    (owner / 'error.txt').write_text(traceback.format_exc())
                    row = dict(status='failed', world_exported=False, error=f'{type(error).__name__}: {error}')
                    base.atomic_write(owner / 'last_failure.json', row)
            records.append(dict(scene=scene.name, building=item.get('building'), **row))
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
        exported = sum(row['world_exported'] for row in records)
        gaps = sum(row['status']=='complete_with_layout_gaps' for row in records)
        directions = Counter()
        for row in records:
            directions.update(row.get('actual_offscreen_centers_by_region', {}))
        complete = exported == len(records)
        status = ('complete_with_layout_gaps' if gaps else 'complete_needs_review') if complete else 'partial_or_failed'
        suffix = '_report' if complete else datetime.now(timezone.utc).strftime('_partial_%Y%m%d_%H%M%S_%fZ')
        report = root.with_name(root.name + suffix)
        result = dict(status=status, mode=mode, scheduled=len(records), exported=exported, layout_gap_scenes=gaps,
            raw_plan_scenes=sum(row.get('accepted_proposals',0)>0 for row in records),
            plan_fallback_scenes=sum(row.get('fallback', False) for row in records),
            open_activity_objects=sum(row.get('open_activity_objects',0) for row in records),
            actual_offscreen_centers_by_region=dict(directions), records=records, report=str(report))
        base.atomic_write(root / 'results.json', result)
        base.report_saved(root, report, expected_records=records, source_checker=check)
        (root / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.14</title>'
            f'<h1>CauPano v6.14</h1><p>{exported}/{len(records)} exported</p>'
            f'<a href="../{escape(report.name, quote=True)}/index.html">State gallery</a>')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','check','status','resume','replay'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--observations-from', type=Path)
    parser.add_argument('--reuse-v6-13', action='store_true')
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--image', type=Path)
    parser.add_argument('--observed', type=Path)
    parser.add_argument('--hfov', type=float)
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            result = prepare(args.root, args.observations_from, reuse=args.reuse_v6_13, selected=args.scene,
                             image_path=args.image, observed_path=args.observed, hfov=args.hfov,
                             model=args.model, seed=args.seed)
        elif args.action in ('resume','replay'):
            result = run(args.root, replay=args.action=='replay')
        else:
            root = args.root.resolve()
            suite = check(root)
            result = dict(status='checked_no_inference', scheduled=len(suite['scenes']),
                exported=sum(saved(root/'scenes'/item['id']) is not None for item in suite['scenes']))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'{type(error).__name__}: {error}\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(result['status']=='partial_or_failed')


if __name__ == '__main__':
    raise SystemExit(main())
