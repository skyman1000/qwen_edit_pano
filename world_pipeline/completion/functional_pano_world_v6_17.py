"""Explore free-form additions around a single 360-degree object state."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from PIL import Image

from ..common import ROOT, read, sha, validate_new_output, write
from . import functional_pano_fusion_v6_15 as fusion
from . import functional_pano_world_v6_14 as previous
from . import functional_pano_world_v6_16 as baseline
from . import functional_pano_expand_v6_17 as expansion
from .functional_pano_refine_v6_16 import refine
from .functional_pano_io_v11 import digest, source_closure
from .functional_pano_runtime_v6_4 import InvalidAnswer, LocalJSON

base, prior = previous.base, previous.prior
open13, plan14 = fusion.layout13, fusion.plan14
KIND = 'functional_open_expansion_panorama_v6_17'
META = 'functional_pano_v6_17_run.json'
ANSWERS = 'accepted_v6_16_inputs.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/validate_functional_pano_v6_17.sh'
PARENTS = dict(V=['I'], T=['V', 'O', 'camera'], F=['I', 'V', 'O', 'T', 'camera'],
               C_open=['I', 'V', 'O', 'F', 'T'], C_core=['I', 'V', 'O', 'F', 'T'],
               X_core=['C_core', 'O', 'F', 'T', 'camera'], C_complement=['X_core', 'V', 'O', 'F', 'T'],
               X=['C_open', 'C_complement', 'X_core', 'O', 'T', 'camera'],
               C_expand=['I', 'V', 'O', 'T', 'X'], X_expanded=['C_expand', 'X', 'O', 'T', 'camera'],
               X_refined=['X_expanded', 'O', 'T', 'camera'], G_full=['X_refined', 'O'])


def bind_answers(stage, source):
    results = {}
    for item in read(stage/'suite.json')['scenes']:
        sid = item['id']
        scene = source/'scenes'/sid
        if baseline.saved(scene) is None:
            raise ValueError(f'No committed v6.16 state for {sid}')
        path = scene/'completion/world_01/scm_trace.json'
        observed, camera = base.make_context(stage/'scenes'/sid)
        trace = read(path)
        if trace['original_evidence'] != dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)):
            raise ValueError(f'v6.16 response input mismatch for {sid}')
        answers = trace['accepted_model_responses']
        if not {'V', 'F', 'C0', 'free_plan'} <= answers.keys():
            raise ValueError(f'The replay needs v6.16 responses and the model-authored C0 plan for {sid}')
        results[sid] = dict(path=str(path), sha256=sha(path), raw=answers)
    return results


def bind_committed_observations(stage, source, options):
    suite = baseline.check(source)
    manifest = read(source/base.META)
    requested = set(options.get('selected') or [])
    scenes = [row for row in suite['scenes'] if not requested or row['id'] in requested]
    ids = {row['id'] for row in scenes}
    if not ids or requested-ids:
        raise ValueError(f'Empty or unknown scene selection: {sorted(requested-ids)}')
    for sid in ids:
        shutil.copytree(source/'scenes'/sid/'observation',stage/'scenes'/sid/'observation')
    suite.update(scenes=scenes,ready=sorted(ids),blocked=[])
    if options.get('model') is not None:
        suite['local_model'] = str(Path(options['model']).resolve())
    if options.get('seed') is not None:
        seed = options['seed']
        if not 0 <= seed < 2**32:
            raise ValueError('Seed must be in [0, 2**32)')
        suite['seed'] = seed
    write(stage/'suite.json',suite)
    bindings = [row for row in manifest['observation_bindings'] if row['scene'] in ids]
    write(stage/base.META,dict(manifest,suite_sha256=sha(stage/'suite.json'),observation_bindings=bindings))
    return dict(status='prepared_no_model_calls',scheduled=len(scenes),decoder='json')


def prepare(root, source=None, *, reuse=False, rgb_list=None, **options):
    root = validate_new_output(root)
    if rgb_list is not None and (source is not None or reuse or options.get('selected') or any(
            options.get(key) is not None for key in ('image_path','observed_path','hfov'))):
        raise ValueError('--rgb-list supplies its own scene IDs, images and camera fields')
    if reuse:
        if source is None:
            raise ValueError('--reuse-v6-16 requires a committed v6.16 batch')
        source = Path(source).resolve()
        baseline.check(source)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=root.name+'.prepare_', dir=root.parent) as temp:
        stage = Path(temp)/'run'
        if reuse:
            receipt = bind_committed_observations(stage,source,options)
        elif rgb_list is not None:
            receipt = baseline.bind_rgb_list(stage,rgb_list,options.get('model'),options.get('seed'))
        else:
            receipt = prior.runner.bind_sources(stage,source,(),options)
        if reuse:
            write(stage/ANSWERS, bind_answers(stage, source))
        write(stage/META, dict(kind=KIND, input_sha256=sha(stage/base.META),
                               answers_sha256=sha(stage/ANSWERS) if reuse else None,
                               source_sha256=source_closure([Path(__file__), SCRIPT])))
        write(stage/'model_structure.json', dict(parents=PARENTS, fixed=['I','O','camera'],
            one_hypothetical_world=True, causal_structure_identified=False, training_performed=False))
        check(stage)
        if root.exists():
            raise FileExistsError(f'Output created while preparing: {root}')
        stage.rename(root)
    return dict(receipt, root=str(root), kind=KIND, reuse_v6_16=reuse)


def check(root):
    manifest = read(root/META)
    if manifest['kind'] != KIND or sha(root/base.META) != manifest['input_sha256']:
        raise ValueError('Wrong run version or changed observation binding')
    for path, expected in manifest['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Bound pipeline source changed: {path}')
    answers = root/ANSWERS
    if (sha(answers) if answers.exists() else None) != manifest['answers_sha256']:
        raise ValueError('Changed semantic replay manifest')
    if answers.exists():
        for row in read(answers).values():
            if sha(row['path']) != row['sha256']:
                raise ValueError(f'Original answer trace changed: {row["path"]}')
    return base.check(root)


def open_plan(engine, camera, rgb, backend, calls, seed, answers, replay):
    if answers is not None:
        raw = answers['free_plan']
        empty = dict(accepted=[], rejected=[], assessments={})
        parsed = plan14.validate(raw, engine) if raw is not None else empty
        return dict(parsed, decision='saved_v6_16_plan'), raw
    return baseline.open_plan(engine, camera, rgb, backend, calls, seed, answers, replay)


def recover_visual(visual, observed, camera, rgb, backend, calls, seed, notes, raw):
    if visual['cues'] or observed['objects']:
        return visual
    try:
        cues, answer = prior.runner.ask(backend,'recover_original_evidence',
            previous.evidence.PROMPT + """
Recheck even sparse crops. Identify any actually visible architectural trace, fixture, edge, lighting,
floor material or object hint that is distinctive enough to ground a surrounding-space hypothesis.
Return no cue for content outside the visible pixels.""",
            dict(HFOV=camera['hfov'], IMAGE_SIZE=camera['image_size']), previous.evidence.SCHEMA,
            lambda raw:previous.evidence.extract(raw,observed),rgb,calls,seed)
    except InvalidAnswer as error:
        notes.append(dict(stage='recover_original_evidence',reason=str(error)))
        return visual
    raw['V_recovery'] = answer
    return dict(cues,status='second_original_rgb_evidence') if cues['cues'] else visual


def explore(engine, camera, rgb, backend, calls, seed, replay):
    if replay:
        return {}, {}
    context = base.generation_context(camera)
    plans,replies = {},{}
    for index,side in enumerate(plan14.REGIONS):
        try:
            plan,raw = prior.runner.ask(backend,f'open_expansion_{side}',expansion.PROMPT,
                expansion.packet(engine,context,side),expansion.SCHEMA,
                lambda raw:expansion.validate(raw,engine,side),rgb,calls,(seed+index+1)%(2**32))
        except InvalidAnswer as error:
            plans[side] = dict(groups=[],details=[],status='unavailable',rejected=[dict(reason=str(error))])
        else:
            plans[side],replies[side] = dict(plan,status='accepted'),raw
    return plans,replies


def execute(scene, backend, seed, answers=None, replay=False):
    observed, camera = base.make_context(scene)
    owner = scene/'completion'
    owner.mkdir(exist_ok=True)
    calls = owner/'calls'
    with Image.open(scene/'observation/input.png') as image:
        rgb = image.convert('RGB')
    hfov, dimensions = camera['hfov'], camera['image_size']
    visual, topo, inferred, notes, core, raw = previous.context_for_plan(observed, camera, rgb, backend, calls, seed, answers)
    if not replay:
        raw = dict(raw)
        visual = recover_visual(visual,observed,camera,rgb,backend,calls,seed,notes,raw)
        topo = previous.evidence.build(visual,hfov)
    empty = dict(sectors={side: [] for side in plan14.REGIONS}, visible=[], rejected=[], normalized=[])
    before_layout = plan14.Layout(observed, inferred, empty, hfov, dimensions, visual, topo)
    open_content, free_raw = open_plan(before_layout, camera, rgb, backend, calls, seed, answers, replay)
    if core is None:
        try:
            core, raw['C0'] = previous.fallback_plan(before_layout, camera, rgb, backend, calls, seed)
        except InvalidAnswer as error:
            core = empty
            notes = [*notes, dict(stage='core_plan', reason=str(error))]
    f, floor_opportunities = prior.affordances.lower_floor_opportunities(inferred, visual)
    engine = open13.Layout(observed, f, core, hfov, dimensions, visual, topo)
    primary = previous.previous.layout.primary_layout(engine, core)
    secondary = previous.previous.layout.secondary_layout(engine)
    floor_resolution = prior.affordances.furnish_low_floor(engine, floor_opportunities)
    station = prior.affordances.complete(engine)
    completed = fusion.complete(engine, open_content)
    plans, replies = explore(engine,camera,rgb,backend,calls,seed,replay)
    extra = expansion.complete(engine,open_content,completed,plans)
    extra_objects = sum(len(row.get("categories",())) for row in extra["groups"]) + len(extra["details"])
    spatial = refine(engine)
    placed = [row for row in completed['resolution'] if row['status']=='placed']
    additions = secondary['resolution'] + floor_resolution + placed
    state, flat, audit = prior.make_world(observed, f, engine, hfov, dimensions, additions, station)
    open_count = previous.previous.mark_provenance(state, audit, completed)
    state.update(completion_model_variant=KIND, regional_hypotheses=completed['assessments'])
    expansion.provenance(state,engine,extra)
    plan14.annotate_nonroot_relations(engine, audit)
    base.frozen_observation(observed, state)
    report = dict(status=open_content['decision'], open_activity_objects=open_count,
                  selected_activity_groups=len(engine.placed))
    audit.update(enrichment=report, regional_expansion=extra, expansion_responses=plans, visual_evidence=visual, cue_diagnostics=notes, spatial_topology=topo,
                 open_activity=open_content, global_activity=completed, primary_layout=primary,
                 adaptive_completion=secondary, station_needs=station, low_floor=floor_resolution,
                 spatial_refinement=spatial)
    trace = dict(kind=KIND, parents=PARENTS, values=dict(V=visual, T=topo, F=inferred, C=dict(
        open_plan=open_content, core=core, selected=additions, final_groups=state['functional_compositions'])),
        compiled_world_review=report, regional_expansion=extra, spatial_refinement=spatial, original_evidence=dict(rgb_sha256=camera['rgb_sha256'], observed_sha256=digest(observed)),
        accepted_model_responses=dict(raw, free_plan=free_raw, regional_expansion=replies), one_world_only=True,
        causal_structure_identified=False)
    out = owner/'world_01'
    out.mkdir(exist_ok=True)
    for name,value in zip(base.EXPORTS, (state, flat, audit, trace)):
        base.atomic_write(out/name, value)
    gap = not state['world_state_ready'] or any(row['status']!='placed' for row in primary['resolution'])
    summary = dict(status='complete_with_layout_gaps' if gap else 'complete_needs_review', world_exported=True,
        observed=len(observed['objects']), new=state['new_object_count'], cue_quality=f['cue_quality'],
        distinct_new_categories=len({row['category_id'] for row in flat['objects'] if row['origin']=='inferred'}),
        actual_offscreen_centers_by_region=audit['actual_offscreen_centers_by_region'],
        offscreen_count=audit['offscreen_count'], open_activity_objects=open_count,
        accepted_open_groups=len(open_content['accepted']), open_plan_status=open_content['decision'], enrichment=report,
        expansion_objects=extra_objects, regional_answers={side:value['status'] for side,value in plans.items()},
        moved_groups=len(spatial['moved_groups']), clearance_before=spatial['before'], clearance_after=spatial['after'],
        output_files={name:sha(out/name) for name in base.EXPORTS})
    base.atomic_write(owner/'summary.json', summary)
    for name in ('last_failure.json','error.txt'):
        (owner/name).unlink(missing_ok=True)
    return summary


def saved(scene):
    owner = scene/'completion'
    path = owner/'summary.json'
    if not path.is_file():
        return None
    summary = read(path)
    out = owner/'world_01'
    if not summary['world_exported'] or set(summary['output_files']) != set(base.EXPORTS) or any(
            sha(out/name) != expected for name,expected in summary['output_files'].items()):
        raise ValueError(f'Changed committed world: {scene.name}')
    state = read(out/'G_full.json')
    if state['completion_model_variant'] != KIND:
        raise ValueError(f'Wrong committed state version: {scene.name}')
    base.frozen_observation(read(scene/'observation'/base.OBSERVATION), state)
    return summary


def run(root, backend=None, *, replay=False):
    root = Path(root).resolve()
    with base.run_lock(root):
        suite = check(root)
        answers = read(root/ANSWERS) if (root/ANSWERS).exists() else None
        if replay and answers is None:
            raise ValueError('Replay needs a run prepared with --reuse-v6-16')
        mode = 'frozen_v6_16_semantics' if replay else 'fresh_regional_expansion'
        marker = root/'inference_mode.json'
        if marker.exists() and read(marker)['mode'] != mode:
            raise ValueError('Use a separate directory for fresh inference and CPU replay')
        base.atomic_write(marker, dict(mode=mode))
        records = []
        for item in suite['scenes']:
            scene = root/'scenes'/item['id']
            result = saved(scene)
            if result is None:
                try:
                    if backend is None and not replay:
                        backend = LocalJSON(suite['local_model'], 'json')
                    result = execute(scene, backend, suite['seed'], answers[scene.name]['raw'] if answers else None, replay)
                except Exception as error:
                    owner = scene/'completion'
                    owner.mkdir(exist_ok=True)
                    (owner/'error.txt').write_text(traceback.format_exc())
                    result = dict(status='failed', world_exported=False, error=f'{type(error).__name__}: {error}')
                    base.atomic_write(owner/'last_failure.json', result)
            records.append(dict(scene=scene.name, building=item.get('building'), **result))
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
        report = root.with_name(root.name+suffix)
        result = dict(status=status, mode=mode, scheduled=len(records), exported=exported, layout_gap_scenes=gaps,
            open_activity_objects=sum(row.get('open_activity_objects',0) for row in records), records=records,
            expansion_objects=sum(row.get('expansion_objects',0) for row in records),
            refined_scenes=sum(row.get('moved_groups',0)>0 for row in records),
            actual_offscreen_centers_by_region=dict(directions), report=str(report))
        base.atomic_write(root/'results.json', result)
        base.report_saved(root, report, expected_records=records, source_checker=check)
        (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.17</title>'
            f'<h1>CauPano v6.17</h1><p>{exported}/{len(records)} exported</p>'
            f'<a href="../{escape(report.name, quote=True)}/index.html">State gallery</a>')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','check','status','resume','replay'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--observations-from', type=Path)
    parser.add_argument('--reuse-v6-16', action='store_true')
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--rgb-list', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--observed', type=Path)
    parser.add_argument('--hfov', type=float)
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    try:
        if args.action=='prepare':
            result = prepare(args.root, args.observations_from, reuse=args.reuse_v6_16, rgb_list=args.rgb_list, selected=args.scene,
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
