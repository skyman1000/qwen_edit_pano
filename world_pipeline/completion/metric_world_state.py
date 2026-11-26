"""One world from full metric observations; explicit inventory subtraction."""
import argparse
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import sys
import traceback

from ..common import ROOT, read, write, sha, validate_graph
from . import flat_world_state as flat
from . import metric_world_contracts as contract

base = flat.base
KIND = 'metric_observation_conditioned_single_world_v1'
META = 'metric_world_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/complete_metric_world.sh'


def sources():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), Path(contract.__file__).resolve(), SCRIPT)}


def prepare(root, source, compare=None):
    result = flat.prepare(root, source, compare)
    write(root / META, dict(kind=KIND, source_sha256=sources(), worlds_per_scene=1,
          observed_input='full_metric_state_and_unverified_frozen_observer_caption',
          inventory='total_count_minus_observed_count', pose_interface='camera_xyz',
          dependencies_predicted=False, architecture_predicted=False))
    write(root / 'model_structure.json', dict(kind=KIND,
          inference_edges=[['O_metric', 'F_scene_use'], ['O_metric/F_scene_use', 'T_type_totals'],
                           ['T_type_totals/O_counts', 'delta_inventory'],
                           ['O_metric/F_scene_use/delta_inventory', 'S_full_sizes'],
                           ['O_metric/F_scene_use/delta_inventory/S_full_sizes', 'P_joint_camera_xyz'],
                           ['O_metric/delta_inventory/S_full_sizes/P_joint_camera_xyz', 'G_full']],
          causal_structure_identified=False, probabilities_estimated=False, world_sampling_used=False,
          dependencies_predicted=False, architecture_predicted=False))
    check(root)
    return dict(result, method=KIND)


def check(root):
    suite = flat.check(root); meta = read(root / META)
    if meta.get('kind') != KIND or meta['source_sha256'] != sources():
        raise ValueError('Metric-world source changed; use a new run directory')
    return suite


def run_scene(scene, client):
    out = scene / 'completion'; out.mkdir(exist_ok=True)
    (out / 'calls').mkdir(exist_ok=True); dest = out / 'world_01'; dest.mkdir(exist_ok=True)
    status = dict(status='failed', method=KIND, world_exported=False, proposed=0, new=0,
                  observed_preserved=True, dependencies_predicted=False, architecture_predicted=False,
                  world_sampling_used=False, probabilities_estimated=False, one_world_only=True, stage='prepare')

    def ask(stage, prompt, validator, budget):
        status['stage'] = stage; print(json.dumps(dict(scene=scene.name, stage=stage)), flush=True)
        return base.compact_ask(client, None, prompt, out / 'calls' / (stage + '.txt'), validator, budget)

    try:
        case = base.load_case(scene / 'observation', 'qwen')
        observed = validate_graph(read(case['state'])); status['observed'] = len(observed['objects'])
        packet = contract.metric_context(observed)
        groups = contract.observed_types(observed)
        caption_path = scene / 'observation/qwen/observer2d/grounding.json'
        caption = read(caption_path).get('evidence_description') if caption_path.exists() else None
        packet['observer_caption_unverified'] = caption
        packet['caption_policy'] = ('A fallible prior observation summary, not ground truth. '
            'Do not create observed instances or geometry from this text; metric records below are immutable.')
        write(out / 'observed_metric_context.json', packet); write(out / 'observed_type_counts.json', groups)
        write(out / 'case.json', case)
        context_text = json.dumps(packet, ensure_ascii=False)
        context = ask('scene_context',
            'Infer ONE plausible scene use and coherent surrounding organization from the fixed metric observations. '
            'Return concise scene_use and world_intent text. Distinguish already fulfilled uses from plausible missing contents. '
            'Do not copy the visible inventory as a requested new inventory. The caption is fallible, not a geometric measurement. '
            'No resident history, imagined transient event, quotas, alternative worlds, room shell or object dependency graph.\n'
            'FIXED_METRIC_OBSERVATIONS: ' + context_text, flat.context_answer, 1024)
        write(out / 'scene_context.json', context)
        totals = ask('hidden_inventory',
            'Complete ONE coherent surrounding 360-degree object world. Propose realistic concrete object types and their '
            'TOTAL INSTANCE COUNTS in the completed world, INCLUDING already observed instances. '
            'Return {"object_totals":[{"name":"concrete noun","total_count":integer}]}. '
            'For a type already in OBSERVED_TYPE_COUNTS, use its listed name or unambiguous alias; '
            'a total equal to observed_count creates ZERO new objects. The program subtracts observed_count. '
            'Use a larger total only when a distinct additional instance is warranted in the SAME coherent scene. '
            'Do not copy the photographed set as a second set. Unchanged observed types may be omitted; they will be retained. '
            'A new type has observed_count zero. Every added instance must belong in this one scene, with room-scale furniture '
            'and ordinary belongings where plausible. The whole dataset or an entire house is not this scene. '
            'Use specific nouns rather than catch-all labels such as furniture or misc. Do not enumerate a taxonomy. '
            'No prescribed count, direction quota, hosts, dependency edges, installation or architecture reconstruction.\n'
            'SCENE_USE: ' + json.dumps(context, ensure_ascii=False) + '\nOBSERVED_TYPE_COUNTS: ' + json.dumps(groups) +
            '\nFIXED_METRIC_OBSERVATIONS: ' + context_text,
            lambda value: contract.inventory_answer(value, groups), 4096)
        inventory = totals['inventory']; status['proposed'] = len(inventory)
        write(out / 'inventory_accounting.json', totals); write(out / 'inventory_initial.json', inventory)
        # The category table is a label codec AFTER content selection, never an
        # instruction to instantiate its classes. No unknown-to-misc fallback.
        for obj in inventory:
            reviewed = flat.category_contract(obj['name']); cid = reviewed['dataset_category_id']
            source = 'project_dictionary'
            if cid is None:
                cid = ask('category_' + obj['id'],
                    'Map this fixed concrete noun to one project category. Return category_id, an integer. '
                    'No new objects.\nNAME: ' + obj['name'] + '\nCATEGORY_TABLE: ' + json.dumps(base.vocabulary()['categories']),
                    flat.category_answer, 256)
                source = 'model_classification_unverified'
            obj.update(category_id=cid, category_source=source)
        write(out / 'inventory.json', inventory)
        if not inventory:
            diagnostic = deepcopy(observed)
            diagnostic.update(scope='full', world_state_ready=False, completion_scope='observed_only')
            write(dest / 'G_diagnostic.json', diagnostic)
            status.update(status='observed_only', error='Totals implied no hidden additions; not certified as full completion')
            write(out / 'summary.json', status); return status
        fixed = json.dumps(inventory, ensure_ascii=False)
        condition = ('\nFIXED_METRIC_OBSERVATIONS: ' + context_text + '\nSCENE_USE: ' + json.dumps(context) +
                     '\nFIXED_NEW_OBJECTS: ' + fixed)
        sizes = flat.numeric_stage(ask, out, 'object_sizes',
            'Estimate FULL intrinsic sizes in metres [width,height,depth]. Return objects: [{id,size_m}]. '
            'All given objects coexist. Use ordinary full sizes and observed metric scale; never shrink to satisfy visibility. '
            'No new objects, positions, hosts or architecture.' + condition,
            inventory, flat.geometry.size_answer,
            lambda obj: 'Return only size_m: [width,height,depth] in finite positive metres.\nOBJECT: ' + json.dumps(obj) + condition)
        write(dest / 'sizes.json', sizes)
        pose_condition = condition + '\nFROZEN_FULL_SIZES: ' + json.dumps(sizes) + '\nCAMERA_HFOV_DEG: ' + str(case['hfov'])
        pose_instructions = (
            'Place the fixed new objects JOINTLY into one coherent surrounding layout. '
            'Return objects: [{id,center_local_m:[X,Y,Z],yaw_deg}]. Use the SAME CAMERA coordinates as observed_objects: '
            'origin is the input camera, X right, Y up, Z forward, all in metres. '
            'Y is NOT object height above a floor. A centre below the camera is NEGATIVE Y; inspect the actual observed Ys. '
            'No camera height or floor plane is supplied or required. '
            'Choose actual distinct XYZ placements; do not put every object on the same bearing or duplicate centres. '
            'Consider left, right and rear jointly as needed by this scene; there is no target bearing, uniform distribution or coverage quota. '
            'New instances are outside the original horizontal view sector: for Z>0 require abs(X)>Z*tan(HFOV/2); Z<0 is rear. '
            'Respect the existing metric scale and full sizes when arranging furniture and belongings. '
            'Keep the inventory and full sizes fixed. No dependency graph, hosts, roles, room boundary, walls or alternative worlds.')
        poses = flat.numeric_stage(ask, out, 'object_poses', pose_instructions + pose_condition,
            inventory, lambda value: contract.xyz_answer(value, case['hfov']),
            lambda obj: 'Correct ONLY this object; return center_local_m:[X,Y,Z] and yaw_deg, no id.\nOBJECT: ' +
                json.dumps(obj) + '\n' + pose_instructions + pose_condition)
        write(dest / 'poses.json', poses)
        state, review = flat.make_state(observed, inventory, sizes, poses, case['hfov'], case['image_size'])
        state['completion_model_variant'] = KIND
        write(dest / 'numeric_review.json', review)
        quality = contract.quality_metrics(observed, state); write(dest / 'quality_review.json', quality)
        ready = review['object_geometry_passed']
        write(dest / ('G_full.json' if ready else 'G_diagnostic.json'), state)
        status.update(status='complete_needs_review' if ready else 'diagnostic_only', world_exported=ready,
            new=len(inventory), stage='object_state_export', overlap_candidates=len(review['overlap_candidates']),
            distinct_bearings=quality['distinct_bearings'], duplicate_centre_pairs=len(quality['duplicate_centres']),
            semantics_verified=False, physical_validity_verified=False, observation_inventory_completeness_verified=False)
        if not ready: status['error'] = 'Visibility check failed; unchanged inventory retained for diagnosis'
    except Exception as exc:
        status['error'] = type(exc).__name__ + ': ' + str(exc)
        (out / 'error.txt').write_text(traceback.format_exc())
    write(out / 'summary.json', status)
    return status


def generate(root, backend=None):
    suite = check(root); client = backend; records = []
    for s in suite['scenes']:
        scene = root / 'scenes' / s['id']; summary = scene / 'completion/summary.json'
        if summary.exists(): result = read(summary)
        else:
            if client is None: client = base.GreedyLocalJSON(suite['local_model'])
            result = run_scene(scene, client)
        records.append(dict(scene=s['id'], **result)); print(json.dumps(records[-1]), flush=True)
    check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed', records=records)


def report(root):
    suite = check(root); result = flat.report(root); result['method'] = KIND
    write(root / 'report/results.json', result)
    index = root / 'report/index.html'
    index.write_text(index.read_text().replace('一个功能计划，所有装配共存；', '固定三维观测与场景用途条件下的一份对象补全；'))
    rows = []
    for s in suite['scenes']:
        folder = root / 'scenes' / s['id'] / 'completion'
        summary = read(folder / 'summary.json') if (folder / 'summary.json').exists() else dict(status='not_run')
        detail = read(folder / 'world_01/quality_review.json') if (folder / 'world_01/quality_review.json').exists() else {}
        rows.append('<tr><td>' + escape(s['id']) + '</td><td>' + escape(summary['status']) + '</td><td><pre>' +
                    escape(json.dumps(detail, ensure_ascii=False, indent=2)) + '</pre></td></tr>')
    gallery = 'comparison.html' if (root / 'report/comparison.html').exists() else 'index.html'
    (root / 'report/diagnostics.html').write_text('<!doctype html><meta charset="utf-8"><title>对象补全诊断</title>'
        '<style>body{font:15px system-ui;margin:24px}td{border:1px solid #ddd;padding:12px}pre{white-space:pre-wrap}</style>'
        '<h1>完整三维观测条件下的单世界补全</h1><p><a href="' + gallery + '">查看可视化</a></p>'
        '<p>以下为描述性指标；对象数量、后方数量或方向多样性均不等于语义质量。没有方向配额或自动删物体。</p>'
        '<table><tr><th>场景</th><th>执行状态</th><th>诊断</th></tr>' + ''.join(rows) + '</table>')
    comparison = root / 'report/comparison.html'
    if comparison.exists():
        html = comparison.read_text()
        link = '<p><a href="diagnostics.html">查看对象数量、方向与坐标诊断</a></p>'
        comparison.write_text(html.replace('<h1>', link + '<h1>', 1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'check', 'generate', 'report'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--observations-from', type=Path); parser.add_argument('--compare-to', type=Path)
    args = parser.parse_args(); root = args.root.resolve()
    try:
        if args.action == 'prepare':
            if args.observations_from is None: parser.error('prepare requires --observations-from')
            result = prepare(root, args.observations_from, args.compare_to)
        elif args.action == 'check': check(root); result = dict(status='verified_no_model_calls')
        elif args.action == 'generate': result = generate(root)
        else: result = report(root)
        print(json.dumps({k: v for k, v in result.items() if k != 'records'}), flush=True)
        return int(result['status'] == 'partial_or_failed')
    except (ValueError, FileNotFoundError, FileExistsError) as exc: parser.exit(2, str(exc) + '\n')


if __name__ == '__main__': sys.exit(main())
