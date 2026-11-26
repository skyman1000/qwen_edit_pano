"""Fixed local metric observations -> one jointly proposed surrounding world.

One functional hypothesis conditions a joint object/geometry proposal. No total
inventory reconstruction, alternative worlds, supports, walls or training.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

from ..common import ROOT, read, write, sha, validate_graph
from . import metric_world_state as previous
from . import view_space_objects as geometry

flat = previous.flat
base = previous.base
KIND = 'functional_joint_surrounding_object_state_v1'
META = 'surrounding_world_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/complete_surrounding_world.sh'


def sources():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), Path(geometry.__file__).resolve(), SCRIPT)}


def prepare(root, source, compare=None):
    result = previous.prepare(root, source, compare)
    write(root / META, dict(kind=KIND, source_sha256=sources(), worlds_per_scene=1,
          input_mode='fixed_metric_observation_and_fallible_frozen_caption',
          proposal='joint_new_object_names_full_sizes_and_view_space_positions',
          architecture_predicted=False, dependencies_predicted=False, object_count_quota=False))
    write(root / 'model_structure.json', dict(kind=KIND,
          inference_edges=[['fixed_local_observation_O', 'functional_surrounding_hypothesis_F'],
                           ['O/F', 'joint_additional_objects_and_geometry_A'],
                           ['A', 'dataset_labels_and_camera_XYZ'], ['O/A', 'one_full_object_state']],
          causal_structure_identified=False, probabilities_estimated=False, training_performed=False,
          world_sampling_used=False, architecture_predicted=False, dependencies_predicted=False))
    check(root); return dict(result, method=KIND)


def check(root):
    suite = previous.check(root); meta = read(root / META)
    if meta.get('kind') != KIND or meta['source_sha256'] != sources():
        raise ValueError('Surrounding-world source changed; use a new directory')
    return suite


def run_scene(scene, client):
    out = scene / 'completion'; out.mkdir(exist_ok=True)
    (out / 'calls').mkdir(exist_ok=True); dest = out / 'world_01'; dest.mkdir(exist_ok=True)
    status = dict(status='failed', method=KIND, world_exported=False, observed_preserved=True,
        proposed=0, new=0, one_world_only=True, world_sampling_used=False, probabilities_estimated=False,
        architecture_predicted=False, dependencies_predicted=False, stage='prepare')

    def ask(stage, prompt, validator, budget):
        status['stage'] = stage; print(json.dumps(dict(scene=scene.name, stage=stage)), flush=True)
        return base.compact_ask(client, None, prompt, out / 'calls' / (stage + '.txt'), validator, budget)

    try:
        case = base.load_case(scene / 'observation', 'qwen')
        observed = validate_graph(read(case['state'])); status['observed'] = len(observed['objects'])
        packet = previous.contract.metric_context(observed)
        packet['scope'] = 'This is a LOCAL observed subset, not an inventory of the complete surrounding world.'
        caption_path = scene / 'observation/qwen/observer2d/grounding.json'
        packet['fallible_observer_caption'] = read(caption_path).get('evidence_description') if caption_path.exists() else None
        packet['caption_policy'] = 'May help identify scene use; never create measured objects or coordinates from the caption.'
        write(out / 'observed_metric_context.json', packet); write(out / 'case.json', case)
        obs_text = json.dumps(packet, ensure_ascii=False)
        context = ask('scene_context',
            'Infer ONE plausible functional organization of the surrounding indoor space, conditional on this LOCAL observation. '
            'Return scene_use and world_intent as concise text. scene_use describes intended uses, not an ongoing human action. '
            'world_intent describes a coherent plausible continuation OUTSIDE the photographed portion, not a description of visible objects alone. '
            'Functional completeness of the photographed arrangement does not prove that the unobserved space is empty. '
            'Infer a plausible scenario, not verified truth; no resident history, invented person, object-count quota, dependency graph, '
            'floor, walls, room boundary or alternative worlds.\nFIXED_LOCAL_OBSERVATIONS: ' + obs_text,
            flat.context_answer, 1024)
        write(out / 'scene_context.json', context)
        condition = '\nFUNCTIONAL_SURROUNDING_HYPOTHESIS: ' + json.dumps(context, ensure_ascii=False) + \
                    '\nFIXED_LOCAL_OBSERVATIONS_READ_ONLY: ' + obs_text + '\nORIGINAL_CAMERA_HFOV_DEG: ' + str(case['hfov'])
        proposal = ask('joint_hidden_objects',
            'Generate ONE plausible surrounding-world completion conditional on the functional hypothesis and fixed local observations. '
            'Return {"new_objects":[{name,size_m,view_side,along_m,clearance_m,center_y_m,yaw_deg}]}. '
            'Each row is ONE ADDITIONAL hidden instance, not a total count or a copy of an observed instance. '
            'Choose concrete object types and their layout JOINTLY so the proposed objects make sense in the unseen surrounding space. '
            'Do not first pick accessories intended for the photographed bed/table/sofa and then relocate them arbitrarily outside the view. '
            'The visible collection is not a catalog to duplicate. Further instances of a visible type remain allowed when they are distinct '
            'hidden objects in this coherent layout. Consider furniture, storage, decor and everyday belongings as warranted, without '
            'a preset list or number. All records coexist in one world. Do not fill every side just to get coverage. '
            'Use concrete nouns instead of catch-all dataset labels or duplicate parts of one object. '
            'No host, support, role, dependency, installation or architecture fields. '
            + geometry.EXPLANATION + condition, geometry.proposal, 8192)
        inventory = proposal['inventory']; values = proposal['accepted']; status['proposed'] = len(inventory)
        write(out / 'joint_proposal_capture.json', proposal); write(out / 'inventory_initial.json', inventory)
        if not inventory:
            diagnostic = deepcopy(observed)
            diagnostic.update(scope='full', world_state_ready=False, completion_scope='observed_only')
            write(dest / 'G_diagnostic.json', diagnostic)
            status.update(status='observed_only', error='No hidden instances proposed; surrounding completion not established')
            write(out / 'summary.json', status); return status
        for obj in inventory:
            oid = obj['id']
            if oid not in values:
                # One target and one schema. No contradictory batch schema or
                # unrelated accepted/proposed object instructions in this call.
                prompt = ('Correct only the numeric/placement attributes of this fixed new object. '
                    'Return one JSON object with size_m,view_side,along_m,clearance_m,center_y_m,yaw_deg. '
                    'Do not return an objects array or change its name. ' + geometry.EXPLANATION +
                    '\nFIXED_TARGET: ' + json.dumps(obj) + '\nINVALID_RAW_RECORD: ' +
                    json.dumps(proposal['raw_records'][int(oid.split('_')[1])]) +
                    '\nERROR: ' + proposal['errors'][oid] + condition)
                values[oid] = ask('joint_object_' + oid, prompt,
                    lambda value, oid=oid: geometry.unwrap(value, oid, geometry.attributes), 1024)
                write(out / 'joint_proposal_capture.json', dict(proposal, accepted=values))
        write(dest / 'joint_object_attributes.json', values)
        sizes = {}; poses = {}; xyz = {}; coordinate_audit = {}
        for obj in inventory:
            oid = obj['id']; reviewed = flat.category_contract(obj['name'])
            cid = reviewed['dataset_category_id']; source = 'project_dictionary'
            if cid is None:
                cid = ask('category_' + oid,
                    'Classify ONLY this fixed concrete object into the project category table. Return category_id, one integer. '
                    'Do not add objects or attributes.\nNAME: ' + obj['name'] + '\nCATEGORY_TABLE: ' +
                    json.dumps(base.vocabulary()['categories']), flat.category_answer, 256)
                source = 'model_classification_unverified'
            obj.update(category_id=cid, category_source=source)
            realized, pose, audit = geometry.realize(values[oid], case['hfov'])
            sizes[oid] = dict(size_m=realized['intrinsic_size']); poses[oid] = pose
            xyz[oid] = dict(center_local_m=realized['center'], size_aabb_local_m=realized['size_aabb'], yaw_deg=realized['yaw_deg'])
            coordinate_audit[oid] = audit
        write(out / 'inventory.json', inventory)
        write(dest / 'sizes.json', sizes); write(dest / 'poses.json', poses)
        write(dest / 'requested_xyz.json', xyz); write(dest / 'coordinate_conversion.json', coordinate_audit)
        state, review = flat.make_state(observed, inventory, sizes, poses, case['hfov'], case['image_size'])
        for obj in state['objects'][len(observed['objects']):]:
            expected = xyz[obj['track_id']]['center_local_m']
            if max(abs(a - b) for a, b in zip(obj['center_local_m']['value'], expected)) > 1e-7:
                raise ValueError('Unexpected change after view-space coordinate conversion')
        state['completion_model_variant'] = KIND
        write(dest / 'numeric_review.json', review)
        quality = previous.contract.quality_metrics(observed, state); write(dest / 'quality_review.json', quality)
        ready = review['object_geometry_passed']
        write(dest / ('G_full.json' if ready else 'G_diagnostic.json'), state)
        status.update(status='complete_needs_review' if ready else 'diagnostic_only', world_exported=ready,
            new=len(inventory), stage='object_state_export', overlap_candidates=len(review['overlap_candidates']),
            distinct_bearings=quality['distinct_bearings'], duplicate_centre_pairs=len(quality['duplicate_centres']),
            semantics_verified=False, physical_validity_verified=False, observation_inventory_completeness_verified=False)
        if not ready: status['error'] = 'Object view/geometry check failed; fixed proposal retained for review'
    except Exception as exc:
        status['error'] = type(exc).__name__ + ': ' + str(exc)
        (out / 'error.txt').write_text(traceback.format_exc())
    write(out / 'summary.json', status); return status


def generate(root, backend=None):
    suite = check(root); client = backend; records = []
    for s in suite['scenes']:
        scene = root / 'scenes' / s['id']; p = scene / 'completion/summary.json'
        if p.exists(): result = read(p)
        else:
            if client is None: client = base.GreedyLocalJSON(suite['local_model'])
            result = run_scene(scene, client)
        records.append(dict(scene=s['id'], **result)); print(json.dumps(records[-1]), flush=True)
    check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed', records=records)


def report(root):
    check(root); result = previous.report(root); result['method'] = KIND
    write(root / 'report/results.json', result)
    page = root / 'report/comparison.html'
    if page.exists():
        html = page.read_text(); note = ('<p>before 是上一轮真实结果；observed_only 仅有观测，failed 未导出完整世界。'
            'after 为本轮结果；执行成功只说明状态与相机几何通过，仍需检查语义与空间合理性。</p>')
        page.write_text(html.replace('<h1>', note + '<h1>', 1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'check', 'generate', 'report'))
    p.add_argument('--root', type=Path, required=True); p.add_argument('--observations-from', type=Path); p.add_argument('--compare-to', type=Path)
    a = p.parse_args(); root = a.root.resolve()
    try:
        if a.action == 'prepare':
            if a.observations_from is None: p.error('prepare requires --observations-from')
            result = prepare(root, a.observations_from, a.compare_to)
        elif a.action == 'check': check(root); result = dict(status='verified_no_model_calls')
        elif a.action == 'generate': result = generate(root)
        else: result = report(root)
        print(json.dumps({k: v for k, v in result.items() if k != 'records'}), flush=True)
        return int(result['status'] == 'partial_or_failed')
    except (ValueError, FileNotFoundError, FileExistsError) as exc: p.exit(2, str(exc) + '\n')


if __name__ == '__main__': sys.exit(main())
