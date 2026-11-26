"""RGB and optional metric objects -> one functional surrounding object world."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback

from PIL import Image

from ..common import ROOT, read, write, sha, validate_graph
from . import referenced_world_state as previous
from . import visual_semantic_contracts as contract
from . import metric_world_contracts as metric

base = previous.base
flat = previous.flat
KIND = 'visual_functional_joint_world_explicit_centres_v1'
META = 'visual_semantic_world_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/complete_visual_semantic_world.sh'
DEFAULT_PARENT = ROOT / 'qwen_edit_pano/outputs/referenced_validation10_continued_20261108_222545_8l891j'


def sources():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), Path(contract.__file__).resolve(), SCRIPT)}


def prepare(root, source, compare=None):
    result = previous.prepare(root, source, compare)
    write(root / META, dict(kind=KIND, source_sha256=sources(), worlds_per_scene=1,
        image_conditioning=True, empty_observation_legal=True, observer_rerun=False,
        geometry_review_rounds=1, geometry_review_changes_same_world_only=True,
        dependencies_predicted=False, architecture_predicted=False, object_count_quota=False,
        training_performed=False, API_used=False))
    write(root / 'model_structure.json', dict(kind=KIND,
        inference_edges=[['RGB/O', 'functional_hypothesis_F'], ['RGB/O/F', 'joint_hidden_objects_A'],
                         ['A', 'object_head_category_validation'], ['RGB/O/F/A', 'one_same_world_numeric_review'],
                         ['validated_A/O', 'G_full']],
        empty_observation_legal=True, causal_structure_identified=False, probabilities_estimated=False,
        world_sampling_used=False, dependencies_predicted=False, architecture_predicted=False))
    check(root); return dict(result, method=KIND)


def check(root):
    suite = previous.check(root); meta = read(root / META)
    if meta['kind'] != KIND or meta['source_sha256'] != sources():
        raise ValueError('Visual-semantic source changed; use a new run directory')
    return suite


def recover(record, hfov, ask, condition):
    for attempt in range(2):
        missing = [k for k in contract.FIELDS if k not in record['accepted']]
        if not missing: break
        try:
            value = ask('fields_' + record['id'] + '_' + str(attempt),
                'Correct ONLY requested numeric fields of this same fixed object. Return those fields directly. '
                'Accepted fields and identity stay unchanged. ' + contract.EXPLANATION +
                '\nFIXED_TARGET: ' + json.dumps(dict(id=record['id'], name=record['name'])) +
                '\nREQUESTED_FIELDS: ' + json.dumps(missing) + '\nACCEPTED_READ_ONLY: ' + json.dumps(record['accepted']) +
                '\nERRORS: ' + json.dumps(record['field_errors']) + condition,
                lambda v: previous.contract.extract_target(v, record['id'], missing), 1024, attempts=1)
            accepted, errors = contract.collect(value, hfov, missing)
            record['accepted'].update(accepted); record['field_errors'] = errors
        except (ValueError, KeyError, TypeError) as exc:
            record.setdefault('field_repair_errors', []).append(str(exc))
    record['accepted'], record['field_errors'] = contract.collect(record['accepted'], hfov)


def run_scene(scene, client):
    out = scene / 'completion'; out.mkdir(exist_ok=True)
    (out / 'calls').mkdir(exist_ok=True); dest = out / 'world_01'; dest.mkdir(exist_ok=True)
    status = dict(status='failed', method=KIND, world_exported=False, proposed=0, new=0, excluded=0,
        unresolved=0, observed_preserved=True, one_world_only=True, world_sampling_used=False,
        probabilities_estimated=False, architecture_predicted=False, dependencies_predicted=False,
        semantics_verified=False, physical_validity_verified=False, stage='prepare')
    try:
        case = base.load_case(scene / 'observation', 'qwen')
        observed = validate_graph(read(case['state'])); hfov = case['hfov']
        status.update(observed=len(observed['objects']), empty_observation_legal=True,
            input_mode='RGB_plus_metric_objects' if observed['objects'] else 'RGB_semantics_without_metric_instances')
        with Image.open(scene / 'observation/input.png') as source: image = source.convert('RGB').copy()

        def ask(stage, prompt, validator, budget, attempts=2, visual=True):
            status['stage'] = stage; print(json.dumps(dict(scene=scene.name, stage=stage)), flush=True)
            return base.compact_ask(client, image if visual else None, prompt, out / 'calls' / (stage + '.txt'),
                                    validator, budget, attempts=attempts)

        packet = metric.metric_context(observed)
        caption_path = scene / 'observation/qwen/observer2d/grounding.json'
        packet.update(scope='Fixed LOCAL subset, not the full inventory.',
            fallible_observer_caption=read(caption_path).get('evidence_description') if caption_path.exists() else None,
            empty_inventory_policy='Legal input. Use RGB scene semantics; do not manufacture observed objects or metric evidence.',
            caption_policy='RGB is available directly. Caption is fallible context, never a measured object or coordinate.')
        write(out / 'case.json', case); write(out / 'observed_metric_context.json', packet)
        refs = previous.contract.reference_bank(observed)
        write(out / 'observed_Y_references.json', refs)
        obs_text = json.dumps(packet, ensure_ascii=False)
        context = ask('scene_context',
            'Inspect the attached LOCAL RGB and immutable observed state. Infer ONE plausible surrounding functional organization. '
            'Return concise scene_use and unseen_organization text. Sparse or empty metric objects are legal, e.g. a view mostly '
            'of surfaces or circulation; infer a plausible use from visual cues without requiring furniture detections. '
            'A doorway or corridor can leave the surrounding function ambiguous: choose one compatible hypothesis, not a fact. '
            'unseen_organization must describe a coherent continuation beyond the image, rather than just relisting visible items. '
            'Do not infer resident history, multiple worlds, minimum object count, forced rear coverage, support graph or room shell. '
            'Walls or doorway cues in RGB may inform use but do not output architectural geometry. '
            'Do not insert image-visible missed objects into the frozen O.\nFIXED_LOCAL_OBSERVATIONS: ' + obs_text,
            previous.contract.context_answer, 1024)
        write(out / 'scene_context.json', context)
        condition = ('\nFUNCTIONAL_HYPOTHESIS: ' + json.dumps(context, ensure_ascii=False) +
            '\nFIXED_LOCAL_OBSERVATIONS_READ_ONLY: ' + obs_text + '\nORIGINAL_HFOV_DEG: ' + str(hfov) +
            '\nOPTIONAL_OBSERVED_Y_NUMBERS: ' + json.dumps(refs, ensure_ascii=False))
        records = ask('joint_hidden_objects',
            'Generate ONE plausible surrounding object-world from the attached local RGB, functional hypothesis and fixed O. '
            'Return {"new_objects":[{name,size_m,azimuth_deg,distance_m,center_y_m,yaw_deg}]}. '
            'Each row is a distinct ADDITIONAL hidden instance and all rows coexist in one layout. '
            'Include warranted furniture and belongings jointly, without a preset list, count or directional quota. '
            'An empty O does not imply an empty world; RGB still provides semantic evidence. '
            'Objects visibly present but missing from O must not be relocated outside the view as hidden additions; '
            'further instances of that type may be independently hypothesized when coherent. '
            'Use concrete names whose physical object bodies can map to the provided table; do not list surfaces or duplicate parts. '
            'Coordinate full sizes, centre distances and Y levels for the whole set; distinct objects need distinct usable placements. '
            + contract.EXPLANATION + condition + '\nOBJECT_TABLE: ' + json.dumps(base.vocabulary()['categories']),
            lambda v: contract.proposal(v, hfov), 8192)
        status['proposed'] = len(records)
        write(out / 'joint_proposal_capture.json', records)
        write(out / 'inventory_initial.json', [dict(id=r['id'], name=r['name']) for r in records])
        ready = []; eligible = []
        for record in records:
            oid = record['id']; decision = record['eligibility']
            try:
                if decision['status'] == 'needs_name':
                    record['name'] = ask('name_' + oid,
                        'Return name for this same fixed physical instance, or null if not identifiable. No replacement objects. '
                        '\nRAW_TARGET: ' + json.dumps(record['raw']) + condition, previous.contract.name_answer, 256)
                    decision = contract.label_review(record['name']); record['eligibility'] = decision
                if decision['status'] == 'excluded': record['outcome'] = 'excluded'; continue
                if decision['status'] == 'needs_name': record['outcome'] = 'unresolved'; continue
                if decision['status'] == 'needs_category':
                    cid = ask('category_' + oid,
                        'Classify the PHYSICAL OBJECT BODY denoted by this full name into the project table. '
                        'Return category_id, an allowed integer or null if no defensible mapping. Classify the noun body, '
                        'not its material, contents, owner or purpose modifier. No unrelated replacement or default misc. '
                        '\nNAME: ' + record['name'] + '\nOBJECT_TABLE: ' + json.dumps(base.vocabulary()['categories']),
                        previous.contract.category_answer, 256, visual=False)
                    decision.update(category_id=cid, category_source='model_body_classification_unverified',
                                    status='mapped' if cid is not None else 'excluded')
                    if cid is None: record['outcome'] = 'excluded'; continue
                obj = dict(id=oid, name=record['name'], category_id=decision['category_id'], category_source=decision['category_source'])
                eligible.append(obj); recover(record, hfov, ask, condition)
                if record['field_errors']: record['outcome'] = 'unresolved'; continue
                contract.realize(record['accepted'], hfov)
                record['outcome'] = 'ready'; ready.append(record)
            except (ValueError, KeyError, TypeError) as exc:
                record.update(outcome='unresolved', error=type(exc).__name__ + ': ' + str(exc))
            finally: write(out / 'proposal_audit.json', records)
        # One bounded semantic/numeric pass edits this same fixed inventory.
        # It is neither a second candidate world nor a license to delete objects.
        review_audit = dict(status='not_needed', changes=[], errors=[], inventory_changed=False)
        if ready:
            layout = []
            for record in ready:
                actual, _, audit = contract.realize(record['accepted'], hfov)
                layout.append(dict(id=record['id'], name=record['name'], requested=record['accepted'],
                                   actual_center_local_m=actual['center'], actual_size_aabb_m=actual['size_aabb'],
                                   visibility_conversion=audit))
            try:
                raw_review = ask('same_world_numeric_review',
                    'Review the ONE EXISTING layout, using attached RGB, O and F. Return {"updates":[{id, changed numeric fields}]}. '
                    'An empty updates list is legal. Keep every identity, name and category fixed; no extra or deleted objects, '
                    'no substitute or alternative world. Revise only genuinely implausible dimensions, centre distances/Y or yaw. '
                    'Check full object dimensions, semantic height compatibility, accidental identical placements and camera-relative '
                    'distance assumptions. Do not treat ordinary AABB overlap as proof of collision, or impose shared levels where '
                    'the scene does not warrant them. Do not force varied Y or fill directions. If O is empty, use plausible '
                    'metric assumptions from RGB; never call them measurements. ' + contract.EXPLANATION + condition +
                    '\nCURRENT_FIXED_LAYOUT: ' + json.dumps(layout, ensure_ascii=False) +
                    '\nEXACT_DUPLICATE_BODIES: ' + json.dumps(contract.duplicate_bodies(ready, hfov)),
                    contract.review_answer, 4096, attempts=1)
                review_audit = dict(status='reviewed', **contract.apply_review(raw_review, ready, hfov))
            except (ValueError, KeyError, TypeError) as exc:
                review_audit.update(status='review_unavailable_original_valid_fields_retained', error=str(exc))
        write(dest / 'same_world_numeric_review.json', review_audit)
        write(out / 'proposal_audit.json', records)
        write(out / 'inventory.json', eligible)
        ids = {r['id'] for r in ready}; inventory = [o for o in eligible if o['id'] in ids]
        write(out / 'inventory_ready.json', inventory)
        sizes = {}; poses = {}; audits = {}; xyz = {}
        for record in ready:
            oid = record['id']; actual, poses[oid], audits[oid] = contract.realize(record['accepted'], hfov)
            sizes[oid] = dict(size_m=actual['intrinsic_size']); xyz[oid] = actual['center']
        write(dest / 'joint_object_attributes.json', {r['id']: r['accepted'] for r in records})
        write(dest / 'sizes.json', sizes); write(dest / 'poses.json', poses)
        write(dest / 'coordinate_conversion.json', audits)
        unresolved = [r['id'] for r in records if r.get('outcome') == 'unresolved']
        excluded = [r['id'] for r in records if r.get('outcome') == 'excluded']
        duplicates = contract.duplicate_bodies(ready, hfov)
        status.update(new=len(inventory), excluded=len(excluded), unresolved=len(unresolved),
            unresolved_ids=unresolved, excluded_ids=excluded, duplicate_body_pairs=duplicates,
            numeric_review_status=review_audit['status'], numeric_review_changes=len(review_audit['changes']), stage='object_state_export')
        if inventory:
            state, review = flat.make_state(observed, inventory, sizes, poses, hfov, case['image_size'])
            for obj in state['objects'][len(observed['objects']):]:
                if max(abs(a - b) for a, b in zip(obj['center_local_m']['value'], xyz[obj['track_id']])) > 1e-7:
                    raise ValueError('Coordinate conversion changed during export')
            complete = review['object_geometry_passed'] and not unresolved and not duplicates
            state.update(completion_model_variant=KIND, world_state_ready=bool(complete),
                empty_observation_legal=True, input_mode=status['input_mode'],
                metric_hidden_geometry_measured=False, unresolved_proposal_count=len(unresolved),
                excluded_proposal_count=len(excluded), duplicate_body_pairs=duplicates)
            if not complete: state['completion_scope'] = 'one_world_diagnostic_with_unresolved_numeric_or_identity_issues'
            write(dest / 'numeric_review.json', dict(review, duplicate_body_pairs=duplicates))
            write(dest / 'quality_review.json', metric.quality_metrics(observed, state))
            write(dest / ('G_full.json' if complete else 'G_diagnostic.json'), state)
            status.update(status='complete_needs_review' if complete else 'diagnostic_only', world_exported=bool(complete),
                          overlap_candidates=len(review['overlap_candidates']))
        else:
            state = deepcopy(observed); state.update(scope='full', world_state_ready=False, completion_scope='observed_only')
            write(dest / 'G_diagnostic.json', state)
            status.update(status='diagnostic_only' if unresolved else 'observed_only')
        if not status['world_exported']:
            status['error'] = 'One proposal retained for diagnosis; no resolved additions, or unresolved attributes/duplicate bodies/visibility'
    except Exception as exc:
        status['error'] = type(exc).__name__ + ': ' + str(exc)
        (out / 'error.txt').write_text(traceback.format_exc())
    write(out / 'summary.json', status); return status


def generate(root, backend=None):
    suite = check(root); client = backend; records = []
    for item in suite['scenes']:
        scene = root / 'scenes' / item['id']; summary = scene / 'completion/summary.json'
        if summary.exists(): result = read(summary)
        else:
            if client is None: client = base.GreedyLocalJSON(suite['local_model'])
            result = run_scene(scene, client)
        records.append(dict(scene=item['id'], **result)); print(json.dumps(records[-1]), flush=True)
    check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed', records=records)


def report(root):
    suite = check(root); result = flat.report(root); result['method'] = KIND
    result['empty_observation_inputs'] = sum(r['input_observed'] == 0 for r in result['records'])
    result['retained_new_including_diagnostics'] = sum(r.get('new', 0) for r in result['records'])
    write(root / 'report/results.json', result)
    for page in (root / 'report/index.html', root / 'report/comparison.html'):
        if page.exists():
            html = page.read_text()
            html = html.replace('一个功能计划，所有装配共存；', '一个功能假设指导同一份对象布局；')
            html = html.replace('蓝色观测、橙色合法类别新增、红色未映射观测。', '蓝色为冻结观测、橙色为表内类别新增。')
            page.write_text(html.replace('<h1>', '<p>本版直接查看局部 RGB；空观测合法。只生成一个世界，进行一次原库存数值复核。'
                '蓝色为冻结观测、橙色为表内新增；颜色不代表映射正确或真实存在。左图为旧版，右图为本版。'
                '当前输入数：' + str(len(suite['scenes'])) + '。若复用默认九图子集，原十图另有一张观测接口失败；'
                '子集导出率不代表原十图端到端成功率。</p><h1>', 1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'check', 'generate', 'report'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--observations-from', type=Path, default=DEFAULT_PARENT / 'eligible_observations')
    p.add_argument('--compare-to', type=Path, default=DEFAULT_PARENT / 'worlds')
    a = p.parse_args(); root = a.root.resolve()
    try:
        if a.action == 'prepare': result = prepare(root, a.observations_from, a.compare_to)
        elif a.action == 'check': check(root); result = dict(status='verified_no_model_calls')
        elif a.action == 'generate': result = generate(root)
        else: result = report(root)
        print(json.dumps({k: v for k, v in result.items() if k != 'records'}), flush=True)
        return int(result['status'] == 'partial_or_failed')
    except (ValueError, FileNotFoundError, FileExistsError) as exc: p.exit(2, str(exc) + '\n')


if __name__ == '__main__': sys.exit(main())
