"""One functional world with compound labels and executable optional coordinate expressions."""
import argparse
from collections import Counter
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import sys
import traceback

from ..common import ROOT, read, write, sha, validate_graph
from . import semantic_level_world as previous
from . import metric_world_contracts as metric
from . import visual_semantic_contracts as labels
from PIL import Image
from . import placement_program_contracts as contract

flat = previous.flat
base = previous.base
KIND = 'functional_world_compound_nouns_coordinate_program_v1'
META = 'placement_program_world_run.json'
SCRIPT = ROOT / 'qwen_edit_pano/scripts/complete_placement_program_world.sh'


def sources():
    return {str(p): sha(p) for p in (Path(__file__).resolve(), Path(contract.__file__).resolve(), Path(labels.__file__).resolve(), SCRIPT)}


def prepare(root, source, compare=None):
    result = previous.prepare(root, source, compare)
    write(root / META, dict(kind=KIND, source_sha256=sources(), worlds_per_scene=1,
          label_validation='longest_exact_intrinsic_noun_phrase_before_locative_tail', RGB_stage='scene_context_only', empty_observation_legal=True, duplicate_refinement_rounds=1, vertical_coordinates='component_atomic_point_expressions_compiled_to_observed_offsets',
          dependencies_predicted=False, architecture_predicted=False, object_count_quota=False,
          coordinate_reference_edges='optional_numeric_expressions_not_a_required_support_graph'))
    write(root / 'model_structure.json', dict(kind=KIND,
          inference_edges=[['RGB/O', 'functional_scene_use_and_unseen_organization_F'],
                           ['O/F/observed_Y_numbers', 'joint_additional_objects_A'],
                           ['A', 'per_instance_dataset_label_decisions'],
                           ['A/O/F', 'optional_coordinate_program_P'], ['P/A/O', 'deterministic_component_evaluation_and_XYZ_calculation'], ['O/valid_A', 'G_full']],
          causal_structure_identified=False, probabilities_estimated=False, world_sampling_used=False,
          dependencies_predicted=False, architecture_predicted=False, training_performed=False))
    check(root); return dict(result, method=KIND)


def check(root):
    suite = previous.check(root); meta = read(root / META)
    if meta.get('kind') != KIND or meta['source_sha256'] != sources():
        raise ValueError('Placement-program world source changed; use a new directory')
    return suite


def recover_fields(record, bank, ask, condition):
    """At most two focused corrections; every already valid field is immutable."""
    for attempt in range(2):
        missing = [k for k in contract.FIELDS if k not in record['accepted']]
        if not missing: break
        stage = 'fields_' + record['id'] + '_' + str(attempt)
        prompt = ('Correct ONLY the requested fields of this one fixed new object. Return these fields in one JSON object; '
            'no batch array and no new objects. Fields not requested are read-only and will not be replaced. '
            + contract.EXPLANATION + '\nFIXED_TARGET: ' + json.dumps(dict(id=record['id'], name=record['name'])) +
            '\nREQUESTED_FIELDS: ' + json.dumps(missing) + '\nACCEPTED_FIELDS_READ_ONLY: ' + json.dumps(record['accepted']) +
            '\nRAW_TARGET: ' + json.dumps(record['raw']) + '\nFIELD_ERRORS: ' + json.dumps(record['field_errors']) + condition)
        try:
            response = ask(stage, prompt, lambda v: contract.extract_target(v, record['id'], missing), 1024, attempts=1)
            accepted, errors = contract.collect_fields(response, bank, missing)
            record['accepted'].update(accepted)
            record['field_errors'] = errors
            record.setdefault('corrections', []).append(dict(stage=stage, requested=missing, accepted=list(accepted), errors=errors))
        except (ValueError, KeyError, TypeError) as exc:
            record.setdefault('corrections', []).append(dict(stage=stage, requested=missing, error=str(exc)))
    record['accepted'], record['field_errors'] = contract.collect_fields(record['accepted'], bank)


def run_scene(scene, client):
    out = scene / 'completion'; out.mkdir(exist_ok=True)
    (out / 'calls').mkdir(exist_ok=True); dest = out / 'world_01'; dest.mkdir(exist_ok=True)
    status = dict(status='failed', method=KIND, world_exported=False, proposed=0, new=0, excluded=0, unresolved=0,
        observed_preserved=True, one_world_only=True, world_sampling_used=False, probabilities_estimated=False,
        architecture_predicted=False, dependencies_predicted=False, stage='prepare')

    def ask(stage, prompt, validator, budget, attempts=2):
        status['stage'] = stage; print(json.dumps(dict(scene=scene.name, stage=stage)), flush=True)
        image = None
        if stage == 'scene_context':
            with Image.open(scene / 'observation/input.png') as rgb: image = rgb.convert('RGB').copy()
            prompt = ('Use the attached RGB ONLY to infer intended scene use and one compatible unseen surrounding organization. '
                'Empty measured object inventory is legal. Distinguish visible evidence from a hypothesis about the unseen space. '
                'Do not make a photographed object list the hidden inventory. No resident history or metric geometry. ' + prompt)
        return base.compact_ask(client, image, prompt, out / 'calls' / (stage + '.txt'), validator, budget, attempts=attempts)

    try:
        case = base.load_case(scene / 'observation', 'qwen'); observed = validate_graph(read(case['state']))
        status['observed'] = len(observed['objects']); bank = contract.reference_bank(observed)
        status.update(empty_observation_legal=True, image_conditioning='functional_context_only')
        packet = metric.metric_context(observed)
        packet['scope'] = 'Fixed LOCAL subset, not the complete surrounding inventory.'
        caption_path = scene / 'observation/qwen/observer2d/grounding.json'
        packet['fallible_observer_caption'] = read(caption_path).get('evidence_description') if caption_path.exists() else None
        packet['caption_policy'] = 'Use only as fallible semantic context, not extra measured objects or geometry.'
        write(out / 'observed_metric_context.json', packet); write(out / 'observed_Y_references.json', bank)
        write(out / 'case.json', case); obs_text = json.dumps(packet, ensure_ascii=False)
        context = ask('scene_context',
            'Infer ONE plausible functional organization of the surrounding space from these fixed LOCAL observations. '
            'Return concise scene_use and unseen_organization text. scene_use describes intended uses. '
            'unseen_organization describes a plausible arrangement of functions and contents OUTSIDE the photographed portion. '
            'Describe space, not a prediction of what a person will do next, resident history, or a copy of the visible inventory. '
            'No alternative worlds, object-count quotas, dependency graphs, floor model, walls or room shell. '
            'The hidden layout is a hypothesis, not recovered truth.\nFIXED_LOCAL_OBSERVATIONS: ' + obs_text,
            contract.context_answer, 1024)
        write(out / 'scene_context.json', context)
        condition = ('\nFUNCTIONAL_SURROUNDING_HYPOTHESIS: ' + json.dumps(context, ensure_ascii=False) +
            '\nFIXED_LOCAL_OBSERVATIONS_READ_ONLY: ' + obs_text + '\nOBSERVED_Y_REFERENCES: ' + json.dumps(bank, ensure_ascii=False) +
            '\nORIGINAL_CAMERA_HFOV_DEG: ' + str(case['hfov']))
        proposal = ask('joint_hidden_objects',
            'Generate ONE plausible surrounding object-world completion from the functional hypothesis and immutable observations. '
            'Return {"new_objects":[{name,size_m,view_side,along_m,clearance_m,yaw_deg,vertical_ref_id,reference_y_point,target_y_point,vertical_offset_m}]}. '
            'Each record is one ADDITIONAL instance; all records coexist. Choose types and layout jointly for the unseen surrounding space. '
            'Do not duplicate photographed instances or first choose props for photographed furniture and arbitrarily relocate them. '
            'Distinct hidden instances of an observed type are allowed. Include ordinary furniture and belongings when warranted, '
            'without a prescribed list, minimum count or coverage quota. Use concrete nouns, not catch-all labels or duplicate parts. '
            'The vertical reference is only a measured coordinate at another location; it is not a required support or object dependency. '
            'No host, installation, dependency, architecture or room-boundary output. '
            + contract.EXPLANATION + condition, lambda v: contract.proposal(v, bank), 8192)
        records = proposal['records']; status['proposed'] = len(records)
        write(out / 'joint_proposal_capture.json', proposal)
        write(out / 'inventory_initial.json', [dict(id=r['id'], name=r['name']) for r in records])
        ready = []; eligible = []; sizes = {}; poses = {}; xyz = {}; audits = {}
        for record in records:
            oid = record['id']; decision = record['eligibility']
            try:
                if decision['status'] == 'needs_name':
                    name = ask('name_' + oid,
                        'Identify the concrete noun for ONLY this SAME proposed instance. Return name, or null if not identifiable. '
                        'Do not replace it with an unrelated allowed object.\nTARGET: ' + json.dumps(dict(id=oid, raw=record['raw'])) + condition,
                        contract.name_answer, 256)
                    record['name'] = name; decision = contract.name_review(name); record['eligibility'] = decision
                if decision['status'] == 'excluded':
                    record['outcome'] = 'excluded'; continue
                if decision['status'] == 'needs_name':
                    record.update(outcome='unresolved', error=decision['reason']); continue
                cid = decision['category_id']; source = decision['category_source']
                if decision['status'] == 'needs_category':
                    mapped = ask('category_' + oid,
                        'Classify the WHOLE INTRINSIC NOUN PHRASE below as one physical entity. '
                        'Return category_id (allowed integer or null), and entity_kind '
                        '(physical_object, spatial_region, uncertain). A physical fixture or furniture is an object; '
                        'a whole room/zone/path is a spatial region and must have category_id=null. '
                        'Preserve compound meaning; do not classify only the last word or location/contents. '
                        'For an uncertain physical object, use a defensible table class or null; no default misc. '
                        '\nINTRINSIC_NOUN_PHRASE: ' + decision['classification_name'] +
                        '\nNOUN_CORE: ' + decision['noun_core'] +
                        '\nCATEGORY_TABLE: ' + json.dumps(base.vocabulary()['categories']), contract.category_answer, 384)
                    cid = mapped['category_id']; source = 'physical_noun_model_classification_unverified'
                    decision.update(category_id=cid, category_source=source, entity_kind=mapped['entity_kind'],
                                    scope_reported=mapped['scope_reported'])
                    if cid is None:
                        decision.update(status='excluded', reason='spatial_region' if mapped['entity_kind']=='spatial_region' else 'model_declined_mapping')
                        record['outcome'] = 'excluded'; continue
                    decision['status'] = 'mapped'
                obj = dict(id=oid, name=record['name'], category_id=cid, category_source=source, object_noun=decision.get('classification_name', record['name']))
                eligible.append(obj)
                recover_fields(record, bank, ask, condition)
                if record['field_errors']:
                    record.update(outcome='unresolved', error='Unresolved numeric fields'); continue
                realized, pose, audit = contract.realize(record['accepted'], bank, case['hfov'])
                ready.append(obj); sizes[oid] = dict(size_m=realized['intrinsic_size']); poses[oid] = pose
                xyz[oid] = dict(center_local_m=realized['center'], size_aabb_local_m=realized['size_aabb'], yaw_deg=realized['yaw_deg'])
                audits[oid] = audit; record['outcome'] = 'ready'
            except (ValueError, KeyError, TypeError) as exc:
                record.update(outcome='unresolved', error=type(exc).__name__ + ': ' + str(exc))
            finally:
                # Write after EACH instance, including exclusions and failures.
                write(out / 'proposal_audit.json', records)
        write(out / 'inventory.json', eligible); write(out / 'inventory_ready.json', ready)
        unresolved = [r['id'] for r in records if r.get('outcome') == 'unresolved']
        excluded = [r['id'] for r in records if r.get('outcome') == 'excluded']
        status.update(new=len(ready), excluded=len(excluded), unresolved=len(unresolved), unresolved_ids=unresolved,
                      excluded_ids=excluded, stage='object_state_export')
        duplicate_pairs = []
        refinement = dict(status='not_needed', changes=[], errors=[], inventory_changed=False)
        ready_ids = {obj['id'] for obj in ready}
        placed = [r for r in records if r['id'] in ready_ids]
        duplicate_pairs = contract.duplicate_pairs(placed, bank, case['hfov'])
        if duplicate_pairs:
            targets = sorted({pair[1] for pair in duplicate_pairs})
            try:
                refinement_value = ask('duplicate_placement_refinement',
                    'Correct a measured-in-the-proposal numerical inconsistency in THIS SAME hidden layout: '
                    'distinct same-name new objects occupy exactly the same full box. Keep every instance; '
                    'return objects with id and only view_side,along_m,clearance_m,yaw_deg for requested target IDs. '
                    'Choose plausible DISTINCT placements, retaining the rest of the arrangement. '
                    'Sizes, Y coordinates, names, categories, all unrequested instances and O are read-only. '
                    'No new inventory, no dropping objects, no alternative world. ' + contract.EXPLANATION +
                    '\nREQUESTED_TARGET_IDS: ' + json.dumps(targets) + '\nEXACT_DUPLICATE_PAIRS: ' + json.dumps(duplicate_pairs) +
                    '\nCURRENT_NEW_LAYOUT: ' + json.dumps([dict(id=r['id'], name=r['name'], attributes=r['accepted']) for r in placed]) + condition,
                    lambda value: value, 2048, attempts=1)
                refinement = dict(status='attempted', **contract.duplicate_updates(refinement_value, targets, placed, bank, case['hfov']))
            except (ValueError, KeyError, TypeError) as exc:
                refinement.update(status='failed_original_layout_retained', error=str(exc))
            for record in placed:
                oid = record['id']; realized, poses[oid], audits[oid] = contract.realize(record['accepted'], bank, case['hfov'])
                sizes[oid] = dict(size_m=realized['intrinsic_size'])
                xyz[oid] = dict(center_local_m=realized['center'], size_aabb_local_m=realized['size_aabb'], yaw_deg=realized['yaw_deg'])
            duplicate_pairs = contract.duplicate_pairs(placed, bank, case['hfov'])
        refinement['remaining_duplicate_pairs'] = duplicate_pairs
        status.update(duplicate_body_pairs=duplicate_pairs, targeted_refinement_status=refinement['status'],stage='object_state_export')
        write(dest / 'targeted_refinement.json', refinement)
        # Fix exact horizontal duplicates first, so footprint checks use final XZ.
        vertical = dict(status='not_needed', decisions=[], changes=[], errors=[], rejected_components=[], inventory_changed=False)
        if placed:
            layout = contract.program_layout(placed, bank, case['hfov'])
            try:
                value = ask('coordinate_program', contract.PROGRAM_INSTRUCTION +
                    '\nFIXED_NEW_OBJECTS: ' + json.dumps(layout, ensure_ascii=False) + condition,
                    contract.program_answer, 4096, attempts=1)
                vertical = contract.apply_program(value, placed, bank, case['hfov'], observed)
            except (ValueError, KeyError, TypeError) as exc:
                vertical.update(status='unavailable_original_Y_retained', error=str(exc))
            for record in placed:
                oid = record['id']; actual, poses[oid], audits[oid] = contract.realize(record['accepted'], bank, case['hfov'])
                sizes[oid] = dict(size_m=actual['intrinsic_size'])
                xyz[oid] = dict(center_local_m=actual['center'], size_aabb_local_m=actual['size_aabb'], yaw_deg=actual['yaw_deg'])
        write(dest / 'coordinate_program.json', vertical)
        status.update(vertical_layout_status=vertical['status'], vertical_Y_changes=len(vertical['changes']),
                      vertical_predictions=len(vertical['decisions']), coordinate_program_status=vertical['status'],
                      rejected_coordinate_components=len(vertical['rejected_components']), stage='object_state_export',
                      coordinate_program_modes=dict(Counter(d['expression']['mode'] for d in vertical['decisions'])))
        # Surface any exact same-body duplicates created by vertical changes.
        duplicate_pairs = contract.duplicate_pairs(placed, bank, case['hfov'])
        refinement['remaining_duplicate_pairs'] = duplicate_pairs
        status['duplicate_body_pairs'] = duplicate_pairs
        write(dest / 'targeted_refinement.json', refinement)

        write(out / 'proposal_audit.json', records)
        write(dest / 'joint_object_attributes.json', {r['id']: r['accepted'] for r in records})
        write(dest / 'sizes.json', sizes); write(dest / 'poses.json', poses)
        write(dest / 'requested_xyz.json', xyz); write(dest / 'coordinate_conversion.json', audits)
        if ready:
            state, review = flat.make_state(observed, ready, sizes, poses, case['hfov'], case['image_size'])
            for obj in state['objects'][len(observed['objects']):]:
                if max(abs(a - b) for a, b in zip(obj['center_local_m']['value'], xyz[obj['track_id']]['center_local_m'])) > 1e-7:
                    raise ValueError('Unexpected change after coordinate calculation')
            complete = review['object_geometry_passed'] and not unresolved and not duplicate_pairs
            state.update(completion_model_variant=KIND, world_state_ready=bool(complete),
                         excluded_proposal_count=len(excluded), unresolved_proposal_count=len(unresolved), duplicate_body_pairs=duplicate_pairs,
                         vertical_layout_status=vertical['status'], hidden_Y_measured=False, coordinate_program_status=vertical['status'],
                         coordinate_program_audit='coordinate_program.json')
            if not complete: state['completion_scope'] = 'one_world_diagnostic_with_explicit_unresolved_issues'
            write(dest / 'numeric_review.json', dict(review, duplicate_body_pairs=duplicate_pairs))
            write(dest / 'quality_review.json', metric.quality_metrics(observed, state))
            write(dest / ('G_full.json' if complete else 'G_diagnostic.json'), state)
            status.update(status='complete_needs_review' if complete else 'diagnostic_only', world_exported=bool(complete),
                          overlap_candidates=len(review['overlap_candidates']), semantics_verified=False, physical_validity_verified=False)
            if not complete: status['error'] = 'Valid instances retained; unresolved proposals, exact duplicate bodies or visibility failures prevent full export'
        else:
            state = deepcopy(observed); state.update(scope='full', world_state_ready=False, completion_scope='observed_only')
            write(dest / 'G_diagnostic.json', state)
            status.update(status='diagnostic_only' if unresolved else 'observed_only',
                          error='No resolved eligible hidden instances; proposal decisions retained for review')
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
    suite = check(root); result = flat.report(root); result['method'] = KIND
    result['retained_new_including_diagnostics'] = sum(r.get('new', 0) for r in result['records'])
    result['excluded_proposals'] = sum(r.get('excluded', 0) for r in result['records'])
    result['unresolved_proposals'] = sum(r.get('unresolved', 0) for r in result['records'])
    result['empty_observation_inputs'] = sum(r['input_observed'] == 0 for r in result['records'])
    result['coordinate_program_status_counts'] = dict(Counter(r.get('coordinate_program_status', 'not_run') for r in result['records']))
    write(root / 'report/results.json', result)
    audit_links = '<details><summary>逐图坐标表达式、回退与数值残差</summary><ul>' + ''.join(
        '<li><a href="../scenes/' + escape(s['id'], quote=True) + '/completion/world_01/coordinate_program.json">' +
        escape(s['id']) + '</a></li>' for s in suite['scenes']
        if (root/'scenes'/s['id']/'completion/world_01/coordinate_program.json').exists()) + '</ul></details>'
    for page in (root / 'report/index.html', root / 'report/comparison.html'):
        if page.exists():
            html = page.read_text().replace('一个功能计划，所有装配共存；', '一个功能假设指导同一个隐藏布局；')
            html = html.replace('蓝色观测、橙色合法类别新增、红色未映射观测。', '蓝色为冻结观测、橙色为表内新增。')
            page.write_text(html.replace('<h1>', '<p>RGB 只进入功能理解；隐藏生成与定点修复为文本条件。空观测合法。'
                '不搬动图内对象，不采样多个世界。相同观测与显示尺度。'
                '类别保留完整复合词；新增 Y 由可执行框点表达式计算，失败分量保留原值。左侧为绑定的上一版，右侧为本版。'
                '默认九图是开发回归子集，另一图上游失败仍保留在原报告中。</p>' + audit_links + '<h1>', 1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'check', 'generate', 'report'))
    p.add_argument('--root', type=Path, required=True)
    parent = ROOT / 'qwen_edit_pano/outputs/semantic_level_world_completion_20261109_122032_0JhQOW'
    p.add_argument('--observations-from', type=Path, default=parent)
    p.add_argument('--compare-to', type=Path, default=parent)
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
