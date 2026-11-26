"""Actual failure regressions + CPU checks; no trained-model calls or GPU."""
from copy import deepcopy
import itertools
from pathlib import Path
import unittest

from ..common import ROOT, read, write
from . import surrounding_world_state as model
from . import view_space_objects as geometry
from . import test_organized_local_world as observations

ACTUAL = ROOT / 'qwen_edit_pano/outputs/metric_world_completion_20261108_001'
LIVING = 'X7HyMhZNoso_2bb4931911e4412cb51f6437a82c5b6c'
BED = 'zsNo4HB9uLZ_ead481533f834704bd489d3d44b6a03a'


def record(side='left', along=1.5, clearance=.6):
    return dict(size_m=[.7, .9, .6], view_side=side, along_m=along,
                clearance_m=clearance, center_y_m=-1.1, yaw_deg=23.)


class Provider:
    def __init__(self, partial=False, unresolved=False, empty=False):
        self.calls = []; self.partial = partial; self.unresolved = unresolved; self.empty = empty

    def ask(self, image, prompt, path, **kwargs):
        if image is not None: raise AssertionError('CPU controlled provider expects text-only fixed observation input')
        path = Path(path); name = path.stem
        self.calls.append(dict(name=name, prompt=prompt))
        if name == 'scene_context':
            value = dict(scene_use='a furnished indoor space', world_intent='a plausible distinct unseen furnishing continuation')
        elif name == 'joint_hidden_objects':
            rows = [dict(record(), name='chair'), dict(record('right', 2.1), name='chair'),
                    dict(record('rear', -.8, 2.3), name='bookcase')]
            if self.partial or self.unresolved: rows[1]['clearance_m'] = -1.
            value = dict(new_objects=[] if self.empty else rows)
        elif name.startswith('joint_object_new_001'):
            fixed = record('right', 2.1)
            if self.unresolved: fixed['clearance_m'] = -1.
            # Real failure pattern: the target is keyed, with unrelated rows.
            value = dict(new_001=fixed, new_000=record('rear'))
        elif name.startswith('category_'): value = dict(category_id=39)
        else: raise AssertionError('Unexpected stage ' + name)
        write(path.with_suffix('.json'), value)
        return value


class SurroundingWorldTests(unittest.TestCase):
    setUp = observations.LocalWorldTests.setUp
    source = observations.LocalWorldTests.source

    def prepared(self):
        source, sid = self.source(); root = self.base / 'run'; model.prepare(root, source)
        return root, sid

    def test_actual_run_has_three_zero_additions_and_two_layout_failures_not_five_successes(self):
        summaries = [read(s / 'completion/summary.json') for s in (ACTUAL / 'scenes').iterdir()]
        self.assertEqual(sum(r['status'] == 'observed_only' for r in summaries), 3)
        self.assertEqual(sum(r['status'] == 'failed' for r in summaries), 2)
        self.assertEqual(sum(r['proposed'] for r in summaries), 24)
        self.assertFalse(any(r['world_exported'] for r in summaries))
        for sid in (LIVING, BED):
            c = ACTUAL / 'scenes' / sid / 'completion'
            raw = read(c / 'calls/object_poses.json')['objects']
            self.assertTrue(all(r['center_local_m'][1] < 0 for r in raw))
            self.assertTrue(all(r['center_local_m'][2] > 0 for r in raw))
            self.assertEqual(len(read(c / 'object_poses_capture.json')['errors']), len(raw))

    def test_real_valid_bedroom_correction_can_be_extracted_without_a_second_model_call(self):
        value = read(ACTUAL / 'scenes' / BED / 'completion/calls/object_poses_new_000.json')
        pose = geometry.unwrap(value, 'new_000', lambda row: model.previous.contract.xyz_answer(row, 90.))
        self.assertGreater(pose['azimuth_deg'], 90.)
        self.assertEqual(pose['center_y_m'], .1)

    def test_real_living_keyed_batch_extracts_only_target_but_still_rejects_forward_geometry(self):
        value = read(ACTUAL / 'scenes' / LIVING / 'completion/calls/object_poses_new_000.json')
        target = geometry.unwrap(value, 'new_000', lambda row: dict(center_local_m=row['center_local_m'], yaw_deg=row['yaw_deg']))
        self.assertEqual(target['center_local_m'], [-2., -1., 3.5])
        with self.assertRaises(ValueError): model.previous.contract.xyz_answer(target, 90.)

    def test_target_correction_never_uses_first_other_record_or_conflicting_versions(self):
        good = record(); other = record('rear')
        self.assertEqual(geometry.unwrap(dict(objects=[dict(other, id='other'), dict(good, id='wanted')]),
                         'wanted', geometry.attributes), good)
        with self.assertRaises(ValueError): geometry.unwrap(dict(other=good), 'wanted', geometry.attributes)
        with self.assertRaises(ValueError): geometry.unwrap(dict(good, wanted=other), 'wanted', geometry.attributes)
        with self.assertRaises(ValueError): geometry.unwrap(dict(wanted=dict(good, id='other')), 'wanted', geometry.attributes)

    def test_camera_charts_clear_entire_boxes_across_sizes_yaw_fov_and_heights(self):
        for side, hfov, yaw, along, gap, y in itertools.product(
                ('left', 'right', 'rear'), (30., 90., 150.), (0., 23., 90.), (-3., 0., 3.), (.000001, .7), (-1.3, .6)):
            value = dict(record(side, along, gap), yaw_deg=yaw, center_y_m=y, size_m=[1.2, .8, .5])
            realized, pose, audit = geometry.realize(value, hfov)
            check = model.flat.geometry.view_check(realized['center'], realized['size_aabb'], hfov, [1024, 512])
            self.assertFalse(check['intersects_input_box_proxy'], (value, realized))
            self.assertFalse(check['camera_inside_box_proxy'])
            self.assertEqual(realized['center'][1], y)
            self.assertEqual(realized['intrinsic_size'], value['size_m'])
            actual, _ = model.flat.geometry.realize(value['size_m'], pose, hfov)
            for a, b in zip(actual['center'], realized['center']): self.assertAlmostEqual(a, b, places=7)

    def test_partial_proposal_keeps_all_identities_and_same_type_additions(self):
        value = dict(new_objects=[dict(record(), name='chair'), dict(record(), name='chair', clearance_m=-1)])
        saved = deepcopy(value); result = geometry.proposal(value)
        self.assertEqual(value, saved)
        self.assertEqual([r['name'] for r in result['inventory']], ['chair', 'chair'])
        self.assertEqual(set(result['accepted']), {'new_000'})
        self.assertEqual(set(result['errors']), {'new_001'})
        for invalid in (True, float('nan'), float('inf')):
            with self.assertRaises(ValueError): geometry.attributes(dict(record(), center_y_m=invalid))

    def test_joint_pipeline_transmits_functional_and_metric_inputs_without_totals_or_dependencies(self):
        root, sid = self.prepared(); provider = Provider(partial=True)
        result = model.generate(root, provider)
        self.assertEqual(result['status'], 'complete_needs_review', result)
        c = root / 'scenes' / sid / 'completion'
        obs = read(root / 'scenes' / sid / 'observation/qwen/observer3d/G_obs.json')
        full = read(c / 'world_01/G_full.json')
        self.assertEqual(full['objects'][:len(obs['objects'])], obs['objects'])
        self.assertEqual(len(full['objects']) - len(obs['objects']), 3)
        names = [r['name'] for r in provider.calls]
        self.assertEqual(names.count('joint_hidden_objects'), 1)
        self.assertNotIn('object_sizes', names); self.assertNotIn('object_poses', names)
        prompt = next(r['prompt'] for r in provider.calls if r['name'] == 'joint_hidden_objects')
        for word in ('FUNCTIONAL_SURROUNDING_HYPOTHESIS', 'size_aabb_local_m', 'center_local_m'):
            self.assertIn(word, prompt)
        self.assertNotIn('object_totals', prompt); self.assertNotIn('CATEGORY_TABLE', prompt)
        repair = next(r['prompt'] for r in provider.calls if r['name'] == 'joint_object_new_001')
        self.assertNotIn('Return {"new_objects"', repair)
        for o in full['objects'][len(obs['objects']):]:
            self.assertFalse(set(o) & {'attachment', 'host', 'dependencies', 'role'})
            self.assertIn(str(o['category_id']['value']), model.base.vocabulary()['categories'])
        count = len(provider.calls); model.generate(root, provider)
        self.assertEqual(len(provider.calls), count)

    def test_all_five_fixed_observations_execute_one_world_each_under_controlled_replies(self):
        root = self.base / 'five'; model.prepare(root, ROOT / 'qwen_edit_pano/outputs/local_observation_fixed_002')
        result = model.generate(root, Provider())
        self.assertEqual(result['status'], 'complete_needs_review', result)
        self.assertEqual(sum(r['observed'] for r in result['records']), 45)
        self.assertTrue(all(r['new'] == 3 for r in result['records']))

    def test_unresolved_attributes_do_not_delete_a_proposed_object_or_export_success(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(unresolved=True))
        self.assertEqual(result['status'], 'partial_or_failed')
        c = root / 'scenes' / sid / 'completion'
        self.assertEqual(len(read(c / 'inventory_initial.json')), 3)
        self.assertFalse((c / 'world_01/G_full.json').exists())

    def test_empty_proposal_is_reported_without_automatic_count_filling(self):
        root, sid = self.prepared(); provider = Provider(empty=True); result = model.generate(root, provider)
        self.assertEqual(result['records'][0]['status'], 'observed_only')
        self.assertEqual(sum(r['name'] == 'joint_hidden_objects' for r in provider.calls), 1)
        self.assertFalse(result['records'][0]['world_exported'])

    def test_report_with_failed_baseline_is_repeatable_and_keeps_failure_visible(self):
        source, sid = self.source(); before = self.base / 'before'; model.prepare(before, source)
        model.generate(before, Provider(unresolved=True))
        after = self.base / 'after'; model.prepare(after, source, before); model.generate(after, Provider())
        for _ in range(2): model.report(after)
        page = (after / 'report/comparison.html').read_text()
        self.assertIn('failed', page); self.assertIn('未导出完整世界', page)
        views = after / 'report/comparison' / sid / 'after'
        for file in ('overview.png', 'scene_3d.html', 'erp_overlay.png', 'labels.json'):
            self.assertTrue((views / file).exists())


if __name__ == '__main__': unittest.main()
