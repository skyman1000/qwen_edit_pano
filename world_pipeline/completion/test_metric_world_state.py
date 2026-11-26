"""Real-output regressions and controlled CPU execution; no GPU/API calls."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest

from ..common import ROOT, read, write
from . import metric_world_state as model
from . import metric_world_contracts as contract
from . import test_organized_local_world as observations

ACTUAL = ROOT / 'qwen_edit_pano/outputs/world_state_completion_20261108_001'


class Provider:
    def __init__(self, partial=False, bad_pose=False):
        self.requests = []; self.partial = partial; self.bad_pose = bad_pose

    def ask(self, image, prompt, path, **kwargs):
        if image is not None: raise AssertionError('No fresh RGB observation or model call in this test')
        path = Path(path); stage = path.stem; scene = path.parents[2]
        if stage == 'scene_context':
            value = dict(scene_use='a plausible furnished interior', world_intent='complement the existing scene with hidden storage and decor')
        elif stage == 'hidden_inventory':
            observed = read(scene / 'observation/qwen/observer3d/G_obs.json')
            value = dict(object_totals=[dict(name=g['name'], total_count=g['observed_count'])
                                       for g in contract.observed_types(observed)] +
                         [dict(name='wardrobe', total_count=1), dict(name='vase', total_count=1)])
        elif stage.startswith('category_'): value = dict(category_id=39)
        elif stage == 'object_sizes':
            value = dict(objects=[dict(id='new_000', size_m=[.9, 1.7, .6]), dict(id='new_001', size_m=[.2, .3, .2])])
            if self.partial: value['objects'][1]['size_m'] = [-.2, .3, .2]
        elif stage.startswith('object_sizes_new_001'): value = dict(size_m=[.2, .3, .2])
        elif stage == 'object_poses':
            value = dict(objects=[dict(id='new_000', center_local_m=[-2.2, -1., -.8], yaw_deg=25.),
                                  dict(id='new_001', center_local_m=[2.5, -.9, -1.4], yaw_deg=0.)])
            if self.bad_pose: value['objects'][1]['center_local_m'] = [0., -.9, 2.]
        elif stage.startswith('object_poses_new_001'): value = dict(center_local_m=[0., -.9, 2.], yaw_deg=0.)
        else: raise AssertionError('Unexpected stage: ' + stage)
        self.requests.append(dict(stage=stage, prompt=prompt))
        path.write_text(json.dumps(value)); write(path.with_suffix('.json'), value)
        return value


class MetricWorldTests(unittest.TestCase):
    setUp = observations.LocalWorldTests.setUp
    source = observations.LocalWorldTests.source

    def prepared(self):
        source, sid = self.source(); root = self.base / 'run'
        model.prepare(root, source)
        return root, sid

    def test_actual_old_prompts_omitted_xyz_despite_claiming_metric_context(self):
        for scene in (ACTUAL / 'scenes').iterdir():
            request = read(scene / 'completion/calls/object_poses.request.json')['prompt']
            tail = request.split('OBSERVED_STATE_READ_ONLY: ', 1)[1]
            old_context, _ = json.JSONDecoder().raw_decode(tail)
            self.assertTrue(all('center_local_m' not in r and 'size_aabb_local_m' not in r for r in old_context))
            observed = read(scene / 'observation/qwen/observer3d/G_obs.json')
            current = contract.metric_context(observed)
            self.assertEqual([r['center_local_m'] for r in current['observed_objects']],
                             [o['center_local_m']['value'] for o in observed['objects']])

    def test_actual_bedroom_copy_is_zero_increment_when_total_counts_match_visible_counts(self):
        scene = ACTUAL / 'scenes/zsNo4HB9uLZ_ead481533f834704bd489d3d44b6a03a'
        observed = read(scene / 'observation/qwen/observer3d/G_obs.json')
        copied = Counter(r['name'] for r in read(scene / 'completion/inventory_initial.json'))
        value = dict(object_totals=[dict(name=n, total_count=c) for n, c in copied.items()])
        result = contract.inventory_answer(value, contract.observed_types(observed))
        self.assertEqual(result['inventory'], [])
        self.assertTrue(all(r['additional_count'] == 0 for r in result['accounting']))

    def test_additional_same_type_is_allowed_and_omitted_observations_are_retained(self):
        groups = [dict(name='chair', observed_ids=['o1', 'o2'], observed_count=2, aliases=['chair'])]
        result = contract.inventory_answer(dict(object_totals=[dict(name='chair', total_count=4),
                       dict(name='bookcase', total_count=1)]), groups)
        self.assertEqual([r['name'] for r in result['inventory']], ['chair', 'chair', 'bookcase'])
        for count in (True, 1, -1, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                contract.inventory_answer(dict(object_totals=[dict(name='chair', total_count=count)]), groups)
        for name in ('misc', 'furniture', 'lighting', 'rug'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                contract.inventory_answer(dict(object_totals=[dict(name=name, total_count=1)]), groups)

    def test_ambiguous_coarse_alias_does_not_steal_a_specific_observed_type(self):
        objects = [dict(track_id='a', description='chair', raw_category='chair'),
                   dict(track_id='b', description='armchair', raw_category='chair')]
        groups = contract.observed_types(dict(objects=objects))
        result = contract.inventory_answer(dict(object_totals=[dict(name='chair', total_count=1),
                      dict(name='armchair', total_count=1)]), groups)
        self.assertFalse(result['inventory'])
        groups = contract.observed_types(dict(objects=[dict(track_id='a', description='dining chair', raw_category='chair'),
                           dict(track_id='b', description='armchair', raw_category='chair')]))
        self.assertTrue(all('chair' not in g['aliases'] for g in groups))

    def test_xyz_preserves_camera_y_and_bearing_without_direction_quotas(self):
        for centre in ([2., -1.2, 0.], [-3., .7, -2.], [.4, -1.1, -2.8]):
            pose = contract.xyz_answer(dict(center_local_m=centre, yaw_deg=17.), 90.)
            realized, audit = model.flat.geometry.realize([.1, .1, .1], pose, 90.)
            for a, b in zip(realized['center'], centre): self.assertAlmostEqual(a, b)
            self.assertFalse(audit['distance_changed'])
        for centre in ([0., 0., 2.], [0., 0., 0.], [0., float('nan'), -2.]):
            with self.assertRaises(ValueError): contract.xyz_answer(dict(center_local_m=centre, yaw_deg=0.), 90.)

    def test_full_pipeline_transports_metrics_to_every_content_stage_and_preserves_observed_records(self):
        root, sid = self.prepared(); provider = Provider(partial=True)
        result = model.generate(root, provider)
        self.assertEqual(result['status'], 'complete_needs_review', result)
        c = root / 'scenes' / sid / 'completion'
        observed = read(root / 'scenes' / sid / 'observation/qwen/observer3d/G_obs.json')
        state = read(c / 'world_01/G_full.json')
        self.assertEqual(state['objects'][:len(observed['objects'])], observed['objects'])
        self.assertEqual(len(state['objects']) - len(observed['objects']), 2)
        self.assertEqual([o['center_local_m']['value'][1] for o in state['objects'][-2:]], [-1., -.9])
        for request in provider.requests:
            if not request['stage'].startswith('category_'):
                self.assertIn('center_local_m', request['prompt'])
                self.assertIn('size_aabb_local_m', request['prompt'])
        inv = next(r['prompt'] for r in provider.requests if r['stage'] == 'hidden_inventory')
        self.assertNotIn('ELIGIBLE_CATEGORY_TABLE', inv)
        self.assertNotIn('gym_equipment', inv)
        self.assertEqual(sum(r['stage'] == 'object_sizes_new_001' for r in provider.requests), 1)
        for o in state['objects'][-2:]:
            self.assertIn(str(o['category_id']['value']), model.base.vocabulary()['categories'])
            self.assertFalse(set(o) & {'attachment', 'host', 'dependencies', 'role'})
        count = len(provider.requests); model.generate(root, provider)
        self.assertEqual(len(provider.requests), count)

    def test_real_five_observations_run_one_world_each_with_controlled_replies(self):
        root = self.base / 'five'; model.prepare(root, ROOT / 'qwen_edit_pano/outputs/local_observation_fixed_002')
        result = model.generate(root, Provider())
        self.assertEqual(result['status'], 'complete_needs_review', result)
        self.assertEqual(len(result['records']), 5)
        self.assertEqual(sum(r['observed'] for r in result['records']), 45)
        self.assertTrue(all(r['new'] == 2 for r in result['records']))
        self.assertTrue(all(r['distinct_bearings'] == 2 for r in result['records']))

    def test_invalid_pose_does_not_silently_drop_an_object(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(bad_pose=True))
        self.assertEqual(result['status'], 'partial_or_failed')
        c = root / 'scenes' / sid / 'completion'
        self.assertEqual(len(read(c / 'inventory.json')), 2)
        self.assertFalse((c / 'world_01/G_full.json').exists())

    def test_comparison_report_is_repeatable_without_model_calls(self):
        source, sid = self.source(); before = self.base / 'before'; model.prepare(before, source)
        model.generate(before, Provider())
        after = self.base / 'after'; model.prepare(after, source, before); model.generate(after, Provider())
        for _ in range(2): model.report(after)
        self.assertTrue((after / 'report/diagnostics.html').exists())
        self.assertTrue((after / 'report/comparison.html').exists())
        for tag in ('before', 'after'):
            self.assertTrue((after / 'report/comparison' / sid / tag / 'scene_3d.html').exists())


if __name__ == '__main__': unittest.main()
