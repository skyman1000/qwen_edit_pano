"""CPU-only contracts/integration with explicit synthetic replies, no inference."""
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import unittest

from ..common import ROOT, read, write, sha
from . import visual_semantic_world as model
from . import visual_semantic_contracts as contract
from . import test_organized_local_world as observations


def attrs(name='chair', angle=120., distance=3., y=-.8):
    return dict(name=name, size_m=[.6, .9, .6], azimuth_deg=angle,
                distance_m=distance, center_y_m=y, yaw_deg=0.)


class Provider:
    def __init__(self, duplicate=False, move_duplicate=False, excluded=False, missing=False,
                 bad_review=False, unrepairable=False, empty=False):
        self.calls = []; self.duplicate = duplicate; self.move_duplicate = move_duplicate
        self.excluded = excluded; self.missing = missing; self.bad_review = bad_review
        self.unrepairable = unrepairable; self.empty = empty

    def ask(self, image, prompt, path, **kwargs):
        name = Path(path).stem
        self.calls.append(dict(stage=name, prompt=prompt, visual=image is not None))
        if name == 'scene_context':
            assert image is not None
            value = dict(scene_use='plausible relaxation area', unseen_organization='one coherent hidden reading and storage arrangement')
        elif name == 'joint_hidden_objects':
            assert image is not None
            a = attrs(); b = attrs('bookshelf', -140., 4., -.5)
            if self.duplicate: b = deepcopy(a)
            if self.missing or self.unrepairable: b['azimuth_deg'] = 0.
            rows = [a, b]
            if self.excluded: rows.insert(1, dict(name='rug'))
            value = dict(new_objects=[] if self.empty else rows)
        elif name.startswith('fields_'):
            assert image is not None
            # Deliberately include unrequested fields: accepted values must stay.
            value = dict(azimuth_deg=0. if self.unrepairable else -140., size_m=[99., 99., 99.], distance_m=999.)
        elif name == 'same_world_numeric_review':
            assert image is not None
            if self.bad_review: value = dict(updates='not a numeric patch list')
            elif self.move_duplicate: value = dict(updates=[dict(id='new_001', azimuth_deg=-140., distance_m=4.)])
            else: value = dict(updates=[])
        elif name.startswith('category_'): value = dict(category_id=39)
        else: raise AssertionError('Unexpected model stage: ' + name)
        write(Path(path).with_suffix('.json'), value)
        return value


class VisualContractsTests(unittest.TestCase):
    def test_head_mapping_uses_body_not_modifier(self):
        for name in ('wooden coat rack', 'hallway coat rack', 'towel rack'):
            value = contract.label_review(name)
            self.assertEqual(value['category_id'], 31)
            self.assertEqual(value['head_phrase'], 'rack')
            self.assertEqual(value['category_source'], 'project_dictionary_object_head')
        self.assertEqual(contract.label_review('coat')['category_id'], 38)
        self.assertEqual(contract.label_review('floor stool')['category_id'], 19)
        self.assertEqual(contract.label_review('doorway to utility closet')['category_id'], 4)

    def test_known_outside_objects_are_not_renamed_as_allowed_objects(self):
        for name in ('wall', 'rug', 'bath mat'):
            self.assertEqual(contract.label_review(name)['status'], 'excluded')

    def test_zero_and_high_camera_y_are_legal_and_never_automatically_lowered(self):
        for y in (0., 2.4, -3.1):
            actual, pose, _ = contract.realize(attrs(y=y), 90.)
            self.assertEqual(actual['center'][1], y)
            self.assertEqual(pose['center_y_m'], y)

    def test_full_box_visibility_preserves_bearing_size_and_exposes_radius_adjustment(self):
        value = attrs(angle=46., distance=.2)
        actual, pose, audit = contract.realize(value, 90.)
        self.assertGreater(audit['used_distance_m'], .2)
        self.assertEqual(pose['azimuth_deg'], 46.)
        self.assertEqual(actual['intrinsic_size'], value['size_m'])
        self.assertAlmostEqual(actual['center'][0] / actual['center'][2], __import__('math').tan(__import__('math').radians(46.)))

    def test_invalid_numeric_types_do_not_get_default_coordinates(self):
        for key, value in [('distance_m', False), ('center_y_m', None), ('yaw_deg', float('nan')), ('size_m', [1., 0., 1.])]:
            accepted, errors = contract.collect(dict(attrs(), **{key: value}), 90.)
            self.assertIn(key, errors); self.assertNotIn(key, accepted)

    def test_missing_and_excluded_rows_keep_other_instance_ids(self):
        records = contract.proposal(dict(new_objects=[attrs(), dict(name='rug'), attrs('bookshelf')]), 90.)
        self.assertEqual([r['id'] for r in records], ['new_000', 'new_001', 'new_002'])
        self.assertEqual(records[1]['eligibility']['status'], 'excluded')
        self.assertEqual(records[2]['name'], 'bookshelf')

    def test_review_cannot_add_delete_or_rename_instances(self):
        records = contract.proposal(dict(new_objects=[attrs(), attrs('bookshelf', -140.)]), 90.)
        before = deepcopy(records)
        audit = contract.apply_review(dict(updates=[dict(id='new_999', center_y_m=-9.),
            dict(id='new_000', name='unrelated object', center_y_m=-9.)]), records, 90.)
        self.assertEqual(records, before); self.assertEqual(len(audit['errors']), 2)
        self.assertFalse(audit['inventory_changed'])

    def test_review_changes_only_explicit_valid_fields(self):
        records = contract.proposal(dict(new_objects=[attrs()]), 90.)
        before = deepcopy(records[0]['accepted'])
        audit = contract.apply_review(dict(updates=[dict(id='new_000', center_y_m=-1.2, distance_m=-1.)]), records, 90.)
        self.assertEqual(records[0]['accepted'], dict(before, center_y_m=-1.2))
        self.assertEqual(len(audit['changes']), 1)
        self.assertTrue(audit['errors'])

    def test_conflicting_numeric_patches_are_rejected_for_that_identity(self):
        records = contract.proposal(dict(new_objects=[attrs()]), 90.); before = deepcopy(records)
        audit = contract.apply_review(dict(updates=[dict(id='new_000', center_y_m=-1.),
            dict(id='new_000', center_y_m=-2.)]), records, 90.)
        self.assertEqual(records, before); self.assertTrue(audit['errors'])

    def test_duplicate_type_is_allowed_at_distinct_positions(self):
        records = contract.proposal(dict(new_objects=[attrs(), attrs(angle=-140.)]), 90.)
        self.assertEqual(contract.duplicate_bodies(records, 90.), [])
        records[1]['accepted'] = deepcopy(records[0]['accepted'])
        self.assertEqual(contract.duplicate_bodies(records, 90.), [['new_000', 'new_001']])


class VisualPipelineTests(unittest.TestCase):
    setUp = observations.LocalWorldTests.setUp
    source = observations.LocalWorldTests.source

    def prepared(self, empty_observation=False):
        source, sid = self.source()
        if empty_observation:
            obs = source / 'scenes' / sid / 'observation/qwen'
            for name in ('observer2d/G_2d.json', 'observer3d/G_obs.json'):
                p = obs / name; value = read(p); value['objects'] = []; write(p, value)
            p = obs / 'observer3d/config.json'; config = read(p)
            config['source_sha256'] = sha(obs / 'observer2d/G_2d.json'); write(p, config)
            p = obs / 'observer2d/grounding.json'
            write(p, dict(instances=[], evidence_description='A passage with surfaces and a doorway; synthetic CPU test only.'))
        root = self.base / 'run'; model.prepare(root, source)
        return root, sid

    def test_rgb_and_functional_condition_are_used_with_empty_metric_observation(self):
        root, sid = self.prepared(empty_observation=True); client = Provider()
        result = model.generate(root, client)
        self.assertEqual(result['status'], 'complete_needs_review')
        record = result['records'][0]
        self.assertEqual(record['observed'], 0)
        self.assertEqual(record['input_mode'], 'RGB_semantics_without_metric_instances')
        self.assertEqual(record['new'], 2)
        stages = {c['stage']: c for c in client.calls}
        self.assertTrue(stages['scene_context']['visual'])
        self.assertTrue(stages['joint_hidden_objects']['visual'])
        self.assertIn('one coherent hidden reading and storage arrangement', stages['joint_hidden_objects']['prompt'])
        self.assertEqual(sum(c['stage'] == 'same_world_numeric_review' for c in client.calls), 1)
        full = read(root / 'scenes' / sid / 'completion/world_01/G_full.json')
        self.assertTrue(all(o['local_evidence'] == 'unobserved' for o in full['objects']))

    def test_nonempty_observations_preserved_exactly_and_resume_makes_no_new_calls(self):
        root, sid = self.prepared(); client = Provider(); model.generate(root, client)
        obs = read(root / 'scenes' / sid / 'observation/qwen/observer3d/G_obs.json')
        full = read(root / 'scenes' / sid / 'completion/world_01/G_full.json')
        self.assertEqual(full['objects'][:len(obs['objects'])], obs['objects'])
        count = len(client.calls); model.generate(root, client); self.assertEqual(len(client.calls), count)
        self.assertEqual(len(list((root / 'scenes' / sid / 'completion').glob('world_*'))), 1)

    def test_outside_label_does_not_restart_or_erase_valid_proposal(self):
        root, sid = self.prepared(); client = Provider(excluded=True); result = model.generate(root, client)
        self.assertTrue(result['records'][0]['world_exported'])
        self.assertEqual(result['records'][0]['excluded_ids'], ['new_001'])
        new = read(root / 'scenes' / sid / 'completion/inventory_ready.json')
        self.assertEqual([o['id'] for o in new], ['new_000', 'new_002'])
        self.assertEqual(sum(c['stage'] == 'joint_hidden_objects' for c in client.calls), 1)

    def test_focused_field_repair_cannot_overwrite_accepted_size_and_distance(self):
        root, sid = self.prepared(); model.generate(root, Provider(missing=True))
        fields = read(root / 'scenes' / sid / 'completion/world_01/joint_object_attributes.json')['new_001']
        self.assertEqual(fields['size_m'], [.6, .9, .6]); self.assertEqual(fields['distance_m'], 4.)
        self.assertEqual(fields['azimuth_deg'], -140.)

    def test_one_review_can_reposition_duplicate_without_deleting_or_resampling(self):
        root, sid = self.prepared(); client = Provider(duplicate=True, move_duplicate=True)
        result = model.generate(root, client)['records'][0]
        self.assertTrue(result['world_exported']); self.assertEqual(result['new'], 2)
        self.assertEqual(result['duplicate_body_pairs'], [])
        self.assertEqual(result['numeric_review_changes'], 1)

    def test_persistent_exact_duplicate_remains_visible_diagnostic_not_full_success(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(duplicate=True))['records'][0]
        folder = root / 'scenes' / sid / 'completion/world_01'
        self.assertFalse(result['world_exported']); self.assertEqual(result['new'], 2)
        self.assertFalse((folder / 'G_full.json').exists()); self.assertTrue((folder / 'G_diagnostic.json').exists())

    def test_review_format_error_keeps_original_valid_world(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(bad_review=True))['records'][0]
        self.assertTrue(result['world_exported'])
        self.assertEqual(result['numeric_review_status'], 'review_unavailable_original_valid_fields_retained')

    def test_unresolved_object_does_not_erase_other_valid_instances(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(unrepairable=True))['records'][0]
        self.assertFalse(result['world_exported']); self.assertEqual(result['new'], 1)
        self.assertEqual(result['unresolved_ids'], ['new_001'])

    def test_empty_new_inventory_is_not_filled_to_a_quota(self):
        root, sid = self.prepared(); client = Provider(empty=True)
        result = model.generate(root, client)['records'][0]
        self.assertEqual(result['new'], 0); self.assertFalse(result['world_exported'])
        self.assertFalse(any(c['stage'] == 'same_world_numeric_review' for c in client.calls))

    def test_launcher_passes_correct_module_and_preserves_gpu_launch_failure(self):
        root, _ = self.prepared(); fake = self.base / 'fakebin'; fake.mkdir()
        argv = self.base / 'srun.args'; script = fake / 'srun'
        script.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAUPANO_TEST_SRUN_ARGS"\nexit 17\n')
        script.chmod(0o755)
        env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ['PATH'], CAUPANO_TEST_SRUN_ARGS=str(argv))
        env.pop('SLURM_JOB_ID', None)
        result = subprocess.run(['/bin/bash', str(model.SCRIPT), 'resume', str(root)],
            cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, 17, result.stdout)
        self.assertIn('qwen_edit_pano.world_pipeline.completion.visual_semantic_world', argv.read_text().splitlines())
        self.assertIn('generation_exit=17', result.stdout)
        self.assertTrue((root / 'report/results.json').exists())
        self.assertEqual(read(root / 'report/results.json')['records'][0]['status'], 'not_run')

    def test_real_renderer_handles_legal_empty_observation_and_labels(self):
        from PIL import Image
        root, sid = self.prepared(empty_observation=True)
        model.generate(root, Provider()); result = model.report(root)
        self.assertEqual(result['empty_observation_inputs'], 1)
        folder = root / 'report' / sid / 'views'
        labels = read(folder / 'labels.json')
        self.assertTrue(all(not r['visible'] and r['color'] == '#e88c13' for r in labels))
        self.assertTrue(all(':' in r['label'] for r in labels))
        with Image.open(folder / 'erp_overlay.png') as erp:
            self.assertEqual(erp.width, 2 * erp.height)
        self.assertTrue((folder / 'scene_3d.html').exists())
        self.assertIn('空观测合法', (root / 'report/index.html').read_text())


if __name__ == '__main__': unittest.main()
