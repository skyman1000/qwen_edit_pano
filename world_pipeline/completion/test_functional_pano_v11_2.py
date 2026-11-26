"""Regression: empty O succeeds; self-reference correction has no path ambiguity."""
from copy import deepcopy
from pathlib import Path
import json
import unittest

from ..common import read, sha
from . import functional_pano_io_v11_1 as old_io
from . import functional_pano_world_v11_1 as old_model
from . import functional_pano_io_v11_2 as io
from . import functional_pano_world_v11_2 as model
from . import functional_pano_reporting_v11_2 as reporting
from . import test_functional_pano_v11 as fixture
from .test_functional_pano_v11_1 import visual_only


def self_reference():
    raw = fixture.proposal(True)
    raw['objects'][3]['facing_ref'] = 'n3'
    raw['objects'][3]['placement']['parent_ref'] = 'n3'
    return raw


class Provider:
    def __init__(self, empty=True, invalid=True, fail_review=False, bad_correction=False):
        self.empty, self.invalid = empty, invalid
        self.fail_review, self.bad_correction = fail_review, bad_correction
        self.calls = []

    def ask(self, image, prompt, path, **kwargs):
        stage = Path(path).stem
        self.calls.append(stage)
        if stage == 'functional_organization':
            assert image is not None
            return visual_only() if self.empty else fixture.functional()
        if stage == 'joint_world_configuration':
            assert image is None
            return self_reference() if self.invalid else fixture.proposal(self.empty)
        if stage == 'joint_world_configuration_corrected':
            assert image is None
            assert 'ONE COMPLETE JSON object' in prompt
            context = json.loads(prompt.split('\nCONTEXT_JSON:\n', 1)[1].split('\nINVALID_SCENE_JSON:\n', 1)[0])
            row = next(o for o in context['physical_reference_index'] if o['ref'] == 'n3')
            assert row['placement']['parent_ref'] == 'n3'
            if self.bad_correction:
                return self_reference()
            return fixture.proposal(self.empty)
        if stage == 'compiled_world_review':
            assert image is not None and image.width > 64
            if self.fail_review:
                raise RuntimeError('synthetic interrupted review')
            return fixture.review()
        raise AssertionError('Unexpected call: ' + stage)


class PipelineTests(unittest.TestCase):
    source = fixture.PipelineTests.source
    setUp = fixture.PipelineTests.setUp

    def test_reproduces_old_draft_prefix_failure_and_new_correction_preserves_world(self):
        raw = self_reference()
        with self.assertRaisesRegex(KeyError, 'draft'):
            old_model.edit_draft(raw, dict(edits=[dict(path=['draft', 'objects', 3, 'facing_ref'], value='n0')]))
        root = self.base / 'run'
        io.prepare(root, self.source(True))
        backend = Provider()
        result = reporting.generate_and_report(root, self.base / 'report', backend)
        self.assertEqual(result['exported'], 1)
        self.assertEqual(backend.calls, ['functional_organization', 'joint_world_configuration',
                                        'joint_world_configuration_corrected', 'compiled_world_review'])
        self.assertEqual(result['records'][0]['new'], 4)
        folder = root / 'scenes/scene01/completion'
        accepted = read(folder / 'calls/joint_world_configuration.accepted.json')['value']
        self.assertEqual(accepted, fixture.proposal(True))
        self.assertEqual(accepted['objects'][3]['placement']['parent_ref'], 'n0')
        state = read(folder / 'world_01/G_full.json')
        self.assertEqual(state['observed_object_count'], 0)
        self.assertEqual(len(state['objects']), 4)
        gallery = self.base / 'report/gallery/scene01'
        self.assertEqual(read(gallery / 'visual_validation.json')['erp_dimensions'], [1600, 800])
        self.assertTrue((gallery / 'scene_3d.html').exists())

    def test_invalid_correction_does_not_become_an_empty_success(self):
        root = self.base / 'run'
        io.prepare(root, self.source(True))
        result = model.generate(root, Provider(bad_correction=True))
        self.assertEqual(result['status'], 'partial_or_failed')
        folder = root / 'scenes/scene01/completion'
        self.assertFalse((folder / 'summary.json').exists())
        self.assertFalse((folder / 'calls/joint_world_configuration.accepted.json').exists())
        self.assertTrue((folder / 'calls/joint_world_configuration/attempt_001/joint_world_configuration_corrected.validation.json').exists())

    def test_registered_observations_remain_exact(self):
        source = self.source()
        root = self.base / 'run'
        io.prepare(root, source)
        result = model.generate(root, Provider(empty=False, invalid=False))
        self.assertTrue(result['records'][0]['world_exported'])
        state = read(root / 'scenes/scene01/completion/world_01/G_full.json')
        observed = read(source / 'scenes/scene01/observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:len(observed['objects'])], observed['objects'])
        self.assertEqual(state['frame'], observed['frame'])

    def test_correction_checkpoint_survives_interrupted_review(self):
        root = self.base / 'run'
        io.prepare(root, self.source(True))
        self.assertEqual(model.generate(root, Provider(fail_review=True))['status'], 'partial_or_failed')
        backend = Provider()
        self.assertTrue(model.generate(root, backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls, ['compiled_world_review'])

    def test_repair_reuses_accepted_visual_F_and_archives_failed_patch(self):
        old = self.base / 'old'
        old_io.prepare(old, self.source(True))

        class OldProvider:
            def ask(self, image, prompt, path, **kwargs):
                stage = Path(path).stem
                if stage == 'functional_organization':
                    return visual_only()
                if stage == 'joint_world_configuration':
                    return self_reference()
                if stage.endswith('_edits'):
                    return dict(edits=[dict(path=['draft', 'objects', 3, 'facing_ref'], value='n0')])
                raise AssertionError(stage)

        failed = old_model.generate(old, OldProvider())['records'][0]
        self.assertEqual(failed['error'], "KeyError: 'draft'")
        checkpoint = old / 'scenes/scene01/completion/calls/functional_organization.accepted.json'
        old_hash = sha(checkpoint)
        new = self.base / 'new'
        prepared = io.repair_prepare(new, old)
        self.assertEqual(prepared['reused_visual_checkpoints'], 1)
        copied = new / 'scenes/scene01/completion/calls/functional_organization.accepted.json'
        self.assertEqual(sha(copied), old_hash)
        backend = Provider()
        self.assertTrue(model.generate(new, backend)['records'][0]['world_exported'])
        self.assertNotIn('functional_organization', backend.calls)
        self.assertEqual(sha(checkpoint), old_hash)
        self.assertEqual(read(new / 'scenes/scene01/prior_completion/last_failure.json')['error'], "KeyError: 'draft'")
        old_io.check(old)

    def test_completed_world_is_inherited_without_model_calls(self):
        old = self.base / 'old'
        old_io.prepare(old, self.source(True))
        from .test_functional_pano_v11_1 import Provider as VisualProvider
        old_model.generate(old, VisualProvider(empty=True))
        summary = old_io.saved_summary(old / 'scenes/scene01')
        self.assertIsNotNone(summary)
        new = self.base / 'new'
        prepared = io.repair_prepare(new, old)
        self.assertEqual(prepared['inherited_completed'], 1)
        backend = Provider()
        self.assertTrue(model.generate(new, backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls, [])
        self.assertEqual(io.saved_summary(new / 'scenes/scene01'), summary)


if __name__ == '__main__':
    unittest.main()
