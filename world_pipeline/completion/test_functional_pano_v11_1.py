"""Evidence identity regressions and CPU recovery through the real world exporter."""
from copy import deepcopy
from pathlib import Path
import unittest

from ..common import read, sha
from . import functional_pano_abduction_v11_1 as evidence
from . import functional_pano_contracts_v11 as c
from . import functional_pano_io_v11 as old_io
from . import functional_pano_io_v11_1 as io
from . import functional_pano_world_v11 as old_model
from . import functional_pano_world_v11_1 as model
from . import functional_pano_reporting_v11_1 as reporting
from . import test_functional_pano_v11 as fixture


def visual_only():
    value = fixture.functional(True)
    for row in value['visual_basis']:
        del row['observed_ids']
    for row in value['activity_groups']:
        del row['observed_anchor_ids']
    return value


class Provider(fixture.Provider):
    def ask(self, image, prompt, path, **kwargs):
        if Path(path).stem == 'functional_organization' and self.empty:
            self.calls.append('functional_organization')
            assert image is not None
            assert 'observed_instance_ids' in prompt
            return visual_only()
        return super().ask(image, prompt, path, **kwargs)


class EvidenceTests(unittest.TestCase):
    def test_original_cues_survive_empty_registry_without_creating_instances(self):
        observed = fixture.old_fixture.observed(True)
        raw = visual_only()
        canonical = evidence.decode(raw, observed)
        self.assertEqual(canonical, fixture.functional(True))
        self.assertNotIn('observed_ids', raw['visual_basis'][0])
        self.assertEqual(observed['objects'], [])

    def test_input_container_name_is_rejected_not_silently_dropped(self):
        observed = fixture.old_fixture.observed(True)
        bad = fixture.functional(True)
        bad['visual_basis'][0]['observed_ids'] = ['B']
        bad['activity_groups'][0]['observed_anchor_ids'] = ['B']
        with self.assertRaisesRegex(ValueError, 'Evidence must use exact'):
            c.functional_answer(bad, observed)
        with self.assertRaises(ValueError):
            evidence.decode(bad, observed)
        self.assertEqual(bad['visual_basis'][0]['observed_ids'], ['B'])

    def test_registered_and_unregistered_image_cues_are_distinct(self):
        observed = fixture.old_fixture.observed()
        value = fixture.functional()
        self.assertEqual(evidence.decode(value, observed), value)
        value['visual_basis'].append(dict(observed_ids=[], cue='original visible doorway missed by detector'))
        evidence.decode(value, observed)
        value['visual_basis'][0]['observed_ids'] = ['B']
        with self.assertRaisesRegex(ValueError, 'obs_000'):
            evidence.decode(value, observed)


class PipelineTests(unittest.TestCase):
    source = fixture.PipelineTests.source
    setUp = fixture.PipelineTests.setUp

    def test_empty_registry_reaches_furnished_world_and_actual_ERP_gallery(self):
        source = self.source(True)
        root = self.base / 'run'
        io.prepare(root, source)
        backend = Provider(empty=True)
        result = reporting.generate_and_report(root, self.base / 'report', backend)
        self.assertEqual(result['exported'], 1)
        self.assertEqual(backend.calls, ['functional_organization', 'joint_world_configuration', 'compiled_world_review'])
        self.assertEqual(result['records'][0]['observed'], 0)
        self.assertEqual(result['records'][0]['new'], 4)
        folder = root / 'scenes/scene01/completion'
        accepted = read(folder / 'calls/functional_organization.accepted.json')['value']
        self.assertNotIn('observed_ids', accepted['visual_basis'][0])
        trace = read(folder / 'world_01/scm_trace.json')
        self.assertEqual(trace['values']['F'], fixture.functional(True))
        self.assertEqual(trace['original_evidence']['rgb_sha256'], sha(root / 'scenes/scene01/observation/input.png'))
        self.assertFalse(trace['hidden_configuration_used_original_RGB'])
        gallery = self.base / 'report/gallery/scene01'
        self.assertEqual(read(gallery / 'visual_validation.json')['erp_dimensions'], [1600, 800])
        self.assertTrue((gallery / 'scene_3d.html').exists())

    def test_new_protocol_checkpoints_resume_without_repeating_accepted_mechanisms(self):
        source = self.source(True)
        root = self.base / 'run'
        io.prepare(root, source)
        first = model.generate(root, Provider(empty=True, fail='compiled_world_review'))
        self.assertEqual(first['status'], 'partial_or_failed')
        backend = Provider(empty=True)
        self.assertTrue(model.generate(root, backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls, ['compiled_world_review'])

    def test_repair_preserves_completed_world_and_makes_no_model_calls(self):
        source = self.source()
        old = self.base / 'old'
        old_io.prepare(old, source)
        old_model.generate(old, fixture.Provider())
        summary = old_io.saved_summary(old / 'scenes/scene01')
        new = self.base / 'new'
        result = io.repair_prepare(new, old)
        self.assertEqual((result['inherited_completed'], result['pending']), (1, 0))
        backend = Provider(fail='functional_organization')
        self.assertEqual(model.generate(new, backend)['records'][0], dict(scene='scene01', **summary))
        self.assertEqual(backend.calls, [])
        for name in summary['output_files']:
            self.assertEqual((old / 'scenes/scene01/completion/world_01' / name).read_bytes(),
                             (new / 'scenes/scene01/completion/world_01' / name).read_bytes())
        old_io.check(old)

    def test_repair_reproduced_B_failure_archives_draft_then_uses_new_visual_mechanism(self):
        source = self.source(True)
        old = self.base / 'old'
        old_io.prepare(old, source)
        bad = fixture.functional(True)
        bad['visual_basis'][0]['observed_ids'] = ['B']
        bad['activity_groups'][0]['observed_anchor_ids'] = ['B']

        class OldFailure:
            def ask(self, image, prompt, path, **kwargs):
                if Path(path).stem.endswith('_edits'):
                    return dict(edits=[dict(path=[], value=deepcopy(bad))])
                return deepcopy(bad)

        failed = old_model.generate(old, OldFailure())['records'][0]
        self.assertIn('available=[]', failed['error'])
        error_file = old / 'scenes/scene01/completion/last_failure.json'
        before = error_file.read_bytes()
        new = self.base / 'new'
        prepared = io.repair_prepare(new, old)
        self.assertEqual((prepared['inherited_completed'], prepared['pending']), (0, 1))
        self.assertEqual((new / 'scenes/scene01/prior_completion/last_failure.json').read_bytes(), before)
        backend = Provider(empty=True)
        self.assertTrue(model.generate(new, backend)['records'][0]['world_exported'])
        self.assertEqual(len(backend.calls), 3)
        self.assertEqual(error_file.read_bytes(), before)
        old_io.check(old)


if __name__ == '__main__':
    unittest.main()
