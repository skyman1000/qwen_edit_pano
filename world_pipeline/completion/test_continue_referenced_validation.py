"""CPU regression tests against the saved ten-view run; no model calls."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT, read, write, sha
from . import continue_referenced_validation as run

AUDIT = ROOT / 'research/audits/referenced_validation10_continuation_20261108_001'
PREFLIGHT = AUDIT / 'preflight'


class ContinuationTests(unittest.TestCase):
    def test_original_inputs_and_frozen_model_are_verified(self):
        meta = run.check(PREFLIGHT)
        self.assertEqual(meta['scheduled_views'], 10)
        self.assertFalse(meta['observer_rerun'])
        self.assertEqual(meta['model'], run.model.KIND)

    def test_all_scheduled_views_retained_despite_one_failed_observer(self):
        _, records = run.classify(run.DEFAULT_SOURCE)
        self.assertEqual(len(records), 10)
        self.assertEqual(sum(r['eligible'] for r in records), 9)
        self.assertEqual(sum(r['empty_observation'] is True for r in records), 6)
        failed = [r for r in records if not r['eligible']]
        self.assertEqual(failed[0]['scene'], 'X7HyMhZNoso_9716d6efd8004e66b1ca7faf7ad86438')
        self.assertIn('Require completed observer2d', failed[0]['input_error'])

    def test_only_valid_inputs_staged_and_no_observed_objects_changed(self):
        source = run.DEFAULT_SOURCE / 'observations'
        staged = PREFLIGHT / 'eligible_observations'
        scenes = read(staged / 'suite.json')['scenes']
        self.assertEqual(len(scenes), 9)
        for scene in scenes:
            rel = Path('scenes') / scene['id'] / 'observation/qwen/observer3d/G_obs.json'
            self.assertEqual(sha(source / rel), sha(staged / rel))

    def test_report_keeps_pending_and_upstream_failure_distinct(self):
        result = run.report(PREFLIGHT)
        self.assertEqual((result['scheduled_views'], result['eligible_observations']), (10, 9))
        self.assertEqual(result['upstream_blocked'], 1)
        self.assertEqual(result['nonempty_observations'], 3)
        self.assertEqual(result['exported_worlds'], 0)
        self.assertEqual(result['attempted_worlds'], 0)
        rows = read(PREFLIGHT / 'evaluation_results.json')['records']
        self.assertEqual(sum(r['completion']['status'] == 'not_run' for r in rows), 9)
        self.assertEqual(sum(r['completion']['status'] == 'blocked_upstream' for r in rows), 1)
        self.assertEqual(result['manual_overall']['None'], 10)

    def test_empty_inventory_is_not_called_a_quality_pass(self):
        page = (PREFLIGHT / 'index.html').read_text()
        self.assertEqual(page.count('空观测：格式合格，漏检待核查'), 6)
        self.assertIn('上游失败，未调用补全', page)
        self.assertIn('未评分不计通过', page)

    def test_false_export_of_changed_observations_is_rejected(self):
        meta = read(PREFLIGHT / run.META)
        record = next(r for r in meta['records'] if r['eligible'] and r['observed'] > 0)
        sid = record['scene']
        with tempfile.TemporaryDirectory(prefix='caupano_continuation_test_') as tmp:
            root = Path(tmp)
            observed = read(PREFLIGHT / 'eligible_observations/scenes' / sid /
                            'observation/qwen/observer3d/G_obs.json')
            obs_path = root / 'eligible_observations/scenes' / sid / 'observation/qwen/observer3d/G_obs.json'
            obs_path.parent.mkdir(parents=True)
            write(obs_path, observed)
            full = deepcopy(observed); full['scope'] = 'full'
            full['objects'] = full['objects'][1:]
            folder = root / 'worlds/scenes' / sid / 'completion'
            (folder / 'world_01').mkdir(parents=True)
            write(folder / 'summary.json', dict(status='complete_needs_review', world_exported=True))
            write(folder / 'world_01/G_full.json', full)
            actual = run.completion_record(root, record)
            self.assertFalse(actual['world_exported'])
            self.assertEqual(actual['status'], 'invalid_export')

    def test_input_exception_does_not_suppress_other_scenes(self):
        real = run.model.base.observations.observed_source
        def probe(source, scene):
            if scene['id'].startswith('8194nk5LbLH_9bdde31'):
                raise ValueError('simulated one-scene input contract failure')
            return real(source, scene)
        with patch.object(run.model.base.observations, 'observed_source', side_effect=probe):
            _, records = run.classify(run.DEFAULT_SOURCE)
        self.assertEqual(len(records), 10)
        self.assertEqual(sum(r['eligible'] for r in records), 8)
        self.assertEqual(sum(not r['eligible'] for r in records), 2)

    def test_original_run_was_not_mutated(self):
        files = read(AUDIT / 'original_run_sha256.json')
        self.assertTrue(files)
        for p, digest in files.items():
            self.assertEqual(sha(p), digest, p)


if __name__ == '__main__': unittest.main()
