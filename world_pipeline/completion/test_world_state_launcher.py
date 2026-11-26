"""Launcher control flow only: synthetic scheduler; never allocate a GPU."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from ..common import ROOT


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='caupano_launcher_')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.calls = self.base / 'calls.jsonl'
        self.run_root = self.base / 'world'
        self.logs = []
        shim = self.base / 'python-shim'
        shim.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
action = args[args.index('-m') + 2]
root = pathlib.Path(args[args.index('--root') + 1])
with open(os.environ['LAUNCH_TEST_CALLS'], 'a') as f:
    f.write(json.dumps(action) + '\\n')
if action == 'generate':
    raise RuntimeError('A launcher test must never call a real generator')
if action == 'prepare':
    if os.environ.get('LAUNCH_TEST_PREPARE_FAIL'):
        print('synthetic preparation failure', flush=True)
        sys.exit(19)
    root.mkdir(parents=True)
    (root / 'prepared').write_text('test fixture only')
if action == 'check' and not (root / 'prepared').exists():
    sys.exit(23)
if action == 'report':
    (root / 'index.html').write_text('test fixture only')
    sys.exit(int(os.environ.get('LAUNCH_TEST_REPORT_EXIT', '0')))
''')
        shim.chmod(0o755)
        scheduler = self.base / 'srun'
        scheduler.write_text('''#!/usr/bin/env bash
echo "synthetic scheduler exit=${LAUNCH_TEST_SRUN_EXIT:-0}"
exit "${LAUNCH_TEST_SRUN_EXIT:-0}"
''')
        scheduler.chmod(0o755)
        self.env = dict(os.environ, CAUPANO_QWEN_PYTHON=str(shim),
                        PATH=str(self.base) + os.pathsep + os.environ['PATH'],
                        LAUNCH_TEST_CALLS=str(self.calls))
        for key in ('SLURM_JOB_ID', 'CUDA_VISIBLE_DEVICES'):
            self.env.pop(key, None)

    def invoke(self, *args, **extra_env):
        result = subprocess.run(['bash', 'qwen_edit_pano/scripts/launch_world_state.sh', *map(str, args)],
                                cwd=ROOT, env=dict(self.env, **extra_env),
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=30)
        log_line = next(line for line in result.stdout.splitlines() if line.startswith('launch_log='))
        log = ROOT / log_line.split('=', 1)[1]
        self.assertTrue(log.exists(), result.stdout)
        self.assertNotIn(log, self.logs)
        self.logs.append(log)
        status = dict(line.split('=', 1) for line in Path(str(log) + '.status').read_text().splitlines())
        self.assertEqual(int(status['exit_status']), result.returncode)
        return result, status

    def actions(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def test_preparation_failure_is_logged_before_output_exists(self):
        result, status = self.invoke('prepare', self.run_root, LAUNCH_TEST_PREPARE_FAIL='1')
        self.assertEqual(result.returncode, 19)
        self.assertEqual(status['phase'], 'prepare')
        self.assertIn('synthetic preparation failure', result.stdout)
        self.assertFalse(self.run_root.exists())
        self.assertEqual(self.actions(), ['prepare'])

    def test_prepare_and_resume_do_not_prepare_twice_or_mask_scheduler_failure(self):
        result, status = self.invoke('prepare', self.run_root)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(status['phase'], 'prepared')
        result, status = self.invoke('resume', self.run_root,
                                    LAUNCH_TEST_SRUN_EXIT='13', LAUNCH_TEST_REPORT_EXIT='1')
        self.assertEqual(result.returncode, 13)
        self.assertEqual(status['generation_exit'], '13')
        self.assertEqual(status['report_exit'], '1')
        self.assertEqual(self.actions(), ['prepare', 'check', 'check', 'report'])
        self.assertIn('synthetic scheduler exit=13', (self.run_root / 'generate.log').read_text())

    def test_report_failure_after_scheduler_success_is_nonzero(self):
        result, status = self.invoke('run', self.run_root, LAUNCH_TEST_REPORT_EXIT='7')
        self.assertEqual(result.returncode, 7)
        self.assertEqual(status['phase'], 'report_incomplete')
        self.assertEqual(status['generation_exit'], '0')
        self.assertEqual(self.actions(), ['prepare', 'check', 'report'])

    def test_existing_cpu_allocation_does_not_submit_nested_job(self):
        result, status = self.invoke('run', self.run_root, SLURM_JOB_ID='synthetic-cpu-job', CUDA_VISIBLE_DEVICES='')
        self.assertEqual(result.returncode, 2)
        self.assertEqual(status['phase'], 'existing_allocation')
        self.assertEqual(self.actions(), ['prepare', 'check'])
        self.assertFalse((self.run_root / 'generate.log').exists())

    def test_invalid_arguments_have_a_log(self):
        result, status = self.invoke('unknown')
        self.assertEqual(result.returncode, 2)
        self.assertEqual(status['phase'], 'arguments')
        self.assertEqual(self.actions(), [])


if __name__ == '__main__':
    unittest.main()
