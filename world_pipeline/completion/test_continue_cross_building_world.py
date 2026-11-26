"""CPU regression tests: stdin-consuming children, schedule and cache preservation."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import continue_cross_building_world as continuation


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='continue_cross_CPU_')
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def test_original_loop_child_consumes_remaining_building_names(self):
        worker=shlex.quote(sys.executable)+' -c '+shlex.quote('import sys;print(repr(sys.stdin.read()))')
        script="items=$'A\\nB\\nC'\nwhile IFS= read -r b;do\n echo \"building=$b\"\n"+worker+'\ndone <<< "$items"\n'
        result=subprocess.run(['/bin/bash','-c',script],text=True,stdout=subprocess.PIPE,check=True)
        self.assertIn('building=A',result.stdout);self.assertNotIn('building=B',result.stdout)
        self.assertIn('B\\nC\\n',result.stdout)

    def fake_worker(self):
        p=self.root/'worker';journal=self.root/'worker.jsonl'
        p.write_text('#!'+sys.executable+'\nimport sys,json\nfrom pathlib import Path\n'
            +'with Path('+repr(str(journal))+').open("a") as f:f.write(json.dumps(dict(argv=sys.argv[1:],stdin=sys.stdin.read()))+"\\n")\n')
        p.chmod(0o755);return p,journal

    def test_worker_cannot_read_parent_schedule_in_existing_allocation(self):
        worker,journal=self.fake_worker()
        env=dict(os.environ,SLURM_JOB_ID='CPU-fixture',CUDA_VISIBLE_DEVICES='0',CAUPANO_QWEN_PYTHON=str(worker))
        # Supply a nonempty stdin to the orchestrating process deliberately.
        code='from pathlib import Path\nfrom qwen_edit_pano.world_pipeline.completion.continue_cross_building_world import run_stage\n'
        code+='for b in ["A","B","C","D","E","F","G"]:assert run_stage(Path('+repr(str(self.root))+'),b,"observer2d")==0\n'
        result=subprocess.run([sys.executable,'-c',code],input='B\nC\nD\nE\nF\nG\n',env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode,0,result.stdout)
        records=[json.loads(l) for l in journal.read_text().splitlines()]
        self.assertEqual(len(records),7);self.assertTrue(all(r['stdin']=='' for r in records))

    def test_srun_closes_input_and_all_seven_buildings_are_submitted(self):
        worker,journal=self.fake_worker()
        env=dict(os.environ,CAUPANO_QWEN_PYTHON=str(worker));env.pop('SLURM_JOB_ID',None)
        with patch.dict(os.environ,env,clear=True),patch.object(continuation.shutil,'which',return_value=str(worker)):
            for b in 'ABCDEFG':self.assertEqual(continuation.run_stage(self.root,b,'observer2d'),0)
        records=[json.loads(l) for l in journal.read_text().splitlines()]
        self.assertEqual(len(records),7)
        self.assertTrue(all('--input=none' in r['argv'] and r['stdin']=='' for r in records))

    def exercise_resume(self,failure=0):
        write(self.root/'plan.json',dict(unchanged='original frozen plan'))
        config=dict(buildings=list('ABCDEFG'));selected=[dict(id=b+'_view',building=b) for b in config['buildings']]
        before=(self.root/'plan.json').read_bytes();calls=[];recorded=[]
        def stage(root,b,phase):
            calls.append((b,phase));return failure if b=='B' and phase=='observer2d' else 0
        def report(root):return dict(scheduled=7,complete=6 if failure else 7)
        with patch.object(continuation.original,'check',return_value=(config,selected)),\
             patch.object(continuation,'building_complete',side_effect=lambda root,b,s:b=='A'),\
             patch.object(continuation,'run_stage',side_effect=stage),\
             patch.object(continuation.original,'record_exit',side_effect=lambda root,b,p,c:recorded.append((b,p,c))),\
             patch.object(continuation.original,'report',side_effect=report):
            result=continuation.resume(self.root)
        self.assertEqual((self.root/'plan.json').read_bytes(),before)
        self.assertFalse(any(b=='A' for b,p in calls))
        self.assertEqual({b for b,p in calls},set('BCDEFG'));return result,calls,recorded

    def test_completed_building_reused_six_remaining_run_without_resampling(self):
        code,calls,recorded=self.exercise_resume()
        self.assertEqual(code,0);self.assertEqual(len(calls),18);self.assertEqual(len(recorded),18)
        continuation.bind_entry(self.root)
        value=read(self.root/continuation.ENTRY);value['original_plan_sha256']='tampered';write(self.root/continuation.ENTRY,value)
        with self.assertRaisesRegex(ValueError,'changed'):continuation.bind_entry(self.root)

    def test_infrastructure_failure_stops_dependents_and_keeps_original_exit(self):
        code,calls,_=self.exercise_resume(17)
        self.assertEqual(code,17);self.assertNotIn(('B','observer3d'),calls);self.assertNotIn(('B','worlds'),calls)
        self.assertIn(('G','worlds'),calls)

    def test_hidden_gpu_allocation_fails_before_launch(self):
        with patch.dict(os.environ,SLURM_JOB_ID='fixture',CUDA_VISIBLE_DEVICES=''),\
             patch.object(continuation,'run_process') as launch:
            self.assertEqual(continuation.run_stage(self.root,'A','worlds'),2);launch.assert_not_called()


if __name__=='__main__':unittest.main()
