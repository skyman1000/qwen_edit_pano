"""CPU scheduling, isolation and timing-summary checks; no CUDA experiments."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from . import l40_probe as p
from . import train as t


class L40ProbeTests(unittest.TestCase):
    def test_schedule_covers_most_objects_and_longest_text_on_both_ranks(self):
        with tempfile.TemporaryDirectory() as td:
            rows=[]
            for i,(count,tokens) in enumerate([(2,2),(3,3),(1,20)]):
                file=Path(td)/f'{i}.safetensors'
                save_file(dict(entities=torch.zeros(tokens,4),global_embeddings=torch.zeros(5,4)),str(file))
                rows.append(dict(id=str(i),control_objects=[{}]*count,native_cache=str(file)))
            s=p.schedule(rows,2000,8)
            self.assertEqual(len(s['steps']),6)
            self.assertEqual([e['phase'] for e in s['steps']],
                ['warmup','normal','normal','normal','stress_max_objects','stress_max_text'])
            self.assertEqual(s['steps'][-2]['ids'],['1']*8)
            self.assertEqual(s['steps'][-1]['ids'],['2']*8)
            sampler=p.EpochSampler(3,0)
            self.assertEqual(s['steps'][1]['ids'],[rows[sampler.index(2001*8+j)]['id'] for j in range(8)])
            self.assertTrue(all(len(e['ids'])==8 for e in s['steps']))
            path=Path(td)/'schedule.json';path.write_text(json.dumps(s))
            self.assertEqual(t.benchmark_schedule(path,6,8,rows,2000),s)
            with self.assertRaises(ValueError):t.benchmark_schedule(path,0,8,rows,2000)
            with self.assertRaises(ValueError):t.benchmark_schedule(path,6,8,rows,2001)

    def test_command_has_discarded_mode_and_separate_output(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ck=root/'formal/checkpoint-step002000';ck.mkdir(parents=True)
            (ck/'COMPLETE.json').write_text('{"step":2000}')
            cmd=p.command(root/'probe',ck,dict(pack='/tmp/pack',rank=16,effective_batch=8),6,256)
            self.assertEqual(cmd[cmd.index('--nproc_per_node=2')],'--nproc_per_node=2')
            self.assertEqual(cmd[cmd.index('--output')+1],str(root/'probe/run'))
            self.assertEqual(cmd[cmd.index('--activation-storage')+1],'cpu')
            self.assertEqual(cmd[cmd.index('--benchmark-steps')+1],'6')
            self.assertEqual(cmd[cmd.index('--steps')+1],'2006')
            self.assertNotIn('--smoke',cmd)

    def test_summary_preserves_source_and_does_not_claim_full_run_certification(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ck=root/'formal/checkpoint-step002000';ck.mkdir(parents=True)
            for name in ('control.safetensors','optimizer.pt','config.json','COMPLETE.json'):(ck/name).write_text('original')
            out=root/'probe';(out/'run').mkdir(parents=True)
            phases=['warmup','normal','stress_max_objects'];steps=[dict(phase=v,ids=['x']*8) for v in phases]
            protocol=dict(checkpoint=str(ck),source_files=p.source_files(ck),resume_step=2000,optimizer_steps=3,
                schedule=dict(steps=steps,stress_samples={}))
            benchmark=dict(mean_seconds_per_step=180.,gpu='CPU_mock',gpu_total_gib=44.4,
                peak_allocated_gib=43.,peak_reserved_gib=43.5,minimum_post_step_free_gib=.4)
            (out/'run/BENCHMARK.json').write_text(json.dumps(benchmark))
            logs=[dict(benchmark_phase=v,samples=[dict(id='x')]*8,image_control_gradient=True,
                text_control_gradient=True) for v in phases]
            (out/'run/train_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in logs))
            with patch.object(p,'ROOT',root/'latest'):
                r=p.summarize(out,protocol,0)
            self.assertTrue(r['source_checkpoint_unchanged']);self.assertFalse(r['formal_training_performed'])
            self.assertFalse(r['full_run_certified']);self.assertTrue(r['tight_memory_margin'])
            self.assertAlmostEqual(r['estimated_remaining_to10000_days'],8000*180/86400)
            self.assertIsNone(t.latest(out/'run'))


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
