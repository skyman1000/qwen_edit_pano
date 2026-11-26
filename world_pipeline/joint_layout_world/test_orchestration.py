"""CPU fixtures: region cache lineage and driver fresh/resume separation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from ..build_polished_world import atomic_json, read
from . import data as d, run


class OrchestrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_cpu_regions_reuse_reject_stale_policy_and_preserve_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);source=folder/'source.npz';pack=folder/'pack';pack.mkdir()
            (pack/'samples.jsonl').write_text('fixture')
            ids=np.zeros((512,1024),dtype=np.int32);ids[:2]=1;valid=ids>0
            np.savez_compressed(source,instance=ids,object_loss_valid=valid)
            initial=source.read_bytes()
            row=dict(id='fixture',objects=[dict(instance_id='1',category_id=22)],
                object_region_supervision=dict(path=str(source)),condition_cache=str(folder/'condition'),
                posterior_cache=str(folder/'posterior'))
            for key in ('condition_cache','posterior_cache'):Path(row[key]).touch()
            plan=dict(height=1024,val_count=923)
            with patch.object(d,'REGIONS',folder/'regions'),patch.object(d,'inputs',return_value=(plan,[row])), \
                 patch.object(d.native,'DEFAULT_PACK',pack),patch.object(d.native,'check_condition'), \
                 patch.object(d.native,'check_posterior'):
                d.prepare();path=d.region_path(row);before=path.stat().st_mtime_ns
                self.assertAlmostEqual(float(load_file(str(path))['weights'].mean()),1.)
                d.prepare();self.assertEqual(path.stat().st_mtime_ns,before)
                d.check(folder/'check')
                self.assertEqual(source.read_bytes(),initial)
                with patch.object(d,'POLICY',dict(d.POLICY,minimum_pixels_at_512x1024=65)):
                    with self.assertRaises(ValueError):d.prepare()

    def test_driver_smoke_is_independent_formal_and_resume_skips_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            project=Path(tmp);root=project/'qwen_edit_pano/outputs/joint_fixture';calls=[]
            def config(plan,smoke):return dict(version=d.VERSION,smoke=smoke)
            def execute(command,check):
                calls.append(command)
                output=Path(command[command.index('--output')+1]);output.mkdir(parents=True)
                smoke='--smoke' in command;step=3 if smoke else int(command[command.index('--steps')+1])
                ckpt=output/f'checkpoint-step{step:06d}';ckpt.mkdir()
                for name in ('world.safetensors','optimizer.pt'):(ckpt/name).touch()
                atomic_json(ckpt/'config.json',config({},smoke))
                atomic_json(ckpt/'COMPLETE.json',dict(version=d.VERSION,step=step,optimizer_step=step))
                if smoke:
                    atomic_json(ckpt/'SMOKE_COMPLETE.json',dict(version=d.VERSION,config=config({},True),optimizer_step=3,
                        **dict.fromkeys(('both_ranks_passed','zero_output_baseline_exact','output_starts_learning',
                            'encoder_gradient','geometry_gradient','layout_carry_gradient','base_frozen',
                            'replica_parameters_equal','fresh_initialization','value_generation_gradient'),True)))
            def invoke(steps):
                with patch('sys.argv',['run','--root',str(root),'--steps',str(steps)]):run.main()
            with patch.object(run,'ROOT',project),patch.object(d,'inputs',return_value=({},[])), \
                 patch.object(d,'configuration',side_effect=config),patch.object(d,'check'), \
                 patch.object(run.subprocess,'run',side_effect=execute):
                invoke(6)
                self.assertEqual(len(calls),2);self.assertIn('--smoke',calls[0])
                self.assertNotIn('--resume',calls[1]);self.assertNotIn('--smoke',calls[1])
                self.assertEqual(read(root/'FINISHED.json')['target'],6)
                invoke(6);self.assertEqual(len(calls),2)
                invoke(8);self.assertEqual(len(calls),3)
                self.assertIn('--resume',calls[2]);self.assertNotIn('--smoke',calls[2])
                resume=calls[2][calls[2].index('--resume')+1]
                self.assertIn('/train/',resume);self.assertTrue(resume.endswith('checkpoint-step000006'))
                self.assertEqual(read(root/'FINISHED.json')['target'],8)


if __name__=='__main__':unittest.main()
