"""CPU: actual native observation, strict architectures, isolated render driver."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from . import evaluate as e
from .test_runtime import NativeTests
from ..id_binding_world.runtime import WorldBranch as IDWorld
from ..oracle_memory import training_autocast
from ..grounded_world.continue_train import predict
from ..build_polished_world import atomic_json


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_actual_native_probe_does_not_change_output_and_matches_uniform_math(self):
        model,world,kwargs,state,labels=NativeTests().setup()
        attn=model.transformer_blocks[2].attn
        with torch.no_grad():
            attn.norm_q.weight.zero_()  # Actual side Q=0 => uniform over 3 tokens.
            for branch in world.branches.values():branch.gate.fill_(.1)
        with torch.inference_mode(),training_autocast('cpu'):
            expected=predict(model,world,state,kwargs,64)
            probe=e.NativeSamplingProbe(world,attn)
            probe.reset(labels,state[0])
            for _ in range(2):
                actual=predict(model,world,state,kwargs,64)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(probe.calls,2);self.assertEqual(len(probe.records),2)
        for record in probe.records:
            self.assertAlmostEqual(record['coverage'],math.log(3),places=6)
            self.assertAlmostEqual(record['concentration'],-math.log(2/3),places=6)
            self.assertAlmostEqual(record['positive_target_attention_mean'],1/3,places=6)
            self.assertEqual(record['positive_correct_instance_token_top1'],0)
        self.assertEqual(world._losses,[])  # Observer labels NEVER entered World.
        probe.reset(None)
        with torch.inference_mode(),training_autocast('cpu'):predict(model,world,state,kwargs,64)
        self.assertEqual(probe.calls,0);probe.close()

    def test_factory_loads_different_architectures_without_key_reinterpretation(self):
        _,native,_,_,_=NativeTests().setup()
        config=dict(blocks=[0,2],binding_block=2,rank=4,connector_rank=4,geometry_width=16)
        restored=e.make_world('native10000',native.state_dict(),config)
        for n,v in native.state_dict().items():
            torch.testing.assert_close(v,restored.state_dict()[n],rtol=0,atol=0)
        old=IDWorld(3072)
        e.make_world('A10000',old.state_dict())
        e.make_world('binding10000',old.state_dict())
        with self.assertRaises(KeyError):e.make_world('native10000',old.state_dict(),config)

    def test_standalone_bf16_pipeline_forward_without_outer_autocast(self):
        model,world,kwargs,state,_=NativeTests().setup()
        for branch in world.branches.values():branch.gate.data.fill_(.1)
        with torch.inference_mode():
            world.set_world(state)
            actual=model(**kwargs)[0]
            with training_autocast('cpu'):
                world.set_world(state)
                expected=model(**kwargs)[0]
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_driver_three_sequential_workers_same_protocol_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);output=root/'evaluation'
            arms=dict(A10000='/old/A',binding10000='/old/binding',native10000='/new/native')
            cases=[dict(id=f'case{i}',split='val',seed=i) for i in range(6)]
            protocol=dict(version=e.PANEL_VERSION,arms=arms,cases=cases,height=64,width=128)
            calls=[];execution=dict(device='CPU fixture, not actual GPU',device_uuid='fixture')
            def fake_worker(command,check):
                self.assertTrue(check)
                self.assertIn('qwen_edit_pano.world_pipeline.native_world.evaluate',command)
                self.assertNotIn('train',command)
                arm=command[command.index('--worker-arm')+1];calls.append(arm)
                self.assertEqual(json.loads((output/'PROTOCOL.json').read_text()),protocol)
                atomic_json(output/'EXECUTION.json',execution)
                for case in cases:
                    directory=output/case['id'];directory.mkdir(exist_ok=True)
                    Image.new('RGB',(128,64)).save(directory/(arm+'.png'))
                    atomic_json(directory/(arm+'.json'),dict(**e.expected_record(protocol,case,arm),execution=execution,
                        branch_calls=dict(policy='both',cond=28,uncond=28,disabled_uncond=0),sampling_attention=[]))
            with patch.object(e,'prepare',return_value=({}, {}, protocol)),\
                 patch.object(e.subprocess,'run',side_effect=fake_worker),\
                 patch.object(e,'summarize') as summarize,patch.object(e,'quality_views'):
                e.run(root,output,True);self.assertEqual(calls,[])
                e.run(root,output);self.assertEqual(calls,list(arms));self.assertEqual(summarize.call_count,1)
                e.run(root,output);self.assertEqual(calls,list(arms))
                # The shared reader rejects a checkpoint/seed changed in-place.
                saved=output/'case0/native10000.json';meta=json.loads(saved.read_text());meta['seed']=999
                atomic_json(saved,meta)
                with self.assertRaises(ValueError):e.checked_pending(output,protocol)
            complete=json.loads((output/'NATIVE_EVALUATION_COMPLETE.json').read_text())
            self.assertEqual(complete['images'],18);self.assertFalse(complete['training'])


if __name__=='__main__':unittest.main()
