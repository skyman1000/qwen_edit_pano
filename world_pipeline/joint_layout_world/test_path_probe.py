"""Read-only observer regression, including realistic large-activation stress."""
import unittest

import torch

from ..oracle_memory import training_autocast
from . import test_runtime as fixture
from .path_probe import JointPathProbe


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_observer_does_not_change_outputs_and_detects_skip_scale(self):
        _,world,_,state=fixture.JointTests().setup();fixture.JointTests().opened(world)
        image=torch.randn(1,12,32).bfloat16()*1e6;time=torch.zeros(1,32).bfloat16()
        with torch.inference_mode(),training_autocast('cpu'):
            objects=world.encoder(*state);before=world.branches['0'](image,objects,time)
            observer=JointPathProbe(world)
            after=world.branches['0'](image,objects,time)
        for a,b in zip(before,after):torch.testing.assert_close(a,b,rtol=0,atol=0)
        row=observer.records['0'][0]
        self.assertGreater(row['image_skip_rms'],1000*row['image_ff_message_rms'])
        self.assertGreater(row['final_input_identical_fraction'],.99)
        self.assertLess(row['final_input_change_relative_to_skip'],1e-5)
        self.assertFalse(observer.active)
        observer.reset();self.assertEqual(observer.calls,dict.fromkeys(('0','2'),0))
        observer.close()

    def test_real_qwen_writeback_observation_preserves_prediction(self):
        model,world,kwargs,state=fixture.JointTests().setup();fixture.JointTests().opened(world)
        with torch.inference_mode(),training_autocast('cpu'):
            world.set_world(state);before=model(**kwargs)[0]
            observer=JointPathProbe(world,model)
            after=model(**kwargs)[0]
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        for key in ('0','2'):
            row=observer.records[key][0]
            self.assertGreater(row['base_block_output_rms'],0)
            self.assertTrue(0<=row['writeback_identical_fraction_sampled']<=1)
            self.assertGreater(row['delta_to_base_RMS_ratio_sampled'],0)
        self.assertFalse(observer.active or observer.base_cache)
        observer.close()


if __name__=='__main__':unittest.main()
