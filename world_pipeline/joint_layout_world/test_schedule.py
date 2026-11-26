"""Real tiny native/joint branches: both CFG calls, boundaries, reset, errors."""
from types import SimpleNamespace
import unittest

import torch

from ..grounded_world.cfg_policy import world_cfg_policy
from ..native_world import test_runtime as native_tests
from . import test_runtime as joint_tests
from .schedule import WorldSchedule


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_early_full_off_two_cfg_and_reset_for_both_architectures(self):
        for fixture in (native_tests.NativeTests(),joint_tests.JointTests()):
            model,w,kw,state,*_=fixture.setup()
            if isinstance(fixture,native_tests.NativeTests):
                for b in w.branches.values():b.gate.data.fill_(.1)
            else:fixture.opened(w)
            counts=dict.fromkeys(w.branches,0)
            def counter(key):
                def count(*args):counts[key]+=1
                return count
            handles=[b.register_forward_hook(counter(k)) for k,b in w.branches.items()]
            with torch.inference_mode():
                w.set_world(None);baseline=model(**kw)[0]
                for enabled in (1,4,0,1):
                    counts.update(dict.fromkeys(counts,0));w.clear_context()
                    with WorldSchedule(w,state if enabled else None,steps=4,enabled_steps=enabled) as schedule:
                        with world_cfg_policy(model,w,'both') as calls:
                            for step in range(4):
                                for branch in ('cond','uncond'):
                                    with model.cache_context(branch):value=model(**kw)[0]
                                    if step>=enabled:torch.testing.assert_close(value,baseline,rtol=0,atol=0)
                                latents=torch.ones(1);payload=dict(latents=latents)
                                self.assertIs(schedule(SimpleNamespace(num_timesteps=4),step,None,payload),payload)
                                self.assertIs(payload['latents'],latents)
                        self.assertEqual(calls,dict(policy='both',cond=4,uncond=4,disabled_uncond=0))
                    self.assertTrue(all(v==2*enabled for v in counts.values()))
                    self.assertIsNone(w.current)
            for h in handles:h.remove()

    def test_error_restores_context_and_wrong_step_count_rejected(self):
        world=SimpleNamespace(current='saved')
        world.set_world=lambda x:setattr(world,'current',x)
        with self.assertRaises(ValueError):
            with WorldSchedule(world,'state',28,9) as schedule:
                schedule(SimpleNamespace(num_timesteps=27),0,None,{})
        self.assertEqual(world.current,'saved')
        with self.assertRaises(ValueError):
            with WorldSchedule(world,'state',28,9):pass
        self.assertEqual(world.current,'saved')
        with self.assertRaises(ValueError):WorldSchedule(world,'state',28,29)


if __name__=='__main__':unittest.main()
