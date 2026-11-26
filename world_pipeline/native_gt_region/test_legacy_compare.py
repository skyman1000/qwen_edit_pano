"""CPU tests for old-state matching and isolated real World/Qwen inference."""
import copy
import unittest

import torch
from peft import LoraConfig

from . import legacy_compare as old
from .test_evaluate import tiny
from .model import IMAGE
from ..id_binding_world.runtime import WorldBranch
from ..object_world.data import tensorize
from ..grounded_world.cfg_policy import world_cfg_policy
from ..scaled_world.binding import apply_scale, check_scale


class LegacyComparisonTests(unittest.TestCase):
    def test_matched_state_keeps_original_ID_geometry_validity_and_order(self):
        objs = [dict(instance_id=str(i), category_id=category, center_local_m=[float(i), 0., 2.],
            size_aabb_local_m=[1., 1., 1.], center_valid=True, size_valid=True)
            for i, category in [(1, 3), (2, 39), (3, 5)]]
        row = dict(id='synthetic', objects=objs); unchanged = copy.deepcopy(row)
        current = [dict(id=o['instance_id'], category_id=o['category_id'],
            center_local_m=o['center_local_m'], size_aabb_local_m=o['size_aabb_local_m']) for o in (objs[2], objs[0])]
        matched = old.matched_row(row, current)
        self.assertEqual(row, unchanged)
        self.assertEqual(matched['objects'], [objs[0], objs[2]])
        categories, geometry, mask = tensorize(matched)
        self.assertEqual(categories.tolist(), [[0, 3, 5]])
        self.assertEqual(mask.tolist(), [[True, True, True]])
        self.assertEqual(geometry[0, 1, :6].tolist(), [1., 0., 2., 1., 1., 1.])
        bad = copy.deepcopy(current); bad[0]['center_local_m'] = [0., 0., 0.]
        with self.assertRaises(ValueError): old.matched_row(row, bad)

    def test_old_World_isolated_from_new_LoRA_and_uses_both_CFG_branches(self):
        model = tiny().requires_grad_(False).eval()
        model.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=IMAGE), adapter_name='pano')
        apply_scale(model, .5, 'pano')
        self.assertEqual(set(model.peft_config), {'pano'}); check_scale(model, .5, 'pano')
        processors = dict(model.attn_processors)
        world = WorldBranch(32, (0, 1), 8, binding_block=1).requires_grad_(False).eval()
        world.attach(model)
        self.assertEqual(model.attn_processors, processors)  # No regional processor.
        inputs = dict(hidden_states=torch.randn(1, 12, 16), encoder_hidden_states=torch.randn(1, 5, 32),
            timestep=torch.tensor([.5]), img_shapes=[[(1, 2, 4), (1, 2, 2)]], return_dict=False)
        row = dict(objects=[dict(category_id=3, center_local_m=[0., 0., -2.],
            size_aabb_local_m=[1., 1., 1.], center_valid=True, size_valid=True)])
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            world.set_world(None); baseline = model(**inputs)[0]
            world.set_world(tensorize(row)); zero_gate = model(**inputs)[0]
            torch.testing.assert_close(baseline, zero_gate, rtol=0, atol=0)
            for branch in world.branches.values(): branch.gate.fill_(.5)
            current = world.current
            with world_cfg_policy(model, world, 'both') as calls:
                for name in ('cond', 'uncond'):
                    with model.cache_context(name):
                        self.assertIs(world.current, current)
                        result = model(**inputs)[0]
                        self.assertTrue(torch.isfinite(result).all())
                        self.assertFalse(torch.equal(baseline, result))
            self.assertEqual(calls, dict(policy='both', cond=1, uncond=1, disabled_uncond=0))
            world.clear_context(); restored = model(**inputs)[0]
            torch.testing.assert_close(restored, baseline, rtol=0, atol=0)


if __name__ == '__main__':
    torch.set_num_threads(2); unittest.main()
