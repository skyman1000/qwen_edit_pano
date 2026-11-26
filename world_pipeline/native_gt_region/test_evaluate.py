"""CPU checks of the real PEFT loader and train/inference attention equivalence."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from diffusers import QwenImageTransformer2DModel
from peft import LoraConfig, get_peft_model_state_dict
from safetensors.torch import save_file

from . import data as d
from .evaluate import predicted_objects, supports, load_adapters, TrainedController
from .model import FullGTContext, TrainingProcessor, IMAGE, TEXT


def tiny():
    torch.manual_seed(14)
    return QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4, num_layers=2,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
        axes_dims_rope=(4, 6, 6), zero_cond_t=True)


class EvaluationTests(unittest.TestCase):
    def test_full_predicted_state_keeps_observed_and_rear_objects_and_excludes_generic(self):
        def obj(i, name, z, **extra):
            return dict(track_id=str(i), raw_category=name,
                center_local_m={'value': [0., 0., z], 'valid': True},
                size_aabb_local_m={'value': [1., 1., 1.], 'valid': True}, **extra)
        state = dict(frame='local_view_x_right_y_image_up_z_forward_metres', scene_gt_used=False,
            objects=[obj(1, 'chair', 2, local_evidence='visible'), obj(2, 'objects', -2, description='telephone'),
                obj(3, 'object', 3), obj(4, 'lamp', 2)])
        state['objects'][3]['center_local_m']['valid'] = False
        objects, excluded = predicted_objects(state)
        self.assertEqual([o['name'] for o in objects], ['chair', 'telephone'])
        self.assertEqual([x['id'] for x in excluded], ['3', '4'])
        support, _ = supports(objects, dict(height=128, padding_columns=1, projection_supersample=4))
        self.assertTrue(support[:, 0].any() and support[:, 1].any())
        self.assertEqual(support.shape, (8 * 18, 2))
        empty, _ = supports([], dict(height=128, padding_columns=1))
        self.assertEqual(empty.shape, (8 * 18, 0))

    def test_real_dual_adapter_load_CFG_switch_native_baseline_and_training_equivalence(self):
        source = tiny()
        source.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=IMAGE), adapter_name='pano')
        source.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=IMAGE + TEXT), adapter_name='control')
        with torch.no_grad():
            for name, p in source.named_parameters():
                if 'lora_B' in name: p.normal_(0, .05)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d.atomic_json(root / 'pano_config.json', dict(rank=2, lora_alpha=2, targets=IMAGE))
            save_file(get_peft_model_state_dict(source, adapter_name='pano'), str(root / 'adapter_resume.safetensors'))
            save_file(get_peft_model_state_dict(source, adapter_name='control'), str(root / 'control.safetensors'))
            model = tiny()
            load_adapters(model, dict(base_checkpoint=str(root), checkpoint=str(root),
                control_rank=2, control_alpha=2, pano_lora_scale=.5, control_scale=1.))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        global_emb = torch.randn(1, 5, 32, dtype=torch.bfloat16)
        features = [torch.randn(2, 32, dtype=torch.bfloat16), torch.randn(3, 32, dtype=torch.bfloat16)]
        support = torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=torch.bool)
        def ctx(): return FullGTContext(features, support, [1, 2], 4)
        inputs = dict(hidden_states=torch.randn(1, 8, 16), timestep=torch.tensor([.5]),
            img_shapes=[[(1, 2, 2), (1, 2, 2)]], return_dict=False)
        native_processors = dict(model.attn_processors)
        model.set_attn_processor({k: TrainingProcessor(v) for k, v in native_processors.items()})
        training_context = ctx(); text, _ = training_context.append(global_emb, None)
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            training_result = model(**inputs, encoder_hidden_states=text,
                attention_kwargs={'regional_context': training_context})[0]
        scale_references = {1.: training_result}
        for scale in (0., .5):
            for module in model.modules():
                if hasattr(module, 'scaling') and 'control' in module.scaling: module.set_scale('control', scale)
            context = ctx(); text, _ = context.append(global_emb, None)
            with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
                scale_references[scale] = model(**inputs, encoder_hidden_states=text,
                    attention_kwargs={'regional_context': context})[0]
        model.set_attn_processor(native_processors.copy())
        # Pure original attention with Panorama only is the no-state reference.
        for module in model.modules():
            if hasattr(module, 'scaling') and 'control' in module.scaling: module.set_scale('control', 0.)
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            reference = model(**inputs, encoder_hidden_states=global_emb)[0]
        def encode(prompt, image=None, **kwargs): return global_emb.clone(), None
        pipe = SimpleNamespace(transformer=model, encode_prompt=encode)
        controller = TrainedController(pipe, 'task', 1.)
        try:
            controller.reset(ctx())
            text, mask = pipe.encode_prompt(prompt='task')
            with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
                with model.cache_context('cond'):
                    self.assertTrue(all(m.scaling['control'] == 1. for m in controller.layers))
                    actual = model(**inputs, encoder_hidden_states=text, encoder_hidden_states_mask=mask)[0]
                with model.cache_context('uncond'):
                    self.assertTrue(all(m.scaling['control'] == 0. for m in controller.layers))
                    negative = model(**inputs, encoder_hidden_states=global_emb)[0]
            torch.testing.assert_close(actual, training_result, rtol=0, atol=0)
            torch.testing.assert_close(negative, reference, rtol=0, atol=0)
            # Zero learned weights must retain regional entity tokens/routing.
            for scale in (0., .5):
                controller.scale = scale; controller.reset(ctx())
                text, mask = pipe.encode_prompt(prompt='task')
                self.assertEqual(text.shape[1], 10)
                with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16), model.cache_context('cond'):
                    self.assertTrue(all(m.scaling['control'] == scale for m in controller.layers))
                    result = model(**inputs, encoder_hidden_states=text, encoder_hidden_states_mask=mask)[0]
                self.assertEqual(controller.calls['regional_cond'], 2)
                torch.testing.assert_close(result, scale_references[scale], rtol=0, atol=0)
            self.assertFalse(torch.equal(scale_references[0.], reference))
            controller.reset(None)
            text, mask = pipe.encode_prompt(prompt='task')
            self.assertEqual(text.shape[1], 5)
            with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16), model.cache_context('cond'):
                baseline = model(**inputs, encoder_hidden_states=text)[0]
            torch.testing.assert_close(baseline, reference, rtol=0, atol=0)
        finally: controller.close()
        self.assertIs(pipe.encode_prompt, encode)
        self.assertEqual(model.attn_processors, native_processors)


if __name__ == '__main__':
    torch.set_num_threads(2); unittest.main()
