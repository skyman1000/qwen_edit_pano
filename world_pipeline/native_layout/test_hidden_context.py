"""CPU tests of hidden-only selection, native VL text slicing and Qwen routing."""
import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from diffusers import QwenImageTransformer2DModel
from transformers import BatchFeature, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from qwen_edit_pano.circular import pad_columns
from qwen_edit_pano.paired_circular import install_circular_padding
from . import hidden_context as run
from .hidden_attention import compile_hidden, local_footprint, text_tail, encode_local_entities, HiddenContext
from .regional_attention import RegionalController


def fixture():
    def obj(oid, center, evidence):
        return dict(track_id=oid, description='chair', center_local_m=dict(value=center, valid=True),
            size_aabb_local_m=dict(value=[.5, .5, .5], valid=True), local_evidence=evidence)
    state = dict(frame='local_view_x_right_y_image_up_z_forward_metres', scene_gt_used=False, objects=[
        obj('new_but_visible', [0, 0, 3], 'visible'),
        obj('obs_but_unobserved', [0, 0, -3], 'unobserved'),
        obj('unobserved_inside_view', [0, 0, 3], 'unobserved')])
    return state, [dict(id=x['track_id'], code=str(i)) for i, x in enumerate(state['objects'])]


class HiddenTests(unittest.TestCase):
    def test_evidence_not_id_prefix_and_local_footprint_exclusion(self):
        state, labels = fixture(); before = copy.deepcopy(state)
        objects, support, local, report = compile_hidden(state, labels, 32, 64, 1, 90, (1024, 1024))
        self.assertEqual(state, before)
        self.assertEqual([x['id'] for x in objects], ['obs_but_unobserved'])
        self.assertEqual(report['visible_objects_excluded'], ['new_but_visible'])
        self.assertEqual(report['projection'][1]['reason'], 'no_projected_support_outside_Local')
        self.assertFalse(support[local].any())
        grid = local.reshape(32, 66)
        self.assertTrue(grid[16, 33]); self.assertFalse(grid[0, 33])
        self.assertFalse(grid[:, 0].any() or grid[:, -1].any())
        self.assertTrue(torch.equal(support.reshape(32, 66, 1)[:, 0], support.reshape(32, 66, 1)[:, -2]))
        narrower = local_footprint(32, 64, 1, 60, (1024, 1024))
        self.assertLess(narrower.sum(), local.sum())

    def test_all_observed_has_zero_condition_columns(self):
        state, labels = fixture()
        for obj in state['objects']: obj['local_evidence'] = 'visible'
        objects, support, local, report = compile_hidden(state, labels, 4, 8, 1, 90, (1024, 1024))
        self.assertEqual(objects, []); self.assertEqual(support.shape, (40, 0))
        self.assertEqual(report['conditioned_objects'], 0)
        run.r.validate_routing(dict(blocks=60, conditioned_objects=0,
            actual_processor_calls=dict(native_cond=1680, native_uncond=1680)), 'hidden_context', 28)

    def test_native_vl_text_tail_has_no_image_tokens_and_retains_original_offset(self):
        inputs = BatchFeature(data=dict(input_ids=torch.tensor([[1, 2, 88, 88, 99, 11, 12, 13]]),
            attention_mask=torch.ones(1, 8, dtype=torch.long), pixel_values=torch.ones(1, 3),
            image_grid_thw=torch.tensor([[1, 2, 2]])))
        hidden = inputs.input_ids[..., None].float().repeat(1, 1, 32)
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 99)
        features, offset = text_tail(inputs, hidden, tokenizer, 2)
        self.assertEqual(offset, 3)
        self.assertTrue(torch.equal(features[:, 0], torch.tensor([11., 12., 13.])))
        calls = []
        def process(**kwargs): calls.append(kwargs); return inputs
        def encode(**kwargs):
            self.assertIn('pixel_values', kwargs); self.assertIn('image_grid_thw', kwargs)
            return SimpleNamespace(last_hidden_state=hidden)
        pipe = SimpleNamespace(processor=process, tokenizer=tokenizer, text_encoder=SimpleNamespace(model=encode),
            prompt_template_encode='{}', prompt_template_encode_start_idx=2,
            image_processor=SimpleNamespace(resize=lambda image, height, width: image.resize((width, height))))
        case = dict(objects=[dict(id='hidden', name='chair')])
        encoded, metadata = encode_local_entities(pipe, case, 'FIXED EXPANSION', Image.new('RGB', (64, 64)), 'cpu')
        self.assertEqual(len(calls[0]['images']), 1)
        self.assertIn('FIXED EXPANSION\nInclude one chair in the unseen surroundings.', calls[0]['text'][0])
        self.assertEqual(encoded[0][1], offset)
        self.assertFalse(metadata[0]['visual_tokens_appended'])

    def test_real_tiny_qwen_vl_image_context_matches_native_last_hidden_features(self):
        torch.manual_seed(42)
        config = Qwen2_5_VLConfig(text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            rope_scaling=dict(rope_type='default', mrope_section=[2, 1, 1])),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                patch_size=2, temporal_patch_size=1, spatial_merge_size=2, out_hidden_size=32,
                window_size=8, fullatt_block_indexes=[0]),
            image_token_id=4, video_token_id=5, vision_start_token_id=2, vision_end_token_id=3)
        encoder = Qwen2_5_VLForConditionalGeneration(config).eval().requires_grad_(False)
        inputs = BatchFeature(data=dict(input_ids=torch.tensor([[1, 2, 4, 3, 10, 11, 12]]),
            attention_mask=torch.ones(1, 7, dtype=torch.long), pixel_values=torch.randn(4, 12),
            image_grid_thw=torch.tensor([[1, 2, 2]])))
        with torch.no_grad():
            direct = encoder.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
            native = encoder(**inputs, use_cache=False, output_hidden_states=True, return_dict=True).hidden_states[-1]
        torch.testing.assert_close(direct, native)
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 3)
        feature, offset = text_tail(inputs, direct, tokenizer, 2)
        self.assertEqual(feature.shape, (3, 32)); self.assertEqual(offset, 2)
        changed = dict(inputs); changed['pixel_values'] = -inputs.pixel_values
        with torch.no_grad(): alternative = encoder.model(**changed, use_cache=False, return_dict=True).last_hidden_state
        self.assertFalse(torch.allclose(feature, alternative[0, 4:]))

    def test_context_keeps_every_image_link_and_global_local_context(self):
        support = torch.tensor([[0], [1], [0], [0]], dtype=torch.bool)
        ctx = HiddenContext([(torch.randn(3, 8), 2)], support, 4)
        ctx.append(torch.randn(1, 5, 8), None)
        mask = ctx.mask_rows(0, 14, 6)
        self.assertTrue(mask[8:, 8:].all())  # Every target/reference image link remains.
        self.assertTrue(mask[:, :5].all())
        self.assertTrue(mask[5:8, 8:].all())  # Entities also retain all visual context.
        self.assertFalse(mask[8, 5:8].any()); self.assertTrue(mask[9, 5:8].all())
        self.assertFalse(mask[12:, 5:8].any())
        freqs = torch.arange(8)[:, None]
        self.assertTrue(torch.equal(ctx.text_rope(freqs)[:, 0], torch.tensor([0, 1, 2, 3, 4, 2, 3, 4])))

    def test_actual_qwen_native_off_path_zero_support_and_condition_sensitivity(self):
        torch.manual_seed(14)
        model = QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4, num_layers=2,
            attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
            axes_dims_rope=(4, 6, 6), zero_cond_t=True).eval().requires_grad_(False)
        install_circular_padding(model, 1, 'persistent')
        kwargs = dict(hidden_states=torch.cat([pad_columns(torch.randn(1, 32, 16), 4, 8, 1), torch.randn(1, 4, 16)], dim=1),
            timestep=torch.tensor([.5]), img_shapes=[[(1, 4, 8), (1, 2, 2)]], return_dict=False)
        text = torch.randn(1, 8, 32)
        with torch.no_grad(): baseline = model(encoder_hidden_states=text, **kwargs)[0]
        weights = {key: value.clone() for key, value in model.state_dict().items()}
        pipe = SimpleNamespace(transformer=model, encode_prompt=lambda prompt, image=None: (text.clone(), None))
        ctl = RegionalController(pipe, 'fixed')
        try:
            encoded = [(torch.randn(4, 32), 3)]
            ctl.context = HiddenContext(encoded, torch.zeros(40, 1, dtype=torch.bool), 8)
            positive, _ = pipe.encode_prompt('fixed')
            with torch.no_grad(), model.cache_context('cond'):
                zero = model(encoder_hidden_states=positive, **kwargs)[0]
            torch.testing.assert_close(zero, baseline, rtol=2e-5, atol=2e-6)
            support = torch.zeros(40, 1, dtype=torch.bool); support[:10] = True
            ctl.context = HiddenContext(encoded, support, 8); ctl.step_index = -1
            positive, _ = pipe.encode_prompt('fixed')
            with torch.no_grad(), model.cache_context('cond'):
                changed = model(encoder_hidden_states=positive, **kwargs)[0]
            self.assertFalse(torch.allclose(changed, baseline))
            with torch.no_grad(), model.cache_context('uncond'):
                negative = model(encoder_hidden_states=text, **kwargs)[0]
            self.assertTrue(torch.equal(negative, baseline))
            self.assertTrue(all(torch.equal(weights[key], value) for key, value in model.state_dict().items()))
        finally: ctl.close()

    def test_real_validation_preparation_reuses_only_no_state(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory); protocol = run.prepare(output, run.SOURCE, '1')
            case = protocol['cases'][0]
            self.assertEqual([arm for _, arm in run.r.pending(output, protocol)], ['hidden_context'])
            self.assertLess(len(case['objects']), 14)
            evidence = {obj['track_id']: obj['local_evidence'] for obj in run.read(case['state']['path'])['objects']}
            self.assertTrue(all(evidence[obj['id']] == 'unobserved' for obj in case['objects']))
            support = np.load(output / 'inputs' / case['id'] / 'regions.npy')
            local = np.load(output / 'inputs' / case['id'] / 'Local_footprint.npy')
            self.assertFalse(support[local].any())
            self.assertFalse(protocol['image_region_isolation'] or protocol['branch_blending'] or protocol['GT_images'])
            self.assertTrue(Path(case['GT']['path']).exists())
            self.assertEqual(run.prepare(output, run.SOURCE, '1'), protocol)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
