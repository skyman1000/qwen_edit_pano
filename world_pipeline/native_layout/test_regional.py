"""CPU geometry and actual Diffusers Qwen attention/CFG integration tests."""
import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F
from diffusers import QwenImageTransformer2DModel
from transformers import AutoTokenizer
from PIL import Image

from qwen_edit_pano.circular import pad_columns, crop_columns
from qwen_edit_pano.paired_circular import install_circular_padding
from . import regional as r
from .regional_attention import project_regions, RegionalContext, BoundRegionalContext, RegionalController, encode_entities


def box(name, center, size=(1, 1, 1)):
    return dict(id=name, name=name, center_local_m=list(center), size_aabb_local_m=list(size))


class GeometryTests(unittest.TestCase):
    def test_camera_axes_seam_overlap_and_padding(self):
        objects = [box('front', (0, 0, 3)), box('right', (3, 0, 0)), box('left', (-3, 0, 0)),
            box('back', (0, 0, -3)), box('up', (0, 3, 0)), box('down', (0, -3, 0)), box('front2', (0, 0, 3))]
        before = copy.deepcopy(objects)
        support, details = project_regions(objects, 32, 64, 1)
        self.assertEqual(objects, before)
        grid = support.reshape(32, 66, len(objects))
        self.assertTrue(torch.equal(grid[:, 0], grid[:, -2]))
        self.assertTrue(torch.equal(grid[:, -1], grid[:, 1]))
        self.assertTrue(grid[16, 33, 0])
        self.assertTrue(grid[16, 49, 1])
        self.assertTrue(grid[16, 17, 2])
        self.assertTrue(grid[16, 1, 3] and grid[16, 64, 3])
        self.assertFalse(grid[16, 33, 3])
        self.assertTrue(grid[0, 33, 4] and grid[-1, 33, 5])
        self.assertTrue(torch.equal(support[:, 0], support[:, 6]))
        self.assertTrue(all(x['active_core_tokens'] > 0 for x in details))

    def test_full_sizes_camera_inside_and_subtoken_reporting(self):
        support, details = project_regions([box('inside', (.1, 0, 0), (2, 2, 2)),
            box('tiny', (0, 0, 10), (1e-6, 1e-6, 1e-6))], 16, 32, 0)
        self.assertTrue(support[:, 0].all())
        self.assertTrue(details[0]['camera_inside_AABB'])
        self.assertEqual(details[1]['active_core_tokens'], 0)
        # A +45 degree ray intersects this full-side-length box, but would miss
        # an incorrectly halved box. The right extent is x=2 at z=2.
        mask, _ = project_regions([box('edge', (0, 0, 3), (4, 2, 2))], 64, 128, 0)
        self.assertTrue(mask.reshape(64, 128)[32, 79])


class RoutingTests(unittest.TestCase):
    def context(self, chunk=3):
        support = torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=torch.bool)
        ctx = RegionalContext([torch.randn(2, 8), torch.randn(1, 8)], support, chunk)
        emb, mask = ctx.append(torch.randn(1, 3, 8), None)
        self.assertEqual(emb.shape, (1, 6, 8)); self.assertIsNone(mask)
        return ctx

    def test_global_entity_target_reference_connections(self):
        ctx = self.context(); allowed = ctx.mask_rows(0, 12, 6)
        self.assertTrue(allowed[:, :3].all())  # global text remains available
        self.assertFalse(allowed[:3, 3:6].any())  # no direct global leak
        self.assertFalse(allowed[10:, 3:6].any())  # Local reference not regionalized
        self.assertTrue(allowed[3:5, 3:5].all())
        self.assertFalse(allowed[3:5, 5].any())  # distinct instances cannot read each other
        self.assertTrue(torch.equal(allowed[3, 6:10], ctx.support[:, 0]))
        self.assertTrue(torch.equal(allowed[5, 6:10], ctx.support[:, 1]))
        self.assertTrue(allowed[6, 3:5].all()); self.assertFalse(allowed[6, 5])
        self.assertTrue(allowed[7, 3:6].all())  # overlaps preserve both entities
        self.assertFalse(allowed[9, 3:6].any())  # unknown area not declared empty
        self.assertTrue(allowed[6:, 6:].all())  # native image coherence
        self.assertTrue(allowed.any(dim=1).all())

    def test_chunked_attention_matches_dense_boolean_reference(self):
        torch.manual_seed(7); ctx = self.context()
        q, k, v = [torch.randn(1, 12, 2, 4) for _ in range(3)]
        mask = ctx.mask_rows(0, 12, 6)[None, None]
        expected = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
            v.transpose(1, 2), attn_mask=mask).transpose(1, 2)
        torch.testing.assert_close(ctx.attention(q, k, v), expected)

    def test_bound_regions_exclude_unrelated_image_keys_and_restart_text_positions(self):
        original = self.context()
        ctx = BoundRegionalContext(original.features, original.support, 3)
        ctx.append(torch.zeros(1, 3, 8), None)
        mask = ctx.mask_rows(0, 12, 6)
        self.assertFalse(mask[6, :3].any())
        self.assertTrue(torch.equal(mask[6, 6:10], torch.tensor([1, 1, 0, 0], dtype=torch.bool)))
        self.assertFalse(mask[6, 10:].any())  # Local remains in BASE stream only
        self.assertFalse(mask[3:6, :3].any())
        self.assertFalse(mask[3:6, 10:].any())
        self.assertTrue(mask.any(dim=1).all())
        freqs = torch.arange(6)[:, None]
        self.assertTrue(torch.equal(ctx.text_rope(freqs)[:, 0], torch.tensor([0, 1, 2, 0, 1, 0])))

    def test_bound_attention_preserves_base_for_unknown_and_reference_tokens(self):
        torch.manual_seed(9); old = self.context()
        ctx = BoundRegionalContext(old.features, old.support, 3, base_ratio=.5)
        ctx.append(torch.zeros(1, 3, 8), None)
        q, k, v = [torch.randn(1, 12, 2, 4) for _ in range(3)]
        indices = torch.tensor([0, 1, 2, 6, 7, 8, 9, 10, 11])
        base = F.scaled_dot_product_attention(q[:, indices].transpose(1, 2), k[:, indices].transpose(1, 2),
            v[:, indices].transpose(1, 2)).transpose(1, 2)
        result = ctx.attention(q, k, v)
        torch.testing.assert_close(result[:, :3], base[:, :3])
        torch.testing.assert_close(result[:, 9:], base[:, 6:])
        self.assertFalse(torch.allclose(result[:, 6:9], base[:, 3:6]))
        ctx.base_ratio = 1.
        restored = ctx.attention(q, k, v)
        torch.testing.assert_close(restored[:, indices], base)


class NativeQwenTests(unittest.TestCase):
    def test_actual_qwen_early_control_then_native_refinement_drops_entity_tokens(self):
        torch.manual_seed(33)
        model = QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4,
            num_layers=2, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
            axes_dims_rope=(4, 6, 6), zero_cond_t=True).eval().requires_grad_(False)
        install_circular_padding(model, 1, 'persistent')
        x = torch.cat((pad_columns(torch.randn(1, 32, 16), 4, 8, 1), torch.randn(1, 4, 16)), dim=1)
        text = torch.randn(1, 5, 32)
        kwargs = dict(hidden_states=x, timestep=torch.tensor([.3]), img_shapes=[[(1, 4, 8), (1, 2, 2)]], return_dict=False)
        pipe = SimpleNamespace(transformer=model, encode_prompt=lambda prompt, image=None: (text.clone(), None))
        with torch.no_grad(): baseline = model(encoder_hidden_states=text, **kwargs)[0]
        ctl = RegionalController(pipe, 'fixed')
        try:
            support = torch.zeros(40, 2, dtype=torch.bool); support[:15, 0] = True; support[20:30, 1] = True
            ctx = BoundRegionalContext([torch.randn(2, 32), torch.randn(3, 32)], support, 8, active_steps=1, base_ratio=1.)
            ctl.context = ctx
            positive, _ = pipe.encode_prompt('fixed')
            # base_ratio=1 must reproduce native image predictions despite the
            # appended independent entity text and its different RoPE grouping.
            with torch.no_grad(), model.cache_context('cond'):
                base_only = model(encoder_hidden_states=positive, **kwargs)[0]
            torch.testing.assert_close(base_only, baseline, rtol=2e-5, atol=2e-6)
            # Step 1 is after the one-step control window. The pre-hook removes
            # entities before native RoPE and native processor, not after output.
            with torch.no_grad(), model.cache_context('cond'):
                refined = model(encoder_hidden_states=positive, **kwargs)[0]
            self.assertTrue(torch.equal(refined, baseline))
            self.assertEqual(ctl.calls, dict(regional_cond=2, native_cond=2))
            ctx.base_ratio = .5; ctx.masks = None; ctl.step_index = -1
            with torch.no_grad(), model.cache_context('cond'):
                controlled = model(encoder_hidden_states=positive, **kwargs)[0]
            self.assertFalse(torch.allclose(controlled, baseline))
            with torch.no_grad(), model.cache_context('uncond'):
                negative = model(encoder_hidden_states=text, **kwargs)[0]
            self.assertTrue(torch.equal(negative, baseline))
        finally: ctl.close()

    def test_actual_qwen_weights_rope_padding_cfg_and_state_influence(self):
        torch.manual_seed(12)
        model = QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4,
            num_layers=2, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
            axes_dims_rope=(4, 6, 6), zero_cond_t=True).eval().requires_grad_(False)
        install_circular_padding(model, 1, 'persistent')
        x = torch.cat((pad_columns(torch.randn(1, 32, 16), 4, 8, 1), torch.randn(1, 4, 16)), dim=1)
        text = torch.randn(1, 5, 32)
        kwargs = dict(hidden_states=x, timestep=torch.tensor([.3]), img_shapes=[[(1, 4, 8), (1, 2, 2)]],
            return_dict=False)
        with torch.no_grad(): baseline = model(encoder_hidden_states=text, **kwargs)[0]
        saved = {k: v.clone() for k, v in model.state_dict().items()}
        def encode(prompt, image=None, **kw): return text.clone(), None
        pipe = SimpleNamespace(transformer=model, encode_prompt=encode)
        ctl = RegionalController(pipe, 'fixed instruction')
        try:
            with torch.no_grad(), model.cache_context('cond'):
                unchanged = model(encoder_hidden_states=text, **kwargs)[0]
            self.assertTrue(torch.equal(unchanged, baseline))
            support = torch.zeros(40, 2, dtype=torch.bool)
            support[:20, 0] = True; support[20:, 1] = True
            ctx = RegionalContext([torch.randn(2, 32), torch.randn(3, 32)], support, 9)
            ctl.context = ctx
            ctl.step_index = -1  # Beginning of a new image, as in the real runner.
            positive, mask = pipe.encode_prompt(prompt='fixed instruction', image='Local')
            negative, _ = pipe.encode_prompt(prompt=' ', image='Local')
            self.assertEqual(positive.shape[1], 10); self.assertTrue(torch.equal(negative, text))
            class ProbeEncoder(torch.nn.Module):
                def forward(self, **kwargs): return None
            pipe.text_encoder = ProbeEncoder()
            probe = r.native.NativeProbe(pipe)
            probe.reset(crop_columns(x[:, :40], 4, 8, 1), 64, 128, 1)
            try:
                pipe.text_encoder(image_grid_thw=torch.ones(1, 3))
                pipe.text_encoder(image_grid_thw=torch.ones(1, 3))
                with torch.no_grad(), model.cache_context('cond'):
                    result = model(encoder_hidden_states=positive, encoder_hidden_states_mask=mask, **kwargs)[0]
                with torch.no_grad(), model.cache_context('uncond'):
                    neg_result = model(encoder_hidden_states=negative, **kwargs)[0]
                r.native.validate_observation(probe.result(), 1, 1)
            finally: probe.close()
            self.assertTrue(torch.equal(neg_result, baseline))
            self.assertTrue(torch.isfinite(result).all())
            self.assertFalse(torch.allclose(result, baseline))
            self.assertEqual((ctx.regional_calls, ctx.original_calls), (2, 2))
            self.assertAlmostEqual(sum(ctx.attention_probe[0]['probability_mass'].values()), 1., places=5)
            # Moving regions changes the output at fixed features, image and time.
            moved = RegionalContext(ctx.features, support.flip(0), 9)
            ctl.context = moved; moved_positive, _ = pipe.encode_prompt(prompt='fixed instruction')
            with torch.no_grad(), model.cache_context('cond'):
                moved_result = model(encoder_hidden_states=moved_positive, **kwargs)[0]
            self.assertFalse(torch.allclose(moved_result, result))
            # With a fully open mask the custom path equals native QKV/norm/
            # RoPE/projection computation, including actual circular padding.
            ctl.context = None
            with torch.no_grad(), model.cache_context('cond'):
                native_extra = model(encoder_hidden_states=positive, **kwargs)[0]
            ctx.masks = None
            ctx.mask_rows = lambda start, end, image: torch.ones(end - start, ctx.text_length + image, dtype=torch.bool)
            ctl.context = ctx
            with torch.no_grad(), model.cache_context('cond'):
                open_result = model(encoder_hidden_states=positive, **kwargs)[0]
            torch.testing.assert_close(open_result, native_extra, rtol=2e-5, atol=2e-6)
            self.assertTrue(all(torch.equal(saved[k], v) for k, v in model.state_dict().items()))
        finally: ctl.close()
        with torch.no_grad(): restored = model(encoder_hidden_states=text, **kwargs)[0]
        self.assertTrue(torch.equal(restored, baseline))

    def test_native_text_template_tokens_not_pooled_or_visual_duplicated(self):
        source = r.read(r.native.OUTPUT / 'PROTOCOL.json')
        tokenizer = AutoTokenizer.from_pretrained(source['base_snapshot'], subfolder='tokenizer', local_files_only=True)
        # Actual local tokenizer; cheap deterministic stand-in for language model.
        def language(**inputs):
            return SimpleNamespace(last_hidden_state=inputs['input_ids'][..., None].float().repeat(1, 1, 8))
        # Read the installed native template without loading any weights.
        template = ('<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), '
            "then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's "
            'requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n')
        pipe = SimpleNamespace(tokenizer=tokenizer, text_encoder=SimpleNamespace(model=language),
            prompt_template_encode=template, prompt_template_encode_start_idx=64)
        features = encode_entities(pipe, ['chair', 'tv_monitor', 'chair'], 'cpu')
        self.assertEqual(set(features), {'chair', 'tv_monitor'})
        ids = tokenizer(template.format('Generate a chair.'), return_tensors='pt')['input_ids'][0, 64:]
        self.assertTrue(torch.equal(features['chair'][:, 0], ids.float()))
        self.assertGreater(features['chair'].shape[0], 1)


class ProtocolTests(unittest.TestCase):
    def test_real_three_cases_fixed_prompt_names_instances_and_seeds(self):
        original = r.read(r.native.OUTPUT / 'PROTOCOL.json')
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory); protocol = r.prepare(output, r.native.OUTPUT, '1,4,6')
            self.assertEqual(protocol['images'], 6)
            self.assertEqual([len(x['objects']) for x in protocol['cases']], [14, 18, 8])
            self.assertEqual(protocol['prompt'], r.read(Path(protocol['base_checkpoint']) / 'pano_config.json')['prompt'])
            self.assertFalse(protocol['layout_image_input'] or protocol['scene_caption'] or protocol['World_adapter'])
            for case, index in zip(protocol['cases'], (0, 3, 5)):
                self.assertEqual(case['seed'], original['cases'][index]['seed'])
                support = np.load(output / 'inputs' / case['id'] / 'regions.npy')
                self.assertEqual(support.shape, (64 * 130, len(case['objects'])))
                self.assertEqual(r.expected(protocol, case, 'no_state')['prompt'], r.expected(protocol, case, 'regional_state')['prompt'])
                self.assertEqual(r.expected(protocol, case, 'regional_state')['reference_images'], 1)
            self.assertEqual(r.prepare(output, r.native.OUTPUT, '1,4,6'), protocol)

    def test_resume_and_visual_comparison_keep_the_two_arms_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            protocol = r.prepare(output, r.native.OUTPUT, '1')
            case = protocol['cases'][0]
            local = output / 'local.png'; Image.new('RGB', (64, 64), (128, 128, 128)).save(local)
            case['local'] = r.native.stat(local)
            folder = output / 'generation' / case['id']; folder.mkdir(parents=True)
            observed = dict(cfg_calls=dict(cond=28, uncond=28), forward_calls=56, reference_counts=[1],
                first_target_matches_explicit_noise=True, VL_image_counts=[1, 1])
            for i, arm in enumerate(r.ARMS):
                Image.new('RGB', (128, 64), (128 + 2*i,) * 3).save(folder / (arm + '.png'))
                routing = dict(blocks=60, actual_processor_calls={'native_uncond': 1680,
                    'native_cond' if arm == 'no_state' else 'regional_cond': 1680})
                r.atomic_json(folder / (arm + '.json'), dict(**r.expected(protocol, case, arm), observed=observed, routing=routing))
            self.assertEqual(r.pending(output, protocol), [])
            r.summarize(output, protocol)
            self.assertTrue((output / 'index.html').exists())
            self.assertTrue((output / 'quality_views' / case['id'] / 'cube90.jpg').exists())
            row = r.read(output / 'METRICS.json')['rows'][0]
            self.assertAlmostEqual(row['Local_RGB_MAE']['no_state'], 0., places=6)
            self.assertAlmostEqual(row['Local_RGB_MAE']['regional_state'], 2 / 255, places=6)
            # Resume must not silently accept a state image produced by native
            # attention alone, or a changed task prompt.
            path = folder / 'regional_state.json'; saved = r.read(path)
            saved['routing']['actual_processor_calls'] = {'native_cond': 1680, 'native_uncond': 1680}
            r.atomic_json(path, saved)
            with self.assertRaises(AssertionError): r.pending(output, protocol)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
