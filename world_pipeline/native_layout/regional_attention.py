"""Train-free, instance-grouped native Qwen joint attention (single-image batch).

Joint order is [global text, entity text, target ERP, Local reference]. Native
weights, QK norms, RoPE and output projections are retained. Only conditional
attention is routed; the negative CFG pass uses the original processor.
"""
from collections import Counter
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen


def project_regions(objects, height, width, padding=1, supersample=4):
    """Independent ray/AABB supports, NOT segmentations or visibility estimates.

    Any intersecting sub-ray activates a packed image token. Keep overlaps and
    both sides of the longitude seam; periodic padding copies the edge supports.
    Sizes are full edge lengths in the x-right/y-up/z-forward camera frame.
    """
    lat = np.pi / 2 - (np.arange(height * supersample) + .5) / (height * supersample) * np.pi
    lon = (np.arange(width * supersample) + .5) / (width * supersample) * 2 * np.pi - np.pi
    rays = np.stack(np.broadcast_arrays(np.cos(lat[:, None]) * np.sin(lon),
        np.sin(lat[:, None]), np.cos(lat[:, None]) * np.cos(lon)), axis=-1)
    supports = []; details = []
    parallel = np.abs(rays) < 1e-12
    denominator = np.where(parallel, 1., rays)
    for obj in objects:
        center = np.asarray(obj['center_local_m']); size = np.asarray(obj['size_aabb_local_m'])
        low, high = center - size / 2, center + size / 2
        a, b = low / denominator, high / denominator
        near = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
        far = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
        miss_parallel = (parallel & ((low > 0) | (high < 0))).any(axis=-1)
        hits = (far >= np.maximum(near, 0)) & ~miss_parallel
        mask = hits.reshape(height, supersample, width, supersample).any(axis=(1, 3))
        details.append(dict(id=obj['id'], name=obj['name'], active_core_tokens=int(mask.sum()),
            core_fraction=float(mask.mean()), camera_inside_AABB=bool(((low <= 0) & (high >= 0)).all())))
        if padding:
            mask = np.concatenate((mask[:, -padding:], mask, mask[:, :padding]), axis=1)
        supports.append(mask.reshape(-1))
    return torch.from_numpy(np.stack(supports, axis=1)), details


def encode_entities(pipe, names, device):
    """Use native frozen VL text features, keeping tokens rather than pooling.

    Edit's encode_prompt dereferences image-only fields even for text-only
    requests. Call its language model directly with the SAME chat template and
    prefix removal. No Local visual tokens are duplicated per entity.
    Call before installing model CPU offload hooks.
    """
    features = {}
    for name in sorted(set(names)):
        phrase = 'Generate a ' + name.replace('_', ' ') + '.'
        text = pipe.prompt_template_encode.format(phrase)
        batch = pipe.tokenizer(text, return_tensors='pt')
        inputs = {k: batch[k].to(device) for k in ('input_ids', 'attention_mask')}
        output = pipe.text_encoder.model(**inputs, use_cache=False, return_dict=True)
        valid = output.last_hidden_state[0, inputs['attention_mask'][0].bool()]
        features[name] = valid[pipe.prompt_template_encode_start_idx:].detach().cpu()
        if not features[name].shape[0]:
            raise ValueError('Empty native entity text: ' + name)
    return features


class RegionalContext:
    active_steps = None
    collect_attention_probe = True
    def __init__(self, features, support, chunk_size=256):
        self.features = features
        self.support = support.cpu().bool()
        self.chunk_size = chunk_size
        self.base_length = None
        self.masks = None
        self.regional_calls = 0
        self.original_calls = 0
        self.attention_probe = []

    def append(self, embeddings, mask):
        assert embeddings.shape[0] == 1 and (mask is None or bool(mask.all()))
        self.base_length = embeddings.shape[1]
        extra = torch.cat(self.features, dim=0).to(embeddings)[None]
        return torch.cat((embeddings, extra), dim=1), None

    @property
    def text_length(self):
        return self.base_length + sum(x.shape[0] for x in self.features)

    def text_rope(self, frequencies):
        return frequencies

    def mask_rows(self, start, end, image_tokens):
        """Boolean SDPA mask: True permits attention, False means -infinity."""
        text = self.text_length; target = self.support.shape[0]
        assert image_tokens >= target and self.support.shape[1] == len(self.features)
        owners = torch.repeat_interleave(torch.arange(len(self.features)),
            torch.tensor([x.shape[0] for x in self.features]))
        rows = torch.arange(start, end)
        allowed = torch.ones(end - start, text + image_tokens, dtype=torch.bool)
        # Global text and Local queries cannot directly read any entity text.
        allowed[:, self.base_length:text] = False
        target_rows = (rows >= text) & (rows < text + target)
        allowed[target_rows, self.base_length:text] = self.support[rows[target_rows] - text][:, owners]
        entity_rows = (rows >= self.base_length) & (rows < text)
        if entity_rows.any():
            group = owners[rows[entity_rows] - self.base_length]
            allowed[entity_rows, self.base_length:text] = group[:, None] == owners[None, :]
            allowed[entity_rows, text:text + target] = self.support[:, group].T
        # All image-to-image links remain native. Each entity reads global text,
        # itself, its target region and the observed Local reference.
        return allowed

    def attention(self, query, key, value):
        length = query.shape[1]; image_tokens = length - self.text_length
        if self.masks is None:
            self.masks = [self.mask_rows(i, min(i + self.chunk_size, length), image_tokens).to(query.device)[None, None]
                for i in range(0, length, self.chunk_size)]
        q, k, v = (x.transpose(1, 2) for x in (query, key, value))
        outputs = [F.scaled_dot_product_attention(q[:, :, i:i + self.chunk_size], k, v,
            attn_mask=mask, dropout_p=0., is_causal=False)
            for i, mask in zip(range(0, length, self.chunk_size), self.masks)]
        return torch.cat(outputs, dim=2).transpose(1, 2)

    def probe(self, query, key, block):
        # One representative target token per nonempty instance, first step
        # only. Observe real softmax probabilities; never modify Q/K/V.
        positions = []
        for support in self.support.T:
            active = support.nonzero().flatten()
            if active.numel(): positions.append(int(active[len(active) // 2]))
        positions = sorted(set(positions))
        if not positions: return
        indices = torch.tensor(positions, device=query.device) + self.text_length
        q = query[:, indices].transpose(1, 2).float()
        k = key.transpose(1, 2).float()
        scores = q @ k.transpose(-1, -2) / query.shape[-1] ** .5
        mask = torch.cat([self.mask_rows(i, i + 1, query.shape[1] - self.text_length)
            for i in indices.cpu().tolist()]).to(query.device)[None, None]
        probability = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        text = self.text_length; target = self.support.shape[0]
        bounds = dict(global_text=(0, self.base_length), entity_text=(self.base_length, text),
            target_image=(text, text + target), Local_reference=(text + target, query.shape[1]))
        self.attention_probe.append(dict(block=block, representative_target_tokens=len(positions),
            stream='regional before base blending' if isinstance(self, BoundRegionalContext) else 'v1 joint',
            probability_mass={name: float(probability[..., a:b].sum(dim=-1).mean()) for name, (a, b) in bounds.items()}))


class BoundRegionalContext(RegionalContext):
    """Region-only attention blended with a native global attention stream.

    Local reference and unknown ERP areas keep the base result. Regional image
    queries see their entity text and ERP keys sharing an instance support.
    This is an Edit adaptation, not a reproduction of trained Qwen-EliGen.
    """
    def __init__(self, features, support, chunk_size=256, active_steps=10, base_ratio=.5):
        super().__init__(features, support, chunk_size)
        self.active_steps = active_steps
        self.base_ratio = base_ratio

    def text_rope(self, frequencies):
        # Each entity was encoded independently. Reuse the native starting text
        # positions per group instead of assigning arbitrary concatenation offsets.
        return torch.cat([frequencies[:self.base_length],
            *(frequencies[:x.shape[0]] for x in self.features)], dim=0)

    def mask_rows(self, start, end, image_tokens):
        allowed = super().mask_rows(start, end, image_tokens)
        text = self.text_length; target = self.support.shape[0]
        rows = torch.arange(start, end)
        entity = (rows >= self.base_length) & (rows < text)
        # Regional phrases update independently of global VL/Local context.
        allowed[entity, :self.base_length] = False
        allowed[entity, text + target:] = False
        positions = ((rows >= text) & (rows < text + target)).nonzero().flatten()
        positions = positions[self.support[rows[positions] - text].any(dim=1)]
        shared = self.support[rows[positions] - text].float() @ self.support.float().T > 0
        allowed[positions, :self.base_length] = False
        allowed[positions, text:text + target] = shared
        allowed[positions, text + target:] = False
        return allowed

    def attention(self, query, key, value):
        regional = super().attention(query, key, value)
        text = self.text_length; target = self.support.shape[0]
        # Native global stream has exactly global text + original image sequence,
        # including Local. Entity tokens do not enter its softmax denominator.
        indices = torch.cat((torch.arange(self.base_length), torch.arange(text, query.shape[1]))).to(query.device)
        q, k, v = (x[:, indices].transpose(1, 2) for x in (query, key, value))
        base = F.scaled_dot_product_attention(q, k, v, dropout_p=0.).transpose(1, 2)
        regional[:, :self.base_length] = base[:, :self.base_length]
        active = self.support.any(dim=1).to(query.device)[None, :, None, None]
        target_base = base[:, self.base_length:self.base_length + target]
        target_region = regional[:, text:text + target]
        regional[:, text:text + target] = torch.where(active,
            self.base_ratio * target_base + (1 - self.base_ratio) * target_region, target_base)
        regional[:, text + target:] = base[:, self.base_length + target:]
        return regional


class RegionalProcessor:
    def __init__(self, original, controller):
        self.original = original
        self.controller = controller

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
            encoder_hidden_states_mask=None, attention_mask=None, image_rotary_emb=None):
        ctx = self.controller.context
        if not self.controller.regional_active:
            self.controller.calls['native_' + str(self.controller.branch)] += 1
            if ctx is not None:
                ctx.original_calls += 1
            return self.original(attn, hidden_states, encoder_hidden_states,
                encoder_hidden_states_mask, attention_mask, image_rotary_emb)
        assert encoder_hidden_states.shape[1] == ctx.text_length
        assert attention_mask is None and encoder_hidden_states_mask is None
        self.controller.calls['regional_cond'] += 1
        ctx.regional_calls += 1
        iq, ik, iv = (fn(hidden_states).unflatten(-1, (attn.heads, -1))
            for fn in (attn.to_q, attn.to_k, attn.to_v))
        tq, tk, tv = (fn(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
            for fn in (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj))
        if attn.norm_q is not None: iq = attn.norm_q(iq)
        if attn.norm_k is not None: ik = attn.norm_k(ik)
        if attn.norm_added_q is not None: tq = attn.norm_added_q(tq)
        if attn.norm_added_k is not None: tk = attn.norm_added_k(tk)
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            txt_freqs = ctx.text_rope(txt_freqs)
            iq = apply_rotary_emb_qwen(iq, img_freqs, use_real=False)
            ik = apply_rotary_emb_qwen(ik, img_freqs, use_real=False)
            tq = apply_rotary_emb_qwen(tq, txt_freqs, use_real=False)
            tk = apply_rotary_emb_qwen(tk, txt_freqs, use_real=False)
        query = torch.cat((tq, iq), dim=1)
        key, value = torch.cat((tk, ik), dim=1), torch.cat((tv, iv), dim=1)
        if ctx.collect_attention_probe and self.controller.step_index == 0 and ctx.regional_calls in (1, 21, 41, 60):
            ctx.probe(query, key, ctx.regional_calls - 1)
        result = ctx.attention(query, key, value)
        result = result.flatten(2, 3).to(query.dtype)
        text, image = result[:, :ctx.text_length], result[:, ctx.text_length:]
        image = attn.to_out[0](image.contiguous())
        if len(attn.to_out) > 1: image = attn.to_out[1](image)
        return image, attn.to_add_out(text.contiguous())


class RegionalController:
    """Install once, select one case per call, restore original methods on close."""
    def __init__(self, pipe, prompt):
        self.pipe = pipe
        self.context = None
        self.branch = None
        self.step_index = -1
        self.calls = Counter()
        self.encode = pipe.encode_prompt
        self.cache = pipe.transformer.cache_context
        self.processors = dict(pipe.transformer.attn_processors)
        def encode(prompt, image=None, **kwargs):
            embeddings, mask = self.encode(prompt=prompt, image=image, **kwargs)
            if self.context is not None and prompt == self.prompt:
                embeddings, mask = self.context.append(embeddings, mask)
            return embeddings, mask
        @contextmanager
        def cache(name):
            self.branch = name
            if name == 'cond': self.step_index += 1
            try:
                with self.cache(name): yield
            finally: self.branch = None
        self.prompt = prompt
        pipe.encode_prompt = encode
        pipe.transformer.cache_context = cache
        pipe.transformer.set_attn_processor({k: RegionalProcessor(v, self) for k, v in self.processors.items()})
        self.hook = pipe.transformer.register_forward_pre_hook(self.before, with_kwargs=True)

    @property
    def regional_active(self):
        ctx = self.context
        return ctx is not None and self.branch == 'cond' and (ctx.active_steps is None or self.step_index < ctx.active_steps)

    def before(self, module, args, kwargs):
        # After the early control phase remove entity tokens before txt_norm,
        # positional embeddings and attention. Leaving them in an unmasked
        # original attention would accidentally turn them into global prompts.
        if self.context is not None and self.branch == 'cond' and not self.regional_active:
            kwargs = dict(kwargs)
            kwargs['encoder_hidden_states'] = kwargs['encoder_hidden_states'][:, :self.context.base_length]
            kwargs['encoder_hidden_states_mask'] = None
            return args, kwargs

    def close(self):
        self.hook.remove()
        self.pipe.encode_prompt = self.encode
        self.pipe.transformer.cache_context = self.cache
        self.pipe.transformer.set_attn_processor(self.processors.copy())
        self.context = None
