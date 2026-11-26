"""Functional layout carry across frozen Edit blocks; no GT masks in forward.

This is a compressed Qwen adaptation inspired by SiamLayout, not a reproduction
of its full-width SD3 model. Original image/text/reference attention is retained.
"""
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..fourier_world.runtime import GeometryFeatures
from ..oracle_memory import training_autocast


class Encoder(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        if features.ndim != 2 or features.shape[0] != 42 or not torch.isfinite(features).all():
            raise ValueError('Expected 42 finite frozen category vectors')
        self.register_buffer('class_features', F.normalize(features.detach().float(), dim=-1))
        self.semantic = nn.Sequential(nn.Linear(features.shape[1], width), nn.LayerNorm(width))
        self.geometry = nn.Sequential(GeometryFeatures(), nn.Linear(392, width), nn.SiLU(),
                                      nn.Linear(width, width), nn.LayerNorm(width))
        self.fusion = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.LayerNorm(width))

    def forward(self, category, geometry, mask):
        if category.shape != mask.shape or geometry.shape != (*category.shape, 8) or category.shape[0] != 1:
            raise ValueError('Expected single-sample category/geometry/mask')
        # The existing slot0 is metadata/global, NEVER a real class0 object.
        keep = mask[0, 1:].bool()
        category, geometry = category[:, 1:][:, keep], geometry[:, 1:][:, keep]
        if category.numel() and (category.min() < 0 or category.max() >= 42):
            raise ValueError('Category outside sparse 42-slot vocabulary')
        return self.fusion(torch.cat((self.semantic(self.class_features[category]),
                                      self.geometry(geometry)), -1))


class JointBlock(nn.Module):
    def __init__(self, hidden, width=256, heads=8, update_objects=True):
        super().__init__()
        if width % heads:
            raise ValueError('Side width must divide over heads')
        self.heads = heads
        self.width = width
        self.update_objects = update_objects
        self.image_in = nn.Linear(hidden, width)
        self.image_norm = nn.LayerNorm(width)
        self.object_norm = nn.LayerNorm(width)
        self.time = nn.Linear(hidden, 2*width)
        # Identity adaptive normalization initially; the (1+scale) path remains.
        nn.init.zeros_(self.time.weight)
        nn.init.zeros_(self.time.bias)
        self.image_qkv = nn.Linear(width, 3*width)
        self.object_kv = nn.Linear(width, 2*width)
        if update_objects:
            self.object_q = nn.Linear(width, width)
            self.object_out = nn.Linear(width, width)
            self.object_ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width),
                                           nn.SiLU(), nn.Linear(4*width, width))
        self.image_ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width),
                                      nn.SiLU(), nn.Linear(4*width, width))
        self.output = nn.Linear(width, hidden)
        # Single zero mechanism: scale=1, output=0. Never add another zero gate.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.diagnostics = {}

    def forward(self, image, objects, temb):
        with training_autocast(image.device.type):
            x = self.image_in(image)
            shift, scale = self.time(temb).chunk(2, -1)
            xn = self.image_norm(x)*(1+scale[:, None])+shift[:, None]
            on = self.object_norm(objects)*(1+scale[:, None])+shift[:, None]
            qx, kx, vx = self.image_qkv(xn).chunk(3, -1)
            ko, vo = self.object_kv(on).chunk(2, -1)
            q = torch.cat((qx, self.object_q(on)), 1) if self.update_objects else qx
            k, v = torch.cat((kx, ko), 1), torch.cat((vx, vo), 1)
            def split(t):
                return t.unflatten(-1, (self.heads, self.width//self.heads)).transpose(1, 2)
            q, k, v = map(split, (q, k, v))
            q, k = F.rms_norm(q, (q.shape[-1],),eps=1e-6), F.rms_norm(k, (k.shape[-1],),eps=1e-6)
            if image.device.type == 'cuda':
                # A math fallback would materialize a huge ERP attention matrix.
                from torch.nn.attention import sdpa_kernel, SDPBackend
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    value = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
            else:
                value = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
            value = value.transpose(1, 2).flatten(2)
            xi = x+value[:, :x.shape[1]]
            xi = xi+self.image_ff(xi)
            delta = self.output(xi).float()
            if self.update_objects:
                objects = objects+self.object_out(value[:, x.shape[1]:])
                objects = objects+self.object_ff(objects)
            with torch.no_grad():
                self.diagnostics = dict(delta_rms=float(delta.square().mean().sqrt()),
                    image_tokens=image.shape[1], object_tokens=objects.shape[1],
                    updates_objects=self.update_objects)
            return delta, objects


class WorldBranch(nn.Module):
    def __init__(self, hidden, features, blocks=(20, 40, 59), width=256, heads=8):
        super().__init__()
        if not blocks or tuple(sorted(set(blocks))) != tuple(blocks):
            raise ValueError('Injection blocks must be unique and increasing')
        self.encoder = Encoder(features, width)
        self.branches = nn.ModuleDict({str(i): JointBlock(hidden, width, heads, i != blocks[-1]) for i in blocks})
        self.current = None

    def set_world(self, tensors):
        self.current = tensors  # Raw fields only, encoded independently per model call.

    def set_supervision(self, labels):
        if labels is not None:
            raise ValueError('GT supervision must not enter joint World forward')

    def clear_context(self):
        self.current = None

    def diagnostics(self):
        return {k: b.diagnostics for k, b in self.branches.items()}

    def attach(self, transformer):
        if getattr(transformer, '_oracle_world_attached', False):
            raise ValueError('A World branch is already attached')
        if any(p.requires_grad for p in transformer.parameters()) or not transformer.zero_cond_t:
            raise ValueError('Freeze the Edit base and Panorama before attaching')
        if max(map(int, self.branches)) >= len(transformer.transformer_blocks):
            raise ValueError('Injection block outside model')
        original = transformer.forward
        signature = inspect.signature(original)
        def forward(*args, **kwargs):
            raw = self.current  # Capture this invocation, never read on replay.
            if raw is None or raw[2][:, 1:].count_nonzero() == 0:
                return original(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return self._forward(transformer, bound.arguments, raw)
        transformer.forward = forward
        transformer._oracle_world_attached = True

    def _forward(self, model, values, raw):
        # Matches installed diffusers 0.37 Qwen forward, with an explicit third
        # state in the block loop. Circular hooks run outside this forward.
        from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask
        from diffusers.models.modeling_outputs import Transformer2DModelOutput
        if values.get('txt_seq_lens') is not None or values.get('controlnet_block_samples') is not None:
            raise ValueError('Deprecated text lengths/ControlNet are outside this World contract')
        shapes = values['img_shapes']
        if not shapes or any(s != shapes[0] for s in shapes) or len(shapes[0]) < 2:
            raise ValueError('Expected matching target/reference shapes')
        boundary = math.prod(shapes[0][0])
        hidden = values['hidden_states']
        if hidden.shape[0] != 1 or hidden.shape[1] != sum(math.prod(s) for s in shapes[0]):
            raise ValueError('Invalid target/reference boundary or microbatch')
        hidden = model.img_in(hidden)
        timestep = values['timestep'].to(hidden.dtype)
        timestep = torch.cat((timestep, timestep*0), 0)
        modulate = torch.tensor([[0]*boundary+[1]*(hidden.shape[1]-boundary)],
                                device=hidden.device, dtype=torch.int)
        text = model.txt_in(model.txt_norm(values['encoder_hidden_states']))
        text_length, _, text_mask = compute_text_seq_len_from_mask(text, values['encoder_hidden_states_mask'])
        guidance = values['guidance']
        if guidance is not None:
            guidance = guidance.to(hidden.dtype)*1000
        extra = values.get('additional_t_cond')
        temb = (model.time_text_embed(timestep, hidden, extra) if guidance is None else
                model.time_text_embed(timestep, guidance, hidden, extra))
        rope = model.pos_embed(shapes, max_txt_seq_len=text_length, device=hidden.device)
        attention = dict(values.get('attention_kwargs') or {})
        if text_mask is not None:
            attention['attention_mask'] = torch.cat((text_mask,
                torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)), 1)
        with training_autocast(hidden.device.type):
            objects = self.encoder(*raw)
        for index, block in enumerate(model.transformer_blocks):
            branch = self.branches[str(index)] if str(index) in self.branches else None
            # Bind the block/branch to this closure; layout is an explicit input
            # and output, including backward replay after current is cleared.
            def run(h, t, o, e, _block=block, _branch=branch):
                t2, h2 = _block(hidden_states=h, encoder_hidden_states=t,
                    encoder_hidden_states_mask=None, temb=e, image_rotary_emb=rope,
                    joint_attention_kwargs=attention, modulate_index=modulate)
                if _branch is not None:
                    delta, o = _branch(h[:, :boundary], o, e.chunk(2, 0)[0])
                    h2 = torch.cat(((h2[:, :boundary].float()+delta).to(h2.dtype), h2[:, boundary:]), 1)
                return h2, t2, o
            if torch.is_grad_enabled() and model.gradient_checkpointing:
                hidden, text, objects = checkpoint(run, hidden, text, objects, temb, use_reentrant=False)
            else:
                hidden, text, objects = run(hidden, text, objects, temb)
        output = model.proj_out(model.norm_out(hidden, temb.chunk(2, 0)[0]))
        return Transformer2DModelOutput(sample=output) if values['return_dict'] else (output,)
