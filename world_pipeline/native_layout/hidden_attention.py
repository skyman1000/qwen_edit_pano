"""Unobserved-only regional text, preserving native Edit visual context."""
import math

import numpy as np
import torch

from .layout import named_objects
from .regional_attention import RegionalContext, project_regions


def local_footprint(height, width, padding, hfov_degrees, image_size, supersample=4):
    """Tokens touched by the actual perspective Local, not a rectangular ERP crop."""
    lat = np.pi / 2 - (np.arange(height * supersample) + .5) / (height * supersample) * np.pi
    lon = (np.arange(width * supersample) + .5) / (width * supersample) * 2 * np.pi - np.pi
    x = np.cos(lat[:, None]) * np.sin(lon)
    y = np.broadcast_to(np.sin(lat[:, None]), x.shape)
    z = np.cos(lat[:, None]) * np.cos(lon)
    tan_x = math.tan(math.radians(hfov_degrees) / 2)
    tan_y = tan_x * image_size[1] / image_size[0]
    inside = (z > 0) & (np.abs(x) <= z * tan_x) & (np.abs(y) <= z * tan_y)
    mask = inside.reshape(height, supersample, width, supersample).any(axis=(1, 3))
    if padding: mask = np.concatenate((mask[:, -padding:], mask, mask[:, :padding]), axis=1)
    return torch.from_numpy(mask.reshape(-1))


def compile_hidden(state, labels, height, width, padding, hfov, image_size):
    objects = named_objects(state, labels)
    evidence = {obj['track_id']: obj['local_evidence'] for obj in state['objects']}
    if any(x not in ('visible', 'unobserved') for x in evidence.values()):
        raise ValueError('Object observation status must be visible or unobserved')
    hidden = [obj for obj in objects if evidence[obj['id']] == 'unobserved']
    local = local_footprint(height, width, padding, hfov, image_size)
    if hidden:
        raw, _ = project_regions(hidden, height, width, padding)
    else:
        raw = torch.zeros(local.numel(), 0, dtype=torch.bool)
    support = raw & ~local[:, None]
    keep = support.any(dim=0)
    selected = [obj for obj, valid in zip(hidden, keep.tolist()) if valid]
    details = []
    for index, obj in enumerate(hidden):
        core = support[:, index].reshape(height, width + 2 * padding)
        if padding: core = core[:, padding:-padding]
        details.append(dict(id=obj['id'], name=obj['name'], projected_tokens=int(raw[:, index].sum()),
            tokens_in_Local=int((raw[:, index] & local).sum()), outside_tokens=int(support[:, index].sum()),
            active_core_tokens=int(core.sum()), core_fraction=float(core.float().mean()),
            camera_inside_AABB=obj['camera_inside_AABB'],
            included=bool(keep[index]), reason='unobserved_and_outside_Local' if keep[index] else 'no_projected_support_outside_Local'))
    report = dict(total_state_objects=len(objects), visible_objects_excluded=[obj['id'] for obj in objects if evidence[obj['id']] == 'visible'],
        unobserved_candidates=len(hidden), conditioned_objects=len(selected), projection=details,
        geometry_modified=False, Local_tokens=int(local.sum()), GT_used=False,
        policy='local_evidence=unobserved, then remove every token touched by Local; report all exclusions, never move boxes')
    return selected, support[:, keep], local, report


def text_tail(inputs, hidden, tokenizer, prefix_drop):
    """Native VL text after the last vision-end, with its native text RoPE offset."""
    valid = inputs['attention_mask'][0].bool()
    ids = inputs['input_ids'][0, valid]
    end_id = tokenizer.convert_tokens_to_ids('<|vision_end|>')
    start = int((ids == end_id).nonzero().flatten()[-1]) + 1
    offset = start - prefix_drop
    assert offset >= 0
    return hidden[0, valid][start:].detach().cpu(), offset


def encode_local_entities(pipe, case, prompt, local, device):
    """Frozen native Edit VL encoding; keep text tokens, not repeated image tokens.

    Each instruction sees the real Local, fixed task and one additional object.
    This costs extra VL encoding, not extra 20B denoising trajectories.
    """
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, CONDITION_IMAGE_SIZE
    cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, local.width / local.height)
    condition = pipe.image_processor.resize(local, ch, cw)
    prefix = 'Picture 1: <|vision_start|><|image_pad|><|vision_end|>'
    result = []; metadata = []
    for obj in case['objects']:
        instruction = prompt + '\nInclude one ' + obj['name'].replace('_', ' ') + ' in the unseen surroundings.'
        text = pipe.prompt_template_encode.format(prefix + instruction)
        inputs = pipe.processor(text=[text], images=[condition], padding=True, return_tensors='pt').to(device)
        output = pipe.text_encoder.model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
            pixel_values=inputs.pixel_values, image_grid_thw=inputs.image_grid_thw, use_cache=False, return_dict=True)
        feature, offset = text_tail(inputs, output.last_hidden_state, pipe.tokenizer, pipe.prompt_template_encode_start_idx)
        result.append((feature, offset))
        metadata.append(dict(id=obj['id'], name=obj['name'], instruction=instruction, tokens=feature.shape[0],
            native_text_RoPE_offset=offset, VL_image_count=int(inputs.image_grid_thw.shape[0]),
            feature_rms=float(feature.float().square().mean().sqrt()), visual_tokens_appended=False))
    return result, metadata


class HiddenContext(RegionalContext):
    """Only image-to-entity text links are localized. Image context stays native."""
    def __init__(self, encoded, support, chunk_size=256):
        super().__init__([feature for feature, _ in encoded], support, chunk_size)
        self.offsets = [offset for _, offset in encoded]

    def text_rope(self, frequencies):
        parts = [frequencies[:self.base_length]]
        for feature, offset in zip(self.features, self.offsets):
            part = frequencies[offset:offset + feature.shape[0]]
            assert part.shape[0] == feature.shape[0]
            parts.append(part)
        return torch.cat(parts, dim=0)

    def mask_rows(self, start, end, image_tokens):
        allowed = super().mask_rows(start, end, image_tokens)
        rows = torch.arange(start, end)
        entity = (rows >= self.base_length) & (rows < self.text_length)
        # Avoid the failed v2 isolation: entity text retains all image context,
        # including Local, plus the global VL/task text and its own entity text.
        allowed[entity, self.text_length:] = True
        return allowed

    def probe(self, query, key, block):
        super().probe(query, key, block)
        if self.attention_probe: self.attention_probe[-1]['stream'] = 'hidden-only native-context joint attention'
