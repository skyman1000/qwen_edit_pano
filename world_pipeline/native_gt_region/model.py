"""Native joint attention with per-forward full-state context and dual LoRA."""
from collections import Counter
from types import SimpleNamespace

import torch
from peft import LoraConfig, set_peft_model_state_dict
from peft.tuners.lora.layer import LoraLayer
from safetensors.torch import load_file

from ..build_polished_world import read
from ..native_layout.regional_attention import RegionalContext, RegionalProcessor

IMAGE = ['attn.to_q','attn.to_k','attn.to_v','attn.to_out.0']
TEXT = ['attn.add_q_proj','attn.add_k_proj','attn.add_v_proj','attn.to_add_out']


class FullGTContext(RegionalContext):
    def __init__(self, features, support, offsets, chunk_size=256):
        super().__init__(features,support,chunk_size)
        self.offsets = offsets

    def text_rope(self, frequencies):
        parts=[frequencies[:self.base_length]]
        for feature, offset in zip(self.features,self.offsets):
            part=frequencies[offset:offset+len(feature)]
            if len(part)!=len(feature): raise ValueError('Entity RoPE offset exceeds native positions')
            parts.append(part)
        return torch.cat(parts)

    def mask_rows(self, start, end, image_tokens):
        allowed=super().mask_rows(start,end,image_tokens)
        rows=torch.arange(start,end)
        entity=(rows>=self.base_length)&(rows<self.text_length)
        allowed[entity,self.text_length:]=True  # Preserve full Edit image context.
        return allowed


class TrainingProcessor:
    def __init__(self, original): self.original=original

    def __call__(self,attn,hidden_states,encoder_hidden_states=None,encoder_hidden_states_mask=None,
            attention_mask=None,image_rotary_emb=None,regional_context=None):
        if regional_context is None:
            return self.original(attn,hidden_states,encoder_hidden_states,encoder_hidden_states_mask,
                attention_mask,image_rotary_emb)
        fixed=SimpleNamespace(context=regional_context,regional_active=True,branch='cond',step_index=-1,calls=Counter())
        return RegionalProcessor(self.original,fixed)(attn,hidden_states,encoder_hidden_states,
            encoder_hidden_states_mask,attention_mask,image_rotary_emb)


def freeze_base(model):
    for name,p in model.named_parameters():
        p.requires_grad_('.control.' in name)
        if p.requires_grad: p.data=p.data.float()
    for module in model.modules():
        if isinstance(module,LoraLayer) and 'pano' in module.lora_dropout:
            module.lora_dropout['pano'].eval()


def validate_adapters(model):
    trainable=[]
    for name,p in model.named_parameters():
        if p.requires_grad:
            if '.control.' not in name or p.dtype!=torch.float32: raise AssertionError(name)
            trainable.append(p)
    if not trainable: raise AssertionError('Control LoRA is frozen')
    for module in model.modules():
        if not isinstance(module,LoraLayer): continue
        if 'pano' in module.scaling:
            if module.scaling['pano']!=.5 or module.lora_dropout['pano'].training:
                raise AssertionError('Panorama scale/dropout changed')
        if 'control' in module.scaling and module.scaling['control']!=1.:
            raise AssertionError('Control scale changed')
    return trainable


def load_model(plan, rank, device):
    from pathlib import Path
    from diffusers import QwenImageTransformer2DModel
    from qwen_edit_pano.paired_circular import install_circular_padding
    base=Path(plan['base_checkpoint']);pano=read(base/'pano_config.json');old=read(base/'training_config.json')
    model=QwenImageTransformer2DModel.from_pretrained(plan['base_snapshot'],subfolder='transformer',
        torch_dtype=torch.bfloat16,local_files_only=True,low_cpu_mem_usage=True).requires_grad_(False)
    model.add_adapter(LoraConfig(r=pano['rank'],lora_alpha=pano['lora_alpha'],lora_dropout=old['lora_dropout'],
        target_modules=pano['targets']),adapter_name='pano')
    result=set_peft_model_state_dict(model,load_file(str(base/'adapter_resume.safetensors')),adapter_name='pano')
    if result.unexpected_keys or any('lora_' in k for k in result.missing_keys):
        raise ValueError('Incomplete Panorama weights')
    model.to(dtype=torch.bfloat16)  # Frozen Panorama uses the native BF16 base precision.
    torch.manual_seed(0)
    model.add_adapter(LoraConfig(r=rank,lora_alpha=rank,lora_dropout=0.,target_modules=IMAGE+TEXT,
        init_lora_weights='gaussian'),adapter_name='control')
    model.set_adapters(['pano','control'],weights=[.5,1.]);model.train();freeze_base(model)
    model.set_attn_processor({name:TrainingProcessor(proc) for name,proc in model.attn_processors.items()})
    install_circular_padding(model,plan['padding_columns'],'temporary')
    model.enable_gradient_checkpointing();model.to(device)
    validate_adapters(model)
    return model


def make_context(cache, global_embedding,chunk_size=256):
    lengths=cache['entity_lengths'].tolist();offsets=cache['entity_offsets'].tolist()
    if not lengths: return global_embedding[None],None
    features=list(cache['entities'].split(lengths))
    ctx=FullGTContext(features,cache['support'],offsets,chunk_size)
    emb,_=ctx.append(global_embedding[None],None)
    return emb,ctx
