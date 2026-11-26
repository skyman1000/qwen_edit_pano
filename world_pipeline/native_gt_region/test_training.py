"""CPU tests for the production compiler, routing and distributed reduction."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from . import data as d
from .cache import clause_start,encode_entities
from .model import FullGTContext,make_context
from .model import load_model,validate_adapters,IMAGE
from .train import latest,cpu_tree,save_checkpoint
from ..native_layout.regional_attention import project_regions
from ..id_binding_world.parallel import average_gradients,micro_indices,check_replicas
from ..object_world.runtime import region_weights,object_region_loss


def reduction_worker(rank,path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
    weight=torch.nn.Parameter(torch.tensor([1.,2.]));unused=torch.nn.Parameter(torch.tensor([7.]))
    parameters=torch.nn.ParameterList([weight,unused]);check_replicas(parameters)
    x=torch.tensor([[1.,3.],[2.,4.],[3.,5.],[4.,6.]])
    local=x[rank*2:rank*2+2]
    ((local@weight)**2).mean().backward();average_gradients(parameters)
    expected=2*(x*(x@weight.detach())[:,None]).mean(0)
    torch.testing.assert_close(weight.grad,expected);assert unused.grad is None
    dist.destroy_process_group()


class TrainingTests(unittest.TestCase):
    def test_prepared_full_dataset_uses_only_fixed_task_and_preserves_states(self):
        plan,rows=d.inputs()
        self.assertEqual(len(rows),8313)
        self.assertEqual({r['prompt'] for r in rows},{plan['instruction']})
        self.assertTrue(all(not {'caption','caption_path','conditioned_caption'} & set(r) for r in rows))
        self.assertEqual(sum(len(r['control_objects']) for r in rows),372954)
        self.assertEqual(sum(len(r['excluded_objects']) for r in rows),13101)

    def test_full_GT_filter_preserves_geometry_and_recovers_fine_names(self):
        objects=[dict(instance_id=str(i),category_id=39,center_local_m=[0.,0.,2. if i==1 else -2.],
            size_aabb_local_m=[1.,1.,1.],center_valid=True,size_valid=True) for i in (1,2,3)]
        metadata={'1':dict(mpcat40index='39',raw_category='vase',category='vase'),
            '2':dict(mpcat40index='39',raw_category='piano',category='piano'),
            '3':dict(mpcat40index='39',raw_category='object',category='object')}
        row=dict(id='synthetic',objects=objects)
        kept,dropped=d.compile_objects(row,metadata,{'39':'objects'})
        self.assertEqual([o['name'] for o in kept],['vase','piano'])
        self.assertEqual(dropped[0]['id'],'3')
        self.assertEqual(kept[1]['center_local_m'],objects[1]['center_local_m'])
        support,_=project_regions(kept,8,16,1)
        self.assertTrue(support[:,0].any() and support[:,1].any())
        self.assertEqual(len(row['objects']),3)

    def test_entity_routing_keeps_full_image_context_and_correct_offsets(self):
        ctx=FullGTContext([torch.randn(2,4),torch.randn(1,4)],
            torch.tensor([[1,0],[1,1],[0,1],[0,0]],dtype=torch.bool),[2,4])
        ctx.append(torch.randn(1,3,4),None)
        mask=ctx.mask_rows(0,12,6)
        self.assertTrue(mask[3:6,6:].all())
        self.assertFalse(mask[:3,3:6].any());self.assertFalse(mask[10:,3:6].any())
        self.assertTrue(mask[7,3:6].all());self.assertFalse(mask[9,3:6].any())
        self.assertEqual(ctx.text_rope(torch.arange(6)[:,None])[:,0].tolist(),[0,1,2,2,3,4])

    def test_empty_context_and_distinct_same_name_instances(self):
        global_emb=torch.randn(3,4)
        emb,ctx=make_context(dict(entity_lengths=torch.tensor([],dtype=torch.long),
            entity_offsets=torch.tensor([],dtype=torch.long)),global_emb)
        self.assertIsNone(ctx);torch.testing.assert_close(emb,global_emb[None])
        cache=dict(entity_lengths=torch.tensor([2,2]),entity_offsets=torch.tensor([1,1]),
            entities=torch.ones(4,4),support=torch.eye(2,dtype=torch.bool))
        emb,ctx=make_context(cache,global_emb)
        self.assertEqual(len(ctx.features),2)
        self.assertFalse(ctx.mask_rows(0,9,2)[3:5,5:7].any())

    def test_actual_tokenizer_clause_does_not_repeat_task(self):
        plan,_=d.inputs();tokenizer=AutoTokenizer.from_pretrained(plan['base_snapshot'],subfolder='tokenizer',
            local_files_only=True,use_fast=True)
        prefix='Picture 1: <|vision_start|><|image_pad|><|vision_end|>'
        task=plan['instruction']
        base=torch.tensor(tokenizer.encode(prefix+task+'<|im_end|>'))
        for name in ('chair','coffee table','tv','bath cabinet','ceiling fan'):
            full=torch.tensor(tokenizer.encode(prefix+task+'\nObject: '+name+'.<|im_end|>'))
            start,offset=clause_start(base,full,tokenizer.convert_tokens_to_ids('<|vision_end|>'),0)
            text=tokenizer.decode(full[start:])
            self.assertIn(name,text);self.assertNotIn('Expand this photo',text)
            self.assertEqual(start,offset)

    def test_filtered_instance_weights_preserve_global_supervision(self):
        ids=np.array([[1,1,2,2],[1,1,2,2]]);valid=np.ones_like(ids,dtype=bool)
        weights=region_weights(ids,valid,[1],(2,4))
        self.assertTrue((weights[:,2:]==0).all());self.assertAlmostEqual(float(weights.mean()),1.)
        pred=torch.ones(1,1,1,2,4,requires_grad=True);target=torch.zeros_like(pred)
        ((pred-target).square().mean()+.25*object_region_loss(pred,target,weights)).backward()
        self.assertTrue((pred.grad[...,2:]!=0).all())

    def test_real_processor_batched_entity_extraction_and_same_name_grouping(self):
        from transformers import Qwen2VLProcessor
        from diffusers import QwenImageEditPlusPipeline
        from PIL import Image
        plan,_=d.inputs()
        processor=Qwen2VLProcessor.from_pretrained(plan['base_snapshot'],subfolder='processor',local_files_only=True)
        native=QwenImageEditPlusPipeline(None,None,None,processor.tokenizer,processor,None)
        calls=[]
        def fake_hidden(input_ids,attention_mask,pixel_values,image_grid_thw,**kwargs):
            self.assertEqual(len(image_grid_thw),len(input_ids));calls.append(len(input_ids))
            return SimpleNamespace(last_hidden_state=input_ids[:,:,None].float().expand(-1,-1,4))
        encoder=SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=4)),model=fake_hidden)
        pipe=SimpleNamespace(processor=processor,tokenizer=processor.tokenizer,text_encoder=encoder,
            prompt_template_encode=native.prompt_template_encode,
            prompt_template_encode_start_idx=native.prompt_template_encode_start_idx)
        names=['chair','coffee table','tv','bath cabinet','ceiling fan','chair']
        result=encode_entities(pipe,Image.new('RGB',(224,224)),[{'name':n} for n in names],plan['instruction'],'cpu')
        self.assertEqual(calls,[4,1]);self.assertEqual(len(result['entity_lengths']),6)
        features=result['entities'].split(result['entity_lengths'].tolist())
        for name,feature in zip(names,features):
            text=processor.tokenizer.decode(feature[:,0].long())
            self.assertIn(name,text);self.assertNotIn('Expand this photo',text)
        torch.testing.assert_close(features[0],features[-1])

    def test_global_batch_partition_and_resume_checkpoint_selection(self):
        indices=[i for rank in (0,1) for i in micro_indices(7,8,rank,2)]
        self.assertEqual(indices,list(range(56,64)))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for step in (500,1000,1500):
                p=root/f'checkpoint-step{step:06d}';p.mkdir()
                if step<1500:(p/'COMPLETE.json').write_text('{}')
            self.assertEqual(latest(root).name,'checkpoint-step001000')
        tree=cpu_tree({'a':[torch.tensor(2.)]});self.assertEqual(tree['a'][0].device.type,'cpu')

    def test_two_rank_gradient_average_matches_full_batch(self):
        with tempfile.TemporaryDirectory() as td:
            torch.multiprocessing.start_processes(reduction_worker,args=(str(Path(td)/'gloo'),),
                nprocs=2,join=True,start_method='spawn')

    def test_production_loader_and_optimizer_checkpoint_resume(self):
        from diffusers import QwenImageTransformer2DModel
        from peft import LoraConfig,get_peft_model_state_dict,set_peft_model_state_dict
        from safetensors.torch import save_file,load_file
        def tiny():
            torch.manual_seed(4321)
            return QwenImageTransformer2DModel(patch_size=2,in_channels=16,out_channels=4,
                num_layers=2,attention_head_dim=16,num_attention_heads=2,joint_attention_dim=32,
                axes_dims_rope=(4,6,6),zero_cond_t=True)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            source=tiny();source.add_adapter(LoraConfig(r=2,lora_alpha=2,target_modules=IMAGE))
            save_file(get_peft_model_state_dict(source),str(root/'adapter_resume.safetensors'))
            d.atomic_json(root/'pano_config.json',dict(rank=2,lora_alpha=2,targets=IMAGE))
            d.atomic_json(root/'training_config.json',dict(lora_dropout=.1))
            plan=dict(base_checkpoint=str(root),base_snapshot='mocked-local-tiny',padding_columns=1)
            def load():
                with patch.object(QwenImageTransformer2DModel,'from_pretrained',return_value=tiny()):
                    return load_model(plan,2,torch.device('cpu'))
            model=load();params=validate_adapters(model);opt=torch.optim.AdamW(params,lr=1e-3,foreach=False)
            from research.world_evaluation.check_native_gt_region_training import make_sample,loss
            sample=make_sample()
            with torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False):value=loss(model,sample)
            value.backward();opt.step();opt.zero_grad(set_to_none=True)
            config=dict(effective_batch=8,random_policy='CPU synthetic test')
            with patch('torch.cuda.get_rng_state',return_value=torch.zeros(1,dtype=torch.uint8)):
                save_checkpoint(root,1,model,opt,config)
            checkpoint=latest(root);restored=load()
            result=set_peft_model_state_dict(restored,load_file(str(checkpoint/'control.safetensors')),adapter_name='control')
            self.assertFalse(result.unexpected_keys)
            self.assertFalse(any('.control.' in k for k in result.missing_keys))
            other=torch.optim.AdamW(validate_adapters(restored),lr=1e-3,foreach=False)
            other.load_state_dict(torch.load(checkpoint/'optimizer.pt',weights_only=True))
            for current,optimizer in ((model,opt),(restored,other)):
                with torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False):v=loss(current,sample)
                v.backward();optimizer.step()
            for a,b in zip(model.parameters(),restored.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
