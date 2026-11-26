"""CPU regression on real tiny Qwen Edit, LoRA, padding and checkpoint replay."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .. import oracle_test
from ..oracle_memory import ActivationStorage, training_autocast
from ..grounded_world.continue_train import predict
from .runtime import WorldBranch
from .train import save_checkpoint
from . import data as d


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def setup(self, checkpointed=False, mode='temporary'):
        model=oracle_test.model(checkpointed,mode).bfloat16()
        features=torch.randn(42,32,generator=torch.Generator().manual_seed(87))
        torch.manual_seed(71)
        world=WorldBranch(32,features,blocks=(0,2),width=16,heads=2)
        world.attach(model)
        kwargs=oracle_test.inputs(mode)
        for key in ('hidden_states','encoder_hidden_states'):kwargs[key]=kwargs[key].bfloat16()
        state=(torch.tensor([[0,3,22]]),torch.tensor([[[0.]*8,[1.,2.,3.,1.,1.,1.,1.,1.],
            [-1.,0.,-2.,1.,2.,1.,1.,1.]]]),torch.ones(1,3,dtype=torch.bool))
        return model,world,kwargs,state

    def opened(self, world):
        with torch.no_grad():
            for b in world.branches.values():b.output.weight.normal_(std=.02)

    def test_zero_output_exact_base_and_empty_bypass(self):
        for mode in ('temporary','persistent'):
            model,w,kw,state=self.setup(mode=mode)
            with torch.inference_mode():
                w.set_world(None);base=model(**kw)[0]
                w.set_world(state);zero=model(**kw)[0]
                torch.testing.assert_close(base,zero,rtol=0,atol=0)
                self.opened(w);on=model(**kw)[0]
                self.assertGreater(float((on-base).abs().sum()),0.)
                empty=tuple(t[:,:1] for t in state);w.set_world(empty)
                torch.testing.assert_close(model(**kw)[0],base,rtol=0,atol=0)
                w.set_world(None)
                torch.testing.assert_close(model(**kw)[0],base,rtol=0,atol=0)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertFalse(any('transformer_blocks' in k for k in w.state_dict()))
            self.assertFalse(hasattr(w.branches['2'],'object_q'))

    def test_generation_only_starts_output_then_encoder_and_joint_parameters(self):
        model,w,kw,state=self.setup(True)
        opt=torch.optim.AdamW(w.parameters(),lr=1e-3,eps=1e-6)
        output_seen=encoder_seen=False
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            with training_autocast('cpu'):
                y=predict(model,w,state,kw,64)
                loss=y.float().square().mean()
            w.clear_context();loss.backward()
            output_seen |= all(b.output.weight.grad.count_nonzero()>0 for b in w.branches.values())
            encoder_seen |= w.encoder.semantic[0].weight.grad.count_nonzero()>0
            if step==0:
                self.assertEqual(int(w.encoder.semantic[0].weight.grad.count_nonzero()),0)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in w.parameters()))
            opt.step();self.assertEqual(d.optimizer_step(opt),step+1)
        self.assertTrue(output_seen and encoder_seen)
        self.assertGreater(int(w.encoder.geometry[1].weight.grad.count_nonzero()),0)
        for b in w.branches.values():
            self.assertGreater(int(b.image_qkv.weight.grad.count_nonzero()),0)
            self.assertGreater(int(b.object_kv.weight.grad.count_nonzero()),0)
        self.assertGreater(int(w.branches['0'].object_q.weight.grad.count_nonzero()),0)

    def test_checkpoint_replay_mutated_state_offload_and_layout_gradients(self):
        results=[]
        for ckpt,offload in ((False,False),(True,False),(True,True)):
            model,w,kw,state=self.setup(ckpt);self.opened(w)
            with ActivationStorage(offload,'cpu').context():
                with training_autocast('cpu'):
                    y=predict(model,w,state,kw,64)
                    loss=y.float().square().mean()
                # Simulate other pictures/CFG calls before backward recomputes.
                w.set_world(tuple(t[:,:1] for t in state));w.clear_context()
                loss.backward()
            results.append((y.detach(),{n:p.grad.clone() for n,p in w.named_parameters()}))
        for y,grads in results[1:]:
            torch.testing.assert_close(y,results[0][0],rtol=0,atol=0)
            for key in grads:torch.testing.assert_close(grads[key],results[0][1][key],rtol=0,atol=0)

    def test_permutation_padding_missing_geometry_and_input_immutability(self):
        model,w,kw,state=self.setup();self.opened(w)
        before=tuple(t.clone() for t in state)
        permutation=torch.tensor([0,2,1]);other=tuple(t[:,permutation] for t in state)
        with torch.inference_mode():
            a=predict(model,w,state,kw,64);b=predict(model,w,other,kw,64)
            torch.testing.assert_close(a,b,rtol=.02,atol=.01)
            padded=tuple(torch.cat((t,t[:,-1:]),1) for t in state)
            padded[2][0,-1]=False;padded[1][0,-1]=999
            torch.testing.assert_close(a,predict(model,w,padded,kw,64),rtol=0,atol=0)
            unknown=state[1].clone();unknown[:,:,6:]=0
            expected=w.encoder.geometry(unknown)
            unknown[:,:,:6]=999
            torch.testing.assert_close(expected,w.encoder.geometry(unknown),rtol=0,atol=0)
        for x,y in zip(state,before):torch.testing.assert_close(x,y,rtol=0,atol=0)
        with self.assertRaises(ValueError):w.set_supervision(('GT mask',))

    def test_own_adam_resume_and_old_version_rejection(self):
        model,w,kw,state=self.setup();opt=torch.optim.AdamW(w.parameters(),lr=1e-3,eps=1e-6)
        config=dict(version=d.VERSION,smoke=False)
        def step(m,v,o):
            o.zero_grad(set_to_none=True)
            with training_autocast('cpu'):loss=predict(m,v,state,kw,64).float().square().mean()
            v.clear_context();loss.backward();o.step()
        step(model,w,opt)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);ckpt=save_checkpoint(folder,w,opt,config,1)
            m2,w2,_,_=self.setup();o2=torch.optim.AdamW(w2.parameters(),lr=1e-3,eps=1e-6)
            self.assertEqual(d.resume_step(ckpt,config),1);d.restore(w2,o2,ckpt)
            step(model,w,opt);step(m2,w2,o2)
            for name,value in w.state_dict().items():torch.testing.assert_close(value,w2.state_dict()[name],rtol=0,atol=0)
            for a,b in zip(opt.state.values(),o2.state.values()):
                for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            with self.assertRaises(ValueError):d.resume_step(ckpt,dict(config,version='native_projection'))

    def test_region_support_filtering_balance_and_empty(self):
        ids=np.zeros((512,1024),dtype=np.int32);valid=np.zeros_like(ids,dtype=bool)
        ids[0,:64]=1;ids[1,:100]=2;ids[2,:63]=3;valid[:3]=ids[:3]>0
        objs=[dict(instance_id=str(i),category_id=c) for i,c in ((1,22),(2,39),(3,3))]
        weights,meta=d.reliable_weights(ids,valid,objs,(128,256))
        self.assertEqual(meta['eligible_instances'],1)
        self.assertAlmostEqual(float(weights.mean()),1.)
        self.assertEqual(float(weights[1:].sum()),0.)
        zero,meta=d.reliable_weights(ids,valid,objs[1:],(128,256))
        self.assertTrue(meta['no_eligible_instances']);self.assertEqual(float(zero.sum()),0.)

    def test_two_local_means_equal_global_four_sample_gradient(self):
        def gradients(indices,scale):
            model,w,kw,state=self.setup();self.opened(w)
            for index in indices:
                value=tuple(t.clone() for t in state);value[1][0,1,0]+=.3*index
                with training_autocast('cpu'):
                    loss=predict(model,w,value,kw,64).float().square().mean()*scale
                w.clear_context();loss.backward()
            return {n:p.grad.clone() for n,p in w.named_parameters()}
        full=gradients(range(4),.25);a=gradients(range(2),.5);b=gradients(range(2,4),.5)
        for name in full:torch.testing.assert_close(full[name],(a[name]+b[name])/2,rtol=2e-5,atol=2e-7)


if __name__=='__main__':unittest.main()
