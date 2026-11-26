"""CPU checks for geometry, input isolation, target noise and actual multi-ref Qwen."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image,ImageDraw
import torch

from ..build_polished_world import atomic_json
from . import layout as l,run as r


class LayoutTests(unittest.TestCase):
    def test_camera_projection_and_seam_leader(self):
        uv=l.project([[0,0,1],[1,0,0],[0,0,-1],[-1,0,0],[0,1,0]],width=400,height=200)
        np.testing.assert_allclose(uv,[[200,100],[300,100],[0,100],[100,100],[200,0]])
        image=Image.new('RGB',(400,200),'white');draw=ImageDraw.Draw(image)
        l.seam_line(draw,[390,100],[10,100],'black',400,200)
        pixels=np.asarray(image)
        self.assertTrue((pixels[100,0]==0).all());self.assertTrue((pixels[100,399]==0).all())
        self.assertTrue((pixels[100,200]==255).all())

    def test_names_use_specific_description_and_do_not_change_fields(self):
        state=dict(frame='local_view_x_right_y_image_up_z_forward_metres',scene_gt_used=False,objects=[dict(
            track_id='hidden_0',category_id={'value':39},raw_category='objects',description='landline telephone',
            center_local_m={'value':[1.,-.5,-2.],'valid':True},size_aabb_local_m={'value':[.2,.1,.3],'valid':True})])
        original=copy.deepcopy(state);objects=l.named_objects(state,[dict(id='hidden_0',code='N01')])
        image,meta=l.draw_layout(objects)
        self.assertEqual(image.size,(2048,1024));self.assertEqual(meta['labels_drawn'],1)
        self.assertEqual(meta['objects'][0]['name'],'landline telephone');self.assertEqual(state,original)
        self.assertEqual(meta['objects'][0]['center_local_m'],[1.,-.5,-2.])
        self.assertEqual(meta['objects'][0]['text'],'N01 landline telephone')
        state['objects'][0]['center_local_m']['valid']=False
        with self.assertRaises(ValueError):l.named_objects(state,[])


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_explicit_noise_matches_installed_native_packing(self):
        from diffusers import QwenImageEditPlusPipeline
        p=dict(height=64,width=128,latent_channels=4)
        actual=r.initial_noise(p,123)
        raw=torch.randn((1,1,4,8,16),generator=torch.Generator().manual_seed(123),dtype=torch.bfloat16)
        expected=QwenImageEditPlusPipeline._pack_latents(raw,1,4,8,16)
        self.assertTrue(torch.equal(actual,expected));self.assertTrue(torch.equal(actual,r.initial_noise(p,123)))
        self.assertFalse(torch.equal(actual,r.initial_noise(p,124)))

    def test_real_tiny_Qwen_receives_second_reference_and_same_target_without_hook_changes(self):
        from types import SimpleNamespace
        from diffusers import QwenImageTransformer2DModel
        from qwen_edit_pano.paired_circular import install_circular_padding
        from qwen_edit_pano.circular import pad_columns
        class Encoder(torch.nn.Module):
            def forward(self,**kwargs):return torch.zeros(1)
        torch.manual_seed(143)
        model=QwenImageTransformer2DModel(patch_size=2,in_channels=16,out_channels=4,num_layers=1,
            attention_head_dim=16,num_attention_heads=2,joint_attention_dim=32,axes_dims_rope=(4,6,6),zero_cond_t=True).eval()
        original=copy.deepcopy(model)
        install_circular_padding(model,1,'persistent');encoder=Encoder()
        pipe=SimpleNamespace(transformer=model,text_encoder=encoder);noise=r.initial_noise(dict(height=64,width=128,latent_channels=4),9)
        target=pad_columns(noise.float(),4,8,1)
        ref=torch.randn(1,4,16);extra=torch.randn(1,8,16)
        common=dict(timestep=torch.tensor([.5]),encoder_hidden_states=torch.randn(1,5,32),
            encoder_hidden_states_mask=torch.ones(1,5,dtype=torch.bool),return_dict=False)
        outputs=[]
        for n in (1,2):
            shapes=[[(1,4,8),(1,2,2),*([(1,2,4)] if n==2 else [])]]
            hidden=torch.cat([target,ref,*([extra] if n==2 else [])],1)
            with torch.inference_mode():before=model(hidden_states=hidden,img_shapes=shapes,**common)[0]
            probe=r.NativeProbe(pipe);probe.reset(noise,64,128,1)
            seen={}
            def record_rope(module,args,output):seen['rope']=output
            rope_handle=model.pos_embed.register_forward_hook(record_rope)
            with torch.inference_mode():
                encoder(image_grid_thw=torch.ones(n,3,dtype=torch.long));encoder(image_grid_thw=torch.ones(n,3,dtype=torch.long))
                for name in ('cond','uncond'):
                    with model.cache_context(name):after=model(hidden_states=hidden,img_shapes=shapes,**common)[0]
            observation=probe.result();probe.close();rope_handle.remove();r.validate_observation(observation,n,1)
            self.assertTrue(torch.equal(before,after));self.assertFalse(getattr(model,'_oracle_world_attached',False))
            expected_rope=original.pos_embed(shapes,max_txt_seq_len=5,device='cpu')
            torch.testing.assert_close(seen['rope'][0][40:],expected_rope[0][32:])
            torch.testing.assert_close(seen['rope'][1],expected_rope[1])
            outputs.append(after[:,:40])
        self.assertFalse(torch.allclose(outputs[0],outputs[1]))

    def test_reuse_requires_actual_two_reference_observations(self):
        p=dict(prompt=r.PROMPT,negative_prompt=' ',steps=28,text_cfg=4.,pano_lora_scale=.5,
            base_snapshot='/base',base_checkpoint='/pano',base_files={},cases=[dict(id='a',seed=3)])
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);folder=output/'generation/a';folder.mkdir(parents=True)
            ex={'gpu':'fixture'};atomic_json(output/'EXECUTION.json',ex)
            for arm,n in [('pano_only',1),('pano_layout',2)]:
                ob=dict(cfg_calls=dict(cond=28,uncond=28),forward_calls=56,reference_counts=[n],
                    first_target_matches_explicit_noise=True,VL_image_counts=[n,n])
                atomic_json(folder/(arm+'.json'),dict(**r.expected(p,p['cases'][0],arm),execution=ex,observed=ob))
                Image.new('RGB',(128,64)).save(folder/(arm+'.png'))
            self.assertEqual(r.pending(output,p),[])
            from ..build_polished_world import read
            path=folder/'pano_layout.json';v=read(path);v['observed']['reference_counts']=[1];atomic_json(path,v)
            with self.assertRaises(ValueError):r.pending(output,p)


if __name__=='__main__':unittest.main()
