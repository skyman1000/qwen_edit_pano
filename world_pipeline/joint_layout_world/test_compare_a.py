"""CPU regression: full-schedule controls, provenance, and no premature GT read."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..build_polished_world import atomic_json,read
from . import compare_a as c, inference as e


class CompareTests(unittest.TestCase):
    def test_expanded_selection_retains_old6_balances_houses_and_is_deterministic(self):
        rows=[dict(id=sid,split='val',scene_id=sid.split('_')[0]) for _,sid in c.CASES]
        for h in range(11):
            rows.extend(dict(id=f'new{h}_view{i}',split='val',scene_id=f'new{h}') for i in range(8))
        rows.append(dict(id='TRAIN_ONLY',split='train',scene_id='train_house'))
        a=c.expanded_cases(rows,30);b=c.expanded_cases(list(reversed(rows)),30)
        self.assertEqual(a,b);self.assertEqual(a[:6],list(c.CASES))
        self.assertEqual(len({sid for label,sid in a}),30)
        self.assertNotIn('TRAIN_ONLY',{sid for label,sid in a})
        from collections import Counter
        byid={r['id']:r for r in rows};counts=Counter(byid[sid]['scene_id'] for label,sid in a)
        self.assertEqual(len(counts),14)
        self.assertLessEqual(max(counts.values())-min(counts.values()),1)

    def fixture(self,output):
        case=dict(id='fixture',label='room',seed=1,source={},changes={'changes':[{'slot':1}]})
        protocol=dict(cases=[case],workers={})
        execution=dict(signature={'uuid':'fixture'},memory='model_cpu_offload')
        for model in c.MODELS:
            wp=dict(version='fixture',arm=model,checkpoint='/fixture/'+model,checkpoint_files={},
                cases=[case],modes=list(c.MODES[model]),early_steps=9,height=64,width=128)
            protocol['workers'][model]=wp
            folder=output/model/case['id'];folder.mkdir(parents=True)
            atomic_json(output/model/'EXECUTION.json',execution)
            Image.new('RGB',(32,32),(100,100,100)).save(folder/'local.png')
            for mode in wp['modes']:
                wanted=e.expected(wp,case,mode)
                active=wanted['enabled_steps']
                atomic_json(folder/(mode+'.json'),dict(**wanted,execution=execution,
                    actual_object_branch_calls=wanted['branch_calls'],
                    actual_cfg_calls=dict(policy='both',cond=28,uncond=28,disabled_uncond=0),
                    schedule=[dict(step=i,world_enabled=i<active) for i in range(28)]))
                value=130 if mode=='full_wrong' else 100
                Image.new('RGB',(128,64),(value,value,value)).save(folder/(mode+'.png'))
        return protocol

    def test_full_wrong_has56_calls_and_rejects_early_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root);wp=p['workers']['joint10000']
            wanted=e.expected(wp,p['cases'][0],'full_wrong')
            self.assertEqual(wanted['enabled_steps'],28)
            self.assertEqual(set(wanted['branch_calls'].values()),{56})
            path=root/'joint10000/fixture/full_wrong.json';r=read(path)
            r['actual_object_branch_calls']=dict.fromkeys(('20','40','59'),18);atomic_json(path,r)
            with self.assertRaises(ValueError):c.validate_records(root/'joint10000',wp)

    def test_incomplete_and_other_gpu_never_read_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root);png=root/'joint10000/fixture/full_wrong.png';png.unlink()
            with patch.object(c,'target_image') as gt:
                with self.assertRaises(ValueError):c.summarize({'height':64},{},p,root)
                gt.assert_not_called()
            Image.new('RGB',(128,64)).save(png)
            wp=p['workers']['joint10000'];ex=dict(signature={'uuid':'different'},memory='model_cpu_offload')
            atomic_json(root/'joint10000/EXECUTION.json',ex)
            for mode in wp['modes']:
                path=root/'joint10000/fixture'/(mode+'.json');r=read(path);r['execution']=ex;atomic_json(path,r)
            with patch.object(c,'target_image') as gt:
                with self.assertRaises(ValueError):c.summarize({'height':64},{},p,root)
                gt.assert_not_called()

    def test_summary_separates_oracle_error_and_wrong_state_sensitivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root)
            with patch.object(c,'target_image',return_value=Image.new('RGB',(128,64),(100,100,100))), \
                 patch('qwen_edit_pano.paired_data.local_image',return_value=Image.new('RGB',(32,32),(100,100,100))), \
                 patch.object(c,'identity',return_value={}),patch.object(c,'select_objects',return_value=[]), \
                 patch.object(c,'quality_views') as views:
                c.summarize({'height':64,'names':{}},{'fixture':{}},p,root)
                self.assertEqual(views.call_count,2)
            metrics=read(root/'METRICS.json')
            self.assertEqual(len(metrics['rows']),3)
            self.assertFalse(any(r['mode']=='full_wrong' for r in metrics['rows']))
            self.assertTrue(all(r['selected_instance_RGB_MAE'] is None for r in metrics['rows']))
            self.assertTrue(all(not r['exact_pixels_equal'] for r in metrics['sensitivity']))
            self.assertAlmostEqual(metrics['sensitivity'][0]['all_RGB_MAE'],30/255,places=6)
            self.assertTrue((root/'COMPLETE.json').is_file())

    def test_natural_only_scores_three_groups_without_wrong_state_or_state_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=self.fixture(root)
            for name in c.MODELS:
                wp=p['workers'][name];wp['modes'].remove('full_wrong')
                folder=root/name/'fixture'
                (folder/'full_wrong.png').unlink();(folder/'full_wrong.json').unlink()
            with patch.object(c,'target_image',return_value=Image.new('RGB',(128,64),(100,100,100))), \
                 patch('qwen_edit_pano.paired_data.local_image',return_value=Image.new('RGB',(32,32),(100,100,100))), \
                 patch.object(c,'identity',return_value={}),patch.object(c,'select_objects',return_value=[]), \
                 patch.object(c,'quality_views') as views:
                c.summarize({'height':64,'names':{}},{'fixture':{}},p,root)
                self.assertEqual(views.call_count,1)
            metrics=read(root/'METRICS.json');complete=read(root/'COMPLETE.json')
            self.assertEqual(len(metrics['rows']),3);self.assertEqual(metrics['sensitivity'],[])
            self.assertEqual(complete['images'],3);self.assertIsNone(complete['state_visualization'])


if __name__=='__main__':unittest.main()
