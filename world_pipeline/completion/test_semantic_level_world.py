"""CPU contracts and explicit controlled replies; never fresh model results."""
from copy import deepcopy
import math
import os
from pathlib import Path
import subprocess
import unittest

from ..common import ROOT,read,write,sha
from . import semantic_level_contracts as c
from . import semantic_level_world as model
from . import test_organized_local_world as fixtures
from .test_context_world import attributes

BASELINE=ROOT/'qwen_edit_pano/outputs/context_world_completion_20261109_111111_BBapQI'


class Provider:
    def __init__(self,bad_vertical=False,partial=False,mug=False,region=False,duplicate=False):
        self.calls=[];self.bad_vertical=bad_vertical;self.partial=partial;self.mug=mug
        self.region=region;self.duplicate=duplicate

    def ask(self,image,prompt,path,**kwargs):
        path=Path(path);stage=path.stem;scene=path.parents[2]
        obs=read(scene/'observation/qwen/observer3d/G_obs.json')
        ref=obs['objects'][0]['track_id'] if obs['objects'] else '@camera'
        self.calls.append(dict(stage=stage,prompt=prompt,visual=image is not None))
        if stage=='scene_context':
            assert image is not None
            value=dict(scene_use='plausible residential use',unseen_organization='a coherent hidden continuation')
        else:
            assert image is None,'Only functional context may receive the RGB'
            if stage=='joint_hidden_objects':
                rows=[dict(attributes(ref,'table',-2.),size_m=[.8,.8,.6]),
                      dict(attributes(ref,'chair',2.),size_m=[.5,1.4,.5])]
                if self.mug:rows[1]['name']='ceramic mug on countertop'
                if self.region:rows.append(attributes(ref,'covered_walkway',4.))
                if self.duplicate:rows=[attributes(ref),attributes(ref)]
                value=dict(new_objects=rows)
            elif stage.startswith('category_'):
                if self.region and stage.endswith('002'):value=dict(category_id=None,entity_kind='spatial_region')
                else:
                    assert 'PHYSICAL_NOUN: mug' in prompt and 'on countertop' not in prompt
                    value=dict(category_id=39,entity_kind='physical_object')
            elif stage=='vertical_layout':
                if self.bad_vertical:value=dict(wrong_envelope=[])
                else:
                    value=dict(objects=[dict(id='new_000',target_y_point='bottom',level_y_m=-1.4,basis='plausible low-Y placement'),
                        dict(id='new_001',target_y_point='bottom',level_y_m=-1.4,basis='same hypothesized low-Y level')])
                    if self.partial:value['objects']=value['objects'][:1]
            elif stage=='duplicate_placement_refinement':
                value=dict(objects=[dict(id='new_001',along_m=-3.,clearance_m=2.,view_side='rear',yaw_deg=0.)])
            else:raise AssertionError('Unexpected stage '+stage)
        write(path.with_suffix('.json'),value);return value


class ContractTests(unittest.TestCase):
    def test_subject_isolated_from_location_and_plurality(self):
        mug=c.name_review('ceramic mug on countertop')
        self.assertEqual(mug['classification_name'],'mug');self.assertNotIn('countertop',mug['noun_core'])
        self.assertEqual(c.name_review('stacked laundry baskets')['category_id'],39)
        self.assertEqual(c.name_review('red baskets near cabinet')['category_id'],39)
        self.assertEqual(c.name_review('coat rack with clothes')['category_id'],31)

    def test_concrete_generic_category_and_exact_compounds_remain_supported(self):
        self.assertEqual(c.name_review('shower curtain rod')['category_id'],39)
        self.assertEqual(c.name_review('coffee maker')['category_id'],37)
        self.assertEqual(c.name_review('chest_of_drawers')['category_id'],13)
        self.assertEqual(c.name_review('coat')['category_id'],38)

    def test_outside_noun_and_inside_noun_with_outside_location_are_distinct(self):
        self.assertEqual(c.name_review('rug on table')['status'],'excluded')
        self.assertEqual(c.name_review('mug on floor')['classification_name'],'mug')
        self.assertNotEqual(c.name_review('mug on floor')['status'],'excluded')

    def test_scope_region_exclusion_and_legacy_missing_scope_is_explicitly_uncertain(self):
        self.assertEqual(c.category_answer(dict(category_id=None,entity_kind='spatial_region'))['entity_kind'],'spatial_region')
        with self.assertRaises(ValueError):c.category_answer(dict(category_id=39,entity_kind='spatial_region'))
        legacy=c.category_answer(dict(category_id=39))
        self.assertEqual(legacy['entity_kind'],'uncertain');self.assertFalse(legacy['scope_reported'])
        self.assertEqual(c.category_answer(dict(category_id=39,entity_kind='physical object'))['entity_kind'],'physical_object')
        with self.assertRaises(ValueError):c.category_answer(dict(category_id=999,entity_kind='physical_object'))

    def records(self):
        bank=c.reference_bank(dict(objects=[]))
        raw=dict(new_objects=[dict(attributes(),size_m=[.6,.8,.6]),dict(attributes(name='cabinet',along=-2.),size_m=[.8,1.8,.6])])
        return bank,c.proposal(raw,bank)['records']

    def test_shared_bottom_hypothesis_gives_different_centres_for_different_heights(self):
        bank,records=self.records();before=deepcopy(records)
        value=dict(objects=[dict(id=r['id'],target_y_point='bottom',level_y_m=-1.5,basis='hypothesis') for r in records])
        audit=c.apply_vertical(value,records,bank,90.)
        self.assertEqual(audit['status'],'completed');self.assertEqual(len(audit['changes']),2)
        for a,b in zip(before,records):
            old=c.realize(a['accepted'],bank,90.)[0];new=c.realize(b['accepted'],bank,90.)[0]
            self.assertAlmostEqual(new['center'][1]-new['intrinsic_size'][1]/2,-1.5)
            self.assertEqual(new['center'][::2],old['center'][::2]);self.assertEqual(new['intrinsic_size'],old['intrinsic_size'])
        self.assertNotEqual(c.realize(records[0]['accepted'],bank,90.)[0]['center'][1],c.realize(records[1]['accepted'],bank,90.)[0]['center'][1])

    def test_elevated_bottom_and_mounted_center_need_not_share_one_level(self):
        bank,records=self.records()
        c.apply_vertical(dict(objects=[dict(id='new_000',target_y_point='bottom',level_y_m=-.5),
            dict(id='new_001',target_y_point='center',level_y_m=.4)]),records,bank,90.)
        self.assertAlmostEqual(c.realize(records[0]['accepted'],bank,90.)[0]['center'][1],-.1)
        self.assertAlmostEqual(c.realize(records[1]['accepted'],bank,90.)[0]['center'][1],.4)

    def test_nonzero_observed_reference_is_converted_not_treated_as_zero_origin(self):
        bank,records=self.records()
        bank['measured']=dict(name='fixture',height_m=1.,points=dict(bottom=-2.5,center=-2.,top=-1.5))
        records[0]['accepted']['vertical_ref_id']='measured'
        audit=c.apply_vertical(dict(objects=[dict(id='new_000',target_y_point='top',level_y_m=-.3)]),records,bank,90.)
        self.assertEqual(len(audit['decisions']),1)
        self.assertAlmostEqual(records[0]['accepted']['vertical_offset_m'],1.7)
        self.assertAlmostEqual(c.realize(records[0]['accepted'],bank,90.)[0]['center'][1],-.7)

    def test_vertical_frame_translation_moves_prediction_by_same_amount(self):
        bank,records=self.records();shifted=deepcopy(bank);other=deepcopy(records);shift=2.7
        for ref in shifted.values():ref['points']={k:v+shift for k,v in ref['points'].items()}
        c.apply_vertical(dict(objects=[dict(id='new_000',target_y_point='bottom',level_y_m=-1.4)]),records,bank,90.)
        c.apply_vertical(dict(objects=[dict(id='new_000',target_y_point='bottom',level_y_m=-1.4+shift)]),other,shifted,90.)
        first=c.realize(records[0]['accepted'],bank,90.)[0];second=c.realize(other[0]['accepted'],shifted,90.)[0]
        self.assertAlmostEqual(second['center'][1]-first['center'][1],shift)
        self.assertEqual(second['center'][::2],first['center'][::2])

    def test_bad_missing_and_conflicting_rows_retain_original_Y_without_erasing_objects(self):
        for rows in ([dict(id='new_000',target_y_point='bottom',level_y_m=None)],
                     [dict(id='new_000',target_y_point='center',level_y_m=0.),dict(id='new_000',target_y_point='center',level_y_m=1.)],
                     [dict(id='unknown',target_y_point='center',level_y_m=1.)]):
            bank,records=self.records();before=deepcopy(records)
            audit=c.apply_vertical(dict(objects=rows),records,bank,90.)
            self.assertEqual(records,before);self.assertTrue(audit['errors'])

    def test_vertical_reply_cannot_change_name_size_XZ_or_reference_identity(self):
        bank,records=self.records();before=deepcopy(records)
        audit=c.apply_vertical(dict(objects=[dict(id='new_000',name='another object',target_y_point='bottom',level_y_m=-1.)]),records,bank,90.)
        self.assertEqual(records,before)
        audit=c.apply_vertical(dict(objects=[dict(id='new_000',target_y_point='bottom',level_y_m=-1.,size_m=[99,99,99],along_m=99,vertical_ref_id='new_001')]),records,bank,90.)
        self.assertEqual(records[0]['accepted']['size_m'],before[0]['accepted']['size_m'])
        self.assertEqual(records[0]['accepted']['along_m'],before[0]['accepted']['along_m'])
        self.assertEqual(records[0]['accepted']['vertical_ref_id'],before[0]['accepted']['vertical_ref_id'])

    def test_zero_is_valid_and_does_not_force_numerical_diversity(self):
        bank,records=self.records()
        audit=c.apply_vertical(dict(objects=[dict(id=r['id'],target_y_point='center',level_y_m=0.) for r in records]),records,bank,90.)
        self.assertEqual(audit['status'],'completed')
        self.assertTrue(all(c.realize(r['accepted'],bank,90.)[0]['center'][1]==0 for r in records))


class PipelineTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source

    def prepared(self,empty=False):
        source,sid=self.source()
        if empty:
            obs=source/'scenes'/sid/'observation/qwen'
            for name in ('observer2d/G_2d.json','observer3d/G_obs.json'):
                p=obs/name;g=read(p);g['objects']=[];write(p,g)
            p=obs/'observer3d/config.json';g=read(p);g['source_sha256']=sha(obs/'observer2d/G_2d.json');write(p,g)
        root=self.base/'run';model.prepare(root,source);return root,sid

    def test_vertical_stage_changes_actual_world_Y_and_preserves_observed_prefix(self):
        root,sid=self.prepared();client=Provider();r=model.generate(root,client)['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['vertical_layout_status'],'completed')
        self.assertEqual(r['vertical_Y_changes'],2)
        obs=read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')['objects']
        state=read(root/'scenes'/sid/'completion/world_01/G_full.json')
        self.assertEqual(state['objects'][:len(obs)],obs)
        for o in state['objects'][len(obs):]:self.assertAlmostEqual(o['center_local_m']['value'][1]-o['intrinsic_size_m']['value'][1]/2,-1.4)
        self.assertEqual([c['stage'] for c in client.calls if c['visual']],['scene_context'])
        self.assertEqual(sum(c['stage']=='vertical_layout' for c in client.calls),1)

    def test_empty_O_is_legal_and_does_not_require_a_floor_or_support_graph(self):
        root,sid=self.prepared(empty=True);r=model.generate(root,Provider())['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['observed'],0)
        full=read(root/'scenes'/sid/'completion/world_01/G_full.json')
        self.assertTrue(all(o['local_evidence']=='unobserved' for o in full['objects']))
        self.assertTrue(all(not ({'host','dependencies','attachment','floor_plane'} & set(o)) for o in full['objects']))

    def test_model_classifies_mug_body_without_countertop_context(self):
        root,sid=self.prepared();client=Provider(mug=True);r=model.generate(root,client)['records'][0]
        self.assertTrue(r['world_exported'])
        state=read(root/'scenes'/sid/'completion/world_01/G_full.json')
        self.assertEqual(state['objects'][-1]['category_id']['value'],39)
        self.assertIn('PHYSICAL_NOUN: mug',next(c['prompt'] for c in client.calls if c['stage'].startswith('category_')))

    def test_explicit_region_is_excluded_and_other_instances_stay(self):
        root,sid=self.prepared();r=model.generate(root,Provider(region=True))['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['new'],2)
        self.assertEqual(r['excluded_ids'],['new_002'])
        decision=read(root/'scenes'/sid/'completion/proposal_audit.json')[2]['eligibility']
        self.assertEqual(decision['reason'],'spatial_region')

    def test_malformed_vertical_stage_does_not_delete_valid_inventory_or_resample(self):
        root,sid=self.prepared();client=Provider(bad_vertical=True);r=model.generate(root,client)['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['new'],2)
        self.assertEqual(r['vertical_layout_status'],'unavailable_original_Y_retained')
        self.assertEqual(sum(c['stage']=='joint_hidden_objects' for c in client.calls),1)

    def test_partial_vertical_response_updates_one_and_reports_original_for_other(self):
        root,sid=self.prepared();r=model.generate(root,Provider(partial=True))['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['vertical_predictions'],1)
        self.assertEqual(r['vertical_layout_status'],'partial_original_Y_retained')

    def test_duplicate_refinement_remains_after_vertical_pass_and_does_not_touch_Y(self):
        root,sid=self.prepared();r=model.generate(root,Provider(duplicate=True))['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['duplicate_body_pairs'],[])
        full=read(root/'scenes'/sid/'completion/world_01/G_full.json')
        self.assertAlmostEqual(full['objects'][-1]['center_local_m']['value'][1]-.45,-1.4)

    def test_real_rendering_and_resume(self):
        from PIL import Image
        root,sid=self.prepared(empty=True);client=Provider();model.generate(root,client)
        n=len(client.calls);model.generate(root,client);self.assertEqual(len(client.calls),n)
        model.report(root);folder=root/'report'/sid/'views'
        labels=read(folder/'labels.json');self.assertTrue(all(r['color']=='#e88c13' for r in labels))
        self.assertTrue(all(':' in r['label'] for r in labels))
        with Image.open(folder/'erp_overlay.png') as im:self.assertEqual(im.width,2*im.height)
        self.assertTrue((folder/'scene_3d.html').exists())

    def test_saved_nine_proposals_keep_valid_instances_while_recomputing_vertical_only(self):
        class Replay(Provider):
            def ask(self,image,prompt,path,**kwargs):
                path=Path(path);stage=path.stem;sid=path.parents[2].name
                self.calls.append(dict(stage=stage,prompt=prompt,visual=image is not None))
                folder=BASELINE/'scenes'/sid/'completion'
                if stage in ('scene_context','joint_hidden_objects'):
                    assert prompt==read(folder/'calls'/(stage+'.request.json'))['prompt'],'Initial functional/proposal prompt must remain unchanged'
                if stage=='vertical_layout':
                    audit=read(path.parents[1]/'proposal_audit.json')
                    value=dict(objects=[dict(id=r['id'],target_y_point='bottom',level_y_m=-1.4,basis='SYNTHETIC CPU REPLAY ONLY') for r in audit if r.get('outcome')=='ready'])
                elif stage.startswith('category_'):
                    if 'PHYSICAL_NOUN: walkway' in prompt:value=dict(category_id=None,entity_kind='spatial_region')
                    elif 'PHYSICAL_NOUN: mug' in prompt:value=dict(category_id=39,entity_kind='physical_object')
                    else:value=read(folder/'calls'/(stage+'.json'))
                else:value=read(folder/'calls'/(stage+'.json'))
                write(path.with_suffix('.json'),value);return value
        root=self.base/'replay';model.prepare(root,BASELINE);result=model.generate(root,Replay())
        self.assertEqual(result['status'],'complete_needs_review',result)
        self.assertEqual(len(result['records']),9)
        self.assertTrue(all(r['unresolved']==0 for r in result['records']))

    def test_launcher_module_and_nonzero_srun_status(self):
        root,_=self.prepared();fake=self.base/'bin';fake.mkdir();args=self.base/'args'
        (fake/'srun').write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAUPANO_TEST_SRUN_ARGS"\nexit 17\n');(fake/'srun').chmod(0o755)
        env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH'],CAUPANO_TEST_SRUN_ARGS=str(args));env.pop('SLURM_JOB_ID',None)
        result=subprocess.run(['/bin/bash',str(model.SCRIPT),'resume',str(root)],cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode,17,result.stdout)
        self.assertIn('qwen_edit_pano.world_pipeline.completion.semantic_level_world',args.read_text().splitlines())
        self.assertTrue((root/'report/results.json').exists())


if __name__=='__main__':unittest.main()
