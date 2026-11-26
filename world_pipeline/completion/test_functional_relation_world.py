"""Synthetic CPU contracts and renderer/launcher integration, never model inference."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image

from ..common import read, write
from . import functional_relation_contracts as c
from . import functional_relation_world as model
from . import test_joint_translation_world as old_tests
from . import test_organized_local_world as fixtures


def beside(a='a',b='b',rid='r1',**kwargs):
    return dict(id=rid,type='beside',a=a,b=b,axis='x',side='positive',gap_m=[.1,.3],
        cross_offset_m=[-.2,.2],purpose='Keep independently used entities adjacent without stacking',**kwargs)


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_tests.GeometryTests.setUpClass()
        cls.template=old_tests.GeometryTests.template;cls.obj_template=old_tests.GeometryTests.obj_template
    obj=old_tests.GeometryTests.obj
    states=old_tests.GeometryTests.states

    def run_intents(self,rows,decisions=None,new=None,obs=None):
        before,observed=self.states(new,obs)
        parsed=c.proposal(dict(intents=rows),before,observed)
        valid=[r['accepted'] for r in parsed['records'] if r['accepted']]
        review=c.review_answer(dict(decisions=decisions if decisions is not None else [dict(id=r['id'],decision='allow',reason='Synthetic compatible intent') for r in valid]),valid)
        final,audit=c.solve(before,observed,c.gate(parsed,review),90.,[1024,768])
        c.preserve(before,final,observed,90.,[1024,768])
        return before,final,audit,parsed,review

    def test_bounded_whole_box_gap_and_fixed_height(self):
        before,after,audit,_,_=self.run_intents([beside()])
        bank=c.old.objects(after);delta=bank['a']['center_local_m']['value'][0]-bank['b']['center_local_m']['value'][0]
        self.assertGreaterEqual(delta-1.,.1-1e-6);self.assertLessEqual(delta-1.,.3+1e-6)
        self.assertEqual([o['center_local_m']['value'][1] for o in before['objects']],[o['center_local_m']['value'][1] for o in after['objects']])
        self.assertEqual(len(audit['changes']),2);self.assertFalse(audit['after_overlap_pairs'])

    def test_semantic_reject_uncertain_missing_and_duplicate_actually_block(self):
        for decisions in ([dict(id='r1',decision='reject',reason='Wrong function')],
            [dict(id='r1',decision='uncertain',reason='Unsupported use')],[],
            [dict(id='r1',decision='allow',reason='ok'),dict(id='r1',decision='allow',reason='again')],
            [dict(id='r1'),dict(id='r1',decision='allow',reason='ok')],
            [dict(id='r1',decision='allow',reason='ok'),dict(id='r1')],
            [dict(id='r1',decision='wrong',reason='bad'),dict(id='r1',decision='allow',reason='ok')]):
            before,after,audit,_,_=self.run_intents([beside()],decisions)
            self.assertEqual(before,after);self.assertFalse(audit['changes'])

    def test_relative_window_is_signed_centre_difference(self):
        r=dict(id='r1',type='relative_window',a='a',b='b',offset_x_m=[-.2,.2],offset_z_m=[.4,.6],purpose='Synthetic relative placement')
        _,after,audit,_,_=self.run_intents([r]);a,b=after['objects']
        self.assertAlmostEqual(a['center_local_m']['value'][2]-b['center_local_m']['value'][2],.4)
        self.assertTrue(audit['changes'])

    def test_no_intents_exact_identity_empty_observation_and_empty_inventory(self):
        for new in (None,[]):
            before,after,audit,_,_=self.run_intents([],new=new)
            self.assertEqual(before,after);self.assertFalse(audit['changes'])
        unknown=self.obj('o',[0.,1.,5.],observed=True)
        unknown['center_local_m'].update(value=None,valid=False,unknown_reason='synthetic_unknown')
        before,after,audit,_,_=self.run_intents([],obs=[unknown])
        self.assertEqual(before,after);self.assertFalse(audit['changes'])

    def test_top_operations_y_or_attributes_cannot_enter_solver(self):
        for row in (dict(beside(),type='on_top'),dict(beside(),offset_y_m=[0.,1.]),dict(beside(),size_m=[1,2,3]),
                    dict(beside(),gap_m=[-.1,.3]),dict(beside(),gap_m=[2.,1.]),dict(beside(),axis='y'),dict(beside(),a='unknown')):
            before,after,audit,parsed,_=self.run_intents([row])
            self.assertEqual(before,after);self.assertTrue(parsed['errors'])

    def test_two_independent_components_only_reviewed_one_moves(self):
        new=[self.obj('a',[.1,0.,-5.]),self.obj('b',[-.1,0.,-5.]),self.obj('c',[10.,1.,-5.]),self.obj('d',[10.1,1.,-5.])]
        _,_,audit,_,_=self.run_intents([beside(),beside('c','d','r2')],
            [dict(id='r1',decision='reject',reason='Unsupported'),dict(id='r2',decision='allow',reason='Compatible')],new)
        self.assertEqual({r['id'] for r in audit['changes']},{'c','d'})

    def test_conflict_and_far_moves_retain_original_with_lp_reason(self):
        for rows in ([beside(),beside('b','a','r2')],[dict(beside(),gap_m=[100.,101.])]):
            before,after,audit,_,_=self.run_intents(rows)
            self.assertEqual(before,after);self.assertFalse(audit['components'][0]['linear_feasible'])

    def test_visibility_observed_and_all_nonposition_fields_preserved(self):
        obs=[self.obj('o',[0.,1.,5.],observed=True)]
        before,after,audit,_,_=self.run_intents([beside()],obs=obs)
        self.assertEqual(before['objects'][0],after['objects'][0]);self.assertTrue(audit['object_geometry_passed'])
        for a,b in zip(before['objects'],after['objects']):
            q=deepcopy(b);q['center_local_m']['value']=a['center_local_m']['value'];self.assertEqual(q,a)
        broken=deepcopy(after);broken['objects'][-1]['center_local_m']['value'][1]+=.1
        with self.assertRaisesRegex(ValueError,'Y changed'):c.preserve(before,broken,dict(objects=obs),90.,[1024,768])

    def test_new_overlap_rolls_back_without_claiming_all_original_overlap_invalid(self):
        new=[self.obj('a',[.1,0.,-5.]),self.obj('b',[-.1,0.,-5.]),self.obj('c',[1.5,0.,-5.])]
        before,after,audit,_,_=self.run_intents([beside()],new=new)
        self.assertEqual(before,after);self.assertEqual(audit['components'][0]['status'],'new_overlap_original_retained')

    def test_consistent_redundant_equalities_and_permutation(self):
        row=dict(beside(),gap_m=[.1,.1],cross_offset_m=[0.,0.]);same=dict(row,id='r2')
        _,a,aa,_,_=self.run_intents([row,same]);_,b,_,_,_=self.run_intents([same,row])
        self.assertEqual(aa['components'][0]['status'],'accepted')
        np.testing.assert_allclose(a['objects'][0]['center_local_m']['value'],b['objects'][0]['center_local_m']['value'],atol=1e-7)


class Reply:
    def __init__(self,decision='allow',empty=False,bad_review=False,error_stage=None):
        self.calls=[];self.decision=decision;self.empty=empty;self.bad_review=bad_review;self.error_stage=error_stage
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;self.calls.append(dict(stage=stage,image=image,prompt=prompt))
        if stage==self.error_stage:raise RuntimeError('Synthetic backend failure')
        if stage=='functional_intents':value=dict(intents=[] if self.empty else [beside('new_000','new_001')])
        elif stage=='intent_semantic_review':value=dict(wrong=[]) if self.bad_review else dict(decisions=[dict(id='r1',decision=self.decision,reason='Synthetic role and function judgement')])
        else:raise AssertionError('Unexpected model stage '+stage)
        write(Path(path).with_suffix('.json'),value);return value


class PipelineTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source

    def prepared(self,overlap=True,comparison=False):
        old,v1,sid=old_tests.PipelineTests.prepared(self,overlap=overlap)
        if comparison:model.e1.generate(old,old_tests.Reply())
        root=self.base/'reviewed';model.prepare(root,v1,old if comparison else None)
        return root,sid

    def test_two_calls_fixed_inventory_resume_and_audit_tampering(self):
        root,sid=self.prepared();client=Reply();row=model.generate(root,client)['records'][0]
        self.assertEqual([r['stage'] for r in client.calls],['functional_intents','intent_semantic_review'])
        self.assertTrue(all(r['image'] is None for r in client.calls));self.assertEqual(row['model_allowed_intents'],1)
        self.assertGreater(row['moved_objects'],0);self.assertTrue(row['Y_preserved']);self.assertFalse(row['semantics_verified'])
        model.generate(root,client);self.assertEqual(len(client.calls),2)
        p=root/'scenes'/sid/'completion/semantic_review.json';write(p,dict(tampered=True))
        with self.assertRaisesRegex(ValueError,'cached completion changed'):model.generate(root,client)

    def test_rejected_intent_produces_zero_position_changes(self):
        root,sid=self.prepared();row=model.generate(root,Reply(decision='reject'))['records'][0]
        self.assertEqual(row['model_allowed_intents'],0);self.assertEqual(row['moved_objects'],0)
        self.assertEqual(row['refinement_status'],'no_model_approved_intents_original_retained')

    def test_no_gate_calls_and_empty_plan_are_explicit(self):
        root,sid=self.prepared(overlap=False);client=Reply();row=model.generate(root,client)['records'][0]
        self.assertFalse(client.calls);self.assertFalse(row['gate_triggered'])
        self.base=self.base/'next';self.base.mkdir();root,sid=self.prepared()
        client=Reply(empty=True);row=model.generate(root,client)['records'][0]
        self.assertEqual(len(client.calls),1);self.assertEqual(row['refinement_status'],'no_valid_intents_original_retained')

    def test_review_failure_never_implicitly_approves(self):
        root,sid=self.prepared();row=model.generate(root,Reply(bad_review=True))['records'][0]
        self.assertEqual(row['model_allowed_intents'],0);self.assertEqual(row['moved_objects'],0)
        self.assertFalse(row['backend_failed'])
        self.base=self.base/'next';self.base.mkdir();root,sid=self.prepared()
        result=model.generate(root,Reply(error_stage='intent_semantic_review'))
        self.assertEqual(result['status'],'partial_or_failed');self.assertEqual(result['records'][0]['moved_objects'],0)

    def test_real_threeway_views_erp_labels_scale_and_ratings(self):
        root,sid=self.prepared(comparison=True);model.generate(root,Reply());r=model.report(root)
        self.assertFalse(r['manual_quality_verified']);self.assertTrue((root/'report/threeway.html').exists())
        bounds=[read(root/'report/focus'/sid/tag/'binding.json')['bounds'] for tag in ('v1','E1','E1b')]
        self.assertEqual(bounds[0],bounds[1]);self.assertEqual(bounds[1],bounds[2])
        self.assertTrue(all(':' in r['label'] for r in read(root/'report/focus'/sid/'E1b/labels.json')))
        with Image.open(root/'report/threeway'/sid/'E1b/erp_overlay.png') as im:self.assertEqual(im.width,2*im.height)
        reviews=read(root/'report/paired_review.json');reviews['records'][0]['manual_layout']='uncertain'
        write(root/'report/paired_review.json',reviews);before=list((root/'report').rglob('*_render_*'));model.report(root)
        self.assertEqual(before,list((root/'report').rglob('*_render_*')))
        self.assertEqual(read(root/'report/paired_review.json')['records'][0]['manual_layout'],'uncertain')

    def test_launcher_propagates_failure_and_creates_partial_report(self):
        root,sid=self.prepared();bin_dir=self.base/'bin';bin_dir.mkdir()
        fake=bin_dir/'srun';fake.write_text('#!/usr/bin/env bash\nexit 17\n');fake.chmod(0o755)
        env=dict(os.environ,PATH=str(bin_dir)+':'+os.environ['PATH'],CAUPANO_QWEN_PYTHON=sys.executable);env.pop('SLURM_JOB_ID',None)
        result=subprocess.run(['bash',str(model.SCRIPT),'resume',str(root)],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode,17,result.stdout[-2000:]);self.assertTrue((root/'report/threeway.html').exists())


if __name__=='__main__':unittest.main()
