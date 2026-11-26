"""CPU synthetic geometry/replies only; never fresh model inference or evidence of visual quality."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np
from PIL import Image

from ..common import ROOT, read, write, sha
from . import joint_translation_contracts as c
from . import joint_translation_world as model
from . import test_organized_local_world as fixtures
from .test_placement_program_world import Provider as V1Provider


def gap(a='a', b='b', axis='x', side='positive', distance=.2):
    return dict(type='axis_gap',a=a,b=b,axis=axis,side=side,gap_m=distance)


def level(a='a', b='b', offset=0.):
    return dict(type='level',a=a,b=b,a_point='bottom',b_point='bottom',offset_m=offset)


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        suite=read(model.DEFAULT_SOURCE/'suite.json')
        cls.template=read(model.DEFAULT_SOURCE/'scenes'/suite['scenes'][0]['id']/'completion/world_01/G_full.json')
        cls.obj_template=next(o for o in cls.template['objects'] if o['local_evidence']=='unobserved')

    def obj(self, oid, center, size=(1.,1.,1.), observed=False):
        o=deepcopy(self.obj_template);o['track_id']=oid
        o['center_local_m']['value']=list(center);o['size_aabb_local_m']['value']=list(size)
        o['intrinsic_size_m']['value']=list(size)
        o['orientation_yaw_camera_deg']['value']=0.
        o['local_evidence']='visible' if observed else 'unobserved'
        return o

    def states(self, new=None, obs=None):
        obs=obs or []; new=new if new is not None else [self.obj('a',[-.1,0.,-5.]),self.obj('b',[.1,0.,-5.])]
        observed=deepcopy(self.template); observed.update(objects=deepcopy(obs),scope='observed')
        state=deepcopy(self.template); state['objects']=deepcopy(obs+new)
        return state,observed

    def solve(self, rows, new=None, obs=None):
        state,observed=self.states(new,obs)
        final,audit=c.solve(state,observed,c.plan_answer(dict(relations=rows),state,observed),90.,[1024,768])
        c.preserve_invariants(state,final,observed,90.,[1024,768])
        return state,final,audit

    def test_optional_empty_rules_exact_identity_and_empty_observation(self):
        a,b,r=self.solve([]);self.assertEqual(a,b);self.assertFalse(r['changes'])
        a,b,r=self.solve([],new=[]);self.assertEqual(a,b)

    def test_joint_horizontal_gap_and_minimum_displacement(self):
        before,after,r=self.solve([gap()]);bank=c.objects(after)
        self.assertAlmostEqual(bank['a']['center_local_m']['value'][0]-.5-(bank['b']['center_local_m']['value'][0]+.5),.2)
        self.assertAlmostEqual(bank['a']['center_local_m']['value'][0]+bank['b']['center_local_m']['value'][0],0.)
        self.assertEqual(len(r['changes']),2);self.assertFalse(r['after_overlap_pairs'])
        self.assertEqual(before['objects'][0]['center_local_m']['value'][1:],after['objects'][0]['center_local_m']['value'][1:])

    def test_level_uses_selected_points_and_redundant_equalities(self):
        new=[self.obj('a',[-.1,0.,-5.],(1.,.4,1.)),self.obj('b',[.1,0.,-5.],(1.,1.4,1.))]
        _,after,r=self.solve([gap(),level(),level()],new)
        a,b=after['objects'];self.assertAlmostEqual(a['center_local_m']['value'][1]-.2,b['center_local_m']['value'][1]-.7)
        self.assertEqual(r['components'][0]['status'],'accepted')

    def test_on_top_jointly_corrects_xz_and_y(self):
        new=[self.obj('a',[1.5,0.,-5.],(.4,.4,.4)),self.obj('b',[0.,0.,-5.],(2.,.8,2.))]
        _,after,r=self.solve([dict(type='on_top',a='a',b='b',gap_m=.05)],new)
        a,b=after['objects'];ca=a['center_local_m']['value'];cb=b['center_local_m']['value']
        self.assertAlmostEqual(ca[1]-.2,cb[1]+.4+.05)
        self.assertLessEqual(abs(ca[0]-cb[0]),.8+1e-7)
        self.assertTrue(any(abs(x['before'][0]-x['after'][0])>.01 for x in r['changes']))

    def test_observed_fixed_and_nonposition_attributes_preserved(self):
        obs=[self.obj('obs',[0.,0.,5.],observed=True)]
        before,after,r=self.solve([gap(),dict(level('a','obs'),a_point='center',b_point='center',offset_m=1.)],obs=obs)
        self.assertEqual(before['objects'][0],after['objects'][0]);self.assertTrue(r['changes'])
        altered=deepcopy(after);altered['objects'][-1]['intrinsic_size_m']['value'][0]*=2
        with self.assertRaisesRegex(ValueError,'non-position'):c.preserve_invariants(before,altered,dict(objects=obs),90.,[1024,768])

    def test_invalid_id_rolls_back_connected_component_but_not_independent(self):
        new=[self.obj('a',[-.1,0.,-5.]),self.obj('b',[.1,0.,-5.]),
             self.obj('c',[10.,0.,-5.]),self.obj('d',[10.1,0.,-5.])]
        before,after,r=self.solve([gap(),gap('a','missing'),gap('c','d')],new)
        self.assertEqual(before['objects'][:2],after['objects'][:2]);self.assertEqual(r['rejected_components'],1)
        self.assertEqual({x['id'] for x in r['changes']},{'c','d'})

    def test_conflicting_rules_and_excessive_motion_retain_all_instances(self):
        for rows in ([level(offset=0.),level(offset=1.)],[gap(distance=100.)],[gap(),gap('b','a')]):
            before,after,r=self.solve(rows)
            self.assertEqual(before,after);self.assertGreater(r['rejected_components'],0)

    def test_no_forced_allpair_repulsion(self):
        before,after,r=self.solve([dict(type='overlap_ok',a='a',b='b',reason='under_furniture')])
        self.assertEqual(before,after);self.assertEqual(r['before_overlap_pairs'],r['after_overlap_pairs'])

    def test_new_undeclared_overlap_rolls_back_and_explicit_exception_is_optional(self):
        new=[self.obj('a',[.1,0.,-5.]),self.obj('b',[-.1,0.,-5.]),self.obj('c',[1.5,0.,-5.])]
        before,after,r=self.solve([gap()],new)
        self.assertEqual(before,after);self.assertEqual(r['components'][0]['status'],'new_overlap_original_retained')
        _,after,r=self.solve([gap(),dict(type='overlap_ok',a='a',b='c',reason='box_proxy')],new)
        self.assertEqual(len(r['changes']),2);self.assertIn(['a','c'],r['after_overlap_pairs'])

    def test_final_visibility_hard_check(self):
        obs=[self.obj('obs',[0.,0.,5.],observed=True)]
        before,after,r=self.solve([gap('a','obs',axis='z')],obs=obs)
        self.assertEqual(before,after);self.assertTrue(r['object_geometry_passed'])

    def test_row_and_object_order_do_not_change_solution(self):
        new=[self.obj('a',[-.1,0.,-5.]),self.obj('b',[.1,0.,-5.],(1.,2.,1.))]
        _,a,_=self.solve([gap(),level()],new);_,b,_=self.solve([level(),gap()],list(reversed(new)))
        for oid in ('a','b'):
            np.testing.assert_allclose(c.objects(a)[oid]['center_local_m']['value'],c.objects(b)[oid]['center_local_m']['value'],atol=1e-7)

    def test_illegal_numeric_and_attribute_fields_are_rejected(self):
        for changes in (dict(gap_m=float('nan')),dict(axis='y'),dict(gap_m=-1),dict(center=[1,2,3]),dict(size_m=[1,2,3])):
            before,after,r=self.solve([dict(gap(),**changes)])
            self.assertEqual(before,after);self.assertTrue(r['plan_errors'])
        state,obs=self.states()
        with self.assertRaises(ValueError):c.plan_answer(dict(relations=[],new_objects=[]),state,obs)


class Reply:
    def __init__(self,value=None,error=None):self.value=value if value is not None else dict(relations=[gap('new_000','new_001')]);self.error=error;self.calls=[]
    def ask(self,image,prompt,path,**kwargs):
        self.calls.append(dict(image=image,prompt=prompt,budget=kwargs.get('max_tokens')))
        if self.error:raise self.error
        write(Path(path).with_suffix('.json'),self.value);return deepcopy(self.value)


class PipelineTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source

    def prepared(self,overlap=True):
        source,sid=self.source(); v1root=self.base/'v1'
        model.v1.prepare(v1root,source); result=model.v1.generate(v1root,V1Provider())
        self.assertTrue(result['records'][0]['world_exported'])
        path=v1root/'scenes'/sid/'completion/world_01/G_full.json'; state=read(path)
        n=len(model.observed(v1root/'scenes'/sid)['objects'])
        for j,o in enumerate(state['objects'][n:]):o['center_local_m']['value']=[j*(.1 if overlap else 5.),0.,-8.]
        write(path,state) # Synthetic CPU fixture, never touches actual v1 results.
        root=self.base/'e1';model.prepare(root,v1root)
        return root,v1root,sid

    def test_integrated_single_call_numeric_export_resume_and_tamper_detection(self):
        root,source,sid=self.prepared(); client=Reply();r=model.generate(root,client)['records'][0]
        self.assertEqual(len(client.calls),1);self.assertIsNone(client.calls[0]['image'])
        self.assertIn('FUNCTION',client.calls[0]['prompt'].upper());self.assertGreater(r['moved_objects'],0)
        self.assertTrue(r['inventory_preserved']);self.assertFalse(r['backend_failed'])
        model.generate(root,client);self.assertEqual(len(client.calls),1)
        scene=root/'scenes'/sid;state=read(scene/'completion/world_01/G_full.json')
        self.assertEqual(state['coordinate_program_audit'],'joint_translation.json')
        write(scene/'completion/world_01/G_full.json',dict(state,arbitrary='tampered'))
        with self.assertRaisesRegex(ValueError,'Saved completion changed'):model.generate(root,client)

    def test_good_initial_scene_not_called_or_moved(self):
        root,source,sid=self.prepared(overlap=False);client=Reply(error=AssertionError('must not be called'))
        r=model.generate(root,client)['records'][0];self.assertFalse(client.calls);self.assertEqual(r['moved_objects'],0)
        self.assertEqual(read(source/'scenes'/sid/'completion/world_01/G_full.json')['objects'],
                         read(root/'scenes'/sid/'completion/world_01/G_full.json')['objects'])

    def test_invalid_plan_and_backend_failure_preserve_world_but_distinguish_status(self):
        for j,reply in enumerate((Reply(value=dict(wrong=[])),Reply(error=RuntimeError('synthetic backend failure')))):
            if j: self.base=self.base/'second';self.base.mkdir()
            root,_,sid=self.prepared();result=model.generate(root,reply)
            row=result['records'][0];self.assertTrue(row['world_exported']);self.assertEqual(row['moved_objects'],0)
            self.assertEqual(row['backend_failed'],bool(j))
            self.assertEqual(result['status']=='partial_or_failed',bool(j))

    def test_frozen_F_input_change_is_rejected(self):
        root,source,sid=self.prepared()
        write(source/'scenes'/sid/'completion/scene_context.json',dict(scene_use='tampered'))
        with self.assertRaisesRegex(ValueError,'Frozen input changed'):model.check(root)

    def test_real_renderer_export_labels_erp_and_focus_scale(self):
        root,_,sid=self.prepared();model.generate(root,Reply());r=model.report(root)
        self.assertFalse(r['manual_quality_verified'])
        self.assertTrue((root/'report/focus.html').exists())
        before=root/'report/focus'/sid/'before';after=root/'report/focus'/sid/'after'
        self.assertEqual(read(before/'view_binding.json')['bounds'],read(after/'view_binding.json')['bounds'])
        labels=read(after/'labels.json');self.assertTrue(all(':' in x['label'] for x in labels))
        with Image.open(root/'report/comparison'/sid/'after/erp_overlay.png') as im:self.assertEqual(im.width,2*im.height)
        reviews=read(root/'report/paired_review.json')
        reviews['records'][0]['manual_layout']='uncertain'
        write(root/'report/paired_review.json',reviews)
        pages_before=list((root/'report').rglob('*_render_*'));model.report(root)
        self.assertEqual(pages_before,list((root/'report').rglob('*_render_*')))
        self.assertEqual(read(root/'report/paired_review.json')['records'][0]['manual_layout'],'uncertain')

    def test_launcher_preserves_srun_failure_and_still_reports(self):
        root,_,_=self.prepared();bindir=self.base/'bin';bindir.mkdir()
        fake=bindir/'srun';fake.write_text('#!/usr/bin/env bash\nexit 17\n');fake.chmod(0o755)
        env=dict(os.environ,PATH=str(bindir)+':'+os.environ['PATH'],CAUPANO_QWEN_PYTHON=sys_executable())
        env.pop('SLURM_JOB_ID',None)
        result=subprocess.run(['bash',str(model.SCRIPT),'resume',str(root)],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode,17,result.stdout[-2000:]);self.assertTrue((root/'report/comparison.html').exists())


def sys_executable():
    import sys
    return sys.executable


if __name__=='__main__':unittest.main()
