"""CPU causal-mechanism, typed-category, snapshot-identity and gallery regression tests."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import unittest

from PIL import Image

from ..common import read, write
from . import functional_pano_contracts_v6_3 as c
from . import functional_pano_world_v6_3 as model
from . import functional_pano_io_v6_3 as io
from . import functional_pano_reporting_v6_3 as reporting
from . import test_functional_pano_v6 as fixtures
from .test_functional_pano_v5 import functional
from .functional_pano_visual_v6_3 import category_display
from .assembly_presentation_visual import label_rows
from ..native_layout.layout import named_objects


def entity(key='table',**changes):
    value=dict(key=key,category_id=5,role='reading surface',size_m=[2.,.8,1.2],
               placement=dict(mode='center',center_m=[1.,-.9,-3.]))
    value.update(changes);return value


def proposal(empty=False):
    members=[dict(ref=k,role=r) for k,r in [('table','surface'),('lamp','lighting'),('plant','greenery')]]
    if not empty:members.append(dict(ref='obs_000',role='existing seat'))
    return dict(world_reason='one compatible reading continuation',groups=[dict(key='reading',activity='reading',
        reason='surface lighting and a comfortable surrounding composition',function_ref=0,members=members)],
        objects=[entity(),entity('lamp',category_id=28,role='surface lighting',size_m=[.3,.5,.3],
            placement=dict(mode='on_top',parent_ref='table',offset_xz_m=[-.5,0.])),
            entity('plant',category_id=14,role='greenery',size_m=[.25,.4,.25],
            placement=dict(mode='on_top',parent_ref='table',offset_xz_m=[.5,0.]))])


def revised(config):return dict(c.snapshot(config),aliases=[])


class MechanismTests(unittest.TestCase):
    def base(self):
        obs=fixtures.graph_fixtures.observed();f=functional();config=c.proposal(proposal(),obs,f)
        return obs,f,config

    def test_generic_new_classes_rejected_without_silent_remapping(self):
        obs,f,_=self.base()
        for cid in (36,39,40):
            raw=proposal();raw['objects'][0]['category_id']=cid
            with self.assertRaisesRegex(ValueError,'category_id'):c.proposal(raw,obs,f)
            self.assertEqual(raw['objects'][0]['category_id'],cid)
        self.assertFalse(set(c.EXCLUDED)&set(map(int,c.classes())))

    def test_no_orientation_description_or_redundant_object_group_ref(self):
        obs,f,config=self.base();state,_=c.compile_world(obs,config,90.,[64,48])
        for field in ('yaw_deg','description','group_ref'):
            raw=proposal();raw['objects'][0][field]='unneeded'
            with self.assertRaises(ValueError):c.proposal(raw,obs,f)
        self.assertEqual([o['description'] for o in state['objects'][1:]],['table','lighting','plant'])
        self.assertNotIn('orientation_yaw_camera_deg',state['objects'][1])
        self.assertEqual(len(named_objects(state,label_rows(state))),4)

    def test_group_membership_has_one_source_and_no_coordinate_transform(self):
        obs,f,config=self.base();a,_=c.compile_world(obs,config,90.,[64,48])
        raw=proposal();raw['groups'][0]['activity']='compatible alternative use'
        b,_=c.compile_world(obs,c.proposal(raw,obs,f),90.,[64,48])
        self.assertEqual(a,b)
        self.assertEqual(config['objects'][0]['group_ref'],'grp_000')
        self.assertIn(dict(ref='hidden_000',role='surface'),config['groups'][0]['members'])

    def test_support_and_offset_descendants_follow_final_parent_once(self):
        obs,f,config=self.base();raw=revised(config)
        raw['objects'].append(entity('chair',category_id=3,role='new seating',size_m=[.6,1.,.6],
            placement=dict(mode='offset',parent_ref='hidden_000',offset_m=[1.5,-.1,0.])))
        first=c.review(raw,config,obs,f);a,_=c.compile_world(obs,first,90.,[64,48])
        raw['objects'][0]['placement']['center_m']=[3.,-.6,-4.]
        final=c.review(raw,config,obs,f);b,audit=c.compile_world(obs,final,90.,[64,48])
        self.assertEqual(a['objects'][0],b['objects'][0])
        for j in (2,3,4):
            for k,d in enumerate((2.,.3,-1.)):
                self.assertAlmostEqual(b['objects'][j]['center_local_m']['value'][k]-a['objects'][j]['center_local_m']['value'][k],d)
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_camera_position_can_represent_front_without_relocating_to_rear(self):
        obs,f,_=self.base();raw=proposal();raw['objects'][0]['placement']=dict(mode='center',center_m=[0.,1.,4.])
        state,_=c.compile_world(obs,c.proposal(raw,obs,f),90.,[64,48])
        self.assertEqual(state['objects'][1]['center_local_m']['value'],[0.,1.,4.])

    def test_restatement_replaces_snapshot_instead_of_appending(self):
        obs,f,config=self.base();final=c.review(revised(config),config,obs,f)
        self.assertEqual(len(final['objects']),3)
        self.assertEqual([o['id'] for o in final['objects']],[o['id'] for o in config['objects']])
        raw=revised(config);raw['objects'].append(deepcopy(raw['objects'][0]))
        with self.assertRaisesRegex(ValueError,'once'):c.review(raw,config,obs,f)

    def test_genuine_addition_and_existing_update_preserve_identity(self):
        obs,f,config=self.base();raw=revised(config)
        raw['objects'][0]['size_m'][1]=1.2
        raw['objects'].append(entity('chair',category_id=3,role='second independent seating'))
        final=c.review(raw,config,obs,f);self.assertEqual(len(final['objects']),4)
        self.assertEqual(final['objects'][0]['id'],'hidden_000');self.assertEqual(final['objects'][-1]['id'],'hidden_003')
        a,_=c.compile_world(obs,config,90.,[64,48]);b,_=c.compile_world(obs,final,90.,[64,48])
        self.assertAlmostEqual(b['objects'][2]['center_local_m']['value'][1]-a['objects'][2]['center_local_m']['value'][1],.2)

    def test_missing_existing_identity_requires_explicit_same_instance_alias(self):
        obs,f,config=self.base();raw=revised(config);raw['objects'].pop()
        with self.assertRaisesRegex(ValueError,'omitted'):c.review(raw,config,obs,f)
        raw['aliases']=[dict(duplicate_id='hidden_002',canonical_id='hidden_001',reason='controlled identity fixture')]
        self.assertEqual(len(c.review(raw,config,obs,f)['objects']),2)

    def test_observed_generic_class_and_all_observed_fields_are_frozen(self):
        obs,f,_=self.base();obs['objects'][0]['category_id']['value']=39
        config=c.proposal(proposal(),obs,f);before=deepcopy(obs)
        state,audit=c.compile_world(obs,config,90.,[64,48]);display=category_display(state)
        self.assertEqual(obs,before);self.assertEqual(state['objects'][:1],obs['objects'])
        self.assertEqual(audit['generic_observed_ids_preserved'],['obs_000'])
        for a,b in zip(display['objects'],state['objects']):
            self.assertEqual(a['center_local_m'],b['center_local_m']);self.assertEqual(a['size_aabb_local_m'],b['size_aabb_local_m'])
        self.assertTrue(all(row['label']==row['code']+' '+row['category'].replace('_',' ') for row in label_rows(display)))

    def test_placement_cycles_bad_refs_and_old_fields_have_actionable_errors(self):
        obs,f,_=self.base();raw=proposal();raw['objects'][0]['placement']=dict(mode='offset',parent_ref='lamp',offset_m=[0.,0.,0.])
        with self.assertRaisesRegex(ValueError,'Cyclic'):c.proposal(raw,obs,f)
        raw=proposal();raw['objects'][0]['placement']['center_m']=[0.,float('inf'),1.]
        with self.assertRaisesRegex(ValueError,'Nonfinite'):c.proposal(raw,obs,f)
        raw=proposal();raw['objects'][1]['placement']['parent_ref']='reading'
        with self.assertRaisesRegex(ValueError,'physical'):c.proposal(raw,obs,f)
        raw=proposal();raw['objects'][0]['placement']['center_m']=[1.,2.]
        with self.assertRaisesRegex(ValueError,'center_m'):c.proposal(raw,obs,f)


class Provider:
    def __init__(self,fail_review=False,length=False):self.calls=[];self.payloads=[];self.fail_review=fail_review;self.length=length
    def ask(self,image,prompt,path,**kwargs):
        inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1]);stage=Path(path).stem
        self.calls.append(stage);self.payloads.append(inputs)
        if stage=='functional_organization':return functional(not inputs['B']['observed'])
        if stage=='joint_world_configuration':
            assert not set(map(int,inputs['DATASET_OBJECT_CLASSES']))&set(c.EXCLUDED)
            if self.length:write(Path(path).with_suffix('.generation.json'),dict(finish_reason='length'))
            return proposal(not inputs['B']['observed'])
        if stage=='compiled_world_review':
            if self.fail_review:raise RuntimeError('synthetic review interruption')
            assert image.width>100
            assert 'group_ref' not in json.dumps(inputs['WORLD']['configuration'])
            return dict(deepcopy(inputs['WORLD']['configuration']),aliases=[])
        raise AssertionError(stage)


class PipelineTests(unittest.TestCase):
    source=fixtures.PipelineTests.source
    setUp=fixtures.PipelineTests.setUp
    def prepared(self,empty=False):
        source=self.source(empty);root=self.base/'run';io.prepare(root,source);return root,source

    def test_three_stages_short_labels_real_ERP_no_orientation_and_snapshot_count(self):
        root,source=self.prepared();backend=Provider()
        result=reporting.generate_and_report(root,self.base/'report',backend)
        self.assertEqual(result['exported'],1);self.assertEqual(len(backend.calls),3)
        scene=root/'scenes/scene01';state=read(scene/'completion/world_01/G_full.json')
        self.assertEqual(len(state['objects']),4)
        self.assertEqual(state['objects'][:1],read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')['objects'])
        compact=read(scene/'completion/world_01/objects_aabb.json')
        self.assertNotIn('yaw',json.dumps(compact));self.assertNotIn('description',json.dumps(compact))
        self.assertEqual([o['name'] for o in compact['objects']][1:],['table','lighting','plant'])
        gallery=self.base/'report/gallery/scene01'
        for row in read(gallery/'labels.json'):self.assertEqual(row['label'],row['code']+' '+row['category'])
        self.assertFalse(read(gallery/'visual_validation.json')['descriptions_drawn'])
        self.assertEqual(read(gallery/'visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertTrue((gallery/'scene_3d.html').exists())

    def test_empty_observation_uses_RGB_and_still_completes_world(self):
        root,_=self.prepared(True);result=model.generate(root,Provider())['records'][0]
        self.assertTrue(result['world_exported']);self.assertEqual((result['observed'],result['new']),(0,3))

    def test_interrupted_review_resumes_F_C_without_inference(self):
        root,_=self.prepared();self.assertEqual(model.generate(root,Provider(fail_review=True))['status'],'partial_or_failed')
        backend=Provider();self.assertTrue(model.generate(root,backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls,['compiled_world_review'])

    def test_truncated_configuration_never_exports_an_empty_world(self):
        root,_=self.prepared();result=model.generate(root,Provider(length=True))['records'][0]
        self.assertFalse(result['world_exported']);self.assertIn('token limit',result['error'])

    def test_functional_override_recomputes_C_from_changed_F(self):
        source=self.source();f=functional();f['scene_use']='a compatible alternate use'
        override=self.base/'F.json';write(override,dict(scene01=f));root=self.base/'run';io.prepare(root,source,functional_override=override)
        backend=Provider();self.assertTrue(model.generate(root,backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls[0],'joint_world_configuration');self.assertEqual(backend.payloads[0]['F'],f)

    def test_batch_has_fresh_C_and_continues_after_failed_group_then_resumes(self):
        source=self.source();batch=self.base/'source_batch'
        for name in model.GROUPS:shutil.copytree(source,batch/name)
        root=self.base/'batch';model.prepare_batch(root,batch)
        class Once(Provider):
            failed=False
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem=='compiled_world_review' and not self.failed:
                    self.failed=True;raise RuntimeError('synthetic one-group interruption')
                return super().ask(image,prompt,path,**kwargs)
        first=model.generate_batch(root,Once());self.assertEqual([r['exported'] for r in first['records']],[0,1,1])
        backend=Provider();second=model.generate_batch(root,backend)
        self.assertEqual(second['status'],'complete_needs_review');self.assertEqual(backend.calls,['compiled_world_review'])


if __name__=='__main__':unittest.main()
