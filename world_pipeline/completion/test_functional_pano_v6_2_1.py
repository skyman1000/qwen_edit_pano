"""CPU geometry, instance identity, real gallery and native AABB-interface tests."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import unittest

from ..common import ROOT, read, write
from . import functional_pano_contracts_v6_2_1 as c
from . import functional_pano_io_v6_2_1 as io
from . import functional_pano_world_v6_2_1 as model
from . import functional_pano_reporting_v6_2_1 as reports
from . import test_functional_pano_v6 as old
from .test_functional_pano_v5 import functional
from .assembly_presentation_visual import label_rows
from ..native_layout.layout import named_objects
from . import functional_pano_runtime_v6_2_1 as runtime
from . import functional_pano_runtime_v6_2 as old_runtime
from . import functional_pano_contracts_v6_2 as old_contracts
from . import functional_pano_world_v6_2 as old_world
from . import functional_pano_io_v6_2 as old_io
from PIL import Image

FAILURES=Path(__file__).parent/'testdata/functional_pano_v6_2_protocol_failures.json'


def entity(key='table', **changes):
    value=dict(key=key,category_id=5,description='a hidden reading table',group_ref='reading',
        role='surface',reason='supports an independent unseen reading composition',size_m=[2.,.8,1.2],
        placement=dict(mode='view',view_side='rear',along_m=1.,clearance_m=2.,center_y_m=-1.))
    value.update(changes);return value


def proposal(empty=False):
    return dict(world_reason='one furnished surrounding continuation',
        groups=[dict(key='reading',activity='reading',reason='one compatible unseen reading composition',
            function_ref=0,members=[] if empty else [dict(ref='obs_000',role='shared existing seating')])],
        objects=[entity(),entity('book',category_id=39,description='a book',role='reading material',size_m=[.3,.06,.2],
            placement=dict(mode='on_top',parent_ref='table',offset_xz_m=[-.4,0.])),
            entity('mug',category_id=39,description='a mug',role='everyday belonging',size_m=[.1,.15,.1],
            placement=dict(mode='on_top',parent_ref='table',offset_xz_m=[.4,0.]))])


def review():
    return dict(review_notes='actual world and independent contents reviewed',additional_groups=[],
                additional_objects=[],updates=[],aliases=[])


class MechanismTests(unittest.TestCase):
    def compiled(self, raw=None, observed=None):
        observed=old.graph_fixtures.observed() if observed is None else observed
        config=c.proposal(proposal(not observed['objects']) if raw is None else raw,observed,functional(not observed['objects']))
        return c.compile_world(observed,config,90.,[64,48])

    def test_camera_axis_sizes_no_orientation_and_native_layout_compatibility(self):
        state,audit=self.compiled()
        self.assertEqual(state['objects'][1]['size_aabb_local_m']['value'],[2.,.8,1.2])
        self.assertNotIn('orientation_yaw_camera_deg',state['objects'][1])
        self.assertNotIn('intrinsic_size_m',state['objects'][1])
        native=named_objects(state,label_rows(state))
        self.assertEqual(native[1]['center_local_m'],state['objects'][1]['center_local_m']['value'])
        self.assertEqual(native[1]['size_aabb_local_m'],[2.,.8,1.2])
        self.assertFalse(audit['orientation_predicted'])

    def test_view_formula_matches_original_v6_without_object_rotation(self):
        for side in ('left','right','rear'):
            for gap in (0.,.4,2.):
                p=dict(mode='view',view_side=side,along_m=1.3,clearance_m=gap,center_y_m=-.7)
                expected=old.c.chart.realize(dict(p,size_m=[1.2,.8,.6],yaw_deg=0.,clearance_m=max(gap,1e-4)),90.)[0]
                self.assertEqual(c.view_center(p,[1.2,.8,.6],90.),expected['center'])

    def test_parent_height_change_moves_children_without_changing_O(self):
        first,_=self.compiled();raw=proposal();raw['objects'][0]['size_m'][1]=1.2
        final,audit=self.compiled(raw)
        self.assertEqual(first['objects'][0],final['objects'][0])
        # Root centre is fixed; increasing height by .4 moves its top by .2.
        for i in (2,3):self.assertAlmostEqual(final['objects'][i]['center_local_m']['value'][1]-first['objects'][i]['center_local_m']['value'][1],.2)
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_composition_has_no_coordinate_transform(self):
        before,_=self.compiled();raw=proposal();raw['groups'][0]['activity']='another compatible use'
        after,_=self.compiled(raw)
        self.assertEqual([o['center_local_m'] for o in before['objects']],[o['center_local_m'] for o in after['objects']])
        raw['groups'][0]['offset_m']=[2.,0.,3.]
        with self.assertRaises(ValueError):self.compiled(raw)

    def test_membership_reuse_does_not_create_another_instance(self):
        obs=old.graph_fixtures.observed();initial=c.proposal(proposal(),obs,functional());r=review()
        r['additional_groups']=[dict(key='shared',activity='shared surface use',reason='reuse the same physical table',
            function_ref=None,members=[dict(ref='hidden_000',role='shared existing table'),dict(ref='obs_000',role='existing seat')])]
        config=c.review(r,initial,obs,functional());state,audit=c.compile_world(obs,config,90.,[64,48])
        self.assertEqual(len(state['objects']),4)
        self.assertIn(dict(ref='hidden_000',role='shared existing table'),audit['functional_memberships'][1]['members'])

    def test_explicit_alias_redirects_dependents_and_keeps_observed_exact(self):
        obs=old.graph_fixtures.observed();initial=c.proposal(proposal(),obs,functional());r=review()
        r['aliases']=[dict(duplicate_id='hidden_000',canonical_id='obs_000',reason='controlled fixture: same physical instance')]
        state,_=c.compile_world(obs,c.review(r,initial,obs,functional()),90.,[64,48])
        self.assertEqual(state['objects'][0],obs['objects'][0]);self.assertEqual(len(state['objects']),3)

    def test_update_new_root_moves_supported_members_O_is_immutable(self):
        obs=old.graph_fixtures.observed();initial=c.proposal(proposal(),obs,functional());first,_=c.compile_world(obs,initial,90.,[64,48])
        r=review();r['updates']=[dict(id='hidden_000',reason='move the inferred composition',
            placement=dict(mode='view',view_side='left',along_m=3.,clearance_m=1.,center_y_m=-.8))]
        final,_=c.compile_world(obs,c.review(r,initial,obs,functional()),90.,[64,48])
        delta=[final['objects'][1]['center_local_m']['value'][i]-first['objects'][1]['center_local_m']['value'][i] for i in range(3)]
        for k in (2,3):
            for i in range(3):self.assertAlmostEqual(final['objects'][k]['center_local_m']['value'][i]-first['objects'][k]['center_local_m']['value'][i],delta[i])
        r['updates'][0]['id']='obs_000'
        with self.assertRaisesRegex(ValueError,'frozen'):c.review(r,initial,obs,functional())

    def test_local_key_reuse_does_not_reinterpret_prior_physical_refs(self):
        obs=old.graph_fixtures.observed();initial=c.proposal(proposal(),obs,functional());r=review()
        r['additional_objects']=[entity('table',group_ref='grp_000',description='a distinct second table')]
        config=c.review(r,initial,obs,functional())
        self.assertEqual(config['objects'][1]['placement']['parent_ref'],'hidden_000')
        self.assertEqual(config['objects'][-1]['id'],'hidden_003')
        self.assertEqual(len(config['objects']),4)

    def test_support_cycles_unknown_hosts_and_orientation_fields_rejected(self):
        p=proposal();p['objects'][0]['placement']=dict(mode='on_top',parent_ref='book',offset_xz_m=[0.,0.])
        with self.assertRaisesRegex(ValueError,'Cyclic'):self.compiled(p)
        p=proposal();p['objects'][1]['placement']['parent_ref']='reading'
        with self.assertRaisesRegex(ValueError,'physical'):self.compiled(p)
        p=proposal();p['objects'][0]['yaw_deg']=45.
        with self.assertRaises(ValueError):self.compiled(p)
        p=proposal();p['objects'][0]['facing_ref']='obs_000'
        with self.assertRaises(ValueError):self.compiled(p)


class Provider:
    def __init__(self,empty=False,fail_review=False,length=False):
        self.empty,self.fail_review,self.length=empty,fail_review,length;self.calls=[];self.payloads=[]
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;self.calls.append(stage)
        assert image is not None
        inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1]);self.payloads.append(inputs)
        if stage=='functional_organization':return functional(self.empty)
        if stage=='joint_world_configuration':
            if self.length:write(Path(path).with_suffix('.generation.json'),dict(finish_reason='length'))
            return proposal(self.empty)
        if stage=='compiled_world_review':
            assert image.width>100 and 'actual_objects' in inputs['WORLD']
            assert 'yaw_deg' not in json.dumps(inputs['WORLD']['configuration'])
            if self.fail_review:raise RuntimeError('synthetic interrupted review')
            return review()
        raise AssertionError(stage)


class PipelineTests(unittest.TestCase):
    source=old.PipelineTests.source
    setUp=old.PipelineTests.setUp
    def prepared(self,empty=False):
        source=self.source(empty);root=self.base/'run';io.prepare(root,source);return root,source

    def test_three_calls_real_ERP_and_compact_no_orientation_state(self):
        root,source=self.prepared();backend=Provider()
        result=reports.generate_and_report(root,self.base/'report',backend)
        self.assertEqual(result['exported'],1)
        self.assertEqual(backend.calls,['functional_organization','joint_world_configuration','compiled_world_review'])
        scene=root/'scenes/scene01';state=read(scene/'completion/world_01/G_full.json');compact=read(scene/'completion/world_01/objects_aabb.json')
        self.assertEqual(state['objects'][:1],read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')['objects'])
        self.assertFalse(compact['orientation_predicted']);self.assertNotIn('yaw',json.dumps(compact))
        self.assertEqual(read(self.base/'report/gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertTrue((self.base/'report/gallery/scene01/scene_3d.html').exists())
        self.assertIn('functional_memberships',backend.payloads[-1]['WORLD']['diagnostics'])

    def test_empty_O_still_predicts_a_furnished_world(self):
        root,_=self.prepared(True);result=model.generate(root,Provider(empty=True))
        r=result['records'][0];self.assertTrue(r['world_exported']);self.assertEqual((r['observed'],r['new']),(0,3))

    def test_failed_review_resumes_from_same_F_C_and_deterministic_preview(self):
        root,_=self.prepared();first=model.generate(root,Provider(fail_review=True))
        self.assertEqual(first['status'],'partial_or_failed')
        backend=Provider();self.assertTrue(model.generate(root,backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls,['compiled_world_review'])

    def test_truncated_result_cannot_become_an_empty_export(self):
        root,_=self.prepared();result=model.generate(root,Provider(length=True))
        self.assertEqual(result['status'],'partial_or_failed');self.assertIn('token limit',result['records'][0]['error'])
        self.assertFalse((root/'scenes/scene01/completion/summary.json').exists())

    def test_functional_override_enters_actual_configuration_input(self):
        source=self.source();override=self.base/'F.json';f=functional();f['scene_use']='another compatible use'
        write(override,dict(scene01=f));root=self.base/'run';io.prepare(root,source,functional_override=override)
        backend=Provider();result=model.generate(root,backend)
        self.assertTrue(result['records'][0]['world_exported']);self.assertEqual(backend.calls[0],'joint_world_configuration')
        self.assertEqual(backend.payloads[0]['F']['scene_use'],f['scene_use'])
        self.assertEqual(read(root/'scenes/scene01/completion/world_01/scm_trace.json')['functional_origin'],'model_internal_override')

    def test_one_complete_correction_preserves_contents_and_reports_field_path(self):
        class Corrected(Provider):
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem=='joint_world_configuration_corrected':
                    self.calls.append('joint_world_configuration_corrected')
                    assert '$.objects[0].category_id' in prompt
                    return proposal()
                value=super().ask(image,prompt,path,**kwargs)
                if Path(path).stem=='joint_world_configuration':value['objects'][0]['category_id']=None
                return value
        root,_=self.prepared();backend=Corrected();r=model.generate(root,backend)['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['new'],3)
        self.assertEqual(backend.calls.count('joint_world_configuration_corrected'),1)

    def test_batch_copies_only_observations_continues_other_groups_and_resumes_pending_stage(self):
        source=self.source();source_batch=self.base/'source_batch'
        for name in model.GROUPS:
            shutil.copytree(source,source_batch/name)
            (source_batch/name/'scenes/scene01/completion').mkdir()
            write(source_batch/name/'scenes/scene01/completion/old.json',dict(old_world=True))
        root=self.base/'batch';model.prepare_batch(root,source_batch)
        for name in model.GROUPS:self.assertFalse((root/name/'scenes/scene01/completion').exists())
        class OnceInterrupted(Provider):
            interrupted=False
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem=='compiled_world_review' and not self.interrupted:
                    self.interrupted=True;self.calls.append('compiled_world_review')
                    raise RuntimeError('synthetic first-group interruption')
                return super().ask(image,prompt,path,**kwargs)
        first=model.generate_batch(root,OnceInterrupted())
        self.assertEqual([r['exported'] for r in first['records']],[0,1,1])
        backend=Provider();resumed=model.generate_batch(root,backend)
        self.assertEqual(resumed['status'],'complete_needs_review')
        self.assertEqual(backend.calls,['compiled_world_review'])
        for name in model.GROUPS:self.assertTrue((root/(name+'_report')/'index.html').exists())


class ProtocolRegressionTests(unittest.TestCase):
    source=PipelineTests.source
    setUp=PipelineTests.setUp

    def test_real_view_side_failure_reports_selected_view_branch(self):
        record=read(FAILURES)[1]
        with self.assertRaises(ValueError) as result:c.proposal(record['rejected'],record['observed'],record['functional'])
        message=str(result.exception)
        self.assertIn('$.objects[5].placement.view_side',message)
        self.assertIn("'front'",message);self.assertIn("['left', 'right', 'rear']",message)
        self.assertNotIn("'on_top' was expected",message)

    def test_real_group_failure_reports_both_fields_and_local_group_choices(self):
        record=read(FAILURES)[0];value=deepcopy(record['rejected'])
        with self.assertRaises(ValueError) as result:c.proposal(value,record['observed'],record['functional'])
        for text in ('$.objects[4].group_ref','$.objects[5].group_ref','resting','working_or_communicating'):
            self.assertIn(text,str(result.exception))
        self.assertEqual(value,record['rejected'])
        value['objects'][4]['group_ref']='resting';value['objects'][5]['group_ref']='working_or_communicating'
        new=c.proposal(value,record['observed'],record['functional'])
        prior=old_contracts.proposal(value,record['observed'],record['functional'])
        self.assertEqual(new,prior)
        self.assertEqual(c.compile_world(record['observed'],new,90.,[640,480]),
                         old_contracts.compile_world(record['observed'],prior,90.,[640,480]))
        self.assertEqual(new['objects'][4]['placement']['parent_ref'],'obs_000')
        self.assertEqual(new['objects'][5]['placement']['parent_ref'],'obs_003')

    def test_view_correction_receives_actual_field_and_is_not_auto_relocated(self):
        record=read(FAILURES)[1];out=self.base/'calls_test';image=Image.new('RGB',(64,48))
        class Correction:
            def __init__(self):self.calls=[]
            def ask(self,image,prompt,path,**kwargs):
                self.calls.append(prompt);answer=deepcopy(record['rejected'])
                if len(self.calls)==2:
                    assert '$.objects[5].placement.view_side' in prompt
                    # Controlled JSON fixture only, not a prediction for the real image.
                    answer['objects'][5]['placement']['view_side']='right'
                return answer
        backend=Correction();ask=runtime.Questions(backend,out,3407,record['observed'])
        result=ask('joint_world_configuration',runtime.C_PROMPT,dict(F=record['functional']),
            lambda raw:c.proposal(raw,record['observed'],record['functional']),8192,image)
        self.assertEqual(len(backend.calls),2);self.assertEqual(len(result['objects']),6)
        self.assertEqual(record['rejected']['objects'][5]['placement']['view_side'],'front')

    def test_valid_F_C_checkpoints_keep_exact_v6_2_request_signatures(self):
        observed=old.graph_fixtures.observed();out=self.base/'cache';image=Image.new('RGB',(64,48));client=Provider()
        first=old_runtime.Questions(client,out,3407,observed)
        f=first('functional_organization',old_runtime.F_PROMPT,{},lambda v:old_contracts.functional(v,observed),3072,image)
        config=first('joint_world_configuration',old_runtime.C_PROMPT,dict(F=f),lambda v:old_contracts.proposal(v,observed,f),8192,image)
        def no_calls(*args,**kwargs):raise AssertionError('Validated stages must be reused')
        client.ask=no_calls;second=runtime.Questions(client,out,3407,observed)
        self.assertEqual(second('functional_organization',runtime.F_PROMPT,{},lambda v:c.functional(v,observed),3072,image),f)
        self.assertEqual(second('joint_world_configuration',runtime.C_PROMPT,dict(F=f),lambda v:c.proposal(v,observed,f),8192,image),config)

    def test_repair_preserves_worlds_and_only_runs_missing_C_review(self):
        source=self.source();oldroot=self.base/'oldbatch';oldroot.mkdir()
        for i,name in enumerate(model.GROUPS):
            old_io.prepare(oldroot/name,source)
            class Interrupted(Provider):
                def ask(self,image,prompt,path,**kwargs):
                    if Path(path).stem.startswith('joint_world_configuration'):raise RuntimeError('synthetic incomplete C')
                    return super().ask(image,prompt,path,**kwargs)
            old_world.generate(oldroot/name,Provider() if i==2 else Interrupted())
        complete=oldroot/model.GROUPS[2]/'scenes/scene01/completion'
        from ..common import sha
        before={str(p):sha(p) for p in oldroot.rglob('*') if p.is_file()}
        root=self.base/'repaired';result=model.repair_batch(root,oldroot)
        self.assertEqual([r['inherited_complete'] for r in result['records']],[0,0,1])
        self.assertEqual([r['preserved_functional_checkpoints'] for r in result['records']],[1,1,1])
        self.assertEqual(read(root/model.GROUPS[2]/'scenes/scene01/completion/summary.json'),read(complete/'summary.json'))
        backend=Provider();result=model.generate_batch(root,backend)
        self.assertEqual(result['status'],'complete_needs_review')
        self.assertEqual(backend.calls,['joint_world_configuration','compiled_world_review']*2)
        self.assertTrue(all(sha(p)==h for p,h in before.items()))


if __name__=='__main__':unittest.main()
