"""Camera-frame/causal mechanism regressions and CPU end-to-end visualization."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT, read, sha, write
from . import functional_pano_contracts_v11 as c
from . import functional_pano_io_v11 as io
from . import functional_pano_world_v11 as model
from . import functional_pano_reporting_v11 as reporting
from . import test_anchored_scm_v1 as old_fixture
from .test_functional_pano_v5 import functional


def entity(**changes):
    value=dict(category_id=5,description='a hidden reading table',reason='surface in the unseen composition',
        group_ref='g0',role='surface',size_m=[2.,.8,1.2],yaw_deg=0.,facing_ref=None,
        placement=dict(mode='polar',azimuth_deg=180.,distance_m=3.,bottom_y_m=-1.4))
    value.update(changes);return value


def proposal(empty=False):
    return dict(world_reason='one surrounding furnished continuation',groups=[dict(activity='reading',reason='unseen reading continuation',
        function_ref=0,members=[] if empty else [dict(ref='obs_000',role='existing seating')])],objects=[entity(),
        entity(category_id=39,description='a book',role='reading material',size_m=[.3,.06,.2],
            placement=dict(mode='on_top',parent_ref='n0',offset_xz_m=[-.4,0.])),
        entity(category_id=39,description='a mug',role='everyday belonging',size_m=[.1,.15,.1],
            placement=dict(mode='on_top',parent_ref='n0',offset_xz_m=[.4,0.])),
        entity(category_id=3,description='a hidden chair',role='seating',size_m=[.5,1.,.5],facing_ref='n0',
            placement=dict(mode='beside',parent_ref='n0',side='back',gap_m=.3,shift_m=0.))])


def review():return dict(review_notes='same-world actual layout checked',additional_groups=[],additional_objects=[],actions=[])


class MechanismTests(unittest.TestCase):
    def compile(self,raw=None,observed=None):
        obs=old_fixture.observed() if observed is None else observed
        config=c.proposal_answer(proposal(not obs['objects']) if raw is None else raw,obs,functional(not obs['objects']))
        return c.compile_world(obs,config,90.,[64,48])

    def test_polar_is_true_center_distance_and_box_bottom(self):
        p=proposal();p['objects'][0]['placement'].update(azimuth_deg=-90.,distance_m=3.)
        state,_=self.compile(p);center=state['objects'][1]['center_local_m']['value']
        self.assertAlmostEqual(center[0],-3.);self.assertAlmostEqual(center[2],0.)
        self.assertAlmostEqual(center[1],-1.);self.assertAlmostEqual(math.hypot(center[0],center[2]),3.)

    def test_observed_coordinates_are_not_added_to_new_roots_or_groups(self):
        first,_=self.compile();obs=old_fixture.observed()
        obs['objects'][0]['center_local_m']['value']=[12.,-7.,20.]
        second,_=self.compile(observed=obs)
        for a,b in zip(first['objects'][1:],second['objects'][1:]):self.assertEqual(a['center_local_m'],b['center_local_m'])
        self.assertEqual(second['objects'][0],obs['objects'][0])

    def test_group_metadata_has_no_hidden_transform(self):
        p=proposal();p['groups'][0]['offset_m']=[1.,2.,3.]
        with self.assertRaises(ValueError):self.compile(p)
        p=proposal();p['objects'][0]['placement']=dict(mode='relative',parent_ref='obs_000',offset_m=[1.,2.,3.])
        with self.assertRaises(ValueError):self.compile(p)

    def test_support_parent_height_intervention_has_exact_geometric_response(self):
        before,_=self.compile();p=proposal();p['objects'][0]['size_m'][1]=1.2;after,audit=self.compile(p)
        self.assertAlmostEqual(after['objects'][2]['center_local_m']['value'][1]-before['objects'][2]['center_local_m']['value'][1],.4)
        self.assertEqual(after['objects'][0],before['objects'][0]);self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_beside_executes_surface_gap_and_common_bottom(self):
        state,audit=self.compile();table,chair=state['objects'][1],state['objects'][4]
        a,b=table['center_local_m']['value'],chair['center_local_m']['value']
        self.assertAlmostEqual(a[2]-b[2]-(1.2+.5)/2,.3)
        self.assertAlmostEqual(a[1]-.8/2,b[1]-1./2)
        self.assertTrue(next(r for r in audit['compiled_relations'] if r['type']=='beside')['satisfied'])

    def test_identical_top_positions_are_locally_packed_without_deletion(self):
        p=proposal();p['objects']=p['objects'][:2]+[deepcopy(p['objects'][1]),deepcopy(p['objects'][1])]
        for o in p['objects'][1:]:o['placement']['offset_xz_m']=[0.,0.]
        state,audit=self.compile(p)
        centers=[o['center_local_m']['value'] for o in state['objects'][2:]]
        self.assertEqual(len({(round(v[0],6),round(v[2],6)) for v in centers}),3)
        self.assertEqual(sum(e['adjusted'] for e in audit['support_packing']),2)
        self.assertEqual(len(state['objects']),5);self.assertEqual(audit['objects_removed_by_geometry'],[])
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_insufficient_support_keeps_contents_and_reports_unresolved_packing(self):
        p=proposal();p['objects']=p['objects'][:3];p['objects'][0]['size_m']=[.1,.8,.1]
        for o in p['objects'][1:]:o['size_m']=[.5,.1,.5];o['placement']['offset_xz_m']=[0.,0.]
        state,audit=self.compile(p)
        self.assertEqual(len(state['objects']),4);self.assertTrue(audit['coincident_centers'])
        self.assertTrue(any(not e['adjusted'] for e in audit['support_packing']))

    def test_names_are_not_instance_keys(self):
        p=proposal();p['objects'][2]['description']=p['objects'][1]['description']
        cfg=c.proposal_answer(p,old_fixture.observed(),functional())
        self.assertEqual([o['id'] for o in cfg['objects']],['hidden_000','hidden_001','hidden_002','hidden_003'])
        self.assertEqual(cfg['objects'][1]['placement']['parent_ref'],'hidden_000')

    def test_root_move_propagates_to_companions(self):
        obs=old_fixture.observed();cfg=c.proposal_answer(proposal(),obs,functional());first,_=c.compile_world(obs,cfg,90.,[64,48])
        r=review();r['actions']=[dict(type='place',id='hidden_000',reason='relocate the new composition',
            placement=dict(mode='polar',azimuth_deg=-90.,distance_m=4.,bottom_y_m=-1.4))]
        final=c.apply_review(r,cfg,obs,functional());state,_=c.compile_world(obs,final,90.,[64,48])
        delta=[state['objects'][1]['center_local_m']['value'][i]-first['objects'][1]['center_local_m']['value'][i] for i in range(3)]
        for a,b in zip(first['objects'][2:],state['objects'][2:]):
            for i in range(3):self.assertAlmostEqual(b['center_local_m']['value'][i]-a['center_local_m']['value'][i],delta[i])

    def test_regroup_changes_membership_without_reinterpreting_coordinates(self):
        obs=old_fixture.observed();p=proposal();p['groups'].append(dict(activity='resting',reason='shared role',function_ref=None,members=[]))
        cfg=c.proposal_answer(p,obs,functional());before,_=c.compile_world(obs,cfg,90.,[64,48]);r=review()
        r['actions']=[dict(type='regroup',id='hidden_001',reason='shared use',group_ref='grp_001')]
        state,_=c.compile_world(obs,c.apply_review(r,cfg,obs,functional()),90.,[64,48])
        self.assertEqual(state['objects'][2]['center_local_m'],before['objects'][2]['center_local_m'])
        self.assertEqual(state['objects'][2]['functional_group_id'],'grp_001')

    def test_alias_explicitly_resolves_identity_and_preserves_frozen_O(self):
        obs=old_fixture.observed();cfg=c.proposal_answer(proposal(),obs,functional());r=review()
        r['actions']=[dict(type='alias',id='hidden_002',canonical_id='hidden_001',reason='explicit fixture same physical instance')]
        state,audit=c.compile_world(obs,c.apply_review(r,cfg,obs,functional()),90.,[64,48])
        self.assertEqual(state['objects'][0],obs['objects'][0]);self.assertEqual(len(state['objects']),4)
        self.assertTrue(any(m['ref']=='hidden_001' and m['role']=='everyday belonging' for g in audit['functional_memberships'] for m in g['members']))

    def test_forward_refs_are_valid_but_cycles_unknowns_and_null_are_not(self):
        p=proposal();p['objects'][0]['facing_ref']='n3';self.compile(p)
        p['objects'][0]['placement']=dict(mode='on_top',parent_ref='n1',offset_xz_m=[0.,0.])
        with self.assertRaisesRegex(ValueError,'Cyclic'):self.compile(p)
        p=proposal();p['objects'][1]['placement']['parent_ref']='door_1'
        with self.assertRaisesRegex(ValueError,'Unknown reference'):self.compile(p)
        cfg=c.proposal_answer(proposal(),old_fixture.observed(),functional());r=review()
        r['actions']=[dict(type='place',id='hidden_001',reason='bad undefined operation',placement=None)]
        with self.assertRaises(ValueError):c.apply_review(r,cfg,old_fixture.observed(),functional())

    def test_additions_share_compiler_and_have_separate_row_references(self):
        obs=old_fixture.observed();cfg=c.proposal_answer(proposal(),obs,functional());r=review()
        r['additional_groups']=[dict(activity='storage',reason='surrounding storage',function_ref=None,members=[dict(ref='obs_000',role='shared context')])]
        r['additional_objects']=[entity(category_id=7,description='a cabinet',group_ref='ag0'),
            entity(category_id=39,description='a new lamp',group_ref='ag0',size_m=[.2,.4,.2],placement=dict(mode='on_top',parent_ref='a0',offset_xz_m=[.2,0.]))]
        cfg=c.apply_review(r,cfg,obs,functional());state,audit=c.compile_world(obs,cfg,90.,[64,48])
        self.assertEqual(cfg['objects'][-1]['placement']['parent_ref'],'hidden_004')
        self.assertEqual(len(state['objects']),7);self.assertEqual(state['objects'][0],obs['objects'][0])

    def test_empty_O_and_empty_inventory_are_not_hard_gates(self):
        self.compile(proposal(True),old_fixture.observed(True))
        obs=old_fixture.observed(True);cfg=c.proposal_answer(dict(world_reason='uncertain input',groups=[],objects=[]),obs,functional(True))
        state,_=c.compile_world(obs,cfg,90.,[64,48]);self.assertEqual(state['objects'],[])


class Provider:
    def __init__(self,empty=False,fail=None,length=None,reviewed=None):self.empty,self.fail,self.length,self.reviewed=empty,fail,length,reviewed;self.calls=[];self.inputs=[]
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;self.calls.append(stage)
        payload=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1]);self.inputs.append(payload)
        if stage==self.fail:raise RuntimeError('synthetic stage interruption')
        if stage==self.length:write(Path(path).with_suffix('.generation.json'),dict(finish_reason='length'))
        if stage=='functional_organization':assert image is not None;return functional(self.empty)
        if stage=='joint_world_configuration':assert image is None;return proposal(self.empty)
        if stage=='compiled_world_review':
            assert image is not None and image.width>64
            assert 'actual_objects' in payload['WORLD']
            return deepcopy(self.reviewed if self.reviewed is not None else review())
        raise AssertionError('Unexpected call: '+stage)


class PipelineTests(unittest.TestCase):
    source=old_fixture.PipelineTests.source
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='v11_CPU_');self.addCleanup(self.temp.cleanup);self.base=Path(self.temp.name)
    def prepared(self,empty=False):
        source=self.source(empty);root=self.base/'run';io.prepare(root,source);return root,source

    def test_three_calls_fresh_world_real_ERP_and_3D_gallery(self):
        root,source=self.prepared();backend=Provider();result=reporting.generate_and_report(root,self.base/'report',backend)
        self.assertEqual(result['exported'],1);self.assertEqual(backend.calls,['functional_organization','joint_world_configuration','compiled_world_review'])
        state=read(root/'scenes/scene01/completion/world_01/G_full.json')
        self.assertEqual(state['objects'][:1],read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')['objects'])
        gallery=self.base/'report/gallery/scene01'
        self.assertEqual(read(gallery/'visual_validation.json')['erp_dimensions'],[1600,800]);self.assertTrue((gallery/'scene_3d.html').exists())
        self.assertIn('on_top',(gallery/'scm_explanation.html').read_text())
        before=len(backend.calls);reporting.generate_and_report(root,self.base/'report',backend);self.assertEqual(len(backend.calls),before)

    def test_failed_review_resumes_without_repeating_F_or_C(self):
        root,_=self.prepared();first=reporting.generate_and_report(root,self.base/'report',Provider(fail='compiled_world_review'))
        self.assertEqual(first['status'],'partial_or_failed');self.assertFalse((self.base/'report').exists())
        backend=Provider();self.assertTrue(model.generate(root,backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls,['compiled_world_review'])

    def test_protocol_repair_returns_field_edits_not_another_full_draft(self):
        root,_=self.prepared();test=self
        class Editor(Provider):
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem=='joint_world_configuration':
                    p=proposal();p['objects'][0]['placement'].pop('bottom_y_m');return p
                if Path(path).stem=='joint_world_configuration_edits':
                    test.assertIsNone(image);test.assertTrue(prompt.startswith('TASK: Return JSON field replacements'))
                    data=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1]);test.assertIn('bottom_y_m',data['error'])
                    return dict(edits=[dict(path=['objects',0,'placement','bottom_y_m'],value=-1.4)])
                return super().ask(image,prompt,path,**kwargs)
        self.assertTrue(model.generate(root,Editor())['records'][0]['world_exported'])

    def test_truncated_generation_is_not_an_empty_success(self):
        root,_=self.prepared();result=model.generate(root,Provider(length='joint_world_configuration'))['records'][0]
        self.assertFalse(result['world_exported']);self.assertIn('token limit',result['error'])
        self.assertFalse((root/'scenes/scene01/completion/summary.json').exists())

    def test_F_override_enters_C_and_does_not_reuse_an_old_world(self):
        source=self.source();override=self.base/'F.json';f=functional();f['scene_use']='a different compatible use';write(override,dict(scene01=f))
        root=self.base/'run';io.prepare(root,source,functional_override=override);backend=Provider();result=model.generate(root,backend)
        self.assertTrue(result['records'][0]['world_exported']);self.assertEqual(backend.calls,['joint_world_configuration','compiled_world_review'])
        self.assertEqual(backend.inputs[0]['F']['scene_use'],f['scene_use'])
        self.assertFalse(read(root/'scenes/scene01/completion/world_01/scm_trace.json')['real_world_counterfactual_claimed'])

    def test_dependency_binding_excludes_unimported_siblings_but_includes_imported_code(self):
        root,_=self.prepared();meta=read(root/io.META)
        self.assertFalse(any('/native_gt_region/' in p for p in meta['source_sha256']))
        folder=self.base/'modules';folder.mkdir();entry=folder/'entry.py';dep=folder/'dep.py';other=folder/'unrelated.py'
        entry.write_text('from . import dep\n');dep.write_text('VALUE=1\n');other.write_text('VALUE=2\n')
        a=io.source_closure([entry]);other.write_text('VALUE=3\n');b=io.source_closure([entry]);self.assertEqual(a,b)
        self.assertIn(str(dep),a);dep.write_text('VALUE=4\n');self.assertNotEqual(a,io.source_closure([entry]))

    def test_check_status_never_load_models_and_saved_exports_are_bound(self):
        root,_=self.prepared()
        with patch.object(model,'GreedyLocalJSON',side_effect=AssertionError('model loading forbidden')):
            io.check(root);self.assertEqual(model.status(root)['exported'],0)
        model.generate(root,Provider());p=root/'scenes/scene01/completion/world_01/G_full.json';p.write_text(p.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'Saved export'):model.status(root)

    def test_empty_observations_still_allow_a_furnished_world(self):
        root,_=self.prepared(True);result=model.generate(root,Provider(empty=True))['records'][0]
        self.assertTrue(result['world_exported']);self.assertEqual(result['observed'],0);self.assertEqual(result['new'],4)


if __name__=='__main__':unittest.main()
