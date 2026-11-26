"""CPU mechanism/integration tests. Synthetic providers never load Qwen or CUDA."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT, read, sha, write
from . import functional_pano_contracts_v10 as c
from . import functional_pano_world_v10 as model
from . import functional_pano_reporting_v10 as reporting
from . import test_anchored_scm_v1 as fixture
from .test_functional_pano_v5 import functional


def group(key='reading', **changes):
    row = dict(key=key,activity='reading',reason='one surrounding composition',function_ref=0,
        anchor_ref='camera',offset_m=[0.,-.7,-3.],yaw_deg=0.,members=[])
    row.update(changes); return row


def entity(key='table', **changes):
    row = dict(key=key,category_id=5,description='an unseen reading table',reason='part of the surrounding composition',
        group_ref='reading',role='surface',size_m=[2.,.8,1.4],yaw_deg=0.,
        placement=dict(mode='group',offset_m=[0.,0.,0.]),facing_ref=None)
    row.update(changes); return row


def proposal(empty=False):
    groups = [group()]
    if not empty: groups.append(group('observed_seating',anchor_ref='obs_000',offset_m=[0.,0.,0.],
        members=[dict(ref='obs_000',role='existing seating')]))
    return dict(world_reason='one furnished continuation, not a minimum deficit repair',groups=groups,objects=[
        entity(),entity('book',category_id=39,description='a book',role='reading material',size_m=[.3,.06,.22],
            placement=dict(mode='on_top',parent_ref='table',frame='group',offset_xz_m=[-.4,.2])),
        entity('cup',category_id=39,description='a ceramic cup',role='daily belonging',size_m=[.09,.12,.09],
            placement=dict(mode='on_top',parent_ref='table',frame='group',offset_xz_m=[.4,.2]))])


def review():
    return dict(review_notes='one targeted same-world update',additional_groups=[],additional_objects=[],
                group_updates=[],object_updates=[],aliases=[])


class Provider:
    def __init__(self, initial=None, reviewed=None, fail=None, length=None, empty=False):
        self.initial,self.reviewed,self.fail,self.length,self.empty=initial,reviewed,fail,length,empty
        self.calls=[]; self.inputs=[]
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem; self.calls.append(stage)
        payload=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1]); self.inputs.append(payload)
        if stage==self.fail: raise RuntimeError('synthetic interrupted stage')
        if stage==self.length: write(Path(path).with_suffix('.generation.json'),dict(finish_reason='length'))
        if stage.startswith('functional_organization'): return functional(self.empty)
        if stage.startswith('joint_world_configuration'): return deepcopy(self.initial if self.initial is not None else proposal(self.empty))
        if stage.startswith('compiled_world_review'):
            assert image.width==1536 and image.height==800
            assert 'actual_objects' in payload['WORLD']
            assert all('display_code' in row for row in payload['WORLD']['actual_objects'])
            assert all('key' not in row for row in payload['WORLD']['configuration']['objects'])
            return deepcopy(self.reviewed if self.reviewed is not None else review())
        raise AssertionError('Unexpected extra model call: '+stage)


class ContractTests(unittest.TestCase):
    def config(self, raw=None, obs=None):
        obs=fixture.observed() if obs is None else obs
        return c.proposal_answer(proposal() if raw is None else raw,obs,functional(not obs['objects']))
    def compile(self, raw=None, obs=None):
        obs=fixture.observed() if obs is None else obs
        return c.compile_world(obs,self.config(raw,obs),90.,[64,48])

    def test_original_six_field_F_and_only_original_evidence(self):
        c.functional_answer(functional(),fixture.observed())
        f=functional(); f['visual_basis'][0]['observed_ids']=['hidden_000']
        with self.assertRaisesRegex(ValueError,'original O'): c.functional_answer(f,fixture.observed())
        f=functional(True);f['visible_omissions']='';c.functional_answer(f,fixture.observed(True))

    def test_group_translation_and_rotation_preserve_internal_structure(self):
        s,_=self.compile();p=proposal();p['groups'][0].update(offset_m=[2.,-.7,-5.],yaw_deg=90.)
        moved,_=self.compile(p)
        for before,after in zip(s['objects'][1:],moved['objects'][1:]):
            a=before['center_local_m']['value']; b=after['center_local_m']['value']
            expected=c.rotate([a[0],a[1]+.7,a[2]+3.],90.)
            for k,v in enumerate([2.+expected[0],-.7+expected[1],-5.+expected[2]]): self.assertAlmostEqual(b[k],v)
        self.assertEqual(s['objects'][0],moved['objects'][0])

    def test_support_height_offsets_and_parent_height_intervention(self):
        first,audit=self.compile(); p=proposal();p['objects'][0]['size_m'][1]=1.2
        second,_=self.compile(p)
        self.assertAlmostEqual(first['objects'][2]['center_local_m']['value'][1],-.7+.4+.03)
        self.assertAlmostEqual(second['objects'][2]['center_local_m']['value'][1]-first['objects'][2]['center_local_m']['value'][1],.2)
        self.assertNotEqual(first['objects'][2]['center_local_m']['value'][0],first['objects'][3]['center_local_m']['value'][0])
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_observed_anchor_and_shared_roles_never_copy_or_move_O(self):
        p=proposal();p['groups'][0].update(anchor_ref='obs_000',offset_m=[1.,0.,0.],
            members=[dict(ref='obs_000',role='existing seating'),dict(ref='book',role='shared material')])
        state,audit=self.compile(p)
        self.assertEqual(state['objects'][0],fixture.observed()['objects'][0]);self.assertEqual(len(state['objects']),4)
        self.assertEqual(state['objects'][1]['center_local_m']['value'],[1.,0.,3.])
        refs=[m['ref'] for g in audit['functional_memberships'] for m in g['members']]
        self.assertIn('obs_000',refs);self.assertIn('hidden_001',refs)

    def test_numeric_relative_offsets_and_mutual_facing_use_separate_dependencies(self):
        p=proposal();p['groups'][0]['yaw_deg']=90.
        p['objects'][1]['placement']=dict(mode='relative',parent_ref='table',frame='group',offset_m=[1.,.5,0.])
        p['objects'][0]['facing_ref']='book';p['objects'][1]['facing_ref']='table'
        state,audit=self.compile(p)
        self.assertAlmostEqual(state['objects'][2]['center_local_m']['value'][0],0.)
        self.assertAlmostEqual(state['objects'][2]['center_local_m']['value'][1],-.2)
        self.assertAlmostEqual(state['objects'][2]['center_local_m']['value'][2],-4.)
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_observed_alias_keeps_roles_and_never_changes_observed_fields(self):
        cfg=self.config();r=review();r['aliases']=[dict(duplicate_id='hidden_002',canonical_id='obs_000',reason='explicit fixture physical identity')]
        updated=c.apply_review(r,cfg,fixture.observed(),functional())
        state,audit=c.compile_world(fixture.observed(),updated,90.,[64,48])
        self.assertEqual(state['objects'][0],fixture.observed()['objects'][0]);self.assertEqual(len(state['objects']),3)
        self.assertIn(dict(ref='obs_000',role='daily belonging'),audit['functional_memberships'][0]['members'])

    def test_forward_refs_and_response_names_are_translated_once(self):
        p=proposal();p['objects'][0]['key']='hidden_001'
        p['objects'][1]['placement']['parent_ref']='hidden_001'
        p['objects'][2]['placement']['parent_ref']='hidden_001'
        cfg=self.config(p);self.assertEqual(cfg['objects'][1]['placement']['parent_ref'],'hidden_000')
        cfg2=c.apply_review(review(),cfg,fixture.observed(),functional())
        self.assertEqual(cfg2['objects'][1]['placement']['parent_ref'],'hidden_000')

    def test_later_local_key_reuse_does_not_retarget_prior_world_refs(self):
        initial=self.config();r=review();r['additional_objects']=[entity('table',category_id=39,description='lamp',
            group_ref='grp_000',size_m=[.2,.4,.2],placement=dict(mode='on_top',parent_ref='hidden_000',frame='camera',offset_xz_m=[.6,-.2]))]
        cfg=c.apply_review(r,initial,fixture.observed(),functional())
        self.assertEqual(cfg['objects'][1]['placement']['parent_ref'],'hidden_000')
        self.assertEqual(cfg['objects'][3]['placement']['parent_ref'],'hidden_000')

    def test_patch_moves_group_and_additions_use_the_same_geometry(self):
        cfg=self.config();r=review();r['group_updates']=[dict(id='grp_000',reason='separate the group',offset_m=[2.,-.7,-4.])]
        r['object_updates']=[dict(id='hidden_001',reason='use a separate tabletop position',
            placement=dict(mode='on_top',parent_ref='hidden_000',frame='camera',offset_xz_m=[-.6,.3]))]
        r['additional_objects']=[entity('lamp',category_id=39,description='a lamp',group_ref='grp_000',size_m=[.2,.4,.2],
            placement=dict(mode='on_top',parent_ref='hidden_000',frame='group',offset_xz_m=[.6,-.2]))]
        cfg=c.apply_review(r,cfg,fixture.observed(),functional());state,audit=c.compile_world(fixture.observed(),cfg,90.,[64,48])
        self.assertEqual(state['objects'][1]['center_local_m']['value'],[2.,-.7,-4.])
        self.assertAlmostEqual(state['objects'][2]['center_local_m']['value'][0],1.4)
        self.assertAlmostEqual(state['objects'][-1]['center_local_m']['value'][1],-.1)
        self.assertTrue(all(x['satisfied'] for x in audit['compiled_relations']))

    def test_alias_redirects_parent_and_preserves_functional_roles(self):
        p=proposal();p['objects'].append(entity('other_table',description='same table mistakenly repeated'))
        p['objects'][1]['placement']['parent_ref']='other_table';cfg=self.config(p)
        r=review();r['aliases']=[dict(duplicate_id='hidden_003',canonical_id='hidden_000',reason='same physical table')]
        fixed=c.apply_review(r,cfg,fixture.observed(),functional())
        self.assertEqual(len(fixed['objects']),3);self.assertEqual(fixed['objects'][1]['placement']['parent_ref'],'hidden_000')
        self.assertTrue(all(m['ref']!='hidden_003' for g in fixed['groups'] for m in g['members']))

    def test_review_can_add_a_group_with_forward_and_shared_instance_references(self):
        cfg=self.config();r=review()
        r['additional_groups']=[group('storage',activity='ordinary storage',function_ref=None,
            offset_m=[-2.,-.4,-3.],members=[dict(ref='new_cabinet',role='storage furniture'),
                                         dict(ref='hidden_001',role='shared reading material')])]
        r['additional_objects']=[entity('new_cabinet',category_id=7,description='a small cabinet',
            group_ref='storage',role='storage furniture',size_m=[1.,1.2,.5])]
        cfg=c.apply_review(r,cfg,fixture.observed(),functional())
        state,audit=c.compile_world(fixture.observed(),cfg,90.,[64,48])
        self.assertEqual(len(state['objects']),5)
        self.assertEqual(state['objects'][-1]['center_local_m']['value'],[-2.,-.4,-3.])
        self.assertEqual(cfg['objects'][-1]['group_ref'],'grp_002')
        self.assertIn(dict(ref='hidden_001',role='shared reading material'),audit['functional_memberships'][-1]['members'])
        self.assertEqual(sum(o['track_id']=='hidden_001' for o in state['objects']),1)

    def test_unknowns_cycles_conflicting_modes_and_observed_updates_are_rejected(self):
        p=proposal();p['objects'][0]['placement']=dict(mode='relative',parent_ref='book',frame='camera',offset_m=[0.,0.,0.])
        with self.assertRaisesRegex(ValueError,'Cyclic'): self.config(p)
        for change in [dict(category_id=True),dict(category_id=1),dict(size_m=[0.,1.,1.]),dict(yaw_deg=float('nan')),
                       dict(key='obs_000'),dict(placement=dict(mode='on_top',parent_ref='unknown',frame='camera',offset_xz_m=[0.,0.]))]:
            p=proposal();p['objects'][0].update(change)
            with self.assertRaises(ValueError):self.config(p)
        cfg=self.config();r=review();r['object_updates']=[dict(id='obs_000',reason='illegal',size_m=[1.,1.,1.])]
        with self.assertRaisesRegex(ValueError,'mutable'):c.apply_review(r,cfg,fixture.observed(),functional())

    def test_final_facing_AABB_is_used_for_advisory_and_frames_do_not_follow_it(self):
        obs=fixture.observed();obs['objects'][0]['center_local_m']['value']=[3.,0.,3.]
        p=proposal();p['objects'][0].update(group_ref=None,size_m=[3.,1.,.2],
            placement=dict(mode='free',center_m=[0.,-.5,-.11]),facing_ref='obs_000')
        s,audit=self.compile(p,obs);wide=s['objects'][1]
        self.assertGreater(wide['size_aabb_local_m']['value'][2],2.)
        self.assertIn('hidden_000',audit['geometry_advisory']['blocking_visibility_ids'])
        self.assertAlmostEqual(s['objects'][2]['center_local_m']['value'][0],-.4)
        self.assertTrue(next(r for r in audit['compiled_relations'] if r['type']=='facing')['satisfied'])

    def test_unsupported_contact_and_coincident_instances_remain_diagnostics(self):
        p=proposal();p['objects'][1]['placement']['offset_xz_m']=[10.,0.]
        p['objects'][2]['placement']=deepcopy(p['objects'][1]['placement']);p['objects'][2]['size_m']=p['objects'][1]['size_m'][:]
        s,audit=self.compile(p)
        self.assertEqual(len(s['objects']),4);self.assertEqual(len(audit['unresolved_relations']),2)
        self.assertEqual(len(audit['coincident_centers']),1);self.assertEqual(audit['objects_removed_by_geometry'],[])

    def test_empty_O_empty_inventory_or_same_class_instances_are_not_gates(self):
        self.compile(proposal(True),fixture.observed(True))
        cfg=self.config(dict(world_reason='weak evidence, no new claim',groups=[],objects=[]),fixture.observed(True))
        s,_=c.compile_world(fixture.observed(True),cfg,90.,[64,48]);self.assertEqual(s['objects'],[])
        p=proposal();p['objects'][2].update(description='another distinct book',size_m=[.3,.06,.22])
        self.assertEqual(len(self.config(p)['objects']),3)


class PipelineTests(unittest.TestCase):
    source=fixture.PipelineTests.source
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='caupano_v10_CPU_');self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
    def prepared(self, empty=False, **kwargs):
        source=self.source(empty);root=self.base/'run';model.prepare(root,source,**kwargs);return root,source

    def test_three_calls_real_preview_final_export_and_atomic_ERP_gallery(self):
        root,source=self.prepared();r=review();r['group_updates']=[dict(id='grp_000',reason='move the whole new group',offset_m=[1.,-.7,-4.])]
        backend=Provider(reviewed=r);result=reporting.generate_and_report(root,self.base/'report',backend)
        self.assertEqual(result['exported'],1,result)
        self.assertEqual(backend.calls,['functional_organization','joint_world_configuration','compiled_world_review'])
        state=read(root/'scenes/scene01/completion/world_01/G_full.json')
        self.assertEqual(state['objects'][:1],read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')['objects'])
        self.assertEqual(state['objects'][1]['center_local_m']['value'],[1.,-.7,-4.])
        gallery=self.base/'report/gallery/scene01'
        self.assertEqual(read(gallery/'visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertTrue((gallery/'scene_3d.html').exists());self.assertIn('on_top',(gallery/'scm_explanation.html').read_text())
        self.assertEqual(sum(not r['visible'] for r in read(gallery/'labels.json')),3)
        copied=self.base/'report/states/scene01/world_01/G_full.json'
        self.assertEqual(sha(copied),sha(root/'scenes/scene01/completion/world_01/G_full.json'))
        before=len(backend.calls);reporting.generate_and_report(root,self.base/'report',backend);self.assertEqual(len(backend.calls),before)

    def test_interrupted_review_resume_reuses_F_C_and_the_exact_preview(self):
        root,_=self.prepared();backend=Provider(fail='compiled_world_review')
        self.assertEqual(reporting.generate_and_report(root,self.base/'report',backend)['status'],'partial_or_failed')
        self.assertFalse((self.base/'report').exists())
        before=sha(root/'scenes/scene01/completion/initial_world/review_image.png')
        resumed=Provider();result=model.generate(root,resumed)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(resumed.calls,['compiled_world_review'])
        self.assertEqual(before,sha(root/'scenes/scene01/completion/initial_world/review_image.png'))
        self.assertFalse((root/'scenes/scene01/completion/last_failure.json').exists())

    def test_protocol_repair_sees_actual_bad_draft_not_a_new_inventory(self):
        root,_=self.prepared()
        class Broken(Provider):
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem=='joint_world_configuration':
                    raw=proposal();raw['objects'][1]['placement']['parent_ref']='missing';return raw
                if Path(path).stem=='joint_world_configuration_repair':
                    payload=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
                    self.feedback=payload['REPAIR_CONTEXT']
                return super().ask(image,prompt,path,**kwargs)
        backend=Broken();result=model.generate(root,backend)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(backend.feedback['previous_response']['objects'][1]['placement']['parent_ref'],'missing')
        self.assertIn('Unknown',backend.feedback['error'])

    def test_truncation_does_not_become_an_empty_export(self):
        root,_=self.prepared();backend=Provider(length='joint_world_configuration');result=model.generate(root,backend)
        self.assertFalse(result['records'][0]['world_exported']);self.assertIn('token limit',result['records'][0]['error'])
        self.assertFalse((root/'scenes/scene01/completion/summary.json').exists())
        self.assertEqual(backend.calls,['functional_organization','joint_world_configuration'])

    def test_resume_after_rejected_drafts_uses_new_attempt_paths_and_keeps_F(self):
        root,_=self.prepared();bad=proposal();bad['objects'][0]['category_id']=1
        first=model.generate(root,Provider(initial=bad));self.assertFalse(first['records'][0]['world_exported'])
        backend=Provider();second=model.generate(root,backend)
        self.assertTrue(second['records'][0]['world_exported'],second)
        self.assertEqual(backend.calls,['joint_world_configuration','compiled_world_review'])
        self.assertTrue((root/'scenes/scene01/completion/calls/joint_world_configuration/attempt_002').is_dir())

    def test_empty_observations_and_one_new_world_remain_supported(self):
        root,_=self.prepared(True);result=model.generate(root,Provider(empty=True))
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertEqual(result['records'][0]['observed'],0)
        self.assertEqual(result['records'][0]['new'],3)

    def test_F_override_is_a_bound_model_internal_input_not_a_real_counterfactual(self):
        source=self.source();override=self.base/'F.json';f=functional();f['scene_use']='another compatible reading organization'
        write(override,dict(scene01=f));root=self.base/'run';model.prepare(root,source,functional_override=override)
        backend=Provider();result=model.generate(root,backend)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(backend.calls,['joint_world_configuration','compiled_world_review'])
        self.assertEqual(backend.inputs[0]['F']['scene_use'],f['scene_use'])
        trace=read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['records'][0]['origin'],'model_internal_F_override');self.assertFalse(trace['real_world_counterfactual_claimed'])
        write(override,dict(scene01=functional()))
        with self.assertRaisesRegex(ValueError,'Bound input'):model.check(root)

    def test_check_status_never_load_models_and_bound_outputs_are_verified(self):
        root,_=self.prepared()
        with patch.object(model,'GreedyLocalJSON',side_effect=AssertionError('must not load')):
            model.check(root);self.assertEqual(model.status(root)['exported'],0)
        model.generate(root,Provider());p=root/'scenes/scene01/completion/world_01/G_full.json'
        p.write_text(p.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'Saved world changed'):model.status(root)


if __name__=='__main__':unittest.main()
