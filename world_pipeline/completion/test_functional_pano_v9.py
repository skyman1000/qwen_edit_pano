"""Actual regression evidence and CPU execution of name-first completion."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from jsonschema import Draft202012Validator
from ..common import ROOT,read,write,sha
from . import functional_pano_contracts_v9 as c
from . import functional_pano_world_v9 as model
from . import functional_pano_reporting_v9 as reporting
from . import test_anchored_scm_v1 as fixtures


def semantic(key='table',name='side table',label='table'):
    return dict(key=key,name=name,category_label=label,function='reading',placement_note='a coherent unseen reading composition')


def free(size=None,y=None):
    return dict(size_m=size or [1.,.8,.6],yaw_deg=0.,placement=dict(kind='free',azimuth_deg=140.,distance_m=2.5,
        y=y if y is not None else dict(reference_id='obs_000',reference_point='bottom',target_point='bottom',offset_m=0.)))


def supported(host='hidden_000',offset=None):
    return dict(size_m=[.2,.05,.15],yaw_deg=0.,placement=dict(kind='on_top',support_ref=host,offset_xz=offset or [.3,0.]))


def initial():
    inventory=c.inventory_answer(dict(new_objects=[semantic(),semantic('book','book','objects')]),fixtures.observed())
    return c.layout_answer(dict(objects=[dict(key='hidden_000',geometry=free()),dict(key='hidden_001',geometry=supported())]),fixtures.observed(),inventory,90.)


class Provider:
    def __init__(self,empty=False,fail=None):self.calls=[];self.empty=empty;self.fail=fail
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;self.calls.append(stage);inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
        if stage==self.fail:raise RuntimeError('CPU simulated interruption')
        assert (image is not None)==(stage=='functional_organization')
        write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
        if stage=='functional_organization':return dict(scene_use='reading room',visual_basis=[dict(cue='original visual cue',observed_ids=[o['id'] for o in inputs['B']['observed']])],unseen_organization='a plausible unseen reading composition with storage')
        if stage=='hidden_inventory':return dict(new_objects=[] if self.empty else [semantic(),semantic('book','book','objects')])
        if stage=='world_layout':
            assert len(inputs['NEW_INVENTORY'])==2
            return dict(objects=[dict(key='hidden_000',geometry=free(y=-1. if not inputs['B']['observed'] else None)),dict(key='hidden_001',geometry=supported())])
        if stage=='content_extension':
            if self.empty:
                addition=dict(semantic(),geometry=free())
            else:addition=dict(semantic('lamp','reading lamp','lighting'),geometry=dict(size_m=[.2,.5,.2],yaw_deg=0.,placement=dict(kind='on_top',support_ref='hidden_000',offset_xz=[-.3,0.])))
            return dict(additions=[addition],updates=[],assessment='one concrete missing instance was specified')
        raise AssertionError(stage)


class ContractTests(unittest.TestCase):
    def test_schema_matches_each_stage(self):
        for stage in ('functional_organization','hidden_inventory','world_layout','content_extension'):
            Draft202012Validator.check_schema(c.output_schema(stage,dict(B=dict(hfov=90.))))

    def test_actual_v8_towel_rack_mismatch_uses_existing_dictionary(self):
        inv=c.inventory_answer(dict(new_objects=[semantic('rack','wall-mounted towel rack','chair')]),fixtures.observed())
        row=inv['objects'][0];self.assertEqual(row['category_id'],40);self.assertTrue(row['mapping_audit']['corrected_by_dictionary'])
        self.assertEqual(c.inventory_answer(dict(new_objects=[semantic('p','pillow','cushion')]),fixtures.observed())['objects'][0]['category_id'],8)

    def test_actual_shoes_and_handbag_are_not_clothes_in_project_dictionary(self):
        rows=c.inventory_answer(dict(new_objects=[semantic('s','a pair of shoes','clothes'),semantic('h','handbag','clothes')]),fixtures.observed())['objects']
        self.assertEqual([r['category_id'] for r in rows],[39,39])

    def test_multiword_names_keep_primary_entity(self):
        inv=c.inventory_answer(dict(new_objects=[semantic('c','wooden chair with a cushion','cushion')]),fixtures.observed())
        self.assertEqual(inv['objects'][0]['category_id'],3)

    def test_no_same_category_automatic_merge_or_count_quota(self):
        inv=c.inventory_answer(dict(new_objects=[semantic('a'),semantic('b')]),fixtures.observed())
        self.assertEqual(len(inv['objects']),2)
        self.assertEqual(c.inventory_answer(dict(new_objects=[]),fixtures.observed())['objects'],[])

    def test_observed_ID_cannot_be_new_and_F_refs_must_exist(self):
        with self.assertRaises(ValueError):c.inventory_answer(dict(new_objects=[semantic('obs_000')]),fixtures.observed())
        with self.assertRaises(ValueError):c.functional_answer(dict(scene_use='room',visual_basis=[dict(cue='x',observed_ids=['O1'])],unseen_organization='continuation'),fixtures.observed())

    def test_layout_cannot_reselect_or_silently_omit_inventory(self):
        inventory=c.inventory_answer(dict(new_objects=[semantic()]),fixtures.observed())
        with self.assertRaises(ValueError):c.layout_answer(dict(objects=[]),fixtures.observed(),inventory,90.)

    def test_bottom_alignment_preserves_camera_frame_and_O(self):
        config=initial();observed=fixtures.observed();state,audit=c.compile_world(observed,config,90.,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])
        host=observed['objects'][0];table=state['objects'][1]
        self.assertAlmostEqual(table['center_local_m']['value'][1]-.4,host['center_local_m']['value'][1]-host['size_aabb_local_m']['value'][1]/2)
        self.assertTrue(audit['compiled_relations'][0]['satisfied'])
        self.assertEqual(audit['geometry_advisory']['blocking_visibility_ids'],[])

    def test_explicit_absolute_height_when_O_is_empty(self):
        observed=fixtures.observed(True);inv=c.inventory_answer(dict(new_objects=[semantic()]),observed)
        config=c.layout_answer(dict(objects=[dict(key='hidden_000',geometry=free(y=-1.))]),observed,inv,90.)
        state,_=c.compile_world(observed,config,90.,[64,48]);self.assertEqual(state['objects'][0]['center_local_m']['value'][1],-1.)

    def test_combined_support_height_cycle_is_rejected_at_layout_stage(self):
        inv=c.inventory_answer(dict(new_objects=[semantic(),semantic('book','book','objects')]),fixtures.observed())
        g=free(y=dict(reference_id='hidden_001',reference_point='bottom',target_point='bottom',offset_m=0.))
        with self.assertRaisesRegex(ValueError,'Cyclic'):c.layout_answer(dict(objects=[dict(key='hidden_000',geometry=g),dict(key='hidden_001',geometry=supported())]),fixtures.observed(),inv,90.)

    def test_extension_changes_real_geometry_and_adds_real_instance(self):
        before=initial();reply=dict(additions=[dict(semantic('lamp','reading lamp','lighting'),geometry=supported())],
            updates=[dict(key='hidden_000',geometry=free(y=-1.2))],assessment='concrete edits')
        after=c.extension_answer(reply,fixtures.observed(),before,90.)
        self.assertEqual(len(after['objects']),3);self.assertNotEqual(after['objects'][0]['geometry'],before['objects'][0]['geometry'])
        self.assertEqual(before['objects'][0]['geometry']['placement']['y']['target_point'],'bottom')

    def test_extension_refs_between_additions_resolve_once(self):
        before=dict(objects=[],extension_assessment='none')
        reply=dict(additions=[dict(semantic('surface'),geometry=free()),dict(semantic('book','book','objects'),geometry=supported('surface'))],updates=[],assessment='same world')
        after=c.extension_answer(reply,fixtures.observed(),before,90.)
        self.assertEqual(after['objects'][1]['geometry']['placement']['support_ref'],'hidden_000')

    def test_extension_cannot_move_observed_or_repeat_initial_identity(self):
        before=initial()
        for reply in (dict(additions=[],updates=[dict(key='obs_000',geometry=free())],assessment='bad'),dict(additions=[dict(semantic(),geometry=free())],updates=[],assessment='bad')):
            with self.assertRaises(ValueError):c.extension_answer(reply,fixtures.observed(),before,90.)

    def test_approval_prose_does_not_count_as_content(self):
        after=c.extension_answer(dict(additions=[],updates=[],assessment='a TV and wardrobe are present'),fixtures.observed(),dict(objects=[],extension_assessment='none'),90.)
        state,audit=c.compile_world(fixtures.observed(),after,90.,[64,48])
        self.assertFalse(audit['content_completion_present']);self.assertFalse(audit['layout_quality_verified'])
        self.assertEqual(len(state['objects']),1)


class PipelineTests(unittest.TestCase):
    source=fixtures.PipelineTests.source
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='v9_CPU_');self.addCleanup(self.temp.cleanup);self.base=Path(self.temp.name)
    def prepared(self,empty=False):
        source=self.source(empty);root=self.base/'run';model.prepare(root,source);return root

    def test_empty_observation_pipeline_uses_image_evidence_and_absolute_height(self):
        root=self.prepared(True);result=model.generate(root,Provider())
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(result['records'][0]['observed'],0);self.assertEqual(result['records'][0]['new'],3)

    def test_layout_repair_receives_actual_error_and_fixed_inventory(self):
        root=self.prepared()
        class RepairProvider(Provider):
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem=='world_layout':
                    self.calls.append('world_layout');return dict(objects=[])
                if Path(path).stem=='world_layout_repair':
                    inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
                    assert inputs['REPAIR_CONTEXT']['previous_response']==dict(objects=[])
                    assert 'omitted' in inputs['REPAIR_CONTEXT']['error']
                    assert len(inputs['NEW_INVENTORY'])==2
                    self.calls.append('world_layout_repair')
                    return dict(objects=[dict(key='hidden_000',geometry=free()),dict(key='hidden_001',geometry=supported())])
                return super().ask(image,prompt,path,**kwargs)
        provider=RepairProvider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertIn('world_layout_repair',provider.calls)

    def test_four_mechanisms_only_F_uses_pixels_and_cache_avoids_new_calls(self):
        root=self.prepared();provider=Provider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertEqual(result['records'][0]['new'],3)
        self.assertEqual(result['records'][0]['content_added'],1)
        self.assertEqual(provider.calls,['functional_organization','hidden_inventory','world_layout','content_extension'])
        model.generate(root,provider);self.assertEqual(len(provider.calls),4)

    def test_zero_initial_inventory_still_gets_concrete_content_pass(self):
        root=self.prepared();provider=Provider(empty=True);result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual((result['records'][0]['initial_new'],result['records'][0]['content_added']),(0,1))
        self.assertNotIn('world_layout',provider.calls)

    def test_zero_final_content_is_explicit_not_a_quality_pass(self):
        root=self.prepared()
        class EmptyProvider(Provider):
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem=='content_extension':return dict(additions=[],updates=[],assessment='no distinct hidden contents selected')
                return super().ask(image,prompt,path,**kwargs)
        result=model.generate(root,EmptyProvider(empty=True));record=result['records'][0]
        self.assertTrue(record['world_exported']);self.assertFalse(record['content_completion_present'])
        self.assertEqual(record['status'],'exported_without_hidden_completion')

    def test_resume_only_missing_extension(self):
        root=self.prepared();first=model.generate(root,Provider(fail='content_extension'));self.assertEqual(first['status'],'partial_or_failed')
        provider=Provider();result=model.generate(root,provider);self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(provider.calls,['content_extension'])

    def test_real_renderer_and_atomic_report(self):
        root=self.prepared();report=self.base/'report';result=reporting.generate_and_report(root,report,Provider())
        self.assertEqual(result['exported'],1)
        self.assertEqual(read(report/'gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertEqual(sha(root/'scenes/scene01/completion/world_01/G_full.json'),sha(report/'states/scene01/world_01/G_full.json'))
        self.assertIn('具体隐藏内容',(report/'gallery/scene01/scm_explanation.html').read_text())


if __name__=='__main__':unittest.main()
