"""Actual nine-case taxonomy/boundary/repetition regressions; CPU execution only."""
from copy import deepcopy
from pathlib import Path
import json
import math
import tempfile
import unittest

from jsonschema import Draft202012Validator
from ..common import ROOT,read,write,sha
from . import functional_pano_contracts_v9_1 as c
from . import functional_pano_world_v9_1 as model
from . import functional_pano_reporting_v9_1 as reporting
from . import functional_pano_world_v9 as old
from . import test_anchored_scm_v1 as fixtures
from .test_functional_pano_v9 import semantic,supported

REAL=Path(__file__).parent/'testdata/functional_pano_v9_actual_failures.json'


def free(side='rear',along=-1.,gap=2.,y=-1.):
    return dict(size_m=[1.,.8,.6],yaw_deg=0.,placement=dict(kind='free',view_side=side,along_m=along,clearance_m=gap,y=y))


def inventory(ambiguous=False):
    rows=[semantic(),semantic('book','book','objects')]
    if ambiguous:rows.append(semantic('book2','book','objects'))
    return dict(new_objects=rows)


def initial():
    obs=fixtures.observed();inv=c.inventory_answer(inventory(),obs)
    return c.layout_answer(dict(objects=[dict(key='hidden_000',geometry=free()),dict(key='hidden_001',geometry=supported())]),obs,inv,90.)


class Provider:
    def __init__(self,ambiguous=False,fail=None):self.calls=[];self.ambiguous=ambiguous;self.fail=fail
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;self.calls.append(stage);inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
        if stage==self.fail:raise RuntimeError('CPU interruption')
        write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
        if stage=='functional_organization':return dict(scene_use='reading room',visual_basis=[dict(cue='seating',observed_ids=[o['id'] for o in inputs['B']['observed']])],unseen_organization='one coherent unseen reading composition')
        assert image is None
        if stage=='hidden_inventory':return inventory(self.ambiguous)
        if stage=='inventory_identity_review':
            assert inputs['AMBIGUOUS_GROUPS'];return dict(new_objects=deepcopy(inputs['DRAFT_INVENTORY'][:2]))
        if stage=='world_layout':
            return dict(objects=[dict(key='hidden_000',geometry=free()),dict(key='hidden_001',geometry=supported())])
        if stage=='content_extension':return dict(additions=[dict(semantic('lamp','reading lamp','lighting'),geometry=dict(size_m=[.2,.5,.2],yaw_deg=0.,placement=dict(kind='on_top',support_ref='hidden_000',offset_xz=[-.3,0.])))],updates=[],assessment='one concrete new lamp')
        raise AssertionError(stage)


class ActualRegressions(unittest.TestCase):
    def test_nine_real_inventories_project_per_item_and_detect_repetition(self):
        exclusions=[];ambiguous=[]
        for case in read(REAL)['cases']:
            result=c.inventory_answer(case['inventory'],case['observed'])
            exclusions.extend(result['excluded_objects'])
            if result['ambiguous_instance_groups']:ambiguous.append(case['scene'])
            self.assertTrue(result['objects'])
        self.assertEqual(len(exclusions),5)
        self.assertEqual(len(ambiguous),1)
        self.assertIn('7cf50ebb',ambiguous[0])

    def test_real_repeated_books_are_flagged_not_automatically_merged(self):
        case=next(r for r in read(REAL)['cases'] if '7cf50ebb' in r['scene'])
        inv=c.inventory_answer(case['inventory'],case['observed'])
        self.assertEqual(len(inv['objects']),100)
        self.assertEqual(sum(o['name']=='book' for o in inv['objects']),96)
        self.assertEqual(len(inv['ambiguous_instance_groups'][0]['ids']),95)
        with self.assertRaises(ValueError):c.inventory_answer(case['inventory'],case['observed'],require_distinction=True)

    def test_legacy_forward_angles_are_not_silently_rotated_to_pass(self):
        case=next(r for r in read(REAL)['cases'] if '835f62ea' in r['scene'])
        inv=c.inventory_answer(case['inventory'],case['observed'])
        for draft in case['layout_drafts']:
            with self.assertRaises(ValueError):c.layout_answer(draft,case['observed'],inv,case['hfov'])


class ContractGeometryTests(unittest.TestCase):
    def test_all_stage_schemas_are_valid(self):
        for stage in ['functional_organization','hidden_inventory','inventory_identity_review','world_layout','content_extension']:
            Draft202012Validator.check_schema(c.output_schema(stage,dict(B=dict(hfov=90.))))

    def test_unsupported_rug_does_not_abort_other_items_or_default_to_misc(self):
        raw=dict(new_objects=[semantic('rug','entryway mat','rug'),semantic()])
        inv=c.inventory_answer(raw,fixtures.observed())
        self.assertEqual(len(inv['objects']),1);self.assertEqual(inv['objects'][0]['id'],'hidden_001')
        self.assertEqual(inv['excluded_objects'][0]['outcome'],'outside_current_object_vocabulary')
        self.assertFalse(inv['excluded_objects'][0]['geometry_removal'])

    def test_bad_label_hint_for_known_noun_is_mapped_by_dictionary(self):
        row=c.inventory_answer(dict(new_objects=[semantic('t','side table','not_a_label')]),fixtures.observed())['objects'][0]
        self.assertEqual(row['category_id'],5)
        with self.assertRaises(ValueError):c.inventory_answer(dict(new_objects=[semantic('u','experimental sensor module','not_a_label')]),fixtures.observed())

    def test_distinct_same_class_instances_remain_distinct(self):
        a=semantic('a');b=semantic('b');b['placement_note']='another table across the composition'
        inv=c.inventory_answer(dict(new_objects=[a,b]),fixtures.observed(),require_distinction=True)
        self.assertEqual(len(inv['objects']),2)

    def test_identity_review_cannot_clear_inventory_or_replace_unambiguous_objects(self):
        previous=c.inventory_answer(inventory(True),fixtures.observed())
        with self.assertRaisesRegex(ValueError,'retain'):c.identity_answer(dict(new_objects=[]),fixtures.observed(),previous)
        rows=c.inventory_packet(previous)[:2]
        self.assertEqual(len(c.identity_answer(dict(new_objects=rows),fixtures.observed(),previous)['objects']),2)
        rows[0]['name']='wardrobe'
        with self.assertRaisesRegex(ValueError,'replace'):c.identity_answer(dict(new_objects=rows),fixtures.observed(),previous)

    def test_chart_round_trip_preserves_numeric_intent_size_and_O(self):
        obs=fixtures.observed();inv=c.inventory_answer(dict(new_objects=[semantic()]),obs)
        for hfov in [60.,90.,120.]:
            for side in ['left','right','rear']:
                for yaw in [0.,35.,90.]:
                    g=free(side,1.5,.4);g['yaw_deg']=yaw
                    cfg=c.layout_answer(dict(objects=[dict(key='hidden_000',geometry=g)]),obs,inv,hfov)
                    state,audit=c.compile_world(obs,cfg,hfov,[64,48])
                    expected=c.charts.realize(dict(size_m=g['size_m'],view_side=side,along_m=1.5,clearance_m=.4,center_y_m=-1.,yaw_deg=yaw),hfov)[0]
                    for actual,want in zip(state['objects'][1]['center_local_m']['value'],expected['center']):self.assertAlmostEqual(actual,want)
                    self.assertEqual(audit['geometry_advisory']['blocking_visibility_ids'],[])
                    self.assertEqual(state['objects'][0],obs['objects'][0])

    def test_height_point_equation_and_support_contact(self):
        cfg=initial();cfg['objects'][0]['geometry']['placement']['y']=dict(reference_id='obs_000',reference_point='bottom',target_point='bottom',offset_m=0.)
        state,audit=c.compile_world(fixtures.observed(),cfg,90.,[64,48]);obs=state['objects'][0];table=state['objects'][1]
        self.assertAlmostEqual(obs['center_local_m']['value'][1]-obs['size_aabb_local_m']['value'][1]/2,table['center_local_m']['value'][1]-.4)
        self.assertTrue(audit['compiled_relations'][0]['satisfied'])

    def test_facing_recomputes_footprint_and_measures_target(self):
        cfg=initial();cfg['objects'][0]['geometry']['facing_ref']='obs_000'
        state,audit=c.compile_world(fixtures.observed(),cfg,90.,[64,48])
        self.assertEqual(audit['geometry_advisory']['blocking_visibility_ids'],[])
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_height_or_support_cycles_remain_explicit_errors(self):
        cfg=initial();cfg['objects'][0]['geometry']['placement']['y']=dict(reference_id='hidden_001',reference_point='bottom',target_point='bottom',offset_m=0.)
        with self.assertRaisesRegex(ValueError,'Cyclic'):c.height_values(cfg,fixtures.observed())

    def test_skipped_extension_row_does_not_shift_later_geometry_onto_wrong_identity(self):
        cfg=initial();addition=dict(semantic('chair','chair','chair'),geometry=free(along=3.,y=-1.3))
        reply=dict(additions=[dict(semantic('mat','yoga mat','misc'),geometry=free(along=-9.)),addition],updates=[],assessment='specific additions')
        after=c.extension_answer(reply,fixtures.observed(),cfg,90.)
        self.assertEqual(after['objects'][-1]['name'],'chair');self.assertEqual(after['objects'][-1]['geometry']['placement']['along_m'],3.)
        self.assertEqual(len(after['excluded_objects']),1)

    def test_reference_to_excluded_host_is_reported(self):
        cfg=initial();reply=dict(additions=[dict(semantic('mat','yoga mat','misc'),geometry=free()),dict(semantic('book2','another book','objects'),geometry=supported('mat'))],updates=[],assessment='invalid support')
        with self.assertRaisesRegex(ValueError,'Unknown extension'):c.extension_answer(reply,fixtures.observed(),cfg,90.)

    def test_coincident_centers_are_measured_for_specific_review(self):
        obs=fixtures.observed();a=semantic('a');b=semantic('b','wall lamp','lighting');inv=c.inventory_answer(dict(new_objects=[a,b]),obs)
        cfg=c.layout_answer(dict(objects=[dict(key=o['id'],geometry=free(y=0.)) for o in inv['objects']]),obs,inv,90.)
        state,audit=c.compile_world(obs,cfg,90.,[64,48]);packet=c.preview_packet(state,audit)
        self.assertEqual(packet['coincident_new_center_groups'],[['hidden_000','hidden_001']])
        self.assertTrue(packet['all_new_centers_at_camera_level'])


class PipelineTests(unittest.TestCase):
    source=fixtures.PipelineTests.source
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='v9_1_CPU_');self.addCleanup(self.temp.cleanup);self.base=Path(self.temp.name)
    def prepared(self):
        root=self.base/'run';model.prepare(root,self.source());return root

    def test_ordinary_world_does_not_add_an_identity_review_call(self):
        root=self.prepared();provider=Provider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(provider.calls,['functional_organization','hidden_inventory','world_layout','content_extension'])

    def test_repetition_gets_one_semantic_identity_review_then_shared_layout(self):
        root=self.prepared();provider=Provider(ambiguous=True);result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(provider.calls.count('inventory_identity_review'),1)
        self.assertTrue(result['records'][0]['inventory_identity_review_executed'])

    def test_resume_only_missing_extension(self):
        root=self.prepared();model.generate(root,Provider(fail='content_extension'));provider=Provider()
        result=model.generate(root,provider);self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(provider.calls,['content_extension'])

    def test_real_report_renderer_and_original_observation_preservation(self):
        root=self.prepared();report=self.base/'report';result=reporting.generate_and_report(root,report,Provider())
        self.assertEqual(result['exported'],1)
        self.assertEqual(read(report/'gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertEqual(sha(root/'scenes/scene01/completion/world_01/G_full.json'),sha(report/'states/scene01/world_01/G_full.json'))

    def test_repair_reuses_F_and_inventory_without_copying_old_layout(self):
        source=self.source();legacy=self.base/'old';old.prepare(legacy,source)
        # Create an actual accepted v9 F/S run through the frozen prior entry.
        from .test_functional_pano_v9 import Provider as OldProvider
        old.generate(legacy,OldProvider());before={str(p):sha(p) for p in legacy.rglob('*') if p.is_file()}
        root=self.base/'repaired';result=model.prepare_repair(root,legacy)
        self.assertEqual(result['recovered_inventory'],1);self.assertEqual(result['source_exported_worlds_preserved'],1)
        provider=Provider();generated=model.generate(root,provider)
        self.assertTrue(generated['records'][0]['world_exported'],generated)
        self.assertEqual(provider.calls,['world_layout','content_extension'])
        self.assertTrue(all(sha(p)==h for p,h in before.items()))


if __name__=='__main__':unittest.main()
