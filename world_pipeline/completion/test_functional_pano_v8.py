"""Real batch diagnoses, simplified registry/geometry and CPU lifecycle tests."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

from jsonschema import Draft202012Validator
from ..common import ROOT,read,write,sha
from . import functional_pano_contracts_v8 as c
from . import functional_pano_world_v8 as model
from . import functional_pano_reporting_v8 as reporting
from . import functional_pano_world_v7_1 as previous
from . import functional_pano_protocol_v7_1 as old_contract
from . import test_anchored_scm_v1 as graph
from . import test_functional_pano_v7_1 as old_fixtures

REAL=Path(__file__).parent/'testdata/functional_pano_v7_1_actual_configuration_failures.json'


def item(key='surface',cid=5,**changes):
    row=dict(origin='new',key=key,category_id=cid,description='a distinct unseen reading table',reason='part of one surrounding composition',
        roles=[dict(group='reading',role='surface')],size_m=[1.6,.8,1.],yaw_deg=0.,
        placement=dict(kind='free',azimuth_deg=180.,distance_m=3.,center_y_m=-1.))
    row.update(changes);return row


def proposal(empty=False):
    observed=[] if empty else [dict(origin='observed',ref='obs_000',roles=[dict(group='reading',role='seat'),dict(group='work',role='shared seat')])]
    return dict(world_reason='one furnished continuation',instances=observed+[
        item(),item('book',39,description='book',roles=[dict(group='reading',role='material')],size_m=[.3,.06,.2],placement=dict(kind='on_top',support_ref='surface',offset_xz=[-.35,0.])),
        item('cup',39,description='mug',roles=[dict(group='reading',role='belonging')],size_m=[.1,.12,.1],placement=dict(kind='on_top',support_ref='surface',offset_xz=[.35,0.]))])


def parsed(value=None,observed=None):
    return c.configuration_answer(value or proposal(),observed if observed is not None else graph.observed())


class Provider:
    def __init__(self,fail=None,empty=False):self.calls=[];self.fail=fail;self.empty=empty;self.inputs=[]
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;self.calls.append(stage);inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1]);self.inputs.append((stage,inputs))
        if stage==self.fail:raise RuntimeError('CPU simulated interruption')
        write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
        if stage=='functional_organization':return old_fixtures.nested_functional(self.empty)
        if stage=='joint_world_configuration':return proposal(self.empty)
        if stage=='compiled_world_review':
            assert image.size==(1440,760)
            assert inputs['PREVIEW']['new_instances_intersecting_input_view']==[]
            result=deepcopy(inputs['SELECTED_WORLD']);result.update(review_notes='actual XYZ and independent identities reviewed',aliases=[])
            result['instances'].append(item('lamp',28,description='a task lamp',roles=[dict(group='reading',role='light')],size_m=[.25,.6,.25],placement=dict(kind='on_top',support_ref='hidden_000',offset_xz=[.5,.2])))
            return result
        raise AssertionError(stage)


class RealBatchTests(unittest.TestCase):
    def test_actual_batch_has_seven_rejected_configurations_and_two_view_overlapping_exports(self):
        cases=read(REAL)['cases'];rejected=exported=0
        for case in cases:
            draft=case['responses'][-1]['value']
            if case['result']['world_exported']:
                exported+=1
                self.assertEqual(len(case['result']['original_view_overlap_ids']),case['result']['new'])
            else:
                with self.assertRaises(ValueError):old_contract.configuration_answer(draft,case['observed'],case['functional'])
                rejected+=1
        self.assertEqual((rejected,exported),(7,2));self.assertEqual(sum(len(ca['responses']) for ca in cases),16)

    def test_actual_host_child_inversion_is_not_a_legitimate_multi_parent_layout(self):
        case=next(ca for ca in read(REAL)['cases'] if ca['scene'].startswith('EU6Fwq7SyZv_835'))
        rules=case['responses'][-1]['value']['relations']
        inverted=[r for r in rules if r['type']=='on_top' and r['a']=='side_table']
        self.assertEqual({r['b'] for r in inverted},{'book','reading_lamp'})
        self.assertTrue(any('book is placed on the side table' in r['reason'].lower() for r in inverted))


class ContractTests(unittest.TestCase):
    def test_schemas_cover_empty_and_nonempty_O(self):
        for ids in ([],[dict(id='obs_000')]):
            for stage in ('functional_organization','joint_world_configuration','compiled_world_review'):
                Draft202012Validator.check_schema(c.output_schema(stage,dict(B=dict(observed=ids,hfov=90))))

    def test_observed_entries_are_shared_references_not_new_geometries(self):
        p=proposal();p['instances'].insert(0,deepcopy(p['instances'][0]));config=parsed(p)
        state,_=c.compile_world(graph.observed(),config,90,[64,48])
        self.assertEqual(len(config['objects']),3);self.assertEqual(len(config['observed_roles']),1)
        self.assertEqual(state['objects'][0],graph.observed()['objects'][0])
        self.assertEqual(len(state['functional_compositions']),2)

    def test_unknown_observed_refs_and_redefinition_are_rejected(self):
        p=proposal();p['instances'][0]['ref']='O1'
        with self.assertRaises(ValueError):parsed(p)
        p=proposal();p['instances'][1]['key']='obs_000'
        with self.assertRaises(ValueError):parsed(p)
        p=proposal();p['instances'][0]['center_m']=[0,0,0]
        with self.assertRaises(ValueError):parsed(p)

    def test_multiple_children_share_one_named_host_without_ambiguous_edges(self):
        config=parsed();self.assertEqual([o['placement'].get('support_ref') for o in config['objects'][1:]],['hidden_000','hidden_000'])
        state,audit=c.compile_world(graph.observed(),config,90,[64,48])
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))
        self.assertNotEqual(state['objects'][2]['center_local_m']['value'][0],state['objects'][3]['center_local_m']['value'][0])

    def test_no_generic_near_or_offset_equations_are_silently_ignored(self):
        p=proposal();p['relations']=[dict(type='near',distance_m=[0,0])]
        with self.assertRaises(ValueError):parsed(p)

    def test_cycle_or_unknown_support_remains_an_error(self):
        for placement in (dict(kind='on_top',support_ref='book'),dict(kind='on_top',support_ref='missing')):
            p=proposal();p['instances'][1]['placement']=placement
            with self.assertRaises(ValueError):parsed(p)

    def test_response_local_IDs_are_interpreted_once(self):
        p=proposal();p['instances'][1]['key']='hidden_001'
        for row in p['instances'][2:]:row['placement']['support_ref']='hidden_001'
        config=parsed(p);self.assertEqual(config['objects'][1]['placement']['support_ref'],'hidden_000')

    def test_same_category_does_not_merge_and_alias_retargets_support(self):
        initial=parsed();r=c.model_configuration(initial);r.update(review_notes='same physical host identified',aliases=[dict(duplicate_id='hidden_000',canonical_id='obs_000',reason='CPU identity fixture')])
        r['instances']=[x for x in r['instances'] if x.get('key')!='hidden_000']
        final=c.configuration_answer(r,graph.observed(),previous=initial)
        self.assertEqual(final['objects'][0]['placement']['support_ref'],'obs_000')
        self.assertEqual(len(final['objects']),2)

    def test_review_cannot_silently_remove_prior_new_instances(self):
        initial=parsed();r=c.model_configuration(initial);r['instances'].pop();r['review_notes']='review'
        with self.assertRaisesRegex(ValueError,'retain'):c.configuration_answer(r,graph.observed(),previous=initial)

    def test_empty_O_does_not_admit_invented_observed_ID_but_can_complete(self):
        observed=graph.observed(True);config=parsed(proposal(True),observed)
        state,audit=c.compile_world(observed,config,90,[64,48]);self.assertEqual(len(state['objects']),3)
        p=proposal(True);p['instances'].append(dict(origin='observed',ref='O1',roles=[]))
        with self.assertRaises(ValueError):parsed(p,observed)

    def test_zero_new_does_not_trigger_a_quota(self):
        config=c.configuration_answer(dict(world_reason='weak evidence, one chosen interpretation',instances=[]),graph.observed(True))
        state,audit=c.compile_world(graph.observed(True),config,90,[64,48]);self.assertEqual(state['objects'],[])


class GeometryTests(unittest.TestCase):
    def test_free_bearings_ranges_and_yaws_keep_whole_boxes_outside_view(self):
        for angle in (-170,-120,-90,-60,60,90,120,170):
            for yaw in (0,35,90):
                p=proposal();p['instances']=p['instances'][:2];p['instances'][1]['placement'].update(azimuth_deg=angle,distance_m=.1)
                p['instances'][1]['yaw_deg']=yaw
                state,audit=c.compile_world(graph.observed(),parsed(p),90,[64,48])
                self.assertEqual(audit['geometry_advisory']['blocking_visibility_ids'],[],(angle,yaw))
                self.assertEqual(state['objects'][0],graph.observed()['objects'][0])

    def test_facing_recomputes_visibility_bound_and_support_contact(self):
        p=proposal();p['instances'][1]['placement'].update(azimuth_deg=60,distance_m=.1)
        p['instances'][1]['facing_ref']='obs_000'
        state,audit=c.compile_world(graph.observed(),parsed(p),90,[64,48])
        self.assertEqual(audit['geometry_advisory']['blocking_visibility_ids'],[])
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_oversized_support_warns_without_deleting_or_resizing(self):
        p=proposal();p['instances'][2]['size_m']=[4.,.06,4.]
        state,audit=c.compile_world(graph.observed(),parsed(p),90,[64,48])
        self.assertTrue(audit['unresolved_movable_relations']);self.assertEqual(len(state['objects']),4)
        self.assertEqual(state['objects'][2]['intrinsic_size_m']['value'],[4.,.06,4.])

    def test_observed_support_does_not_move_O_and_view_conflict_is_measured(self):
        p=dict(world_reason='one context',instances=[item('book',39,size_m=[.3,.06,.2],placement=dict(kind='on_top',support_ref='obs_000'))])
        observed=graph.observed();state,audit=c.compile_world(observed,parsed(p),90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0]);self.assertIn('hidden_000',audit['geometry_advisory']['blocking_visibility_ids'])


class PipelineTests(unittest.TestCase):
    source=graph.PipelineTests.source
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='v8_CPU_')
        self.addCleanup(self.temp.cleanup);self.base=Path(self.temp.name)
    def prepared(self,empty=False):
        source=self.source(empty);root=self.base/'run';model.prepare(root,source);return root

    def test_three_calls_actual_preview_and_no_original_view_overlap(self):
        root=self.prepared();provider=Provider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertEqual(result['records'][0]['new'],4)
        self.assertTrue(result['records'][0]['surrounding_visibility_pass'])
        self.assertEqual(provider.calls,['functional_organization','joint_world_configuration','compiled_world_review'])
        self.assertEqual(model.generate(root,provider)['status'],'complete_needs_review');self.assertEqual(len(provider.calls),3)

    def test_failed_review_resumes_only_missing_stage(self):
        root=self.prepared();self.assertEqual(model.generate(root,Provider(fail='compiled_world_review'))['status'],'partial_or_failed')
        provider=Provider();result=model.generate(root,provider);self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(provider.calls,['compiled_world_review'])

    def old_source(self,complete=False):
        source=self.source();old=self.base/'old';previous.prepare(old,source)
        previous.generate(old,old_fixtures.fixtures.Provider(fail=None if complete else 'compiled_world_review'))
        return old

    def test_recovery_of_prior_export_preserves_old_files_and_recomputes_C(self):
        source=self.old_source(True);before={str(p):sha(p) for p in source.rglob('*') if p.is_file()}
        root=self.base/'fixed';prepared=model.prepare_repair(root,source)
        self.assertEqual(prepared['source_exported_worlds_preserved'],1)
        provider=Provider();result=model.generate(root,provider);self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(provider.calls,['joint_world_configuration','compiled_world_review'])
        self.assertTrue(all(sha(p)==h for p,h in before.items()))

    def test_real_renderer_and_atomic_report_show_new_registry(self):
        root=self.prepared();report=self.base/'report'
        result=reporting.generate_and_report(root,report,Provider());self.assertEqual(result['exported'],1)
        self.assertEqual(read(report/'gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertIn('新增内容与实际布局',(report/'gallery/scene01/scm_explanation.html').read_text())
        self.assertEqual(sha(root/'scenes/scene01/completion/world_01/G_full.json'),sha(report/'states/scene01/world_01/G_full.json'))


if __name__=='__main__':unittest.main()
