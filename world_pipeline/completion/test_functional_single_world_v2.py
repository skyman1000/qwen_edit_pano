"""Real failure replay plus CPU fixtures; never claims real generation quality."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import functional_single_world_v2 as single
from .test_functional_single_world import inventory
from .test_multiscene import CPUProvider
from . import test_organized_local_world as observation_fixture

ACTUAL=ROOT/'qwen_edit_pano/outputs/functional_single_world_20261106_001'
BATH='x8F5xyUWy9e_3a127fd2c5f34d978cba253145dae7d6'
LIVING='X7HyMhZNoso_2bb4931911e4412cb51f6437a82c5b6c'


def program():
    a=[]
    for i in range(2):
        a.append(dict(id='a'+str(i),function='storage',intent='One coexisting functional extension',observed_refs=[],
            new_instances=[dict(key=o['key'],concrete_type=o['variant'],purpose='One distinct hypothesized instance.') for o in inventory()['objects']]))
    return dict(scene_use='An uncertain room with ordinary furniture and belongings',assemblies=a,visible_coverage_notes=[])


def binding():
    return dict(objects=[dict({k:o[k] for k in ('key','category_id','observed_match','placement','attachment')},affordances=o.get('affordances',[]))
        for o in inventory()['objects']])


class Provider(CPUProvider):
    def ask(self,image,prompt,path,**kwargs):
        stem=Path(path).stem
        if stem=='functional_program':value=program()
        elif stem.startswith('binding_'):value=binding()
        elif stem.startswith('origin_g'):value=dict(region='rear' if stem.endswith('g0') else 'left',range_m=3.)
        else:return super().ask(image,prompt,path,**kwargs)
        self.requests.append(dict(path=str(path),prompt=prompt,**kwargs));Path(path).write_text(json.dumps(value));write(Path(path).with_suffix('.json'),value)
        return value


class ProgramTests(unittest.TestCase):
    setUp=observation_fixture.LocalWorldTests.setUp
    source=observation_fixture.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';single.prepare(root,source)
        scene=root/'scenes'/sid;case=single.base.load_case(scene/'observation','qwen')
        case['observed_support_domains']=single.base.host_domains(case,read(case['state']))
        return root,sid,scene,case

    def test_real_three_empty_replies_cannot_silently_erase_a_committed_program(self):
        p=program();a=p['assemblies'][0];case=dict(context=[],observed_support_domains={})
        for sid in (LIVING,'zsNo4HB9uLZ_ead481533f834704bd489d3d44b6a03a','8194nk5LbLH_ae91518ed77047b3bdeeca864cd04029'):
            raw=read(ACTUAL/'scenes'/sid/'completion/calls/inventory_a0.json')
            self.assertEqual(raw['objects'],[])
            with self.assertRaisesRegex(ValueError,'every committed instance'):single.binding_answer(raw,case,a)

    def test_semantic_program_has_no_region_and_every_declared_instance_executes(self):
        p=single.program_answer(program(),dict(context=[]));case=dict(context=[],observed_support_domains={})
        bindings={a['id']:single.binding_answer(binding(),case,a) for a in p['assemblies']}
        world=single.compile_world(p,bindings);self.assertEqual(len(world['objects']),4)
        self.assertFalse(world['spatial_program']);self.assertTrue(all('layout_region' not in g for g in world['groups']))
        edited=deepcopy(p);edited['assemblies']=edited['assemblies'][:1]
        self.assertEqual(len(single.compile_world(edited,bindings)['objects']),2)
        with self.assertRaises(ValueError):single.program_answer(dict(alternatives=[p,p]),dict(context=[]))
        bad=deepcopy(p);bad['assemblies'][0]['region']='center'
        with self.assertRaisesRegex(ValueError,'geometry is later'):single.program_answer(bad,dict(context=[]))

    def test_multiple_support_components_can_belong_to_one_functional_assembly(self):
        p=program();a=p['assemblies'][0];case=dict(context=[],observed_support_domains={})
        b=single.binding_answer(binding(),case,a);world=single.compile_world(dict(p,assemblies=[a]),{'a0':b})
        extras=deepcopy(world['objects'])
        for o in extras:
            o['id']=o['id']+'_2';o['key']=o['id']
            if o['attachment']['host']:o['attachment']['host']+='_2'
        world['objects']+=extras
        geometric=single.support_groups(world)
        self.assertEqual(len(geometric['groups']),2)
        self.assertEqual({g['functional_assembly'] for g in geometric['groups']},{'a0'})
        self.assertEqual({o['id'] for o in geometric['objects']},{o['id'] for o in world['objects']})

    def test_real_bath_vector_is_rejected_and_valid_coordinates_are_reused_losslessly(self):
        comp=ACTUAL/'scenes'/BATH/'completion';world=read(comp/'world_01/semantic_world.json');group=world['groups'][0]
        raw=read(comp/'calls/layout_01_coordinates_v3_group_00_batch_00_pass_0.json')
        accepted=single.base.geometry.response(raw,group,world['objects'])
        self.assertEqual(set(accepted['rows']),{'a0_n0'});self.assertIsNone(accepted['range_m'])
        wrong=read(comp/'calls/layout_01_coordinates_v3_group_00_batch_00_pass_1.json')['range_m']
        with self.assertRaisesRegex(ValueError,'ONE positive finite NUMBER'):single.origin_answer(dict(region='left',range_m=wrong),True)
        for distance in (None,False,float('nan'),-1.,0.):
            with self.assertRaises(ValueError):single.origin_answer(dict(region='left',range_m=distance),True)
        with self.assertRaises(ValueError):single.origin_answer(dict(region='center',range_m=3.),True)
        # The scalar is a SYNTHETIC fixture, not an estimate of the real room.
        origin=single.origin_answer(dict(region='left',range_m=3.),True)
        case=read(comp/'case.json');observed=read(case['state']);dims=read(comp/'world_01/dimension_stage.json')['dimensions']
        plane=read(comp/'world_01/support_plane.json');dest=self.base/'numeric_replay';dest.mkdir()
        def forbidden(*args,**kwargs):raise AssertionError('Do not regenerate valid coordinates')
        single.base.geometry.placement(case,observed,world,plane,dims,None,forbidden,dest,1,
            (accepted['rows'],{group['key']:origin['range_m']},{},[],[]))
        self.assertEqual(read(dest/'coordinate_progress_v3.json')['accepted'],accepted['rows'])

    def test_observed_host_distance_is_not_fabricated_as_a_prediction(self):
        self.assertEqual(single.origin_answer(dict(region='left'),False),dict(region='left'))
        with self.assertRaises(ValueError):single.origin_answer(dict(region='left',range_m=3.),False)

    def test_illegal_category_observed_identity_missing_support_are_rejected(self):
        a=program()['assemblies'][0];case=dict(context=[dict(id='obs_000')],observed_support_domains={})
        for change in ('category','identity','support'):
            value=binding()
            if change=='category':value['objects'][0]['category_id']=999
            elif change=='identity':value['objects'][0]['observed_match']='obs_000'
            else:value['objects'][0].pop('attachment')
            with self.subTest(change=change),self.assertRaises(ValueError):single.binding_answer(value,case,a)

    def test_full_single_world_no_draw_observations_categories_layout_and_visuals(self):
        root,sid,scene,case=self.prepared();p=Provider()
        with (patch('numpy.random.default_rng',side_effect=AssertionError('No random direction draw')),
              patch('qwen_edit_pano.world_pipeline.completion.assembly_organized.sample_worlds',side_effect=AssertionError('No world sampler')),
              patch('qwen_edit_pano.world_pipeline.completion.world_scm.forward',side_effect=AssertionError('No CPT sampler'))):
            result=single.generate(root,p)
        self.assertEqual(result['status'],'complete_needs_review',result)
        comp=scene/'completion';state=read(comp/'world_01/G_full.json');obs=read(case['state'])
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects'])
        self.assertEqual(len(state['objects'])-len(obs['objects']),4)
        self.assertEqual(len(list(comp.glob('world_*'))),1)
        self.assertTrue(all(o['category_id']['valid'] for o in state['objects'][len(obs['objects']):]))
        self.assertEqual(read(comp/'world_01/numeric_review.json')['direction_search']['total_combinations_in_domain'],1)
        for r in p.requests:
            if '_coordinates_' in Path(r['path']).stem:
                request=json.loads(r['prompt'].split('\nREQUEST: ')[1].split('\n')[0]);self.assertFalse(request['range_required'])
        report=single.report(root);self.assertEqual(report['proposed'],4);self.assertEqual(report['new'],4)
        for filename in ('overview.png','erp_overlay.png','scene_3d.html','labels.json'):
            self.assertTrue((root/'report'/sid/'views'/filename).is_file())
        count=len(p.requests);single.generate(root,p);self.assertEqual(len(p.requests),count)
        with patch.object(single,'sources',return_value={}):
            with self.assertRaisesRegex(ValueError,'v2 source changed'):single.check(root)

    def test_empty_program_is_observed_only_not_a_completed_world_no_retry(self):
        root,sid,scene,case=self.prepared();p=Provider();ask=p.ask
        def empty(image,prompt,path,**kwargs):
            if Path(path).stem=='functional_program':
                value=program();value['assemblies']=[];path.write_text(json.dumps(value));return value
            return ask(image,prompt,path,**kwargs)
        p.ask=empty;result=single.generate(root,p)
        self.assertEqual(result['status'],'partial_or_failed')
        self.assertEqual(read(scene/'completion/summary.json')['status'],'observed_only')
        self.assertFalse((scene/'completion/world_01/G_full.json').exists());self.assertFalse(p.requests)
        state=read(scene/'completion/world_01/G_diagnostic.json');self.assertEqual(state['objects'],read(case['state'])['objects'])
        self.assertFalse(state['world_state_ready']);self.assertEqual(single.report(root)['observed_only_scenes'],1)

    def test_numeric_failure_preserves_the_committed_inventory(self):
        root,sid,scene,case=self.prepared();p=Provider();original=single.base.geometry.compile_layout
        def fail(*args,**kwargs):
            result=original(*args,**kwargs);result['review']['geometry_contract_passed']=False;return result
        with patch.object(single.base.geometry,'compile_layout',side_effect=fail):result=single.generate(root,p)
        self.assertEqual(result['status'],'partial_or_failed');dest=scene/'completion/world_01'
        self.assertFalse((dest/'G_full.json').exists())
        state=read(dest/'G_diagnostic.json');self.assertEqual(len(state['objects'])-len(read(case['state'])['objects']),4)
        self.assertFalse(state['world_state_ready']);self.assertEqual(len(list((scene/'completion').glob('world_*'))),1)


if __name__=='__main__':unittest.main()
