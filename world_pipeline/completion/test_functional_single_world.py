"""CPU functionality checks, not evidence of model-generated scene quality."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import read,write,sha
from . import functional_single_world as single
from . import test_organized_local_world as fixtures
from .test_v13_category_contract import reply
from .test_multiscene import CPUProvider


def plan():
    return dict(scene_use='A room with coexisting hidden storage and ordinary possessions.',
        assemblies=[dict(id='a0',function='storage',region='rear',intent='One hidden storage arrangement.',observed_refs=[]),
                    dict(id='a1',function='storage',region='left',intent='Another coexisting storage arrangement.',observed_refs=[])],
        visible_coverage_notes=[])


def inventory():
    value=deepcopy(reply()['alternatives'][0]['groups'][0]['new_objects'])
    for o in value:o.update(origin='hidden_new',observed_match=None)
    return dict(objects=value)


class Provider(CPUProvider):
    def ask(self,image,prompt,path,**kwargs):
        stem=Path(path).stem
        if stem=='functional_plan':value=plan()
        elif stem.startswith('inventory_'):value=inventory()
        else:return super().ask(image,prompt,path,**kwargs)
        self.requests.append(dict(path=str(path),prompt=prompt,**kwargs))
        Path(path).write_text(json.dumps(value));write(Path(path).with_suffix('.json'),value)
        return value


class SingleWorldTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';single.prepare(root,source)
        scene=root/'scenes'/sid;case=single.load_case(scene/'observation','qwen')
        case['observed_support_domains']=single.host_domains(case,read(case['state']))
        return root,sid,scene,case

    def test_greedy_provider_records_no_token_sampling_and_restores_old_options(self):
        original=deepcopy(single.generation.MATCHED_OPTIONS)
        def ask(provider,image,prompt,path,**kwargs):
            self.assertFalse(single.generation.MATCHED_OPTIONS['do_sample'])
            self.assertEqual(single.generation.MATCHED_OPTIONS['num_beams'],1)
            self.assertEqual(single.generation.MATCHED_OPTIONS['num_return_sequences'],1)
            self.assertEqual(provider.generation_profile,'functional_single_world_greedy_v1')
            return dict(ok=True)
        p=single.GreedyLocalJSON('unused',engine=object())
        with patch.object(single.generation.MatchedLocalJSON,'ask',ask):
            self.assertEqual(p.ask(None,'',self.base/'reply.txt'),dict(ok=True))
        self.assertEqual(single.generation.MATCHED_OPTIONS,original)

    def test_one_plan_executes_all_same_function_assemblies_without_sampling(self):
        case=dict(context=[],observed_support_domains={});p=single.plan_answer(plan(),case)
        values={a['id']:single.inventory_answer(inventory(),case,a) for a in p['assemblies']}
        before=deepcopy(values);world=single.compile_world(p,values)
        self.assertEqual(len(world['objects']),4);self.assertEqual(values,before)
        self.assertEqual({o['id'] for o in world['objects']},{'a0_cabinet','a0_mug','a1_cabinet','a1_mug'})
        self.assertEqual(next(o for o in world['objects'] if o['id']=='a1_mug')['attachment']['host'],'a1_cabinet')
        edited=deepcopy(p);edited['assemblies']=edited['assemblies'][:1]
        self.assertEqual(len(single.compile_world(edited,values)['objects']),2)
        self.assertFalse(world['world_sampling_used']);self.assertFalse(world['probabilities_estimated'])

    def test_no_alternative_worlds_invalid_ids_visible_identity_or_default_free(self):
        case=dict(context=[dict(id='obs_000')],observed_support_domains={});a=plan()['assemblies'][0]
        with self.assertRaises(ValueError):single.plan_answer(dict(alternatives=[plan(),plan()]),case)
        for change in ('category','identity','origin','attachment','host'):
            v=inventory();o=v['objects'][0]
            if change=='category':o['category_id']=999
            if change=='identity':o['observed_match']='obs_000'
            if change=='origin':o['origin']='visible_missing'
            if change=='attachment':o.pop('attachment')
            if change=='host':v['objects'][1]['attachment']['host']='other_assembly_host'
            with self.subTest(change=change),self.assertRaises(ValueError):single.inventory_answer(v,case,a)

    def test_compact_format_repair_never_appends_a_long_rejected_reply(self):
        class Broken:
            def __init__(self):self.prompts=[]
            def ask(self,image,prompt,path,**kwargs):
                self.prompts.append(prompt);path.write_text('repeated '*5000)
                raise ValueError('invalid response')
        p=Broken()
        with self.assertRaises(ValueError):single.compact_ask(p,None,'original short prompt',self.base/'a.txt',lambda v:v,512)
        self.assertEqual(len(p.prompts),2);self.assertLess(len(p.prompts[1]),200)
        self.assertNotIn('repeated',p.prompts[1])

    def test_full_pipeline_no_scm_forward_no_world_draw_all_views_and_frozen_observations(self):
        root,sid,scene,case=self.prepared();p=Provider()
        with (patch('qwen_edit_pano.world_pipeline.completion.assembly_organized.sample_worlds',side_effect=AssertionError('World draw forbidden')),
             patch('qwen_edit_pano.world_pipeline.completion.world_scm.forward',side_effect=AssertionError('CPT sampling forbidden')),
             patch('numpy.random.default_rng',side_effect=AssertionError('Random direction draw forbidden'))):
            result=single.generate(root,p)
        self.assertEqual(result['status'],'complete_needs_review',result)
        summary=single.report(root);self.assertEqual(summary['new'],4)
        comp=scene/'completion';state=read(comp/'world_01/G_full.json');obs=read(case['state'])
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects'])
        self.assertEqual(len(list(comp.glob('world_*'))),1)
        self.assertFalse(list(comp.rglob('causal_model.json')));self.assertFalse(list(comp.rglob('structural_samples.json')))
        self.assertEqual(sum(Path(r['path']).stem.startswith('inventory_') for r in p.requests),2)
        second=next(r for r in p.requests if Path(r['path']).stem=='inventory_a1')
        committed=json.loads(second['prompt'].split('\nALREADY_COMMITTED_ASSEMBLIES: ')[1].split('\n')[0])
        self.assertEqual(set(committed),{'a0'})
        review=read(comp/'world_01/numeric_review.json')['direction_search']
        self.assertEqual(review['total_combinations_in_domain'],1)
        self.assertEqual(review['combinations_previewed'],1)
        new=state['objects'][len(obs['objects']):]
        self.assertTrue(all(o['category_id']['valid'] for o in new))
        cabinet=next(o for o in new if o['track_id']=='a0_cabinet');mug=next(o for o in new if o['track_id']=='a0_mug')
        self.assertAlmostEqual(mug['center_local_m']['value'][1]-mug['size_aabb_local_m']['value'][1]/2,
            cabinet['center_local_m']['value'][1]+cabinet['size_aabb_local_m']['value'][1]/2,places=6)
        for name in ('overview.png','erp_overlay.png','scene_3d.html','labels.json'):
            self.assertTrue((root/'report'/sid/'views'/name).is_file())
        self.assertTrue(any('7:' in r['label'] for r in read(root/'report'/sid/'views/labels.json')))
        count=len(p.requests);single.generate(root,p);self.assertEqual(len(p.requests),count)
        with patch.object(single,'sources',return_value={}):
            with self.assertRaisesRegex(ValueError,'source changed'):single.check(root)

    def test_invalid_single_inventory_fails_without_export_or_an_empty_world_fallback(self):
        root,sid,scene,case=self.prepared();p=Provider();ask=p.ask
        def broken(image,prompt,path,**kwargs):
            if Path(path).stem.startswith('inventory_'):
                value=inventory();value['objects'][0]['observed_match']='obs_000'
                path.write_text(json.dumps(value));return value
            return ask(image,prompt,path,**kwargs)
        p.ask=broken;result=single.generate(root,p)
        self.assertEqual(result['status'],'partial_or_failed')
        self.assertFalse(list((scene/'completion').rglob('G_full.json')))
        self.assertIn('visible/observed',read(scene/'completion/summary.json')['error'])
        self.assertTrue((scene/'completion/error.txt').is_file())
        report=single.report(root)
        self.assertEqual(report['observed'],len(read(case['state'])['objects']))
        self.assertIn('observation/input.png',(root/'report/index.html').read_text())

    def test_empty_plan_is_legal_and_does_not_trigger_a_replacement_world(self):
        root,sid,scene,case=self.prepared();p=Provider();ask=p.ask
        def empty(image,prompt,path,**kwargs):
            if Path(path).stem=='functional_plan':
                v=plan();v['assemblies']=[];path.write_text(json.dumps(v));return v
            return ask(image,prompt,path,**kwargs)
        p.ask=empty
        with patch('numpy.random.default_rng',side_effect=AssertionError('No direction draw')):
            result=single.generate(root,p)
        self.assertEqual(result['status'],'complete_needs_review',result)
        self.assertFalse(p.requests)
        state=read(scene/'completion/world_01/G_full.json')
        self.assertEqual(state['objects'],read(case['state'])['objects'])
        self.assertEqual(single.report(root)['new'],0)

    def test_numeric_failure_retains_the_one_inventory_as_diagnostic(self):
        root,sid,scene,case=self.prepared();p=Provider();compile_layout=single.geometry.compile_layout
        def fail(*args,**kwargs):
            result=compile_layout(*args,**kwargs)
            result['review'].update(geometry_contract_passed=False,layout_proxy_passed=False)
            return result
        with patch.object(single.geometry,'compile_layout',side_effect=fail):
            result=single.generate(root,p)
        self.assertEqual(result['status'],'partial_or_failed')
        dest=scene/'completion/world_01'
        self.assertFalse((dest/'G_full.json').exists())
        state=read(dest/'G_diagnostic.json');self.assertFalse(state['world_state_ready'])
        self.assertEqual(len(state['objects'])-len(read(case['state'])['objects']),4)
        self.assertEqual(len(list((scene/'completion').glob('world_*'))),1)
        self.assertEqual(sum(Path(r['path']).stem.startswith('inventory_') for r in p.requests),2)
        self.assertEqual(single.report(root)['status'],'partial_or_failed')


if __name__=='__main__':unittest.main()
