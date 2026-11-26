"""Replay actual failed replies and test the fresh attribute protocol on CPU."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write,sha
from . import functional_binding_fix as fix
from . import test_functional_single_world_v2 as fixtures
from . import test_organized_local_world as observations

ACTUAL=ROOT/'qwen_edit_pano/outputs/functional_single_world_v2_20261107_001'


def assembly(noun='armchair'):
    return dict(id='a0',function='seating',intent='One distinct new seat',observed_refs=[],
        new_instances=[dict(key='n0',concrete_type=noun,purpose='An additional distinct hypothesized instance')])


def attributes():
    return dict(objects=[dict(key='n0',placement='an additional seat beyond the photographed room region',
        attachment=dict(kind='floor',host=None),affordances=[])])


class Provider(fixtures.Provider):
    def ask(self,image,prompt,path,**kwargs):
        if Path(path).stem.endswith('_attributes'):
            contracts=fix.packet(prompt,'CLASS_CONTRACTS');items=fixtures.binding()['objects'];value=dict(objects=[])
            for row in items:
                row=deepcopy(row);row.pop('observed_match')
                if contracts[row['key']]['fixed_category_id'] is not None:row.pop('category_id')
                value['objects'].append(row)
            self.requests.append(dict(path=str(path),prompt=prompt,**kwargs));Path(path).write_text(json.dumps(value));write(Path(path).with_suffix('.json'),value)
            return value
        return super().ask(image,prompt,path,**kwargs)


class BindingFixTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';fix.prepare(root,source)
        scene=root/'scenes'/sid;case=fix.engine.base.load_case(scene/'observation','qwen')
        case['observed_support_domains']=fix.engine.base.host_domains(case,read(case['state']))
        return root,sid,scene,case

    def test_real_identity_claims_are_rejected_never_cleared_or_replayed_as_success(self):
        count=0
        for p in ACTUAL.glob('scenes/*/completion/calls/binding_a0.json'):
            value=read(p);self.assertIsNotNone(value['objects'][0]['observed_match'])
            a=read(p.parents[1]/'functional_plan.json')['assemblies'][0]
            before=deepcopy(value)
            with self.assertRaisesRegex(ValueError,'do not return observed_match'):fix.attribute_answer(value,a,fix.class_contracts(a))
            self.assertEqual(value,before);count+=1
        self.assertEqual(count,5)

    def test_known_categories_are_project_mapping_not_model_guesses(self):
        for noun,expected in [('armchair',3),('stool',19),('tv stand',36),('bedding',39),('lamp',28)]:
            a=assembly(noun);contracts=fix.class_contracts(a)
            self.assertEqual(contracts['n0']['fixed_category_id'],expected)
            value,audit=fix.attribute_answer(attributes(),a,contracts)
            self.assertEqual(value['objects'][0]['category_id'],expected)
            self.assertIsNone(value['objects'][0]['observed_match'])
            self.assertEqual(audit[0]['category_source'],'bound_lexicon')
            bad=attributes();bad['objects'][0]['category_id']=999
            with self.assertRaises(ValueError):fix.attribute_answer(bad,a,contracts)

    def test_unknown_type_requires_explicit_valid_category_no_automatic_catchall(self):
        a=assembly('diffuser');c=fix.class_contracts(a);self.assertIsNone(c['n0']['fixed_category_id'])
        with self.assertRaises(ValueError):fix.attribute_answer(attributes(),a,c)
        for cid in (None,True,999):
            raw=attributes();raw['objects'][0]['category_id']=cid
            with self.assertRaises(ValueError):fix.attribute_answer(raw,a,c)
        raw=attributes();raw['objects'][0]['category_id']=39
        _,audit=fix.attribute_answer(raw,a,c)
        self.assertEqual(audit[0]['category_source'],'model_classification_required');self.assertFalse(audit[0]['semantics_verified'])

    def test_invalid_support_is_still_rejected_without_floor_or_free_fallback(self):
        a=assembly();case=dict(context=[],observed_support_domains={});raw=attributes()
        raw['objects'][0]['attachment']=dict(kind='top',host=None)
        value,_=fix.attribute_answer(raw,a,fix.class_contracts(a))
        with self.assertRaises(ValueError):fix.engine.binding_answer(value,case,a)
        self.assertEqual(value['objects'][0]['attachment'],dict(kind='top',host=None))

    def test_actual_missing_root_brace_is_only_syntax_repair_not_semantic_acceptance(self):
        sid='8194nk5LbLH_ae91518ed77047b3bdeeca864cd04029'
        source=ACTUAL/'scenes'/sid/'completion/calls/binding_a0_repair.txt';raw=source.read_text();p=self.base/'reply.txt'
        p.write_text(raw);write(p.with_suffix('.generation.json'),read(source.with_suffix('.generation.json')))
        recovered=fix.recover_outer_object(p)
        self.assertEqual(recovered,json.loads(raw.rstrip()+'}'));self.assertEqual(p.read_text(),raw)
        self.assertEqual(read(p.with_suffix('.syntax_recovery.json'))['raw_sha256'],sha(p))
        a=assembly('stool')
        with self.assertRaisesRegex(ValueError,'observed_match'):fix.attribute_answer(recovered,a,fix.class_contracts(a))
        write(p.with_suffix('.generation.json'),dict(finish_reason='length'))
        with self.assertRaises(ValueError):fix.recover_outer_object(p)
        p.write_text('{"objects":[{"key":"n0",}]}');write(p.with_suffix('.generation.json'),dict(finish_reason='eos'))
        with self.assertRaises(ValueError):fix.recover_outer_object(p)

    def test_provider_can_recover_one_outer_brace_and_retains_raw_evidence(self):
        class Broken:
            def ask(self,image,prompt,path,**kwargs):
                path.write_text('{"objects":[]');write(path.with_suffix('.generation.json'),dict(finish_reason='eos'))
                return json.loads(path.read_text())
        p=self.base/'typed.txt';provider=fix.NewInstanceProvider('unused',Broken())
        self.assertEqual(provider.raw(None,'',p),dict(objects=[]))
        self.assertEqual(p.read_text(),'{"objects":[]');self.assertTrue(p.with_suffix('.syntax_recovery.json').exists())

    def test_full_pipeline_new_protocol_keeps_observations_inventory_world_and_views(self):
        root,sid,scene,case=self.prepared();backend=Provider()
        with (patch('numpy.random.default_rng',side_effect=AssertionError('No direction draws')),
              patch('qwen_edit_pano.world_pipeline.completion.world_scm.forward',side_effect=AssertionError('No CPT draws'))):
            result=fix.generate(root,backend)
        self.assertEqual(result['status'],'complete_needs_review',result)
        comp=scene/'completion';obs=read(case['state']);state=read(comp/'world_01/G_full.json')
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects']);self.assertEqual(len(state['objects'])-len(obs['objects']),4)
        self.assertEqual(len(list(comp.glob('world_*'))),1)
        for p in (comp/'calls').glob('binding_*.attribute_compile.json'):
            meta=read(p);self.assertFalse(meta['identity_claims_overwritten'])
            self.assertNotIn('observed_match',read(Path(meta['raw_response']).with_suffix('.json'))['objects'][0])
        typed=[r for r in backend.requests if Path(r['path']).stem.endswith('_attributes')]
        self.assertEqual(len(typed),2);self.assertTrue(all('CLASS_CONTRACTS' in r['prompt'] for r in typed))
        report=fix.report(root);self.assertEqual(report['new'],4);self.assertEqual(report['attribute_interface'],fix.KIND)
        for name in ('overview.png','erp_overlay.png','scene_3d.html','labels.json'):
            self.assertTrue((root/'report'/sid/'views'/name).is_file())
        before=len(backend.requests);fix.generate(root,backend);self.assertEqual(len(backend.requests),before)
        with patch.object(fix,'sources',return_value={}):
            with self.assertRaisesRegex(ValueError,'interface source changed'):fix.check(root)

    def test_legacy_identity_reply_from_new_backend_remains_failed_not_overwritten(self):
        root,sid,scene,case=self.prepared();backend=Provider();ask=backend.ask
        def conflicting(image,prompt,path,**kwargs):
            if Path(path).stem.endswith('_attributes'):
                value=fixtures.binding();value['objects'][0]['observed_match']='obs_000'
                path.write_text(json.dumps(value));return value
            return ask(image,prompt,path,**kwargs)
        backend.ask=conflicting;result=fix.generate(root,backend)
        self.assertEqual(result['status'],'partial_or_failed')
        self.assertFalse(list((scene/'completion').rglob('G_full.json')))
        self.assertIn('do not return observed_match',read(scene/'completion/summary.json')['error'])


if __name__=='__main__':unittest.main()
