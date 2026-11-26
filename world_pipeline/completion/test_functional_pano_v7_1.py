"""Real-response regressions and CPU replay of typed repair/recovery; no Qwen."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write,sha
from . import functional_pano_world_v7 as old
from . import functional_pano_contracts_v7 as old_contract
from . import functional_pano_world_v7_1 as model
from . import functional_pano_protocol_v7_1 as c
from . import functional_pano_reporting_v7_1 as reporting
from . import test_functional_pano_v7 as fixtures
from . import test_anchored_scm_v1 as graph_fixtures

REAL=Path(__file__).parent/'testdata/functional_pano_v7_actual_functional_responses.json'


def nested_functional(empty=False):
    return c.functional_answer(fixtures.functional(empty),graph_fixtures.observed(empty))


class RealResponseTests(unittest.TestCase):
    def test_all_eighteen_real_replies_reproduce_old_shape_failure_without_truncation(self):
        cases=read(REAL)['cases'];count=0
        for case in cases:
            for response in case['responses'].values():
                self.assertEqual(response['generation']['finish_reason'],'eos')
                with self.assertRaisesRegex(ValueError,'Expected fields'):
                    old_contract.functional_answer(response['value'],case['observed'])
                count+=1
        self.assertEqual(count,18)

    def test_seventeen_valid_payloads_are_preserved_and_one_phantom_reference_is_rejected(self):
        accepted,rejected=0,[]
        for case in read(REAL)['cases']:
            for stage,response in case['responses'].items():
                raw=deepcopy(response['value'])
                try: result=c.functional_answer(raw,case['observed'])
                except ValueError as exc:
                    rejected.append((case['scene'],stage,str(exc)));continue
                self.assertEqual(result,raw);self.assertEqual(response['value'],raw);accepted+=1
        self.assertEqual(accepted,17);self.assertEqual(len(rejected),1)
        self.assertIn('door_left',rejected[0][2]);self.assertIn('exact available IDs are []',rejected[0][2])

    def test_each_real_scene_has_a_valid_complete_response_without_inventing_defaults(self):
        recovered=[]
        for case in read(REAL)['cases']:
            for stage,response in case['responses'].items():
                try: value=c.functional_answer(response['value'],case['observed'])
                except ValueError:continue
                self.assertEqual(value,response['value']);recovered.append(stage);break
        self.assertEqual(len(recovered),9);self.assertEqual(recovered.count('functional_organization_repair'),1)

    def test_legacy_flat_protocol_is_converted_without_losing_organization_text(self):
        flat=fixtures.functional();original=deepcopy(flat)
        result=c.functional_answer(flat,graph_fixtures.observed())
        self.assertEqual(result['unseen_organization']['description'],flat['unseen_organization'])
        self.assertEqual(result['unseen_organization']['activity_groups'],flat['activity_groups'])
        self.assertEqual(flat,original)

    def test_missing_content_wrong_type_and_extra_fields_are_not_filled_or_ignored(self):
        for mutate in (lambda f:f.pop('assumptions'),lambda f:f.update(unseen_organization=[]),lambda f:f.update(extra='bad')):
            value=nested_functional();mutate(value)
            with self.assertRaisesRegex(ValueError,'Response schema'):
                c.functional_answer(value,graph_fixtures.observed())

    def test_stage_schemas_match_the_existing_configuration_and_layout_mechanism(self):
        observed=graph_fixtures.observed();f=nested_functional()
        initial=c.configuration_answer(fixtures.proposal(),observed,f)
        updated=c.configuration_answer(fixtures.review(initial),observed,f,previous=initial)
        self.assertEqual(len(updated['objects']),4)
        self.assertIs(c.compile_world,old_contract.compile_world)
        state,audit=c.compile_world(observed,updated,90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])
        self.assertEqual(audit['unresolved_movable_relations'],[])


class DraftRepairProvider(fixtures.Provider):
    def __init__(self,stage='functional_organization'):
        super().__init__();self.bad_stage=stage;self.bad=None;self.feedback_seen=False
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem
        if stage==self.bad_stage or stage==self.bad_stage+'_repair':
            payload=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
            schema=json.loads(prompt.split('\nOUTPUT_JSON_SCHEMA:\n',1)[1].split('\nINPUTS_JSON:\n',1)[0])
            self.calls.append(stage);self.inputs.append((stage,payload))
            write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
            if stage.endswith('_repair'):
                feedback=payload['REPAIR_CONTEXT'];self.feedback_seen=True
                assert feedback['previous_response']==self.bad
                assert 'B' in payload and 'Response schema' in feedback['error']
                if self.bad_stage=='functional_organization':
                    assert schema['properties']['unseen_organization']['type']=='object'
                    return nested_functional()
                return fixtures.proposal()
            self.bad=nested_functional() if stage=='functional_organization' else fixtures.proposal()
            if stage=='functional_organization':self.bad['unseen_organization']=[]
            else:del self.bad['groups'][0]['anchor_ref']
            return deepcopy(self.bad)
        return super().ask(image,prompt,path,**kwargs)


class RecordingNestedV7Provider:
    """Actual old request/response protocol, with the real nested-shape failure."""
    def __init__(self,bad_first=False):self.bad_first=bad_first
    def ask(self,image,prompt,path,seed=3407,max_tokens=4096):
        stage=Path(path).stem
        assert stage in ('functional_organization','functional_organization_repair')
        value=nested_functional()
        if self.bad_first and stage=='functional_organization':
            value['unseen_organization']['activity_groups'][0]['observed_anchor_ids']=['not_observed']
        request=dict(prompt=prompt,system_prompt=old.provider.SYSTEM_PROMPT,seed=seed,max_tokens=max_tokens,
            model='CPU_FIXTURE_NO_MODEL',generation=old.GREEDY,generation_profile=old.c.KIND+'_greedy',
            text_only=False,canonical_image_sha256=hashlib.sha256(old.provider.image_bytes(image)).hexdigest())
        write(Path(path).with_suffix('.request.json'),request)
        write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
        write(Path(path).with_suffix('.json'),value);write(path,value)
        return value


class PathCachingProvider(fixtures.Provider):
    """Model the real provider's parsed-JSON cache even after stage rejection."""
    def __init__(self,bad=False):super().__init__();self.bad=bad;self.cache_hits=0
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem
        if stage.startswith('functional_organization'):
            cache=Path(path).with_suffix('.json')
            if cache.exists():self.cache_hits+=1;return read(cache)
            self.calls.append(stage)
            value=nested_functional()
            if self.bad:value['unseen_organization']=[]
            write(cache,value)
            write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
            return value
        return super().ask(image,prompt,path,**kwargs)


class PipelineTests(unittest.TestCase):
    source=graph_fixtures.PipelineTests.source
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='v7_1_CPU_')
        self.addCleanup(self.temp.cleanup);self.base=Path(self.temp.name)
    def prepared(self):
        source=self.source();root=self.base/'run';model.prepare(root,source);return root
    def failed_old(self,bad_first=False):
        source=self.source();root=self.base/'old';old.prepare(root,source)
        self.assertEqual(old.generate(root,RecordingNestedV7Provider(bad_first))['status'],'partial_or_failed')
        return root

    def test_functional_repair_receives_the_actual_failed_draft_and_explicit_schema(self):
        root=self.prepared();provider=DraftRepairProvider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertTrue(provider.feedback_seen)
        self.assertEqual(provider.calls,['functional_organization','functional_organization_repair','joint_world_configuration','compiled_world_review'])

    def test_configuration_repair_has_json_path_and_previous_configuration(self):
        root=self.prepared();provider=DraftRepairProvider('joint_world_configuration');result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertTrue(provider.feedback_seen)
        self.assertIn('joint_world_configuration_repair',provider.calls)

    def test_failed_review_resume_reuses_both_accepted_stages(self):
        root=self.prepared();result=model.generate(root,fixtures.Provider(fail='compiled_world_review'))
        self.assertEqual(result['status'],'partial_or_failed')
        provider=fixtures.Provider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertEqual(provider.calls,['compiled_world_review'])

    def test_resume_does_not_replay_schema_invalid_provider_cache_or_overwrite_drafts(self):
        root=self.prepared()
        self.assertEqual(model.generate(root,PathCachingProvider(bad=True))['status'],'partial_or_failed')
        calls=root/'scenes/scene01/completion/calls/functional_organization'
        old_files={str(p):sha(p) for p in (calls/'attempt_001').iterdir() if p.is_file()}
        provider=PathCachingProvider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertEqual(provider.cache_hits,0)
        self.assertTrue((calls/'attempt_002').exists());self.assertTrue(all(sha(p)==v for p,v in old_files.items()))

    def test_recovery_reuses_valid_prior_F_and_runs_only_C_and_review(self):
        source=self.failed_old();before={str(p):sha(p) for p in source.rglob('*') if p.is_file()}
        root=self.base/'fixed'
        with patch.object(model,'GreedyLocalJSON',side_effect=AssertionError('prepare must be CPU-only')):
            prepared=model.prepare_repair(root,source)
        self.assertEqual(prepared['recovered_functional'],1)
        provider=fixtures.Provider();result=model.generate(root,provider)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(provider.calls,['joint_world_configuration','compiled_world_review'])
        self.assertTrue(all(sha(p)==v for p,v in before.items()))
        trace=read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['functional_origin'],'verified_prior_functional_response')

    def test_recovery_selects_valid_repair_instead_of_erasing_unknown_ID(self):
        source=self.failed_old(bad_first=True);root=self.base/'fixed';model.prepare_repair(root,source)
        selected=read(root/model.META)['recovery']['selected_stages']['scene01']
        self.assertEqual(selected,'functional_organization_repair')
        value=read(root/'recovered_functional/scene01.json')
        self.assertEqual(value['value']['unseen_organization']['activity_groups'][0]['observed_anchor_ids'],['obs_000'])

    def test_recovery_rejects_truncation_and_prompt_tampering_before_target_creation(self):
        source=self.failed_old()
        for stage in ('functional_organization','functional_organization_repair'):
            p=source/'scenes/scene01/completion/calls'/(stage+'.generation.json')
            write(p,dict(finish_reason='length',ended_with_eos=False))
        with self.assertRaisesRegex(ValueError,'no reusable complete F'):model.prepare_repair(self.base/'bad',source)
        self.assertFalse((self.base/'bad').exists())
        for stage in ('functional_organization','functional_organization_repair'):
            folder=source/'scenes/scene01/completion/calls'
            write(folder/(stage+'.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
            p=folder/(stage+'.request.json');d=read(p);d['prompt']='tampered';write(p,d)
        with self.assertRaisesRegex(ValueError,'differs'):model.prepare_repair(self.base/'bad2',source)
        self.assertFalse((self.base/'bad2').exists())

    def test_recovered_F_binding_cannot_be_changed_during_resume(self):
        source=self.failed_old();root=self.base/'fixed';model.prepare_repair(root,source)
        p=root/'recovered_functional/scene01.json';d=read(p);d['value']['scene_use']='changed';write(p,d)
        with self.assertRaisesRegex(ValueError,'provenance changed'):model.check(root)

    def test_recovered_structured_F_full_report_uses_real_renderer(self):
        source=self.failed_old();root=self.base/'fixed';model.prepare_repair(root,source)
        report=self.base/'gallery';result=reporting.generate_and_report(root,report,fixtures.Provider())
        self.assertEqual(result['exported'],1)
        self.assertEqual(read(report/'gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertTrue((report/'gallery/scene01/scm_explanation.html').exists())
        self.assertEqual(sha(root/'scenes/scene01/completion/world_01/G_full.json'),sha(report/'states/scene01/world_01/G_full.json'))


if __name__=='__main__':unittest.main()
