"""CPU regression of real v5 key rejection, zero gaps and scoped references."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ..common import ROOT, read, sha, write
from . import functional_pano_contracts_v6 as c
from . import functional_pano_world_v6 as model
from . import functional_pano_world_v5 as previous
from . import test_functional_pano_v5 as fixtures
from . import test_anchored_scm_v1 as graph_fixtures

FAILURE=Path(__file__).parent/'testdata/functional_pano_v5_key_failure.json'


def coverage():
    value=fixtures.coverage()
    for row in value['additional_objects']: row['support_ref']='hidden_000'
    return value


class Provider(fixtures.Provider):
    def ask(self,image,prompt,path,**kwargs):
        if Path(path).stem=='surrounding_content_review':
            inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
            assert all('key' not in obj and obj['id'].startswith('hidden_') for obj in inputs['SELECTED_NEW_INSTANCES'])
            self.calls.append(Path(path).stem)
            if self.fail=='surrounding_content_review':raise RuntimeError('synthetic failure')
            return deepcopy(self.review if self.review is not None else coverage())
        return super().ask(image,prompt,path,**kwargs)


class RecordingV5Provider(fixtures.Provider):
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem; base=stage.removesuffix('_repair')
        value=super().ask(image,prompt,Path(path).with_name(base+'.txt'),**kwargs)
        data=previous.provider.image_bytes(image) if image is not None else None
        write(Path(path).with_suffix('.request.json'),dict(prompt=prompt,seed=kwargs['seed'],max_tokens=kwargs['max_tokens'],
            model='CPU_FIXTURE_NO_MODEL',generation=previous.GREEDY,text_only=image is None,
            canonical_image_sha256=hashlib.sha256(data).hexdigest() if data else None))
        write(Path(path).with_suffix('.json'),value)
        write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
        return value


class ContractTests(unittest.TestCase):
    def test_both_actual_complete_v5_responses_revalidate_without_deleting_any_record(self):
        data=read(FAILURE)
        self.assertTrue(all(r['finish_reason']=='eos' for r in data['generation'].values()))
        for attempt in ('first','repair'):
            initial=c.proposal_answer(data[attempt],data['observed'])
            self.assertEqual(len(initial['objects']),6)
            self.assertEqual([o['id'] for o in initial['objects']],[f'hidden_{i:03d}' for i in range(6)])
            self.assertEqual([o['key'] for o in initial['objects']],[o['key'] for o in data[attempt]['objects']])
            self.assertTrue(all(o['clearance_m']==0 for o in initial['objects']))
            config=c.configuration(initial['objects'],dict(additional_objects=[],aliases=[],coverage_notes='CPU protocol fixture'),data['observed'])
            state,audit=c.compile_world(data['observed'],config,90,[1024,1024])
            self.assertEqual(len(state['objects']),14)
            self.assertEqual(state['objects'][:8],data['observed']['objects'])
            self.assertEqual(audit['objects_removed_by_geometry'],[])
            self.assertTrue(all(v==dict(requested_m=0.,effective_m=1e-4) for v in audit['clearance_compilation'].values()))

    def test_new_prefix_keys_and_forward_refs_are_alpha_renamed_together(self):
        p=fixtures.proposal();p['objects'][0]['key']='new_001';p['objects'][1].update(key='new_002',facing_ref='new_001')
        initial=c.proposal_answer(p,graph_fixtures.observed())
        self.assertEqual(initial['objects'][1]['facing_ref'],'hidden_000')
        self.assertEqual(initial['objects'][0]['id'],'hidden_000')

    def test_raw_key_equal_to_another_fresh_program_ID_is_resolved_only_once(self):
        p=fixtures.proposal();p['objects'][0]['key']='hidden_001';p['objects'][1]['facing_ref']='hidden_001'
        initial=c.proposal_answer(p,graph_fixtures.observed())['objects']
        config=c.configuration(initial,dict(additional_objects=[],aliases=[],coverage_notes='one interpretation'),graph_fixtures.observed())
        self.assertEqual(config['objects'][1]['facing_ref'],'hidden_000')

    def test_repeated_raw_key_across_responses_does_not_retarget_prior_refs(self):
        p=fixtures.proposal();p['objects'][0].update(key='new_001',facing_ref='new_002');p['objects'][1]['key']='new_002'
        observed=graph_fixtures.observed();initial=c.proposal_answer(p,observed)['objects']
        review=c.review_answer(dict(coverage_notes='one added belonging',aliases=[],additional_objects=[
            fixtures.item('new_002',39,description='book',support_ref='hidden_000',size_m=[.3,.06,.2])]),initial,observed)
        config=c.configuration(initial,review,observed)
        self.assertEqual(config['objects'][0]['facing_ref'],'hidden_001')
        self.assertEqual(config['objects'][2]['support_ref'],'hidden_000')

    def test_actual_identity_collisions_duplicate_keys_and_negative_gaps_remain_errors(self):
        for change in (dict(key='obs_000'),dict(clearance_m=-.1),dict(category_id=1)):
            p=fixtures.proposal();p['objects'][0].update(change)
            with self.assertRaises(ValueError):c.proposal_answer(p,graph_fixtures.observed())
        p=fixtures.proposal();p['objects'][1]['key']=p['objects'][0]['key']
        with self.assertRaises(ValueError):c.proposal_answer(p,graph_fixtures.observed())

    def test_aliases_redirect_canonical_supports_without_merging_equal_categories(self):
        observed=graph_fixtures.observed();initial=c.proposal_answer(fixtures.proposal(),observed)['objects']
        review=c.review_answer(coverage(),initial,observed)
        config=c.configuration(initial,review,observed);self.assertEqual(len(config['objects']),4)
        review['aliases']=[dict(duplicate_id='hidden_001',canonical_id='hidden_000',reason='fixture same identity')]
        config=c.configuration(initial,review,observed);self.assertEqual(len(config['objects']),3)
        self.assertEqual(config['objects'][1]['support_ref'],'hidden_000')


class PipelineTests(unittest.TestCase):
    source=graph_fixtures.PipelineTests.source
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='functional_pano_v6_CPU_')
        self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
    def prepared(self):
        source=self.source();root=self.base/'run';model.prepare(root,source);return root,source
    def old_failed(self):
        source=self.source();old=self.base/'old';previous.prepare(old,source)
        p=fixtures.proposal()
        for i,row in enumerate(p['objects']):row.update(key=f'new_{i+1:03d}',clearance_m=0.)
        result=previous.generate(old,RecordingV5Provider(initial=p))['records'][0]
        self.assertEqual(result['status'],'failed');return old

    def test_end_to_end_three_calls_support_and_orange_visualization(self):
        root,source=self.prepared();client=Provider();record=model.generate(root,client)['records'][0]
        self.assertTrue(record['world_exported'],record);self.assertEqual(record['new'],4)
        self.assertEqual(client.calls,['functional_organization','joint_world_configuration','surrounding_content_review'])
        world=root/'scenes/scene01/completion/world_01';state=read(world/'G_full.json')
        self.assertEqual(state['objects'][:1],read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')['objects'])
        model.report(root);labels=read(root/'gallery/scene01/labels.json')
        self.assertEqual(sum(not r['visible'] and r['color']=='#e88c13' for r in labels),4)
        count=len(client.calls);model.generate(root,client);self.assertEqual(len(client.calls),count)

    def test_recover_complete_rejected_plan_and_run_only_pending_coverage(self):
        old=self.old_failed();before={str(p):sha(p) for p in old.rglob('*') if p.is_file()}
        root=self.base/'repaired';model.prepare_repair(root,old)
        client=Provider();record=model.generate(root,client)['records'][0]
        self.assertTrue(record['world_exported'],record);self.assertEqual(client.calls,['surrounding_content_review'])
        self.assertTrue(all(sha(p)==v for p,v in before.items()))
        trace=read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['initial_origin'],'revalidated_complete_v5_response')
        self.assertEqual(len(trace['initial_configuration']['objects']),2)

    def test_resume_failed_pending_review_reuses_recovered_plan(self):
        old=self.old_failed();root=self.base/'repaired';model.prepare_repair(root,old)
        self.assertEqual(model.generate(root,Provider(fail='surrounding_content_review'))['records'][0]['status'],'failed')
        client=Provider();record=model.generate(root,client)['records'][0]
        self.assertTrue(record['world_exported']);self.assertEqual(client.calls,['surrounding_content_review'])

    def test_recovery_rejects_truncated_or_modified_prior_inputs_before_output_creation(self):
        old=self.old_failed();p=old/'scenes/scene01/completion/calls/joint_world_configuration.generation.json'
        original=p.read_bytes();write(p,dict(finish_reason='length',ended_with_eos=False))
        with self.assertRaisesRegex(ValueError,'complete EOS'):model.prepare_repair(self.base/'bad',old)
        self.assertFalse((self.base/'bad').exists());p.write_bytes(original)
        p=old/'scenes/scene01/completion/calls/joint_world_configuration.request.json';r=read(p);r['prompt']='changed';write(p,r)
        with self.assertRaisesRegex(ValueError,'bound v5'):model.prepare_repair(self.base/'bad2',old)
        self.assertFalse((self.base/'bad2').exists())

    def test_empty_proposal_still_gets_one_content_pass_without_a_quota(self):
        root,_=self.prepared();client=Provider(initial=dict(world_reason='one hypothesis',objects=[]),
            review=dict(coverage_notes='surroundings considered',additional_objects=[],aliases=[]))
        record=model.generate(root,client)['records'][0]
        self.assertTrue(record['world_exported'],record);self.assertEqual(record['new'],0);self.assertEqual(len(client.calls),3)


if __name__=='__main__':unittest.main()
