"""Actual v10 failure regressions and CPU-only checkpoint recovery."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ..common import ROOT, read, sha, write
from . import functional_pano_contracts_v10_1 as c
from . import functional_pano_world_v10_1 as model
from . import functional_pano_world_v10 as old
from . import functional_pano_reporting_v10_1 as reporting
from .functional_pano_recovery_v10_1 import prepare_repair
from . import test_functional_pano_v10 as f

ACTUAL = read(Path(__file__).parent/'testdata/functional_pano_v10_actual_failures.json')['records']


class ActualFailureTests(unittest.TestCase):
    def test_missing_observation_does_not_create_fake_anchor_or_self_dependency(self):
        row=next(r for r in ACTUAL if not r['observed']['objects'])
        with self.assertRaisesRegex(ValueError,"EXACTLY|Allowed group anchors"):
            c.proposal_answer(row['response'],row['observed'],row['functional'])
        schema=c.schema_for('joint_world_configuration',dict(B=dict(observed=[])))
        self.assertEqual(schema['properties']['groups']['items']['properties']['anchor_ref']['enum'],['camera'])

    def test_repeated_nouns_are_reported_with_all_rows_not_silently_merged(self):
        row=next(r for r in ACTUAL if 'candlestick' in r['error'])
        with self.assertRaises(ValueError) as raised:c.proposal_answer(row['response'],row['observed'],row['functional'])
        for noun in ('candlestick','book','pillow','door'):self.assertIn(noun,str(raised.exception))
        self.assertEqual(len(row['response']['objects']),15)

    def test_actual_group_ref_review_is_losslessly_supported(self):
        row=next(r for r in ACTUAL if 'group_ref' in r['error'])
        initial=c.proposal_answer(row['proposal'],row['observed'],row['functional'])
        final=c.apply_review(row['response'],initial,row['observed'],row['functional'])
        state,audit=c.compile_world(row['observed'],final,row['camera']['hfov'],row['camera']['image_size'])
        self.assertTrue(audit['observed_preserved']);self.assertEqual(len(final['objects']),4)
        self.assertEqual(final['objects'][3]['group_ref'],'grp_000')
        self.assertEqual(state['objects'][:len(row['observed']['objects'])],row['observed']['objects'])

    def test_actual_null_is_not_keep_delete_or_automatic_alias(self):
        row=next(r for r in ACTUAL if 'None' in r['error'])
        initial=c.proposal_answer(row['proposal'],row['observed'],row['functional']);before=deepcopy(initial)
        with self.assertRaisesRegex(ValueError,'aliases'):c.apply_review(row['response'],initial,row['observed'],row['functional'])
        self.assertEqual(initial,before)
        # This is an explicit, hand-authored operation test, NOT a runtime
        # interpretation of a natural-language reason or an automatic repair.
        explicit=deepcopy(row['response']);explicit['object_updates'].pop()
        explicit['aliases']=[dict(duplicate_id='hidden_001',canonical_id='obs_007',reason='explicit same trash-can instance')]
        final=c.apply_review(explicit,initial,row['observed'],row['functional'])
        state,audit=c.compile_world(row['observed'],final,row['camera']['hfov'],row['camera']['image_size'])
        self.assertEqual(len(final['objects']),3);self.assertTrue(audit['observed_preserved'])

    def test_real_group_changes_require_an_explicit_coordinate_interpretation(self):
        initial=c.proposal_answer(f.proposal(),f.fixture.observed(),f.functional())
        r=f.review();r['object_updates']=[dict(id='hidden_001',reason='new functional group',group_ref='grp_001')]
        with self.assertRaisesRegex(ValueError,'explicit placement'):c.apply_review(r,initial,f.fixture.observed(),f.functional())
        r['object_updates'][0]['placement']=dict(mode='group',offset_m=[1.,0.,0.])
        final=c.apply_review(r,initial,f.fixture.observed(),f.functional())
        self.assertEqual(final['objects'][1]['group_ref'],'grp_001')
        c.compile_world(f.fixture.observed(),final,90.,[64,48])


class RecordingProvider(f.Provider):
    """Synthetic output with the same provenance files as MatchedLocalJSON."""
    def ask(self,image,prompt,path,**kwargs):
        value=super().ask(image,prompt,path,**kwargs)
        data=old.provider.image_bytes(image) if image is not None else None
        write(Path(path).with_suffix('.request.json'),dict(prompt=prompt,seed=kwargs['seed'],max_tokens=kwargs['max_tokens'],
            model='CPU_FIXTURE_NO_MODEL',generation=old.GREEDY,text_only=image is None,
            canonical_image_sha256=hashlib.sha256(data).hexdigest() if data else None))
        write(Path(path).with_suffix('.json'),value)
        write(Path(path).with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
        return value


class ForbiddenProvider:
    def ask(self,*args,**kwargs):raise AssertionError('A fully recovered world must make no model calls')


class RecoveryTests(unittest.TestCase):
    source=f.fixture.PipelineTests.source
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='v10_1_CPU_');self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
    def prepared_old(self):
        source=self.source();root=self.base/'old';old.prepare(root,source);return root

    def test_completed_world_is_preserved_byte_for_byte_and_rendered(self):
        source=self.prepared_old();old.generate(source,RecordingProvider())
        before={str(p):sha(p) for p in source.rglob('*') if p.is_file()};root=self.base/'new'
        receipt=prepare_repair(root,source)
        self.assertEqual(receipt['completed_worlds_preserved'],1)
        result=reporting.generate_and_report(root,self.base/'report',ForbiddenProvider())
        self.assertEqual(result['exported'],1)
        for name in ('G_full.json','scm_trace.json','final_audit.json'):
            self.assertEqual(sha(source/'scenes/scene01/completion/world_01'/name),sha(root/'scenes/scene01/completion/world_01'/name))
        self.assertTrue(all(sha(p)==h for p,h in before.items()))

    def test_pending_review_reuses_verified_F_C_and_calls_only_review(self):
        source=self.prepared_old();old.generate(source,RecordingProvider(fail='compiled_world_review'))
        root=self.base/'new';receipt=prepare_repair(root,source)
        self.assertEqual(receipt['recovered_F'],1);self.assertEqual(receipt['recovered_C'],1)
        backend=f.Provider();result=model.generate(root,backend)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(backend.calls,['compiled_world_review'])

    def test_complete_old_group_ref_review_revalidates_without_a_model(self):
        source=self.prepared_old();review=f.review()
        review['object_updates']=[dict(id='hidden_002',reason='same primary group',group_ref='grp_000')]
        failed=old.generate(source,RecordingProvider(reviewed=review));self.assertFalse(failed['records'][0]['world_exported'])
        root=self.base/'new';receipt=prepare_repair(root,source)
        self.assertEqual(receipt['revalidated_review'],1)
        result=model.generate(root,ForbiddenProvider());self.assertTrue(result['records'][0]['world_exported'],result)

    def test_recovered_null_review_uses_an_explicit_text_only_edit(self):
        source=self.prepared_old();proposal=f.proposal();proposal['objects'][2]=deepcopy(proposal['objects'][1])
        proposal['objects'][2]['key']='book_copy'
        review=f.review();review['object_updates']=[dict(id='hidden_002',reason='same book repeated',placement=None)]
        old.generate(source,RecordingProvider(initial=proposal,reviewed=review))
        root=self.base/'new';receipt=prepare_repair(root,source)
        self.assertEqual(receipt['pending_protocol_review'],1)
        class Editor:
            calls=0
            def ask(editor,image,prompt,path,**kwargs):
                editor.calls+=1;self.assertIsNone(image);self.assertTrue(prompt.startswith('TASK: Correct'))
                self.assertIn('copying the invalid draft unchanged',prompt)
                payload=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
                self.assertIsNone(payload['REPAIR_CONTEXT']['previous_response']['object_updates'][0]['placement'])
                result=f.review();result['aliases']=[dict(duplicate_id='hidden_002',canonical_id='hidden_001',reason='same physical book')]
                return result
        backend=Editor();result=model.generate(root,backend)
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertEqual(backend.calls,1)
        self.assertEqual(result['records'][0]['new'],2)

    def test_tampered_accepted_checkpoint_is_not_recovered(self):
        source=self.prepared_old();old.generate(source,RecordingProvider(fail='compiled_world_review'))
        path=source/'scenes/scene01/completion/calls/functional_organization.accepted.json';v=read(path)
        v['value']['scene_use']='edited without provenance';write(path,v)
        root=self.base/'new'
        with self.assertRaisesRegex(ValueError,'provenance'):prepare_repair(root,source)
        self.assertFalse(root.exists())

    def test_missing_C_reuses_F_and_executes_only_configuration_then_review(self):
        source=self.prepared_old();bad=f.proposal();bad['objects'][2]['key']='book'
        old.generate(source,RecordingProvider(initial=bad))
        root=self.base/'new';receipt=prepare_repair(root,source)
        self.assertEqual(receipt['recovered_F'],1);self.assertEqual(receipt['pending_configuration'],1)
        backend=f.Provider();result=model.generate(root,backend)
        self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(backend.calls,['joint_world_configuration','compiled_world_review'])

    def test_a_normal_rejection_switches_to_a_text_edit_and_keeps_distinct_instances(self):
        observed=f.fixture.observed();context=dict(observed=[dict(id='obs_000')])
        inputs=dict(B=context,F=f.functional(),DATASET_OBJECT_CLASSES={})
        bad=f.proposal();bad['objects'][2]['key']='book'
        test=self
        class Editor:
            calls=0
            def ask(editor,image,prompt,path,**kwargs):
                editor.calls+=1
                if editor.calls==1:
                    test.assertIsNotNone(image);return deepcopy(bad)
                test.assertIsNone(image);test.assertTrue(prompt.startswith('TASK: Correct'))
                payload=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
                test.assertIn('Repeated',payload['REPAIR_CONTEXT']['error'])
                test.assertEqual(payload['REPAIR_CONTEXT']['previous_response'],bad)
                return f.proposal()
        from PIL import Image
        backend=Editor();ask=model.Questions(backend,self.base/'calls_test',3407)
        result=ask('joint_world_configuration',model.CONFIGURATION_PROMPT,inputs,
            lambda v:c.proposal_answer(v,observed,f.functional()),12288,Image.new('RGB',(32,32)))
        self.assertEqual(backend.calls,2);self.assertEqual(len(result['objects']),3)


if __name__=='__main__':unittest.main()
