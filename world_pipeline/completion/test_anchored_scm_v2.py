"""CPU-only regressions for the actual v1 role leak and v2 root recovery."""
from copy import deepcopy
import hashlib
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT, read, sha, write
from . import anchored_scm_contracts_v1 as c1
from . import anchored_scm_contracts_v2 as c
from . import anchored_scm_world_v1 as v1
from . import anchored_scm_world_v2 as model
from . import test_anchored_scm_v1 as fixtures

MockProvider = fixtures.MockProvider
functional, layout, observed = fixtures.functional, fixtures.layout, fixtures.observed


FAILURE = Path(__file__).parent/'testdata/anchored_scm_v1_role_leak.json'


class RecordingV1Provider(MockProvider):
    """Emulate the real provider's provenance files without a model."""
    def ask(self, image, prompt, path, **kwargs):
        value = super().ask(image, prompt, path, **kwargs)
        data = v1.provider.image_bytes(image) if image is not None else None
        settings = dict(prompt=prompt, seed=kwargs['seed'], max_tokens=kwargs['max_tokens'],
            model='CPU_FIXTURE_NO_MODEL', generation=v1.GREEDY, text_only=image is None,
            canonical_image_sha256=hashlib.sha256(data).hexdigest() if data else None)
        path = Path(path)
        write(path.with_suffix('.request.json'),settings)
        write(path.with_suffix('.json'),value)
        write(path.with_suffix('.generation.json'),dict(finish_reason='eos',ended_with_eos=True))
        return value


class V2Provider(MockProvider):
    def ask(self, image, prompt, path, **kwargs):
        stage = Path(path).stem
        if stage.startswith('V_assess_'):
            self.calls.append((stage,image is not None,kwargs))
            return dict(existing_ids=[],existing_reason=None,
                        additional_need='a distinct hidden instance for this role',unmet_reason=None)
        if stage == 'V_inventory_g00':
            self.calls.append((stage,image is not None,kwargs))
            return dict(group_id='reading',objects=[
                dict(key='table',name='table',distinct_reason='hidden surface',offers_top=True,role_ids=['surface']),
                dict(key='book',name='book',distinct_reason='unseen book',offers_top=False,role_ids=['reading_material'])])
        return super().ask(image,prompt,path,**kwargs)


class RealFailureTests(unittest.TestCase):
    def test_both_real_responses_leak_foreign_roles_and_are_complete_not_truncated(self):
        data = read(FAILURE); group = data['functional']['groups'][0]
        self.assertEqual([r['id'] for r in group['roles']],['r0'])
        for key,finish in (('first','generation'),('repair','repair_generation')):
            self.assertEqual(data[finish]['finish_reason'],'eos')
            self.assertLess(data[finish]['generated_tokens'],data[finish]['max_tokens'])
            with self.assertRaisesRegex(ValueError,'Bind each exact role once'):
                c1.inventory_answer(data[key],group,observed(),[])
            with self.assertRaises(ValueError):
                # v2 never "repairs" the rejected world by filtering away rows.
                c.group_inventory_answer(data[key],group,{},set())

    def test_scoped_protocol_never_sends_other_groups_roles_and_builds_bindings_once(self):
        f = read(FAILURE)['functional']; calls=[]
        def ask(stage,instruction,inputs,validator,budget):
            calls.append((stage,deepcopy(inputs)))
            group=inputs['F_scope']['group']
            local={r['id'] for r in group['roles']}
            self.assertNotIn('F',inputs)
            if group['id']=='g0':
                self.assertEqual(local,{'r0'})
            else:
                self.assertEqual(local,{'r1','r2'})
            if stage.startswith('V_assess_'):
                return validator(dict(existing_ids=['obs_000'],existing_reason='fixture role already met',
                                      additional_need=None,unmet_reason=None))
            self.fail('No new need: no inventory or size or identity model call is warranted')
        result,audit=model.mechanism_v(f,observed(),{},ask)
        self.assertEqual(len(calls),3); self.assertEqual(result['objects'],[])
        self.assertEqual([[r['role_id'] for r in g['fulfillments']] for g in result['groups']],[['r0'],['r1','r2']])
        self.assertEqual(audit['fulfillment_rows_owned_by'],'program_not_model')


class ContractTests(unittest.TestCase):
    def test_assessment_has_no_generated_role_id_and_no_unknown_existing_identity(self):
        valid=dict(existing_ids=['obs_000'],existing_reason='already serves role',additional_need=None,unmet_reason=None)
        c.role_assessment_answer(valid,{'obs_000'})
        for bad in (dict(valid,role_id='other_role'),dict(valid,existing_ids=['invented_id']),
                    dict(valid,unmet_reason='contradiction')):
            with self.assertRaises(ValueError):c.role_assessment_answer(bad,{'obs_000'})

    def test_complementary_need_is_allowed_even_if_observed_instance_serves_role(self):
        a=dict(existing_ids=['obs_000'],existing_reason='existing surface',additional_need='distinct complementary surface',unmet_reason=None)
        c.role_assessment_answer(a,{'obs_000'})

    def test_foreign_role_reports_allowed_ids_not_silent_remapping(self):
        group=functional()['groups'][0]
        assessment={'surface':dict(additional_need='surface'), 'reading_material':dict(additional_need=None)}
        proposal=dict(group_id='reading',objects=[dict(key='n0',name='table',distinct_reason='distinct',offers_top=True,
                                                      role_ids=['foreign_role'])])
        with self.assertRaisesRegex(ValueError,'allowed CURRENT_GROUP.*surface'):
            c.group_inventory_answer(proposal,group,assessment,set())

    def test_program_binding_can_share_one_instance_between_roles_without_duplicate_rows(self):
        group=functional()['groups'][0]
        assessments={r['id']:dict(existing_ids=[],additional_need='needed',unmet_reason=None) for r in group['roles']}
        proposal=dict(group_id='reading',objects=[dict(key='one',role_ids=['surface','reading_material'])])
        binding=c.bind_group(group,assessments,proposal,dict(one='new_g00_000'))
        self.assertEqual(len(binding['fulfillments']),2)
        self.assertEqual([r['instance_ids'] for r in binding['fulfillments']],[['new_g00_000'],['new_g00_000']])

    def test_uninstantiated_need_stays_unmet_without_forcing_objects(self):
        group=functional()['groups'][0]
        assessments={r['id']:dict(existing_ids=[],additional_need='hypothesized need',unmet_reason=None) for r in group['roles']}
        binding=c.bind_group(group,assessments,dict(objects=[]),{})
        self.assertTrue(all(not r['instance_ids'] and r['unmet_reason'] for r in binding['fulfillments']))


class PipelineTests(unittest.TestCase):
    source=fixtures.PipelineTests.source

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='anchored_scm_v2_CPU_')
        self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)

    def prepared(self):
        source=self.source();root=self.base/'run';model.prepare(root,source)
        return root,source

    def old_failed_run(self):
        source=self.source();old=self.base/'old';v1.prepare(old,source)
        result=v1.generate(old,RecordingV1Provider(fail_stage='V_group_0'))
        self.assertEqual(result['records'][0]['status'],'failed')
        return old

    def test_complete_world_geometry_and_resume(self):
        root,_=self.prepared();client=V2Provider();r=model.generate(root,client)['records'][0]
        self.assertTrue(r['world_exported'],r)
        count=len(client.calls);model.generate(root,client);self.assertEqual(len(client.calls),count)
        trace=read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['mechanism_audits']['V']['fulfillment_rows_owned_by'],'program_not_model')
        self.assertTrue(all(c['passed'] for c in trace['values']['X']['audit']['relation_checks']))

    def test_resume_size_failure_preserves_role_assessments_and_joint_inventory(self):
        root,_=self.prepared();model.generate(root,V2Provider(fail_stage='V_size_new_g00_001'))
        client=V2Provider();r=model.generate(root,client)['records'][0]
        self.assertTrue(r['world_exported'])
        self.assertEqual([n for n,_,_ in client.calls],['V_size_new_g00_001','R_group_0'])

    def test_recovery_preserves_E_F_observed_bytes_and_does_not_repeat_root_inference(self):
        old=self.old_failed_run();before={str(p):sha(p) for p in old.rglob('*') if p.is_file()}
        root=self.base/'recovered';result=model.prepare_recovery(root,old)
        self.assertEqual(result['recovered_abductions'],1)
        client=V2Provider();r=model.generate(root,client)['records'][0]
        self.assertTrue(r['world_exported'],r)
        self.assertFalse(any(n in ('visual_evidence','abduct_F') for n,_,_ in client.calls))
        factual=read(old/'scenes/scene01/completion/mechanisms_checkpoint.json')['values']
        trace=read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        for name in ('E','F'):self.assertEqual(trace['values'][name],factual[name])
        self.assertTrue(all(sha(p)==h for p,h in before.items()))
        self.assertEqual(sha(root/'scenes/scene01/observation/qwen/observer3d/G_obs.json'),
                         sha(old/'scenes/scene01/observation/qwen/observer3d/G_obs.json'))

    def test_recovery_rejects_truncated_accepted_root_before_output_creation(self):
        old=self.old_failed_run()
        path=old/'scenes/scene01/completion/calls/abduct_F.generation.json'
        write(path,dict(finish_reason='length',ended_with_eos=False))
        root=self.base/'recovered'
        with self.assertRaisesRegex(ValueError,'complete EOS'):model.prepare_recovery(root,old)
        self.assertFalse(root.exists())

    def test_recovery_rejects_modified_root_value_and_source_image(self):
        old=self.old_failed_run()
        path=old/'scenes/scene01/completion/calls/abduct_F.accepted.json'
        original=path.read_bytes();value=read(path);value['value']['scene_use']='tampered';write(path,value)
        with self.assertRaisesRegex(ValueError,'value changed'):model.prepare_recovery(self.base/'bad',old)
        path.write_bytes(original)
        path=old/'scenes/scene01/observation/input.png';path.write_bytes(path.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'observation changed'):model.prepare_recovery(self.base/'bad2',old)

    def test_new_files_do_not_invalidate_frozen_content_but_existing_file_changes_do(self):
        root,_=self.prepared()
        with patch.object(model,'sources',side_effect=AssertionError('No directory-set comparison')):
            model.check(root)
        path=root/'scenes/scene01/observation/input.png';path.write_bytes(path.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'observation changed'):model.check(root)

    def test_do_R_keeps_revised_V_and_needs_no_model_initialization(self):
        root,_=self.prepared();model.generate(root,V2Provider())
        operation=self.base/'do.json';write(operation,dict(node='R',value=layout([])))
        dest=self.base/'do_R';model.prepare_intervention(dest,root,'scene01',operation)
        with patch.object(model,'GreedyLocalJSON',side_effect=AssertionError('must not load')):
            result=model.generate(dest)
        self.assertTrue(result['records'][0]['world_exported'])

    def test_revised_world_renders_with_original_renderer_and_explanation(self):
        root,_=self.prepared();model.generate(root,V2Provider());model.report(root)
        self.assertTrue((root/'gallery/scene01/scm_explanation.html').exists())
        self.assertEqual(read(root/'gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])


# Re-run all actual XYZ, footprint, yaw, overlap-rollback and invariant tests
# against the unchanged geometry implementation reused by v2.
class SharedGeometryTests(fixtures.GeometryTests):
    pass


if __name__=='__main__':
    unittest.main()
