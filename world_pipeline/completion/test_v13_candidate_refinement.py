"""CPU contracts and actual-failure replay; fixture worlds are not quality evidence."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT, read, write, sha
from . import v13_candidate_refinement as fix
from .test_v13_category_contract import reply, MechanismProvider
from . import test_organized_local_world as fixtures

ACTUAL = ROOT/'qwen_edit_pano/outputs/v13_contract_fix_20261106_001'
LIVING = 'X7HyMhZNoso_2bb4931911e4412cb51f6437a82c5b6c'
BED = 'zsNo4HB9uLZ_ead481533f834704bd489d3d44b6a03a'


class ProposalProvider:
    def __init__(self): self.requests=[]
    def ask(self, image, prompt, path, **kwargs):
        stem=Path(path).stem
        if stem=='hypotheses':
            value=dict(hypotheses=[dict(description='Possible hidden storage.',functions=['storage'],assumptions=['Uncertain.'])])
        elif '_revision' in stem: value=reply()
        else:
            value=reply()
            for _,obj in fix.previous.objects(value): obj.pop('attachment',None)
        self.requests.append(dict(path=str(path),prompt=prompt,**kwargs))
        Path(path).write_text(json.dumps(value)); write(Path(path).with_suffix('.json'),value)
        return value


class RefinementTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source(); root=self.base/'run'
        fix.prepare(root,source,worlds=1,draws=4); fix.prior.local.phase(root,'prepare-scenes')
        comp=root/'scenes'/sid/'completion'
        return root,sid,comp,read(comp/'shared/case.json'),dict(id='z0',description='Storage.',functions=['storage'],assumptions=[])

    def test_closure_cannot_invent_values_strings_or_fix_internal_mismatch(self):
        value,suffix=fix.close_containers('{"objects":[{"key":"x"}]')
        self.assertEqual(value,dict(objects=[dict(key='x')]))
        self.assertEqual(suffix,'}')
        for raw in ('{"a":','{"a":"unfinished','{"a":[1,','{"a":[]]','{"a":1} garbage','[1'):
            with self.subTest(raw=raw),self.assertRaises(ValueError): fix.close_containers(raw)

    def test_actual_eos_reply_closes_without_content_change_and_still_fails_support(self):
        comp=ACTUAL/'scenes'/LIVING/'completion'; calls=comp/'proposals/qwen/calls'
        name='furniture_z0_belongings_installation'; original=calls/(name+'.txt')
        before=sha(original); path=self.base/'reply.txt'
        class Broken:
            def ask(self,image,prompt,path,**kwargs):
                path.write_text(original.read_text())
                write(path.with_suffix('.generation.json'),read(calls/(name+'.generation.json')))
                return json.loads(path.read_text())
        value=fix.ClosingJSONProvider(Broken()).ask(None,'',path)
        self.assertEqual(path.read_text(),original.read_text())
        self.assertEqual(read(path.with_suffix('.container_closure.json'))['appended_suffix'],'}')
        self.assertEqual(sha(original),before)
        raw=read(calls/'furniture_z0_belongings.json')
        case=read(comp/'shared/case.json'); h=read(comp/'proposals/qwen/hypotheses.json')[0]
        with self.assertRaisesRegex(ValueError,'incompatible_observed_support'):
            fix.previous.field_validator(raw,case,h)(value)

    def test_non_eos_failure_is_not_closed(self):
        path=self.base/'reply.txt'
        class Broken:
            def ask(self,image,prompt,path,**kwargs):
                path.write_text('{"a":[]')
                write(path.with_suffix('.generation.json'),dict(finish_reason='length',ended_with_eos=False))
                return json.loads(path.read_text())
        with self.assertRaises(json.JSONDecodeError): fix.ClosingJSONProvider(Broken()).ask(None,'',path)
        self.assertFalse(path.with_suffix('.json').exists())

    def test_actual_bedroom_rejections_remain_rejected_and_known_category_conflict_is_detected(self):
        comp=ACTUAL/'scenes'/BED/'completion'; case=read(comp/'shared/case.json')
        h=next(h for h in read(comp/'proposals/qwen/hypotheses.json') if h['id']=='z1')
        for name in ('furniture_z1_surrounding','furniture_z1_belongings'):
            raw=read(comp/'proposals/qwen/calls'/(name+'.json'))
            with self.assertRaises(ValueError): fix.parse(raw,case,h)
        value=reply(); obj=value['alternatives'][0]['groups'][0]['new_objects'][1]
        obj.update(variant='clothes',category_id=39)
        with self.assertRaisesRegex(ValueError,'concrete variant maps to clothes'): fix.parse(value,case,h)
        obj['category_id']=38
        self.assertTrue(fix.parse(value,case,h)[0])

    def test_valid_alternative_is_retained_while_invalid_draft_can_gain_hidden_host(self):
        _,_,comp,case,h=self.prepared(); raw=reply(); bad=deepcopy(raw['alternatives'][0])
        bad['groups'][0]['new_objects']=bad['groups'][0]['new_objects'][1:]
        raw['alternatives'].append(bad); before=deepcopy(raw)
        out=comp/'proposals/qwen'; (out/'calls').mkdir(parents=True)
        def ask(client,run,name,board,prompt,path,validator,budget):
            self.assertIn('_alternative_1_revision',name)
            self.assertIn('has NOT entered the candidate domain',prompt)
            return validator(reply())
        with patch.object(fix.prior.requests,'_ask',side_effect=ask) as request:
            values,failures=fix.finalize(raw,case,h,None,read(comp/'run.json'),None,'test',out)
        self.assertEqual(raw,before); self.assertEqual(request.call_count,1); self.assertFalse(failures)
        expected=fix.parse(reply(),case,h)[0][0]
        self.assertEqual(values,[expected,expected])
        audit=read(out/'calls/test.contract.json')['alternatives']
        self.assertFalse(audit[0]['revision_used']); self.assertTrue(audit[1]['revision_used'])
        self.assertEqual(len(audit[1]['draft']['alternatives'][0]['groups'][0]['new_objects']),1)
        self.assertEqual(len(audit[1]['normalized_reply']['alternatives'][0]['groups'][0]['new_objects']),2)

    def test_failed_revision_preserves_valid_alternative_and_reports_failure(self):
        _,_,comp,case,h=self.prepared(); raw=reply(); bad=deepcopy(raw['alternatives'][0])
        bad['groups'][0]['new_objects'][0].pop('attachment'); raw['alternatives'].append(bad)
        out=comp/'proposals/qwen'; (out/'calls').mkdir(parents=True)
        with patch.object(fix.prior.requests,'_ask',side_effect=RuntimeError('transport failure')) as call:
            values,failures=fix.finalize(raw,case,h,None,read(comp/'run.json'),None,'test',out)
        self.assertEqual(call.call_count,1); self.assertEqual(len(values),1)
        self.assertEqual(failures[0]['alternative'],1); self.assertIn('transport failure',failures[0]['error'])

    def test_report_does_not_conflate_world_exports_with_complete_proposals(self):
        root=self.base; (root/'report').mkdir(); (root/'report/index.html').write_text('<h1>Report</h1>')
        row=dict(exported=True,phase_statuses={p:'complete' for p in fix.prior.local.PHASES})
        row['phase_statuses']['propose']='partial'
        with patch.object(fix,'BASE_REPORT',return_value=dict(status='complete_needs_review',records=[row])):
            result=fix.report(root)
        self.assertTrue(result['world_exports_complete']); self.assertFalse(result['proposal_queries_complete'])
        self.assertEqual(result['status'],'partial_or_failed')

    def test_full_scm_geometry_all_views_and_source_binding(self):
        root,sid,comp,case,h=self.prepared(); proposer=ProposalProvider()
        with fix.runtime(),patch.object(fix.prior,'provider',return_value=proposer):
            self.assertEqual(fix.prior.propose(root)['status'],'complete')
        self.assertEqual(len(proposer.requests),5)
        with fix.runtime():
            fix.prior.local.phase(root,'pool')
            with patch.object(fix.prior.local.pipeline,'provider',return_value=MechanismProvider(all_present=True)):
                for phase in ('mechanisms','worlds'):
                    self.assertEqual(fix.prior.local.phase(root,phase)['status'],'complete')
            result=fix.report(root)
        self.assertTrue(result['world_exports_complete']); self.assertTrue(result['pipeline_phases_complete'])
        model=read(comp/'end_to_end/qwen/completion/causal_model.json')
        self.assertEqual(model['model_variant'],'organized_functional_program_scm_v13')
        semantic=read(comp/'end_to_end/qwen/completion/world_01/semantic_world.json')
        state=read(comp/'end_to_end/qwen/completion/world_01/G_full.json')
        observed=read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')['objects']
        self.assertEqual(state['objects'][:len(observed)],observed)
        new=state['objects'][len(observed):]
        self.assertEqual(len(new),len(semantic['objects']))
        self.assertTrue(all(o['category_id']['valid'] for o in new))
        self.assertEqual({o['attachment']['kind'] for o in semantic['objects']},{'floor','top'})
        views=root/'report'/sid/'world_01/views'
        for name in ('scene_3d.html','erp_overlay.png','overview.png','labels.json'):
            self.assertTrue((views/name).is_file())
        self.assertTrue(any('7:' in row['label'] for row in read(views/'labels.json')))
        with patch.object(fix,'sources',return_value={}):
            with self.assertRaisesRegex(ValueError,'source changed'): fix.check(root)
        with self.assertRaisesRegex(ValueError,'source changed'): fix.previous.check(root)


if __name__=='__main__': unittest.main()
