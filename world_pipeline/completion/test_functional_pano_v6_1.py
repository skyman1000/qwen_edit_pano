"""CPU decoding integration and exact field errors; no Qwen inference."""
from copy import deepcopy
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image

from ..common import ROOT, read, write
from . import functional_pano_world_v6 as base
from . import functional_pano_world_v6_1 as model
from . import functional_pano_runtime_v6_1 as runtime
from . import functional_pano_reporting_v1 as reporting
from . import test_functional_pano_v6 as fixture


class ContractTests(unittest.TestCase):
    def test_null_class_and_front_report_the_actual_field(self):
        observed = fixture.graph_fixtures.observed()
        bad = fixture.fixtures.proposal()
        bad['objects'][0]['category_id'] = None
        bad['objects'][1]['view_side'] = 'front'
        schema = runtime.schema_for('joint_world_configuration', observed)
        with self.assertRaises(ValueError) as caught:
            runtime.validate_wire(bad, schema)
        self.assertIn('$.objects[0].category_id', str(caught.exception))
        self.assertIn('$.objects[1].view_side', str(caught.exception))
        self.assertIsNone(bad['objects'][0]['category_id'])
        self.assertEqual(bad['objects'][1]['view_side'], 'front')

    def test_no_inventory_or_same_class_count_gate_is_added(self):
        observed = fixture.graph_fixtures.observed(True)
        raw = fixture.fixtures.proposal()
        raw['objects'] = [deepcopy(raw['objects'][0]) for _ in range(15)]
        for i,o in enumerate(raw['objects']):
            o['key'] = 'chair_or_table_'+str(i)
        runtime.validate_wire(raw, runtime.schema_for('joint_world_configuration', observed))
        parsed = base.c.proposal_answer(raw, observed)
        self.assertEqual(len(parsed['objects']), 15)


class BackendTests(unittest.TestCase):
    def test_real_backend_wires_sampling_and_generated_only_presence_once(self):
        import torch
        test = self

        class Batch(dict):
            def to(self, device):return self
            @property
            def input_ids(self):return self['input_ids']

        class Processor:
            def apply_chat_template(self, *args, **kwargs):return 'prompt'
            def __call__(self, **kwargs):return Batch(input_ids=torch.tensor([[1,2,3]]))
            def batch_decode(self, tokens, **kwargs):return ['{"ok": true}']

        class Model:
            device = 'cpu'
            generation_config = SimpleNamespace(eos_token_id=[5])
            def generate(self, **kwargs):
                test.assertEqual(kwargs['do_sample'], True)
                test.assertEqual(kwargs['num_return_sequences'], 1)
                test.assertEqual(kwargs['top_k'], 20)
                test.assertEqual(kwargs['top_p'], .8)
                test.assertEqual(kwargs['temperature'], .7)
                scores = kwargs['logits_processor'](torch.tensor([[1,2,3,4,4]]), torch.zeros((1,8)))
                test.assertEqual(float(scores[0,4]), -1.5)
                test.assertEqual(float(scores[0,1]), 0.)
                test.assertEqual(float(scores[0,3]), 0.)
                return torch.tensor([[1,2,3,4,5]])

        engine = SimpleNamespace(torch=torch, model=Model(), processor=Processor())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'response.txt'
            backend = runtime.LocalJSON('CPU_STUB_NOT_A_QWEN_MODEL', engine=engine)
            self.assertEqual(backend.ask(None, 'test', path), dict(ok=True))
            self.assertEqual(read(path.with_suffix('.request.json'))['generation'], runtime.DECODING)
            self.assertEqual(read(path.with_suffix('.generation.json'))['finish_reason'], 'eos')


class PipelineTests(unittest.TestCase):
    source = fixture.PipelineTests.source
    setUp = fixture.PipelineTests.setUp

    def test_corrected_field_preserves_instances_and_v6_geometry(self):
        observed = fixture.graph_fixtures.observed(True)
        out = self.base/'answers';out.mkdir()
        raw = fixture.fixtures.proposal()
        bad = deepcopy(raw);bad['objects'][0]['category_id'] = None
        calls=[]
        class Client:
            def ask(self, image, prompt, path, **kwargs):
                calls.append(Path(path).stem)
                if Path(path).stem.endswith('_corrected'):
                    assert '$.objects[0].category_id' in prompt and 'invalid_response' in prompt
                    return deepcopy(raw)
                return deepcopy(bad)
        questions = runtime.Questions(Client(),out,3407,observed)
        answer = questions('joint_world_configuration',base.CONFIGURATION_PROMPT,dict(F={},B={}),
            lambda v:base.c.proposal_answer(v,observed),8192,Image.new('RGB',(64,48)))
        self.assertEqual(answer,base.c.proposal_answer(raw,observed))
        self.assertEqual(len(answer['objects']),len(raw['objects']))
        self.assertEqual(calls,['joint_world_configuration','joint_world_configuration_corrected'])

    def test_length_failure_never_salvages_a_prefix_or_exports_empty(self):
        observed = fixture.graph_fixtures.observed(True)
        out = self.base/'answers';out.mkdir()
        class Length:
            def ask(self,image,prompt,path,**kwargs):
                path.write_text('{"objects":[')
                write(path.with_suffix('.generation.json'),dict(finish_reason='length'))
                raise ValueError('Unfinished local response reached token limit; original text preserved')
        questions=runtime.Questions(Length(),out,3407,observed)
        with self.assertRaisesRegex(ValueError,'token limit'):
            questions('joint_world_configuration',base.CONFIGURATION_PROMPT,dict(F={},B={}),
                      lambda v:base.c.proposal_answer(v,observed),8192)
        self.assertFalse((out/'calls/joint_world_configuration.accepted.json').exists())
        self.assertEqual(len(list(out.rglob('*.txt'))),1)

    def test_empty_O_new_runtime_executes_three_v6_mechanisms_and_renders(self):
        root=self.base/'run'
        base.prepare(root,self.source(True))
        provider=fixture.Provider(empty_observed=True)
        result=model.execute(root/'scenes/scene01',provider)
        self.assertTrue(result['world_exported'])
        self.assertEqual(result['observed'],0)
        self.assertEqual(result['new'],4)
        self.assertEqual(provider.calls,['functional_organization','joint_world_configuration','surrounding_content_review'])
        gallery=reporting.report_saved(root,self.base/'report')
        self.assertEqual(gallery['exported'],1)
        self.assertEqual(read(self.base/'report/gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertIs(model.c,base.c)

    def test_batch_recovery_inherits_worlds_reuses_F_and_resumes_all_groups(self):
        source=self.source(True)
        old=self.base/'original';old.mkdir()
        for i,name in enumerate(model.GROUPS):
            root=old/name;base.prepare(root,source)
            fail=(None,'joint_world_configuration','surrounding_content_review')[i]
            base.generate(root,fixture.Provider(empty_observed=True,fail=fail))
        inherited=base.saved_summary(old/model.GROUPS[0]/'scenes/scene01')
        new=self.base/'recovered'
        prepared=model.repair_batch(new,old)
        self.assertEqual(sum(r['inherited'] for r in prepared['records']),1)
        self.assertEqual(sum(r['reused_F'] for r in prepared['records']),2)
        self.assertEqual(sum(r['pending'] for r in prepared['records']),2)
        backend=fixture.Provider(empty_observed=True)
        result=model.generate_batch(new,backend)
        self.assertEqual(result['status'],'complete_needs_review')
        self.assertEqual(backend.calls,['joint_world_configuration','surrounding_content_review']*2)
        self.assertEqual(base.saved_summary(new/model.GROUPS[0]/'scenes/scene01'),inherited)
        model.generate_batch(new,backend)
        self.assertEqual(len(backend.calls),4)


if __name__=='__main__':
    unittest.main()
