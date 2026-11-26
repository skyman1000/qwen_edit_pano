"""CPU regression of actual scope failures, categorical labels and checkpoint repair."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from PIL import Image

from ..common import read,sha,write
from . import functional_pano_contracts_v6_3_1 as c
from . import functional_pano_world_v6_3_1 as model
from . import functional_pano_io_v6_3_1 as io
from . import functional_pano_runtime_v6_3_1 as runtime
from . import functional_pano_runtime_v6_3 as old_runtime
from . import functional_pano_io_v6_3 as old_io
from . import functional_pano_world_v6_3 as old_world
from . import functional_pano_reporting_v6_3_1 as reports
from . import test_functional_pano_v6_3 as old_tests
from .test_functional_pano_v5 import functional
from .assembly_taxonomy import vocabulary


def to_wire(value):
    result=deepcopy(value);result['new_objects']=result.pop('objects')
    for o in result['new_objects']:o['category']=vocabulary()['categories'][str(o.pop('category_id'))]
    return result


def proposal(empty=False):return to_wire(old_tests.proposal(empty))


class Provider:
    def __init__(self,fail_review=False):self.calls=[];self.payloads=[];self.fail_review=fail_review
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1])
        self.calls.append(stage);self.payloads.append(inputs)
        if stage=='functional_organization':return functional(not inputs['B']['observed'])
        assert inputs['RETURN_TASK'].startswith('Predict inferred new_objects only')
        assert not set(inputs['ALLOWED_NEW_CATEGORIES'])&set(c.EXCLUDED.values())
        assert all('category_id' not in o for o in inputs['B']['observed'])
        if stage=='joint_world_configuration':return proposal(not inputs['B']['observed'])
        if stage=='compiled_world_review':
            if self.fail_review:raise RuntimeError('controlled interrupted review')
            world=inputs['WORLD'];assert all(not o['id'].startswith('obs_') for o in world['inferred_actual_objects'])
            return dict(deepcopy(world['configuration']),aliases=[])
        raise AssertionError(stage)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.obs=old_tests.fixtures.graph_fixtures.observed();self.f=functional()

    def test_label_to_pinned_id_and_geometry_are_identical(self):
        initial=c.proposal(proposal(),self.obs,self.f)
        old=c.original.proposal(old_tests.proposal(),self.obs,self.f)
        self.assertEqual(initial,old)
        self.assertIs(c.compile_world,c.original.compile_world)
        wire=c.snapshot(initial);self.assertNotIn('objects',wire)
        self.assertEqual([o['category'] for o in wire['new_objects']],['table','lighting','plant'])
        final=c.review(dict(wire,aliases=[]),initial,self.obs,self.f)
        self.assertEqual([o['id'] for o in final['objects']],['hidden_000','hidden_001','hidden_002'])

    def test_real_cycle_identifies_both_objects_without_guessing_coordinates(self):
        rows=read(Path(__file__).parent/'testdata/functional_pano_v6_3_failures.json')
        row=next(r for r in rows if 'Cyclic' in r['error']);raw=to_wire(row['rejected']);before=deepcopy(raw)
        with self.assertRaises(ValueError) as e:c.proposal(raw,row['observed'],row['functional'])
        self.assertIn('obj_1 -> obj_2 -> obj_1',str(e.exception));self.assertIn('mode=center',str(e.exception))
        self.assertEqual(raw,before)

    def test_observed_generic_context_is_preserved_but_new_generic_is_forbidden(self):
        self.obs['objects'][0]['category_id']['value']=39
        initial=c.proposal(proposal(),self.obs,self.f);state,_=c.compile_world(self.obs,initial,90.,[64,48])
        self.assertEqual(state['objects'][0],self.obs['objects'][0])
        for label in ('objects','furniture','misc'):
            raw=proposal();raw['new_objects'][0]['category']=label
            with self.assertRaisesRegex(ValueError,'category'):c.proposal(raw,self.obs,self.f)

    def test_echoed_observed_identity_is_not_accepted_as_an_empty_completion(self):
        raw=proposal();raw['new_objects'][0]['key']='obs_000'
        with self.assertRaisesRegex(ValueError,'read-only observed IDs'):c.proposal(raw,self.obs,self.f)

    def test_full_review_restatement_does_not_duplicate_and_requires_stable_ids(self):
        initial=c.proposal(proposal(),self.obs,self.f);raw=dict(c.snapshot(initial),aliases=[])
        self.assertEqual(len(c.review(raw,initial,self.obs,self.f)['objects']),3)
        raw['new_objects'].pop()
        with self.assertRaisesRegex(ValueError,'omitted existing'):c.review(raw,initial,self.obs,self.f)

    def test_new_scope_rejects_old_wire_numeric_categories_and_orientation(self):
        with self.assertRaises(ValueError):c.proposal(old_tests.proposal(),self.obs,self.f)
        raw=proposal();raw['new_objects'][0]['category_id']=5
        with self.assertRaises(ValueError):c.proposal(raw,self.obs,self.f)
        raw=proposal();raw['new_objects'][0]['yaw_deg']=0
        with self.assertRaises(ValueError):c.proposal(raw,self.obs,self.f)


class PipelineTests(unittest.TestCase):
    source=old_tests.PipelineTests.source
    setUp=old_tests.PipelineTests.setUp

    def prepared(self,empty=False):
        source=self.source(empty);root=self.base/'run';io.prepare(root,source);return root,source

    def test_end_to_end_three_calls_frozen_O_short_labels_and_ERP(self):
        root,source=self.prepared();backend=Provider();result=reports.generate_and_report(root,self.base/'report',backend)
        self.assertEqual(result['exported'],1);self.assertEqual(len(backend.calls),3)
        state=read(root/'scenes/scene01/completion/world_01/G_full.json')
        self.assertEqual(state['objects'][:1],read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')['objects'])
        self.assertEqual(len(state['objects']),4)
        checks=read(self.base/'report/gallery/scene01/visual_validation.json')
        self.assertEqual(checks['erp_dimensions'],[1600,800]);self.assertFalse(checks['descriptions_drawn'])

    def test_empty_observation_still_predicts_unseen_world(self):
        root,_=self.prepared(True);r=model.generate(root,Provider())['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual((r['observed'],r['new']),(0,3))

    def test_F_checkpoint_signature_is_unchanged_and_no_model_called(self):
        root,_=self.prepared();scene=root/'scenes/scene01';obs,b=io.context(scene)
        with Image.open(scene/'observation/input.png') as image:rgb=image.convert('RGB').copy()
        out=scene/'completion';out.mkdir();backend=Provider()
        a=old_runtime.Questions(backend,out,3407,obs)
        expected=a('functional_organization',old_runtime.F_PROMPT,dict(B=b),lambda x:c.functional(x,obs),3072,rgb)
        class Never:
            def ask(self,*args,**kwargs):raise AssertionError('Do not rerun F')
        a=runtime.Questions(Never(),out,3407,obs)
        actual=a('functional_organization',runtime.F_PROMPT,dict(B=b),lambda x:c.functional(x,obs),3072,rgb)
        self.assertEqual(actual,expected)

    def test_failed_review_resumes_only_review(self):
        root,_=self.prepared();self.assertEqual(model.generate(root,Provider(fail_review=True))['status'],'partial_or_failed')
        backend=Provider();self.assertTrue(model.generate(root,backend)['records'][0]['world_exported'])
        self.assertEqual(backend.calls,['compiled_world_review'])

    def test_repair_keeps_success_revalidates_C_and_continues_later_group(self):
        source=self.source();oldroot=self.base/'old';oldroot.mkdir()
        for name,backend in zip(model.GROUPS,(old_tests.Provider(),old_tests.Provider(fail_review=True),old_tests.Provider(length=True))):
            old_io.prepare(oldroot/name,source);old_world.generate(oldroot/name,backend)
        originals={str(p):sha(p) for p in oldroot.rglob('*') if p.is_file()}
        root=self.base/'repair';prepared=model.repair_batch(root,oldroot)
        self.assertEqual([r['inherited_complete'] for r in prepared['records']],[1,0,0])
        self.assertEqual([r['recovered_initial_configurations'] for r in prepared['records']],[0,1,0])
        backend=Provider();result=model.generate_batch(root,backend)
        self.assertEqual(result['status'],'complete_needs_review')
        self.assertEqual(backend.calls,['compiled_world_review','joint_world_configuration','compiled_world_review'])
        self.assertTrue(all(sha(p)==h for p,h in originals.items()))


if __name__=='__main__':unittest.main()
