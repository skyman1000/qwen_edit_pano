"""CPU fixtures test generation flow and exports, not Qwen scene quality."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from ..common import ROOT, read, sha, write
from . import functional_pano_contracts_v5 as c
from . import functional_pano_world_v5 as model
from . import test_anchored_scm_v1 as fixtures


def functional(empty=False):
    ids = [] if empty else ['obs_000']
    return dict(scene_use='One plausible reading/living space',
        visual_basis=[dict(observed_ids=ids, cue='A seat is part of the photographed local sector')],
        unseen_organization='One furnished continuation with usable compositions and ordinary belongings',
        activity_groups=[dict(activity='reading', organization='seating, surface and reading materials', observed_anchor_ids=ids)],
        assumptions=['surrounding composition is hypothesized'], visible_omissions='No verified complete inventory')


def item(key='surface', cid=5, **changes):
    value = dict(key=key, category_id=cid, description='an unseen reading table', functional_group='reading',
        reason='part of the inferred surrounding composition', size_m=[2., .8, 1.4], view_side='rear',
        along_m=0., clearance_m=3., center_y_m=-.7, yaw_deg=0.)
    value.update(changes); return value


def proposal():
    return dict(world_reason='one chosen furnished continuation', objects=[item(), item('storage', 7,
        description='a bounded clothing wardrobe, sometimes called a closet', functional_group='storage',
        size_m=[1., 1.8, .6], view_side='left', along_m=2., clearance_m=1., center_y_m=-.2)])


def coverage():
    return dict(coverage_notes='Complement the same world with ordinary surface belongings', aliases=[], additional_objects=[
        item('book',39,description='a book',size_m=[.3,.06,.22],support_ref='new_000',support_offset_xz=[-.4,.2]),
        item('cup',39,description='a ceramic mug',size_m=[.09,.12,.09],support_ref='new_000',support_offset_xz=[.4,.2])])


class Provider:
    def __init__(self, fail=None, length=None, initial=None, review=None, empty_observed=False):
        self.calls=[]; self.fail=fail; self.length=length; self.initial=initial; self.review=review; self.empty=empty_observed
    def ask(self, image, prompt, path, **kwargs):
        stage=Path(path).stem; self.calls.append(stage)
        if stage==self.fail: raise RuntimeError('synthetic failure')
        if stage==self.length: write(Path(path).with_suffix('.generation.json'),dict(finish_reason='length'))
        if stage=='functional_organization': return functional(self.empty)
        if stage=='joint_world_configuration': return deepcopy(self.initial if self.initial is not None else proposal())
        if stage=='surrounding_content_review': return deepcopy(self.review if self.review is not None else coverage())
        raise AssertionError('Unexpected extra gate/model call: '+stage)


class ContractTests(unittest.TestCase):
    def test_category_first_storage_object_is_not_rejected_as_a_region_from_its_function(self):
        observed=fixtures.observed(); result=c.proposal_answer(proposal(),observed)
        config=c.configuration(result['objects'],dict(additional_objects=[],aliases=[],coverage_notes='complete'),observed)
        state,audit=c.compile_world(observed,config,90.,[64,48])
        self.assertEqual(state['objects'][-1]['raw_category'],'cabinet')
        self.assertEqual(state['objects'][-1]['category_id']['value'],7)
        self.assertIn('closet',state['objects'][-1]['description'])
        self.assertEqual(len(audit['retained_new_ids']),2)

    def test_invalid_class_dimensions_and_observed_identity_cannot_be_generated(self):
        for change in [dict(category_id=1),dict(category_id=True),dict(size_m=[0,1,1]),dict(key='obs_000')]:
            value=proposal();value['objects'][0].update(change)
            with self.assertRaises(ValueError):c.proposal_answer(value,fixtures.observed())

    def test_unmapped_observation_is_preserved_and_reported_separately_from_new_classes(self):
        observed=fixtures.observed();observed['objects'][0]['category_id'].update(value=None,valid=False)
        initial=c.proposal_answer(proposal(),observed)['objects']
        config=c.configuration(initial,dict(coverage_notes='one hypothesis',additional_objects=[],aliases=[]),observed)
        state,audit=c.compile_world(observed,config,90.,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])
        self.assertEqual(audit['unmapped_observed_ids'],['obs_000'])
        self.assertTrue(audit['new_categories_valid'])

    def test_unknown_or_cyclic_relations_are_caught_in_the_stage_before_checkpoint_acceptance(self):
        value=proposal();value['objects'][0]['support_ref']='missing'
        with self.assertRaisesRegex(ValueError,'Unknown'):c.proposal_answer(value,fixtures.observed())
        value=proposal();value['objects'][0]['support_ref']='storage';value['objects'][1]['support_ref']='surface'
        with self.assertRaisesRegex(ValueError,'Cyclic'):c.proposal_answer(value,fixtures.observed())

    def test_same_category_instances_are_retained_unless_an_actual_alias_is_supplied(self):
        initial=c.proposal_answer(dict(world_reason='two different seats',objects=[item('a',3),item('b',3,along_m=2)]),fixtures.observed())['objects']
        review=dict(coverage_notes='same physical instance explicitly identified',additional_objects=[],aliases=[])
        self.assertEqual(len(c.configuration(initial,review,fixtures.observed())['objects']),2)
        review['aliases']=[dict(duplicate_id='new_001',canonical_id='obs_000',reason='fixture explicit identity')]
        self.assertEqual(len(c.configuration(initial,review,fixtures.observed())['objects']),1)

    def test_overlap_is_advisory_and_never_drops_valid_object_records(self):
        initial=c.proposal_answer(dict(world_reason='coarse overlapping boxes',objects=[item('a'),item('b',3)]),fixtures.observed())['objects']
        config=c.configuration(initial,dict(coverage_notes='coarse layout',additional_objects=[],aliases=[]),fixtures.observed())
        state,audit=c.compile_world(fixtures.observed(),config,90.,[64,48])
        self.assertEqual(len(state['objects']),3)
        self.assertTrue(audit['geometry_advisory']['overlap_candidates'])
        self.assertEqual(audit['objects_removed_by_geometry'],[])

    def test_optional_support_places_each_belonging_at_its_own_offset_and_contact_level(self):
        observed=fixtures.observed();initial=c.proposal_answer(proposal(),observed)['objects']
        review=c.review_answer(coverage(),initial,observed);config=c.configuration(initial,review,observed)
        state,audit=c.compile_world(observed,config,90.,[64,48]);bank={o['track_id']:o for o in state['objects']}
        host=bank['new_000'];book=bank['new_002'];cup=bank['new_003']
        top=host['center_local_m']['value'][1]+host['size_aabb_local_m']['value'][1]/2
        self.assertAlmostEqual(book['center_local_m']['value'][1]-.03,top)
        self.assertAlmostEqual(cup['center_local_m']['value'][1]-.06,top)
        self.assertNotEqual(book['center_local_m']['value'][0],cup['center_local_m']['value'][0])
        self.assertEqual(len(audit['compiled_relations']),2)

    def test_aliases_redirect_supports_and_cycles_are_rejected(self):
        observed=fixtures.observed();initial=c.proposal_answer(proposal(),observed)['objects']
        review=c.review_answer(coverage(),initial,observed)
        review['aliases']=[dict(duplicate_id='new_001',canonical_id='new_000',reason='fixture identity')]
        self.assertEqual(len(c.configuration(initial,review,observed)['objects']),3)
        review['aliases'].append(dict(duplicate_id='new_000',canonical_id='new_001',reason='bad cycle'))
        with self.assertRaisesRegex(ValueError,'Cyclic'):c.configuration(initial,review,observed)


class PipelineTests(unittest.TestCase):
    source=fixtures.PipelineTests.source
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='functional_pano_v5_CPU_')
        self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
    def prepared(self,empty=False):
        source=self.source(empty);root=self.base/'run';model.prepare(root,source);return root,source

    def test_three_calls_complete_categories_observations_and_actual_renderer(self):
        root,source=self.prepared();client=Provider();result=model.generate(root,client)['records'][0]
        self.assertTrue(result['world_exported'],result)
        self.assertEqual(client.calls,['functional_organization','joint_world_configuration','surrounding_content_review'])
        self.assertEqual((result['initial_new'],result['content_added'],result['new']),(2,2,4))
        world=root/'scenes/scene01/completion/world_01';state=read(world/'G_full.json')
        observed=read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:1],observed['objects'])
        self.assertEqual([o['category_id']['value'] for o in state['objects'][1:]],[5,7,39,39])
        self.assertTrue(all(o['raw_category']==o['dataset_category_label'] for o in state['objects'][1:]))
        model.report(root);gallery=root/'gallery/scene01'
        self.assertEqual(len(read(gallery/'labels.json')),5)
        self.assertEqual(sum(not x['visible'] and x['color']=='#e88c13' for x in read(gallery/'labels.json')),4)
        self.assertIn('一次内容覆盖', (gallery/'scm_explanation.html').read_text())
        self.assertIn('new_001',read(gallery/'visual_validation.json')['direction_projected_ids']['left'])
        self.assertEqual(read(gallery/'visual_validation.json')['erp_dimensions'],[1600,800])
        count=len(client.calls);model.generate(root,client);self.assertEqual(len(client.calls),count)

    def test_coverage_always_runs_even_if_initial_proposal_is_empty(self):
        root,_=self.prepared();client=Provider(initial=dict(world_reason='partial inventory',objects=[]),
            review=dict(coverage_notes='a coherent missing storage composition',additional_objects=[item('wardrobe',7)],aliases=[]))
        result=model.generate(root,client)['records'][0]
        self.assertTrue(result['world_exported'],result);self.assertEqual(result['new'],1)
        self.assertEqual(len(client.calls),3);self.assertTrue(result['coverage_review_executed'])

    def test_zero_count_is_allowed_without_a_quota_and_has_coverage_reason(self):
        root,_=self.prepared();client=Provider(initial=dict(world_reason='one sparse hypothesis',objects=[]),
            review=dict(coverage_notes='surrounding contents considered; nothing selected',additional_objects=[],aliases=[]))
        result=model.generate(root,client)['records'][0]
        self.assertTrue(result['world_exported'],result);self.assertEqual(result['new'],0)
        self.assertEqual(len(client.calls),3)

    def test_empty_observations_are_legal_and_are_not_fabricated(self):
        root,_=self.prepared(empty=True);result=model.generate(root,Provider(empty_observed=True))['records'][0]
        self.assertTrue(result['world_exported'],result);self.assertEqual(result['observed'],0)

    def test_resume_failed_coverage_preserves_initial_configuration_and_F(self):
        root,_=self.prepared();model.generate(root,Provider(fail='surrounding_content_review'))
        client=Provider();result=model.generate(root,client)['records'][0]
        self.assertTrue(result['world_exported'],result)
        self.assertEqual(client.calls,['surrounding_content_review'])

    def test_truncation_does_not_become_an_empty_success(self):
        root,_=self.prepared();result=model.generate(root,Provider(length='joint_world_configuration'))['records'][0]
        self.assertEqual(result['status'],'failed');self.assertIn('token limit',result['error'])
        self.assertFalse((root/'scenes/scene01/completion/world_01/G_full.json').exists())

    def test_source_binding_and_observation_immutability_remain_enforced(self):
        root,source=self.prepared()
        obs=root/'scenes/scene01/observation/qwen/observer3d/G_obs.json'
        self.assertEqual(sha(obs),sha(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json'))
        data=read(obs);data['objects'][0]['description']='changed';write(obs,data)
        with self.assertRaisesRegex(ValueError,'observation changed'):model.check(root)


if __name__=='__main__':unittest.main()
