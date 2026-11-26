"""Actual cached scenes, no architecture calls, and bounded pose amendments."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import functional_object_world as model
from . import test_functional_program_slots as slots_fixture
from . import test_organized_local_world as observations
from .test_multiscene import CPUProvider

ACTUAL=ROOT/'qwen_edit_pano/outputs/functional_program_slots_20261107_001'
LOUNGE='8194nk5LbLH_c9e8dc09263e4d0da77d16de0ecddd39'


class RevisionProvider(CPUProvider):
    def __init__(self,invalid=False):super().__init__();self.invalid=invalid
    def ask(self,image,prompt,path,**kwargs):
        stem=Path(path).stem
        if stem.startswith('placement_revision_'):
            value=dict(kind='floor',host=None,placement='a spare in the unseen resting area',form='the same folded or compact spare configuration')
            if self.invalid:value['full_size_m']=[.01,.01,.01]
        elif stem.startswith('revision_origin_'):
            value=dict(region='right' if stem.endswith(('g0','g1')) else 'rear')
            if 'Do NOT predict range_m' not in prompt:value['range_m']=3.
        else:return super().ask(image,prompt,path,**kwargs)
        self.requests.append(dict(path=str(path),prompt=prompt,**kwargs));Path(path).write_text(json.dumps(value));write(Path(path).with_suffix('.json'),value);return value


class ObjectWorldTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self,source=ACTUAL):
        root=self.base/'run';model.prepare(root,source);return root

    def test_real_five_scene_CPU_replay_restores_four_without_inventing_architecture(self):
        root=self.prepared()
        with (patch.object(model.slots.grounded.room_solver,'refine',side_effect=AssertionError('No wall or room solver')),
              patch.object(model.slots.Provider,'raw',side_effect=AssertionError('No LM calls in CPU replay')),
              patch('numpy.random.default_rng',side_effect=AssertionError('No world sampling'))):
            result=model.generate(root,allow_model=False)
        self.assertEqual(sum(r['world_exported'] for r in result['records']),4)
        self.assertEqual(sum(r['new'] for r in result['records']),19)
        self.assertEqual(next(r for r in result['records'] if r['scene']==LOUNGE)['status'],'diagnostic_only')
        for row in result['records']:
            sid=row['scene'];scene=root/'scenes'/sid;w=scene/'completion/world_01'
            state=read(w/('G_full.json' if row['world_exported'] else 'G_diagnostic.json'))
            obs=read(scene/'observation/qwen/observer3d/G_obs.json');self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects'])
            self.assertFalse((w/'room_envelope.json').exists());self.assertFalse(row['architecture_model_used'])
            review=read(w/'numeric_review.json')
            for r in review['installation_review']:
                if r['declared_kind']=='wall':
                    self.assertFalse(r['resolved_under_declared_hypotheses']);self.assertFalse(r['required_for_world_export'])
        result=model.report(root);self.assertEqual(result['new'],15)
        self.assertTrue((root/'report'/LOUNGE/'views/erp_overlay.png').exists())

    def test_real_infeasible_support_targets_are_not_disguised_as_wall_failure(self):
        c=ACTUAL/'scenes'/LOUNGE/'completion';w=c/'world_01';case=read(c/'case.json');obs=read(case['state']);geo=read(w/'geometry_world.json')
        solved=model.compile_objects(case,obs,geo,read(w/'execution.json')['layout'],read(w/'scene_frame.json')['floor'])
        sem=read(w/'semantic_world.json');review=model.review_objects(obs,sem,solved,read(w/'scene_frame.json'))
        self.assertFalse(review['layout_proxy_passed'])
        self.assertEqual(model.revision_targets(sem,solved,review),['a1_n0','a1_n1'])
        self.assertNotIn('a0_n0',solved['review']['fixed_region_by_object'])
        self.assertEqual(solved['review']['program_solver']['observed_host_region_search']['a0_n0']['selected'],'right')

    def test_bounded_explicit_pose_revision_keeps_real_all_19_objects_and_dimensions(self):
        root=self.prepared();provider=RevisionProvider()
        with patch.object(model.slots.grounded.room_solver,'refine',side_effect=AssertionError('No architecture')):
            result=model.generate(root,provider)
        self.assertEqual(result['status'],'complete_needs_review',result)
        names=[Path(r['path']).stem for r in provider.requests]
        self.assertEqual([n for n in names if n.startswith('placement_revision_')],['placement_revision_a1_n0','placement_revision_a1_n1'])
        self.assertFalse(any('slot_inventory' in n or 'layout_dimensions' in n or 'room_envelope' in n for n in names))
        self.assertTrue(all(LOUNGE in r['path'] for r in provider.requests))
        for row in result['records']:
            sid=row['scene'];w=root/'scenes'/sid/'completion/world_01';old=ACTUAL/'scenes'/sid/'completion/world_01'
            state=read(w/'G_full.json');obs=read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')
            self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects'])
            dims=read(old/'dimension_stage.json')['dimensions']
            self.assertEqual({o['track_id'] for o in state['objects'][len(obs['objects']):]},set(dims))
            for o in state['objects'][len(obs['objects']):]:self.assertEqual(o['intrinsic_size_m']['value'],dims[o['track_id']]['full_size_m'])
        count=len(provider.requests);model.generate(root,provider);self.assertEqual(count,len(provider.requests))

    def test_dimension_changing_revision_is_rejected_without_deleting_or_regenerating_inventory(self):
        root=self.prepared();provider=RevisionProvider(invalid=True);result=model.generate(root,provider)
        self.assertEqual(sum(r['world_exported'] for r in result['records']),4)
        failed=next(r for r in result['records'] if r['scene']==LOUNGE);self.assertEqual(failed['status'],'failed')
        self.assertIn('kind,host,placement,form only',failed['error'])
        self.assertEqual(len([r for r in provider.requests if Path(r['path']).stem.startswith('placement_revision_a1_n0')]),2)
        self.assertFalse(any('slot_inventory' in r['path'] for r in provider.requests))

    def test_fresh_wall_hypothesis_exports_without_claiming_verified_contact_or_generating_room(self):
        source,sid=self.source();root=self.prepared(source);provider=slots_fixture.Provider(wall=True)
        with patch.object(model.slots.grounded.room_solver,'refine',side_effect=AssertionError('No architecture')):
            result=model.generate(root,provider)
        self.assertEqual(result['status'],'complete_needs_review',result)
        r=result['records'][0];self.assertEqual(r['installation_assumptions_unverified'],['a0_n0'])
        self.assertFalse(any('room_envelope' in p['path'] or 'ceiling_height_hypothesis' in p['path'] for p in provider.requests))
        review=read(root/'scenes'/sid/'completion/world_01/numeric_review.json')
        self.assertFalse(review['installation_review'][0]['resolved_under_declared_hypotheses']);self.assertFalse(review['physical_geometry_verified'])

    def test_cached_contract_mismatch_cannot_be_silently_exported(self):
        c=ACTUAL/'scenes'/LOUNGE/'completion';case=read(c/'case.json');program=read(c/'functional_plan.json');before=deepcopy(program)
        categories=read(c/'classification.json');dimensions=read(c/'world_01/dimension_stage.json')['dimensions']
        calls=[]
        def bad_ask(name,image,prompt,validator,budget):
            calls.append(name)
            return validator(dict(kind='top',host='not_a_host',placement='invalid host',form='unchanged'))
        solved=dict(review=dict(program_solver=dict(observed_host_region_search={})))
        with self.assertRaises(ValueError):model.revise_placements(program,categories,case,dimensions,['a1_n0'],solved,bad_ask)
        self.assertEqual(program,before);self.assertEqual(len(calls),1)


if __name__=='__main__':unittest.main()
