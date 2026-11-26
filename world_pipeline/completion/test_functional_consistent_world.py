"""CPU contracts + actual failure replay; synthetic replies are not new results."""
from copy import deepcopy
import json
from pathlib import Path
import statistics
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import functional_consistent_world as model
from . import test_functional_single_world_v2 as fixtures
from . import test_organized_local_world as observations

ACTUAL=ROOT/'qwen_edit_pano/outputs/functional_binding_fix_20261107_001'


def outline():return dict(scene_use='one room',activities=['ordinary storage'],surroundings_assumption='coexisting furniture and belongings',visible_coverage_notes=[])


def program():
    value=fixtures.program()
    for a in value['assemblies']:
        for o,raw in zip(a['new_instances'],fixtures.binding()['objects']):
            o.update(form='upright useful object',placement='one coherent unseen storage arrangement',
                attachment=deepcopy(raw['attachment']),affordances=raw['affordances'],use_target=None)
    return value


class Provider(fixtures.Provider):
    def ask(self,image,prompt,path,**kwargs):
        stem=Path(path).stem
        if stem=='functional_outline':value=outline()
        elif stem.startswith('realization_program'):value=program()
        elif stem.startswith('class_'):
            o=model.previous.packet(prompt,'FIXED_TYPE');value=dict(key=o['key'],category_id=7 if 'cabinet' in o['concrete_type'] else 39)
        elif stem=='floor_anchors':value=dict(floor_anchor_ids=['obs_000'])
        elif stem=='floor_height_hypothesis':value=dict(floor_y_m=-1.8)
        elif stem=='ceiling_height_hypothesis':value=dict(ceiling_y_m=1.8)
        elif 'dimensions' in stem:
            objects=model.previous.packet(prompt,'FIXED_OBJECTS')
            value=dict(objects=[dict(id=o['id'],full_size_m=[1.,1.8,.5] if o['category']=='cabinet' else [.16,.08,.12]) for o in objects])
        else:return super().ask(image,prompt,path,**kwargs)
        self.requests.append(dict(path=str(path),prompt=prompt,**kwargs));Path(path).write_text(json.dumps(value));write(Path(path).with_suffix('.json'),value)
        return value


class ConsistencyTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';model.prepare(root,source)
        scene=root/'scenes'/sid;case=model.base.load_case(scene/'observation','qwen')
        case['observed_support_domains']=model.base.host_domains(case,read(case['state']))
        return root,sid,scene,case

    def test_real_remote_classification_is_a_separate_single_field_task(self):
        p=read(ACTUAL/'scenes/8194nk5LbLH_c9e8dc09263e4d0da77d16de0ecddd39/completion/functional_plan.json')
        before=deepcopy(p);calls=[]
        def ask(name,image,prompt,validator,budget):
            calls.append(name);self.assertIn('remote control',prompt);self.assertNotIn('REQUIRED_FIELDS',prompt)
            return validator(dict(key='n3',category_id=39)) # synthetic classifier fixture
        categories=model.classify(p,ask)
        self.assertEqual(calls,['class_a0_n3']);self.assertEqual(categories['a0']['n3']['category_id'],39)
        self.assertEqual(p,before)
        for cid in (None,True,999):
            with self.assertRaises(ValueError):model.classification_answer(dict(key='n3',category_id=cid),'n3')

    def test_real_wall_ceiling_mismatch_and_free_escape_are_rejected_before_freeze(self):
        for sid,filename in [('x8F5xyUWy9e_3a127fd2c5f34d978cba253145dae7d6','binding_a0_attributes.json'),
                             ('8194nk5LbLH_ae91518ed77047b3bdeeca864cd04029','binding_a0_repair_attributes.json')]:
            comp=ACTUAL/'scenes'/sid/'completion';p=read(comp/'functional_plan.json');raw=read(comp/'calls'/filename)['objects']
            for a in p['assemblies']:
                for o,r in zip(a['new_instances'],raw):o.update(form='declared use form',placement=r['placement'],attachment=r['attachment'],affordances=r['affordances'])
            with self.subTest(scene=sid),self.assertRaises(ValueError):model.program_answer(p,read(comp/'case.json'))

    def test_real_invisible_contact_conflict_is_detected_before_program_commitment(self):
        comp=ACTUAL/'scenes/8194nk5LbLH_c9e8dc09263e4d0da77d16de0ecddd39/completion'
        p=read(comp/'functional_plan.json');raw=read(comp/'calls/binding_a0_attributes.json')['objects']
        for o,r in zip(p['assemblies'][0]['new_instances'],raw):o.update(form='current object form',placement=r['placement'],attachment=r['attachment'],affordances=r['affordances'])
        with self.assertRaisesRegex(ValueError,'incompatible_observed_support'):model.program_answer(p,read(comp/'case.json'))

    def test_actual_kitchen_stool_bases_can_define_an_explicit_floor_hypothesis(self):
        comp=ACTUAL/'scenes/8194nk5LbLH_ae91518ed77047b3bdeeca864cd04029/completion';case=read(comp/'case.json');obs=read(case['state']);before=deepcopy(obs)
        def ask(name,image,prompt,validator,budget):
            self.assertEqual(name,'floor_anchors');return validator(dict(floor_anchor_ids=[o['track_id'] for o in obs['objects']]))
        p=program();frame=model.scene_frame(case,obs,p,None,ask)
        expected=statistics.median(o['center_local_m']['value'][1]-o['size_aabb_local_m']['value'][1]/2 for o in obs['objects'])
        self.assertAlmostEqual(frame['floor']['floor_y_m'],expected);self.assertFalse(frame['measured']);self.assertEqual(obs,before)

    def test_frame_unknown_floor_is_an_explicit_prior_not_zero_or_a_measurement(self):
        comp=ACTUAL/'scenes/x8F5xyUWy9e_3a127fd2c5f34d978cba253145dae7d6/completion';case=read(comp/'case.json');obs=read(case['state']);calls=[]
        def ask(name,image,prompt,validator,budget):
            calls.append(name);return validator(dict(floor_anchor_ids=[])) if name=='floor_anchors' else validator(dict(floor_y_m=-1.8))
        frame=model.scene_frame(case,obs,program(),None,ask)
        self.assertEqual(calls,['floor_anchors','floor_height_hypothesis']);self.assertEqual(frame['floor']['kind'],'explicit_unanchored_floor_height_hypothesis')
        for v in (0.,1.,None,False,float('nan')):
            with self.assertRaises(ValueError):model.height_answer(dict(floor_y_m=v),'floor_y_m',-1)

    def test_program_execution_preserves_instances_hosts_forms_and_optional_associations(self):
        p=program();case=dict(context=[],observed_support_domains={});model.program_answer(p,case)
        categories={a['id']:{o['key']:dict(category='cabinet' if o['key']=='cabinet' else 'objects') for o in a['new_instances']} for a in p['assemblies']}
        w=model.compile_world(p,categories,case)
        self.assertEqual(len(w['objects']),4)
        self.assertEqual(next(o for o in w['objects'] if o['id']=='a0_mug')['attachment']['host'],'a0_cabinet')
        self.assertTrue(all(o['form']=='upright useful object' for o in w['objects']))
        edited=deepcopy(p);edited['assemblies']=edited['assemblies'][:1]
        self.assertEqual(len(model.compile_world(edited,categories,case)['objects']),2)
        edited['assemblies'][0]['new_instances'][1]['attachment']=dict(kind='floor',host=None)
        edited['assemblies'][0]['new_instances'][1]['use_target']='cabinet'
        w=model.compile_world(edited,categories,case);self.assertEqual(w['relations'][0]['kind'],'near')

    def test_real_floating_free_stool_is_not_completed_by_numeric_flag_alone(self):
        comp=ACTUAL/'scenes/8194nk5LbLH_ae91518ed77047b3bdeeca864cd04029/completion';world=read(comp/'world_01/semantic_world.json')
        obs=read(comp.parent/'observation/qwen/observer3d/G_obs.json');state=read(comp/'world_01/G_full.json')
        for o in world['objects']:o['installation_unknown']=True
        items=[dict(id=o['track_id'],center=o['center_local_m']['value'],size=o['size_aabb_local_m']['value']) for o in state['objects'][len(obs['objects']):]]
        review=model.installation_review(obs,world,dict(items=items),dict(floor=dict(floor_y_m=-1.8),ceiling_y_m=None))
        self.assertFalse(review[0]['resolved_under_declared_hypotheses'])

    def test_new_boxes_must_respect_the_shared_frame_hypotheses(self):
        world=dict(objects=[dict(id='new',attachment=dict(kind='floor',host=None),installation_unknown=False)])
        # Floor contact alone is insufficient when an oversized box crosses the ceiling.
        solved=dict(items=[dict(id='new',center=[-3.,0.,0.],size=[1.,4.,1.])])
        frame=dict(floor=dict(floor_y_m=-2.),ceiling_y_m=1.)
        row=model.installation_review(dict(objects=[]),world,solved,frame)[0]
        self.assertFalse(row['resolved_under_declared_hypotheses']);self.assertIn('ceiling',row['error'])

    def test_full_pipeline_one_world_no_draw_new_form_context_observations_and_visuals(self):
        root,sid,scene,case=self.prepared();p=Provider()
        with (patch('numpy.random.default_rng',side_effect=AssertionError('No world/direction draws')),
              patch('qwen_edit_pano.world_pipeline.completion.world_scm.forward',side_effect=AssertionError('No CPT sampling'))):result=model.generate(root,p)
        self.assertEqual(result['status'],'complete_needs_review',result)
        comp=scene/'completion';state=read(comp/'world_01/G_full.json');obs=read(case['state'])
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects']);self.assertEqual(len(state['objects'])-len(obs['objects']),4)
        review=read(comp/'world_01/numeric_review.json');self.assertTrue(review['ready_under_declared_hypotheses']);self.assertFalse(review['physical_geometry_verified'])
        dims=next(r for r in p.requests if 'dimensions' in Path(r['path']).stem);self.assertIn('FROZEN_FORM_AND_USE',dims['prompt'])
        self.assertFalse(any(Path(r['path']).stem.startswith('binding_') for r in p.requests))
        summary=model.report(root);self.assertEqual(summary['new'],4)
        for filename in ('overview.png','erp_overlay.png','scene_3d.html','labels.json'):
            self.assertTrue((root/'report'/sid/'views'/filename).exists())
        n=len(p.requests);model.generate(root,p);self.assertEqual(len(p.requests),n)

    def test_ceiling_height_is_derived_from_shared_hypothesis_not_camera_zero(self):
        root,sid,scene,case=self.prepared();p=Provider();original=p.ask
        value=program();value['assemblies']=value['assemblies'][:1]
        value['assemblies'][0]['new_instances']=[dict(key='lamp',concrete_type='ceiling-mounted light',purpose='ambient illumination',form='recessed fixture',
            placement='overhead in unseen surroundings',attachment=dict(kind='ceiling',host=None),affordances=[])]
        def ask(image,prompt,path,**kwargs):
            if Path(path).stem.startswith('realization_program'):
                path.write_text(json.dumps(value));return value
            if Path(path).stem.startswith('class_'):
                path.write_text('{"key":"lamp","category_id":28}');return dict(key='lamp',category_id=28)
            return original(image,prompt,path,**kwargs)
        p.ask=ask;result=model.generate(root,p);self.assertEqual(result['status'],'complete_needs_review',result)
        state=read(scene/'completion/world_01/G_full.json');o=state['objects'][-1]
        self.assertAlmostEqual(o['center_local_m']['value'][1]+o['size_aabb_local_m']['value'][1]/2,1.8)
        self.assertFalse(state['scene_frame_hypotheses']['measured'])

    def test_unknown_installation_stays_diagnostic_with_inventory_retained(self):
        root,sid,scene,case=self.prepared();p=Provider();original=p.ask;value=program()
        for a in value['assemblies']:
            for o in a['new_instances']:o['attachment']=dict(kind='unknown',host=None)
        def ask(image,prompt,path,**kwargs):
            if Path(path).stem.startswith('realization_program'):path.write_text(json.dumps(value));return value
            return original(image,prompt,path,**kwargs)
        p.ask=ask;result=model.generate(root,p)
        self.assertEqual(result['status'],'partial_or_failed')
        self.assertFalse((scene/'completion/world_01/G_full.json').exists())
        state=read(scene/'completion/world_01/G_diagnostic.json');self.assertFalse(state['world_state_ready'])
        self.assertEqual(len(state['objects'])-len(read(case['state'])['objects']),4)

    def test_empty_program_is_observation_only_and_not_resampled(self):
        root,sid,scene,case=self.prepared();p=Provider();original=p.ask
        def ask(image,prompt,path,**kwargs):
            if Path(path).stem.startswith('realization_program'):
                value=program();value['assemblies']=[];path.write_text(json.dumps(value));return value
            return original(image,prompt,path,**kwargs)
        p.ask=ask;result=model.generate(root,p)
        self.assertEqual(result['status'],'partial_or_failed');self.assertEqual(read(scene/'completion/summary.json')['status'],'observed_only')
        self.assertEqual(len([r for r in p.requests if Path(r['path']).stem=='functional_outline']),1)


if __name__=='__main__':unittest.main()
