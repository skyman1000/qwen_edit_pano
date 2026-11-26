"""Actual failure cases + fixed-inventory room/wall CPU integration."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import functional_grounded_repair as model
from . import functional_room_solver as room
from . import test_functional_consistent_world as fixtures
from . import test_organized_local_world as observations

ACTUAL=ROOT/'qwen_edit_pano/outputs/functional_consistent_world_20261107_001'


def outline():return dict(scene_use='living room',activities=['storage and reading'],surroundings_assumption='An unseen storage arrangement coexists with the photographed seating.',visible_coverage_notes=[])


def typed_program(wall=False):
    groups=[]
    for a in fixtures.program()['assemblies']:
        g=dict(id=a['id'],activity_index=0,roots=[],hosted=[])
        for o in a['new_instances']:
            r=dict(key=o['key'],category_id=7 if o['key']=='cabinet' else 39,variant=o['concrete_type'],purpose=o['purpose'],form=o['form'],placement=o['placement'],affordances=o['affordances'])
            if o['attachment']['host'] is None:r['mount']=o['attachment']['kind'];g['roots'].append(r)
            else:r.update(contact=o['attachment']['kind'],host=o['attachment']['host']);g['hosted'].append(r)
        groups.append(g)
    if wall:
        groups=groups[:1];groups[0]['roots']=[dict(key='mirror',category_id=21,variant='wall-mounted mirror',purpose='an independent unseen dressing fixture',
            form='upright wall fixture',placement='a hidden room wall',affordances=[],mount='wall')];groups[0]['hosted']=[]
    return dict(groups=groups)


class Provider(fixtures.Provider):
    def __init__(self,wall=False):super().__init__();self.wall=wall
    def ask(self,image,prompt,path,**kwargs):
        stem=Path(path).stem
        if stem.endswith('_visual_context'):
            value=dict(scene_use='living room',activities=['storage and reading'],unseen_assumptions=['An unseen storage arrangement coexists with visible seating.'])
        elif stem.endswith('_typed'):
            if not ('INVALID_RECORDS' in prompt):
                if image is not None:raise AssertionError('Hidden semantic prior must not be another image-caption request')
                value=typed_program(self.wall)
            else:raise AssertionError('Valid fixture should need no semantic repair')
        elif stem=='room_envelope':value=dict(left_margin_m=2.,right_margin_m=2.,rear_margin_m=2.,front_margin_m=2.)
        else:return super().ask(image,prompt,path,**kwargs)
        self.requests.append(dict(path=str(path),image_present=image is not None,prompt=prompt,**kwargs));Path(path).write_text(json.dumps(value));write(Path(path).with_suffix('.json'),value);return value


def box(oid,center,size,kind='floor'):
    return dict(track_id=oid,center_local_m=dict(value=center),size_aabb_local_m=dict(value=size),intrinsic_size_m=dict(value=size),
        orientation_yaw_camera_deg=dict(value=0.),attachment=dict(kind=kind,host=None))


class GroundedRepairTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';model.prepare(root,source)
        scene=root/'scenes'/sid;case=model.base.load_case(scene/'observation','qwen')
        case['observed_support_domains']=model.base.host_domains(case,read(case['state']))
        return root,sid,scene,case

    def test_function_reference_executes_actual_outline_and_root_has_no_host(self):
        value=typed_program();case=dict(context=[],observed_support_domains={})
        canonical,categories,errors,_=model.capture(value,outline(),case)
        self.assertFalse(errors);self.assertEqual(canonical['assemblies'][0]['function'],'storage and reading')
        self.assertEqual(categories['a0']['cabinet'],7)
        value['groups'][0]['roots'][0]['host']='obs_014'
        _,_,errors,_=model.capture(value,outline(),case);self.assertIn('a0/cabinet',errors)
        self.assertIn('roots have no host',errors['a0/cabinet'])

    def test_real_unsupported_floor_mat_is_local_error_other_records_preserved(self):
        source=ACTUAL/'scenes/x8F5xyUWy9e_3a127fd2c5f34d978cba253145dae7d6/completion/calls/realization_program_repair.json'
        actual=read(source)['assemblies'][0]['new_instances'][1];self.assertEqual(actual['concrete_type'],'floor mat')
        value=typed_program();value['groups']=value['groups'][:1]
        bad=dict(key='bad',category_id=39,variant=actual['concrete_type'],purpose=actual['purpose'],form=actual['form'],placement=actual['placement'],mount='floor',affordances=[])
        value['groups'][0]['roots'].append(bad);before=deepcopy(value);case=dict(context=[],observed_support_domains={})
        _,_,errors,locations=model.capture(value,outline(),case);self.assertEqual(set(errors),{'a0/bad'})
        repaired=deepcopy(bad);repaired.update(variant='towel',category_id=20,form='folded spare',purpose='spare towel storage')
        changed=model.merge_repairs(value,dict(repairs=[dict(group_id='a0',key='bad',record=repaired)]),errors,locations)
        self.assertEqual(changed['groups'][0]['roots'][0],before['groups'][0]['roots'][0])
        self.assertEqual(changed['groups'][0]['hosted'],before['groups'][0]['hosted'])
        self.assertFalse(model.capture(changed,outline(),case)[2]);self.assertEqual(value,before)
        with self.assertRaises(ValueError):model.merge_repairs(value,dict(repairs=[]),errors,locations)

    def test_observed_host_conflicts_are_rejected_in_typed_supported_records(self):
        comp=ACTUAL/'scenes/zsNo4HB9uLZ_ead481533f834704bd489d3d44b6a03a/completion';case=read(comp/'case.json')
        value=dict(groups=[dict(id='a0',activity_index=0,roots=[],hosted=[dict(key='new_lamp',category_id=28,variant='lamp',purpose='new reading light',
            form='upright',placement='on observed nightstand',affordances=[],contact='top',host='obs_003')])])
        _,_,errors,_=model.capture(value,outline(),case);self.assertIn('a0/new_lamp',errors)
        self.assertIn('incompatible_observed_support',errors['a0/new_lamp'])

    def test_outline_rejects_actual_placeholder_failure_and_function_indices(self):
        with self.assertRaises(ValueError):model.outline_answer(dict(scene_use='living room',activities=['use'],unseen_assumptions=[]))
        v=typed_program();v['groups'][0]['activity_index']=50
        with self.assertRaises(ValueError):model.capture(v,outline(),dict(context=[],observed_support_domains={}))

    def test_room_solver_instantiates_wall_plane_rotates_intrinsics_and_keeps_observed(self):
        obs=dict(objects=[box('obs',[0.,-1.,3.],[1.,2.,1.])]);wall=box('wall',[-1.5,0.,0.],[1.,.5,.1],'wall')
        state=dict(objects=deepcopy(obs['objects'])+[wall]);world=dict(objects=[dict(id='wall',attachment=dict(kind='wall',host=None))],relations=[])
        geo=dict(groups=[dict(key='g0',layout_region='left')],objects=[dict(id='wall',group='g0')]);envelope=dict(x_min=-3.,x_max=3.,z_min=-3.,z_max=5.)
        result,review=room.refine(state,obs,world,geo,envelope,90.)
        self.assertTrue(review['passed'],review);self.assertEqual(result['objects'][0],obs['objects'][0])
        o=result['objects'][1];self.assertAlmostEqual(o['center_local_m']['value'][0]-o['size_aabb_local_m']['value'][0]/2,-3.)
        self.assertEqual(o['intrinsic_size_m'],wall['intrinsic_size_m']);self.assertEqual(o['orientation_yaw_camera_deg']['value'],90.)
        self.assertEqual(state['objects'][1],wall)

    def test_infeasible_room_never_resizes_or_changes_failed_state(self):
        obs=dict(objects=[]);wall=box('wall',[-2.,0.,0.],[10.,1.,10.],'wall');state=dict(objects=[wall])
        world=dict(objects=[dict(id='wall',attachment=dict(kind='wall',host=None))],relations=[])
        geo=dict(groups=[dict(key='g0',layout_region='left')],objects=[dict(id='wall',group='g0')])
        result,review=room.refine(state,obs,world,geo,dict(x_min=-1.,x_max=1.,z_min=-1.,z_max=1.),90.)
        self.assertFalse(review['passed']);self.assertEqual(result,state)

    def test_room_margins_derive_an_unmeasured_enclosure_of_camera_and_observations(self):
        obs=dict(objects=[box('obs',[1.,0.,4.],[2.,1.,2.])])
        r=room.room_from_margins(dict(left_margin_m=1.,right_margin_m=1.,rear_margin_m=1.,front_margin_m=1.),obs)
        self.assertEqual([r['x_min'],r['x_max'],r['z_min'],r['z_max']],[-1.,3.,-1.,6.]);self.assertFalse(r['measured'])
        with self.assertRaises(ValueError):room.room_from_margins(dict(left_margin_m=0.,right_margin_m=1.,rear_margin_m=1.,front_margin_m=1.),obs)

    def test_full_pipeline_one_world_no_sampling_no_duplicate_classification_calls_and_visuals(self):
        root,sid,scene,case=self.prepared();backend=Provider()
        with (patch('numpy.random.default_rng',side_effect=AssertionError('No random world/direction draw')),
              patch('qwen_edit_pano.world_pipeline.completion.world_scm.forward',side_effect=AssertionError('No SCM sampler'))):result=model.generate(root,backend)
        self.assertEqual(result['status'],'complete_needs_review',result)
        comp=scene/'completion';state=read(comp/'world_01/G_full.json');obs=read(case['state'])
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects']);self.assertEqual(len(state['objects'])-len(obs['objects']),4)
        self.assertTrue(all(o['category_id']['valid'] for o in state['objects'][len(obs['objects']):]))
        self.assertEqual(len(list(comp.glob('world_*'))),1)
        self.assertFalse(any(Path(r['path']).stem.startswith('class_') for r in backend.requests))
        typed=next(r for r in backend.requests if Path(r['path']).stem.endswith('_typed'));self.assertFalse(typed['image_present'])
        model.report(root)
        for n in ('overview.png','erp_overlay.png','scene_3d.html','labels.json'):self.assertTrue((root/'report'/sid/'views'/n).exists())
        n=len(backend.requests);model.generate(root,backend);self.assertEqual(len(backend.requests),n)

    def test_wall_world_is_actually_repositioned_not_only_relabelled_complete(self):
        root,sid,scene,case=self.prepared();result=model.generate(root,Provider(wall=True))
        self.assertEqual(result['status'],'complete_needs_review',result)
        dest=scene/'completion/world_01';initial=read(dest/'G_initial.json')['objects'][-1];final=read(dest/'G_full.json')['objects'][-1]
        self.assertNotEqual(initial['center_local_m']['value'],final['center_local_m']['value'])
        review=read(dest/'numeric_review.json');self.assertTrue(review['room_solver']['passed'])
        self.assertTrue(review['installation_review'][0]['resolved_under_declared_hypotheses'])
        self.assertFalse(review['physical_geometry_verified'])


if __name__=='__main__':unittest.main()
