"""Configuration mechanisms, finite hosts, continuous layout, and CPU pipeline."""
from copy import deepcopy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import functional_configuration_world as model
from . import test_organized_local_world as observations

BASELINE=ROOT/'qwen_edit_pano/outputs/functional_object_world_20261107_001'


def context():return dict(room_use='living room',configurations=[dict(function='reading and book storage',configuration='A usable reading seat, book storage and supported reading material.',evidence_ids=['obs_000'],why_unseen='An unseen continuation of the furnished living area is plausible.')],visible_coverage_notes=[])


def roles():return dict(anchors=[dict(role='storage surface',type='cabinet',purpose='book storage',form='upright cabinet'),
    dict(role='reading seat',type='chair',purpose='a separate reading seat',form='upright chair')],
    contents=[dict(role='reading material',type='book',purpose='supported stored reading material',form='closed book')])


class Provider:
    def __init__(self):self.requests=[]
    def ask(self,image,prompt,path,**kwargs):
        path=Path(path);stem=path.stem
        if stem=='functional_context':value=context()
        elif stem=='floor_anchors':value=dict(floor_anchor_ids=['obs_000'])
        elif stem=='floor_height_hypothesis':value=dict(floor_y_m=-1.7)
        elif stem.startswith('configuration_inventory_'):value=roles()
        elif stem.startswith('configuration_class_'):value=dict(category_id=39)
        elif stem.startswith('configuration_dimensions_'):
            fixed=json.loads(prompt.split('\nFIXED_ROLE_OBJECTS: ')[1]);value=dict(objects=[dict(id=o['id'],full_size_m=[1.,1.6,.5] if o['id'].endswith('n0') else [.7,.9,.7] if o['id'].endswith('n1') else [.2,.04,.25]) for o in fixed])
        elif stem.startswith('configuration_install_'):
            if stem.endswith('n0'):value=dict(kind='floor',host=None,placement='hidden storage area',affordances=['top'])
            elif stem.endswith('n1'):value=dict(kind='floor',host=None,placement='reading seat beside cabinet',affordances=['seat'])
            else:value=dict(kind='top',host='n0',placement='on the cabinet surface',affordances=[])
        elif stem.startswith('configuration_origin_'):value=dict(center_x_m=1.3,center_z_m=-3.2)
        elif stem.startswith('configuration_pose_'):
            template=json.loads(prompt.split('\nTEMPLATE: ')[1].split('\n')[0]);value=dict(objects=[])
            for t in template:
                r=dict(id=t['id'],yaw_deg=0.)
                if 'host_offset_uv' in t:r['host_offset_uv']=[0.,0.]
                else:r['root_offset_m']=[-.8 if t['id'].endswith('n0') else .9,0.,0.]
                value['objects'].append(r)
        else:raise AssertionError('Unexpected model call '+stem)
        self.requests.append(dict(path=str(path),prompt=prompt,image_present=image is not None,**kwargs));path.write_text(json.dumps(value));write(path.with_suffix('.json'),value);return value


class ConfigurationTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';model.prepare(root,source);return root,sid

    def test_persistent_configuration_requires_actual_evidence_ids_not_template_functions(self):
        case=dict(context=[dict(id='obs_000')]);v=context();self.assertEqual(model.context_answer(v,case),v)
        v['configurations'][0]['evidence_ids']=['invented_observed_object']
        with self.assertRaises(ValueError):model.context_answer(v,case)
        v=context();v['configurations'][0]['function']='use'
        with self.assertRaises(ValueError):model.context_answer(v,case)
        prompt=model.context_prompt(case);self.assertIn('persistent',prompt);self.assertIn('ongoing painting',prompt)

    def test_role_operator_really_changes_installation_admissibility(self):
        rows=model.roles_answer(roles());obj=rows[-1];case=dict(context=[],hfov=90.,image_size=[1024,1024]);obs=dict(objects=[])
        floor=dict(kind='floor',host=None,placement='floor',affordances=[])
        with self.assertRaisesRegex(ValueError,'genuine eligible host'):model.install_answer(floor,obj,[],case,obs,[.2,.04,.25])
        independent=dict(obj,requires_surface=False)
        self.assertEqual(model.install_answer(floor,independent,[],case,obs,[.2,.04,.25])['attachment']['kind'],'floor')
        host=dict(key='n0',affordances=['top'])
        top=dict(kind='top',host='n0',placement='on real new host',affordances=[])
        self.assertEqual(model.install_answer(top,obj,[host],case,obs,[.2,.04,.25])['attachment']['host'],'n0')
        with self.assertRaises(ValueError):model.install_answer(top,independent,[host],case,obs,[.2,.04,.25])

    def test_finite_size_host_guard_rejects_actual_failed_blanket_on_chair(self):
        c=BASELINE/'scenes/8194nk5LbLH_c9e8dc09263e4d0da77d16de0ecddd39/completion';case=read(c/'case.json');obs=read(case['state'])
        candidates=model.observed_top_options(case,obs,[.8,.2,.4]);self.assertFalse(any(o['host']=='obs_002' for o in candidates))
        for row in candidates:self.assertTrue(row['finite_size_test']);self.assertFalse(row['physical_affordance_verified'])

    def test_host_witness_satisfies_a_full_box_plane_and_is_not_only_a_contact_point(self):
        case=dict(hfov=90.,image_size=[1024,1024]);obs=dict(objects=[dict(track_id='host',center_local_m=dict(value=[3.,-1.,2.]),size_aabb_local_m=dict(value=[2.,1.,2.]))])
        size=[.2,.1,.3];options=model.observed_top_options(case,obs,size);self.assertEqual(len(options),1)
        x,y,z=options[0]['witness_center_m'];extent=math.hypot(size[0],size[2]);face=options[0]['witness_face'];tx=math.tan(math.pi/4)
        if face=='right':self.assertGreater(x-tx*z,(extent+tx*extent)/2)
        self.assertLessEqual(abs(x-3.),1.);self.assertLessEqual(abs(z-2.),1.)

    def test_continuous_origin_preserves_non_axis_geometry_instead_of_quantizing_to_side(self):
        result=model.origin_answer(dict(center_x_m=1.3,center_z_m=-3.2),dict(hfov=90.))
        self.assertNotIn(result['azimuth_deg'],(-90.,90.,180.));self.assertAlmostEqual(result['range_m']*math.sin(math.radians(result['azimuth_deg'])),1.3)
        self.assertAlmostEqual(result['range_m']*math.cos(math.radians(result['azimuth_deg'])),-3.2)
        for v in (dict(center_x_m=0.,center_z_m=0.),dict(center_x_m=0.,center_z_m=3.),dict(center_x_m=[1.,2.],center_z_m=3.)):
            with self.assertRaises(ValueError):model.origin_answer(v,dict(hfov=90.))

    def test_joint_group_contains_multiple_independent_roots_and_contents(self):
        rows=model.roles_answer(roles());self.assertEqual(len(rows),3);self.assertEqual([r['requires_surface'] for r in rows],[False,False,True])
        self.assertEqual([r['key'] for r in rows],['n0','n1','n2']);self.assertTrue(all('role' in r for r in rows))
        bad=roles();bad['anchors'][0]['mount']='floor'
        with self.assertRaises(ValueError):model.roles_answer(bad)

    def test_full_pipeline_keeps_functional_group_dimensions_observations_and_uses_no_world_sampling(self):
        root,sid=self.prepared();provider=Provider()
        with (patch('numpy.random.default_rng',side_effect=AssertionError('No world sampling')),
              patch.object(model.previous.slots.grounded.room_solver,'refine',side_effect=AssertionError('No room')),
              patch.object(model.core.v2,'support_groups',side_effect=AssertionError('Do not split functional configurations'))):result=model.generate(root,provider)
        self.assertEqual(result['status'],'complete_needs_review',result)
        comp=root/'scenes'/sid/'completion';world=read(comp/'world_01/semantic_world.json');self.assertEqual(len(world['groups']),1);self.assertEqual(len(world['objects']),3)
        state=read(comp/'world_01/G_full.json');obs=read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects']);self.assertEqual(len(state['objects'])-len(obs['objects']),3)
        dims=read(comp/'world_01/dimension_stage.json')['dimensions']
        for o in state['objects'][len(obs['objects']):]:self.assertEqual(o['intrinsic_size_m']['value'],dims[o['track_id']]['full_size_m'])
        origins=read(comp/'world_01/continuous_origins.json');self.assertEqual(origins['a0']['center_z_m'],-3.2)
        self.assertTrue(all(o['center_local_m']['value'][2]+o['size_aabb_local_m']['value'][2]/2<0 for o in state['objects'][len(obs['objects']):]))
        names=[Path(r['path']).stem for r in provider.requests]
        self.assertEqual(names.count('configuration_pose_a0'),1);self.assertEqual(names.count('configuration_origin_a0'),1)
        self.assertLess(names.index('configuration_dimensions_a0'),names.index('configuration_install_a0_n0'))
        model.report(root)
        for filename in ('overview.png','scene_3d.html','erp_overlay.png'):self.assertTrue((root/'report'/sid/'views'/filename).exists())
        n=len(provider.requests);model.generate(root,provider);self.assertEqual(len(provider.requests),n)

    def test_same_observation_comparison_is_rendered_and_fresh_context_is_not_reused(self):
        source,sid=self.source();before=self.base/'before';model.prepare(before,source);self.assertEqual(model.generate(before,Provider())['status'],'complete_needs_review')
        root=self.base/'after';model.prepare(root,source,before);provider=Provider();self.assertEqual(model.generate(root,provider)['status'],'complete_needs_review')
        self.assertEqual(sum(Path(r['path']).stem=='functional_context' for r in provider.requests),1)
        model.report(root);self.assertTrue((root/'report/comparison.html').exists())
        for tag in ('before','after'):
            self.assertTrue((root/'report/comparison'/sid/tag/'erp_overlay.png').exists())
            self.assertTrue((root/'report/comparison'/sid/tag/'labels.json').exists())

    def test_same_five_real_observations_execute_fresh_context_and_single_configuration_world_each(self):
        root=self.base/'five';model.prepare(root,ROOT/'qwen_edit_pano/outputs/local_observation_fixed_002',BASELINE)
        provider=Provider();result=model.generate(root,provider)
        self.assertEqual(result['status'],'complete_needs_review',result);self.assertEqual(len(result['records']),5)
        self.assertEqual(sum(r['observed'] for r in result['records']),45)
        self.assertEqual(sum(Path(r['path']).stem=='functional_context' for r in provider.requests),5)
        self.assertTrue(all(r['new']==3 and not r['observation_inventory_completeness_verified'] for r in result['records']))
        for s in read(root/'suite.json')['scenes']:
            scene=root/'scenes'/s['id'];obs=read(scene/'observation/qwen/observer3d/G_obs.json');full=read(scene/'completion/world_01/G_full.json')
            self.assertEqual(full['objects'][:len(obs['objects'])],obs['objects']);self.assertFalse((scene/'completion/world_01/room_envelope.json').exists())


if __name__=='__main__':unittest.main()
