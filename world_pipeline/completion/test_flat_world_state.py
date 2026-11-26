"""Flat-state contracts + real failed installation evidence; CPU only."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import flat_world_state as model
from . import test_organized_local_world as observations
from . import functional_consistent_world as old_installation

ACTUAL=ROOT/'qwen_edit_pano/outputs/functional_configuration_world_20261108_001'


class Provider:
    def __init__(self,partial=False,persistent_bad=False):self.requests=[];self.partial=partial;self.bad=persistent_bad
    def ask(self,image,prompt,path,**kwargs):
        if image is not None:raise AssertionError('This entry generates from fixed local state only')
        path=Path(path);stem=path.stem
        if stem=='scene_context':value=dict(scene_use='a furnished living area',world_intent='a coherent unseen reading and storage continuation')
        elif stem=='hidden_inventory':value=dict(objects=['cabinet','chair','book'])
        elif stem.startswith('category_'):value=dict(category_id=39)
        elif stem=='object_sizes':
            value=dict(objects=[dict(id='new_000',size_m=[1.,1.6,.5],kind='cabinet',host='wall'),dict(id='new_001',size_m=[.7,.9,.7]),dict(id='new_002',size_m=[.2,.04,.25])])
            if self.partial:value['objects'][1]['size_m']=[-.7,.9,.7]
        elif stem.startswith('object_sizes_new_001'):value=dict(size_m=[.7,.9,.7])
        elif stem=='object_poses':
            value=dict(objects=[dict(id='new_000',azimuth_deg=-135.,distance_m=3.2,center_y_m=-1.,yaw_deg=0.,kind='cabinet',host='wall'),
                dict(id='new_001',azimuth_deg=120.,distance_m=3.1,center_y_m=-1.35,yaw_deg=25.),
                dict(id='new_002',azimuth_deg=-135.,distance_m=3.3,center_y_m=-.18,yaw_deg=0.)])
            if self.bad:value['objects'][1]['azimuth_deg']=0.
        elif stem.startswith('object_poses_new_001'):value=dict(azimuth_deg=0.,distance_m=3.1,center_y_m=-1.35,yaw_deg=25.)
        else:raise AssertionError('Unexpected legacy/dependency stage '+stem)
        self.requests.append(dict(path=str(path),prompt=prompt,**kwargs));path.write_text(json.dumps(value));write(path.with_suffix('.json'),value);return value


class FlatStateTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';model.prepare(root,source);return root,sid

    def test_real_five_failures_were_installation_type_confusion_not_missing_object_states(self):
        count=0
        for c in ACTUAL.glob('scenes/*/completion'):
            row=read(c/'calls/configuration_install_a0_n0.json')
            self.assertNotIn(row['kind'],('floor','wall','ceiling','unknown','top','seat','shelf','hang'));count+=1
            inventory=read(c/'calls/configuration_inventory_a0.json')
            decoded=model.inventory_answer(dict(objects=inventory['anchors']+inventory['contents']))
            self.assertEqual(len(decoded),len(inventory['anchors'])+len(inventory['contents']))
            self.assertTrue(all(set(o)=={'id','name'} for o in decoded))
        self.assertEqual(count,5)

    def test_inventory_preserves_repeated_types_and_ignores_unrequested_dependency_metadata(self):
        value=dict(objects=['chair',dict(type='chair',host='wall',kind='chair',role='seat')]);before=deepcopy(value)
        result=model.inventory_answer(value);self.assertEqual([o['name'] for o in result],['chair','chair'])
        self.assertEqual(len({o['id'] for o in result}),2);self.assertEqual(value,before)
        with self.assertRaises(ValueError):model.inventory_answer(dict(objects=[dict(name='chair',type='table')]))

    def test_table_category_is_mandatory_and_never_invented(self):
        self.assertEqual(model.category_answer(dict(category_id='10')),10)
        self.assertEqual(model.category_contract('sofa')['dataset_category_id'],10)
        for cid in (True,False,0,1,2,17,999,None):
            with self.subTest(cid=cid),self.assertRaises(ValueError):model.category_answer(dict(category_id=cid))
        with self.assertRaises(ValueError):model.category_contract('floor mat')
        with self.assertRaises(ValueError):model.category_contract('textured area rug')
        self.assertEqual(model.category_contract('floor lamp')['dataset_category_id'],28)

    def test_ray_geometry_clears_whole_boxes_without_hosts_or_room_and_keeps_bearing_size_and_height(self):
        for angle in (-179.,-140.,-90.,-50.,50.,90.,140.,179.):
            pose=dict(azimuth_deg=angle,distance_m=.01,center_y_m=-.7,yaw_deg=32.)
            r,certificate=model.geometry.realize([1.4,.8,.5],pose,90.)
            check=model.geometry.view_check(r['center'],r['size_aabb'],90.,[1024,512])
            self.assertFalse(check['intersects_input_box_proxy']);self.assertFalse(check['camera_inside_box_proxy'])
            self.assertEqual(r['intrinsic_size'],[1.4,.8,.5]);self.assertEqual(r['center'][1],-.7)
            self.assertFalse(certificate['bearing_changed']);self.assertFalse(certificate['size_changed']);self.assertTrue(certificate['distance_changed'])
        with self.assertRaises(ValueError):model.geometry.pose_answer(dict(azimuth_deg=0.,distance_m=2.,center_y_m=0.,yaw_deg=0.),90.)

    def test_partial_numeric_transport_does_not_erase_valid_objects_or_silently_guess(self):
        good,errors=model.collect(dict(objects=[dict(id='a',size_m=[1.,2.,3.]),dict(id='b',size_m=[-1.,2.,3.]),dict(id=['bad'],size_m=[1.,1.,1.])]),{'a','b'},model.geometry.size_answer)
        self.assertEqual(set(good),{'a'});self.assertTrue(errors)
        conflict=dict(objects=[dict(id='a',size_m=[1.,2.,3.]),dict(id='a',size_m=[2.,2.,3.])])
        self.assertFalse(model.collect(conflict,{'a'},model.geometry.size_answer)[0])
        keyed=dict(objects=dict(a=dict(full_size_m=[1.,2.,3.],host='unused')))
        self.assertEqual(model.collect(keyed,{'a'},model.geometry.size_answer)[0]['a']['size_m'],[1.,2.,3.])

    def test_full_flat_pipeline_has_no_installation_dependencies_floor_or_architecture_stages(self):
        root,sid=self.prepared();provider=Provider(partial=True)
        with (patch.object(old_installation,'installation_review',side_effect=AssertionError('No installation review')),
              patch.object(old_installation,'scene_frame',side_effect=AssertionError('No floor/ceiling model')),
              patch('numpy.random.default_rng',side_effect=AssertionError('No world sampling'))):result=model.generate(root,provider)
        self.assertEqual(result['status'],'complete_needs_review',result)
        c=root/'scenes'/sid/'completion';state=read(c/'world_01/G_full.json');obs=read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects']);self.assertEqual(len(state['objects'])-len(obs['objects']),3)
        for o in state['objects'][len(obs['objects']):]:
            self.assertFalse(set(o)&{'attachment','host','affordances','role','dependencies'})
            self.assertIn(str(o['category_id']['value']),model.base.vocabulary()['categories'])
        names=[Path(r['path']).stem for r in provider.requests]
        self.assertEqual(names.count('hidden_inventory'),1);self.assertEqual(names.count('object_sizes'),1)
        self.assertEqual([n for n in names if n.startswith('object_sizes_new_')],['object_sizes_new_001'])
        model.report(root)
        for f in ('overview.png','scene_3d.html','erp_overlay.png','labels.json'):self.assertTrue((root/'report'/sid/'views'/f).exists())
        n=len(provider.requests);model.generate(root,provider);self.assertEqual(len(provider.requests),n)

    def test_five_fixed_real_observations_all_export_without_dependency_validation(self):
        root=self.base/'five';model.prepare(root,ROOT/'qwen_edit_pano/outputs/local_observation_fixed_002');provider=Provider()
        result=model.generate(root,provider);self.assertEqual(result['status'],'complete_needs_review',result)
        self.assertEqual(sum(r['observed'] for r in result['records']),45);self.assertTrue(all(r['new']==3 for r in result['records']))
        self.assertEqual(sum(Path(r['path']).stem=='scene_context' for r in provider.requests),5)

    def test_unresolved_pose_is_not_exported_as_success_or_hidden_by_deleting_object(self):
        root,sid=self.prepared();provider=Provider(persistent_bad=True);result=model.generate(root,provider)
        self.assertEqual(result['status'],'partial_or_failed');c=root/'scenes'/sid/'completion'
        self.assertFalse((c/'world_01/G_full.json').exists());self.assertEqual(len(read(c/'inventory.json')),3)
        capture=read(c/'object_poses_capture.json');self.assertEqual(set(capture['accepted']),{'new_000','new_002'})
        self.assertEqual(sum(Path(r['path']).stem.startswith('object_poses_new_001') for r in provider.requests),2)
        self.assertEqual(sum(Path(r['path']).stem=='hidden_inventory' for r in provider.requests),1)

    def test_box_overlaps_are_reported_without_requiring_a_dependency_graph(self):
        root,sid=self.prepared();obs=read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')
        inv=[dict(id='a',name='chair',category_id=3,category_source='project_dictionary'),dict(id='b',name='chair',category_id=3,category_source='project_dictionary')]
        sizes={i['id']:dict(size_m=[1.,1.,1.]) for i in inv};poses={i['id']:dict(azimuth_deg=180.,distance_m=3.,center_y_m=-1.,yaw_deg=0.) for i in inv}
        state,review=model.make_state(obs,inv,sizes,poses,90.)
        self.assertTrue(review['object_geometry_passed']);self.assertTrue(review['overlap_candidates']);self.assertTrue(review['overlaps_are_advisory'])
        self.assertFalse(state['physical_validity_verified'])

    def test_same_scale_before_after_comparison_can_render_flat_objects(self):
        source,sid=self.source();before=self.base/'before';model.prepare(before,source);model.generate(before,Provider())
        after=self.base/'after';model.prepare(after,source,before);self.assertEqual(model.generate(after,Provider())['status'],'complete_needs_review')
        model.report(after);self.assertTrue((after/'report/comparison.html').exists());model.report(after)
        for tag in ('before','after'):self.assertTrue((after/'report/comparison'/sid/tag/'labels.json').exists())


if __name__=='__main__':unittest.main()
