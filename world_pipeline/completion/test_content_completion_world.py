"""CPU-only synthetic replies and actual render interfaces, no model inference."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from PIL import Image

from ..common import read,write,validate_graph
from . import content_completion_contracts as c
from . import content_completion_world as model
from . import test_joint_translation_world as old_tests
from . import test_organized_local_world as fixtures
from .test_context_world import attributes


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_tests.GeometryTests.setUpClass();cls.template=old_tests.GeometryTests.template;cls.obj_template=old_tests.GeometryTests.obj_template
    obj=old_tests.GeometryTests.obj
    states=old_tests.GeometryTests.states

    def test_optional_reason_metadata_never_rejects_a_specific_entity(self):
        r=c.inventory(dict(additions=['book',dict(name='plant'),dict(name='chair',contribution='same use',distinct_instance='second chair')]),{'extra_000'})
        self.assertEqual([x['id'] for x in r],['extra_001','extra_002','extra_003'])
        self.assertTrue(all(x['outcome']=='pending' for x in r));self.assertTrue(r[0]['metadata_warnings'])

    def test_instances_not_types_and_no_minimum_count(self):
        self.assertFalse(c.inventory(dict(additions=[]),set()))
        r=c.inventory(dict(additions=[dict(name='chair'),dict(name='chair')]),set())
        self.assertEqual(len(r),2);self.assertNotEqual(r[0]['id'],r[1]['id'])

    def test_bad_inventory_row_preserved_for_audit(self):
        r=c.inventory(dict(additions=[dict(name='book'),dict(foo='no noun')]),set())
        self.assertEqual(r[0]['outcome'],'pending');self.assertEqual(r[1]['outcome'],'deferred')

    def test_exact_identity_layout_and_unexpected_ids_cannot_replace_requested(self):
        bank={'@camera':dict(height_m=0.,points=dict(bottom=0.,center=0.,top=0.))}
        good=dict(attributes(),id='x');bad=dict(good,id='other')
        result,errors=c.layout_rows(dict(objects=[good,bad]),['x','y'],bank)
        self.assertFalse(result['x']['field_errors']);self.assertTrue(result['y']['field_errors']);self.assertTrue(errors)
        result,_=c.layout_rows(dict(objects=[good,good]),['x'],bank);self.assertFalse(result['x']['accepted'])
        result,_=c.layout_rows(dict(objects={'x':good}),['x'],bank);self.assertFalse(result['x']['field_errors'])

    def test_same_name_allowed_at_different_places_exact_duplicate_detected(self):
        a=self.obj('a',[0.,0.,-4.]);a['description']='chair';b=deepcopy(a);b['track_id']='b'
        self.assertEqual(c.exact_duplicate(b,[a]),'a')
        b['center_local_m']['value'][0]+=2.;self.assertIsNone(c.exact_duplicate(b,[a]))
        b['center_local_m']['value']=a['center_local_m']['value'][:];b['description']='plant'
        self.assertIsNone(c.exact_duplicate(b,[a]))

    def test_prefix_immutability_and_empty_observation(self):
        before,obs=self.states();after=deepcopy(before)
        after['objects'].append(self.obj('extra_000',[3.,1.,-4.]))
        self.assertTrue(c.preserve(before,after,obs,90.,[1024,768])['object_geometry_passed'])
        broken=deepcopy(after);broken['objects'][0]['center_local_m']['value'][0]+=.1
        with self.assertRaisesRegex(ValueError,'changed'):c.preserve(before,broken,obs,90.,[1024,768])
        broken=deepcopy(before);broken['objects'].pop()
        with self.assertRaises(ValueError):c.preserve(before,broken,obs,90.,[1024,768])


class Reply:
    def __init__(self,names=None,empty=False,missing=False,duplicate=False,repair=True,fail=None):
        self.calls=[];self.names=['book','plant'] if names is None else names;self.empty=empty;self.missing=missing;self.duplicate=duplicate;self.repair=repair;self.fail=fail
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem;scene=Path(path).parents[2]
        self.calls.append(dict(stage=stage,prompt=prompt,image=image))
        if stage==self.fail:raise RuntimeError('Synthetic provider failure')
        obs=read(scene/'observation/qwen/observer3d/G_obs.json');ref=obs['objects'][0]['track_id'] if obs['objects'] else '@camera'
        if stage=='content_inventory':
            value=dict(additions=[] if self.empty else [dict(name=n,contribution='Ordinary contents of chosen use',distinct_instance='Separate hidden instance') for n in self.names])
        elif stage=='content_layout':
            targets=json.loads(prompt.rsplit('\nFIXED_ADDITIONAL_INSTANCES: ',1)[1]);rows=[]
            for i,r in enumerate(targets):
                row=dict(attributes(ref,name=r['name'],along=-3.+i*6.),id=r['id'])
                if self.duplicate:
                    old=read(scene/'initial/G_full.json')['objects'][len(obs['objects'])]
                    ry=obs['objects'][0]['center_local_m']['value'][1] if obs['objects'] else 0.
                    row.update(size_m=old['intrinsic_size_m']['value'],along_m=old['center_local_m']['value'][0],
                        clearance_m=-old['center_local_m']['value'][2]-old['size_aabb_local_m']['value'][2]/2,
                        reference_y_point='center',target_y_point='center',vertical_offset_m=old['center_local_m']['value'][1]-ry)
                if self.missing and i==1:row.pop('size_m')
                rows.append(row)
            value=dict(objects=rows)
        elif stage.startswith('fields_'):
            value=dict(id='wrong_instance')
        elif stage.startswith('duplicate_'):
            value=dict(id=stage.removeprefix('duplicate_'),view_side='rear',along_m=3. if self.repair else 0.,clearance_m=7.7,yaw_deg=0.,size_m=[99,99,99])
        elif stage.startswith('category_'):value=dict(category_id=39,entity_kind='physical_object')
        else:raise AssertionError('Unexpected stage '+stage)
        write(Path(path).with_suffix('.json'),value);return value


class PipelineTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source
    def prepared(self):
        _,v1,sid=old_tests.PipelineTests.prepared(self,overlap=False)
        root=self.base/'contents';model.prepare(root,v1);return root,sid

    def test_append_actual_objects_fixed_prefix_and_resume_receipt(self):
        root,sid=self.prepared();client=Reply();r=model.generate(root,client)['records'][0]
        self.assertEqual(r['added_objects'],2,r);self.assertEqual(r['new'],r['prior_hidden']+2)
        scene=root/'scenes'/sid;before=model.initial(scene);after=read(scene/'completion/world_01/G_full.json')
        self.assertEqual(after['objects'][:len(before['objects'])],before['objects']);validate_graph(after)
        self.assertTrue((scene/'completion/world_01'/after['coordinate_program_audit']).is_file())
        self.assertNotIn('joint_placement_audit',after)
        self.assertTrue(all(x['image'] is None for x in client.calls));self.assertEqual(sum(x['stage']=='content_inventory' for x in client.calls),1)
        n=len(client.calls);model.generate(root,client);self.assertEqual(len(client.calls),n)
        p=scene/'completion/addition_audit.json';write(p,[])
        with self.assertRaisesRegex(ValueError,'Saved content completion changed'):model.generate(root,client)

    def test_same_type_extra_instances_retained_and_empty_inventory_identity(self):
        root,sid=self.prepared();r=model.generate(root,Reply(names=['chair','chair']))['records'][0]
        self.assertEqual(r['added_objects'],2)
        self.base=self.base/'next';self.base.mkdir();root,sid=self.prepared();client=Reply(empty=True)
        r=model.generate(root,client)['records'][0];self.assertEqual(r['added_objects'],0);self.assertEqual(len(client.calls),1)
        self.assertEqual(read(root/'scenes'/sid/'completion/world_01/G_full.json')['objects'],model.initial(root/'scenes'/sid)['objects'])

    def test_bad_numeric_instance_deferred_without_erasing_other_additions(self):
        root,sid=self.prepared();r=model.generate(root,Reply(missing=True))['records'][0]
        self.assertEqual(r['added_objects'],1,r);self.assertEqual(r['deferred_additions'],1);self.assertTrue(r['world_exported'])
        audit=read(root/'scenes'/sid/'completion/addition_audit.json')
        self.assertEqual([x['outcome'] for x in audit],['exported','deferred'])

    def test_taxonomy_exclusion_is_explicit_and_model_mapping_supported(self):
        root,sid=self.prepared();client=Reply(names=['rug','ceramic mug']);r=model.generate(root,client)['records'][0]
        self.assertEqual(r['excluded_additions'],1,r);self.assertEqual(r['added_objects'],1)
        self.assertTrue(any(x['stage'].startswith('category_') for x in client.calls))

    def test_exact_duplicate_fixed_same_object_without_size_change(self):
        root,sid=self.prepared();client=Reply(names=['table'],duplicate=True);r=model.generate(root,client)['records'][0]
        self.assertEqual(r['added_objects'],1,r)
        self.assertTrue(any(x['stage'].startswith('duplicate_') for x in client.calls))
        before=model.initial(root/'scenes'/sid);new=read(root/'scenes'/sid/'completion/world_01/G_full.json')['objects'][-1]
        self.assertEqual(new['intrinsic_size_m']['value'],before['objects'][len(model.observed(root/'scenes'/sid)['objects'])]['intrinsic_size_m']['value'])

    def test_backend_failure_retains_valid_original_world_and_nonzero_status(self):
        root,sid=self.prepared();r=model.generate(root,Reply(fail='content_layout'))
        self.assertEqual(r['status'],'partial_or_failed');self.assertTrue(r['records'][0]['world_exported']);self.assertTrue(r['records'][0]['backend_failed'])
        self.assertEqual(r['records'][0]['added_objects'],0);model.verify(root/'scenes'/sid)

    def test_real_visuals_hidden_bounds_labels_erp_and_added_ledger(self):
        root,sid=self.prepared();model.generate(root,Reply());r=model.report(root)
        self.assertEqual(r['added_objects'],2);self.assertFalse(r['manual_quality_verified'])
        self.assertTrue((root/'report/content_focus.html').exists())
        folders=[root/'report/content_focus'/sid/tag for tag in ('before','after')]
        self.assertEqual(read(folders[0]/'binding.json')['bounds'],read(folders[1]/'binding.json')['bounds'])
        labels=read(folders[1]/'labels.json');self.assertTrue(all(':' in x['label'] for x in labels))
        self.assertEqual(len({x['color'] for x in labels}),1)
        with Image.open(root/'report/comparison'/sid/'after/erp_overlay.png') as im:self.assertEqual(im.width,2*im.height)
        review=read(root/'report/content_review.json');review['records'][0]['manual_content']='uncertain'
        write(root/'report/content_review.json',review);prior=list((root/'report').rglob('*_render_*'));model.report(root)
        self.assertEqual(prior,list((root/'report').rglob('*_render_*')))
        self.assertEqual(read(root/'report/content_review.json')['records'][0]['manual_content'],'uncertain')

    def test_launcher_failure_propagation_and_partial_report(self):
        root,sid=self.prepared();bin_dir=self.base/'bin';bin_dir.mkdir();p=bin_dir/'srun'
        p.write_text('#!/usr/bin/env bash\nexit 17\n');p.chmod(0o755)
        env=dict(os.environ,PATH=str(bin_dir)+':'+os.environ['PATH'],CAUPANO_QWEN_PYTHON=sys.executable);env.pop('SLURM_JOB_ID',None)
        r=subprocess.run(['bash',str(model.SCRIPT),'resume',str(root)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        self.assertEqual(r.returncode,17,r.stdout[-1000:]);self.assertTrue((root/'report/comparison.html').exists())


if __name__=='__main__':unittest.main()
