"""CPU isolation and saved-reply replays. Never claims fresh GPU generation."""
from copy import deepcopy
import math
import os
from pathlib import Path
import subprocess
import unittest

from ..common import ROOT, read, write, sha
from . import context_world_state as model
from . import context_world_contracts as contract
from . import test_organized_local_world as fixtures

BASELINE = ROOT / 'qwen_edit_pano/outputs/referenced_validation10_continued_20261108_222545_8l891j/worlds'
FAILED = ROOT / 'qwen_edit_pano/outputs/visual_semantic_world_completion_20261109_094009_AMNn2h'
POOL = 'x8F5xyUWy9e_ca2525d9ecd14dba84c49be763f20adb'


def attributes(ref='@camera', name='chair', along=1.):
    return dict(name=name, size_m=[.6, .9, .6], view_side='rear', along_m=along,
                clearance_m=2., yaw_deg=0., vertical_ref_id=ref,
                reference_y_point='bottom', target_y_point='bottom', vertical_offset_m=0.)


class Provider:
    def __init__(self, duplicate=False, fix_duplicate=True, missing=False, excluded=False, empty=False):
        self.duplicate=duplicate; self.fix_duplicate=fix_duplicate; self.missing=missing
        self.excluded=excluded; self.empty=empty; self.calls=[]

    def ask(self, image, prompt, path, **kwargs):
        path=Path(path); stage=path.stem; scene=path.parents[2]
        observed=read(scene/'observation/qwen/observer3d/G_obs.json')
        ref=observed['objects'][0]['track_id'] if observed['objects'] else '@camera'
        self.calls.append(dict(stage=stage,visual=image is not None,prompt=prompt))
        self.assert_routing(stage,image)
        if stage=='scene_context':
            value=dict(scene_use='plausible residential use',unseen_organization='one coherent hidden reading and storage continuation')
        elif stage=='joint_hidden_objects':
            rows=[attributes(ref),attributes(ref,'chair' if self.duplicate else 'bookshelf',1. if self.duplicate else -2.)]
            if self.missing: rows[1]['vertical_ref_id']='absent-reference'
            if self.excluded: rows.insert(1,dict(name='rug'))
            value=dict(new_objects=[] if self.empty else rows)
        elif stage.startswith('fields_'):
            value=dict(vertical_ref_id=ref,size_m=[99.,99.,99.],along_m=999.)
        elif stage=='duplicate_placement_refinement':
            value=dict(objects=[dict(id='new_001',view_side='rear',along_m=-2.,clearance_m=2.,yaw_deg=0.,
                size_m=[99.,99.,99.],vertical_offset_m=99.)]) if self.fix_duplicate else dict(objects=[])
        elif stage.startswith('category_'): value=dict(category_id=39)
        else: raise AssertionError('Unexpected request '+stage)
        write(path.with_suffix('.json'),value);return value

    @staticmethod
    def assert_routing(stage,image):
        if stage.startswith('scene_context'):
            if image is None: raise AssertionError('Functional context requires the original RGB')
        elif image is not None: raise AssertionError('Hidden inventory and corrections must not receive RGB')


class Replay(Provider):
    """Only saved old responses + explicit synthetic duplicate correction."""
    def ask(self,image,prompt,path,**kwargs):
        path=Path(path);stage=path.stem;sid=path.parents[2].name
        self.assert_routing(stage,image)
        self.calls.append(dict(stage=stage,visual=image is not None,prompt=prompt))
        folder=BASELINE/'scenes'/sid/'completion'
        source=folder/'calls'/(stage+'.json')
        if source.exists():value=read(source)
        elif stage=='duplicate_placement_refinement':
            if sid!=POOL:raise AssertionError('Unexpected duplicate case '+sid)
            value=dict(objects=[dict(id='new_003',view_side='rear',along_m=2.,clearance_m=1.4,yaw_deg=0.)])
        else:raise AssertionError('Saved replay must not invent another response: '+str(source))
        write(path.with_suffix('.json'),value);return value


class ContractTests(unittest.TestCase):
    def test_periodic_angles_preserve_direction_and_never_rotate_front_to_side(self):
        for value in (-450.,-90.,270.,630.):
            self.assertEqual(contract.canonical_angle(value),-90.)
        self.assertEqual(contract.canonical_angle(0.),0.)
        self.assertAlmostEqual(math.sin(math.radians(270.)),math.sin(math.radians(contract.canonical_angle(270.))))

    def test_yaw_normalization_keeps_full_geometry(self):
        bank=contract.reference_bank(dict(objects=[]))
        a,_,audit=contract.realize(dict(attributes(),yaw_deg=270.),bank,90.)
        b,_,_=contract.realize(dict(attributes(),yaw_deg=-90.),bank,90.)
        self.assertEqual(a,b);self.assertFalse(audit['angle_representation']['rotation_changed'])

    def test_object_body_dictionary_backoff(self):
        self.assertEqual(contract.name_review('wooden coat rack')['category_id'],31)
        self.assertEqual(contract.name_review('coat')['category_id'],38)
        self.assertEqual(contract.name_review('rug')['status'],'excluded')

    def test_real_old_pool_duplicate_detected_without_type_deduplication(self):
        observed=read(BASELINE/'scenes'/POOL/'observation/qwen/observer3d/G_obs.json')
        bank=contract.reference_bank(observed)
        records=contract.proposal(read(BASELINE/'scenes'/POOL/'completion/calls/joint_hidden_objects.json'),bank)['records']
        self.assertEqual(len(records),6)
        self.assertEqual(contract.duplicate_pairs(records,bank,90.),[['new_002','new_003']])

    def test_duplicate_patch_preserves_size_y_identity_and_untargeted_objects(self):
        bank=contract.reference_bank(dict(objects=[]))
        records=contract.proposal(dict(new_objects=[attributes(),attributes()]),bank)['records']
        before=deepcopy(records)
        audit=contract.duplicate_updates(dict(objects=[dict(id='new_001',along_m=-3.,size_m=[99,99,99],name='unrelated')]),
            ['new_001'],records,bank,90.)
        self.assertEqual(records[0],before[0]);self.assertEqual(records[1]['name'],'chair')
        self.assertEqual(records[1]['accepted'],dict(before[1]['accepted'],along_m=-3.))
        self.assertEqual(len(audit['changes']),1)

    def test_duplicate_invalid_patch_keeps_original_fields(self):
        bank=contract.reference_bank(dict(objects=[]))
        records=contract.proposal(dict(new_objects=[attributes(),attributes()]),bank)['records'];before=deepcopy(records)
        audit=contract.duplicate_updates(dict(objects=[dict(id='new_001',clearance_m=-2.)]),['new_001'],records,bank,90.)
        self.assertEqual(records,before);self.assertTrue(audit['errors'])

    def test_failed_visual_proposals_do_not_become_hidden_objects_by_default(self):
        bank=contract.reference_bank(dict(objects=[]));count=0
        for s in read(FAILED/'suite.json')['scenes']:
            raw=read(FAILED/'scenes'/s['id']/'completion/calls/joint_hidden_objects.json')
            result=contract.proposal(raw,bank)['records'];count+=len(result)
            self.assertTrue(all('view_side' in r['field_errors'] for r in result))
            self.assertTrue(all('vertical_ref_id' in r['field_errors'] for r in result))
        self.assertEqual(count,23)


class PipelineTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source

    def prepared(self,empty=False):
        source,sid=self.source()
        if empty:
            obs=source/'scenes'/sid/'observation/qwen'
            for name in ('observer2d/G_2d.json','observer3d/G_obs.json'):
                p=obs/name;g=read(p);g['objects']=[];write(p,g)
            p=obs/'observer3d/config.json';g=read(p);g['source_sha256']=sha(obs/'observer2d/G_2d.json');write(p,g)
        root=self.base/'run';model.prepare(root,source);return root,sid

    def test_empty_observation_uses_image_only_for_context_and_passes_F_to_inventory(self):
        root,sid=self.prepared(empty=True);provider=Provider();result=model.generate(root,provider)['records'][0]
        self.assertTrue(result['world_exported']);self.assertEqual(result['observed'],0)
        self.assertEqual([r['stage'] for r in provider.calls if r['visual']],['scene_context'])
        self.assertIn('hidden reading and storage continuation',next(r['prompt'] for r in provider.calls if r['stage']=='joint_hidden_objects'))
        self.assertFalse(any(r['stage']=='duplicate_placement_refinement' for r in provider.calls))

    def test_observed_objects_unchanged_and_resume_does_not_requery(self):
        root,sid=self.prepared();p=Provider();model.generate(root,p)
        original=read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')['objects']
        state=read(root/'scenes'/sid/'completion/world_01/G_full.json')
        self.assertEqual(state['objects'][:len(original)],original)
        n=len(p.calls);model.generate(root,p);self.assertEqual(len(p.calls),n)
        self.assertEqual(len(list((root/'scenes'/sid/'completion').glob('world_*'))),1)

    def test_field_repair_is_text_only_and_freezes_already_valid_attributes(self):
        root,sid=self.prepared();provider=Provider(missing=True);result=model.generate(root,provider)['records'][0]
        self.assertTrue(result['world_exported'])
        record=read(root/'scenes'/sid/'completion/proposal_audit.json')[1]
        self.assertEqual(record['accepted']['along_m'],-2.)
        self.assertEqual(record['accepted']['size_m'],[.6,.9,.6])
        self.assertFalse(next(r['visual'] for r in provider.calls if r['stage'].startswith('fields_')))

    def test_one_targeted_duplicate_correction_preserves_all_instances(self):
        root,sid=self.prepared();provider=Provider(duplicate=True);r=model.generate(root,provider)['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['new'],2);self.assertEqual(r['duplicate_body_pairs'],[])
        self.assertEqual(sum(c['stage']=='duplicate_placement_refinement' for c in provider.calls),1)
        audit=read(root/'scenes'/sid/'completion/world_01/targeted_refinement.json')
        self.assertEqual([c['id'] for c in audit['changes']],['new_001'])

    def test_persistent_duplicate_retains_diagnostic_objects_without_full_success(self):
        root,sid=self.prepared();r=model.generate(root,Provider(duplicate=True,fix_duplicate=False))['records'][0]
        self.assertFalse(r['world_exported']);self.assertEqual(r['new'],2)
        self.assertTrue((root/'scenes'/sid/'completion/world_01/G_diagnostic.json').exists())
        self.assertFalse((root/'scenes'/sid/'completion/world_01/G_full.json').exists())

    def test_known_outside_category_keeps_other_ids_and_no_inventory_regeneration(self):
        root,sid=self.prepared();provider=Provider(excluded=True);r=model.generate(root,provider)['records'][0]
        self.assertTrue(r['world_exported']);self.assertEqual(r['excluded_ids'],['new_001'])
        self.assertEqual(sum(c['stage']=='joint_hidden_objects' for c in provider.calls),1)

    def test_empty_proposal_does_not_trigger_forced_furniture(self):
        root,sid=self.prepared(empty=True);provider=Provider(empty=True);r=model.generate(root,provider)['records'][0]
        self.assertEqual(r['new'],0);self.assertFalse(r['world_exported'])
        self.assertEqual(len(provider.calls),2)

    def test_all_nine_saved_old_proposals_replay_without_rejecting_valid_geometry(self):
        root=self.base/'replay';model.prepare(root,BASELINE)
        provider=Replay();result=model.generate(root,provider)
        self.assertEqual(result['status'],'complete_needs_review',result)
        self.assertEqual(sum(r['new'] for r in result['records']),40)
        self.assertTrue(all(r['unresolved']==0 and r['observed_preserved'] for r in result['records']))
        self.assertEqual(sum(c['stage']=='joint_hidden_objects' for c in provider.calls),9)

    def test_real_visualization_handles_empty_O_and_expected_colors(self):
        from PIL import Image
        root,sid=self.prepared(empty=True);model.generate(root,Provider());model.report(root)
        folder=root/'report'/sid/'views';labels=read(folder/'labels.json')
        self.assertTrue(all(r['color']=='#e88c13' and not r['visible'] for r in labels))
        with Image.open(folder/'erp_overlay.png') as im:self.assertEqual(im.width,2*im.height)
        self.assertTrue((folder/'scene_3d.html').exists())

    def test_launcher_keeps_failed_gpu_launch_code_and_writes_report(self):
        root,_=self.prepared();fake=self.base/'bin';fake.mkdir();args=self.base/'args'
        (fake/'srun').write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAUPANO_TEST_SRUN_ARGS"\nexit 17\n');(fake/'srun').chmod(0o755)
        env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH'],CAUPANO_TEST_SRUN_ARGS=str(args));env.pop('SLURM_JOB_ID',None)
        r=subprocess.run(['/bin/bash',str(model.SCRIPT),'resume',str(root)],cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(r.returncode,17,r.stdout)
        self.assertIn('qwen_edit_pano.world_pipeline.completion.context_world_state',args.read_text().splitlines())
        self.assertTrue((root/'report/results.json').exists())

    def test_launcher_distinguishes_diagnostic_exit_one_from_launch_failure(self):
        root,_=self.prepared();model.generate(root,Provider(duplicate=True,fix_duplicate=False))
        fake=self.base/'bin';fake.mkdir()
        (fake/'srun').write_text('#!/bin/bash\nexit 1\n');(fake/'srun').chmod(0o755)
        env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH']);env.pop('SLURM_JOB_ID',None)
        result=subprocess.run(['/bin/bash',str(model.SCRIPT),'resume',str(root)],cwd=ROOT,env=env,
            text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode,1,result.stdout)
        self.assertIn('phase=completion_partial_or_failed',result.stdout)
        self.assertIn('diagnostic_only',result.stdout)
        self.assertIn('exact duplicate bodies',result.stdout)
        self.assertEqual(read(root/'report/results.json')['retained_new_including_diagnostics'],2)


if __name__=='__main__':unittest.main()
