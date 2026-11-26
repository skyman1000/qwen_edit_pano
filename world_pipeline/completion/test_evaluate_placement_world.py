"""CPU protocol tests; synthetic observations/replies are not new model results."""
from copy import deepcopy
from html.parser import HTMLParser
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from PIL import Image

from ..common import ROOT, read, rows, write, write_rows, sha
from . import evaluate_placement_world as run
from .test_placement_program_world import Provider
from . import test_organized_local_world as fixtures


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT/'research/audits', prefix='selection_CPU_')
        self.addCleanup(self.temp.cleanup); self.base = Path(self.temp.name)
        self.candidates = []
        for i in range(9):
            p = self.base/f'{i}.png'; Image.new('RGB',(12,12),(i*20,0,0)).save(p)
            self.candidates.append(dict(id=f'house{i%3}_pano{i}', split='val', local_rgb=str(p),
                local_sha256=sha(p), hfov_degrees=90.))

    def test_balanced_prespecified_order_is_independent_of_manifest_order(self):
        a, _ = run.select_inputs(self.candidates,set(),set(),6,3407)
        b, _ = run.select_inputs(list(reversed(self.candidates)),set(),set(),6,3407)
        self.assertEqual(a,b)
        self.assertEqual(sorted(__import__('collections').Counter(r['building'] for r in a).values()),[2,2,2])

    def test_excludes_registered_ids_pixels_and_nonval_without_replacement(self):
        rows = deepcopy(self.candidates); rows[0]['split']='train'
        selected, available = run.select_inputs(rows,{rows[1]['id']},{run.pixel_digest(rows[2]['local_rgb'])},6,3407)
        self.assertEqual(available,6)
        self.assertTrue(set(r['id'] for r in selected).isdisjoint(r['id'] for r in rows[:3]))
        with self.assertRaisesRegex(ValueError,'no silent reuse'):
            run.select_inputs(rows,{rows[1]['id']},{run.pixel_digest(rows[2]['local_rgb'])},7,3407)

    def test_duplicate_pixel_and_id_are_not_two_independent_samples(self):
        extra = dict(self.candidates[0],id='another_house_same_pixels')
        _, available = run.select_inputs(self.candidates+[extra],set(),set(),9,3407)
        self.assertEqual(available,9)
        with self.assertRaisesRegex(ValueError,'Duplicate IDs'):
            run.select_inputs(self.candidates+[self.candidates[0]],set(),set(),1,3407)

    def test_changed_image_or_invalid_camera_fails_before_selection(self):
        Image.new('RGB',(12,12),'white').save(self.candidates[0]['local_rgb'])
        with self.assertRaisesRegex(ValueError,'RGB missing or changed'):
            run.select_inputs(self.candidates,set(),set(),1,3407)
        bad = deepcopy(self.candidates[1:]); bad[0]['hfov_degrees']=float('nan')
        with self.assertRaisesRegex(ValueError,'Invalid HFOV'):
            run.select_inputs(bad,set(),set(),1,3407)


class EvaluationTests(unittest.TestCase):
    setUp = fixtures.LocalWorldTests.setUp

    def prepared(self):
        excluded = {s['id'] for s in read(run.DEVELOPMENT/'suite.json')['scenes']}
        selected = [r for r in rows(run.INPUTS) if r['split']=='val' and r['id'] not in excluded][:3]
        inputs = self.base/'inputs.jsonl'; write_rows(inputs, selected)
        plan = self.base/'plan'; run.create_plan(plan, inputs, count=3, outputs=self.base/'empty_registry')
        root = self.base/'evaluation'; run.prepare(root, plan)
        return root, rows(plan/'inputs.jsonl')

    def observations(self,root,selected,failed=(2,)):
        source = read(run.DEVELOPMENT/'suite.json')['scenes']
        for i,sample in enumerate(selected):
            sid=sample['id']; target=root/'observations/scenes'/sid/'observation'
            if i in failed:
                dest=target/'qwen/observer2d';dest.mkdir(parents=True)
                write(dest/'summary.json',dict(status='failed',error='CONTROLLED CPU FIXTURE: observer schema failure'))
            else:
                # Rebound saved state for transport testing, not measured from this RGB.
                src=run.DEVELOPMENT/'scenes'/source[i%2]['id']/'observation'
                for phase in ('observer2d','observer3d'):
                    shutil.copytree(src/'qwen'/phase,target/'qwen'/phase)
                for name in ('observer2d/G_2d.json','observer3d/G_obs.json'):
                    path=target/'qwen'/name; value=read(path);value['id']=sid;write(path,value)
                path=target/'qwen/observer3d/config.json';value=read(path)
                value.update(source_sha256=sha(target/'qwen/observer2d/G_2d.json'),
                             image_sha256=sha(target/'input.png'),hfov=sample['hfov_degrees'])
                write(path,value)
            for phase in ('observer2d','observer3d'):
                status=('failed' if phase=='observer2d' else 'blocked_dependency') if i in failed else 'complete'
                write(root/'observations/phase_records'/f'{sid}_{phase}_qwen.json',dict(status=status))

    def test_prepare_preserves_pending_denominator_and_manual_unreviewed(self):
        root, selected=self.prepared();result=read(root/'evaluation_results.json')
        self.assertEqual((result['scheduled_views'],result['observation_pending'],result['upstream_blocked']),(3,3,0))
        self.assertEqual(result['manual_overall']['None'],3)
        self.assertTrue(all(r['completion']['status']=='observation_pending' for r in result['records']))
        self.assertFalse((root/'worlds').exists())

    def test_partial_observation_batch_continues_empty_and_nonempty_inputs(self):
        root,selected=self.prepared();self.observations(root,selected)
        result=run.stage_worlds(root);self.assertEqual(result['eligible_observations'],2)
        self.assertEqual(result['upstream_blocked'],1)
        run.model.generate(root/'worlds',Provider())
        result=run.report(root,render=False)
        self.assertEqual((result['scheduled_views'],result['exported_worlds']),(3,2))
        self.assertEqual(result['empty_observations'],1)
        self.assertEqual(result['end_to_end_export_rate'],2/3)
        self.assertEqual(result['conditional_export_rate'],1.)
        self.assertEqual(run.final_exit(result),3)
        failed=next(r for r in read(root/'evaluation_results.json')['records'] if not r['eligible'])
        self.assertEqual(failed['completion']['status'],'blocked_upstream')
        self.assertFalse((root/'worlds/scenes'/failed['scene']).exists())

    def test_staging_rejects_unfinished_phase_and_archives_interrupted_prepare(self):
        root,selected=self.prepared();self.observations(root,selected)
        marker=root/'observations/phase_records'/f'{selected[0]["id"]}_observer3d_qwen.json'
        data=marker.read_bytes();marker.unlink()
        with self.assertRaisesRegex(ValueError,'unfinished'):
            run.stage_worlds(root)
        marker.write_bytes(data)
        partial=root/'eligible_observations';partial.mkdir();(partial/'evidence.txt').write_text('keep interrupted staging')
        run.stage_worlds(root)
        self.assertEqual((root/'incomplete_staging/attempt_001/eligible_observations/evidence.txt').read_text(),'keep interrupted staging')
        self.assertEqual(run.stage_worlds(root)['status'],'existing_frozen_staging_verified')

    def test_all_failed_never_creates_a_fake_world(self):
        root,selected=self.prepared();self.observations(root,selected,failed=(0,1,2))
        run.stage_worlds(root);result=run.report(root,render=False)
        self.assertEqual(result['exported_worlds'],0);self.assertEqual(result['eligible_observations'],0)
        self.assertFalse((root/'worlds').exists());self.assertEqual(run.final_exit(result),3)

    def test_frozen_observations_and_manual_denominator_cannot_silently_change(self):
        root,selected=self.prepared();self.observations(root,selected);run.stage_worlds(root)
        p=root/'observations/scenes'/selected[0]['id']/'observation/qwen/observer3d/G_obs.json'
        before=p.read_bytes();p.write_bytes(before+b' ')
        with self.assertRaisesRegex(ValueError,'Frozen observation changed'):
            run.check(root)
        p.write_bytes(before)
        write(root/'manual_review.json',read(root/'manual_review.json')[:-1])
        with self.assertRaisesRegex(ValueError,'every scheduled view'):
            run.report(root,render=False)

    def test_false_export_of_changed_observed_prefix_is_rejected(self):
        root,selected=self.prepared();self.observations(root,selected);run.stage_worlds(root)
        run.model.generate(root/'worlds',Provider())
        row=next(r for r in run.classify(root,read(root/'observations/suite.json')) if r['observed'])
        p=root/'worlds/scenes'/row['scene']/'completion/world_01/G_full.json';g=read(p);g['objects'].pop(0);write(p,g)
        result=run.report(root,render=False)
        self.assertEqual(result['exported_worlds'],1);self.assertEqual(run.final_exit(result),1)
        self.assertTrue(any(r['completion']['status']=='invalid_export' for r in read(root/'evaluation_results.json')['records']))

    def test_all_valid_renders_observed_vs_completed_with_no_broken_local_links(self):
        root,selected=self.prepared();self.observations(root,selected,failed=())
        run.stage_worlds(root);client=Provider();run.model.generate(root/'worlds',client)
        count=len(client.calls);run.model.generate(root/'worlds',client);self.assertEqual(len(client.calls),count)
        result=run.report(root);self.assertEqual(run.final_exit(result),0)
        self.assertEqual(result['manual_overall']['None'],3)
        self.assertEqual(result['new_objects'],6)
        broken=[]
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                for name,value in attrs:
                    if name in ('href','src') and value and not value.startswith(('http:','https:','data:','#','javascript:')):
                        if not (current.parent/value.split('#')[0]).exists():broken.append((str(current),value))
        for current in root.rglob('*.html'):Links().feed(current.read_text())
        self.assertEqual(broken,[])
        page=(root/'worlds/report/comparison.html').read_text()
        self.assertNotIn('默认九图是开发回归子集',page)
        self.assertIn('左侧为冻结局部观测',page)
        with Image.open(root/'worlds/report'/selected[0]['id']/'views/erp_overlay.png') as im:
            self.assertEqual(im.width,2*im.height)

    def test_launcher_preserves_srun_error_and_reports_original_schedule(self):
        root,_=self.prepared();fake=self.base/'bin';fake.mkdir();args=self.base/'args'
        (fake/'srun').write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAUPANO_TEST_SRUN_ARGS"\nexit 17\n')
        (fake/'srun').chmod(0o755)
        env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH'],CAUPANO_TEST_SRUN_ARGS=str(args))
        env.pop('SLURM_JOB_ID',None)
        result=subprocess.run(['/bin/bash',str(run.SCRIPT),'resume',str(root)],cwd=ROOT,env=env,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        self.assertEqual(result.returncode,17,result.stdout)
        self.assertIn('observer2d',args.read_text().splitlines())
        self.assertEqual(read(root/'evaluation_results.json')['scheduled_views'],3)


if __name__=='__main__':
    unittest.main()
