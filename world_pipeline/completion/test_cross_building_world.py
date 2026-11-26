"""CPU metadata, synthetic providers and real saved-state export/render tests."""
from contextlib import ExitStack
from copy import deepcopy
import io
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from ..common import read, write, write_rows, sha
from . import cross_building_world as cross
from . import test_organized_local_world as fixtures
from .test_placement_program_world import Provider as InitialProvider
from .test_content_completion_world import Reply as ContentProvider


class Provider:
    def __init__(self):self.initial=InitialProvider();self.contents=ContentProvider()
    def ask(self,image,prompt,path,**kwargs):
        if Path(path).stem=='functional_intents':return dict(intents=[])
        if '/current/' in str(path):return self.contents.ask(image,prompt,path,**kwargs)
        return self.initial.ask(image,prompt,path,**kwargs)


class CrossTests(unittest.TestCase):
    setUp=fixtures.LocalWorldTests.setUp
    source=fixtures.LocalWorldTests.source

    def candidates(self):
        rows=[]
        for b in ('seen','newA','newB'):
            archive=self.base/(b+'.zip')
            with zipfile.ZipFile(archive,'w') as z:
                for i in range(3):
                    view=f'view{i}';member=f'{b}//matterport_skybox_images/{view}_skybox2_sami.jpg'
                    image=Image.new('RGB',(1024,1024),(30*i,60*len(rows)%255,91));buf=io.BytesIO();image.save(buf,format='JPEG')
                    z.writestr(member,buf.getvalue())
                    rows.append(dict(id=b+'_'+view,scene_id=b,source_view_id=view,split='val',
                        caption='DO NOT CONDITION ON FULL PANORAMA CAPTION',image='DO NOT OPEN GT',
                        local_condition=dict(archive=str(archive),member=member,face_index=2)))
        p=self.base/'candidates.jsonl';write_rows(p,rows);return p

    def tiny_plan(self):
        manifest=self.candidates();source=self.base/'candidate';source.mkdir();write(source/'suite.json',dict(local_model='fixture'))
        output=self.base/'registered';(output/'old').mkdir(parents=True);write(output/'old/suite.json',dict(scenes=[dict(id='seen_old')]))
        def prepare(root,inputs):
            root.mkdir(parents=True)
            records=read_rows(inputs);write(root/'suite.json',dict(local_model='fixture',seed=3407,
                scenes=[dict(id=s['id'],hfov=s['hfov_degrees'],image_sha256=s['local_sha256'],split=s['split']) for s in records]))
        self.stack.enter_context(patch.object(cross.review,'freeze',return_value={}))
        self.stack.enter_context(patch.object(cross.review,'verify_frozen',return_value=None))
        self.stack.enter_context(patch.object(cross.evaluation,'bound_sources',return_value={}))
        self.stack.enter_context(patch.object(cross.observer,'prepare',prepare))
        self.stack.enter_context(patch.object(cross.observer,'check_run',lambda root:read(root/'suite.json')))
        root=self.base/'plan';cross.plan(root,manifest,source,views=2,outputs=output)
        return root

    def test_new_buildings_balanced_frozen_selection_and_no_GT_conditioning(self):
        root=self.tiny_plan();cfg,selected=cross.check(root)
        self.assertEqual(cfg['buildings'],['newA','newB']);self.assertEqual(len(selected),4)
        self.assertTrue(all('caption' not in s and 'image' not in s for s in selected))
        self.assertEqual(len({s['source_view_id'] for s in selected if s['building']=='newA'}),2)
        self.assertFalse(cfg['full_panorama_opened']);self.assertFalse(cfg['full_caption_used'])
        report=read(root/'results.json');self.assertEqual(report['scheduled'],4);self.assertEqual(report['final_worlds'],0)
        self.assertIsNone(report['semantic_pass_rate']);self.assertTrue(all(r['manual']['overall'] is None for r in report['records']))
        p=Path(selected[0]['local_rgb']);p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'RGB changed'):cross.check(root)

    def test_shortage_and_seen_building_not_silently_reused(self):
        candidates=cross.candidate_rows(self.candidates());registered=dict(ids=[],buildings=['seen'])
        with self.assertRaisesRegex(ValueError,'only 0'):cross.grouped_candidates(candidates,registered,2,buildings=['seen'])
        with self.assertRaisesRegex(ValueError,'requested 4'):cross.grouped_candidates(candidates,registered,4)
        a=cross.grouped_candidates(candidates,registered,2);b=cross.grouped_candidates(list(reversed(candidates)),registered,2)
        self.assertEqual(a,b)

    def test_review_denominator_and_source_tampering(self):
        root=self.tiny_plan();manual=read(root/'manual_review.json');manual.pop();write(root/'manual_review.json',manual)
        with self.assertRaisesRegex(ValueError,'retain all'):cross.report(root,render=False)

    def test_full_pipeline_failed_view_isolation_and_final_only_render(self):
        source,sid=self.source();b=sid.split('_')[0];root=self.base/'cross';obsroot=root/'buildings'/b/'observations'
        shutil.copytree(source,obsroot)
        cfg=dict(buildings=[b],local_model=read(source/'suite.json')['local_model'],policy='unseen')
        selected=[dict(id=sid,building=b,local_rgb=str(obsroot/'scenes'/sid/'observation/input.png'),hfov_degrees=90),
                  dict(id=b+'_missing',building=b,local_rgb=str(obsroot/'scenes'/sid/'observation/input.png'),hfov_degrees=90)]
        suite=read(obsroot/'suite.json');extra=deepcopy(suite['scenes'][0]);extra['id']=selected[1]['id'];suite['scenes'].append(extra);write(obsroot/'suite.json',suite)
        write(root/'manual_review.json',[dict(scene=s['id'],**{k:None for k in cross.RATINGS}) for s in selected])
        with patch.object(cross,'check',return_value=(cfg,selected)),patch.object(cross.observer,'check_run',return_value=suite):
            provider=Provider();result=cross.generate(root,b,provider)
            self.assertEqual(result['status'],'partial_or_failed');self.assertTrue(result['records'][0]['world_exported'],result)
            self.assertFalse(result['records'][1]['world_exported']);self.assertEqual(result['records'][1]['phase'],'observation')
            summary=cross.report(root)
            self.assertEqual(summary['scheduled'],2);self.assertEqual(summary['final_worlds'],1)
            page=(root/'index.html').read_text();self.assertNotIn('before/',page);self.assertNotIn('after/',page)
            gallery=root/'gallery'/b/sid
            for f in ('local_rgb.png','layout_xz.png','scene_3d.html','erp_overlay.png','direction_projections.png','labels.json'):
                self.assertTrue((gallery/f).exists(),f)
            labels=read(gallery/'labels.json');self.assertTrue(any('39:' in r['label'] for r in labels if r['mapped']))
            calls=len(provider.initial.calls)+len(provider.contents.calls)
            again=cross.generate(root,b,provider);self.assertTrue(again['records'][0]['world_exported'])
            self.assertEqual(calls,len(provider.initial.calls)+len(provider.contents.calls))
            c=cross.view_root(root,selected[0])/'current/scenes'/sid/'completion/content_inventory.json';write(c,dict(tampered=True))
            with self.assertRaisesRegex(ValueError,'changed'):cross.report(root,render=False)

    def test_launcher_keeps_infrastructure_exit_and_continues_other_buildings(self):
        root=self.base/'launch';root.mkdir();write(root/'plan.json',dict(kind=cross.KIND,buildings=['A','B']))
        fake=self.base/'python';journal=self.base/'journal'
        fake.write_text('#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\na=sys.argv[1:]\n'
            +'with Path('+repr(str(journal))+').open("a") as f:f.write(" ".join(a)+"\\n")\n'
            +'if "list-buildings" in a:print("A\\nB")\n'
            +'if "observer2d" in a and any("/buildings/A/" in x for x in a):sys.exit(17)\n')
        fake.chmod(0o755)
        env=dict(os.environ,CAUPANO_QWEN_PYTHON=str(fake),CAUPANO_WILDDET_PYTHON=str(fake),SLURM_JOB_ID='fixture',CUDA_VISIBLE_DEVICES='0')
        result=subprocess.run(['/bin/bash',str(cross.SCRIPT),'resume',str(root)],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode,17,result.stdout)
        commands=journal.read_text().splitlines();self.assertTrue(any('observer2d' in x and '/buildings/B/' in x for x in commands))
        self.assertFalse(any('observer3d' in x and '/buildings/A/' in x for x in commands))
        self.assertTrue(any('final-check' in x for x in commands))


def read_rows(path):
    from ..common import rows
    return rows(path)


if __name__=='__main__':unittest.main()
