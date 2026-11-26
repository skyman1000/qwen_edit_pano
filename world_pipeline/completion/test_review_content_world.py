"""Read-only review and evaluation orchestration; synthetic CPU replies only."""
from copy import deepcopy
import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest
from unittest.mock import patch

from PIL import Image

from ..common import read,write,write_rows,sha
from . import review_content_world as review
from . import test_content_completion_world as fixture
from . import test_organized_local_world as observations


class ReviewTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self):
        source,sid=fixture.PipelineTests.prepared(self)
        review.model.generate(source,fixture.Reply())
        return source,sid

    def tiny_plan(self):
        source,sid=self.prepared();manifest=self.base/'new_inputs.jsonl';items=[]
        for i,color in enumerate(('red','green')):
            path=self.base/('new_'+str(i)+'.png');Image.new('RGB',(32,32),color).save(path)
            items.append(dict(id='freshhouse'+str(i)+'_view001',split='val',local_rgb=str(path),local_sha256=sha(path),hfov_degrees=90))
        write_rows(manifest,items);registry=self.base/'registry';registry.mkdir()
        v1=Path(read(source/review.model.META)['source']);original=review.evaluation.create_plan
        def tiny(plan,count):return original(plan,candidates=manifest,development=v1,count=count,outputs=registry)
        root=self.base/'validation'
        with patch.object(review.evaluation,'create_plan',tiny):review.plan(root,source,count=2)
        return root,source

    def test_proxy_evidence_does_not_label_semantic_pass(self):
        a=dict(center_local_m=dict(value=[0.,.65,0.]),size_aabb_local_m=dict(value=[.2,.1,.2]))
        b=dict(center_local_m=dict(value=[0.,0.,0.]),size_aabb_local_m=dict(value=[1.,1.2,1.]))
        evidence=review.box_evidence(a,b)
        self.assertAlmostEqual(evidence['camera_Y_bottom_a_minus_top_b_m'],0.)
        self.assertTrue(evidence['proxy_only_not_gravity_support_or_mesh_collision'])
        self.assertNotIn('semantics_passed',evidence)
        a['center_local_m']['value']=[4.,.65,0.]
        self.assertGreater(review.box_evidence(a,b)['aabb_minimum_gap_m'],3.)

    def test_audit_preserves_source_and_snapshots_detect_changes(self):
        source,sid=self.prepared();scene=source/'scenes'/sid
        before={str(p):sha(p) for p in review.model.output_files(scene)}
        root=self.base/'audit';r=review.audit(root,source)
        self.assertEqual(r['added'],2);self.assertIsNone(r['human_quality_pass_rate'])
        self.assertEqual(before,{str(p):sha(p) for p in review.model.output_files(scene)})
        snapshot=read(root/'frozen_candidate.json');review.verify_frozen(snapshot)
        self.assertNotIn('file://',(root/'index.html').read_text())
        target=scene/'completion/content_inventory.json';write(target,dict(tampered=True))
        with self.assertRaisesRegex(ValueError,'Frozen candidate'):review.verify_frozen(snapshot)

    def test_plan_keeps_denominator_and_unreviewed_fields(self):
        root,source=self.tiny_plan();r=review.evaluation_report(root)
        self.assertEqual(r['scheduled'],2);self.assertEqual(r['final_worlds'],0);self.assertEqual(r['manual_fully_reviewed'],0)
        _,items=review.check_plan(root);self.assertEqual(len(items),2)
        manual=read(root/'manual_review.json');manual[0]['overall']='pass';write(root/'manual_review.json',manual)
        self.assertEqual(review.evaluation_report(root)['manual_fully_reviewed'],0)
        manual[0]['overall']='yes';write(root/'manual_review.json',manual)
        with self.assertRaisesRegex(ValueError,'Ratings'):review.evaluation_report(root)

    def test_launcher_stops_at_failed_stage_retains_exit_and_all_inputs(self):
        root,source=self.tiny_plan();bin_dir=self.base/'bin';bin_dir.mkdir();journal=self.base/'calls.txt'
        fake=bin_dir/'bash';fake.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> '+shlex.quote(str(journal))+'\nexit 17\n');fake.chmod(0o755)
        env=dict(os.environ,PATH=str(bin_dir)+':'+os.environ['PATH'],CAUPANO_QWEN_PYTHON=sys.executable)
        result=subprocess.run(['/bin/bash',str(review.SCRIPT),'resume',str(root)],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode,17,result.stdout[-2000:])
        self.assertEqual(journal.read_text().splitlines(),['qwen_edit_pano/scripts/validate_placement_world25.sh'])
        self.assertEqual(read(root/'results.json')['scheduled'],2);self.assertTrue((root/'index.html').exists())
        self.assertFalse((root/'horizontal').exists());self.assertFalse((root/'contents').exists())


if __name__=='__main__':unittest.main()
