"""CPU tests for reporting completed worlds and coupled execution; no inference."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT, read, sha, write
from . import functional_pano_world_v6 as model
from . import functional_pano_reporting_v1 as reporting
from . import test_functional_pano_v6 as fixtures
from . import test_anchored_scm_v1 as graph_fixtures


class ReportTests(unittest.TestCase):
    source=graph_fixtures.PipelineTests.source
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'research/audits',prefix='functional_report_CPU_')
        self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
    def prepared(self,complete=True):
        source=self.source();root=self.base/'model';model.prepare(root,source)
        result=model.generate(root,fixtures.Provider()) if complete else None
        return root,result

    def test_completed_snapshot_overrides_stale_root_index_without_changing_source(self):
        root,result=self.prepared();write(root/'results.json',dict(status='partial_or_failed',records=[dict(status='not_run')]))
        (root/'index.html').write_text('old not_run index')
        before={str(p):sha(p) for p in root.rglob('*') if p.is_file()}
        target=self.base/'report'
        with patch.object(model,'GreedyLocalJSON',side_effect=AssertionError('must not initialize Qwen')):
            actual=reporting.report_saved(root,target)
        self.assertEqual(actual['exported'],1);self.assertEqual(actual['records'][0]['new'],4)
        self.assertTrue(all(sha(p)==h for p,h in before.items()))
        source=root/'scenes/scene01/completion/world_01/G_full.json'
        self.assertEqual(sha(source),sha(target/'states/scene01/world_01/G_full.json'))
        labels=read(target/'gallery/scene01/labels.json')
        self.assertEqual(sum(not r['visible'] and r['color']=='#e88c13' for r in labels),4)
        self.assertEqual(read(target/'gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        with patch.object(reporting,'render_world',side_effect=AssertionError('do not rerender an intact report')):
            self.assertEqual(reporting.report_saved(root,target),actual)

    def test_stale_saved_summary_lookup_cannot_relabel_an_exported_world_as_not_run(self):
        root,generation=self.prepared();target=self.base/'report'
        with patch.object(model,'saved_summary',return_value=None):
            result=reporting.report_saved(root,target,expected_records=generation['records'])
        self.assertEqual(result['status'],'complete_needs_review')
        self.assertTrue(result['records'][0]['world_exported'])

    def test_expected_world_that_is_invisible_fails_instead_of_publishing_not_run(self):
        root,generation=self.prepared();path=root/'scenes/scene01/completion/summary.json';path.rename(path.with_suffix('.saved'))
        target=self.base/'report'
        with self.assertRaisesRegex(ValueError,'not visible'):
            reporting.report_saved(root,target,expected_records=generation['records'])
        self.assertFalse(target.exists())

    def test_export_hash_mismatch_stops_before_report_creation(self):
        root,_=self.prepared();p=root/'scenes/scene01/completion/world_01/G_full.json';p.write_bytes(p.read_bytes()+b' ')
        target=self.base/'report'
        with self.assertRaisesRegex(ValueError,'hash differs'):reporting.report_saved(root,target)
        self.assertFalse(target.exists())

    def test_generate_and_report_run_in_same_process_and_match_receipt(self):
        root,_=self.prepared(complete=False);target=self.base/'report';events=[]
        generate=model.generate;render=reporting.render_world
        def generate_wrapper(*args,**kwargs):
            events.append(('generate',os.getpid()));return generate(*args,**kwargs)
        def render_wrapper(*args,**kwargs):
            events.append(('render',os.getpid()));return render(*args,**kwargs)
        with patch.object(model,'generate',side_effect=generate_wrapper),patch.object(reporting,'render_world',side_effect=render_wrapper):
            result=reporting.generate_and_report(root,target,fixtures.Provider())
        self.assertEqual(events,[('generate',os.getpid()),('render',os.getpid())])
        self.assertEqual(result['exported'],1)
        self.assertTrue(read(target/reporting.MANIFEST)['generation_receipts_provided'])
        with patch.object(model,'generate',side_effect=AssertionError('already completed')):
            self.assertEqual(reporting.generate_and_report(root,target),result)

    def test_failed_generation_can_resume_using_the_same_report_target(self):
        root,_=self.prepared(complete=False);target=self.base/'report'
        result=reporting.generate_and_report(root,target,fixtures.Provider(fail='surrounding_content_review'))
        self.assertEqual(result['status'],'partial_or_failed');self.assertFalse(target.exists())
        client=fixtures.Provider();result=reporting.generate_and_report(root,target,client)
        self.assertEqual(result['exported'],1);self.assertEqual(client.calls,['surrounding_content_review'])

    def test_render_failure_never_commits_half_finished_report_and_can_retry(self):
        root,_=self.prepared();target=self.base/'report'
        with patch.object(reporting,'render_world',side_effect=RuntimeError('CPU renderer interruption')):
            with self.assertRaisesRegex(RuntimeError,'renderer interruption'):reporting.report_saved(root,target)
        self.assertFalse(target.exists())
        self.assertEqual(reporting.report_saved(root,target)['exported'],1)


if __name__=='__main__':unittest.main()
