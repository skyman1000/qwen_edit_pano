"""CPU checks of inference record reuse and generation-before-GT summaries."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from ..build_polished_world import atomic_json
from . import inference as infer


class InferenceTests(unittest.TestCase):
    def fixture(self,output):
        protocol=dict(version='fixture',arm='joint',checkpoint='/fixture/ckpt',checkpoint_files={'size':1},
            cases=[dict(id=str(i),source={'id':str(i)},seed=i) for i in range(2)],
            early_steps=9,height=64,width=128)
        for case in protocol['cases']:
            folder=output/case['id'];folder.mkdir()
            for mode in infer.MODES:
                Image.new('RGB',(128,64)).save(folder/(mode+'.png'))
                atomic_json(folder/(mode+'.json'),infer.expected(protocol,case,mode))
        return protocol

    def test_pending_reuses_exact_records_and_rejects_changed_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);p=self.fixture(output)
            self.assertEqual(infer.pending(output,p),[])
            self.assertEqual(infer.expected(p,p['cases'][0],'early_correct')['branch_calls'],dict.fromkeys(('20','40','59'),18))
            with self.assertRaises(ValueError):infer.pending(output,dict(p,early_steps=10))

    def test_incomplete_render_never_reads_gt_and_complete_checks_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);p=self.fixture(output);missing=output/'0'/'early_wrong.png';missing.unlink()
            with patch.object(infer,'target_image',return_value=Image.new('RGB',(128,64))) as gt, \
                 patch.object(infer,'quality_views') as views:
                with self.assertRaises(ValueError):infer.summarize({},dict.fromkeys(('0','1')),p,output)
                gt.assert_not_called();views.assert_not_called()
                Image.new('RGB',(128,64)).save(missing)
                infer.summarize({},dict.fromkeys(('0','1')),p,output)
                self.assertEqual(gt.call_count,2);views.assert_called_once()
                Image.new('RGB',(64,64)).save(missing)
                with self.assertRaises(ValueError):infer.summarize({},dict.fromkeys(('0','1')),p,output)


if __name__=='__main__':unittest.main()
