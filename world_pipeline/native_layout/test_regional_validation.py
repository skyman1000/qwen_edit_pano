"""CPU checks of real validation membership, Local identity, GT and reuse."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from . import regional_validation as v


class ValidationTests(unittest.TestCase):
    def test_all_six_real_inputs_are_validation_images_from_unseen_training_buildings(self):
        source = v.read(v.r.native.OUTPUT / 'PROTOCOL.json')
        records, audit = v.split_audit(source['cases'], source['base_checkpoint'])
        self.assertEqual(len(records), 6)
        self.assertEqual(audit['panorama_train_count'], 7521)
        self.assertEqual(audit['world_train_count'], 7390)
        for row in audit['cases']:
            self.assertTrue(row['in_official_val'] and row['in_world_val'])
            self.assertTrue(row['Local_matches_validation_face2_pixels'])
            self.assertFalse(row['in_panorama_train'] or row['house_in_panorama_train'] or
                row['in_world_train'] or row['house_in_world_train'])

    def test_wrong_local_pixels_are_detected_without_hashing(self):
        source = v.read(v.r.native.OUTPUT / 'PROTOCOL.json')
        case = source['cases'][0].copy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'wrong.png'
            Image.new('RGB', (1024, 1024), 'black').save(path)
            case['local'] = v.r.native.stat(path)
            with self.assertRaisesRegex(AssertionError, 'Local is not the matched validation face2'):
                v.split_audit([case], source['base_checkpoint'])

    def test_gt_export_and_reused_pairs_are_evaluation_only(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            protocol = v.prepare(output, v.r.native.OUTPUT, '1')
            case = protocol['cases'][0]
            self.assertEqual(protocol['arms'], ['no_state', 'regional_state', 'regional_bound'])
            self.assertFalse(protocol['GT_images'] or protocol['layout_image_input'] or protocol['scene_caption'])
            self.assertEqual(protocol['regional_bound']['active_steps'], 10)
            with Image.open(case['GT']['path']) as image:
                self.assertEqual(image.size, (2048, 1024))
            jobs = v.r.pending(output, protocol)
            self.assertEqual([arm for _, arm in jobs], ['regional_bound'])
            for arm in ('no_state', 'regional_state'):
                copied = output / 'generation' / case['id'] / (arm + '.png')
                original = v.OLD / 'generation' / case['id'] / (arm + '.png')
                with Image.open(copied) as a, Image.open(original) as b:
                    self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))
                self.assertIn('reused_from', v.read(copied.with_suffix('.json')))
            # Add a synthetic new-method result to exercise final 3-way + GT
            # plotting and per-arm comparison metrics entirely on CPU.
            folder = output / 'generation' / case['id']
            old = v.read(folder / 'no_state.json')
            record = {**old, **v.r.expected(protocol, case, 'regional_bound'),
                'routing': dict(blocks=60, actual_processor_calls=dict(regional_cond=600, native_cond=1080, native_uncond=1680))}
            v.atomic_json(folder / 'regional_bound.json', record)
            with Image.open(folder / 'no_state.png') as image: image.save(folder / 'regional_bound.png')
            v.r.summarize(output, protocol)
            metrics = v.read(output / 'METRICS.json')['rows'][0]
            self.assertEqual(set(metrics['GT_RGB_MAE']), set(protocol['arms']))
            self.assertEqual(metrics['difference_from_no_state']['regional_bound'], 0.)
            self.assertTrue((output / 'quality_views' / case['id'] / 'erp.jpg').exists())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
