"""CPU regression checks for the frozen train/val diagnostic, no GPU jobs."""
from collections import Counter
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from . import condition_check as c
from . import test_runtime as runtime_tests
from ..build_polished_world import FRAME, atomic_json, read
from ..object_world.data import tensorize
from ..spatial_world.controls import fully_outside


NAMES = {'3': 'chair', '22': 'tv_monitor', '14': 'plant', '5': 'table'}


def row(sid='fixture', split='train', house='house'):
    objects = [dict(instance_id=str(i), category_id=category, center_local_m=center,
        size_aabb_local_m=[.8, .9, .7], center_valid=True, size_valid=True)
        for i, category, center in ((1, 3, [1.2345678901, 0., -3.]),
                                   (2, 22, [-2., .3, -4.]), (3, 14, [4., 0., -5.]),
                                   (4, 5, [0., 0., 3.]))]
    # Missing geometry must never become a known position or a permutation donor.
    objects.append(dict(instance_id='5', category_id=14, center_local_m=None,
                        size_aabb_local_m=None, center_valid=False, size_valid=False))
    return dict(id=sid, split=split, scene_id=house, source_view_id='view', frame=FRAME, objects=objects,
        local_condition=dict(archive='/fixture.zip', member='face2.jpg', face_index=2),
        image=dict(arrow_file='/fixture.arrow', batch_index=0, row_index=0),
        target_alignment=dict(mirror=False, roll_fraction=.75))


def chosen(value):
    return [(512, 1, value['objects'][0], np.ones((16, 32), dtype=bool))]


class ConditionCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_wrong_condition_preserves_local_histograms_sizes_unknowns_and_source(self):
        original = row()
        saved = copy.deepcopy(original)
        states, meta = c.variants(original, NAMES, 256)
        self.assertEqual(original, saved)
        self.assertEqual(states['correct']['objects'], original['objects'])
        self.assertIsNone(states['world_off'])
        wrong = states['wrong_offscreen']['objects']
        self.assertEqual(wrong[3:], original['objects'][3:])  # visible + unknown stay EXACT.
        self.assertEqual(Counter(o['category_id'] for o in wrong), Counter(o['category_id'] for o in original['objects']))
        centers = lambda values: Counter(None if o['center_local_m'] is None else tuple(o['center_local_m']) for o in values)
        self.assertEqual(centers(wrong), centers(original['objects']))
        self.assertGreater(meta['category']['changed_objects'], 0)
        self.assertGreater(meta['position']['changed_objects'], 0)
        before = tensorize(states['correct'])
        after = tensorize(states['wrong_offscreen'])
        for change in meta['changes']:
            slot = change['slot']
            self.assertTrue(fully_outside(before[1])[0, slot])
            self.assertTrue(fully_outside(after[1])[0, slot])
            self.assertEqual(change['before']['size_aabb_local_m'], change['after']['size_aabb_local_m'])
        for a, b in zip(c.variants(original, NAMES, 256)[0].values(), states.values()):
            self.assertEqual(a, b)

    def test_panel_is_deterministic_and_checks_real_training_exposure(self):
        rows = [row('train' + str(i), 'train', 't_house' + str(i)) for i in range(5)]
        rows += [row('val' + str(i), 'val', 'v_house' + str(i)) for i in range(3)]
        exposure = Counter({r['id']: 5 for r in rows if r['split'] == 'train'})
        with patch.object(c, 'CASES', [(str(i), 'val' + str(i)) for i in range(3)]), \
             patch.object(c, 'select_objects', side_effect=chosen):
            cases, states = c.choose_panel(rows, NAMES, 256, exposure)
            again = c.choose_panel(list(reversed(rows)), NAMES, 256, exposure)
            self.assertEqual((cases, states), again)
            self.assertEqual([v['split'] for v in cases], ['train'] * 3 + ['val'] * 3)
            self.assertTrue(all(v['training_exposures'] == (5 if v['split'] == 'train' else 0) for v in cases))
            exposure['val0'] = 1
            with self.assertRaises(ValueError): c.choose_panel(rows, NAMES, 256, exposure)

    def test_existing_native_off_after_on_is_exact_base_and_no_branch_calls(self):
        model, world, kwargs, state, _ = runtime_tests.NativeTests().setup()
        for branch in world.branches.values(): branch.gate.data.fill_(.1)
        counts = dict.fromkeys(world.branches, 0)
        def hook(key):
            def count(module, args, output): counts[key] += 1
            return count
        handles = [b.register_forward_hook(hook(k)) for k, b in world.branches.items()]
        with torch.inference_mode():
            world.clear_context()
            world.set_world(None)
            baseline = model(**kwargs)[0].clone()
            self.assertTrue(all(v == 0 for v in counts.values()))
            world.set_world(state)
            enabled = model(**kwargs)[0].clone()
            self.assertTrue(all(v == 1 for v in counts.values()))
            world.clear_context()
            counts.update({k: 0 for k in counts})
            world.set_world(None)
            off = model(**kwargs)[0]
        self.assertTrue(all(v == 0 for v in counts.values()))
        torch.testing.assert_close(off, baseline, rtol=0, atol=0)
        self.assertGreater(float((enabled - off).abs().sum()), 0.)
        self.assertEqual(world._losses, [])
        for handle in handles: handle.remove()

    def test_preflight_no_render_resume_skips_complete_and_rejects_bad_split_or_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / 'diagnostic'
            cases = [dict(id=str(i), split='train' if i < 3 else 'val', seed=i,
                          training_exposures=5 if i < 3 else 0, wrong_condition=dict(changes=[])) for i in range(6)]
            protocol = dict(version=c.VERSION, cases=cases, checkpoint='/fixture/checkpoint-step010000')
            states = {v['id']: dict.fromkeys(c.MODES) for v in cases}
            def render(plan, byid, exact, p, out):
                execution = dict(device='CPU fixture only')
                atomic_json(out / 'EXECUTION.json', execution)
                for case in cases:
                    for mode in c.MODES:
                        Image.new('RGB', (128, 64)).save(out / case['id'] / (mode + '.png'))
                        atomic_json(out / case['id'] / (mode + '.json'),
                                    dict(**c.expected(p, case, mode), execution=execution))
            with patch.object(c, 'prepare', return_value=({}, {}, states, protocol)), \
                 patch.object(c, 'render', side_effect=render) as worker, patch.object(c, 'summarize') as summary:
                c.run(root, output, preflight=True)
                worker.assert_not_called()
                summary.assert_not_called()
                self.assertEqual(read(output / 'PREFLIGHT.json')['pending'], 18)
                c.run(root, output)
                self.assertEqual(worker.call_count, 1)
                self.assertEqual(c.pending(output, protocol), [])
                c.run(root, output)
                self.assertEqual(worker.call_count, 1)
                record_path = output / '0/correct.json'
                good = read(record_path)
                for edit in (dict(split='val'), dict(object_branch_calls={'20': 0, '40': 0, '59': 0})):
                    atomic_json(record_path, dict(good, **edit))
                    with self.assertRaises(ValueError): c.pending(output, protocol)
                atomic_json(record_path, good)
                (output / '0/correct.png').unlink()
                self.assertEqual(len(c.pending(output, protocol)), 1)
                with self.assertRaises(ValueError): c.run(root, output, report_only=True)

    def test_summary_runs_real_projection_and_separates_train_val(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            r = row()
            byid = {r['id']: r}
            case = dict(id=r['id'], split='train', seed=8, training_exposures=5,
                        objects=[dict(slot=1, instance_id='1', supported_pixels=512)])
            protocol = dict(cases=[case], checkpoint='/fixture', height=64, width=128)
            plan = dict(height=64, names=NAMES)
            path = output / r['id']
            path.mkdir()
            atomic_json(output / 'EXECUTION.json', {})
            Image.new('RGB', (64, 64), '#808080').save(path / 'local.png')
            for mode in c.MODES:
                Image.new('RGB', (128, 64), '#808080').save(path / (mode + '.png'))
                atomic_json(path / (mode + '.json'), dict(**c.expected(protocol, case, mode), execution={}))
            with patch.object(c, 'target_image', return_value=Image.new('RGB', (128, 64), '#808080')), \
                 patch.object(c, 'select_objects', side_effect=chosen):
                c.summarize(plan, byid, protocol, output)
            values = read(output / 'METRICS.json')['rows']
            self.assertEqual(len(values), 6)
            self.assertTrue(all(v['split'] == 'train' and v['value'] < 1e-6 for v in values))
            self.assertTrue((output / 'quality_views/quality.html').is_file())
            self.assertTrue((path / 'objects.jpg').is_file())
            self.assertIn('TRAIN', (output / 'quality_views/quality.html').read_text())
            complete = read(output / 'COMPLETE.json')
            self.assertEqual((complete['images'], complete['train_images'], complete['val_images']), (3, 1, 0))


if __name__ == '__main__': unittest.main()
