"""CPU checks for isolated state interventions and exact visualization inputs."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from . import daily_review as r
from . import evaluate as e


class DailyReviewTests(unittest.TestCase):
    def setUp(self):
        self.objects = [dict(id='new_000', name='cabinet', center_local_m=[0., -.5, -2.], size_aabb_local_m=[.6, 1.8, .3]),
            dict(id='obs_000', name='chair', center_local_m=[0., -.6, 2.], size_aabb_local_m=[.6, 1., .6])]
        self.added = dict(id='diagnostic_added_000', name='sofa', center_local_m=[-2., -.9, -1.5], size_aabb_local_m=[1.6, .9, .75])

    def test_four_variants_are_independent_and_preserve_unedited_fields(self):
        before = copy.deepcopy(self.objects); variants, notes = r.variants(self.objects, 'new_000', self.added)
        self.assertEqual(before, self.objects)
        self.assertEqual(len(variants['pred_add']), 3); self.assertEqual(len(variants['pred_delete']), 1)
        self.assertEqual(variants['pred_delete'][0], self.objects[1])
        self.assertEqual(variants['pred_add'][:2], self.objects)
        for arm, field in [('pred_move', 'center_local_m'), ('pred_replace', 'name')]:
            obj = variants[arm][0]
            self.assertEqual({k: v for k, v in obj.items() if k != field},
                {k: v for k, v in self.objects[0].items() if k != field})
            self.assertEqual(variants[arm][1], self.objects[1])
            self.assertEqual(notes[arm]['changed_fields'], [field])
        plan = dict(height=128, padding_columns=1, projection_supersample=4)
        base, _ = e.supports(self.objects, plan); moved, _ = e.supports(variants['pred_move'], plan)
        replaced, _ = e.supports(variants['pred_replace'], plan)
        self.assertTrue(torch.equal(base, replaced)); self.assertFalse(torch.equal(base[:, 0], moved[:, 0]))
        self.assertTrue(torch.equal(base[:, 1], moved[:, 1]))

    def test_name_feature_sharing_keeps_unchanged_and_same_name_instance_groups(self):
        registry = dict(cabinet=(torch.ones(2, 4), 5), chair=(torch.full((3, 4), 2.), 7),
            sofa=(torch.full((4, 4), 3.), 9), refrigerator=(torch.full((5, 4), 4.), 10))
        variants, _ = r.variants(self.objects, 'new_000', self.added)
        base = r.pack_entities(self.objects, registry)
        moved = r.pack_entities(variants['pred_move'], registry)
        for key in base: torch.testing.assert_close(base[key], moved[key], rtol=0, atol=0)
        deleted = r.pack_entities(variants['pred_delete'], registry)
        torch.testing.assert_close(deleted['entities'], registry['chair'][0], rtol=0, atol=0)
        replaced = r.pack_entities(variants['pred_replace'], registry)
        torch.testing.assert_close(replaced['entities'][-3:], base['entities'][-3:], rtol=0, atol=0)
        repeated = r.pack_entities([self.objects[0], {**self.objects[0], 'id': 'second_cabinet'}], registry)
        self.assertEqual(repeated['entity_lengths'].tolist(), [2, 2])

    def test_layout_uses_exact_objects_and_stable_instance_colours(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / 'base.png'; b = Path(td) / 'deleted.png'
            before = copy.deepcopy(self.objects); r.layout(self.objects, a); r.layout(self.objects[1:], b)
            x, y = r.d.read(a.with_suffix('.json')), r.d.read(b.with_suffix('.json'))
            self.assertEqual(x['exact_model_condition_objects'], self.objects)
            self.assertEqual(x['diagram']['objects'][1]['colour'], y['diagram']['objects'][0]['colour'])
            self.assertEqual(before, self.objects)

    def test_review_variants_retain_predicted_provenance_and_original_protocols(self):
        p = e.d.read(e.OUTPUT / 'PROTOCOL.json')
        self.assertEqual(e.pending(e.OUTPUT, p), [])
        case = copy.deepcopy(p['cases'][0]); case['objects']['pred_add'] = case['objects']['predicted_state']
        case['predicted_condition_states'] = ['predicted_state', 'pred_add']
        p['arm_settings'] = r.SETTINGS
        self.assertEqual(e.expected(p, case, 'pred_add')['predicted_source'], case['predicted_source'])
        self.assertIsNone(e.expected(p, case, 'gt_state')['predicted_source'])
        rays = r.rays([0., 0., -2.], 3)
        np.testing.assert_allclose(rays[1, 1], [0., 0., -1.], atol=1e-7)


if __name__ == '__main__':
    torch.set_num_threads(2); unittest.main()
