"""CPU regression checks for control-strength and position-only diagnostics."""
import copy
import unittest

import numpy as np
import torch

from . import evaluate as e
from . import diagnose as diag


class DiagnosticTests(unittest.TestCase):
    def test_position_intervention_changes_only_center_and_one_support(self):
        objects = [dict(id='pool', name='pool table', center_local_m=[2., -1., 0.],
            size_aabb_local_m=[3., .8, 2.6]),
            dict(id='chair', name='chair', center_local_m=[0., -.5, 3.], size_aabb_local_m=[.5, 1., .5])]
        before = copy.deepcopy(objects); moved, info = diag.move_pool(objects)
        self.assertEqual(objects, before); self.assertEqual(moved[1], objects[1])
        self.assertEqual(moved[0]['center_local_m'], [0., -1., -2.])
        self.assertEqual(moved[0]['size_aabb_local_m'], objects[0]['size_aabb_local_m'])
        self.assertEqual({k: v for k, v in moved[0].items() if k != 'center_local_m'},
            {k: v for k, v in objects[0].items() if k != 'center_local_m'})
        self.assertAlmostEqual(np.linalg.norm(moved[0]['center_local_m']), np.linalg.norm(objects[0]['center_local_m']))
        self.assertEqual(info['changed_fields'], ['center_local_m'])
        plan = dict(height=128, padding_columns=1, projection_supersample=4)
        a, _ = e.supports(objects, plan); b, _ = e.supports(moved, plan)
        self.assertFalse(torch.equal(a[:, 0], b[:, 0])); self.assertTrue(torch.equal(a[:, 1], b[:, 1]))
        core = b[:, 0].reshape(8, 18)[:, 1:-1]
        self.assertTrue(core[:, 0].any() and core[:, -1].any())  # Rear crosses ERP seam.
        self.assertFalse(core[:, 6:10].any())  # Front remains unconditioned by moved pool.

    def test_zero_scale_is_distinct_from_absent_interface_and_original_defaults_match(self):
        old = dict(arms=list(e.ARMS), control_scale=1.)
        self.assertEqual(e.arm_condition(old, 'no_state'), dict(state=None, scale=0.))
        self.assertEqual(e.arm_condition(old, 'gt_state'), dict(state='gt_state', scale=1.))
        p = dict(arms=list(diag.SETTINGS), arm_settings=diag.SETTINGS)
        self.assertEqual(e.arm_condition(p, 'gt_interface_only'), dict(state='gt_state', scale=0.))
        self.assertNotEqual(e.arm_condition(p, 'gt_interface_only'), e.arm_condition(p, 'no_state'))
        self.assertEqual(e.case_arms(p, {'arms': ['no_state', 'gt_control_1']}), ['no_state', 'gt_control_1'])

    def test_completed_original_outputs_remain_valid(self):
        protocol = e.d.read(e.OUTPUT / 'PROTOCOL.json')
        self.assertEqual(e.pending(e.OUTPUT, protocol), [])
        for case in protocol['cases']:
            for arm in protocol['arms']:
                record = e.d.read(e.OUTPUT / 'generation' / case['id'] / (arm + '.json'))
                diag.verify_record(protocol, case, arm, record)


if __name__ == '__main__':
    torch.set_num_threads(2); unittest.main()
