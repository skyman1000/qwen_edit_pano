"""Validate activity recovery, alternate poses, and inference on empty observations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from ..common import ROOT, read
from . import functional_pano_layout_v6_7 as g
from . import functional_pano_program_v6_7 as p
from . import functional_pano_world_v6_7 as w
from .test_functional_pano_v6_4 import observation, observed_row
from .test_functional_pano_v6_5 import function, group
from .test_functional_pano_v6_6 import orders


def bath():
    value = function()
    value['scene_use'] = 'bathroom'
    value['directions']['right'].update(use='decorative wall', intent='clear')
    value['directions']['rear'].update(use='separate grooming space', intent='furnished')
    value['directions']['left'].update(use='drying and storage', intent='furnished')
    value['direction_activities'] = {name: [] for name in p.prior.SECTORS}
    value['direction_activities']['left'] = [dict(role='drying', cue_index=-1, reason='A discrete drying point')]
    return value


def find(roles, zone, role):
    return next(row for row in roles if row['region'] == zone and row['activity']['role'] == role)


class Mechanisms(unittest.TestCase):
    def test_rgb_only_architectural_evidence_can_leave_sectors_empty(self):
        raw = function(opened=('right','rear','left'))
        raw.update(scene_use='passage', cue_quality='architectural_only')
        raw['direction_activities'] = {name: [dict(role='seating', cue_index=-1, reason='Generic idea')]
                                       for name in p.prior.SECTORS}
        f = p.functional(raw)
        layout = g.Layout(observation(), f, w.primary(orders(), f), 90, (120,100))
        self.assertEqual(g.collect(layout, f), ({}, [], []))

    def test_typed_choices_recover_independent_bath_functions(self):
        obs = observation(observed_row())
        f = p.functional(bath())
        initial = orders(rear=[group('bad motif', 'wooden vanity')])
        engine = g.Layout(obs, f, w.primary(initial, f), 90, (120,100))
        options, roles, _ = g.collect(engine, f)
        self.assertNotIn('right', {row['region'] for row in roles})
        basin = find(roles, 'rear', 'grooming')['options'][0]
        towel = find(roles, 'left', 'drying')['options'][0]
        recovery, lanes = g.select(engine, options, [
            dict(choices=[basin['id'], towel['id']], reason='Invalid mixed modes'),
            dict(choices=[basin['id']], reason='An additional basin with mirror'),
            dict(choices=[towel['id']], reason='A drying point outside the crop'),
        ])
        self.assertEqual([x['status'] for x in recovery], ['invalid_option_ids_or_mixed_role', 'placed', 'placed'])
        world, flat, audit = w.make_world(obs, f, engine, 90, (120,100), recovery)
        self.assertEqual({x['name'] for x in flat['objects'] if x['origin']=='inferred'}, {'sink','mirror','towel'})
        self.assertEqual(world['objects'][0], obs['objects'][0])
        self.assertEqual(audit['actual_offscreen_centers_by_region'], {'rear': 2, 'left': 1})
        self.assertEqual(len(lanes), 1)
        self.assertEqual(world['functional_compositions'][0]['activity_role'], 'grooming')
        self.assertFalse(any(g.footprint_near(lanes[0], b) for b in engine.fixed))

    def test_joint_search_moves_a_new_role_to_allow_another(self):
        f = p.functional(bath())
        layout = g.Layout(observation(), f, w.primary(orders(), f), 90, (120,100))

        def poses(category, key, x):
            box = g.old.Box(category, np.array([x, -.5, -2.]), np.ones(3), key)
            return (g.prior.Placement('rear', dict(key=key), [box], []), None)

        options = {0: g.Option('rear', 'storage', [poses('cabinet', 'first', -.25), poses('cabinet', 'first', -2.5)]),
                   1: g.Option('rear', 'seating', [poses('stool', 'second', -.25)])}
        rows, _ = g.select(layout, options, [dict(choices=[0], reason='Storage'),dict(choices=[1], reason='Seat')])
        self.assertEqual([x['status'] for x in rows], ['placed','placed'])
        self.assertEqual(layout.placed[0].boxes[0].center[0], -2.5)

    def test_out_of_range_visual_cue_is_refused(self):
        raw = bath()
        raw['direction_activities']['left'][0]['cue_index'] = len(raw['visual_basis'])
        with self.assertRaisesRegex(ValueError, 'cue index'):
            p.functional(raw)

    def test_surface_use_is_specific_and_exports_the_actual_host(self):
        f = p.functional(bath())
        obs = observation()
        engine = g.Layout(obs, f, w.primary(orders(left=[group('storage','cabinet')]), f), 90, (120,100))
        site = next(row for row in engine.site_options() if 'towel' in row['allowed_categories'])
        engine.attach([dict(site=site['site'], category='towel', reason='Folded towel for the bathing area')])
        _, flat, audit = w.make_world(obs, f, engine, 90, (120,100))
        links = [row for row in audit['authored_layout_relations'] if row['kind']=='on_top']
        names = {row['id']: row['name'] for row in flat['objects']}
        self.assertEqual([(names[row['a']], names[row['b']]) for row in links], [('towel', 'cabinet')])
        self.assertTrue(links[0]['footprint_contained'])


class Pipeline(unittest.TestCase):
    def test_select_and_export_a_zero_observation_case(self):
        class Backend:
            def __init__(self):
                self.stages = []

            def ask(self, image, prompt, path, **settings):
                stage = path.parent.parent.name
                self.stages.append(stage)
                if stage == 'functional_world_program':
                    return bath()
                if stage == 'primary_activity_groups':
                    return orders()
                packet = json.loads(prompt.split('INPUTS_JSON:\n', 1)[1])
                basin = find(packet['OPEN_ROLES'], 'rear', 'grooming')['options'][0]['id']
                towel = find(packet['OPEN_ROLES'], 'left', 'drying')['options'][0]['id']
                return dict(placements=[dict(choices=[basin],reason='A usable wash station'),
                                        dict(choices=[towel],reason='Separate towel point')], supported_objects=[])

        with TemporaryDirectory(dir=ROOT / 'research/audits', prefix='v6_7_test_') as temporary:
            root = Path(temporary)
            photo = root / 'input.png'
            Image.new('RGB', (90,75), 'white').save(photo)
            run = root / 'run'
            w.prepare(run, image_path=photo, hfov=90)
            backend = Backend()
            result = w.run(run, backend)
            self.assertEqual(result['exported'], 1, result)
            self.assertEqual(result['by_observation_count']['zero']['inferred'], 3)
            self.assertEqual(result['records'][0]['enrichment']['selected_activity_groups'], 2)
            state = run / 'scenes/input/completion/world_01/G_full.json'
            self.assertEqual(read(state)['completion_model_variant'], p.KIND)
            self.assertTrue((root / 'run_report/gallery/input/erp_state_map.png').is_file())
            self.assertEqual(w.run(run, backend)['exported'], 1)
            self.assertEqual(len(backend.stages), 3)


if __name__ == '__main__':
    unittest.main()
