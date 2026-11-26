"""CPU checks of regional completion, typed generation and immutable observations."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from ..common import ROOT, read, sha
from . import functional_pano_layout_v6_5 as layout
from . import functional_pano_program_v6_5 as program
from . import functional_pano_world_v6_5 as world
from .test_functional_pano_v6_4 import observation, observed_row

SOURCE = ROOT / 'qwen_edit_pano/outputs/functional_pano_v6_4_validation21_20261118_001'


def function(scale='spacious', opened=()):
    uses = {'right': 'side storage', 'rear': 'dine together', 'left': 'read and rest'}
    return dict(scene_use='mixed social and dining room', scale=scale, visual_basis=['example scene cue'],
        assumptions=['one continuous room'], directions={sector: dict(use=uses[sector], reason='compatible zone',
            intent='open' if sector in opened else 'furnished') for sector in program.SECTORS})


def group(motif, anchor, parts=(), radial='middle'):
    return dict(motif=motif, anchor=anchor, range=radial, reason='functional group hypothesis',
                companions=[dict(category=category, relation=relation) for category, relation in parts])


def proposal():
    return dict(directions={
        'right': [group('storage', 'cabinet', [('mirror', 'above'), ('plant', 'on_top')])],
        'rear': [group('dining', 'table', [('chair', 'around'), ('chair', 'around'), ('plant', 'on_top')])],
        'left': [group('reading', 'chair', [('table', 'beside'), ('lighting', 'beside')])]}, visible_omissions=[])


class Layout(unittest.TestCase):
    def test_one_world_has_three_regions_and_stable_observed_state(self):
        obs = observation(observed_row(xyz=(-.7, -.95, 2.9)), observed_row('obs_001', xyz=(.7,-.95,2.9)))
        original = deepcopy(obs)
        f = program.functional(function())
        plan = program.content(proposal(), f)
        placed, local, checks = layout.layout(obs, f, plan, 90, (128, 128))
        state, flat, checks = world.make_world(obs, f, placed, local, checks, 90, (128, 128))
        self.assertEqual(state['objects'][:2], obs['objects'])
        self.assertEqual(original, obs)
        self.assertEqual(set(checks['actual_offscreen_centers_by_region']), set(program.SECTORS))
        self.assertGreaterEqual(checks['offscreen_count'], 8)
        self.assertGreaterEqual(checks['rear_center_count'], 3)
        self.assertEqual(checks['unsatisfied_furnished_regions'], [])
        self.assertEqual(checks['calibration']['source'], 'local_bottom_consensus')
        floor = checks['calibration']['camera_y_floor_proxy_m']
        for row in flat['objects'][2:]:
            if row['name'] in layout.FLOOR_REFERENCES:
                self.assertAlmostEqual(row['center_local_m'][1] - row['size_aabb_local_m'][1]/2, floor)
        self.assertEqual([x['id'] for x in flat['objects'][2:]], [f'hidden_{i:03}' for i in range(checks['offscreen_count'])])
        self.assertTrue(all(not row['intersects_input_box_proxy'] for row in checks['geometry_advisory']['objects']))
        repeat = layout.layout(obs, f, plan, 90, (128, 128))
        self.assertEqual(state, world.make_world(obs, f, *repeat, 90, (128, 128))[0])

    def test_open_region_stays_open_and_unused_categories_get_a_record(self):
        f = function(opened=('rear',))
        raw = proposal()
        raw['directions']['right'][0]['companions'].append(dict(category='clock', relation='on_top'))
        raw['directions']['left'][0]['companions'].append(dict(category='chair', relation='teleport'))
        result = program.content(raw, f)
        self.assertEqual(result['sectors']['rear'], [])
        self.assertEqual({r['reason'] for r in result['rejected']},
                         {'open_sector', 'unrepresented_category', 'invalid_companion_fields'})
        obs = observation()
        placed, local, audit = layout.layout(obs, f, result, 90, (128, 128))
        _, _, audit = world.make_world(obs, f, placed, local, audit, 90, (128, 128))
        self.assertNotIn('rear', audit['actual_offscreen_centers_by_region'])
        self.assertEqual(audit['calibration']['source'], 'camera_height_prior')
        self.assertFalse(audit['calibration']['gravity_verified'])

    def test_only_selected_motif_supplies_core_members(self):
        f = function()
        raw = dict(directions={s: [] for s in program.SECTORS})
        raw['directions']['rear'] = [group('dining', 'table', [('chair', 'around')])]
        c = program.content(raw, f)
        self.assertEqual([x['category'] for x in c['sectors']['rear'][0]['companions']], ['chair', 'chair'])
        self.assertEqual([x['origin'] for x in c['sectors']['rear'][0]['companions']], ['model', 'motif_core'])
        self.assertFalse(c['sectors']['right'])
        self.assertFalse(c['visible'])

    def test_visible_proposal_does_not_duplicate_register(self):
        obs = observation(observed_row())
        f = function(opened=program.SECTORS)
        raw = dict(directions={s: [] for s in program.SECTORS}, visible_omissions=[
            dict(category='chair', bbox_xyxy_norm=[.3,.3,.7,.7], cue='visible seat')])
        placed, local, audit = layout.layout(obs, f, program.content(raw, f), 90, (128,128))
        self.assertEqual((placed, local), ([], []))
        self.assertEqual(audit['rejected'][0]['reason'], 'rgb_box_inconsistent_or_already_registered')

    def test_replay_real_old_floating_table_observation_with_program(self):
        if not SOURCE.is_dir():
            self.skipTest('No saved real validation batch')
        scene = next(SOURCE.glob('scenes/oLBMNvg9in8_a9dc51*'))
        obs, camera = world.base.make_context(scene)
        real = read(scene / 'completion/world_01/objects_aabb.json')
        old_table = next(x for x in real['objects'] if x['origin'] == 'inferred' and x['name'] == 'table')
        self.assertAlmostEqual(old_table['center_local_m'][1], 1.5)
        f = function()
        f.update(scene_use='display room')
        raw = dict(directions={s: [] for s in program.SECTORS})
        raw['directions']['rear'] = [group('display', 'table', [('plant', 'on_top'), ('picture', 'above')])]
        placed, local, audit = layout.layout(obs, f, program.content(raw, f), camera['hfov'], camera['image_size'])
        state, flat, audit = world.make_world(obs, f, placed, local, audit, camera['hfov'], camera['image_size'])
        table = next(x for x in flat['objects'] if x['origin'] == 'inferred' and x['name'] == 'table')
        self.assertLess(table['center_local_m'][2], 0.)
        self.assertLess(table['center_local_m'][1], 0.)
        self.assertEqual(state['objects'][:len(obs['objects'])], obs['objects'])


class EntryPoint(unittest.TestCase):
    def test_missing_region_revisited_and_run_resumes(self):
        class Backend:
            def __init__(self):
                self.stages = []

            def ask(self, image, prompt, path, **settings):
                stage = path.parent.parent.name
                self.stages.append(stage)
                if stage == 'functional_world_program':
                    return function()
                if stage == 'functional_groups':
                    raw = proposal()
                    raw['directions']['rear'] = []
                    return raw
                self.assert_region(prompt)
                raw = dict(directions={s: [] for s in program.SECTORS})
                raw['directions']['rear'] = proposal()['directions']['rear']
                return raw

            @staticmethod
            def assert_region(prompt):
                assert '"REQUESTED_REGIONS": ["rear"]' in prompt

        with TemporaryDirectory(dir=ROOT / 'research/audits', prefix='v6_5_test_') as temp:
            root = Path(temp)
            source = root / 'input.png'
            Image.new('RGB', (80, 70), '#9f986f').save(source)
            original = sha(source)
            run = root / 'case'
            self.assertEqual(world.prepare(run, image_path=source, hfov=90)['scheduled'], 1)
            backend = Backend()
            result = world.run(run, backend)
            self.assertEqual(result['exported'], 1)
            self.assertEqual(result['layout_gap_scenes'], 0)
            self.assertEqual(backend.stages, ['functional_world_program', 'functional_groups', 'unplaced_regions'])
            audit = read(run / 'scenes/input/completion/world_01/final_audit.json')
            self.assertEqual(audit['targeted_repair']['accepted_regions'], ['rear'])
            self.assertGreaterEqual(result['records'][0]['rear_center_count'], 2)
            self.assertTrue((root / 'case_report/gallery/input/erp_state_map.png').is_file())
            self.assertEqual(world.run(run, backend)['exported'], 1)
            self.assertEqual(len(backend.stages), 3)
            self.assertEqual(original, sha(source))


if __name__ == '__main__':
    unittest.main()
