"""Regression coverage for open activities, scoped grounding and committed exports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from ..common import ROOT, read
from . import functional_pano_open_v6_13 as model
from . import functional_pano_world_v6_13 as world
from .test_functional_pano_v6_4 import observation
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_8 import functional_room
from .test_functional_pano_v6_10 import cue


def room():
    return functional_room('music rehearsal and equipment service room', ['Music stands and cables.'],
                           left='performers', rear='equipment', right='maintenance')


def make_engine(visual_cues, state=None):
    observed = observation() if state is None else state
    visual = world.evidence.extract(dict(cues=visual_cues), observed)
    topo = world.evidence.build(visual, 90)
    f, _ = world.evidence.functional(room(), visual, topo)
    plan = world.prior.closure.primary_plan(orders(), f)
    return model.Layout(observed, f, plan, 90, (120, 100), visual, topo)


def placement(region, band='outer'):
    return dict(region=region, range=band, bearing='middle')


def proposal(activity, anchor, placements, *, cue_id='v00', parts=()):
    return dict(activity=activity, anchor=anchor, companions=list(parts), placements=placements,
                cue_ids=[cue_id], observed_ids=[], reason='The visible rehearsal arrangement supports this activity.')


class OpenActivity(unittest.TestCase):
    def test_unlisted_activity_resolves_alternative_positions_and_emits_once(self):
        engine = make_engine([cue('work_surface', 'Music stands and cables.', 'camera_level')])
        engine.regional_policy['left']['mode'] = 'blocked'
        value = model.validate(dict(proposals=[
            proposal('rehearsal audio control', 'table', [placement('left'), placement('rear')],
                     parts=[dict(category='tv_monitor', relation='on_top')]),
            proposal('personal belongings for performers', 'chest_of_drawers', [placement('right')]),
        ]), engine)
        self.assertEqual(len(value['accepted']), 2)
        result = model.complete(engine, value)
        placed = [item for item in result['resolution'] if item['status'] == 'placed']
        self.assertEqual([(item['role'], item['region']) for item in placed], [
            ('rehearsal audio control', 'rear'), ('personal belongings for performers', 'right')])
        self.assertEqual([box.category for box in engine.placed[0].boxes], ['table', 'tv_monitor'])

    def test_evidence_and_category_failures_are_isolated(self):
        engine = make_engine([
            cue('work_surface', 'Music stands and cables.', 'camera_level'),
            cue('exercise', 'Exercise machine on the upper floor.', 'other_level')])
        raw = dict(proposals=[
            proposal('upper exercise', 'gym_equipment', [placement('left')], cue_id='v01'),
            proposal('unsupported label', 'statue', [placement('rear')]),
            proposal('generic object', 'objects', [placement('right')]),
            proposal('unmounted tv', 'tv_monitor', [placement('left')]),
            proposal('instrument checks', 'table', [placement('right')]),
        ])
        parsed = model.validate(raw, engine)
        self.assertEqual([item['activity'] for item in parsed['accepted']], ['instrument checks'])
        self.assertEqual([item['index'] for item in parsed['rejected']], [0, 1, 2, 3])

    def test_window_and_door_have_distinct_directional_effects(self):
        window = cue('opening', 'Window looking outdoors.', 'camera_level')
        door = cue('opening', 'Open doorway with a threshold.', 'camera_level')
        window['bbox_2d'] = [10, 200, 120, 600]
        door['bbox_2d'] = [880, 200, 995, 650]
        engine = make_engine([window, door])
        self.assertEqual([row['id'] for row in engine.openings], ['v01'])
        self.assertEqual(engine.regional_policy['right']['route_support_ids'], ['v01'])
        self.assertFalse(engine.regional_policy['rear']['route_support_ids'])
        self.assertFalse(engine.regional_policy['left']['route_support_ids'])
        self.assertEqual(engine.transit, [])

    def test_normal_entry_point_keeps_rgb_and_exports_grounding_with_no_observed_objects(self):
        class Backend:
            def __init__(self):
                self.calls = []

            def ask(self, image, prompt, path, **kwargs):
                assert image.getpixel((0, 0)) == (27, 51, 87)
                stage = path.parent.parent.name
                self.calls.append(stage)
                if stage == 'local_scoped_visual_evidence':
                    return dict(cues=[cue('work_surface', 'Music stands and cables.', 'camera_level')])
                if stage == 'functional_world_program':
                    return room()
                if stage == 'primary_activity_groups':
                    return orders()
                assert 'Activity is free text' in prompt and 'EXISTING_INFERRED_GROUPS' in prompt
                return dict(proposals=[
                    proposal('mixing and playback', 'table', [placement('rear')],
                             parts=[dict(category='tv_monitor', relation='on_top')]),
                    proposal('luggage during rehearsal', 'chest_of_drawers', [placement('left')]),
                    proposal('equipment testing and power', 'appliances', [placement('right')]),
                ])

        with TemporaryDirectory(dir=ROOT/'research/audits', prefix='v6_13_test_') as tmp:
            image = Path(tmp) / 'local.png'
            Image.new('RGB', (120, 100), (27, 51, 87)).save(image)
            result_dir = Path(tmp) / 'run'
            world.prepare(result_dir, image_path=image, hfov=90)
            backend = Backend()
            result = world.run(result_dir, backend)
            self.assertEqual(result['exported'], 1, result)
            record = result['records'][0]
            self.assertEqual(record['observed'], 0)
            self.assertEqual(set(record['actual_offscreen_centers_by_region']), {'left', 'rear', 'right'})
            self.assertEqual(record['open_activity_objects'], 4)
            state = read(result_dir / 'scenes/local/completion/world_01/G_full.json')
            self.assertEqual({group['activity_hypothesis'] for group in state['functional_compositions']},
                             {'mixing and playback', 'luggage during rehearsal', 'equipment testing and power'})
            self.assertTrue(all(obj['completion_evidence']['original_cue_ids'] == ['v00'] for obj in state['objects']))
            self.assertEqual(world.run(result_dir, backend)['exported'], 1)
            self.assertEqual(len(backend.calls), 4)
