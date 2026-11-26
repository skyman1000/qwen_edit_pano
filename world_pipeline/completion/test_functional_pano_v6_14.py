"""Regression tests for early free planning and explicit companion references."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from ..common import ROOT, read
from . import functional_pano_plan_v6_14 as planner
from . import functional_pano_world_v6_14 as world
from .test_functional_pano_v6_4 import observation
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_10 import cue
from .test_functional_pano_v6_13 import placement, room


def visual_input():
    return dict(cues=[cue('work_surface', 'Visible work surfaces and equipment.', 'camera_level')])


def empty_reply():
    return dict(regions={region:dict(intent='uncertain', reason='Evidence is incomplete.', groups=[])
                         for region in planner.REGIONS})


def group(activity, anchor, region, parts=(), refs=('v00',)):
    return dict(activity=activity, anchor=anchor, companions=list(parts), placements=[placement(region)],
                evidence_ids=list(refs), reason='The configuration supports the observed work surfaces.')


def add(raw, region, *groups):
    raw['regions'][region].update(intent='compatible_use', groups=list(groups))
    return raw


def part(category, relation, host, essential=True):
    return dict(category=category, relation=relation, host=host, essential=essential)


class FreePlan(unittest.TestCase):
    def test_invalid_optional_part_and_unknown_ids_do_not_discard_supported_group(self):
        observed = observation()
        visual = world.evidence.extract(visual_input(), observed)
        topo = world.evidence.build(visual, 90)
        f, _ = world.evidence.functional(room(), visual, topo)
        plan = world.prior.closure.primary_plan(orders(), f)
        engine = planner.Layout(observed, f, plan, 90, (120,100), visual, topo)
        reply = add(empty_reply(), 'rear', group('inspecting precision components', 'chair', 'rear', [
            part('ceiling', 'above', 0, essential=False), part('table', 'beside', 0),
            part('lighting', 'on_top', 2)], refs=('v00','missing')))
        parsed = planner.validate(reply, engine)
        self.assertEqual(len(parsed['accepted']), 1)
        item = parsed['accepted'][0]
        self.assertEqual(item['ignored_ids'], ['missing'])
        self.assertEqual(item['ignored_parts'][0]['index'], 1)
        self.assertEqual([(p['category'], p['host']) for p in item['companions']], [('table', 0), ('lighting', 1)])
        self.assertEqual(planner.realize(engine, parsed)['resolution'][0]['status'], 'placed')

    def test_empty_reply_with_local_use_evidence_gets_one_reconsideration(self):
        observed = observation()
        visual = world.evidence.extract(visual_input(), observed)
        topo = world.evidence.build(visual, 90)
        f, _ = world.evidence.functional(room(), visual, topo)
        plan = world.prior.closure.primary_plan(orders(), f)
        engine = planner.Layout(observed, f, plan, 90, (120, 100), visual, topo)

        class Backend:
            def ask(self, image, prompt, path, **kwargs):
                if path.parent.parent.name == 'first_360_object_plan':
                    return empty_reply()
                assert path.parent.parent.name == 'reconsider_360_object_plan'
                assert 'PREVIOUS_ASSESSMENTS' in prompt
                return add(empty_reply(), 'rear', group('checking parts', 'chair', 'rear'))

        with TemporaryDirectory() as tmp:
            parsed, _ = world.infer_plan(engine, dict(observed=[]), Image.new('RGB', (120,100)),
                                         Backend(), Path(tmp), 3407, None, False)
        self.assertEqual(parsed['decision'], 'reconsidered_plan')
        self.assertEqual([row['activity'] for row in parsed['accepted']], ['checking parts'])
        self.assertFalse(engine.placed)

    def test_three_open_functions_and_chain_support_through_normal_runner(self):
        reply = add(empty_reply(), 'rear', group('checking small components', 'chair', 'rear', [
            part('table', 'beside', 0), part('lighting', 'on_top', 1)]))
        add(reply, 'left', group('media playback setup', 'cabinet', 'left', [part('tv_monitor', 'on_top', 0)]))
        add(reply, 'right', group('electrical equipment conditioning', 'appliances', 'right'))

        class Backend:
            def __init__(self):
                self.calls = []

            def ask(self, image, prompt, path, **kwargs):
                assert image.getpixel((0,0)) == (22, 34, 55)
                stage = path.parent.parent.name
                self.calls.append(stage)
                if stage=='local_scoped_visual_evidence':
                    return visual_input()
                if stage=='functional_world_program':
                    return room()
                assert stage=='first_360_object_plan'
                assert 'LOCAL_EVIDENCE' in prompt and 'EXISTING_INFERRED_GROUPS' not in prompt
                return reply

        with TemporaryDirectory(dir=ROOT/'research/audits', prefix='v6_14_test_') as temp:
            folder = Path(temp)
            image = folder/'local.png'
            Image.new('RGB', (120,100), (22,34,55)).save(image)
            root = folder/'run'
            world.prepare(root, image_path=image, hfov=90)
            backend = Backend()
            result = world.run(root, backend)
            self.assertEqual(result['exported'], 1, result)
            self.assertEqual(result['open_activity_objects'], 6)
            self.assertEqual(set(result['actual_offscreen_centers_by_region']), set(planner.REGIONS))
            self.assertEqual(len(backend.calls), 3)
            out = root/'scenes/local/completion/world_01'
            state = read(out/'G_full.json')
            table = next(obj for obj in read(out/'objects_aabb.json')['objects'] if obj['name']=='table')
            lighting = next(obj for obj in read(out/'objects_aabb.json')['objects'] if obj['name']=='lighting')
            relations = read(out/'final_audit.json')['authored_layout_relations']
            self.assertIn((lighting['id'], table['id']), {(r['a'], r['b']) for r in relations if r['kind']=='on_top'})
            self.assertEqual(state['observed_object_count'], 0)
            self.assertTrue((Path(result['report'])/'gallery/local/erp_state_map.png').is_file())
            self.assertEqual(world.run(root, backend)['exported'], 1)
            self.assertEqual(len(backend.calls), 3)
