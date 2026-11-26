"""Test complementary coverage with early model-authored proposals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from ..common import ROOT, read
from . import functional_pano_fusion_v6_15 as fusion
from . import functional_pano_world_v6_15 as world
from .test_functional_pano_v6_5 import group as primary_group
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_10 import cue
from .test_functional_pano_v6_12 import room
from .test_functional_pano_v6_14 import add, empty_reply, group, part


class ComplementaryPlan(unittest.TestCase):
    def test_unlocated_rear_route_is_only_a_hypothesis(self):
        assessments = {side:dict(intent='circulation', reason='Possibly a route.') for side in fusion.plan14.REGIONS}
        policy = {side:dict(route_support_ids=['v01'] if side=='left' else []) for side in assessments}
        result = fusion.regional_plan(SimpleNamespace(regional_policy=policy), dict(assessments=assessments))
        self.assertEqual(result['assessments']['rear']['intent'], 'uncertain')
        self.assertEqual(result['assessments']['left']['intent'], 'circulation')
        self.assertEqual(assessments['rear']['intent'], 'circulation')

    def test_one_stair_evidence_cannot_support_two_layout_instances(self):
        stairs = dict(kind='stairs', description='A staircase.', image_xyxy=[.10,.20,.35,.50],
                      overlaps_observed_2d=[])
        repeated = dict(stairs, image_xyxy=[.12,.21,.34,.49])
        separate = dict(stairs, image_xyxy=[.75,.20,.93,.50])
        engine = SimpleNamespace(fixed=[], prior_fixed=0, topo=dict(remote_object_ids=[]),
                                 current_visual=dict(cues=[stairs, repeated]))
        self.assertEqual(fusion.remaining_stair_support(engine, []), 1)
        placed = [SimpleNamespace(category='stairs')]
        self.assertEqual(fusion.remaining_stair_support(engine, placed), 0)
        engine.current_visual['cues'].append(separate)
        self.assertEqual(fusion.remaining_stair_support(engine, placed), 1)

    def test_one_open_group_does_not_stop_unrelated_complementary_layout(self):
        class Backend:
            def __init__(self):
                self.stages = []

            def ask(self, image, prompt, path, **kwargs):
                stage = path.parent.parent.name
                self.stages.append(stage)
                if stage=='local_scoped_visual_evidence':
                    return dict(cues=[cue('seating','A sofa and reading books.','camera_level')])
                if stage=='functional_world_program':
                    return room()
                if stage=='early_open_360_plan':
                    assert 'EXISTING_INFERRED_GROUPS' not in prompt
                    return add(empty_reply(), 'rear', group('video playback', 'cabinet', 'rear',
                                                           [part('tv_monitor','on_top',0)]))
                assert stage=='fallback_primary_groups'
                return orders(right=[primary_group('single','table')])

        with TemporaryDirectory(dir=ROOT/'research/audits', prefix='v6_15_test_') as tmp:
            folder = Path(tmp)
            image = folder/'local.png'
            Image.new('RGB', (120,100), (13,20,42)).save(image)
            root = folder/'run'
            world.prepare(root, image_path=image, hfov=90)
            backend = Backend()
            result = world.run(root, backend)
            self.assertEqual(result['exported'], 1, result)
            record = result['records'][0]
            self.assertEqual(record['open_activity_objects'], 2)
            self.assertGreater(record['new'], record['open_activity_objects'])
            self.assertLess(backend.stages.index('early_open_360_plan'), backend.stages.index('fallback_primary_groups'))
            out = root/'scenes/local/completion/world_01'
            audit = read(out/'final_audit.json')
            self.assertTrue(any(row['source']=='fixed_prior' and row['status']=='placed'
                                for row in audit['global_activity']['resolution']))
            self.assertTrue((Path(result['report'])/'gallery/local/erp_state_map.png').is_file())
            self.assertEqual(world.run(root, backend)['exported'], 1)
            self.assertEqual(len(backend.stages), 4)
