"""CPU regressions for role normalization, circulation and exact support identities."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from ..common import ROOT, read
from . import functional_pano_layout_v6_6 as g
from . import functional_pano_program_v6_6 as p
from . import functional_pano_world_v6_6 as w
from .test_functional_pano_v6_4 import observation, observed_row
from .test_functional_pano_v6_5 import function, group


def orders(**groups):
    return dict(directions={region: groups.get(region, []) for region in p.SECTORS})


class Semantics(unittest.TestCase):
    def test_actual_categories_follow_official_contract(self):
        self.assertEqual(p.canonical('desk'), 'table')
        self.assertEqual(p.canonical('bookshelf'), 'shelving')
        self.assertEqual(p.canonical('floor lamp'), 'lighting')
        self.assertEqual(p.canonical('exercise machine'), 'gym_equipment')
        self.assertEqual(p.canonical('nightstand'), 'chest_of_drawers')
        self.assertNotIn(p.canonical('wardrobe'), p.LABEL_TO_ID)
        self.assertNotIn(p.canonical('statue'), p.LABEL_TO_ID)
        self.assertNotIn(p.canonical('clock'), p.LABEL_TO_ID)
        f = p.functional(function())
        raw = orders(left=[group('work', 'exercise machine'), group('display', 'statue')])
        plan = p.content(raw, f)
        self.assertEqual(plan['sectors']['left'][0]['motif'], 'exercise')
        self.assertEqual(plan['rejected'][0]['reason'], 'unsupported_category')

    def test_open_edge_allowed_without_filling_camera_corridor(self):
        f = p.functional(function(opened=('right',)))
        plan = p.content(orders(right=[group('single', 'door'), group('single', 'sofa')]), f)
        engine = g.Layout(observation(), f, plan, 90, (120, 100))
        self.assertEqual([row.group['anchor'] for row in engine.placed], ['door'])
        door = engine.placed[0].boxes[0]
        self.assertGreater((door.center[0]**2+door.center[2]**2)**.5, .75*engine.radius)
        self.assertEqual(plan['rejected'][0]['reason'], 'clear_space_or_passage_core')

    def test_actual_support_host_and_immutable_observation(self):
        obs = observation(observed_row())
        f = p.functional(function())
        plan = p.content(orders(rear=[group('reading', 'chair')], left=[group('media', 'tv_monitor')]), f)
        engine = g.Layout(obs, f, plan, 90, (90,90))
        sites = engine.site_options()
        index = next(site['site'] for site in sites if site['host']=='table')
        primary, _, _ = w.make_world(obs, f, engine, 90, (90,90))
        self.assertTrue(all(site['host'] != 'chair' for site in sites))
        engine.attach([dict(site=index, category='plant', reason='small reading table decoration'),
                       dict(site=index, category='plant', reason='same role twice')])
        final, flat, audit = w.make_world(obs, f, engine, 90, (90,90))
        self.assertEqual(final['objects'][0], obs['objects'][0])
        self.assertEqual(final['new_object_count'], primary['new_object_count']+1)
        self.assertEqual(audit['surface_enrichment_objects'], 1)
        by_id = {row['id']: row for row in flat['objects']}
        for relation in audit['authored_layout_relations']:
            if relation['kind'] == 'on_top':
                child, host = by_id[relation['a']], by_id[relation['b']]
                self.assertEqual(host['name'], {'plant': 'table', 'tv_monitor': 'cabinet'}[child['name']])
                self.assertAlmostEqual(relation['vertical_gap_m'], 0.)
                self.assertTrue(relation['footprint_contained'])
        self.assertFalse(any(row['intersects_input_box_proxy'] for row in audit['geometry_advisory']['objects']))
        self.assertIn('same_supported_role_in_group', {row['reason'] for row in audit['rejected']})

    def test_added_secondary_group_and_clear_area(self):
        f = p.functional(function())
        f['directions']['left']['intent'] = 'clear'
        engine = g.Layout(observation(), f, p.content(orders(right=[group('work', 'desk')]), f), 90, (128,128))
        before = [box.center.tolist() for box in engine.placed[0].boxes]
        raw = orders(rear=[group('storage','bookshelf')], right=[group('work','desk')], left=[group('display','picture')])
        engine.add_groups(p.content(raw, f, prefix='extra'), secondary=True)
        self.assertEqual([box.center.tolist() for box in engine.placed[0].boxes], before)
        self.assertEqual(engine.diagnostics()['unsatisfied_furnished_regions'], [])
        self.assertEqual({x.sector for x in engine.placed}, {'rear', 'right'})


class Pipeline(unittest.TestCase):
    def test_constant_observation_nested_enrichment_and_resume(self):
        class Backend:
            def __init__(self): self.stages = []

            def ask(self, image, prompt, path, **settings):
                stage = path.parent.parent.name
                self.stages.append(stage)
                if stage == 'functional_world_program':
                    return function()
                if stage == 'primary_activity_groups':
                    return orders(rear=[group('reading','chair')], right=[group('storage', 'cabinet')])
                assert 'SITE_OPTIONS' in prompt
                return dict(secondary=orders(left=[group('work','desk')])['directions'],
                    supported_objects=[dict(site=1, category='plant', reason='reading side table item')])

        with TemporaryDirectory(dir=ROOT / 'research/audits', prefix='v6_6_test_') as tmp:
            root = Path(tmp)
            image = root/'local.png'
            Image.new('RGB', (90,80), '#c2bbb1').save(image)
            run = root/'run'
            self.assertEqual(w.prepare(run, image_path=image, hfov=90)['scheduled'], 1)
            backend = Backend()
            result = w.run(run, backend)
            self.assertEqual(result['exported'], 1)
            assert result['records'][0]['new'] >= 7, result
            self.assertEqual(result['records'][0]['surface_enrichment_objects'], 1)
            folder = run/'scenes/local/completion/world_01'
            self.assertEqual(read(folder/'G_full.json')['completion_model_variant'], p.KIND)
            self.assertTrue((root/'run_report/gallery/local/erp_state_map.png').is_file())
            self.assertEqual(w.run(run, backend)['exported'], 1)
            self.assertEqual(len(backend.stages), 3)


if __name__ == '__main__':
    unittest.main()
