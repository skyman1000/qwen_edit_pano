"""Exercise the observed index failure and the actual closure/export paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from ..common import ROOT, read
from . import functional_pano_closure_v6_8 as c
from . import functional_pano_program_v6_8 as p
from . import functional_pano_world_v6_8 as w
from .test_functional_pano_v6_4 import observation
from .test_functional_pano_v6_5 import function, group
from .test_functional_pano_v6_6 import orders


def functional_room(use, visual_basis, **zones):
    raw = function()
    raw.update(scene_use=use, visual_basis=visual_basis, cue_quality='informative')
    raw['direction_activities'] = {}
    for key, zone in raw['directions'].items():
        zone.update(use=zones.get(key, 'purposeful empty edge'), intent='furnished' if key in zones else 'clear')
    return raw


class FunctionalClosure(unittest.TestCase):
    def test_bad_index_does_not_abort_or_invent_a_cue(self):
        raw = functional_room('living room', ['books', 'bench', 'dresser'], rear='reading', left='grooming')
        raw['direction_activities'] = {
            'rear': [dict(role='reading', cue_index=15, reason='Books imply reading')],
            'left': [dict(role='grooming', cue='mirror', reason='A dresser is visible')],
        }
        f, notes = p.functional(raw)
        self.assertEqual(len(notes), 2)
        self.assertEqual(f['direction_activities']['rear'][0]['role'], 'reading')
        self.assertIsNone(f['direction_activities']['rear'][0]['cue'])
        self.assertIsNone(f['direction_activities']['left'][0]['cue'])
        engine = c.layout7.Layout(observation(), c.legacy_layout_f(f), c.primary_plan(orders(), f), 90, (120,100))
        result = c.complete(engine, f)
        self.assertEqual([row['role'] for row in result['resolution'] if row['status']=='placed'], ['reading'])
        self.assertFalse(any(row.sector == 'left' for row in engine.placed))

    def test_copied_front_cue_has_no_numeric_dependency(self):
        raw = functional_room('bathroom', ['mirror', 'Bath towel'], rear='drying')
        raw['direction_activities'] = {'rear': [dict(role='drying', cue='bath towel', reason='Drying point')]}
        f, notes = p.functional(raw)
        self.assertEqual(notes, [])
        self.assertEqual(f['direction_activities']['rear'][0]['cue'], 'Bath towel')
        self.assertEqual(c.legacy_layout_f(f)['direction_activities']['rear'][0]['cue_index'], 1)

    def test_ordinary_duplicate_fixture_vs_multiple_stations(self):
        value = orders(rear=[group('single', 'bathtub')], left=[group('single', 'bathtub')])
        for use, count in [('bathroom', 1), ('communal bathing spa', 2)]:
            f, _ = p.functional(functional_room(use, ['bathtub'], rear='bathing', left='bathing'))
            plan = c.primary_plan(value, f)
            self.assertEqual(sum(map(len, plan['sectors'].values())), count)

    def test_weak_architecture_and_empty_o_have_no_filler(self):
        raw = functional_room('narrow stone corridor', ['stone wall'], rear='storage')
        raw['cue_quality'] = 'architectural_only'
        f, _ = p.functional(raw)
        engine = c.layout7.Layout(observation(), c.legacy_layout_f(f), c.primary_plan(orders(), f), 90, (120,100))
        self.assertEqual(c.complete(engine, f)['resolution'], [])
        self.assertEqual(engine.placed, [])


class Pipeline(unittest.TestCase):
    def test_conditioned_support_export_and_resume_without_review_call(self):
        class Backend:
            def __init__(self):
                self.stages = []

            def ask(self, image, prompt, path, **settings):
                stage = path.parent.parent.name
                self.stages.append(stage)
                if stage == 'functional_world_program':
                    return functional_room('bathroom', ['bathtub', 'towel'], rear='storage')
                if stage == 'primary_activity_groups':
                    return orders(rear=[group('storage', 'cabinet')])
                raise AssertionError(f'Unexpected stage {stage}')

        with TemporaryDirectory(dir=ROOT/'research/audits', prefix='v6_8_test_') as temporary:
            root = Path(temporary)
            photo = root/'input.png'
            Image.new('RGB', (96,80), 'white').save(photo)
            run = root/'run'
            w.prepare(run, image_path=photo, hfov=90)
            backend = Backend()
            receipt = w.run(run, backend)
            self.assertEqual(receipt['exported'], 1, receipt)
            self.assertEqual(receipt['surface_enrichment_objects'], 1)
            folder = run/'scenes/input/completion/world_01'
            audit = read(folder/'final_audit.json')
            self.assertEqual(audit['realized_top_contacts'], 1)
            self.assertTrue((root/'run_report/gallery/input/erp_state_map.png').is_file())
            self.assertEqual(w.run(run, backend)['exported'], 1)
            self.assertEqual(backend.stages, ['functional_world_program','primary_activity_groups'])


if __name__ == '__main__':
    unittest.main()
