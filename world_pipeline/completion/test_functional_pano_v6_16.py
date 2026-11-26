"""Check clearance refinement without dependence on room labels or architectural cues."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from ..common import ROOT, read, write
from . import functional_pano_refine_v6_16 as spatial
from . import functional_pano_world_v6_16 as world
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_13 import room
from .test_functional_pano_v6_14 import add, empty_reply, group as proposal, visual_input


def box(category, position, size, key):
    return spatial.old.Box(category, np.asarray(position, dtype=float), np.asarray(size, dtype=float), key)


def group(key, boxes, companions=()):
    meta = dict(key=key, companions=list(companions))
    return spatial.g.prior.Placement('rear', meta, boxes, list(range(len(companions))))


def engine(groups=(), observed=(), reservations=(), hfov=90):
    bounds = spatial.old.sector_bounds(hfov)
    angle = np.tan(np.deg2rad(hfov/2))
    def eligible(candidate, occupied):
        return spatial.old.horizontal_ok(candidate, (angle,angle), 6., bounds,bounds) and not any(
            spatial.pano.prior.intersects(candidate, other) for other in occupied)
    return SimpleNamespace(placed=list(groups), reservations=list(reservations),
        fixed=[*observed, *(box for row in groups for box in row.boxes)], topo=dict(remote_object_ids=[]),
        calibration=dict(camera_y_floor_proxy_m=-1.4), bounds=bounds, eligible=eligible)


class GeneralClearance(unittest.TestCase):
    def test_no_geometry_or_objects_is_a_safe_noop(self):
        layout = engine(hfov=58)
        result = spatial.refine(layout)
        self.assertEqual(result['status'], 'baseline_retained')
        self.assertEqual(result['before'], result['after'])

    def test_fixed_observation_and_rigid_support_with_empty_architecture(self):
        fixed = box('chair', (.6,-.9,-2.3), (.5,1.,.5),'obs')
        anchor = box('table', (0.,-1.0,-2.3), (.5,.8,.5),'table')
        lamp = box('lighting', (0.,-.4,-2.3), (.22,.4,.22),'lamp')
        relative = lamp.center-anchor.center
        frozen = fixed.center.copy()
        layout = engine([group('table',[anchor,lamp],[dict(relation='on_top', support_key='table')])], [fixed], hfov=72)
        result = spatial.refine(layout)
        self.assertEqual(result['status'], 'refined')
        self.assertLess(result['after']['squared_clearance_shortfall_m2'], result['before']['squared_clearance_shortfall_m2'])
        np.testing.assert_allclose(lamp.center-anchor.center, relative)
        np.testing.assert_array_equal(fixed.center, frozen)
        self.assertTrue(layout.eligible(anchor,[fixed]))
        self.assertEqual(spatial.g.prior.region(anchor,layout.bounds), 'rear')

    def test_inferred_only_layout_moves_owned_reservation_with_group(self):
        anchor = box('cabinet', (0.,-.9,-3.), (.5,1.,.5),'main')
        other = box('chair', (.6,-.9,-3.), (.5,1.,.5),'secondary')
        lane = spatial.g.access_box(anchor,spatial.old.bearing(180.),-1.4)
        relative = lane.center-anchor.center
        layout = engine([group('main',[anchor]),group('other',[other])], reservations=[lane])
        result = spatial.refine(layout)
        self.assertEqual(result['status'], 'refined')
        self.assertLess(result['after']['squared_clearance_shortfall_m2'], result['before']['squared_clearance_shortfall_m2'])
        np.testing.assert_allclose(lane.center-anchor.center, relative)
        self.assertFalse(spatial.g.footprint_near(lane,other))

    def test_structural_group_does_not_move_without_new_evidence(self):
        anchor = box('door', (0.,-.4,-3.), (.8,2.,.15),'door')
        offset = anchor.center.copy()
        fixed = box('cabinet', (.8,-.9,-3.),(.6,1.,.4),'obs')
        layout = engine([group('door',[anchor])], [fixed])
        result = spatial.refine(layout)
        self.assertEqual(result['status'], 'baseline_retained')
        np.testing.assert_array_equal(anchor.center, offset)

    def test_image_only_batch_runs_with_distinct_camera_fields(self):
        class Backend:
            def ask(self, image, prompt, path, **kwargs):
                stage = path.parent.parent.name
                if stage == 'local_scoped_visual_evidence':
                    return visual_input()
                if stage == 'functional_world_program':
                    return room()
                if stage == 'early_open_360_plan':
                    return add(empty_reply(), 'rear', proposal('equipment checking', 'chair', 'rear'))
                assert stage == 'fallback_primary_groups'
                return orders()
        with TemporaryDirectory(dir=ROOT/'research/audits', prefix='v6_16_test_') as tmp:
            folder = Path(tmp)
            entries = []
            for sid, angle in [('narrow',58.),('wide',116.)]:
                image = folder/f'{sid}.png'
                Image.new('RGB',(144,96),(12,int(angle),30)).save(image)
                entries.append(dict(id=sid, hfov=angle, image=image.name))
            manifest, root = folder/'rgb.json', folder/'run'
            write(manifest, entries)
            world.prepare(root, rgb_list=manifest)
            result = world.run(root, Backend())
            self.assertEqual(result['exported'], 2)
            for row in result['records']:
                self.assertEqual(row['observed'], 0)
                self.assertGreater(row['new'], 0)
                flat = read(root/'scenes'/row['scene']/'completion/world_01/objects_aabb.json')
                self.assertEqual(flat['projection_camera']['hfov_degrees'], 58. if row['scene']=='narrow' else 116.)
