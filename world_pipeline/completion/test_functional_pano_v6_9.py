"""Regression coverage for direct visual cues, flexible sizes and passage edges."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
from PIL import Image

from ..common import ROOT, read
from . import functional_pano_layout_v6_9 as layout
from . import functional_pano_visual_evidence_v6_9 as cues
from . import functional_pano_world_v6_9 as w
from .test_functional_pano_v6_4 import observation
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_8 import functional_room


def kitchen():
    raw = functional_room('furnished', [])
    for zone in raw['directions'].values():
        zone.update(use='walkway', intent='passage')
    return raw


def cooker():
    return dict(cues=[dict(kind='cooking', description='Stove and cooktop with continuous counter',
                          bbox_2d=[110,200,800,650])])


class Geometry(unittest.TestCase):
    def test_pixel_cue_can_enable_hypothesis_with_zero_observed_objects(self):
        obs = observation()
        visual = cues.extract(cooker(), obs)
        f, _ = cues.fuse(kitchen(), visual)
        engine = layout.g.Layout(obs, w.closure.legacy_layout_f(f), w.closure.primary_plan(orders(), f),90,(120,100))
        self.assertFalse(layout.role_proposals(engine, f, {'cues': []})[0])
        audit = layout.choices(engine, f, visual)
        self.assertEqual(audit['profiles'][0]['use_source'], 'localized_visual_cue')
        self.assertTrue(any(row['status']=='placed' for row in audit['resolution']))
        for row in engine.placed:
            for box in row.boxes:
                for sector in engine.bounds:
                    axis = layout.old.bearing(layout.heading(engine, sector))
                    self.assertFalse(layout.corridor_crossing(box, axis, .86, .86*engine.radius))

    def test_picture_box_validation_and_exact_visual_reference(self):
        obs = observation()
        request = cooker()
        request['cues'].append(dict(kind='wall', description='invalid', bbox_2d=[900,200,500,700]))
        visual = cues.extract(request, obs)
        self.assertEqual(len(visual['cues']),1)
        self.assertEqual(visual['rejected'][0]['reason'],'invalid_image_box')
        self.assertEqual(visual['cues'][0]['overlaps_observed_2d'],[])
        self.assertEqual(visual['cues'][0]['image_xyxy'],[.11,.2,.8,.65])
        f = kitchen()
        f['direction_activities']['rear'] = [
            dict(role='preparation', cue='Stove and cooktop with continuous counter', reason='Cooking continues')]
        fused, notes = cues.fuse(f, visual)
        self.assertEqual(notes,[])
        self.assertEqual(fused['direction_activities']['rear'][0]['visual_ids'],['v00'])

    def test_bounded_smaller_sizes_are_tried_when_nominal_cannot_fit(self):
        obs = observation()
        raw = functional_room('bedroom',['bed'],rear='storage')
        f, _ = cues.fuse(raw, {'cues':[]})
        engine = layout.g.Layout(obs, w.closure.legacy_layout_f(f), w.closure.primary_plan(orders(), f),90,(120,100))
        proto = layout.p6.content(orders(rear=[dict(motif='storage',anchor='cabinet',range='outer',
                         reason='Bedroom storage',companions=[])]),f)['sectors']['rear'][0]

        def tight_room(_, box, sector, fixed):
            return max(box.size[[0,2]]) < .85

        with patch.object(layout, 'inside', side_effect=tight_room):
            poses = layout.spatial_options(engine,'rear',proto)
        self.assertTrue(poses)
        self.assertTrue(all(pose.multiplier==.76 for pose in poses))

    def test_structural_corridor_stays_sparse(self):
        raw = kitchen()
        raw.update(scene_use='stone corridor', cue_quality='architectural_only')
        f,_ = cues.fuse(raw, {'cues':[]})
        engine = layout.g.Layout(observation(), w.closure.legacy_layout_f(f),
                                 w.closure.primary_plan(orders(), f),90,(120,100))
        self.assertEqual(layout.choices(engine,f,{'cues':[]})['resolution'],[])


class EntryPoint(unittest.TestCase):
    def test_every_model_call_uses_the_original_rgb_and_only_it_adds_visual_cues(self):
        class Backend:
            def __init__(self):
                self.calls=[]
            def ask(self, image, prompt, path, **kwargs):
                stage = path.parent.parent.name
                assert image.mode=='RGB' and image.size==(100,80) and image.getpixel((17,17))==(30,40,50)
                self.calls.append(stage)
                packet = json.loads(prompt.split('INPUTS_JSON:\n',1)[1])
                if stage == 'local_rgb_evidence':
                    assert 'B' not in packet
                    return cooker()
                assert packet['V']['cues'][0]['description'].startswith('Stove')
                if stage == 'functional_world_program':
                    return kitchen()
                return orders()

        with TemporaryDirectory(dir=ROOT/'research/audits', prefix='v6_9_test_') as temp:
            root=Path(temp)
            photo=root/'input.png'
            Image.new('RGB',(100,80),(30,40,50)).save(photo)
            run=root/'run'
            self.assertEqual(w.prepare(run,image_path=photo,hfov=90)['scheduled'],1)
            backend=Backend()
            result=w.run(run,backend)
            self.assertEqual(result['exported'],1)
            self.assertGreater(result['records'][0]['enrichment']['adaptive_added_objects'],0)
            self.assertEqual(result['records'][0]['image_cues_without_covering_object_box'],1)
            output=run/'scenes/input/completion/world_01'
            audit=read(output/'final_audit.json')
            self.assertTrue(all(row['region_intent']=='passage' for row in audit['adaptive_completion']['resolution']
                                if row['status']=='placed'))
            self.assertTrue((root/'run_report/gallery/input/erp_state_map.png').is_file())
            w.run(run,backend)
            self.assertEqual(backend.calls,['local_rgb_evidence','functional_world_program','primary_activity_groups'])
