"""Exercise activity dependencies, local scope, support identity and the CLI runner."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from ..common import ROOT, read
from . import functional_pano_affordances_v6_11 as a
from . import functional_pano_world_v6_11 as w
from .test_functional_pano_v6_4 import observation, observed_row
from .test_functional_pano_v6_5 import group
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_8 import functional_room
from .test_functional_pano_v6_10 import cue, setup


class ActivityDependencies(unittest.TestCase):
    def test_activity_and_nearby_satisfaction_control_the_side_surface(self):
        f = functional_room('living room', ['a sofa'], rear='conversation')
        engine, plan = setup(observation(), f, [], orders(rear=[group('conversation','sofa')]))
        w.layout.primary_layout(engine, plan)
        # The motif supplies its own table, so removal of that table exposes the missing relation.
        activity = engine.placed[0]
        table = next(box for box in activity.boxes if box.category=='table')
        self.assertNotIn('reachable_side_surface',{need.role for need in a.derive(engine)})
        engine.fixed.remove(table)
        self.assertIn('reachable_side_surface',{need.role for need in a.derive(engine)})
        engine.placed.clear()
        self.assertFalse(a.derive(engine))

    def test_preparation_appliance_requires_local_visual_evidence(self):
        f = functional_room('kitchen', ['stove and counter'], rear='preparation')
        for scope in ('camera_level','through_opening'):
            with self.subTest(scope=scope):
                engine, plan = setup(observation(),f,[cue('cooking','A kettle on the kitchen counter.',scope)],
                                     orders(rear=[group('preparation','counter')]))
                w.layout.primary_layout(engine,plan)
                roles={need.role for need in a.derive(engine)}
                self.assertEqual('small_preparation_equipment' in roles, scope=='camera_level')

    def test_surface_preserves_actual_host_and_observation(self):
        obs = observation(observed_row())
        f = functional_room('kitchen', ['a kettle and counter'], rear='preparation')
        engine, plan = setup(obs, f, [cue('cooking','A kettle on the kitchen counter.','camera_level')],
                             orders(rear=[group('preparation','counter')]))
        w.layout.primary_layout(engine,plan)
        rows = a.complete(engine)
        state,flat,audit = w.make_world(obs,engine.room,engine,90,(100,80),station=rows)
        self.assertEqual(state['objects'][:1],obs['objects'])
        entities = {row['id']:row for row in flat['objects']}
        kettle = next(row for row in rows if row['role']=='small_preparation_equipment')
        self.assertEqual(kettle['status'],'placed')
        rel = next(row for row in audit['authored_layout_relations'] if row['a']==kettle['entity_id'])
        self.assertEqual(rel['b'],kettle['parent_id'])
        self.assertEqual(entities[rel['b']]['name'],'counter')
        self.assertAlmostEqual(rel['vertical_gap_m'],0.)
        self.assertTrue(rel['footprint_contained'])
        self.assertLess(entities[rel['a']]['center_local_m'][2],0.)
        child = next(box for box in engine.fixed if box.key==kettle['child_key'])
        self.assertIsNone(a.old.box_conflict(child,[box for box in engine.fixed if box.key!=child.key]))
        self.assertTrue(np.isfinite(entities[rel['a']]['center_local_m']).all())

    def test_overhead_cue_does_not_clear_unknown_floor_or_reopen_access(self):
        raw = functional_room('attic nook',['armchair under sloped ceiling','wood floor'])
        raw['directions']['rear'].update(use='ceiling',reason='The rear is unseen under the sloped ceiling.')
        raw['directions']['left'].update(use='ceiling',reason='Unseen slope but keep the passage clear.')
        cues = [cue('seating','An armchair under a sloped ceiling.','camera_level'),
                cue('floor','The continuous wood floor.','camera_level')]
        prior,plan = setup(observation(),raw,cues,orders())
        program,opportunities = a.lower_floor_opportunities(prior.room,prior.visual)
        self.assertEqual([row['region'] for row in opportunities],['rear'])
        self.assertEqual(program['directions']['left']['intent'],'clear')
        engine = w.layout.Layout(observation(),program,plan,90,(100,80),prior.visual,prior.topo)
        result = a.furnish_low_floor(engine,opportunities)
        self.assertEqual(result[0]['status'],'placed')
        self.assertEqual(result[0]['region'],'rear')
        self.assertLess(engine.placed[0].boxes[0].size[1],.60)
        without_floor = dict(prior.visual,cues=prior.visual['cues'][:1])
        self.assertFalse(a.lower_floor_opportunities(prior.room,without_floor)[1])

    def test_station_rejects_box_intrusion_even_if_old_volume_tolerance_accepts_it(self):
        f = functional_room('living room',['sofa'],rear='reading')
        engine,_ = setup(observation(),f,[],orders())
        size = np.array([.6,.6,.6])
        engine.fixed.append(a.old.Box('table',np.array([0.,-1.,-2.8]),size,'peer'))
        candidate = a.old.Box('shelving',np.array([.55,-1.,-2.8]),size)
        self.assertTrue(engine.eligible(candidate,engine.fixed))
        self.assertFalse(a.fits_without_penetration(engine,candidate))
        candidate.center[0] = .60
        self.assertTrue(a.fits_without_penetration(engine,candidate))


class Pipeline(unittest.TestCase):
    def test_fresh_uses_local_pixels_and_resume_reuses_commit(self):
        class Backend:
            def __init__(self):
                self.requests = []

            def ask(self,image,prompt,path,**settings):
                assert image.getpixel((0,0))==(21,42,63)
                stage=path.parent.parent.name
                self.requests.append(stage)
                if stage=='local_scoped_visual_evidence':
                    return dict(cues=[cue('cooking','A kettle on the kitchen counter.','camera_level')])
                if stage=='functional_world_program':
                    assert 'complementary functions' in prompt
                    return functional_room('kitchen',['a kettle and counter'],rear='preparation')
                assert 'complementary activities' in prompt
                return orders(rear=[group('preparation','counter')])

        with TemporaryDirectory(dir=ROOT/'research/audits',prefix='v6_11_test_') as temp:
            directory=Path(temp)
            photo=directory/'input.png'
            Image.new('RGB',(100,80),(21,42,63)).save(photo)
            root=directory/'run'
            w.prepare(root,image_path=photo,hfov=90)
            model=Backend()
            result=w.run(root,model)
            self.assertEqual(result['exported'],1,result)
            scene=root/'scenes/input'
            trace=read(scene/'completion/world_01/scm_trace.json')
            self.assertTrue(any(row['role']=='preparation_storage' and row['status']=='placed'
                                for row in trace['values']['station_needs']))
            self.assertTrue((Path(result['report'])/'gallery/input/erp_state_map.png').is_file())
            self.assertEqual(w.run(root,model)['exported'],1)
            self.assertEqual(model.requests,['local_scoped_visual_evidence','functional_world_program',
                                             'primary_activity_groups'])
