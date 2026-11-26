"""Check whole-room placement, evidence scope and the normal state exporter."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from ..common import ROOT, read
from . import functional_pano_global_v6_12 as h
from . import functional_pano_world_v6_12 as world
from .test_functional_pano_v6_4 import observation, observed_row
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_8 import functional_room
from .test_functional_pano_v6_10 import cue, setup


def room():
    f = functional_room('living room',['sofa, books and sideboard'],
                        left='conversation',rear='circulation',right='reading')
    f['directions']['rear'].update(intent='passage',reason='No specific furniture is visible behind the camera.')
    return f


class GlobalActivity(unittest.TestCase):
    def test_generic_unseen_passage_and_scoped_route_have_different_constraints(self):
        f = room()
        rows = [cue('seating','Sofa and edge of a bookshelf.','camera_level'),
                cue('opening','A visible doorway leads to another area.','camera_level')]
        engine,_ = setup(observation(),f,rows,orders())
        profiles = h.evidence_profiles(engine)
        self.assertEqual(h.region_policy(engine,profiles)['rear']['mode'],'uncertain')
        engine.room['directions']['rear']['reason'] = 'A visible doorway requires a clear approach.'
        policy = h.region_policy(engine,profiles)
        self.assertEqual(policy['rear']['mode'],'route_edges')
        geometry = h.Geometry(engine,policy)
        size = np.array([.55,.55,.55])
        floor = engine.calibration['camera_y_floor_proxy_m']
        middle = h.old.Box('stool',np.array([0.,floor+size[1]/2,-engine.radius*.76]),size)
        side = h.old.Box('stool',np.array([.8*engine.radius,floor+size[1]/2,-.87*engine.radius]),size)
        side.center *= np.array([.70,1.,.70])
        self.assertFalse(geometry.eligible(middle,engine.fixed))
        self.assertTrue(geometry.eligible(side,engine.fixed))

    def test_same_level_visual_only_can_furnish_more_than_one_sector(self):
        f = room()
        engine,_ = setup(observation(),f,[cue('seating','Sofa and reading books.','camera_level')],orders())
        results = h.complete(engine)
        self.assertGreaterEqual(len(results['after']),2)
        self.assertTrue(any(row['status']=='placed' and row['role']=='quiet_reading' for row in results['resolution']))
        self.assertTrue(all(h.old.horizontal_ok(box,engine.tangent,engine.radius,engine.bounds,engine.bounds)
                            for group in engine.placed for box in group.boxes))

    def test_upper_floor_equipment_and_architectural_corridor_do_not_open_profiles(self):
        for scene,kind,description,scope in (
                ('gym','exercise','Exercise machine on upper floor.','other_level'),
                ('passage','wall','Narrow masonry shell.','camera_level')):
            f = functional_room(scene,[description],rear='storage')
            engine,_ = setup(observation(),f,[cue(kind,description,scope)],orders())
            self.assertEqual(h.complete(engine)['resolution'],[])
            self.assertFalse(engine.placed)

    def test_assignment_reconsiders_first_pose_to_keep_both_roles(self):
        f = room()
        engine,_ = setup(observation(),f,[cue('seating','Sofa.','camera_level')],orders())
        geometry = h.Geometry(engine,h.region_policy(engine,h.evidence_profiles(engine)))
        def pose(category, sector, xyz, cost):
            obj=h.old.Box(category,np.array(xyz),np.array([.6,.7,.6]))
            group=h.g.prior.Placement(sector,dict(key=category),[obj],[])
            return h.layout.Candidate(group,None,cost,1.)
        requests = [
            ('dressing',dict(visual_cue_ids=[]),[pose('cabinet','rear',(0.,-.9,-3.),0.),
                                                 pose('cabinet','left',(-3.,-.9,0.),.12)]),
            ('secondary_seat',dict(visual_cue_ids=[]),[pose('chair','rear',(0.,-.9,-3.),0.)])]
        picks = h.select(geometry,requests)
        self.assertEqual({k:v.placement.sector for k,v in picks.items()},
                         {'dressing':'left','secondary_seat':'rear'})


class EntryPoint(unittest.TestCase):
    def test_raw_rgb_path_and_committed_360_outputs(self):
        class Backend:
            def __init__(self):
                self.calls = []
            def ask(self,image,prompt,path,**kwargs):
                assert image.getpixel((0,0))==(15,28,40)
                step=path.parent.parent.name
                self.calls.append(step)
                if step=='local_scoped_visual_evidence':
                    return dict(cues=[cue('seating','Sofa, books and a side table.','camera_level')])
                if step=='functional_world_program':
                    assert 'identifiable route' in prompt
                    return room()
                assert 'full off-view sweep' in prompt
                return orders()
        with TemporaryDirectory(dir=ROOT/'research/audits',prefix='v6_12_test_') as temp:
            path=Path(temp)
            image=path/'local.png'
            Image.new('RGB',(96,80),(15,28,40)).save(image)
            target=path/'run'
            world.prepare(target,image_path=image,hfov=90)
            backend=Backend()
            result=world.run(target,backend)
            self.assertEqual(result['exported'],1,result)
            out=target/'scenes/local/completion/world_01'
            state=read(out/'G_full.json')
            self.assertTrue(any(row['completion_evidence'].get('global_role') for row in state['objects']))
            audit=read(out/'final_audit.json')
            self.assertGreaterEqual(len(audit['global_activity']['after']),2)
            self.assertTrue((Path(result['report'])/'gallery/local/erp_state_map.png').is_file())
            self.assertEqual(world.run(target,backend)['exported'],1)
            self.assertEqual(len(backend.calls),3)
