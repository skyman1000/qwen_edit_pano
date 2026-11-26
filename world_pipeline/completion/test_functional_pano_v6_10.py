"""Scope interventions, singleton handling, joint placement and end-to-end export."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import numpy as np

from ..common import ROOT, read
from . import functional_pano_layout_v6_10 as g
from . import functional_pano_topology_v6_10 as t
from . import functional_pano_world_v6_10 as w
from .test_functional_pano_v6_4 import observation, observed_row
from .test_functional_pano_v6_5 import group
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_8 import functional_room


def cue(kind, description, scope=None):
    row = dict(kind=kind,description=description,bbox_2d=[200,100,500,400])
    if scope is not None:
        row.update(scope=scope,scope_reason='The observed target has a visible boundary.')
    return row


def setup(obs, f_value, cue_rows, primary):
    v=t.extract(dict(cues=cue_rows),obs)
    graph=t.build(v,90)
    f,_=t.functional(f_value,v,graph)
    plan=w.closure.primary_plan(primary,f)
    return g.Layout(obs,f,plan,90,(100,80),v,graph),plan


class Scope(unittest.TestCase):
    def test_not_carrying_upper_floor_objects_into_current_level(self):
        raw=orders(rear=[group('exercise','gym_equipment')])
        f=functional_room('gym',['Exercise machine visible.'],rear='exercise')
        upper=[cue('exercise','Exercise machine on upper level, through glass barrier.','camera_level')]
        local=[cue('exercise','Exercise machine and weights on rubber floor.','camera_level')]
        distant, plan=setup(observation(),f,upper,raw)
        near, near_plan=setup(observation(),f,local,raw)
        self.assertEqual(distant.topo['scoped_cues'],{'v00':'other_level'})
        self.assertEqual(distant.room['visual_basis'],[])
        self.assertEqual(g.primary_layout(distant,plan)['removed'][0]['reason'],'only_remote_evidence_for_fixture')
        self.assertFalse(g.secondary_layout(distant)['resolution'])
        self.assertEqual(g.primary_layout(near,near_plan)['resolution'][0]['status'],'placed')

    def test_seen_bed_blocks_second_bed_and_not_its_independent_companion(self):
        bed=deepcopy(observed_row())
        bed['category_id']['value']=g.prior.p6.LABEL_TO_ID['bed']
        obs=observation(bed)
        raw=orders(rear=[group('sleeping','bed')])
        f=functional_room('bedroom',['A bed and headboard.'],rear='sleeping')
        engine,plan=setup(obs,f,[cue('sleeping','A bed and headboard.','camera_level')],raw)
        report=g.primary_layout(engine,plan)
        self.assertEqual(report['removed'][0]['category'],'bed')
        self.assertTrue(engine.placed)
        self.assertFalse(any(box.category=='bed' for row in engine.placed for box in row.boxes))
        state,_,_=w.make_world(obs,engine.room,engine,90,(100,80))
        self.assertEqual(state['objects'][0],obs['objects'][0])

    def test_opening_scope_stays_local_while_outdoor_contents_are_removed(self):
        obs=observation()
        v=t.extract(dict(cues=[cue('opening','Window through which exterior space is visible.'),
                               cue('seating','Outdoor seating beyond the threshold.','outdoors')]),obs)
        graph=t.build(v,90)
        self.assertEqual(graph['remote_context_ids'],['v01'])
        self.assertEqual(graph['front_apertures'][0]['id'],'v00')
        self.assertLess(graph['front_apertures'][0]['front_bearings_deg'][0],0)
        self.assertFalse(graph['hidden_topology_observed'])

    def test_joint_assignment_can_choose_another_sector(self):
        f=functional_room('living',['sofa'],left='seating',rear='storage')
        engine,_=setup(observation(),f,[],orders())
        def pose(key, sector, x, z, cost):
            box=g.old.Box('chair',np.array([x,-1.,z]),np.array([.7,.7,.7]), key)
            return g.Candidate(g.g.prior.Placement(sector,dict(key=key),[box],[]),None,cost,1.)
        picks=g.choose(engine,[dict(role='seating',weight=1.3,candidates=[pose('a','left',-2,0,0.),pose('a','rear',0,-2,.15)]),
                               dict(role='storage',weight=1.3,candidates=[pose('b','left',-2.1,0,0.)])],'secondary')
        self.assertEqual([row['region'] for row in picks],['rear','left'])


class EntryPoint(unittest.TestCase):
    def test_three_calls_share_original_pixels_scope_trace_and_resumable_export(self):
        class Backend:
            def __init__(self):
                self.events=[]
            def ask(self,image,prompt,path,**kwargs):
                assert image.getpixel((0,0))==(10,20,30)
                step=path.parent.parent.name
                self.events.append(step)
                if step=='local_scoped_visual_evidence':
                    return dict(cues=[cue('seating','Sofa, side table and reading books.','camera_level')])
                assert 'camera_level' in json.loads(prompt.split('INPUTS_JSON:\n',1)[1])['T']['scoped_cues'].values()
                if step=='functional_world_program':
                    return functional_room('living room',['Sofa and reading books.'],rear='reading')
                return orders()
        with TemporaryDirectory(dir=ROOT/'research/audits',prefix='v6_10_test_') as temp:
            folder=Path(temp)
            image=folder/'local.png'
            Image.new('RGB',(100,80),(10,20,30)).save(image)
            run=folder/'run'
            w.prepare(run,image_path=image,hfov=90)
            backend=Backend()
            result=w.run(run,backend)
            self.assertEqual(result['exported'],1)
            self.assertGreater(result['records'][0]['new'],0)
            audit=read(run/'scenes/local/completion/world_01/final_audit.json')
            self.assertIn('v00',audit['spatial_topology']['current_context_ids'])
            self.assertFalse(audit['calibration']['room_boundary_verified'])
            self.assertTrue((folder/'run_report/gallery/local/erp_state_map.png').is_file())
            w.run(run,backend)
            self.assertEqual(len(backend.events),3)
