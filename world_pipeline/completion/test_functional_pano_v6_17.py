"""Exercise free regional choices, explicit support and original RGB evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from ..common import ROOT, read
from . import functional_pano_world_v6_17 as world
from .test_functional_pano_v6_6 import orders
from .test_functional_pano_v6_13 import room
from .test_functional_pano_v6_14 import add, empty_reply, group, visual_input


class OpenExpansion(unittest.TestCase):
    def test_free_groups_and_surface_detail_compile_in_one_world(self):
        class Backend:
            def __init__(self):
                self.calls = []

            def ask(self, image, prompt, path, **kwargs):
                stage = path.parent.parent.name
                self.calls.append(stage)
                if stage=='local_scoped_visual_evidence':
                    return visual_input()
                if stage=='functional_world_program':
                    return room()
                if stage=='early_open_360_plan':
                    return add(empty_reply(),'rear',group('checking gear','table','rear'))
                if stage=='fallback_primary_groups':
                    return orders()
                assert image.getpixel((0,0)) == (12,33,54)
                assert 'EXISTING_GROUPS' in prompt and 'LOCAL_EVIDENCE' in prompt
                if stage=='open_expansion_left':
                    return dict(groups=[group('equipment calibration','chair','left')],details=[])
                if stage=='open_expansion_right':
                    return dict(groups=[group('staging spare gear','shelving','right')],details=[])
                assert stage=='open_expansion_rear'
                detail = dict(host='global_open_rear_00',category='lighting',evidence_ids=['v00'],
                              reason='Separate light for the equipment work surface.')
                return dict(groups=[],details=[detail,detail])

        with TemporaryDirectory(dir=ROOT/'research/audits',prefix='v6_17_test_') as temp:
            folder = Path(temp)
            image = folder/'image.png'
            Image.new('RGB',(120,100),(12,33,54)).save(image)
            root = folder/'run'
            world.prepare(root, image_path=image, hfov=90)
            backend = Backend()
            result = world.run(root,backend)
            self.assertEqual(result['exported'],1,result)
            row = result['records'][0]
            self.assertEqual(row['expansion_objects'],3,result)
            self.assertEqual(set(row['actual_offscreen_centers_by_region']),{'right','rear','left'})
            folder = root/'scenes/image/completion/world_01'
            audit = read(folder/'final_audit.json')
            expansion = audit['regional_expansion']
            self.assertEqual(expansion['rejected_details'][0]['reason'],'surface_already_served')
            relations = audit['authored_layout_relations']
            self.assertTrue(any(row['kind']=='on_top' and row['b']=='hidden_000' for row in relations))
            seen = {x['completion_evidence'].get('expansion_source') for x in read(folder/'G_full.json')['objects']}
            self.assertIn('regional_rgb_surface_detail', seen)
            self.assertTrue((Path(result['report'])/'gallery/image/erp_state_map.png').is_file())
            self.assertEqual(world.run(root,backend)['exported'],1)
            self.assertEqual(len(backend.calls),7)
