"""CPU checks for the state compiler and actual factorial experiment wiring."""
import copy
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from ..build_polished_world import atomic_json, read
from . import state_ablation as a


def fixture():
    def obj(oid, name, xyz, evidence, cid):
        return dict(track_id=oid, description=name, raw_category='objects',
            category_id=dict(value=cid, valid=True), center_local_m=dict(value=xyz, valid=True),
            size_aabb_local_m=dict(value=[.2,.3,.4], valid=True), local_evidence=evidence)
    state = dict(frame='local_view_x_right_y_image_up_z_forward_metres', scene_gt_used=False,
        completion_reason='SHOULD_NEVER_APPEAR', objects=[
            obj('obs', 'telephone', [0, 9, 2], 'visible', 39),
            obj('a', 'chair', [-1, 1234.5, -1], 'unobserved', 3),
            obj('b', 'chair', [1, -1234.5, 0], 'unobserved', 3)])
    labels = [dict(id=o['track_id'], code='N'+str(i)) for i,o in enumerate(state['objects'])]
    return state, labels


class CompilerTests(unittest.TestCase):
    def test_names_instances_camera_directions_and_unverified_geometry_are_separate(self):
        state, labels = fixture(); before = copy.deepcopy(state)
        spec = a.compile_state(state, labels)
        self.assertEqual(state, before)
        self.assertEqual(spec['hidden_count'], 2)
        self.assertEqual(spec['text'].count('One "chair"'), 2)
        self.assertIn('1 "telephone"', spec['text'])
        self.assertIn('rear-left, azimuth -135 degrees', spec['text'])
        self.assertIn('right, azimuth +90 degrees', spec['text'])
        self.assertNotIn('1234.5', spec['text'])
        self.assertNotIn('SHOULD_NEVER_APPEAR', spec['text'])
        self.assertTrue(all(x['height_constraint'] is None for x in spec['objects']))
        # A coarse numerical class must never replace the specific name.
        self.assertNotIn('39', spec['text'])

    def test_seam_poles_and_evidence_validation(self):
        self.assertEqual(a.direction(180), 'rear'); self.assertEqual(a.direction(-180), 'rear')
        self.assertEqual(a.direction(-90), 'left'); self.assertEqual(a.direction(0), 'forward')
        state, labels = fixture(); state['objects'][1]['center_local_m']['value'] = [0,1,0]
        spec = a.compile_state(state, labels)
        self.assertIsNone(spec['objects'][1]['azimuth_deg'])
        self.assertIn('horizontal direction unspecified', spec['text'])
        state['objects'][1]['local_evidence'] = 'unknown'
        with self.assertRaises(ValueError): a.compile_state(state, labels)

    def test_factorial_prompts_and_reference_counts_are_orthogonal(self):
        state, labels = fixture(); case = dict(id='example', seed=123, state_specification=a.compile_state(state, labels))
        protocol = dict(negative_prompt=' ',steps=28,text_cfg=4.,pano_lora_scale=.5,
            base_snapshot='/base',base_checkpoint='/pano',base_files={})
        self.assertEqual(a.arm_prompt(case,'local'), a.arm_prompt(case,'layout'))
        self.assertEqual(a.arm_prompt(case,'state'), a.arm_prompt(case,'layout_state'))
        self.assertEqual(a.arm_prompt(case,'state'), a.ROLE_PROMPT+'\n\n'+case['state_specification']['text'])
        self.assertEqual([a.expected(protocol,case,x)['reference_images'] for x in a.ARMS], [1,2,1,2])
        self.assertEqual([a.expected(protocol,case,x)['scene_specific_text'] for x in a.ARMS], [False,False,True,True])

    def test_resume_rejects_wrong_text_and_actual_reference_count(self):
        state, labels = fixture(); case=dict(id='example', seed=123, state_specification=a.compile_state(state,labels))
        protocol=dict(cases=[case],negative_prompt=' ',steps=28,text_cfg=4.,pano_lora_scale=.5,
            base_snapshot='/base',base_checkpoint='/pano',base_files={})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'generation/example';folder.mkdir(parents=True)
            execution={'gpu':'fixture'};atomic_json(root/'EXECUTION.json',execution)
            for arm, flags in a.ARMS.items():
                refs=2 if flags['layout'] else 1
                observed=dict(cfg_calls=dict(cond=28,uncond=28),forward_calls=56,
                    reference_counts=[refs],VL_image_counts=[refs,refs],first_target_matches_explicit_noise=True)
                atomic_json(folder/(arm+'.json'),dict(**a.expected(protocol,case,arm),execution=execution,observed=observed))
                Image.new('RGB',(16,8)).save(folder/(arm+'.png'))
            self.assertEqual(a.pending(root,protocol),[])
            path=folder/'state.json'; original=read(path); bad=copy.deepcopy(original);bad['prompt']=a.ROLE_PROMPT
            atomic_json(path,bad)
            with self.assertRaises(ValueError): a.pending(root,protocol)
            bad=copy.deepcopy(original);bad['observed']['reference_counts']=[2];atomic_json(path,bad)
            with self.assertRaises(ValueError): a.pending(root,protocol)

    def test_actual_three_case_inputs_are_not_changed_or_dropped(self):
        # Reads existing source states only; temporary output contains no GPU generation.
        source=read(a.SOURCE/'PROTOCOL.json')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=a.prepare(root,a.SOURCE,'1,4,6')
            self.assertEqual(p['images'],12)
            self.assertEqual([x['objects'] for x in p['cases']],[14,18,8])
            for case,index in zip(p['cases'],(0,3,5)):
                self.assertEqual(case['state'],source['cases'][index]['state'])
                self.assertEqual(case['layout'],source['cases'][index]['layout'])
                self.assertEqual(len(case['state_specification']['objects']),case['objects'])
                self.assertEqual(case['seed'],source['cases'][index]['seed'])
            self.assertEqual(a.prepare(root,a.SOURCE,'1,4,6'),p)
            with self.assertRaises(ValueError): a.prepare(root,a.SOURCE,'1')


if __name__=='__main__': unittest.main()
