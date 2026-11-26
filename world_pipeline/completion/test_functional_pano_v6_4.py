"""CPU checks for one-world semantics and replay of the two saved v6.3.1 cases."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import unittest

import numpy as np
from PIL import Image

from ..common import ROOT, field, read, sha
from . import functional_pano_contracts_v6_4 as c
from . import functional_pano_geometry_v6_4 as geo
from . import functional_pano_runtime_v6_4 as runtime
from . import functional_pano_world_v6_4 as world
from .geometry import graph
from .scene_completion import view_check

SOURCE = ROOT / 'qwen_edit_pano/outputs/functional_pano_v6_3_1_validation21_20261118_001'


def function():
    return dict(scene_use='entry and storage', visual_basis=[], unseen_organization='entry storage may continue',
                activity_groups=[dict(activity='storage', organization='compatible furnishings', observed_anchor_ids=[])],
                assumptions=[], visible_omissions='none identified')


def object_row(key, category='table', xyz=(0, 0, -2), size=(.6, .5, .5), visibility=None):
    return dict(key=key, category=category, role='functional furnishing', size_m=list(size),
                placement=dict(mode='center', center_m=list(xyz)),
                visibility=visibility if visibility is not None else dict(mode='outside_fov'))


def observed_row(key='obs_000', category='chair', xyz=(0, 0, 2), size=(.6, 1, .6)):
    return dict(track_id=key, category_id=field(c.LABEL_TO_ID[category]), raw_category='original estimated name',
                center_local_m=field(list(xyz)), size_aabb_local_m=field(list(size)), local_evidence='visible',
                bbox2d_visible_xyxy_norm=field([.3, .3, .7, .7]), in_primary_room=field(None))


def observation(*objects):
    return dict(graph('test', 'val', 'observed', list(objects), 'test_hash'), scene_gt_used=False)


def plan(*objects, groups=(), relations=()):
    return dict(world_reason='one compatible hypothesis', new_objects=list(objects), groups=list(groups),
                unrepresented_roles=[], relations=list(relations))


def operation(op, **fields):
    return dict(op=op, reason='controlled test change', **fields)


def review(*edits):
    return dict(reason='controlled review of one plan', edits=list(edits))


class Contracts(unittest.TestCase):
    def test_keep_and_update_are_atomic_and_identity_is_stable(self):
        o, f = observation(observed_row()), function()
        initial = c.proposal(plan(object_row('first'), object_row('second', 'plant')), o, f)
        saved = deepcopy(initial)
        self.assertEqual(c.apply_review(review(), initial, o, f), initial)
        changed = c.apply_review(review(operation('discard', id='hidden_000'),
                                        operation('add', object=object_row('new_door', 'door'))), initial, o, f)
        self.assertEqual([x['key'] for x in changed['new_objects']], ['hidden_001', 'hidden_002'])
        self.assertEqual(initial, saved)
        with self.assertRaisesRegex(ValueError, 'existing inferred ID'):
            c.apply_review(review(operation('update', id='obs_000', changes={'role': 'overwrite'})), initial, o, f)
        with self.assertRaisesRegex(ValueError, 'existing inferred ID'):
            c.apply_review(review(operation('add', object=object_row('new_door', 'door')),
                                  operation('discard', id='hidden_002')), initial, o, f)

    def test_dangling_placement_requires_explicit_resolution(self):
        o, f = observation(), function()
        child = object_row('lamp', 'lighting')
        child['placement'] = dict(mode='offset', parent_ref='desk', offset_m=[0, .4, 0])
        initial = c.proposal(plan(object_row('desk'), child), o, f)
        with self.assertRaisesRegex(ValueError, 'unknown placement parent'):
            c.apply_review(review(operation('discard', id='hidden_000')), initial, o, f)
        result = c.apply_review(review(operation('discard', id='hidden_000'),
                operation('update', id='hidden_001', changes=dict(placement=dict(mode='center', center_m=[0, 0, -2])))),
                initial, o, f)
        self.assertEqual(result['new_objects'][0]['key'], 'hidden_001')
        self.assertEqual(result['new_objects'][0]['placement']['mode'], 'center')
        cyclic = deepcopy(child)
        cyclic['placement']['parent_ref'] = 'lamp'
        with self.assertRaisesRegex(ValueError, 'Cyclic placement: lamp -> lamp'):
            c.proposal(plan(object_row('desk'), cyclic), o, f)

    def test_merge_to_observed_preserves_members_and_rewires_children(self):
        group = dict(key='reading', activity='reading', reason='room use', function_ref=0,
                     members=[dict(ref='extra', role='seat'), dict(ref='obs_000', role='seat')])
        chair = object_row('extra', 'chair', (0, 0, 2))
        lamp = object_row('lamp', 'lighting')
        lamp['placement'] = dict(mode='offset', parent_ref='extra', offset_m=[0, 1, 0])
        o, f = observation(observed_row()), function()
        initial = c.proposal(plan(chair, lamp, groups=[group]), o, f)
        final = c.apply_review(review(operation('merge', id='hidden_000', canonical_id='obs_000')), initial, o, f)
        self.assertEqual(final['new_objects'][0]['placement']['parent_ref'], 'obs_000')
        self.assertEqual(final['groups'][0]['members'], [dict(ref='obs_000', role='seat')])
        with self.assertRaisesRegex(ValueError, 'same pinned category'):
            c.apply_review(review(operation('merge', id='hidden_001', canonical_id='obs_000')), initial, o, f)

    def test_fresh_keys_and_claims_must_trace_to_valid_sources(self):
        bad = object_row('table', visibility=dict(mode='occluded_candidate', occluder_ref='table'))
        with self.assertRaisesRegex(ValueError, 'frozen obs_'):
            c.proposal(plan(bad), observation(), function())
        with self.assertRaisesRegex(ValueError, 'fresh local key'):
            c.proposal(plan(object_row('obs_123')), observation(), function())
        for category in ('clock', 'furniture', 'objects', 'misc'):
            with self.subTest(category=category), self.assertRaisesRegex(ValueError, 'category'):
                c.proposal(plan(object_row('candidate', category)), observation(), function())

    def test_parser_rejects_ambiguous_or_truncated_outputs(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1', '[]', '{"a":1} {}'):
            with self.subTest(raw=raw), self.assertRaises(runtime.InvalidAnswer):
                runtime.parse_answer(raw)
        self.assertEqual(runtime.parse_answer('```json\n{"edits":[]}\n```'), {'edits': []})


class Geometry(unittest.TestCase):
    def test_box_margin_agrees_with_pinhole_frustum(self):
        rng = np.random.default_rng(46)
        for hfov, dims in ((82, (128, 96)), (120, (90, 150)), (35, (90, 90))):
            tx = math.tan(math.radians(hfov) / 2)
            for center, half in zip(rng.uniform(-4, 4, (50, 3)), rng.uniform(.05, 1.6, (50, 3))):
                exact = view_check(center, half * 2, hfov, dims)['intersects_input_box_proxy']
                self.assertEqual(exact, bool(geo.signed_box_frustum_margin(center, half, (tx, tx * dims[1] / dims[0])) <= 0))

    def test_rear_polar_and_child_follow_only_their_parent(self):
        rear = object_row('sofa', 'sofa')
        rear['placement'] = dict(mode='polar', azimuth_deg=180, horizontal_range_m=3., center_y_m=-.2)
        plant = object_row('plant', 'plant')
        plant['placement'] = dict(mode='offset', parent_ref='sofa', offset_m=[.8, .6, 0.])
        o, f = observation(observed_row()), function()
        initial = c.proposal(plan(rear, plant, object_row('unrelated', xyz=(-3, .0, -3))), o, f)
        first, a = geo.realize(o, initial, 90, (128, 128))
        self.assertEqual(a['rear_center_count'], 3)
        self.assertEqual(a['visibility_counts'], {'outside_fov': 3})
        changed = c.apply_review(review(operation('update', id='hidden_000',
            changes=dict(placement=dict(mode='center', center_m=[0, -.2, -4.])))), initial, o, f)
        second, a = geo.realize(o, changed, 90, (128, 128))
        self.assertEqual(first['objects'][0], second['objects'][0])
        self.assertEqual(first['objects'][3], second['objects'][3])
        for i in (1, 2):
            self.assertAlmostEqual(second['objects'][i]['center_local_m']['value'][2] -
                                   first['objects'][i]['center_local_m']['value'][2], -1.)
        self.assertFalse(a['blocking_issues'])

    def test_bounded_relation_refinement_preserves_o_and_support_dependencies(self):
        host = object_row('table', xyz=(1.4, -1., 1.3), size=(.6, .6, .6))
        child = object_row('plant', 'plant', size=(.18, .2, .18))
        child['placement'] = dict(mode='on_top', parent_ref='table', offset_xz_m=[.05, .05])
        anchor = observed_row(xyz=(.3, -1, 1.3))
        o = observation(anchor)
        declaration = dict(kind='right_of', a='table', b='obs_000', gap_m=[.72, .95])
        initial = c.proposal(plan(host, child, relations=[declaration]), o, function())
        state, result = geo.realize(o, initial, 90, (128, 128))
        self.assertEqual(state['objects'][0], anchor)
        self.assertFalse(result['blocking_issues'])
        self.assertTrue(result['root_translations_m'])
        self.assertLessEqual(np.linalg.norm(result['root_translations_m']['hidden_000']), geo.MAX_ROOT_SHIFT_M)
        self.assertTrue(result['compiled_relations'][0]['satisfied'])
        self.assertEqual(result['declared_relations'][0]['status'], 'satisfied')

    def test_unverified_inside_is_not_certified_visible_or_empty(self):
        o, f = observation(observed_row()), function()
        rear = object_row('plant', 'plant', (0, 0, 4), (.4, .4, .4),
                          dict(mode='occluded_candidate', occluder_ref='obs_000'))
        missing = object_row('picture', 'picture', (-1, .4, 3), (.3, .4, .1),
                             dict(mode='visible_omission', bbox_xyxy_norm=[.25,.35,.42,.5], cue='outline in RGB'))
        ambiguous = object_row('stool', 'stool', (1, 0, 4), visibility=dict(mode='in_view_unverified', reason='no depth'))
        initial = c.proposal(plan(rear, missing, ambiguous), o, f)
        _, audit = geo.realize(o, initial, 90, (128, 128))
        self.assertFalse(audit['blocking_issues'])
        self.assertEqual([r['evidence'] for r in audit['visibility']], ['possible_occlusion_from_estimated_box',
                         'rgb_omission_claim_with_projection_overlap', 'in_frustum_unverified'])
        self.assertFalse(audit['has_verified_free_space'])

    def test_camera_and_cross_class_furniture_collisions_are_blockers(self):
        o = observation()
        uncertain = dict(mode='in_view_unverified', reason='test only')
        initial = c.proposal(plan(object_row('door', 'door', (0, .05, 0), visibility=uncertain),
           object_row('chair', 'chair', (1, 0, 2), visibility=uncertain),
           object_row('table', 'table', (1, 0, 2), visibility=uncertain)), o, function())
        _, audit = geo.realize(o, initial, 90, (128, 128))
        self.assertEqual({r['kind'] for r in audit['blocking_issues']},
                         {'camera_origin_inside_aabb', 'coincident_distinct_instances'})


@unittest.skipUnless(SOURCE.is_dir(), 'saved local run required for regression replay')
class SavedFailureReplay(unittest.TestCase):
    def test_clock_and_zero_offset_replay(self):
        scene = next(SOURCE.glob('validation_a6/scenes/Z6MFQCViBuw_bc4ec1*'))
        o, b = world.make_context(scene)
        folder = scene / 'completion/calls'
        f = read(folder / 'functional_organization.accepted.json')['value']
        raw = read(folder / 'joint_world_configuration/attempt_001/joint_world_configuration.json')
        raw.update(relations=[], unrepresented_roles=[])
        for row in raw['new_objects']:
            row.update(visibility=dict(mode='in_view_unverified', reason='historical response probe'))
        with self.assertRaisesRegex(ValueError, 'clock'):
            c.proposal(raw, o, f)
        # Diagnostic replay only: examine the rest of the old geometry. This is not a repair or saved output.
        clock = raw['new_objects'].pop()['key']
        for g in raw['groups']:
            g['members'] = [row for row in g['members'] if row['ref'] != clock]
        _, audit = geo.realize(o, c.proposal(raw, o, f), b['hfov'], b['image_size'])
        copied = [row for row in audit['blocking_issues'] if row['kind'] == 'coincident_distinct_instances']
        self.assertGreaterEqual(len(copied), 4)
        self.assertEqual(audit['root_translations_m'], {})

    def test_old_empty_full_snapshot_cannot_delete_an_existing_world(self):
        scene = next(SOURCE.glob('baseline9/scenes/2azQ1b91cZZ_836e4c*'))
        o, _ = world.make_context(scene)
        directory = scene / 'completion'
        f = read(directory / 'calls/functional_organization.accepted.json')['value']
        raw = read(directory / 'recovered_v6_3_initial.json')['raw_value']
        from .functional_pano_contracts_v6_3 import classes
        raw['new_objects'] = raw.pop('objects')
        for row in raw['new_objects']:
            row.update(category=classes()[str(row.pop('category_id'))],
                       visibility=dict(mode='in_view_unverified', reason='historical response probe'))
        raw.update(relations=[], unrepresented_roles=[])
        initial = c.proposal(raw, o, f)
        old = read(directory / 'calls/compiled_world_review/attempt_001/compiled_world_review.json')
        self.assertEqual(old['new_objects'], [])
        with self.assertRaises(ValueError):
            c.apply_review(old, initial, o, f)
        self.assertEqual(c.apply_review(review(), initial, o, f), initial)
        self.assertEqual(len(initial['new_objects']), 3)


class Pipeline(unittest.TestCase):
    def test_single_image_normal_entrypoint_interruption_edit_and_commit(self):
        class Provider:
            def __init__(self):
                self.stages = []
                self.interrupted = False

            def ask(self, image, prompt, path, **kwargs):
                stage = path.parent.parent.name
                self.stages.append(stage)
                if stage == 'functional_organization':
                    return function()
                if stage == 'joint_world_configuration':
                    bad = object_row('chair', 'chair', (0, 0, 0))
                    return plan(bad)
                if not self.interrupted:
                    self.interrupted = True
                    raise RuntimeError('controlled interruption before the first review')
                assert 'camera_origin_inside_aabb' in prompt
                return review(operation('update', id='hidden_000', changes={
                    'placement': dict(mode='polar', azimuth_deg=-165, horizontal_range_m=2.8, center_y_m=-.5)}))

        with TemporaryDirectory(dir=ROOT / 'research/audits', prefix='v6_4_test_') as directory:
            base = Path(directory)
            original = base / 'local.png'
            Image.new('RGB', (90, 64), '#b6ab99').save(original)
            image_hash = sha(original)
            run = base / 'run'
            self.assertEqual(world.prepare(run, image_path=original, hfov=90, decoder='json')['scheduled'], 1)
            provider = Provider()
            failure = world.run(run, provider)
            self.assertEqual(failure['exported'], 0)
            self.assertEqual(failure['records'][0]['review_outcome'], 'review_failed')
            scene = run / 'scenes' / 'local'
            self.assertFalse((scene / 'completion/world_01/G_full.json').exists())
            self.assertTrue((scene / 'completion/initial_world/final_audit.json').exists())
            self.assertEqual(world.run(run, provider)['exported'], 1)
            folder = scene / 'completion/world_01'
            flat = read(folder / 'objects_aabb.json')
            obj = flat['objects'][0]
            self.assertFalse(flat['orientation_predicted'])
            self.assertEqual((obj['id'], obj['category_id'], obj['name'], obj['origin']),
                             ('hidden_000', 3, 'chair', 'inferred'))
            self.assertLess(obj['center_local_m'][2], 0.)
            self.assertEqual(read(folder / 'final_audit.json')['blocking_issues'], [])
            after = world.status(run)
            self.assertEqual(after['exported'], 1)
            self.assertEqual(sha(original), image_hash)
            self.assertEqual(provider.stages, ['functional_organization', 'joint_world_configuration',
                                               'compiled_world_review', 'compiled_world_review'])
            self.assertEqual(world.run(run, provider)['exported'], 1)
            self.assertEqual(len(provider.stages), 4)
            self.assertTrue((base / 'run_report/gallery/local/erp_state_map.png').exists())


if __name__ == '__main__':
    unittest.main()
