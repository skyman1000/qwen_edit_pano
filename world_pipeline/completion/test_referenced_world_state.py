"""Instance isolation and coordinate invariance; controlled CPU providers only."""
from copy import deepcopy
import itertools
from pathlib import Path
import unittest

from ..common import ROOT, read, write
from . import referenced_world_state as model
from . import referenced_world_contracts as contract
from . import test_organized_local_world as observations

ACTUAL = ROOT / 'qwen_edit_pano/outputs/surrounding_world_completion_20261108_001'
BATH = 'x8F5xyUWy9e_3a127fd2c5f34d978cba253145dae7d6'


def synthetic_observation(y=-1.2, h=.8, oid='measured-reference'):
    return dict(objects=[dict(track_id=oid, description='measured fixture',
                center_local_m=dict(value=[.3, y, 2.]), size_aabb_local_m=dict(value=[.7, h, .6]))])


def values(ref='measured-reference'):
    return dict(size_m=[.6, 1.2, .4], view_side='rear', along_m=1.7, clearance_m=.8, yaw_deg=17.,
                vertical_ref_id=ref, reference_y_point='bottom', target_y_point='bottom', vertical_offset_m=0.)


class Provider:
    def __init__(self, excluded=False, repair=False, unresolved=False, real_bath=False, bad_category=False, empty=False, decline_category=False):
        self.excluded = excluded; self.repair = repair; self.unresolved = unresolved; self.real_bath = real_bath
        self.bad_category = bad_category; self.empty = empty; self.decline_category = decline_category; self.calls = []

    def ask(self, image, prompt, path, **kwargs):
        if image is not None: raise AssertionError('Tests never invoke an image/model backend')
        path = Path(path); name = path.stem; scene = path.parents[2]
        obs = read(scene / 'observation/qwen/observer3d/G_obs.json'); ref = obs['objects'][0]['track_id']
        self.calls.append(dict(name=name, prompt=prompt))
        if name == 'scene_context':
            value = dict(scene_use='a furnished indoor space', unseen_organization='a plausible distinct unseen furnishing continuation')
        elif name == 'joint_hidden_objects':
            rows = [dict(values(ref), name='chair'), dict(values(ref), name='bookshelf', along_m=-1.6),
                    dict(values(ref), name='floor_lamp', clearance_m=2.1)]
            if self.excluded: rows.insert(1, dict(name='rug', center_y_m=999))
            if self.repair or self.unresolved: rows[1]['vertical_ref_id'] = 'not-a-reference'
            if self.bad_category or self.decline_category: rows[1]['name'] = 'specific_unlisted_unit'
            if self.real_bath: rows = read(ACTUAL / 'scenes' / BATH / 'completion/calls/joint_hidden_objects.json')['new_objects']
            value = dict(new_objects=[] if self.empty else rows)
        elif name.startswith('fields_'):
            value = dict(vertical_ref_id='not-a-reference' if self.unresolved else ref,
                         reference_y_point='bottom', target_y_point='bottom', vertical_offset_m=0.,
                         size_m=[99., 99., 99.], clearance_m=1000.)
        elif name.startswith('category_'): value = dict(category_id=None if self.decline_category else 999 if self.bad_category else 39)
        else: raise AssertionError('Unexpected stage ' + name)
        write(path.with_suffix('.json'), value); return value


class ReferencedWorldTests(unittest.TestCase):
    setUp = observations.LocalWorldTests.setUp
    source = observations.LocalWorldTests.source

    def prepared(self):
        source, sid = self.source(); root = self.base / 'run'; model.prepare(root, source)
        return root, sid

    def test_actual_bathroom_outside_label_does_not_reject_earlier_valid_instances(self):
        raw = read(ACTUAL / 'scenes' / BATH / 'completion/calls/joint_hidden_objects.json')
        saved = deepcopy(raw); bank = contract.reference_bank(synthetic_observation())
        result = contract.proposal(raw, bank)
        self.assertEqual(raw, saved)
        self.assertEqual([r['eligibility']['status'] for r in result['records']],
                         ['mapped', 'mapped', 'needs_category', 'excluded'])
        self.assertEqual([r['id'] for r in result['records']], ['new_000', 'new_001', 'new_002', 'new_003'])
        self.assertEqual(result['records'][0]['accepted']['size_m'], [.52, .78, .45])

    def test_outside_labels_at_any_position_keep_other_names_ids_and_dimensions(self):
        bank = contract.reference_bank(synthetic_observation())
        for label, pos in itertools.product(('wall', 'rug', 'bath_mat'), range(4)):
            rows = [dict(values(), name=n) for n in ('chair', 'bookshelf', 'floor_lamp')]
            rows.insert(pos, dict(name=label))
            result = contract.proposal(dict(new_objects=rows), bank)['records']
            self.assertEqual(sum(r['eligibility']['status'] == 'excluded' for r in result), 1)
            self.assertEqual([r['name'] for r in result if r['eligibility']['status'] != 'excluded'], ['chair', 'bookshelf', 'floor_lamp'])
            self.assertEqual([r['id'] for r in result], ['new_000', 'new_001', 'new_002', 'new_003'])

    def test_relative_Y_is_equivariant_to_observation_Y_translation(self):
        for rp, tp, offset, shift in itertools.product(contract.POINTS, contract.POINTS, (-.8, 0., 1.6), (-4., .7, 3.1)):
            v = dict(values(), reference_y_point=rp, target_y_point=tp, vertical_offset_m=offset)
            b1 = contract.reference_bank(synthetic_observation()); b2 = contract.reference_bank(synthetic_observation(y=-1.2+shift))
            a, _, _ = contract.realize(v, b1, 90.); b, _, _ = contract.realize(v, b2, 90.)
            self.assertAlmostEqual(b['center'][1]-a['center'][1], shift)
            self.assertEqual(a['center'][::2], b['center'][::2])
            self.assertEqual(a['intrinsic_size'], b['intrinsic_size'])

    def test_relative_point_formula_accounts_for_target_height_without_changing_reference(self):
        obs = synthetic_observation(); bank = contract.reference_bank(obs); before = deepcopy(bank)
        for target_h in (.2, 1.8, 3.4):
            v = dict(values(), size_m=[.7, target_h, .5]); a, _, audit = contract.realize(v, bank, 90.)
            self.assertAlmostEqual(a['center'][1]-target_h/2, -1.6)
            self.assertTrue(audit['vertical_calculation']['coordinate_reference_only'])
            self.assertFalse(audit['vertical_calculation']['inferred_support_relation'])
        self.assertEqual(bank, before)

    def test_high_objects_and_empty_observation_origin_are_supported(self):
        bank = contract.reference_bank(synthetic_observation())
        a, _, _ = contract.realize(dict(values(), reference_y_point='top', target_y_point='bottom', vertical_offset_m=2.), bank, 90.)
        self.assertGreater(a['center'][1], 0.)
        bank = contract.reference_bank(dict(objects=[]))
        a, _, _ = contract.realize(dict(values('@camera'), reference_y_point='center', target_y_point='center', vertical_offset_m=1.3), bank, 90.)
        self.assertEqual(a['center'][1], 1.3)

    def test_reference_identity_renaming_has_no_effect_and_new_object_references_are_invalid(self):
        b1 = contract.reference_bank(synthetic_observation()); b2 = contract.reference_bank(synthetic_observation(oid='other-arbitrary-id'))
        a, _, _ = contract.realize(values(), b1, 90.); b, _, _ = contract.realize(values('other-arbitrary-id'), b2, 90.)
        self.assertEqual(a, b)
        for bad in ('new_000', None, [], 'absent'):
            accepted, errors = contract.collect_fields(dict(values(), vertical_ref_id=bad), b1)
            self.assertIn('vertical_ref_id', errors); self.assertNotIn('vertical_ref_id', accepted)

    def test_field_transport_uses_exact_target_and_only_requested_fields(self):
        payload = dict(objects=[dict(id='other', vertical_offset_m=9), dict(id='target', vertical_offset_m=.2, size_m=[99,99,99])])
        self.assertEqual(contract.extract_target(payload, 'target', ['vertical_offset_m']), dict(vertical_offset_m=.2))
        with self.assertRaises(ValueError): contract.extract_target(dict(other=dict(vertical_offset_m=1)), 'target', ['vertical_offset_m'])
        with self.assertRaises(ValueError): contract.extract_target(dict(vertical_offset_m=1, target=dict(vertical_offset_m=2)), 'target', ['vertical_offset_m'])
        with self.assertRaises(ValueError): contract.extract_target(dict(id='target', object_id='other', target=dict(vertical_offset_m=1)), 'target', ['vertical_offset_m'])

    def test_malformed_single_instance_does_not_reject_other_records(self):
        bank = contract.reference_bank(synthetic_observation())
        rows = [dict(values(), name='chair'), None, dict(values(), name='furniture'), dict(values(), name='bookshelf')]
        result = contract.proposal(dict(new_objects=rows), bank)['records']
        self.assertEqual([r['eligibility']['status'] for r in result], ['mapped', 'needs_name', 'needs_name', 'mapped'])
        self.assertEqual(result[0]['accepted'], result[3]['accepted'])

    def test_end_to_end_exclusion_does_not_renumber_or_regenerate_good_objects(self):
        root, sid = self.prepared(); provider = Provider(excluded=True); result = model.generate(root, provider)
        self.assertEqual(result['status'], 'complete_needs_review', result)
        self.assertEqual(result['records'][0]['excluded'], 1)
        c = root / 'scenes' / sid / 'completion'; state = read(c / 'world_01/G_full.json')
        obs = read(root / 'scenes' / sid / 'observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:len(obs['objects'])], obs['objects'])
        self.assertEqual([o['track_id'] for o in state['objects'][len(obs['objects']):]], ['new_000', 'new_002', 'new_003'])
        self.assertEqual(sum(c['name'] == 'joint_hidden_objects' for c in provider.calls), 1)
        for obj in state['objects'][len(obs['objects']):]:
            self.assertFalse(set(obj) & {'host', 'dependencies', 'attachment', 'role'})
            self.assertIn(str(obj['category_id']['value']), model.base.vocabulary()['categories'])

    def test_focused_correction_freezes_all_previously_valid_fields(self):
        root, sid = self.prepared(); provider = Provider(repair=True); result = model.generate(root, provider)
        self.assertEqual(result['status'], 'complete_needs_review', result)
        c = root / 'scenes' / sid / 'completion'; audit = read(c / 'proposal_audit.json')[1]
        self.assertEqual(audit['accepted']['size_m'], [.6, 1.2, .4])
        self.assertEqual(audit['accepted']['clearance_m'], .8)
        self.assertEqual(audit['corrections'][0]['requested'], ['vertical_ref_id'])

    def test_real_bathroom_replay_retains_three_objects_and_records_table_exclusion(self):
        source, _ = self.source(); root = self.base / 'bath'
        model.prepare(root, ROOT / 'qwen_edit_pano/outputs/local_observation_fixed_002')
        provider = Provider(real_bath=True); result = model.run_scene(root / 'scenes' / BATH, provider)
        self.assertTrue(result['world_exported'], result); self.assertEqual(result['new'], 3); self.assertEqual(result['excluded'], 1)
        c = root / 'scenes' / BATH / 'completion'
        self.assertEqual([o['name'] for o in read(c / 'inventory_ready.json')], ['toilet', 'shower_curtain', 'toiletry_caddy'])
        self.assertEqual(sum(r['name'] == 'joint_hidden_objects' for r in provider.calls), 1)

    def test_unresolved_valid_proposal_preserves_others_as_diagnostic_without_success(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(unresolved=True))
        self.assertEqual(result['status'], 'partial_or_failed')
        r = result['records'][0]; self.assertEqual(r['new'], 2); self.assertEqual(r['unresolved'], 1)
        c = root / 'scenes' / sid / 'completion'; self.assertFalse((c / 'world_01/G_full.json').exists())
        self.assertEqual(len(read(c / 'inventory.json')), 3)
        self.assertEqual(read(c / 'world_01/G_diagnostic.json')['new_object_count'], 2)

    def test_failed_category_classification_does_not_default_to_misc_or_erase_other_objects(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(bad_category=True))
        self.assertEqual(result['records'][0]['unresolved'], 1)
        self.assertEqual(result['records'][0]['new'], 2)
        self.assertFalse(result['records'][0]['world_exported'])

    def test_explicit_declined_mapping_is_logged_and_never_defaults_to_misc(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(decline_category=True))
        self.assertTrue(result['records'][0]['world_exported'])
        self.assertEqual(result['records'][0]['excluded'], 1)
        self.assertEqual(result['records'][0]['new'], 2)
        audit = read(root / 'scenes' / sid / 'completion/proposal_audit.json')[1]
        self.assertEqual(audit['eligibility']['reason'], 'model_declined_mapping_not_verified_outside_table')
        self.assertIsNone(audit['eligibility']['category_id'])

    def test_five_fixed_observations_execute_with_generic_controlled_replies(self):
        root = self.base / 'five'; model.prepare(root, ROOT / 'qwen_edit_pano/outputs/local_observation_fixed_002')
        result = model.generate(root, Provider(excluded=True)); self.assertEqual(result['status'], 'complete_needs_review', result)
        self.assertEqual(sum(r['observed'] for r in result['records']), 45)
        self.assertTrue(all(r['new'] == 3 and r['excluded'] == 1 for r in result['records']))

    def test_empty_proposal_does_not_fill_minimum_count(self):
        root, _ = self.prepared(); result = model.generate(root, Provider(empty=True))
        self.assertEqual(result['records'][0]['status'], 'observed_only')
        self.assertFalse(result['records'][0]['world_exported'])

    def test_same_scale_report_preserves_partial_state_and_is_repeatable(self):
        source, sid = self.source(); before = self.base / 'before'; model.prepare(before, source)
        model.generate(before, Provider(unresolved=True))
        after = self.base / 'after'; model.prepare(after, source, before); model.generate(after, Provider())
        for _ in range(2): model.report(after)
        for tag in ('before', 'after'):
            views = after / 'report/comparison' / sid / tag
            for name in ('overview.png', 'erp_overlay.png', 'scene_3d.html', 'labels.json'):
                self.assertTrue((views / name).exists())


if __name__ == '__main__': unittest.main()
