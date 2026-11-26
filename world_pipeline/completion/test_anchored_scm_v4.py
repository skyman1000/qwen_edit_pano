"""CPU regressions for the actual v3 R failure and checkpoint-compatible repair."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT, read, sha, write
from . import anchored_scm_contracts_v4 as c
from . import anchored_scm_world_v3 as previous
from . import anchored_scm_world_v4 as model
from . import test_anchored_scm_v1 as geometry_fixtures
from . import test_anchored_scm_v3 as fixtures

FAILURE = Path(__file__).parent/'testdata/anchored_scm_v3_layout_scope_failure.json'


class Provider(fixtures.FixtureProvider):
    """Fixed JSON, not Qwen inference or evidence of actual scene quality."""
    def ask(self, image, prompt, path, **kwargs):
        stage = Path(path).stem
        if stage.startswith(('V_entity_kind_', 'R_seed_', 'R_place_')):
            self.calls.append((stage, image is not None, kwargs))
            if stage == self.fail_stage:
                raise RuntimeError('synthetic failure')
            if stage.startswith('V_entity_kind_'):
                return dict(entity_kind='physical_object', reason='bounded fixture object')
            if stage.startswith('R_seed_'):
                return geometry_fixtures.layout()['groups'][0]['seed']
            if stage.endswith('i000'):
                return dict(offset_m=[0., 0., 0.], yaw_deg=0., relations=[])
            return dict(offset_m=[.5, .3, 0.], yaw_deg=0., relations=[dict(type='on_top', b='new_g00_000',
                reason='reading material on the surface', surface_assumption='accessible camera-Y box top')])
        return super().ask(image, prompt, path, **kwargs)


class RecordingV3Provider(fixtures.FixtureProvider):
    """Write real-provider request/response/EOS provenance for CPU fixtures."""
    def ask(self, image, prompt, path, **kwargs):
        stage = Path(path).stem
        if stage.endswith('_repair'):
            path_for_value = Path(path).with_name(stage.removesuffix('_repair')+'.txt')
        else:
            path_for_value = path
        value = super().ask(image, prompt, path_for_value, **kwargs)
        data = previous.provider.image_bytes(image) if image is not None else None
        write(Path(path).with_suffix('.request.json'), dict(prompt=prompt, model='CPU_FIXTURE_NO_MODEL',
            generation=previous.GREEDY, seed=kwargs['seed'], max_tokens=kwargs['max_tokens'],
            text_only=image is None, canonical_image_sha256=hashlib.sha256(data).hexdigest() if data else None))
        write(Path(path).with_suffix('.json'), value)
        write(Path(path).with_suffix('.generation.json'), dict(finish_reason='eos', ended_with_eos=True))
        return value


class ActualFailureTests(unittest.TestCase):
    def test_recorded_answers_are_complete_but_omit_new_instance_and_then_move_observations(self):
        f = read(FAILURE); inventory = f['values']['V']; observed = f['observed']
        for finish in f['finish_records'].values(): self.assertEqual(finish['finish_reason'], 'eos')
        with self.assertRaisesRegex(ValueError, 'Missing offsets'):
            c.layout_group_answer(f['R_initial'], 'work_group', inventory, observed)
        with self.assertRaisesRegex(ValueError, 'Provide each local'):
            c.layout_group_answer(f['R_repair'], 'work_group', inventory, observed)

    def test_program_owns_every_new_offset_and_relation_subject_for_recorded_two_group_inventory(self):
        f = read(FAILURE); inventory = deepcopy(f['values']['V']); observed = f['observed']
        # This test isolates scope; semantic typing is tested separately below.
        context = dict(observed=[dict(id=o['track_id'], name=o['raw_category']) for o in observed['objects']],
            hfov=90, image_size=[1024, 1024], frame=observed['frame'], gravity_verified=False,
            floor_verified=False, room_boundary_known=False)
        visited = []
        def ask(stage, instruction, inputs, validator, budget):
            if stage.startswith('R_seed_'):
                self.assertNotIn('V', inputs)
                self.assertTrue(all(o['group_id'] == inputs['F_scope']['group']['id']
                                    for o in inputs['MOVABLE_NEW_INSTANCES']))
                return validator(geometry_fixtures.layout()['groups'][0]['seed'])
            subject = inputs['FIXED_NEW_INSTANCE']; visited.append(subject['id'])
            self.assertTrue(subject['id'].startswith('new_'))
            return validator(dict(offset_m=[len(visited)*2., 0., 0.], yaw_deg=0., relations=[]))
        result = model.mechanism_r(f['values']['F'], inventory, observed, context, ask)
        self.assertEqual(visited, [o['id'] for o in inventory['objects']])
        self.assertEqual([o['id'] for g in result['groups'] for o in g['offsets']], visited)

    def test_region_dictionary_match_does_not_bypass_entity_typing_or_become_an_object_box(self):
        f = read(FAILURE); calls = []
        region = next(o for o in f['values']['V']['objects'] if o['name'] == 'bathroom')
        self.assertEqual(region['category_id'], 40)  # Actual bad v3 dictionary decision.
        roles = {(g['id'], row['role_id']): row for g in f['values']['V']['groups'] for row in g['fulfillments']}
        specs = {obj['id']: obj for obj in f['values']['V']['objects']}
        def ask(stage, instruction, inputs, validator, budget):
            calls.append(stage)
            if stage == 'V_scene_inventory': return validator(f['proposal'])
            if stage == 'V_identity_review': return validator(dict(aliases=[]))
            if stage.startswith('V_entity_kind_'):
                is_region = inputs['candidate']['name'] == 'bathroom'
                return validator(dict(entity_kind='spatial_region' if is_region else 'physical_object',
                                      reason='fixture distinction between a room and bounded items'))
            if stage.startswith('V_size_'): return validator(dict(size_m=specs[inputs['object']['id']]['size_m']))
            if stage.startswith('V_bind_'):
                row = roles[(inputs['F_scope']['group']['id'], inputs['FIXED_ROLE']['id'])]
                return validator({k: row[k] for k in ('instance_ids', 'unmet_reason')})
            self.fail(stage)
        inventory, audit = model.mechanism_v(f['values']['F'], f['observed'], {}, ask)
        self.assertEqual([o['name'] for o in inventory['objects']], ['closet', 'picture frame'])
        self.assertNotIn('V_size_new_g01_000', calls)
        self.assertEqual(audit['scene_completion']['spatial_hypotheses'][0]['candidate']['name'], 'bathroom')
        self.assertEqual(len(audit['entity_types']), 3)
        self.assertEqual(audit['scene_completion']['proposed_new_instances'], 3)


class ContractTests(unittest.TestCase):
    def test_model_cannot_output_an_observed_relation_subject_or_extra_offsets(self):
        inventory = geometry_fixtures.inventory(); observed = geometry_fixtures.observed()
        for value in [dict(offset_m=[0, 0, 0], yaw_deg=0, relations=[dict(type='on_top', a='obs_000',
                      b='new_g00_000', reason='wrong', surface_assumption='wrong')]),
                      dict(offset_m=[0, 0, 0], yaw_deg=0, relations=[], id='obs_000')]:
            with self.assertRaises(ValueError):
                c.fixed_placement_answer(value, 'new_g00_001', inventory, observed, [])
        with self.assertRaises(ValueError):
            c.fixed_placement_answer(dict(offset_m=[0, 0, 0], yaw_deg=0, relations=[]), 'obs_000', inventory, observed, [])

    def test_program_supplies_subject_and_preserves_support_constraints(self):
        value = dict(offset_m=[.5, .3, 0], yaw_deg=0, relations=[dict(type='on_top', b='new_g00_000',
            reason='book on surface', surface_assumption='accessible top')])
        result = c.fixed_placement_answer(value, 'new_g00_001', geometry_fixtures.inventory(),
                                           geometry_fixtures.observed(), [])
        self.assertEqual(result['relations'][0]['a'], 'new_g00_001')
        value['relations'][0]['b'] = 'invented'
        with self.assertRaises(ValueError):
            c.fixed_placement_answer(value, 'new_g00_001', geometry_fixtures.inventory(), geometry_fixtures.observed(), [])

    def test_seed_requires_real_numeric_fields_and_explicit_vertical_hypothesis(self):
        for change in (dict(clearance_m=0), dict(center_y_m=float('nan')), dict(vertical_assumption='')):
            seed = deepcopy(geometry_fixtures.layout()['groups'][0]['seed']); seed.update(change)
            with self.assertRaises(ValueError): c.seed_answer(seed)


class PipelineTests(unittest.TestCase):
    source = geometry_fixtures.PipelineTests.source

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/'research/audits', prefix='anchored_scm_v4_CPU_')
        self.addCleanup(self.tmp.cleanup); self.base = Path(self.tmp.name)

    def prepared(self):
        source = self.source(); root = self.base/'run'; model.prepare(root, source)
        return root, source

    def old_failed_run(self, provider=None):
        source = self.source(); root = self.base/'v3'; previous.prepare(root, source)
        result = previous.generate(root, provider or RecordingV3Provider(fail_stage='R_group_0'))
        self.assertEqual(result['records'][0]['status'], 'failed')
        return root

    def test_complete_support_export_and_orange_back_projection(self):
        root, source = self.prepared(); client = Provider()
        record = model.generate(root, client)['records'][0]; self.assertTrue(record['world_exported'], record)
        self.assertEqual(record['new'], 2)
        world = root/'scenes/scene01/completion/world_01'
        state = read(world/'G_full.json'); observed = read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:len(observed['objects'])], observed['objects'])
        self.assertTrue(all(row['passed'] for row in read(world/'final_audit.json')['relation_checks']))
        model.report(root); gallery = root/'gallery/scene01'
        self.assertEqual(set(read(gallery/'visual_validation.json')['direction_projected_ids']['back']),
                         {'new_g00_000', 'new_g00_001'})
        self.assertEqual([r['color'] for r in read(gallery/'labels.json') if not r['visible']], ['#e88c13', '#e88c13'])
        self.assertIn('对象实体与空间区域', (gallery/'scm_explanation.html').read_text())

    def test_repair_reuses_identical_inputs_without_replaying_failed_R_or_changing_source(self):
        old = self.old_failed_run(); before = {str(p): sha(p) for p in old.rglob('*') if p.is_file()}
        root = self.base/'repaired'; model.prepare_repair(root, old)
        ledger = read(next((root/'reused_checkpoints').glob('*.json')))
        self.assertFalse(any(s.startswith('R_') for s in ledger))
        client = Provider(); record = model.generate(root, client)['records'][0]
        self.assertTrue(record['world_exported'], record)
        self.assertEqual([s for s, _, _ in client.calls], ['V_entity_kind_new_g00_000', 'V_entity_kind_new_g00_001',
                          'R_seed_g00', 'R_place_g00_i000', 'R_place_g00_i001'])
        self.assertTrue(all(sha(p) == h for p, h in before.items()))
        trace = read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertIn('abduct_F', trace['reused_checkpoint_stages'])
        self.assertEqual(trace['values']['F'], read(old/'scenes/scene01/completion/mechanisms_checkpoint.json')['values']['F'])
        count = len(client.calls); model.generate(root, client); self.assertEqual(len(client.calls), count)

    def test_repair_of_a_valid_schema_repaired_checkpoint_uses_accepted_attempt(self):
        class OneSchemaRepair(RecordingV3Provider):
            def ask(self, image, prompt, path, **kwargs):
                value = super().ask(image, prompt, path, **kwargs)
                if Path(path).stem == 'V_size_new_g00_000':
                    value = dict(size_m=[0, 1, 1]); write(Path(path).with_suffix('.json'), value)
                return value
        old = self.old_failed_run(OneSchemaRepair(fail_stage='R_group_0'))
        root = self.base/'repaired'; model.prepare_repair(root, old)
        self.assertTrue(model.generate(root, Provider())['records'][0]['world_exported'])

    def test_changed_prior_signature_is_not_reused_and_local_checkpoint_remains_strict(self):
        tmp = self.base/'questions'; tmp.mkdir(); prior = self.base/'prior.json'
        write(prior, dict(input_sha256='different', value={'v': 'old'}, value_sha256=c.digest({'v': 'old'})))
        class Client:
            def ask(self, image, prompt, path, **kwargs): return {'v': 'new'}
        q = model.Questions(Client(), tmp, 3407, {'stage': str(prior)})
        self.assertEqual(q('stage', 'changed task', {}, lambda v: v), {'v': 'new'})
        self.assertEqual(q.reused_stages, [])
        with self.assertRaisesRegex(ValueError, 'Checkpoint input'):
            q('stage', 'changed again', {}, lambda v: v)

    def test_repair_rejects_modified_accepted_value_before_creating_output(self):
        old = self.old_failed_run(); path = old/'scenes/scene01/completion/calls/abduct_F.accepted.json'
        value = read(path); value['value']['scene_use'] = 'modified'; write(path, value)
        root = self.base/'bad'
        with self.assertRaises(ValueError): model.prepare_repair(root, old)
        self.assertFalse(root.exists())

    def test_pending_fixed_subject_resume_preserves_completed_subjects_and_inventory(self):
        root, _ = self.prepared()
        self.assertEqual(model.generate(root, Provider(fail_stage='R_place_g00_i001'))['records'][0]['status'], 'failed')
        client = Provider(); record = model.generate(root, client)['records'][0]
        self.assertTrue(record['world_exported'], record)
        self.assertEqual([s for s, _, _ in client.calls], ['R_place_g00_i001'])

    def test_do_R_needs_no_model_and_preserves_typed_inventory(self):
        root, _ = self.prepared(); model.generate(root, Provider())
        operation = self.base/'do.json'; write(operation, dict(node='R', value=geometry_fixtures.layout([])))
        dest = self.base/'do'; model.prepare_intervention(dest, root, 'scene01', operation)
        with patch.object(model, 'GreedyLocalJSON', side_effect=AssertionError('must not load Qwen')):
            self.assertTrue(model.generate(dest)['records'][0]['world_exported'])


class SharedGeometryTests(geometry_fixtures.GeometryTests):
    pass


if __name__ == '__main__':
    unittest.main()
