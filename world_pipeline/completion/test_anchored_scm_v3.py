"""CPU regressions for scene completion, fixed observations and real rendering.

Providers below return explicit fixtures, never model outputs or semantic
quality evidence. In particular, no real image is required to add an object.
"""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT, read, sha, write
from . import anchored_scm_contracts_v3 as c
from . import anchored_scm_world_v3 as model
from . import test_anchored_scm_v1 as fixtures


def functional(empty=False):
    value = fixtures.functional()
    value.update(unseen_organization='One reading composition continuing beyond the pictured chair',
                 observed_limitations='Only a local crop is known; no complete room inventory')
    for group in value['groups']:
        group.update(organization='A reading seat with a usable surface and ordinary reading material',
                     observed_anchor_ids=[] if empty else ['obs_000'])
    return value


def proposal(f=None, empty=False):
    f = f or functional()
    return dict(world_reason='One coherent completion, explicitly a hypothesis',
        groups=[dict(group_id=g['id'], observed_anchor_ids=g['observed_anchor_ids'],
                     completion_reason='Considered the surrounding organization; '+
                     ('no additional instances selected' if empty else 'selected complementary instances'))
                for g in f['groups']],
        objects=[] if empty else [
            dict(key='table', name='table', group_id=f['groups'][0]['id'], offers_top=True,
                 functional_reason='a surface within the reading composition', distinct_reason='a separate unseen surface'),
            dict(key='book', name='book', group_id=f['groups'][0]['id'], offers_top=False,
                 functional_reason='ordinary reading material in this chosen composition', distinct_reason='one unseen book')])


class FixtureProvider:
    def __init__(self, empty=False, fail_stage=None, length_stage=None):
        self.calls = []; self.empty = empty; self.fail_stage = fail_stage; self.length_stage = length_stage

    def ask(self, image, prompt, path, **kwargs):
        stage = Path(path).stem; self.calls.append((stage, image is not None, kwargs))
        if stage == self.fail_stage:
            raise RuntimeError('synthetic failure')
        if stage == self.length_stage:
            write(Path(path).with_suffix('.generation.json'), dict(finish_reason='length'))
        if stage == 'visual_evidence':
            return fixtures.evidence()
        if stage == 'abduct_F':
            return functional()
        if stage == 'V_scene_inventory':
            return proposal(empty=self.empty)
        if stage == 'V_identity_review':
            return dict(aliases=[])
        if stage.startswith('V_size_'):
            return dict(size_m=fixtures.inventory()['objects'][0 if stage.endswith('000') else 1]['size_m'])
        if stage.startswith('V_bind_'):
            return dict(instance_ids=['obs_000'] if self.empty else
                        ['new_g00_000' if stage.endswith('r00') else 'new_g00_001'], unmet_reason=None)
        if stage.startswith('R_group_'):
            return fixtures.layout()['groups'][0]
        raise AssertionError('Unexpected model stage '+stage)


class MechanismTests(unittest.TestCase):
    def test_actual_three_satisfied_roles_cannot_skip_scene_proposal_or_require_role_binding_for_addition(self):
        failure = read(Path(__file__).parent/'testdata/anchored_scm_v2_zero_inventory.json')
        f = deepcopy(failure['functional']); f.update(unseen_organization='One continuation of the sleeping/work area',
                                                     observed_limitations='Incomplete local observation')
        for group in f['groups']:
            group.update(organization='A functional composition beyond the photographed subset',
                         observed_anchor_ids=failure['observed_ids'])
        obs = fixtures.observed(); template = obs['objects'][0]
        obs['objects'] = [dict(deepcopy(template), track_id=oid) for oid in failure['observed_ids']]
        assessments = [a for g in failure['assessments'] for a in g['assessments'].values()]
        self.assertTrue(all(a['existing_ids'] and a['additional_need'] is None for a in assessments))
        calls = []; byrole = iter(assessments)

        def ask(stage, instruction, inputs, validator, budget):
            calls.append(stage)
            if stage == 'V_scene_inventory':
                p = proposal(f); p['objects'] = [p['objects'][1]]
                return validator(p)
            if stage == 'V_identity_review':
                return validator(dict(aliases=[]))
            if stage.startswith('V_size_'):
                return validator(dict(size_m=[.3, .06, .22]))
            if stage.startswith('V_bind_'):
                # All factual roles remain served by the original instances.
                return validator(dict(instance_ids=next(byrole)['existing_ids'], unmet_reason=None))
            self.fail(stage)

        inventory, audit = model.mechanism_v(f, obs, {}, ask)
        self.assertEqual(calls[0], 'V_scene_inventory')
        self.assertEqual(len(inventory['objects']), 1)
        self.assertTrue(audit['scene_completion']['proposal_executed'])
        self.assertFalse(audit['scene_completion']['role_coverage_used_as_generation_gate'])
        self.assertTrue(all(not i.startswith('new_') for g in inventory['groups']
                            for row in g['fulfillments'] for i in row['instance_ids']))

    def test_same_category_is_not_automatic_identity_and_explicit_alias_uses_final_registry(self):
        for alias in (False, True):
            with self.subTest(alias=alias):
                f = functional(); p = proposal(); p['objects'] = [dict(p['objects'][0], name='chair')]
                def ask(stage, instruction, inputs, validator, budget):
                    if stage == 'V_scene_inventory':
                        return validator(p)
                    if stage == 'V_identity_review':
                        return validator(dict(aliases=[dict(duplicate_id='new_g00_000', canonical_id='obs_000',
                            reason='fixture explicitly refers to the very same physical chair')] if alias else []))
                    if stage.startswith('V_size_'):
                        return validator(dict(size_m=[.5, 1., .5]))
                    if stage.startswith('V_bind_'):
                        self.assertEqual('new_g00_000' in inputs['ALLOWED_INSTANCE_IDS'], not alias)
                        return validator(dict(instance_ids=['obs_000'], unmet_reason=None))
                    self.fail(stage)
                inventory, audit = model.mechanism_v(f, fixtures.observed(), {}, ask)
                self.assertEqual(len(inventory['objects']), 0 if alias else 1)
                self.assertEqual(audit['scene_completion']['proposed_new_instances'], 1)

    def test_empty_configuration_still_calls_scene_proposal_and_explains_all_groups(self):
        calls = []
        def ask(stage, instruction, inputs, validator, budget):
            calls.append(stage)
            if stage == 'V_scene_inventory':
                return validator(proposal(empty=True))
            return validator(dict(instance_ids=['obs_000'], unmet_reason=None))
        inventory, audit = model.mechanism_v(functional(), fixtures.observed(), {}, ask)
        self.assertEqual(inventory['objects'], [])
        self.assertEqual(calls[0], 'V_scene_inventory')
        self.assertTrue(audit['scene_completion']['proposal_executed'])
        self.assertIn('no additional', audit['scene_completion']['groups'][0]['completion_reason'])


class ContractTests(unittest.TestCase):
    def test_new_inventory_accepts_functional_contribution_without_role_deficit_or_role_ids(self):
        answer = c.scene_inventory_answer(proposal(), functional(), fixtures.observed())
        self.assertEqual(len(answer['objects']), 2)
        for obj in answer['objects']:
            self.assertNotIn('role_ids', obj)

    def test_role_id_leak_cannot_become_a_binding_and_unknown_identity_is_rejected(self):
        for value in (dict(instance_ids=['obs_000'], unmet_reason=None, role_id='foreign'),
                      dict(instance_ids=['invented'], unmet_reason=None)):
            with self.assertRaises(ValueError):
                c.role_binding_answer(value, {'obs_000'})

    def test_evidence_references_and_observed_anchors_cannot_use_hidden_objects(self):
        for field in ('evidence_refs', 'observed_anchor_ids'):
            f = functional(); f['groups'][0][field] = ['new_000']
            with self.assertRaises(ValueError):
                c.functional_answer(f, fixtures.evidence(), fixtures.observed())

    def test_invalid_identity_group_category_and_dimensions_are_still_rejected(self):
        for update in (dict(key='obs_000'), dict(group_id='other'), dict(functional_reason='')):
            p = proposal(); p['objects'][0].update(update)
            with self.assertRaises(ValueError): c.scene_inventory_answer(p, functional(), fixtures.observed())
        for update in (dict(category_id=1), dict(category_id=True), dict(size_m=[1., 0., 1.]), dict(id='obs_000')):
            v = fixtures.inventory()
            for obj in v['objects']: obj['functional_reason'] = 'part of the composition'
            v['objects'][0].update(update)
            with self.assertRaises(ValueError): c.validate_v(v, functional(), fixtures.observed())

    def test_missing_group_completion_is_not_silently_accepted(self):
        p = proposal(empty=True); p['groups'] = []
        with self.assertRaises(ValueError): c.scene_inventory_answer(p, functional(), fixtures.observed())


class PipelineTests(unittest.TestCase):
    source = fixtures.PipelineTests.source

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/'research/audits', prefix='anchored_scm_v3_CPU_')
        self.addCleanup(self.tmp.cleanup); self.base = Path(self.tmp.name)

    def prepared(self, empty=False):
        source = self.source(empty); root = self.base/'run'; model.prepare(root, source)
        return root, source

    def test_observations_frozen_classes_support_and_resume_end_to_end(self):
        root, source = self.prepared(); client = FixtureProvider()
        record = model.generate(root, client)['records'][0]
        self.assertTrue(record['world_exported'], record)
        self.assertEqual(record['new'], 2)
        self.assertTrue(record['scene_proposal_executed'])
        dest = root/'scenes/scene01/completion/world_01'
        state = read(dest/'G_full.json'); obs = read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:len(obs['objects'])], obs['objects'])
        self.assertTrue(all(x['passed'] for x in read(dest/'final_audit.json')['relation_checks']))
        self.assertEqual([o['category_id']['value'] for o in state['objects'][1:]], [5, 39])
        self.assertEqual([s for s, image, _ in client.calls if image], ['visual_evidence', 'abduct_F'])
        stages = [s for s, _, _ in client.calls]
        self.assertLess(stages.index('V_scene_inventory'), stages.index('V_bind_g00_r00'))
        count = len(client.calls); model.generate(root, client); self.assertEqual(len(client.calls), count)
        self.assertNotIn('recovery', read(root/model.META))

    def test_resume_failed_size_reuses_committed_proposal_and_abduction(self):
        root, _ = self.prepared()
        self.assertEqual(model.generate(root, FixtureProvider(fail_stage='V_size_new_g00_001'))['records'][0]['status'], 'failed')
        client = FixtureProvider(); record = model.generate(root, client)['records'][0]
        self.assertTrue(record['world_exported'], record)
        self.assertEqual([s for s, _, _ in client.calls],
            ['V_size_new_g00_001', 'V_bind_g00_r00', 'V_bind_g00_r01', 'R_group_0'])

    def test_truncated_proposal_is_failure_not_empty_world(self):
        root, _ = self.prepared(); client = FixtureProvider(length_stage='V_scene_inventory')
        record = model.generate(root, client)['records'][0]
        self.assertEqual(record['status'], 'failed'); self.assertIn('token limit', record['error'])
        self.assertFalse((root/'scenes/scene01/completion/world_01/G_full.json').exists())

    def test_legitimate_zero_inventory_has_explicit_proposal_and_outcome(self):
        root, _ = self.prepared(); record = model.generate(root, FixtureProvider(empty=True))['records'][0]
        self.assertTrue(record['world_exported'], record)
        self.assertEqual(record['completion_outcome'], 'no_hidden_instances_selected')
        self.assertTrue(record['scene_proposal_executed'])
        self.assertIsNotNone(record['completion_reason'])

    def test_empty_observations_allow_scene_completion_without_fabricating_observations(self):
        root, _ = self.prepared(empty=True)
        class EmptyObservationProvider(FixtureProvider):
            def ask(self, image, prompt, path, **kwargs):
                stage = Path(path).stem
                if stage in ('visual_evidence', 'abduct_F', 'V_scene_inventory'):
                    self.calls.append((stage, image is not None, kwargs))
                    return {'visual_evidence': lambda: fixtures.evidence(True),
                            'abduct_F': lambda: functional(True),
                            'V_scene_inventory': lambda: proposal(functional(True))}[stage]()
                return super().ask(image, prompt, path, **kwargs)
        record = model.generate(root, EmptyObservationProvider())['records'][0]
        self.assertTrue(record['world_exported'], record); self.assertEqual(record['observed'], 0)

    def test_do_R_preserves_V_and_E_F_and_needs_no_model_loading(self):
        root, _ = self.prepared(); model.generate(root, FixtureProvider())
        operation = self.base/'do.json'; write(operation, dict(node='R', value=fixtures.layout([])))
        target = self.base/'do_R'; model.prepare_intervention(target, root, 'scene01', operation)
        with patch.object(model, 'GreedyLocalJSON', side_effect=AssertionError('must not load Qwen')):
            self.assertTrue(model.generate(target)['records'][0]['world_exported'])
        a = read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        b = read(target/'scenes/scene01/completion/world_01/scm_trace.json')
        for node in ('E', 'F', 'V'): self.assertEqual(a['values'][node], b['values'][node])
        self.assertEqual(a['mechanism_audits']['V'], b['mechanism_audits']['V'])

    def test_do_F_recomputes_proposal_without_reusing_descendant_checkpoints(self):
        root, _ = self.prepared(); model.generate(root, FixtureProvider())
        f = functional(); f['unseen_organization'] = 'A changed hypothetical reading organization'
        operation = self.base/'do.json'; write(operation, dict(node='F', value=f))
        target = self.base/'do_F'; model.prepare_intervention(target, root, 'scene01', operation)
        client = FixtureProvider(); record = model.generate(target, client)['records'][0]
        self.assertTrue(record['world_exported'], record)
        self.assertEqual(client.calls[0][0], 'V_scene_inventory')
        a = read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        b = read(target/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(a['values']['E'], b['values']['E'])
        self.assertEqual(b['values']['F']['unseen_organization'], f['unseen_organization'])

    def test_real_renderer_includes_new_objects_and_proposal_explanation(self):
        root, _ = self.prepared(); model.generate(root, FixtureProvider()); model.report(root)
        gallery = root/'gallery/scene01'
        labels = read(gallery/'labels.json')
        self.assertEqual(len(labels), 3)
        self.assertEqual([row['color'] for row in labels if not row['visible']], ['#e88c13', '#e88c13'])
        validation = read(gallery/'visual_validation.json')
        self.assertEqual(validation['erp_dimensions'], [1600, 800])
        self.assertEqual(set(validation['direction_projected_ids']['back']), {'new_g00_000', 'new_g00_001'})
        html = (gallery/'scm_explanation.html').read_text()
        self.assertIn('完整周围组织', html); self.assertIn('One coherent completion', html)
        self.assertIn('ordinary reading material', html)


class SharedGeometryTests(fixtures.GeometryTests):
    """Exercise the reused XYZ/contact/yaw/component solver invariants."""


if __name__ == '__main__':
    unittest.main()
