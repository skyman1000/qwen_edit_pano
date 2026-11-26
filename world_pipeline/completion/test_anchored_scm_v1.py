"""CPU synthetic contract/solver/integration tests; no model or GPU inference."""
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..common import ROOT, field, read, sha, write
from .geometry import graph
from .assembly_taxonomy import vocabulary
from . import anchored_scm_contracts_v1 as c
from . import anchored_scm_geometry_v1 as g
from . import anchored_scm_world_v1 as model


def observed(empty=False):
    objects = [] if empty else [dict(track_id='obs_000', raw_category='chair', description='visible chair',
        category_id=field(3, 'synthetic'), center_local_m=field([0., 0., 3.], 'synthetic'),
        size_aabb_local_m=field([.5, 1., .5], 'synthetic'),
        bbox2d_visible_xyxy_norm=field([.2, .2, .5, .7], 'synthetic'),
        in_primary_room=field(None, reason='unknown'), local_evidence='visible')]
    result = graph('scene01', 'synthetic', 'observed', objects, vocabulary()['category_mapping_sha256'])
    result['scene_gt_used'] = False
    return result


def functional():
    return dict(scene_use='a possible reading area', groups=[dict(id='reading', activity='read and put down a book',
        evidence_refs=['e0'], assumptions=['unseen table is hypothesized'],
        roles=[dict(id='surface', purpose='put down a book', necessity='ordinary'),
               dict(id='reading_material', purpose='reading material', necessity='optional')])], assumptions=[])


def evidence(empty=False):
    return dict(cues=[dict(id='e0', claim='visible indoor detail', observed_ids=[] if empty else ['obs_000'],
        bbox_xyxy_norm=[.2, .2, .5, .7])], limitations='No view of the surrounding space')


def inventory():
    return dict(groups=[dict(id='reading', fulfillments=[
        dict(role_id='surface', instance_ids=['new_g00_000'], unmet_reason=None),
        dict(role_id='reading_material', instance_ids=['new_g00_001'], unmet_reason=None)])], objects=[
        dict(id='new_g00_000', name='table', group_id='reading', category_id=5, category_source='synthetic',
             size_m=[2., .8, 1.4], offers_top=True, distinct_reason='distinct hidden table'),
        dict(id='new_g00_001', name='book', group_id='reading', category_id=39, category_source='synthetic',
             size_m=[.3, .06, .22], offers_top=False, distinct_reason='distinct book')])


def layout(rules=None):
    return dict(groups=[dict(group_id='reading', seed=dict(view_side='rear', along_m=0., clearance_m=3.,
        center_y_m=-.7, yaw_deg=0., vertical_assumption='hypothesized camera-Y level, no floor'),
        offsets=[dict(id='new_g00_000', offset_m=[0., 0., 0.], yaw_deg=0.),
                 dict(id='new_g00_001', offset_m=[.5, .3, 0.], yaw_deg=0.)],
        relations=rules if rules is not None else [dict(type='on_top', a='new_g00_001', b='new_g00_000',
            reason='put down the book on the table', surface_assumption='accessible camera-Y box top proxy')])])


class ContractTests(unittest.TestCase):
    def test_evidence_cannot_reference_hidden_identity_and_needs_image_rectangle(self):
        e = evidence(); e['cues'][0]['observed_ids'] = ['new_000']
        with self.assertRaises(ValueError): c.evidence_answer(e, observed())
        e = evidence(); e['cues'][0]['bbox_xyxy_norm'] = None
        with self.assertRaises(ValueError): c.evidence_answer(e, observed())

    def test_functional_evidence_must_be_original_and_unanchored_assumptions_explicit(self):
        f = functional(); f['groups'][0]['evidence_refs'] = ['new_000']
        with self.assertRaises(ValueError): c.functional_answer(f, evidence())
        f['groups'][0].update(evidence_refs=[], assumptions=[])
        with self.assertRaises(ValueError): c.functional_answer(f, evidence())
        f['groups'][0]['assumptions'] = ['weak context only']
        c.functional_answer(f, evidence())

    def test_observation_can_fulfill_role_without_new_instance(self):
        value = dict(objects=[], fulfillments=[dict(role_id=r['id'], instance_ids=['obs_000'], unmet_reason=None)
                                              for r in functional()['groups'][0]['roles']])
        c.inventory_answer(value, functional()['groups'][0], observed(), [])
        value['fulfillments'][0]['instance_ids'] = ['made_up_id']
        with self.assertRaises(ValueError): c.inventory_answer(value, functional()['groups'][0], observed(), [])

    def test_category_dimensions_and_unbound_instance_rejected(self):
        for change in (dict(category_id=1), dict(category_id=True), dict(size_m=[1., 0., 1.])):
            v = inventory(); v['objects'][0].update(change)
            with self.assertRaises(ValueError): c.validate_v(v, functional(), observed())
        v = inventory(); v['groups'][0]['fulfillments'][1]['instance_ids'] = ['obs_000']
        with self.assertRaises(ValueError): c.validate_v(v, functional(), observed())

    def test_no_support_cycle_or_nonaffording_host(self):
        v = inventory(); r = layout()['groups'][0]['relations']
        v['objects'][0]['offers_top'] = False
        with self.assertRaises(ValueError): c.relation_answer(r, v, observed())
        v = inventory(); v['objects'][1]['offers_top'] = True
        r += [dict(r[0], a='new_g00_000', b='new_g00_001')]
        with self.assertRaisesRegex(ValueError, 'Cyclic'): c.relation_answer(r, v, observed())

    def test_layout_identity_and_global_relation_validation(self):
        r = layout(); r['groups'][0]['offsets'].pop()
        with self.assertRaises(ValueError): c.validate_r(r, inventory(), observed())
        r = layout(); r['groups'][0]['relations'][0]['a'] = 'obs_000'
        with self.assertRaises(ValueError): c.validate_r(r, inventory(), observed())

    def test_alias_cycles_and_type_equality_is_not_automatic_identity(self):
        objects = inventory()['objects']
        with self.assertRaises(ValueError): model.alias_answer(dict(aliases=[
            dict(duplicate_id=objects[0]['id'], canonical_id=objects[1]['id'], reason='a'),
            dict(duplicate_id=objects[1]['id'], canonical_id=objects[0]['id'], reason='b')]), objects, observed())
        self.assertEqual(model.alias_answer(dict(aliases=[]), objects, observed())['aliases'], {})

    def test_descendants(self):
        self.assertEqual(c.descendants('F'), {'F', 'V', 'R', 'X'})
        self.assertEqual(c.descendants('V'), {'V', 'R', 'X'})
        self.assertEqual(c.descendants('R'), {'R', 'X'})
        self.assertEqual(c.descendants('X'), {'X'})


class GeometryTests(unittest.TestCase):
    def solve(self, v=None, r=None, obs=None):
        v = v or inventory(); r = r or layout(); obs = observed() if obs is None else obs
        r = c.validate_r(r, v, obs)
        state, solver = g.solve(obs, v, r, 90., [64, 48])
        audit = g.audit_world(obs, v, r, state, 90., [64, 48])
        return state, solver, audit

    def test_support_changes_xyz_and_preserves_observed_objects_dimensions_classes(self):
        before = g.initial_state(observed(), inventory(), layout(), 90.)
        state, solver, audit = self.solve()
        self.assertTrue(audit['numeric_contract_passed']); self.assertEqual(solver['rejected_components'], 0)
        self.assertEqual(state['objects'][0], observed()['objects'][0])
        self.assertNotEqual(before['objects'][-1]['center_local_m'], state['objects'][-1]['center_local_m'])
        table, book = state['objects'][1:]
        self.assertAlmostEqual(book['center_local_m']['value'][1]-.03, table['center_local_m']['value'][1]+.4)
        for o, spec in zip(state['objects'][1:], inventory()['objects']):
            self.assertEqual(o['intrinsic_size_m']['value'], spec['size_m'])
            self.assertEqual(o['category_id']['value'], spec['category_id'])

    def test_empty_observation_and_empty_world_legal(self):
        _, solver, audit = self.solve(obs=observed(True)); self.assertTrue(audit['numeric_contract_passed'])
        state, solver = g.solve(observed(True), dict(objects=[], groups=[]), dict(groups=[]), 90., [64,48])
        self.assertEqual(state['objects'], []); self.assertEqual(solver['rejected_components'], 0)

    def test_infeasible_footprint_rolls_back_instead_of_shrinking(self):
        v = inventory(); v['objects'][1]['size_m'] = [3., .1, 2.]
        state, solver, audit = self.solve(v=v)
        self.assertEqual(solver['rejected_components'], 1)
        self.assertFalse(audit['all_declared_relations_satisfied'])
        self.assertEqual(state['objects'][-1]['intrinsic_size_m']['value'], [3., .1, 2.])

    def test_beside_interval_and_level_are_executed(self):
        rules = [dict(type='beside', a='new_g00_001', b='new_g00_000', axis='x', side='positive',
                      gap_m=[.1,.3], cross_offset_m=[-.2,.2], reason='alongside'),
                 dict(type='level', a='new_g00_001', b='new_g00_000', a_point='bottom', b_point='bottom',
                      offset_m=0., basis='hypothesized common low-Y level', reason='shared layer')]
        _, solver, audit = self.solve(r=layout(rules))
        self.assertEqual(solver['rejected_components'], 0); self.assertTrue(audit['all_declared_relations_satisfied'])

    def test_facing_changes_yaw_and_final_direction_is_checked(self):
        r = layout([dict(type='facing', a='new_g00_001', b='new_g00_000', reason='read at the table',
                         front_assumption='useful front is local +Z')])
        state, solver, audit = self.solve(r=r)
        self.assertEqual(solver['rejected_components'], 0)
        self.assertNotEqual(state['objects'][-1]['orientation_yaw_camera_deg']['value'], 0.)
        self.assertTrue(audit['all_declared_relations_satisfied'])
        obj = state['objects'][-1]
        np.testing.assert_allclose(obj['size_aabb_local_m']['value'], g.yaw_size(obj['intrinsic_size_m']['value'],
                                                                                obj['orientation_yaw_camera_deg']['value']))

    def test_contradictory_component_retained_and_audit_not_passed(self):
        rules = [dict(type='offset', a='new_g00_001', b='new_g00_000', delta_m=[1.,0.,0.], tolerance_m=0., reason='first'),
                 dict(type='offset', a='new_g00_001', b='new_g00_000', delta_m=[2.,0.,0.], tolerance_m=0., reason='conflict')]
        state, solver, audit = self.solve(r=layout(rules))
        initial = g.initial_state(observed(), inventory(), layout(rules), 90.)
        self.assertEqual(initial, state); self.assertEqual(solver['rejected_components'], 1)
        self.assertFalse(audit['numeric_contract_passed'])

    def test_different_names_same_box_detected(self):
        v = inventory(); v['objects'][1]['size_m'] = v['objects'][0]['size_m']
        r = layout([]); r['groups'][0]['offsets'][1]['offset_m'] = [0.,0.,0.]
        _, _, audit = self.solve(v=v, r=r)
        self.assertEqual(audit['exact_same_box_pairs'], [['new_g00_000', 'new_g00_001']])
        self.assertFalse(audit['numeric_contract_passed'])

    def test_observed_tamper_is_rejected(self):
        state, _, _ = self.solve(); state['objects'][0]['center_local_m']['value'][0] += 1.
        with self.assertRaises(ValueError): g.audit_world(observed(), inventory(), layout(), state, 90., [64,48])

    def test_new_class_intrinsic_size_and_yaw_aabb_mismatch_are_rejected(self):
        for key in ('category_id', 'intrinsic_size_m', 'orientation_yaw_camera_deg'):
            state, _, _ = self.solve()
            state['objects'][-1][key]['value'] = (5 if key == 'category_id' else
                [.31,.06,.22] if key == 'intrinsic_size_m' else 45.)
            with self.assertRaises(ValueError): g.audit_world(observed(), inventory(), layout(), state, 90., [64,48])

    def test_joint_support_of_two_siblings_with_explicit_separation(self):
        v = inventory(); second = deepcopy(v['objects'][1]); second['id'] = 'second_book'; v['objects'].append(second)
        r = layout(); group = r['groups'][0]
        group['offsets'].append(dict(group['offsets'][1], id='second_book'))
        group['relations'] += [dict(group['relations'][0], a='second_book'),
            dict(type='beside', a='second_book', b='new_g00_001', axis='x', side='negative',
                 gap_m=[.03,.1], cross_offset_m=[-.05,.05], reason='two distinct books share the table')]
        _, solver, audit = self.solve(v=v, r=r)
        self.assertEqual(solver['rejected_components'],0); self.assertTrue(audit['numeric_contract_passed'])
        self.assertFalse(audit['geometry']['overlap_candidates'])

    def test_full_group_yaw_rotates_relative_offsets_without_room_boundary(self):
        v = inventory(); r = layout([]); r['groups'][0]['seed']['yaw_deg'] = 90.
        state = g.initial_state(observed(), v, r, 90.); b = g.bank(state)
        delta = np.array(b['new_g00_001']['center_local_m']['value'])-b['new_g00_000']['center_local_m']['value']
        np.testing.assert_allclose(delta, [0., .3, -.5], atol=1e-7)
        self.assertEqual(b['new_g00_000']['orientation_yaw_camera_deg']['value'],90.)

    def test_introduced_overlap_rolls_back_moved_component_without_losing_instances(self):
        v = inventory(); third = deepcopy(v['objects'][1]); third.update(id='third_object',size_m=[.1,.1,.1])
        v['objects'].append(third)
        r = layout([dict(type='beside',a='new_g00_001',b='new_g00_000',axis='x',side='positive',
                         gap_m=[.1,.1],cross_offset_m=[-.01,.01],reason='beside')])
        r['groups'][0]['offsets'].append(dict(id='third_object',offset_m=[1.,.3,0.],yaw_deg=0.))
        state, solver, audit = self.solve(v=v,r=r)
        initial = g.initial_state(observed(),v,r,90.)
        self.assertEqual(state,initial); self.assertEqual(len(state['objects']),4)
        self.assertEqual(solver['components'][0]['status'],'new_overlap_original_retained')
        self.assertFalse(audit['all_declared_relations_satisfied'])


class MockProvider:
    """Fixed JSON fixtures, explicitly not Qwen output or quality evidence."""
    def __init__(self, fail_stage=None, length_stage=None, empty=False):
        self.calls = []; self.fail_stage = fail_stage; self.length_stage = length_stage; self.empty = empty

    def ask(self, image, prompt, path, **kwargs):
        stage = Path(path).stem; self.calls.append((stage, image is not None, kwargs))
        if stage == self.fail_stage:
            raise RuntimeError('synthetic failure')
        if stage == self.length_stage:
            write(Path(path).with_suffix('.generation.json'), dict(finish_reason='length'))
        if stage == 'visual_evidence': return evidence(self.empty)
        if stage == 'abduct_F': return functional()
        if stage.startswith('V_group_'):
            return dict(objects=[dict(key='table_key', name='table', offers_top=True, distinct_reason='hidden table'),
                                 dict(key='book_key', name='book', offers_top=False, distinct_reason='hidden book')],
                fulfillments=[dict(role_id='surface', instance_ids=['table_key'], unmet_reason=None),
                              dict(role_id='reading_material', instance_ids=['book_key'], unmet_reason=None)])
        if stage == 'V_identity_review': return dict(aliases=[])
        if stage.startswith('V_size_'):
            return dict(size_m=inventory()['objects'][0 if stage.endswith('000') else 1]['size_m'])
        if stage.startswith('R_group_'): return layout()['groups'][0]
        raise AssertionError('Unexpected model call: '+stage)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/'research/audits', prefix='anchored_scm_CPU_')
        self.addCleanup(self.tmp.cleanup); self.base = Path(self.tmp.name)

    def source(self, empty=False):
        root = self.base/'source'; obs = root/'scenes/scene01/observation'
        (obs/'qwen/observer2d').mkdir(parents=True); (obs/'qwen/observer3d').mkdir()
        Image.new('RGB', (64,48), 'white').save(obs/'input.png')
        write(obs/'experiment.json', dict(id='scene01', hfov=90., image_size=[64,48], image_sha256=sha(obs/'input.png')))
        write(obs/'qwen/observer2d/G_2d.json', observed(empty))
        write(obs/'qwen/observer3d/G_obs.json', observed(empty))
        write(obs/'qwen/observer2d/summary.json', dict(status='completed'))
        write(obs/'qwen/observer3d/summary.json', dict(status='completed'))
        write(obs/'qwen/observer2d/grounding.json', dict(instances=[], evidence_description='synthetic image'))
        write(obs/'qwen/observer3d/config.json', dict(source_sha256=sha(obs/'qwen/observer2d/G_2d.json'),
              image_sha256=sha(obs/'input.png'), hfov=90.))
        write(root/'suite.json', dict(local_model='CPU_FIXTURE_NO_MODEL', seed=3407,
            scenes=[dict(id='scene01', hfov=90., image_sha256=sha(obs/'input.png'), split='synthetic')]))
        return root

    def prepared(self, empty=False):
        source = self.source(empty); root = self.base/'run'
        model.prepare(root, source)
        return root, source

    def test_end_to_end_and_resume_without_any_new_model_call(self):
        root, source = self.prepared(); backend = MockProvider()
        result = model.generate(root, backend)
        self.assertTrue(result['records'][0]['world_exported'], result)
        before = len(backend.calls); model.generate(root, backend); self.assertEqual(len(backend.calls), before)
        self.assertEqual([s for s,img,_ in backend.calls if img], ['visual_evidence'])
        trace = read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['parents'], c.PARENTS)
        self.assertEqual(trace['records'][-1]['parents'], ['V','R'])
        model.report(root, render=False)
        self.assertEqual(sha(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json'),
                         sha(root/'scenes/scene01/observation/qwen/observer3d/G_obs.json'))

    def test_failure_resume_preserves_committed_inventory_and_does_not_resample_F(self):
        root, _ = self.prepared(); failed = MockProvider(fail_stage='V_size_new_g00_001')
        self.assertEqual(model.generate(root, failed)['records'][0]['status'], 'failed')
        backend = MockProvider(); result = model.generate(root, backend)
        self.assertTrue(result['records'][0]['world_exported'])
        self.assertEqual([s for s,_,_ in backend.calls], ['V_size_new_g00_001', 'R_group_0'])

    def test_token_limit_is_failure_not_empty_inventory_or_another_world(self):
        root, _ = self.prepared(); backend = MockProvider(length_stage='V_group_0')
        result = model.generate(root, backend)['records'][0]
        self.assertEqual(result['status'], 'failed'); self.assertIn('token limit', result['error'])
        self.assertEqual([s for s,_,_ in backend.calls], ['visual_evidence','abduct_F','V_group_0'])

    def test_empty_observed_input_is_not_an_observation_failure(self):
        root, _ = self.prepared(empty=True)
        result = model.generate(root, MockProvider(empty=True))['records'][0]
        self.assertTrue(result['world_exported']); self.assertEqual(result['observed'], 0)

    def test_missing_observation_retained_in_schedule(self):
        source = self.source(); path = source/'scenes/scene01/observation/qwen/observer3d/summary.json'
        write(path, dict(status='failed')); root = self.base/'blocked'
        result = model.prepare(root, source); self.assertEqual(result['blocked'], 1)
        with patch.object(model, 'GreedyLocalJSON', side_effect=AssertionError('must not load')):
            rows = model.generate(root)['records']
        self.assertEqual(len(rows),1); self.assertEqual(rows[0]['status'], 'blocked_observation')

    def test_binding_and_saved_output_tampering_detected(self):
        root, source = self.prepared(); model.generate(root, MockProvider())
        path = root/'scenes/scene01/completion/world_01/G_full.json'
        path.write_text(path.read_text()+' ')
        with self.assertRaisesRegex(ValueError, 'completion changed'): model.generate(root, MockProvider())
        source_obs = source/'scenes/scene01/observation/input.png'; source_obs.write_bytes(source_obs.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError, 'observation changed'): model.check(root)

    def test_intervene_R_reuses_F_V_E_U_and_calls_no_LM(self):
        root, _ = self.prepared(); model.generate(root, MockProvider())
        original = read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        operation = self.base/'do_R.json'; r = layout([])
        write(operation, dict(node='R', value=r)); target = self.base/'intervention'
        model.prepare_intervention(target, root, 'scene01', operation)
        backend = MockProvider(); model.generate(target, backend); self.assertEqual(backend.calls, [])
        trace = read(target/'scenes/scene01/completion/world_01/scm_trace.json')
        for name in ('E','F','V'):
            self.assertEqual(trace['values'][name], original['values'][name])
        self.assertEqual(trace['U'], original['U'])
        self.assertNotEqual(trace['values']['X'], original['values']['X'])

    def test_intervene_F_recomputes_only_descendants_and_keeps_factual_root_U(self):
        root, _ = self.prepared(); model.generate(root, MockProvider())
        original = read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        f = functional(); f['groups'] = []
        operation = self.base/'do_F.json'; write(operation, dict(node='F', value=f)); target = self.base/'do_F'
        model.prepare_intervention(target, root, 'scene01', operation)
        backend = MockProvider(); result = model.generate(target, backend)
        self.assertTrue(result['records'][0]['world_exported']); self.assertEqual(backend.calls, [])
        trace = read(target/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['U'], original['U']); self.assertEqual(trace['values']['V']['objects'], [])
        self.assertEqual(trace['values']['E'], original['values']['E'])

    def test_check_and_report_never_load_a_model(self):
        root, _ = self.prepared()
        with patch.object(model, 'GreedyLocalJSON', side_effect=AssertionError('must not load')):
            model.check(root); model.report(root, render=False)

    def test_scene_selection_cannot_be_silently_ignored_by_generate(self):
        args = ['anchored_scm_world_v1','generate','--root',str(self.base/'not_created'),'--scene','scene01']
        with patch.object(model.sys,'argv',args), patch.object(model.sys,'stderr',io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                model.main()
        self.assertEqual(exc.exception.code,2)
        self.assertFalse((self.base/'not_created').exists())

    def test_do_R_needs_no_model_initialization_with_default_backend(self):
        root, _ = self.prepared(); model.generate(root, MockProvider())
        operation = self.base/'do_R.json'; write(operation,dict(node='R',value=layout([])))
        target = self.base/'do_R'; model.prepare_intervention(target,root,'scene01',operation)
        with patch.object(model,'GreedyLocalJSON',side_effect=AssertionError('must not load')):
            self.assertTrue(model.generate(target)['records'][0]['world_exported'])

    def test_do_V_recomputes_R_X_preserves_F_and_uses_replaced_dimensions(self):
        root, _ = self.prepared(); model.generate(root,MockProvider())
        original = read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        value = deepcopy(original['values']['V']); value['objects'][1]['size_m'] = [.4,.1,.3]
        operation = self.base/'do_V.json'; write(operation,dict(node='V',value=value)); target = self.base/'do_V'
        model.prepare_intervention(target,root,'scene01',operation)
        backend = MockProvider(); result = model.generate(target,backend)
        self.assertTrue(result['records'][0]['world_exported'])
        self.assertEqual([s for s,_,_ in backend.calls],['R_group_0'])
        trace = read(target/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['values']['F'],original['values']['F']); self.assertEqual(trace['U'],original['U'])
        self.assertEqual(trace['values']['X']['state']['objects'][-1]['intrinsic_size_m']['value'],[.4,.1,.3])

    def test_unknown_observed_category_projection_does_not_modify_original(self):
        source = self.source(); obs = source/'scenes/scene01/observation'
        for stage,name in (('observer2d','G_2d.json'),('observer3d','G_obs.json')):
            path = obs/'qwen'/stage/name; value = read(path)
            value['objects'][0]['category_id'] = field(None,reason='synthetic unmapped observation')
            write(path,value)
        config = read(obs/'qwen/observer3d/config.json'); config['source_sha256'] = sha(obs/'qwen/observer2d/G_2d.json')
        write(obs/'qwen/observer3d/config.json',config)
        original = read(obs/'qwen/observer3d/G_obs.json'); root = self.base/'run'; model.prepare(root,source)
        model.generate(root,MockProvider())
        dest = root/'scenes/scene01/completion/world_01'
        self.assertEqual(read(dest/'G_full.json')['objects'][0],original['objects'][0])
        projection = read(dest/'observed_category_projection.json')
        self.assertEqual(projection['objects'][0]['projected_category_id'],3)
        self.assertFalse(projection['observed_objects_modified'])

    def test_unmet_essential_role_is_diagnostic_not_forced_object_creation(self):
        root, _ = self.prepared()
        class Unmet(MockProvider):
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem == 'abduct_F':
                    f = functional(); f['groups'][0]['roles'][0]['necessity'] = 'essential'; return f
                if Path(path).stem == 'V_group_0':
                    return dict(objects=[],fulfillments=[dict(role_id=r['id'],instance_ids=[],unmet_reason='not warranted')
                                                        for r in functional()['groups'][0]['roles']])
                return super().ask(image,prompt,path,**kwargs)
        result = model.generate(root,Unmet())['records'][0]
        self.assertEqual(result['status'],'diagnostic_only'); self.assertEqual(result['new'],0)
        self.assertEqual(len(result['unmet_essential_roles']),1)

    def test_concurrent_generate_lock_rejects_second_writer(self):
        root, _ = self.prepared()
        with model.run_lock(root):
            with self.assertRaisesRegex(ValueError,'Another generate'): model.generate(root,MockProvider())

    def test_cached_accepted_response_tampering_is_not_silently_used(self):
        root, _ = self.prepared(); model.generate(root,MockProvider(fail_stage='V_size_new_g00_001'))
        checkpoint = root/'scenes/scene01/completion/calls/V_group_0.accepted.json'
        value = read(checkpoint); value['value']['objects'][0]['name'] = 'different_name'; write(checkpoint,value)
        backend = MockProvider(); result = model.generate(root,backend)
        self.assertEqual(result['records'][0]['status'],'failed'); self.assertEqual(backend.calls,[])

    def test_empty_world_has_a_real_gallery_and_interrupted_gallery_is_recoverable(self):
        root, _ = self.prepared(empty=True)
        class Empty(MockProvider):
            def ask(self,image,prompt,path,**kwargs):
                if Path(path).stem == 'abduct_F':
                    value = functional(); value['groups'] = []; return value
                return super().ask(image,prompt,path,**kwargs)
        model.generate(root,Empty(empty=True))
        gallery = root/'gallery/scene01'; gallery.mkdir(parents=True); (gallery/'partial.txt').write_text('interrupted')
        model.report(root)
        self.assertTrue((gallery/'scm_explanation.html').exists())
        self.assertTrue((gallery.with_name('scene01_partial_1')/'partial.txt').exists())

    def test_real_renderer_offline_and_report_idempotence(self):
        root, _ = self.prepared(); model.generate(root, MockProvider())
        model.report(root)
        gallery = root/'gallery/scene01'
        self.assertTrue((gallery/'scene_3d.html').exists()); self.assertTrue((gallery/'erp_overlay.png').exists())
        self.assertEqual(read(gallery/'visual_validation.json')['erp_dimensions'], [1600,800])
        self.assertIn('on_top',(gallery/'scm_explanation.html').read_text())
        first = sha(gallery/'overview.png'); model.report(root); self.assertEqual(sha(gallery/'overview.png'), first)


if __name__ == '__main__':
    unittest.main()
