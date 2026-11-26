"""CPU contracts and saved-reply integration; no new GPU/model inference."""
from copy import deepcopy
import os
import random
from pathlib import Path
import subprocess
import unittest

from ..common import ROOT, read, write, sha
from . import placement_program_contracts as c
from . import placement_program_world as model
from .test_context_world import attributes
from .test_semantic_level_world import Provider as PreviousProvider
from . import test_organized_local_world as fixtures

BASELINE = ROOT/'qwen_edit_pano/outputs/semantic_level_world_completion_20261109_122032_0JhQOW'


def anchor(oid, level=-1.4):
    return dict(id=oid, mode='offset', target_y_point='bottom',
                reference_id='@camera', reference_y_point='center', offset_m=level)


def relative(oid, ref, target='bottom', point='bottom', offset=0.):
    return dict(id=oid, mode='offset', target_y_point=target,
                reference_id=ref, reference_y_point=point, offset_m=offset)


class Provider(PreviousProvider):
    def ask(self, image, prompt, path, **kwargs):
        path = Path(path); stage = path.stem
        if stage == 'coordinate_program':
            self.calls.append(dict(stage=stage, prompt=prompt, visual=image is not None))
            if self.bad_vertical:
                value = dict(wrong_envelope=[])
            else:
                value = dict(objects=[anchor('new_000'), relative('new_001', 'new_000')])
                if self.partial:
                    value['objects'] = value['objects'][:1]
            write(path.with_suffix('.json'), value)
            return value
        if stage.startswith('category_'):
            self.calls.append(dict(stage=stage, prompt=prompt, visual=image is not None))
            if self.region and stage.endswith('002'):
                value = dict(category_id=None, entity_kind='spatial_region')
            else:
                assert 'INTRINSIC_NOUN_PHRASE: ceramic mug' in prompt and 'on countertop' not in prompt
                value = dict(category_id=39, entity_kind='physical_object')
            write(path.with_suffix('.json'), value)
            return value
        return super().ask(image, prompt, path, **kwargs)


class ContractTests(unittest.TestCase):
    def records(self):
        bank = c.reference_bank(dict(objects=[]))
        value = dict(new_objects=[dict(attributes(), size_m=[.8, .8, .6]),
                                 dict(attributes(name='chair', along=-2.), size_m=[.5, 1.4, .5])])
        return bank, c.proposal(value, bank)['records']

    def apply(self, rows, records=None, bank=None, observed=None):
        if records is None:
            bank, records = self.records()
        out = c.apply_program(dict(objects=rows), records, bank, 90., observed or dict(objects=[]))
        return out, records, bank

    def test_longest_compound_not_last_token_and_relation_tail_removed(self):
        self.assertEqual(c.name_review('dark wooden door frame')['classification_name'], 'door frame')
        self.assertEqual(c.name_review('dark wooden door frame')['category_id'], 4)
        self.assertEqual(c.name_review('stacked laundry baskets')['category_id'], 39)
        self.assertEqual(c.name_review('ceramic mug on countertop')['classification_name'], 'ceramic mug')
        self.assertEqual(c.name_review('water_feature')['classification_name'], 'water feature')
        self.assertEqual(c.name_review('chest_of_drawers')['category_id'], 13)
        self.assertEqual(c.name_review('built-in kitchen cabinet near door')['category_id'], 7)
        self.assertEqual(c.core_words('ceramic mug next to countertop'), ['ceramic', 'mug'])

    def test_official_part_annotation_not_silently_replaced_by_head_dictionary(self):
        decision = c.name_review('shower curtain rod')
        self.assertEqual(decision['classification_name'], 'shower curtain rod')
        self.assertEqual(decision['category_id'], c.old.lexical.name_review('shower curtain rod')['category_id'])
        self.assertGreater(len(decision['exact_phrase_candidates']), 1)
        self.assertFalse(decision['mapping_semantics_verified'])

    def test_outside_location_does_not_exclude_an_inside_object(self):
        self.assertEqual(c.name_review('rug on table')['status'], 'excluded')
        self.assertNotEqual(c.name_review('mug on floor')['status'], 'excluded')
        self.assertEqual(c.name_review('exercise mat')['status'], 'excluded')

    def test_different_heights_share_point_not_center_and_row_order_is_irrelevant(self):
        rows = [relative('new_001', 'new_000'), anchor('new_000')]
        out, records, bank = self.apply(rows)
        self.assertEqual(out['status'], 'completed')
        actual = [c.realize(r['accepted'], bank, 90.)[0] for r in records]
        self.assertNotEqual(actual[0]['center'][1], actual[1]['center'][1])
        for obj in actual:
            self.assertAlmostEqual(obj['center'][1] - obj['intrinsic_size'][1]/2, -1.4)
        self.assertTrue(all(abs(d['equation_residual_m']) < 1e-7 for d in out['decisions']))

    def test_observed_point_used_numerically_and_camera_still_available(self):
        bank, records = self.records()
        bank = dict(measured=dict(name='fixture', height_m=1., points=dict(bottom=-2.5, center=-2., top=-1.5)))
        for r in records:
            r['accepted']['vertical_ref_id'] = 'measured'
        out, records, bank = self.apply([relative('new_000', 'measured', 'bottom', 'top'), anchor('new_001')], records, bank)
        self.assertEqual(out['status'], 'completed')
        self.assertAlmostEqual(c.realize(records[0]['accepted'], bank, 90.)[0]['center'][1], -1.1)
        self.assertAlmostEqual(records[0]['accepted']['vertical_offset_m'], .9)

    def test_keep_is_explicit_and_preserves_every_field(self):
        bank, records = self.records(); before = deepcopy(records)
        out, records, _ = self.apply([dict(id=r['id'], mode='keep') for r in records], records, bank)
        self.assertEqual(out['status'], 'completed'); self.assertEqual(records, before)
        self.assertEqual(out['changes'], [])

    def test_cycles_conflicts_and_invalid_offsets_roll_back_entire_component(self):
        cases = [
            [relative('new_000', 'new_001'), relative('new_001', 'new_000')],
            [anchor('new_000'), anchor('new_000', -2.), relative('new_001', 'new_000')],
            [anchor('new_000'), dict(relative('new_001', 'new_000'), offset_m=float('nan'))],
            [anchor('new_000'), dict(relative('new_001', 'new_000'), offset_m=True)],
            [relative('new_001', 'new_000')],
        ]
        for rows in cases:
            bank, records = self.records(); before = deepcopy(records)
            out, records, _ = self.apply(rows, records, bank)
            self.assertEqual(records, before); self.assertTrue(out['rejected_components'])

    def test_independent_valid_component_survives_other_invalid_component(self):
        bank, records = self.records(); before = deepcopy(records[1]['accepted'])
        out, records, bank = self.apply([anchor('new_000'), relative('new_001', 'absent')], records, bank)
        self.assertEqual(len(out['decisions']), 1)
        self.assertEqual(out['status'], 'partial_original_Y_retained')
        self.assertAlmostEqual(c.realize(records[0]['accepted'], bank, 90.)[0]['center'][1], -1.)
        self.assertEqual(records[1]['accepted'], before)

    def test_observed_frame_translation_translates_relative_program(self):
        bank, records = self.records()
        bank['measured'] = dict(name='fixture', height_m=1., points=dict(bottom=-2.5, center=-2., top=-1.5))
        rows = [relative('new_000', 'measured'), relative('new_001', 'new_000')]
        other_bank, other_records = deepcopy(bank), deepcopy(records)
        for point in other_bank['measured']['points']:
            other_bank['measured']['points'][point] += 2.7
        self.apply(rows, records, bank); self.apply(rows, other_records, other_bank)
        for a, b in zip(records, other_records):
            first = c.realize(a['accepted'], bank, 90.)[0]
            second = c.realize(b['accepted'], other_bank, 90.)[0]
            self.assertAlmostEqual(second['center'][1] - first['center'][1], 2.7)
            self.assertEqual(first['center'][::2], second['center'][::2])

    def test_identity_xz_size_absolute_y_injections_rejected(self):
        for extra in [dict(name='different'), dict(object_id='wrong'), dict(size_m=[9,9,9]),
                      dict(along_m=99), dict(level_y_m=1.), dict(category_id=7)]:
            bank, records = self.records(); before = deepcopy(records)
            out, records, _ = self.apply([dict(anchor('new_000'), **extra), relative('new_001', 'new_000')], records, bank)
            self.assertEqual(records, before); self.assertTrue(out['errors'])

    def test_on_top_must_fit_fixed_footprint_and_uses_full_heights(self):
        bank, records = self.records()
        records[1]['accepted'].update(size_m=[.1,.2,.1], along_m=records[0]['accepted']['along_m'])
        # The rear chart uses clearance to the nearest face, not centre distance.
        base = c.realize(records[0]['accepted'], bank, 90.)[0]
        records[1]['accepted']['clearance_m'] = -base['center'][2] - .1/2
        before = deepcopy(records)
        out, records, _ = self.apply([anchor('new_000'), dict(id='new_001', mode='on_top', reference_id='new_000', gap_m=0.)], records, bank)
        self.assertEqual(out['status'], 'completed')
        a, b = [c.realize(r['accepted'], bank, 90.)[0] for r in records]
        self.assertAlmostEqual(b['center'][1]-.1, a['center'][1]+.4)
        for original, final in zip(before, records):
            self.assertEqual(c.realize(original['accepted'], bank, 90.)[0]['center'][::2], c.realize(final['accepted'], bank, 90.)[0]['center'][::2])

    def test_incompatible_on_top_keeps_whole_component_no_object_loss(self):
        bank, records = self.records(); before = deepcopy(records)
        out, records, _ = self.apply([anchor('new_000'), dict(id='new_001', mode='on_top', reference_id='new_000', gap_m=0.)], records, bank)
        self.assertEqual(records, before); self.assertEqual(len(records), 2)
        self.assertIn('footprints', out['rejected_components'][0]['error'])

    def test_new_exact_duplicate_is_rolled_back_without_blocking_inventory(self):
        bank, records = self.records()
        records[1] = deepcopy(records[0]); records[1]['id'] = 'new_001'
        records[1]['accepted']['vertical_offset_m'] = 1.
        before = deepcopy(records)
        out, records, _ = self.apply([anchor('new_000'), anchor('new_001')], records, bank)
        self.assertEqual(records, before)
        self.assertEqual(c.duplicate_pairs(records, bank, 90.), [])
        self.assertIn('exact duplicate', out['rejected_components'][0]['error'])

    def test_varied_chains_preserve_horizontal_geometry_and_satisfy_equations(self):
        for seed in range(12):
            rng = random.Random(seed)
            bank = c.reference_bank(dict(objects=[]))
            records = c.proposal(dict(new_objects=[dict(attributes(name='chair', along=-2.+i*2.),
                size_m=[rng.uniform(.2,1.), rng.uniform(.1,2.5), rng.uniform(.2,1.)]) for i in range(4)]), bank)['records']
            original = deepcopy(records)
            rows = [anchor('new_000', rng.uniform(-2., 1.))]
            for i in range(1, 4):
                rows.append(relative(f'new_{i:03}', f'new_{i-1:03}', rng.choice(list(c.POINTS)),
                                     rng.choice(list(c.POINTS)), rng.uniform(-.5,.5)))
            rng.shuffle(rows)
            out, records, _ = self.apply(rows, records, bank)
            self.assertEqual(out['status'], 'completed')
            self.assertTrue(all(abs(d['equation_residual_m']) < 1e-7 for d in out['decisions']))
            for a, b in zip(original, records):
                first = c.realize(a['accepted'], bank, 90.)[0]
                second = c.realize(b['accepted'], bank, 90.)[0]
                self.assertEqual(first['center'][::2], second['center'][::2])
                self.assertEqual(first['intrinsic_size'], second['intrinsic_size'])

    def test_zero_point_and_independent_levels_are_legal(self):
        out, records, bank = self.apply([dict(anchor('new_000', 0.), target_y_point='center'), anchor('new_001', .4)])
        self.assertEqual(out['status'], 'completed')
        self.assertEqual(c.realize(records[0]['accepted'], bank, 90.)[0]['center'][1], 0.)
        self.assertAlmostEqual(c.realize(records[1]['accepted'], bank, 90.)[0]['center'][1], 1.1)

    def test_observed_on_top_box_proxy_and_illegal_camera_top(self):
        bank, records = self.records(); target = c.realize(records[0]['accepted'], bank, 90.)[0]
        observed = dict(objects=[dict(track_id='host', center_local_m=dict(value=[target['center'][0],-1.,target['center'][2]]),
                                     size_aabb_local_m=dict(value=[3.,.6,3.]))])
        bank['host'] = dict(name='host', height_m=.6, points=dict(bottom=-1.3,center=-1.,top=-.7))
        out, records, _ = self.apply([dict(id='new_000',mode='on_top',reference_id='host',gap_m=.05),
                                     dict(id='new_001',mode='keep')], records, bank, observed)
        self.assertEqual(out['status'], 'completed')
        self.assertAlmostEqual(c.realize(records[0]['accepted'], bank, 90.)[0]['center'][1]-.4,-.65)
        out, _, _ = self.apply([dict(id='new_000',mode='on_top',reference_id='@camera',gap_m=0.),dict(id='new_001',mode='keep')])
        self.assertTrue(out['rejected_components'])

    def test_key_id_conflict_and_nonfinite_arithmetic_retain_original(self):
        bank, records = self.records(); before = deepcopy(records)
        out = c.apply_program(dict(objects={'new_000':dict(id='new_001',mode='keep'),
            'new_001':relative('new_001','new_000')}),records,bank,90.,dict(objects=[]))
        self.assertEqual(records,before);self.assertTrue(out['rejected_components'])
        bank, records = self.records(); before = deepcopy(records)
        out, records, _ = self.apply([anchor('new_000', 1e308),relative('new_001','new_000',offset=1e308)],records,bank)
        self.assertEqual(records,before);self.assertTrue(out['rejected_components'])


class PipelineTests(unittest.TestCase):
    setUp = fixtures.LocalWorldTests.setUp
    source = fixtures.LocalWorldTests.source

    def prepared(self, empty=False):
        source, sid = self.source()
        if empty:
            obs = source/'scenes'/sid/'observation/qwen'
            for n in ('observer2d/G_2d.json', 'observer3d/G_obs.json'):
                g = read(obs/n); g['objects'] = []; write(obs/n, g)
            p = obs/'observer3d/config.json'; g = read(p)
            g['source_sha256'] = sha(obs/'observer2d/G_2d.json'); write(p, g)
        root = self.base/'run'; model.prepare(root, source)
        return root, sid

    def test_actual_state_numeric_change_observed_prefix_and_one_world(self):
        root, sid = self.prepared(); client = Provider(); result = model.generate(root, client)['records'][0]
        self.assertTrue(result['world_exported'], result)
        self.assertEqual(result['coordinate_program_status'], 'completed')
        obs = read(root/'scenes'/sid/'observation/qwen/observer3d/G_obs.json')['objects']
        g = read(root/'scenes'/sid/'completion/world_01/G_full.json')
        self.assertEqual(g['objects'][:len(obs)], obs)
        self.assertEqual(g['relations'], [])
        for obj in g['objects'][len(obs):]:
            self.assertAlmostEqual(obj['center_local_m']['value'][1]-obj['intrinsic_size_m']['value'][1]/2, -1.4)
        self.assertEqual([r['stage'] for r in client.calls if r['visual']], ['scene_context'])
        self.assertEqual(sum(r['stage']=='joint_hidden_objects' for r in client.calls), 1)

    def test_empty_observations_and_malformed_program_retain_valid_inventory(self):
        root, _ = self.prepared(empty=True); result = model.generate(root, Provider(bad_vertical=True))['records'][0]
        self.assertTrue(result['world_exported'], result); self.assertEqual(result['new'], 2)
        self.assertEqual(result['coordinate_program_status'], 'unavailable_original_Y_retained')
        self.assertEqual(result['observed'], 0)

    def test_partial_reply_preserves_unmentioned_instance(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(partial=True))['records'][0]
        self.assertTrue(result['world_exported'], result)
        self.assertEqual(result['vertical_predictions'], 1)
        self.assertEqual(result['coordinate_program_status'], 'partial_original_Y_retained')

    def test_category_classification_receives_whole_subject_not_location(self):
        root, sid = self.prepared(); result = model.generate(root, Provider(mug=True))['records'][0]
        self.assertTrue(result['world_exported'], result)
        g = read(root/'scenes'/sid/'completion/world_01/G_full.json')
        self.assertEqual(g['objects'][-1]['category_id']['value'], 39)

    def test_duplicate_horizontal_repair_precedes_program_and_no_second_world(self):
        root, _ = self.prepared(); client = Provider(duplicate=True); result = model.generate(root, client)['records'][0]
        self.assertTrue(result['world_exported'], result)
        stages = [r['stage'] for r in client.calls]
        self.assertLess(stages.index('duplicate_placement_refinement'), stages.index('coordinate_program'))

    def test_real_visuals_labels_erp_and_resume(self):
        from PIL import Image
        root, sid = self.prepared(empty=True); client = Provider(); model.generate(root, client)
        count = len(client.calls); model.generate(root, client); self.assertEqual(len(client.calls), count)
        model.report(root); dest = root/'report'/sid/'views'
        self.assertTrue(all(r['color']=='#e88c13' for r in read(dest/'labels.json')))
        with Image.open(dest/'erp_overlay.png') as im:
            self.assertEqual(im.width, 2*im.height)
        self.assertTrue((dest/'scene_3d.html').exists())

    def test_saved_nine_initial_prompts_identical_and_synthetic_program_replay(self):
        class Replay:
            def ask(self, image, prompt, path, **kwargs):
                path = Path(path); sid = path.parents[2].name; stage = path.stem
                folder = BASELINE/'scenes'/sid/'completion'
                if stage in ('scene_context', 'joint_hidden_objects'):
                    assert prompt == read(folder/'calls'/(stage+'.request.json'))['prompt']
                if stage == 'coordinate_program':
                    records = read(path.parents[1]/'proposal_audit.json')
                    # CONTROLLED CPU FIXTURE: validates pipeline only, not model quality.
                    value = dict(objects=[dict(id=r['id'], mode='keep') for r in records if r.get('outcome')=='ready'])
                elif stage.startswith('category_'):
                    if 'covered walkway' in prompt:
                        value = dict(category_id=None, entity_kind='spatial_region')
                    elif 'water feature' in prompt:
                        value = dict(category_id=None, entity_kind='uncertain')
                    elif 'ceramic mug' in prompt:
                        value = dict(category_id=39, entity_kind='physical_object')
                    else:
                        value = read(folder/'calls'/(stage+'.json'))
                else:
                    value = read(folder/'calls'/(stage+'.json'))
                write(path.with_suffix('.json'), value); return value
        root = self.base/'replay'; model.prepare(root, BASELINE)
        result = model.generate(root, Replay())
        self.assertEqual(result['status'], 'complete_needs_review', result)
        self.assertEqual(len(result['records']), 9)
        self.assertTrue(all(r['unresolved']==0 for r in result['records']))
        self.assertTrue(all(r['coordinate_program_status']=='completed' for r in result['records']))

    def test_launcher_error_code_preserved_and_report_still_written(self):
        root, _ = self.prepared(); fake = self.base/'bin'; fake.mkdir(); args = self.base/'args'
        (fake/'srun').write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAUPANO_TEST_SRUN_ARGS"\nexit 17\n')
        (fake/'srun').chmod(0o755)
        env = dict(os.environ, PATH=str(fake)+os.pathsep+os.environ['PATH'], CAUPANO_TEST_SRUN_ARGS=str(args))
        env.pop('SLURM_JOB_ID', None)
        result = subprocess.run(['/bin/bash', str(model.SCRIPT), 'resume', str(root)], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(result.returncode, 17, result.stdout)
        self.assertIn('qwen_edit_pano.world_pipeline.completion.placement_program_world', args.read_text().splitlines())
        self.assertTrue((root/'report/results.json').exists())


if __name__ == '__main__':
    unittest.main()
