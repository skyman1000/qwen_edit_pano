"""Actual failing reply patterns and one-object protocol CPU integration."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ..common import ROOT,read,write
from . import functional_program_slots as model
from . import test_functional_consistent_world as fixtures
from . import test_organized_local_world as observations

ACTUAL=ROOT/'qwen_edit_pano/outputs/functional_grounded_repair_20261107_001'
OUTLINE=dict(scene_use='living room',activities=['reading and storage'],surroundings_assumption='A hidden storage arrangement coexists with visible seating.',visible_coverage_notes=[])


def inventory(wall=False):
    objs=[dict(type='cabinet',purpose='independent unseen book storage',form='upright cabinet'),
        dict(type='ceramic mug',purpose='a spare mug on the new cabinet',form='upright empty mug')]
    if wall:objs=[dict(type='wall-mounted mirror',purpose='unseen dressing fixture',form='upright wall fixture')]
    return dict(assemblies=[dict(activity_index=0,objects=objs)])


class Provider(fixtures.Provider):
    def __init__(self,wall=False,bad_installation=None):super().__init__();self.wall=wall;self.bad=bad_installation
    def ask(self,image,prompt,path,**kwargs):
        path=Path(path);stem=path.stem
        if stem.endswith('_visual_context'):
            value=dict(scene_use=OUTLINE['scene_use'],activities=OUTLINE['activities'],unseen_assumptions=[OUTLINE['surroundings_assumption']])
        elif stem.startswith('slot_inventory'):value=inventory(self.wall)
        elif stem.startswith('slot_category_'):value=dict(category_id=39)
        elif stem.startswith('slot_installation_'):
            if image is not None:raise AssertionError('Hidden object binding is text conditioned')
            if stem=='slot_installation_a0_n0' and self.bad:
                value=dict(host=None,placement='unseen surroundings',affordances=['top'])
                if self.bad=='batch':value=dict(repairs=[dict(group_id='grp_001',key='root_001',record={})])
            elif self.bad=='persistent' and stem.endswith('_repair'):value=dict(repairs=[])
            elif self.wall:value=dict(kind='wall',host=None,placement='a hidden room wall',affordances=[])
            elif '_n0' in stem:value=dict(kind='floor',host=None,placement='rear storage area',affordances=['top'])
            else:value=dict(kind='top',host='n0',placement='on new cabinet',affordances=[])
        elif stem=='room_envelope':value=dict(left_margin_m=2.,right_margin_m=2.,rear_margin_m=2.,front_margin_m=2.)
        else:return super().ask(image,prompt,path,**kwargs)
        self.requests.append(dict(path=str(path),prompt=prompt,image_present=image is not None,**kwargs))
        path.write_text(json.dumps(value));write(path.with_suffix('.json'),value);return value


class ProgramSlotTests(unittest.TestCase):
    setUp=observations.LocalWorldTests.setUp
    source=observations.LocalWorldTests.source

    def prepared(self):
        source,sid=self.source();root=self.base/'run';model.prepare(root,source)
        return root,sid,root/'scenes'/sid

    def test_actual_33_missing_mount_records_have_correct_per_object_error_and_can_be_bound(self):
        missing=0
        for c in ACTUAL.glob('scenes/*/completion'):
            raw=read(c/'calls/realization_program_typed.json')
            for group in raw['groups']:
                for row in group['roots']:
                    if 'mount' not in row:
                        missing+=1;obj=dict(key='n0',concrete_type=row['variant'],purpose=row['purpose'],form=row['form'])
                        with self.assertRaisesRegex(ValueError,'missing required fields: kind'):
                            model.installation_answer(dict(host=None,placement=row['placement'],affordances=[]),obj,
                                dict(context=[],observed_support_domains={}),[],dict(objects=[obj]))
        self.assertEqual(missing,33)
        obj=dict(key='n0',concrete_type='ceiling_mounted pendant',purpose='ambient lighting',form='spherical diffuser')
        fixed=model.installation_answer(dict(kind='ceiling',host=None,placement='unseen overhead area',affordances=[]),obj,
            dict(context=[],observed_support_domains={}),[],dict(objects=[obj]))
        self.assertEqual(fixed['key'],'n0');self.assertEqual(fixed['attachment'],dict(kind='ceiling',host=None))
        with self.assertRaisesRegex(ValueError,'requires ceiling'):
            model.installation_answer(dict(kind='wall',host=None,placement='hidden wall',affordances=[]),obj,
                dict(context=[],observed_support_domains={}),[],dict(objects=[obj]))

    def test_actual_batch_repair_subset_superset_failures_do_not_enter_new_protocol(self):
        mismatches=0
        for c in ACTUAL.glob('scenes/*/completion'):
            _,_,errors,_=model.grounded.capture(read(c/'calls/realization_program_typed.json'),read(c/'functional_outline.json'),read(c/'case.json'))
            reply=read(c/'calls/realization_program_repair_typed.json')
            tokens={r['group_id']+'/'+r['key'] for r in reply['repairs']}
            if tokens!=set(errors):mismatches+=1
            with self.assertRaisesRegex(ValueError,'Return one installation record'):
                model.installation_answer(reply,dict(key='n0',concrete_type='table'),dict(context=[]),[],dict(objects=[]))
        self.assertEqual(mismatches,4)

    def test_server_assigns_every_identity_and_does_not_request_count_or_patch_indices(self):
        raw=inventory();before=deepcopy(raw);groups=model.inventory_answer(raw,OUTLINE)
        self.assertEqual([o['key'] for o in groups[0]['objects']],['n0','n1']);self.assertEqual(groups[0]['id'],'a0');self.assertEqual(raw,before)
        p=model.inventory_prompt(OUTLINE,dict(context=[]))
        self.assertNotIn('Capacity: 8',p);self.assertNotIn('roots',p);self.assertNotIn('hosted',p)
        with self.assertRaises(ValueError):model.inventory_answer(dict(assemblies=[dict(activity_index=99,objects=[])]),OUTLINE)

    def test_structural_head_and_generic_objects_are_not_silently_mapped_to_misc(self):
        for noun in ('floor mat','textured area rug','door mat','carpet','objects','appliances'):
            with self.subTest(noun=noun),self.assertRaises(ValueError):model.content_contract(dict(key='n0',concrete_type=noun))
        self.assertEqual(model.content_contract(dict(key='n0',concrete_type='cabinet'))['fixed_category_id'],7)
        self.assertIsNone(model.content_contract(dict(key='n0',concrete_type='wooden cabinet'))['fixed_category_id'])
        model.content_contract(dict(key='n0',concrete_type='floor lamp'))

    def test_actual_invisible_observed_hosts_are_absent_from_offered_pairs(self):
        comp=ACTUAL/'scenes/zsNo4HB9uLZ_ead481533f834704bd489d3d44b6a03a/completion';case=read(comp/'case.json');before=deepcopy(case)
        self.assertFalse(any(o['host']=='obs_003' and o['kind']=='top' for o in model.host_options(case,[])))
        obj=dict(key='n0',concrete_type='lamp',purpose='new reading lamp',form='upright')
        with self.assertRaisesRegex(ValueError,'HOST_OPTIONS'):
            model.installation_answer(dict(kind='top',host='obs_003',placement='on photographed nightstand',affordances=[]),obj,case,[],dict(objects=[obj]))
        self.assertEqual(case,before)

    def test_new_host_pairs_use_declared_surfaces_and_cannot_make_cycles(self):
        case=dict(context=[],observed_support_domains={});host=dict(key='n0',concrete_type='cabinet',affordances=['shelf'])
        obj=dict(key='n1',concrete_type='mug',purpose='spare mug',form='upright');g=dict(objects=[host,obj])
        with self.assertRaisesRegex(ValueError,'HOST_OPTIONS'):
            model.installation_answer(dict(kind='top',host='n0',placement='on cabinet',affordances=[]),obj,case,[host],g)
        fixed=model.installation_answer(dict(kind='shelf',host='n0',placement='on cabinet shelf',affordances=[]),obj,case,[host],g)
        self.assertEqual(fixed['attachment']['host'],'n0')
        with self.assertRaisesRegex(ValueError,'HOST_OPTIONS'):
            model.installation_answer(dict(kind='top',host='n1',placement='future/cyclic host',affordances=[]),host,case,[],g)

    def test_missing_kind_is_corrected_for_only_that_slot_and_program_executes_once(self):
        root,sid,scene=self.prepared();backend=Provider(bad_installation='missing')
        with (patch('numpy.random.default_rng',side_effect=AssertionError('No world sampling')),
              patch('qwen_edit_pano.world_pipeline.completion.world_scm.forward',side_effect=AssertionError('No CPTs'))):result=model.generate(root,backend)
        self.assertEqual(result['status'],'complete_needs_review',result)
        names=[Path(r['path']).stem for r in backend.requests]
        self.assertEqual(names.count('slot_inventory'),1);self.assertEqual(names.count('slot_installation_a0_n0'),1)
        self.assertEqual(names.count('slot_installation_a0_n0_repair'),1);self.assertEqual(names.count('slot_installation_a0_n1'),1)
        self.assertEqual([n for n in names if n.startswith('slot_category')],['slot_category_a0_n1'])
        self.assertFalse(any(n.startswith('realization_program_repair') or n.startswith('class_') for n in names))
        comp=scene/'completion';manifest=read(comp/'typed_program_manifest.json');self.assertEqual(manifest['accepted'],2)
        self.assertEqual(manifest['canonical']['assemblies'][0]['new_instances'][1]['attachment']['host'],'n0')
        state=read(comp/'world_01/G_full.json');obs=read(scene/'observation/qwen/observer3d/G_obs.json')
        self.assertEqual(state['objects'][:len(obs['objects'])],obs['objects']);self.assertEqual(len(state['objects'])-len(obs['objects']),2)
        self.assertTrue(all(str(o['category_id']['value']) in model.base.vocabulary()['categories'] for o in state['objects'][len(obs['objects']):]))
        model.report(root)
        for name in ('overview.png','erp_overlay.png','scene_3d.html','labels.json'):self.assertTrue((root/'report'/sid/'views'/name).is_file())
        count=len(backend.requests);model.generate(root,backend);self.assertEqual(len(backend.requests),count)

    def test_persistent_bad_slot_fails_honestly_without_full_inventory_regeneration(self):
        root,sid,scene=self.prepared();backend=Provider(bad_installation='persistent');result=model.generate(root,backend)
        self.assertEqual(result['status'],'partial_or_failed');summary=read(scene/'completion/summary.json')
        self.assertFalse(summary['world_exported']);self.assertIn('slot_installation_a0_n0',summary['error'])
        names=[Path(r['path']).stem for r in backend.requests];self.assertEqual(names.count('slot_inventory'),1)
        self.assertEqual(names.count('slot_installation_a0_n0_repair'),1);self.assertFalse(any('realization_program_repair' in n for n in names))
        self.assertFalse((scene/'completion/world_01/G_full.json').exists())

    def test_bad_batch_response_is_corrected_as_one_slot_without_index_set_matching(self):
        root,sid,scene=self.prepared();backend=Provider(bad_installation='batch');result=model.generate(root,backend)
        self.assertEqual(result['status'],'complete_needs_review',result)
        self.assertEqual(sum(Path(r['path']).stem=='slot_inventory' for r in backend.requests),1)

    def test_only_unsupported_uncommitted_content_is_reconsidered_without_erasing_other_slots(self):
        root,sid,scene=self.prepared();backend=Provider();original=backend.ask
        def ask(image,prompt,path,**kwargs):
            stem=Path(path).stem
            if stem=='slot_inventory':
                value=inventory();value['assemblies'][0]['objects'][0]['type']='textured area rug'
            elif stem=='slot_content_a0_n0':value=inventory()['assemblies'][0]['objects'][0]
            else:return original(image,prompt,path,**kwargs)
            backend.requests.append(dict(path=str(path),prompt=prompt,**kwargs));Path(path).write_text(json.dumps(value));write(Path(path).with_suffix('.json'),value);return value
        backend.ask=ask;result=model.generate(root,backend);self.assertEqual(result['status'],'complete_needs_review',result)
        bindings=read(scene/'completion/slot_bindings.json');self.assertEqual(len(bindings),2)
        self.assertEqual(bindings[0]['original']['concrete_type'],'textured area rug');self.assertEqual(bindings[0]['accepted']['concrete_type'],'cabinet')
        self.assertEqual(bindings[1]['original']['concrete_type'],bindings[1]['accepted']['concrete_type'])
        self.assertEqual([Path(r['path']).stem for r in backend.requests].count('slot_inventory'),1)

    def test_actual_five_contexts_are_reused_with_same_45_observations_and_no_old_program(self):
        root=self.base/'five';result=model.prepare(root,ACTUAL);self.assertEqual(result['reused_functional_contexts'],5)
        suite=model.check(root);self.assertEqual(len(suite['scenes']),5);count=0
        for s in suite['scenes']:
            old=ACTUAL/'scenes'/s['id'];new=root/'scenes'/s['id']
            self.assertEqual(read(new/'functional_context_reused.json'),read(old/'completion/functional_outline.json'))
            obs=read(new/'observation/qwen/observer3d/G_obs.json');count+=len(obs['objects'])
            self.assertEqual(obs,read(old/'observation/qwen/observer3d/G_obs.json'));self.assertFalse((new/'completion').exists())
        self.assertEqual(count,45)
        backend=Provider();generated=model.generate(root,backend)
        self.assertEqual(generated['status'],'complete_needs_review',generated)
        self.assertEqual(len(generated['records']),5)
        self.assertTrue(all(r['observed_preserved'] and r['new']==2 for r in generated['records']))
        self.assertFalse(any(Path(r['path']).stem.endswith('_visual_context') for r in backend.requests))

    def test_same_wall_solver_is_used_with_slot_program(self):
        root,sid,scene=self.prepared();backend=Provider(wall=True);result=model.generate(root,backend)
        self.assertEqual(result['status'],'complete_needs_review',result)
        w=scene/'completion/world_01';review=read(w/'numeric_review.json')['room_solver']
        self.assertTrue(review['passed']);self.assertIn('a0_n0',review['wall_contacts']);self.assertFalse(review['physical_geometry_verified'])
        before=read(w/'G_initial.json')['objects'][-1];after=read(w/'G_full.json')['objects'][-1]
        self.assertNotEqual(before['center_local_m']['value'],after['center_local_m']['value'])
        self.assertEqual(before['intrinsic_size_m'],after['intrinsic_size_m'])


if __name__=='__main__':unittest.main()
