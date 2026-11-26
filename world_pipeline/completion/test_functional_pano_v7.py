"""CPU contract, geometry and full-pipeline tests. No actual model calls."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from ..common import ROOT, read, sha, write
from . import functional_pano_contracts_v7 as c
from . import functional_pano_world_v7 as model
from . import functional_pano_reporting_v7 as reporting
from . import test_anchored_scm_v1 as fixtures


def functional(empty=False):
    ids = [] if empty else ['obs_000']
    return dict(scene_use='a possible living and reading space',visual_basis=[dict(observed_ids=ids,cue='original indoor image cue')],
        unseen_organization='a furnished continuation with shared reading/work surfaces and ordinary storage',
        activity_groups=[dict(id='read',activity='read and put down belongings',organization='a seat and accessible surface',
            observed_anchor_ids=ids,object_roles=['seat','surface','reading material'],relation_intent='materials on the surface, seat near it')],
        assumptions=['unseen furnishings are hypotheses'],visible_omissions='no independently verified omissions')


def group(key='reading', **changes):
    row = dict(key=key,activity='reading',reason='one compatible functional continuation',function_ref='read',
        anchor_ref='camera',offset_m=[0.,-1.,-3.],yaw_deg=0.,members=[dict(ref='obs_000',role='shared visible seat')])
    row.update(changes); return row


def obj(key='surface', cid=5, **changes):
    row = dict(key=key,category_id=cid,description='a distinct unseen reading table',reason='surface for ordinary belongings',
        group_key='reading',role='surface',size_m=[1.6,.8,1.],offset_m=[0.,0.,0.],yaw_deg=0.)
    row.update(changes); return row


def relation(typ,a,b,**changes):
    return dict(type=typ,a=a,b=b,reason='functional arrangement',**changes)


def proposal(empty_observed=False):
    return dict(world_reason='one shared furnished world',groups=[group(members=[] if empty_observed else [dict(ref='obs_000',role='seat')]),
        group('work',activity='work at the same surface',members=[dict(ref='surface',role='shared surface')])],
        objects=[obj(),obj('book',39,description='a book',role='reading material',size_m=[.3,.06,.2],offset_m=[-.35,.5,0.]),
                 obj('cup',39,description='a mug',role='ordinary belonging',size_m=[.1,.12,.1],offset_m=[.35,.5,0.])],
        relations=[relation('on_top','book','surface'),relation('on_top','cup','surface')])


def parsed(value=None,observed=None):
    observed = fixtures.observed() if observed is None else observed
    return c.configuration_answer(value or proposal(),observed,functional(not observed['objects']))


def review(initial, add=True):
    row = c.model_configuration(initial)
    row.update(review_notes='inspect actual positions and retain the same world',aliases=[])
    if add:
        row['objects'].append(obj('lamp',28,description='an unseen task lamp',role='reading light',
            size_m=[.25,.6,.25],offset_m=[.55,.5,0.]))
        row['relations'].append(relation('on_top','lamp','hidden_000'))
    return row


class Provider:
    def __init__(self,fail=None,length=None,initial=None,empty=False,add=True):
        self.calls=[]; self.fail=fail; self.length=length; self.initial=initial; self.empty=empty; self.add=add; self.inputs=[]
    def ask(self,image,prompt,path,**kwargs):
        stage=Path(path).stem; self.calls.append(stage)
        inputs=json.loads(prompt.split('\nINPUTS_JSON:\n',1)[1]); self.inputs.append((stage,inputs))
        if stage==self.fail: raise RuntimeError('CPU simulated interruption')
        write(Path(path).with_suffix('.generation.json'),dict(finish_reason='length' if stage==self.length else 'eos'))
        if stage=='functional_organization': return functional(self.empty)
        if stage=='joint_world_configuration': return deepcopy(self.initial if self.initial is not None else proposal(self.empty))
        if stage=='compiled_world_review':
            assert image.size==(1440,760)
            assert 'PREVIEW' in inputs and 'relation_measurements' in inputs['PREVIEW']
            # The review edits a full canonical registry, just like the real interface.
            value=deepcopy(inputs['SELECTED_WORLD']); value.update(review_notes='CPU actual-layout review',aliases=[])
            if self.add:
                value['objects'].append(obj('lamp',28,description='an unseen task lamp',role='reading light',
                    size_m=[.25,.6,.25],offset_m=[.55,.5,0.]))
                value['relations'].append(relation('on_top','lamp','hidden_000'))
            return value
        raise AssertionError('Unexpected stage '+stage)


class ContractTests(unittest.TestCase):
    def test_shared_observed_and_new_instances_are_references_not_copies(self):
        observed=fixtures.observed(); config=parsed(observed=observed)
        self.assertEqual(len(config['objects']),3)
        self.assertEqual(config['groups'][1]['members'][0]['ref'],'hidden_000')
        state,_=c.compile_world(observed,config,90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])
        self.assertEqual(len(state['objects'][1]['functional_roles']),2)

    def test_primary_membership_is_derived_even_when_not_repeated(self):
        config=parsed()
        self.assertTrue(any(m==dict(ref='hidden_002',role='ordinary belonging') for m in config['groups'][0]['members']))

    def test_same_category_distinct_instances_are_not_automatically_merged(self):
        p=proposal();p['objects'] += [obj('seat_a',3),obj('seat_b',3)]
        self.assertEqual(len(parsed(p)['objects']),5)

    def test_keys_matching_future_final_ids_are_resolved_only_once(self):
        p=proposal();p['objects'][0]['key']='hidden_001';p['groups'][1]['members'][0]['ref']='hidden_001'
        for r in p['relations']:r['b']='hidden_001'
        config=parsed(p)
        self.assertEqual([r['b'] for r in config['relations']],['hidden_000','hidden_000'])
        self.assertEqual(config['groups'][1]['members'][0]['ref'],'hidden_000')

    def test_opaque_local_labels_do_not_impose_world_id_spelling_rules(self):
        p=proposal();p['objects'][0]['key']='reading-table';p['groups'][1]['members'][0]['ref']='reading-table'
        for r in p['relations']:r['b']='reading-table'
        config=parsed(p)
        self.assertEqual(config['relations'][0]['b'],'hidden_000')

    def test_full_review_preserves_prior_ids_even_after_reordering(self):
        initial=parsed();r=review(initial);r['objects'].reverse()
        config=c.configuration_answer(r,fixtures.observed(),functional(),previous=initial)
        self.assertEqual([o['id'] for o in config['objects']],['hidden_000','hidden_001','hidden_002','hidden_003'])

    def test_review_cannot_silently_drop_a_prior_instance(self):
        initial=parsed();r=review(initial,False);r['objects'].pop()
        with self.assertRaisesRegex(ValueError,'retain'):c.configuration_answer(r,fixtures.observed(),functional(),previous=initial)

    def test_alias_retargets_members_and_support_and_never_modifies_observation(self):
        observed=fixtures.observed();initial=parsed();r=review(initial,False)
        r['objects']=r['objects'][1:]
        r['aliases']=[dict(duplicate_id='hidden_000',canonical_id='obs_000',reason='CPU fixture of exact same physical identity')]
        config=c.configuration_answer(r,observed,functional(),previous=initial)
        self.assertEqual(config['relations'][0]['b'],'obs_000')
        self.assertEqual(config['groups'][1]['members'][0]['ref'],'obs_000')
        state,_=c.compile_world(observed,config,90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])

    def test_alias_cycles_and_invalid_primary_cycles_are_rejected(self):
        initial=parsed();r=review(initial,False)
        r['aliases']=[dict(duplicate_id='hidden_000',canonical_id='hidden_001',reason='x'),
                      dict(duplicate_id='hidden_001',canonical_id='hidden_000',reason='x')]
        with self.assertRaisesRegex(ValueError,'Cyclic'):c.configuration_answer(r,fixtures.observed(),functional(),previous=initial)
        p=proposal();p['relations'].append(relation('on_top','surface','book'))
        with self.assertRaisesRegex(ValueError,'Cyclic'):parsed(p)

    def test_primary_cycles_are_different_from_legal_near_relation_cycles(self):
        p=proposal();p['relations']=[relation('near','surface','book',distance_m=[0.,2.]),relation('near','book','surface',distance_m=[0.,2.])]
        config=parsed(p);c.compile_world(fixtures.observed(),config,90,[64,48])

    def test_same_geometric_relation_is_not_duplicated_by_different_explanation(self):
        p=proposal();p['relations'].append(dict(p['relations'][0],reason='another explanation of the same contact'))
        self.assertEqual(len(parsed(p)['relations']),2)
        p=proposal();p['relations'][0]['offset_m']=[.5,0.,0.]
        with self.assertRaises(ValueError):parsed(p)

    def test_invalid_class_size_evidence_and_observed_redefinition_are_errors(self):
        for change in [dict(category_id=1),dict(category_id=True),dict(size_m=[1.,0.,1.]),
                       dict(offset_m=[float('nan'),0.,0.]),dict(key='obs_000')]:
            p=proposal();p['objects'][0].update(change)
            with self.assertRaises(ValueError):parsed(p)
        f=functional();f['visual_basis'][0]['observed_ids']=['hidden_000']
        with self.assertRaises(ValueError):c.functional_answer(f,fixtures.observed())

    def test_empty_observations_and_empty_inventory_are_legal_without_quota(self):
        observed=fixtures.observed(True)
        c.functional_answer(functional(True),observed)
        config=c.configuration_answer(dict(world_reason='one weakly observed world',groups=[],objects=[],relations=[]),observed,functional(True))
        state,audit=c.compile_world(observed,config,90,[64,48])
        self.assertEqual(state['objects'],[]);self.assertEqual(audit['compiled_relations'],[])

    def test_unmapped_observed_category_is_not_rewritten(self):
        observed=fixtures.observed();observed['objects'][0]['category_id'].update(value=None,valid=False)
        state,audit=c.compile_world(observed,parsed(observed=observed),90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0]);self.assertEqual(audit['unmapped_observed_ids'],['obs_000'])


class GeometryTests(unittest.TestCase):
    def test_distinct_surface_offsets_and_vertical_contact_are_executed(self):
        state,audit=c.compile_world(fixtures.observed(),parsed(),90,[64,48])
        a,b,cup=state['objects'][1:]
        self.assertNotEqual(b['center_local_m']['value'][0],cup['center_local_m']['value'][0])
        for child in (b,cup):
            self.assertAlmostEqual(child['center_local_m']['value'][1]-child['size_aabb_local_m']['value'][1]/2,
                a['center_local_m']['value'][1]+a['size_aabb_local_m']['value'][1]/2)
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_group_frame_rotation_and_observed_anchor(self):
        p=proposal();p['groups'][0].update(anchor_ref='obs_000',offset_m=[1.,0.,-4.],yaw_deg=90.)
        p['objects'][0].update(offset_m=[1.,0.,0.],yaw_deg=10.)
        state,_=c.compile_world(fixtures.observed(),parsed(p),90,[64,48]);obj=state['objects'][1]
        self.assertAlmostEqual(obj['center_local_m']['value'][0],1.)
        self.assertAlmostEqual(obj['center_local_m']['value'][2],-2.)
        self.assertAlmostEqual(obj['orientation_yaw_camera_deg']['value'],100.)

    def test_near_moves_support_tree_together_and_preserves_frozen_target(self):
        p=proposal();p['relations'].append(relation('near','surface','obs_000',distance_m=[1.,2.]))
        observed=fixtures.observed();state,audit=c.compile_world(observed,parsed(p),90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))
        self.assertAlmostEqual(math.hypot(state['objects'][1]['center_local_m']['value'][0],
            state['objects'][1]['center_local_m']['value'][2]-3.),2.)

    def test_symmetric_near_can_move_new_target_of_an_observed_subject(self):
        p=proposal();p['relations'].append(relation('near','obs_000','surface',distance_m=[1.,2.]))
        observed=fixtures.observed();state,audit=c.compile_world(observed,parsed(p),90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])
        self.assertTrue(audit['compiled_relations'][-1]['satisfied'])
        self.assertTrue(audit['compiled_relations'][-1]['adjustable'])

    def test_external_near_translation_preserves_other_new_members_of_group(self):
        p=proposal();p['objects'].append(obj('seat',3,description='a distinct unseen seat',role='seat',offset_m=[1.2,0.,0.]))
        p['relations'].append(relation('near','surface','obs_000',distance_m=[1.,2.]))
        state,_=c.compile_world(fixtures.observed(),parsed(p),90,[64,48])
        table,seat=state['objects'][1],state['objects'][-1]
        self.assertAlmostEqual(seat['center_local_m']['value'][0]-table['center_local_m']['value'][0],1.2)
        self.assertAlmostEqual(seat['center_local_m']['value'][2],table['center_local_m']['value'][2])

    def test_offset_chain_can_be_declared_in_reverse_order(self):
        p=proposal();p['relations']=[relation('offset','cup','book',offset_m=[.4,0.,0.]),
            relation('offset','book','surface',offset_m=[0.,1.,0.])]
        state,audit=c.compile_world(fixtures.observed(),parsed(p),90,[64,48])
        self.assertTrue(all(r['satisfied'] for r in audit['compiled_relations']))

    def test_facing_updates_yaw_aabb_and_measured_direction(self):
        p=proposal();p['relations'].append(relation('facing','surface','obs_000'))
        state,audit=c.compile_world(fixtures.observed(),parsed(p),90,[64,48])
        self.assertTrue(audit['compiled_relations'][-1]['satisfied'])
        self.assertEqual(state['objects'][0],fixtures.observed()['objects'][0])

    def test_support_footprint_correction_does_not_resize_or_delete(self):
        p=proposal();p['relations'][0]['offset_xz']=[5.,5.]
        state,audit=c.compile_world(fixtures.observed(),parsed(p),90,[64,48])
        self.assertIn('hidden_001',audit['support_footprint_clamped_ids'])
        self.assertTrue(audit['compiled_relations'][0]['satisfied']);self.assertEqual(len(state['objects']),4)
        self.assertEqual(state['objects'][2]['intrinsic_size_m']['value'],[.3,.06,.2])

    def test_incompatible_soft_near_is_reported_without_breaking_primary_placement(self):
        p=proposal();p['relations'].append(relation('near','book','surface',distance_m=[4.,5.]))
        state,audit=c.compile_world(fixtures.observed(),parsed(p),90,[64,48])
        self.assertEqual(len(audit['unresolved_movable_relations']),1)
        self.assertTrue(audit['compiled_relations'][0]['satisfied'])
        self.assertEqual(audit['objects_removed_by_geometry'],[])

    def test_observed_subject_relations_are_measured_but_never_executed(self):
        p=proposal();p['relations'].append(relation('offset','obs_000','surface',offset_m=[0.,0.,0.]))
        observed=fixtures.observed();state,audit=c.compile_world(observed,parsed(p),90,[64,48])
        self.assertEqual(state['objects'][0],observed['objects'][0])
        self.assertFalse(audit['compiled_relations'][-1]['movable'])
        self.assertFalse(audit['compiled_relations'][-1]['satisfied'])


class PipelineTests(unittest.TestCase):
    source=fixtures.PipelineTests.source
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='caupano_v7_CPU_',dir=ROOT/'research/audits')
        self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
    def prepared(self,empty=False,overrides=None):
        source=self.source(empty);root=self.base/'run'
        path=self.base/'F.json' if overrides is not None else None
        if path:write(path,overrides)
        model.prepare(root,source,functional_overrides=path)
        return root,source

    def test_three_stages_actual_preview_and_complete_export(self):
        root,source=self.prepared();client=Provider();result=model.generate(root,client)
        record=result['records'][0];self.assertTrue(record['world_exported'],record)
        self.assertEqual(client.calls,['functional_organization','joint_world_configuration','compiled_world_review'])
        self.assertEqual((record['initial_new'],record['content_added'],record['new']),(3,1,4))
        scene=root/'scenes/scene01';state=read(scene/'completion/world_01/G_full.json')
        self.assertEqual(state['objects'][:1],read(source/'scenes/scene01/observation/qwen/observer3d/G_obs.json')['objects'])
        self.assertEqual(client.inputs[-1][1]['PREVIEW']['new_instances'][0]['center_m'],[0.,-1.,-3.])
        self.assertTrue((scene/'completion/review_input.png').exists())
        self.assertEqual(record['unresolved_movable_relations'],0)
        count=len(client.calls);model.generate(root,client);self.assertEqual(len(client.calls),count)

    def test_interrupted_review_resumes_only_missing_stage(self):
        root,_=self.prepared()
        self.assertEqual(model.generate(root,Provider(fail='compiled_world_review'))['status'],'partial_or_failed')
        client=Provider();result=model.generate(root,client)
        self.assertTrue(result['records'][0]['world_exported'],result);self.assertEqual(client.calls,['compiled_world_review'])

    def test_token_limit_does_not_become_an_accepted_partial_world(self):
        root,_=self.prepared();result=model.generate(root,Provider(length='joint_world_configuration'))
        self.assertEqual(result['status'],'partial_or_failed')
        self.assertFalse((root/'scenes/scene01/completion/calls/joint_world_configuration.accepted.json').exists())
        self.assertEqual(model.generate(root,Provider())['status'],'complete_needs_review')

    def test_model_node_override_skips_abduction_and_recomputes_configuration(self):
        f=functional();f['activity_groups'][0]['organization']='use the shared surface for writing'
        root,_=self.prepared(overrides=dict(scene01=f));client=Provider()
        result=model.generate(root,client);self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(client.calls,['joint_world_configuration','compiled_world_review'])
        self.assertEqual(client.inputs[0][1]['F'],f)
        trace=read(root/'scenes/scene01/completion/world_01/scm_trace.json')
        self.assertEqual(trace['functional_origin'],'model_node_intervention')

    def test_zero_inventory_still_receives_one_review_without_forced_additions(self):
        root,_=self.prepared(empty=True)
        client=Provider(empty=True,add=False,initial=dict(world_reason='one weak image-based interpretation',groups=[],objects=[],relations=[]))
        result=model.generate(root,client);self.assertTrue(result['records'][0]['world_exported'],result)
        self.assertEqual(result['records'][0]['new'],0);self.assertEqual(len(client.calls),3)

    def test_cpu_prepare_check_status_do_not_load_qwen(self):
        with patch.object(model,'GreedyLocalJSON',side_effect=AssertionError('Qwen must remain unloaded')):
            root,_=self.prepared();model.check(root);self.assertEqual(model.status(root)['exported'],0)

    def two_scene_source(self, blocked=False):
        source=self.source();a=source/'scenes/scene01/observation';b=source/'scenes/scene02/observation'
        shutil.copytree(a,b)
        experiment=read(b/'experiment.json');experiment['id']='scene02';write(b/'experiment.json',experiment)
        for stage in ('observer2d','observer3d'):
            p=b/'qwen'/stage/('G_2d.json' if stage=='observer2d' else 'G_obs.json')
            state=read(p);state['id']='scene02'
            if stage=='observer3d':state['objects'][0]['center_local_m']['value'][2]=8.
            write(p,state)
        config=read(b/'qwen/observer3d/config.json');config['source_sha256']=sha(b/'qwen/observer2d/G_2d.json')
        write(b/'qwen/observer3d/config.json',config)
        if blocked:write(b/'qwen/observer3d/summary.json',dict(status='failed'))
        suite=read(source/'suite.json');suite['scenes'].append(dict(suite['scenes'][0],id='scene02'));write(source/'suite.json',suite)
        return source

    def test_multiple_views_complete_independently_without_shared_context(self):
        source=self.two_scene_source();root=self.base/'run';model.prepare(root,source)
        client=Provider();result=model.generate(root,client)
        self.assertEqual(result['status'],'complete_needs_review');self.assertEqual(len(result['records']),2)
        self.assertEqual(len(client.calls),6)
        contexts=[v['B']['observed'][0]['center_m'][2] for k,v in client.inputs if k=='joint_world_configuration']
        self.assertEqual(contexts,[3.,8.])

    def test_one_blocked_observation_does_not_consume_or_abort_other_views(self):
        source=self.two_scene_source(blocked=True);root=self.base/'run';prepared=model.prepare(root,source)
        self.assertEqual((prepared['ready'],prepared['blocked']),(1,1))
        client=Provider();result=model.generate(root,client)
        self.assertEqual(result['status'],'partial_or_failed');self.assertTrue(result['records'][0]['world_exported'])
        self.assertEqual(result['records'][1]['status'],'blocked_observation');self.assertEqual(len(client.calls),3)

    def test_actual_renderer_atomic_report_and_resume_in_same_process(self):
        root,source=self.prepared();target=self.base/'report';events=[]
        original_generate=model.generate;original_render=reporting.render_world
        def generate(*args,**kwargs):
            events.append(('generate',os.getpid()));return original_generate(*args,**kwargs)
        def render(*args,**kwargs):
            events.append(('render',os.getpid()));return original_render(*args,**kwargs)
        frozen={str(p):sha(p) for p in source.rglob('*') if p.is_file()}
        with patch.object(model,'generate',side_effect=generate),patch.object(reporting,'render_world',side_effect=render):
            result=reporting.generate_and_report(root,target,Provider())
        self.assertEqual(result['exported'],1)
        self.assertEqual(events,[('generate',os.getpid()),('render',os.getpid())])
        labels=read(target/'gallery/scene01/labels.json')
        self.assertEqual(sum(not r['visible'] and r['color']=='#e88c13' for r in labels),4)
        self.assertEqual(read(target/'gallery/scene01/visual_validation.json')['erp_dimensions'],[1600,800])
        self.assertIn('关系意图与实际测量',(target/'gallery/scene01/scm_explanation.html').read_text())
        self.assertEqual(sha(root/'scenes/scene01/completion/world_01/G_full.json'),sha(target/'states/scene01/world_01/G_full.json'))
        self.assertTrue(all(sha(p)==h for p,h in frozen.items()))
        with patch.object(model,'generate',side_effect=AssertionError('intact report must not regenerate')):
            self.assertEqual(reporting.generate_and_report(root,target),result)

    def test_failed_generation_does_not_commit_a_report_and_reuses_target_on_resume(self):
        root,_=self.prepared();target=self.base/'report'
        result=reporting.generate_and_report(root,target,Provider(fail='compiled_world_review'))
        self.assertEqual(result['status'],'partial_or_failed');self.assertFalse(target.exists())
        # Snapshot/render behavior is tested above; this tests receipt and resume separately.
        with patch.object(reporting,'render_world'),patch.object(reporting,'write_explanation'):
            result=reporting.generate_and_report(root,target,Provider())
        self.assertEqual(result['exported'],1)


if __name__=='__main__': unittest.main()
