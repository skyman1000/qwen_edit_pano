"""Original v6 scene/layout mechanism, corrected decoding and output protocol."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import traceback
from PIL import Image

from ..common import ROOT, read, sha, validate_new_output, write
from . import functional_pano_world_v6 as base
from . import functional_pano_reporting_v1 as reporting
from . import functional_pano_contracts_v6 as c
from .functional_pano_runtime_v6_1 import Questions, DeferredLocalJSON, DECODING, PROFILE
from .assembly_taxonomy import vocabulary

META=base.META
atomic_write=base.atomic_write
make_context=base.make_context
FUNCTIONAL_PROMPT=base.FUNCTIONAL_PROMPT
CONFIGURATION_PROMPT=base.CONFIGURATION_PROMPT
COVERAGE_PROMPT=base.COVERAGE_PROMPT
saved_summary=base.saved_summary
run_lock=base.run_lock
check=base.check
GROUPS=('baseline9','validation_a6','validation_b6')
SCRIPT=ROOT/'qwen_edit_pano/scripts/validate_functional_pano_v6_1.sh'


def execute(scene, client, seed=3407, recovered=None):
    observed, context = make_context(scene); out = scene/'completion'; out.mkdir(exist_ok=True)
    dest = out/'world_01'; dest.mkdir(exist_ok=True); ask = Questions(client, out, seed, observed)
    with Image.open(scene/'observation/input.png') as im: image = im.convert('RGB').copy()
    if recovered:
        if recovered['B_sha256'] != c.digest(context): raise ValueError('Recovered evidence/context differs')
        functional = c.functional_answer(recovered['F'], observed)
    else:
        functional = ask('functional_organization', FUNCTIONAL_PROMPT, dict(B=context),
                         lambda value: c.functional_answer(value, observed), 3072, image)
    classes = {k:v for k,v in vocabulary()['categories'].items() if int(k) in c.ELIGIBLE}
    inputs = dict(F=functional, B=context, DATASET_OBJECT_CLASSES=classes)
    initial = ask('joint_world_configuration', CONFIGURATION_PROMPT, inputs,
                  lambda value: c.proposal_answer(value, observed), 8192, image)
    # Exactly one coverage pass, independent of initial count and role coverage.
    coverage = ask('surrounding_content_review', COVERAGE_PROMPT,
        dict(inputs, SELECTED_NEW_INSTANCES=[{k:v for k,v in obj.items() if k != 'key'} for obj in initial['objects']],
             world_reason=initial['world_reason']),
        lambda value: c.review_answer(value, initial['objects'], observed), 6144, image)
    config = c.configuration(initial['objects'], coverage, observed)
    state, audit = c.compile_world(observed, config, context['hfov'], context['image_size'])
    state.update(completion_model_variant=c.KIND, completion_runtime_variant=PROFILE, functional_structure=functional,
        observed_object_count=len(observed['objects']), new_object_count=len(config['objects']),
        completion_reason=initial['world_reason'], coverage_notes=coverage['coverage_notes'],
        intended_relations=audit['compiled_relations'], world_state_ready=True,
        world_state_ready_scope='object_schema_categories_and_finite_approximate_layout',
        semantics_verified=False, physical_validity_verified=False, causal_structure_identified=False)
    trace = dict(kind=c.KIND, parents=c.PARENTS, values=dict(F=functional, C=config),
        initial_configuration=initial, coverage_review=coverage,
        B_sha256=c.digest(context), U=dict(seed=seed, decoding=DECODING, root_F=functional, functional_decoding=recovered['decoding'] if recovered else DECODING),
        records=[dict(node='F', parents=[], output_sha256=c.digest(functional), origin='validated_original_v6_F' if recovered else 'visual_abduction'),
                 dict(node='C', parents=['F'], output_sha256=c.digest(config), origin='joint_generation_and_one_coverage_pass'),
                 dict(node='X', parents=['C'], output_sha256=c.digest(state), origin='approximate_program_coordinates')],
        recovered_source=recovered.get('source') if recovered else None,
        initial_origin='new_model_proposal', runtime_profile=PROFILE,
        causal_structure_identified=False, probabilities_estimated=False, one_world_only=True)
    for name, value in [('G_full.json', state), ('final_audit.json', audit), ('scm_trace.json', trace)]:
        atomic_write(dest/name, value)
    summary = dict(status='complete_needs_review', world_exported=True, observed=len(observed['objects']),
        initial_new=len(initial['objects']), content_added=len(coverage['additional_objects']),
        unmapped_observed=len(audit['unmapped_observed_ids']),
        duplicate_aliases=len(coverage['aliases']), new=len(config['objects']), observed_preserved=True,
        geometry_removed=0, original_view_overlap_ids=audit['geometry_advisory']['blocking_visibility_ids'],
        overlap_candidates=len(audit['geometry_advisory']['overlap_candidates']),
        one_world_only=True, coverage_review_executed=True, probabilities_estimated=False,
        semantics_verified=False, physical_validity_verified=False,
        output_files={p.name:sha(p) for p in dest.iterdir() if p.is_file()})
    atomic_write(out/'summary.json', summary); return summary


def generate(root, backend=None):
    root = Path(root).resolve(); suite = check(root); client = backend; records = []
    blocked = {s['scene']:s for s in suite['blocked']}
    with run_lock(root):
        for item in suite['scenes']:
            scene = root/'scenes'/item['id']
            if item['id'] in blocked:
                result = dict(status='blocked_observation', world_exported=False, error=blocked[item['id']]['error'])
            else:
                result = saved_summary(scene)
                if result is None:
                    try:
                        if client is None: client = DeferredLocalJSON(suite['local_model'])
                        path = read(root/META).get('recovery', {}).get('scene_files', {}).get(item['id'])
                        result = execute(scene, client, suite['seed'], read(path) if path else None)
                    except Exception as exc:
                        out = scene/'completion'; out.mkdir(exist_ok=True)
                        (out/'error.txt').write_text(traceback.format_exc())
                        result = dict(status='failed', world_exported=False, error=type(exc).__name__+': '+str(exc))
                        atomic_write(out/'last_failure.json', result)
            records.append(dict(scene=item['id'], **result)); print(json.dumps(records[-1], ensure_ascii=False), flush=True)
        check(root)
    return dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed', records=records)


def recover_function(scene, seed):
    path = scene/'completion/calls/functional_organization.accepted.json'
    if not path.exists():
        return None
    saved = read(path)
    observed, context = base.make_context(scene)
    with Image.open(scene/'observation/input.png') as image:
        signature = c.digest(dict(prompt=base.FUNCTIONAL_PROMPT+'\nINPUTS_JSON:\n'+json.dumps(
            dict(B=context), ensure_ascii=False, allow_nan=False), seed=seed, budget=3072,
            image_sha256=base.provider.image_bytes(image.convert('RGB')).hex()))
    if saved['input_sha256'] != signature or saved['value_sha256'] != c.digest(saved['value']):
        raise ValueError('Original v6 visual checkpoint binding differs: '+str(path))
    return dict(F=c.functional_answer(saved['value'], observed), B_sha256=c.digest(context),
        source=str(path), decoding=base.GREEDY)


def repair_batch(root, source):
    root, source = validate_new_output(root), Path(source).resolve()
    plans = []
    for name in GROUPS:
        old = source/name
        suite = base.check(old)
        plans.append((name,old,suite))
    root.mkdir(parents=True)
    records = []
    for name,old,suite in plans:
        dest = root/name
        base.prepare(dest, old, model=Path(suite['local_model']), seed=suite['seed'])
        structure = read(dest/'model_structure.json')
        structure.update(runtime_profile=PROFILE,
            U='fixed per-stage seed; one token-sampled response; inherited F retains its original decoding provenance')
        write(dest/'model_structure.json',structure)
        meta = read(dest/META)
        meta.update(runtime_profile=PROFILE, decoding=DECODING, geometry_implementation='original_v6_unchanged',
            repair_from=str(old), inherited_exports=[], recovery=dict(scene_files={},bindings={}))
        meta['source_sha256'][str(SCRIPT)] = sha(SCRIPT)
        complete, reused = 0, 0
        for item in suite['scenes']:
            sid = item['id']; prior = old/'scenes'/sid; new = dest/'scenes'/sid
            summary = base.saved_summary(prior)
            if summary is not None:
                shutil.copytree(prior/'completion', new/'completion')
                files = {'summary.json':sha(prior/'completion/summary.json')}
                files.update({'world_01/'+n:h for n,h in summary['output_files'].items()})
                meta['inherited_exports'].append(dict(scene=sid,source=str(prior/'completion'),files=files))
                complete += 1
            else:
                if (prior/'completion').exists():
                    shutil.copytree(prior/'completion', new/'prior_completion')
                recovered = recover_function(prior, suite['seed'])
                if recovered:
                    path = dest/'recovered_functions'/(sid+'.json')
                    path.parent.mkdir(exist_ok=True)
                    write(path, recovered)
                    meta['recovery']['scene_files'][sid] = str(path)
                    meta['recovery']['bindings'].update({str(path):sha(path),recovered['source']:sha(recovered['source'])})
                    reused += 1
        # Keep inherited outputs bound in both source and destination.
        for record in meta['inherited_exports']:
            for rel,h in record['files'].items():
                meta['input_sha256'][str(Path(record['source'])/rel)] = h
                meta['input_sha256'][str(dest/'scenes'/record['scene']/'completion'/rel)] = h
        write(dest/META, meta)
        base.check(dest)
        records.append(dict(group=name,scheduled=len(suite['scenes']),inherited=complete,
                            pending=len(suite['ready'])-complete,reused_F=reused))
    write(root/'batch.json',dict(method=c.KIND,runtime_profile=PROFILE,groups=list(GROUPS),
        repair_from=str(source),records=records,geometry_changed=False,worlds_per_input=1,adapter_connected=False))
    write_index(root, records)
    return dict(status='prepared_no_model_calls',root=str(root),records=records)


def write_index(root, records):
    from html import escape
    cards = []
    for record in records:
        name = record['group']
        target = record.get('report', name+'_report')
        cards.append('<li><a href="'+escape(target)+'/index.html">'+escape(name)+'</a><pre>'+
                     escape(json.dumps(record,ensure_ascii=False,indent=2))+'</pre></li>')
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano v6.1</title>'
        '<h1>原版 v6 布局：解码与输出接口修复</h1><p>继承世界保持原样；ERP 是对象状态投影，'
        '不是 RGB 全景生成。下列链接在报告导出后可用。</p><ul>'+''.join(cards)+'</ul>')


def generate_batch(root, backend=None):
    from datetime import datetime
    root = Path(root).resolve()
    manifest = read(root/'batch.json')
    if manifest.get('runtime_profile') != PROFILE:
        raise ValueError('Use a prepared v6.1 directory')
    # One model instance for all three groups; no model loading until an ask.
    client = backend or DeferredLocalJSON(read(root/GROUPS[0]/'suite.json')['local_model'])
    records = []
    for name in GROUPS:
        dest, output = root/name, root/(name+'_report')
        if output.exists():
            result = reporting.report_saved(dest,output)
        else:
            result = generate(dest,client)
            if result['status']=='partial_or_failed':
                output = root/(name+'_report_partial_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            result = reporting.report_saved(dest,output,expected_records=result['records'])
        record = dict(group=name,status=result['status'],scheduled=result['scheduled'],
                      exported=result['exported'],report=output.name)
        records.append(record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        write_index(root,records)
    status = 'complete_needs_review' if all(r['status']=='complete_needs_review' for r in records) else 'partial_or_failed'
    result = dict(status=status,records=records)
    write(root/'batch_results.json',result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('repair','check','resume'))
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--repair-from',type=Path)
    a = p.parse_args()
    if a.action=='repair' and not a.repair_from:
        p.error('repair requires --repair-from ORIGINAL_V6_BATCH')
    try:
        if a.action=='repair':
            result=repair_batch(a.root,a.repair_from)
        elif a.action=='check':
            result=dict(status='verified_no_model_calls',groups=[dict(group=n,ready=len(base.check(a.root/n)['ready'])) for n in GROUPS])
        else:
            result=generate_batch(a.root)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return int(result['status']=='partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc:
        p.exit(2,str(exc)+'\n')


if __name__=='__main__':
    sys.exit(main())

