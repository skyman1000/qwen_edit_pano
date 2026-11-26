"""Snapshot reporting and same-process generation/reporting for fresh v6.3.1 AABB runs.

Completed source states are copied verbatim
to a separate report directory; old reports and generated worlds stay intact.
"""
import argparse
from copy import deepcopy
import hashlib
from html import escape
import io
import json
from pathlib import Path
import sys
import tempfile

from PIL import Image

from ..common import read, sha, validate_new_output, write
from . import functional_pano_io_v6_3_1 as model
from .anchored_scm_contracts_v1 import frozen_observation
from .functional_pano_visual_v6_3 import render_world
from .functional_pano_visual_v6_3 import write_explanation

MANIFEST = 'report_binding.json'


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def load_snapshot(scene, expected=None):
    """Open actual outputs, verify their hashes, then render that same snapshot.

    A generation receipt promising a world cannot turn into 'not_run' merely
    because a reader currently cannot see a newly created directory.
    """
    if expected is not None and not expected['world_exported']:
        return dict(record=deepcopy(expected), files={}, bindings={})
    summary_path = scene/'completion/summary.json'
    try:
        summary_bytes = summary_path.read_bytes()
    except FileNotFoundError as exc:
        if expected is None:
            failure_path = scene/'completion/last_failure.json'
            try: failure = json.loads(failure_path.read_bytes())
            except FileNotFoundError: pass
            else: return dict(record=failure, files={}, bindings={str(failure_path):sha(failure_path)})
        raise ValueError('Completed state is not visible to this reader: '+str(summary_path)+
                         '; no not_run report was written. Generate and report on the same node/process.') from exc
    summary = json.loads(summary_bytes)
    if not summary['world_exported']:
        raise ValueError('Saved summary does not declare an exported world: '+str(summary_path))
    if expected is not None:
        for key in ('world_exported','observed','new'):
            if summary[key] != expected[key]: raise ValueError('Generation/report receipt mismatch: '+key)
        if 'output_files' in expected and summary['output_files'] != expected['output_files']:
            raise ValueError('Generation/report export hash bindings differ')
    required = {'G_full.json','scm_trace.json','final_audit.json'}
    if not required <= set(summary['output_files']): raise ValueError('Saved world lacks required export bindings')
    files = {}; bindings = {str(summary_path):digest_bytes(summary_bytes)}
    for name, expected_sha in summary['output_files'].items():
        path = scene/'completion/world_01'/name; data = path.read_bytes()
        if digest_bytes(data) != expected_sha: raise ValueError('Saved world hash differs: '+str(path))
        files['world_01/'+name] = data; bindings[str(path)] = expected_sha
    for name, source in [('summary.json',summary_path),('G_obs.json',scene/'observation/qwen/observer3d/G_obs.json'),
                         ('input.png',scene/'observation/input.png')]:
        data = summary_bytes if name == 'summary.json' else source.read_bytes()
        files[name] = data; bindings[str(source)] = digest_bytes(data)
    state = json.loads(files['world_01/G_full.json']); observed = json.loads(files['G_obs.json'])
    frozen_observation(observed,state)
    if len(observed['objects']) != summary['observed'] or len(state['objects'])-len(observed['objects']) != summary['new']:
        raise ValueError('State object counts differ from the saved summary')
    return dict(record=summary, files=files, bindings=bindings)


def report_saved(root, output, expected_records=None, source_checker=None):
    checker=source_checker or model.check
    root = Path(root).resolve(); output = Path(output).resolve(); suite = checker(root)
    if output == root or output.is_relative_to(root):
        raise ValueError('Use a separate report output directory; preserve the frozen source run')
    if output.exists():
        manifest = read(output/MANIFEST)
        if manifest['source_root'] != str(root): raise ValueError('Existing report belongs to another source run')
        for path, expected in manifest['source_bindings'].items():
            if sha(path) != expected: raise ValueError('Source changed since report: '+path)
        for name, expected in manifest['report_files'].items():
            if sha(output/name) != expected: raise ValueError('Saved report changed: '+name)
        return read(output/'results.json')
    output = validate_new_output(output)
    receipts = {r['scene']:r for r in expected_records} if expected_records is not None else None
    if receipts is not None and set(receipts) != {s['id'] for s in suite['scenes']}:
        raise ValueError('Generation receipts do not match the scheduled scenes')
    snapshots = []; bindings = {}; blocked = {r['scene']:r for r in suite['blocked']}
    for item in suite['scenes']:
        sid = item['id']; scene = root/'scenes'/sid
        if sid in blocked:
            snapshot = dict(record=dict(status='blocked_observation',world_exported=False,error=blocked[sid]['error']), files={},bindings={})
        else:
            snapshot = load_snapshot(scene, receipts[sid] if receipts is not None else None)
        snapshots.append((item,snapshot)); bindings.update(snapshot['bindings'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix=output.name+'.building_') as temporary:
        build = Path(temporary)/'report'; build.mkdir(); records = []; cards = []
        for item,snapshot in snapshots:
            sid = item['id']; record = dict(snapshot['record'],scene=sid); records.append(record)
            link = ''
            if record['world_exported']:
                state_folder = build/'states'/sid; state_folder.mkdir(parents=True)
                for name,data in snapshot['files'].items():
                    path = state_folder/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(data)
                state = json.loads(snapshot['files']['world_01/G_full.json']); gallery = build/'gallery'/sid
                gallery.parent.mkdir(parents=True,exist_ok=True)
                with Image.open(io.BytesIO(snapshot['files']['input.png'])) as image:
                    render_world(state,image,item['hfov'],gallery)
                write_explanation(state_folder/'world_01',gallery)
                link = '<p><a href="gallery/'+escape(sid)+'/index.html">世界状态可视化</a> · <a href="gallery/'+escape(sid)+'/scm_explanation.html">功能与对象依据</a> · <a href="states/'+escape(sid)+'/world_01/G_full.json">完整状态 JSON</a></p>'
            display = {k:v for k,v in record.items() if k != 'output_files'}
            cards.append('<article><h2>'+escape(sid)+'</h2><pre>'+escape(json.dumps(display,ensure_ascii=False,indent=2))+'</pre>'+link+'</article>')
        result = dict(status='complete_needs_review' if all(r['world_exported'] for r in records) else 'partial_or_failed',
                      scheduled=len(records),exported=sum(r['world_exported'] for r in records),records=records)
        write(build/'results.json',result)
        (build/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CauPano world-state report</title><style>body{font:16px system-ui;margin:24px}pre{white-space:pre-wrap}article{border-top:1px solid #ccc}</style><h1>CauPano：已保存世界状态</h1><p>蓝色为观测，橙色为新增候选；ERP 是状态投影。语义、重复实例及布局合理性仍需检查。</p>'+''.join(cards))
        # Commit a complete report, never an index that claims completion while
        # its data/gallery are still being written or invisible on another host.
        checker(root)
        for path,expected in bindings.items():
            if sha(path) != expected: raise ValueError('Source changed while reporting: '+path)
        report_files = {str(p.relative_to(build)):sha(p) for p in build.rglob('*') if p.is_file()}
        write(build/MANIFEST,dict(source_root=str(root),source_bindings=bindings,report_files=report_files,
            generation_receipts_provided=receipts is not None,source_state_modified=False,reporter_source_sha256=sha(__file__)))
        build.rename(output)
    return result


def generate_and_report(root, output, backend=None):
    # Both calls execute within this Python process on the Slurm writer node.
    # Passing its result also prevents a completed generation being relabelled
    # as not_run by the reporting phase.
    output = Path(output).resolve()
    if output.exists():
        saved = report_saved(root,output)
        if saved['status'] == 'complete_needs_review': return saved
        raise FileExistsError('Existing report is an immutable partial snapshot; choose a new report directory')
    validate_new_output(output)
    from .functional_pano_world_v6_3_1 import generate
    generation = generate(root,backend)
    if generation['status'] == 'partial_or_failed':
        # Keep model checkpoints for resume, but do not reserve the final
        # report path with a failed snapshot that would block the next retry.
        return generation
    return report_saved(root,output,expected_records=generation['records'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('report','generate-report'))
    parser.add_argument('--root',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    try:
        result = report_saved(args.root,args.output) if args.action == 'report' else generate_and_report(args.root,args.output)
        print(json.dumps({k:v for k,v in result.items() if k != 'records'},ensure_ascii=False),flush=True)
        if (args.output/'index.html').exists():
            print('World-state gallery: '+str(args.output.resolve()/'index.html'),flush=True)
        else:
            print('Report not committed; model checkpoints are preserved for resume.',flush=True)
        return int(result['status'] == 'partial_or_failed')
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc: parser.exit(2,str(exc)+'\n')


if __name__ == '__main__':sys.exit(main())
